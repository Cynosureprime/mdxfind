/* $Header: /Users/dlr/src/mdfind/gpu/RCS/gpu_kernel_cache.c,v 1.14 2026/12/13 04:20:06 dlr Exp dlr $
 *
 * Implementation. See gpu_kernel_cache.h for the design overview.
 */

/* opencl_dynload.h must be included BEFORE gpu_kernel_cache.h: the
 * cache header's cl_program / cl_context declarations are gated on
 * cl.h having already been seen (see gpu_kernel_cache.h). dynload.h
 * pulls in cl.h, satisfying that. dynload.h also redirects cl* calls
 * through the runtime dlopen'd function-pointer table that gpu_opencl.c
 * uses, avoiding "undefined reference to clGetDeviceInfo" etc. */
#include "opencl_dynload.h"
#include "gpu_kernel_cache.h"
#include "gpujob.h"   /* GPU_RULES_WALKER_BUF_ELEMS -- see the -D injection below */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>

#include "openssl/evp.h"
#include <pthread.h>
#include "../mdxhost.h"   /* mdx_gethostname() for the build-failure FATAL */

#ifdef _WIN32
#include <io.h>
#include <direct.h>
#include <windows.h>
/* mingw provides mkdir(path) as the POSIX-flavored single-arg wrapper;
 * <direct.h> provides _mkdir(path) for the MSVC name. Use the explicitly
 * Windows-named form to avoid clashing with POSIX mkdir(path,mode). */
#define MKDIR(p)        _mkdir(p)
#define CLOSE(fd)       _close(fd)
#define UNLINK(p)       _unlink(p)
#define ACCESS(p, m)    _access(p, m)
#define RENAME_REPL(a, b) (MoveFileExA((a), (b), MOVEFILE_REPLACE_EXISTING) ? 0 : -1)
#define DIRSEP_NATIVE   '\\'
#else
#include <sys/file.h>
#include <unistd.h>
#include <dirent.h>
#define MKDIR(p)        mkdir((p), 0755)
#define CLOSE(fd)       close(fd)
#define UNLINK(p)       unlink(p)
#define ACCESS(p, m)    access(p, m)
#define RENAME_REPL(a, b) rename((a), (b))
#define DIRSEP_NATIVE   '/'
#endif

/* ============================================================
 * Path helpers
 * ============================================================ */

/* Returns length of directory prefix in `path`, NOT including the
 * trailing separator. 0 means "no directory component — use cwd".
 * Handles POSIX, Windows, mixed, drive-letter, and UNC paths. */
static size_t path_dir_len(const char *path) {
    if (!path || !*path) return 0;
    const char *fwd = strrchr(path, '/');
    const char *bck = strrchr(path, '\\');
    const char *sep = (fwd && bck) ? (fwd > bck ? fwd : bck)
                    : (fwd ? fwd : bck);
    if (!sep) return 0;
    if (sep == path) return 1;
    return (size_t)(sep - path);
}

/* ============================================================
 * SHA-256 helpers (OpenSSL EVP)
 * ============================================================ */

/* Compute SHA-256 over a sequence of (ptr, len) chunks. `out` is 32 bytes. */
static void sha256_chunks(const void * const *ptrs, const size_t *lens,
                          int n_chunks, unsigned char out[32]) {
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    EVP_DigestInit_ex(ctx, EVP_sha256(), NULL);
    for (int i = 0; i < n_chunks; i++)
        EVP_DigestUpdate(ctx, ptrs[i], lens[i]);
    unsigned int outlen = 32;
    EVP_DigestFinal_ex(ctx, out, &outlen);
    EVP_MD_CTX_free(ctx);
}

static void hex_encode(const unsigned char *bin, size_t binlen, char *out) {
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < binlen; i++) {
        out[i*2]     = hex[(bin[i] >> 4) & 0xf];
        out[i*2 + 1] = hex[bin[i] & 0xf];
    }
    out[binlen*2] = 0;
}

static int hex_decode(const char *hex, unsigned char *out, size_t outlen) {
    for (size_t i = 0; i < outlen; i++) {
        char hi = hex[i*2], lo = hex[i*2 + 1];
        int hv = (hi >= '0' && hi <= '9') ? hi - '0'
               : (hi >= 'a' && hi <= 'f') ? hi - 'a' + 10
               : (hi >= 'A' && hi <= 'F') ? hi - 'A' + 10
               : -1;
        int lv = (lo >= '0' && lo <= '9') ? lo - '0'
               : (lo >= 'a' && lo <= 'f') ? lo - 'a' + 10
               : (lo >= 'A' && lo <= 'F') ? lo - 'A' + 10
               : -1;
        if (hv < 0 || lv < 0) return -1;
        out[i] = (unsigned char)((hv << 4) | lv);
    }
    return 0;
}

/* ============================================================
 * Cross-platform file lock
 * ============================================================ */

/* Acquire exclusive lock on `path` (creating if missing). Returns the
 * fd/handle (cast to int) on success, -1 on failure. Pass to
 * lock_release() to release + close. */
static int lock_acquire(const char *path) {
#ifdef _WIN32
    HANDLE h = CreateFileA(path, GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE,
                           NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return -1;
    OVERLAPPED ov = {0};
    if (!LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK, 0,
                    MAXDWORD, MAXDWORD, &ov)) {
        CloseHandle(h);
        return -1;
    }
    /* Stash HANDLE in an int slot — Win64 HANDLEs fit in 32 bits in
     * practice; we round-trip via intptr_t. */
    return (int)(intptr_t)h;
#else
    int fd = open(path, O_RDWR | O_CREAT, 0644);
    if (fd < 0) return -1;
    if (flock(fd, LOCK_EX) != 0) {
        close(fd);
        return -1;
    }
    return fd;
#endif
}

static void lock_release(int slot) {
    if (slot < 0) return;
#ifdef _WIN32
    HANDLE h = (HANDLE)(intptr_t)slot;
    OVERLAPPED ov = {0};
    UnlockFileEx(h, 0, MAXDWORD, MAXDWORD, &ov);
    CloseHandle(h);
#else
    flock(slot, LOCK_UN);
    close(slot);
#endif
}

/* ============================================================
 * Cache state (init-time)
 * ============================================================ */

static int  CacheInited   = 0;
static int  CacheEnabled  = 0;
static char CacheDir[4096] = "";   /* <dir>/gpu-kernels (the leaf dir) */
static char MdxRev[64]     = "";   /* mdxfind binary rev (for the key + cache.version) */

/* Build the kernel-cache directory path from MDXFIND_CACHE. Stores into
 * CacheDir[]. Returns 0 on success, -1 if MDXFIND_CACHE unset/empty. */
static int derive_cache_dir(void) {
    const char *e = getenv("MDXFIND_CACHE");
    if (!e || !*e) return -1;

    size_t dlen = path_dir_len(e);
    if (dlen == 0) {
        /* No directory in MDXFIND_CACHE — kernel cache would land in cwd
         * which is the dangerous case the user explicitly rejected.
         * Treat as disabled. */
        return -1;
    }

    char sep = e[dlen];                     /* the separator we found */
    int n = snprintf(CacheDir, sizeof(CacheDir), "%.*s%cgpu-kernels",
                     (int)dlen, e, sep);
    if (n <= 0 || n >= (int)sizeof(CacheDir)) return -1;
    return 0;
}

/* mkdir -p style: creates a single leaf, ignores EEXIST. */
static int ensure_dir(const char *path) {
    if (MKDIR(path) == 0) return 0;
    if (errno == EEXIST) return 0;
    return -1;
}

/* Read first line of a file into buf (NUL-trimmed, no newline).
 * Returns 0 if read OK and buf populated, -1 otherwise. */
static int read_first_line(const char *path, char *buf, size_t buflen) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    if (!fgets(buf, (int)buflen, fp)) { fclose(fp); return -1; }
    fclose(fp);
    /* Trim trailing newline / whitespace */
    size_t len = strlen(buf);
    while (len > 0 && (buf[len-1] == '\n' || buf[len-1] == '\r'
                       || buf[len-1] == ' ' || buf[len-1] == '\t')) {
        buf[--len] = 0;
    }
    return 0;
}

/* Write a single line to `path` atomically (.tmp + rename). */
static int write_line_atomic(const char *path, const char *line) {
    char tmp[4096];
    int n = snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    if (n <= 0 || n >= (int)sizeof(tmp)) return -1;
    FILE *fp = fopen(tmp, "w");
    if (!fp) return -1;
    fprintf(fp, "%s\n", line);
    fflush(fp);
    fclose(fp);
    if (RENAME_REPL(tmp, path) != 0) {
        UNLINK(tmp);
        return -1;
    }
    return 0;
}

/* Build a cache-relative path: "<CacheDir><DIRSEP><name>". */
static void cache_path(char *out, size_t outlen, const char *name) {
    snprintf(out, outlen, "%s%c%s", CacheDir, DIRSEP_NATIVE, name);
}

/* Under .cache.lock, compare on-disk cache.version with MdxRev.
 * If different (or missing), unlink all *.bin and *.meta in CacheDir
 * and write fresh cache.version. */
static void cache_version_check_and_invalidate(void) {
    char lockpath[4096], verpath[4096];
    cache_path(lockpath, sizeof(lockpath), ".cache.lock");
    cache_path(verpath,  sizeof(verpath),  "cache.version");

    int lk = lock_acquire(lockpath);
    if (lk < 0) {
        fprintf(stderr,
            "Warning: GPU kernel cache: cannot acquire lock %s — cache disabled this session\n",
            lockpath);
        CacheEnabled = 0;
        return;
    }

    char on_disk[64] = "";
    int have = (read_first_line(verpath, on_disk, sizeof(on_disk)) == 0);

    if (!have || strcmp(on_disk, MdxRev) != 0) {
        /* Mismatch (or first-ever cache here). Sweep entries and rewrite
         * version. We delete *.bin, *.meta, and *.cl (not the lock file
         * we hold, not anything else a peer might have stashed). */
#ifdef _WIN32
        char glob[4096];
        snprintf(glob, sizeof(glob), "%s\\*", CacheDir);
        WIN32_FIND_DATAA fd;
        HANDLE hf = FindFirstFileA(glob, &fd);
        if (hf != INVALID_HANDLE_VALUE) {
            do {
                size_t nlen = strlen(fd.cFileName);
                int is_bin  = (nlen >= 4 && strcmp(fd.cFileName + nlen - 4, ".bin")  == 0);
                int is_meta = (nlen >= 5 && strcmp(fd.cFileName + nlen - 5, ".meta") == 0);
                int is_cl   = (nlen >= 3 && strcmp(fd.cFileName + nlen - 3, ".cl")   == 0);
                int is_lock = (nlen >= 5 && strcmp(fd.cFileName + nlen - 5, ".lock") == 0
                               && strcmp(fd.cFileName, ".cache.lock") != 0);
                if (is_bin || is_meta || is_cl || is_lock) {
                    char full[4096];
                    cache_path(full, sizeof(full), fd.cFileName);
                    UNLINK(full);
                }
            } while (FindNextFileA(hf, &fd));
            FindClose(hf);
        }
#else
        DIR *dp = opendir(CacheDir);
        if (dp) {
            struct dirent *de;
            while ((de = readdir(dp)) != NULL) {
                size_t nlen = strlen(de->d_name);
                int is_bin  = (nlen >= 4 && strcmp(de->d_name + nlen - 4, ".bin")  == 0);
                int is_meta = (nlen >= 5 && strcmp(de->d_name + nlen - 5, ".meta") == 0);
                int is_cl   = (nlen >= 3 && strcmp(de->d_name + nlen - 3, ".cl")   == 0);
                int is_lock = (nlen >= 5 && strcmp(de->d_name + nlen - 5, ".lock") == 0
                               && strcmp(de->d_name, ".cache.lock") != 0);
                if (is_bin || is_meta || is_cl || is_lock) {
                    char full[4096];
                    cache_path(full, sizeof(full), de->d_name);
                    UNLINK(full);
                }
            }
            closedir(dp);
        }
#endif
        if (write_line_atomic(verpath, MdxRev) == 0) {
            fprintf(stderr,
                "GPU kernel cache: rev %s%s — invalidated, will recompile\n",
                have ? "changed from " : "first session at ",
                have ? on_disk : MdxRev);
        } else {
            fprintf(stderr,
                "Warning: GPU kernel cache: cannot write %s — cache disabled this session\n",
                verpath);
            CacheEnabled = 0;
        }
    }

    lock_release(lk);
}

int gpu_kernel_cache_init(const char *mdxfind_rev) {
    if (CacheInited) return CacheEnabled ? 0 : -1;
    CacheInited = 1;

    if (!mdxfind_rev || !*mdxfind_rev) {
        fprintf(stderr,
            "Warning: GPU kernel cache: empty mdxfind rev — cache disabled\n");
        CacheEnabled = 0;
        return -1;
    }
    snprintf(MdxRev, sizeof(MdxRev), "%s", mdxfind_rev);

    if (derive_cache_dir() != 0) {
        fprintf(stderr,
            "Warning: MDXFIND_CACHE not set (or no directory component) — "
            "GPU kernel cache disabled (will JIT every session). "
            "Set MDXFIND_CACHE=/path/to/mdxfind.db to enable.\n");
        CacheEnabled = 0;
        return -1;
    }

    if (ensure_dir(CacheDir) != 0) {
        fprintf(stderr,
            "Warning: GPU kernel cache: cannot create %s (%s) — cache disabled\n",
            CacheDir, strerror(errno));
        CacheEnabled = 0;
        return -1;
    }

    CacheEnabled = 1;
    cache_version_check_and_invalidate();
    if (!CacheEnabled) return -1;

    fprintf(stderr, "GPU kernel cache: enabled at %s (rev %s)\n",
            CacheDir, MdxRev);
    return 0;
}

int gpu_kernel_cache_enabled(void) {
    return CacheInited && CacheEnabled;
}

/* Public form of cache_path(): build "<CacheDir><DIRSEP><name>" for a
 * caller that wants to drop a debug artifact next to the kernel cache.
 *
 * This exists so no other translation unit has to invent a writable
 * directory of its own. There is no portable fixed scratch location
 * across the platforms mdxfind targets -- /tmp does not exist on
 * Windows -- so the only correct root is the one the user named via
 * MDXFIND_CACHE. When the cache is disabled the answer is "nowhere",
 * and the caller is expected to skip the artifact entirely rather
 * than fall back to a guessed path.
 *
 * Returns 0 with `out` populated, or -1 (and out[0]=0) if the cache is
 * disabled, `name` is empty, or the joined path would not fit. */
int gpu_kernel_cache_path(char *out, size_t outlen, const char *name) {
    if (!out || outlen == 0) return -1;
    out[0] = '\0';
    if (!gpu_kernel_cache_enabled()) return -1;
    if (!name || !*name) return -1;
    int n = snprintf(out, outlen, "%s%c%s", CacheDir, DIRSEP_NATIVE, name);
    if (n <= 0 || n >= (int)outlen) { out[0] = '\0'; return -1; }
    return 0;
}

/* ============================================================
 * Per-entry: key derivation, store, load, evict
 * ============================================================ */

/* Compute the 24-hex-char cache key for the given inputs.
 *
 * Memo B B2 R3 mitigation: `defines_str` is hashed in alongside the
 * sources. Pass NULL to mean "no defines" -- in that case the chunk
 * is omitted entirely so the resulting key is bit-identical to the
 * pre-B2 key (existing cache entries do not need to be invalidated).
 * Pass "" to also produce the bit-identical key (zero-length string
 * contributes nothing to the SHA-256 transcript). */
static void compute_key(cl_uint n_sources, const char **sources,
                        const char *defines_str,
                        const char *device_name, const char *driver_version,
                        const char *cl_version, const char *mdx_rev,
                        char key_out[25]) {
    /* Upper bound: n_sources + 5 metadata chunks (was 4, +1 for defines_str). */
    enum { MAX_CHUNKS = 32 };
    const void *ptrs[MAX_CHUNKS];
    size_t      lens[MAX_CHUNKS];
    int         nc = 0;
    if ((cl_uint)MAX_CHUNKS - 5 < n_sources) {
        /* Should never happen in practice (we have 2-4 sources max). */
        n_sources = MAX_CHUNKS - 5;
    }
    for (cl_uint i = 0; i < n_sources; i++) {
        ptrs[nc] = sources[i];
        lens[nc] = strlen(sources[i]);
        nc++;
    }
    /* defines_str: only mix in if non-NULL AND non-empty. The key
     * stability rule (NULL/"" -> pre-B2-identical key) is what allows
     * shipping B2's cache-key change without invalidating existing
     * cache entries for non-template builds. */
    if (defines_str && defines_str[0] != '\0') {
        ptrs[nc] = defines_str;
        lens[nc] = strlen(defines_str);
        nc++;
    }
    ptrs[nc] = device_name;     lens[nc] = strlen(device_name);     nc++;
    ptrs[nc] = driver_version;  lens[nc] = strlen(driver_version);  nc++;
    ptrs[nc] = cl_version;      lens[nc] = strlen(cl_version);      nc++;
    ptrs[nc] = mdx_rev;         lens[nc] = strlen(mdx_rev);         nc++;

    unsigned char digest[32];
    sha256_chunks(ptrs, lens, nc, digest);
    hex_encode(digest, 12, key_out);   /* 12 bytes -> 24 hex chars */
}

/* Read entire file into a malloc'd buffer. Returns 0 on success and
 * sets *out_buf, *out_len. -1 on error. */
static int read_file_all(const char *path, void **out_buf, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return -1; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -1; }
    void *buf = malloc((size_t)sz);
    if (!buf) { fclose(fp); return -1; }
    size_t rd = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    if (rd != (size_t)sz) { free(buf); return -1; }
    *out_buf = buf;
    *out_len = (size_t)sz;
    return 0;
}

/* Parse a "key=value\n..." text into a value for the given key. Writes
 * up to outlen-1 bytes + NUL into out. Returns 0 on found, -1 on miss. */
static int meta_get_value(const char *meta, const char *key,
                          char *out, size_t outlen) {
    size_t klen = strlen(key);
    const char *p = meta;
    while (*p) {
        const char *eol = strchr(p, '\n');
        size_t llen = eol ? (size_t)(eol - p) : strlen(p);
        if (llen > klen + 1 && strncmp(p, key, klen) == 0 && p[klen] == '=') {
            size_t vlen = llen - klen - 1;
            if (vlen >= outlen) vlen = outlen - 1;
            memcpy(out, p + klen + 1, vlen);
            out[vlen] = 0;
            return 0;
        }
        if (!eol) break;
        p = eol + 1;
    }
    return -1;
}

/* Unlink both <key>.bin and <key>.meta. Logs to stderr. The <key>.lock
 * (if present) is intentionally left in place — it is the persistent
 * lock-target and never goes away outside cache-wide invalidation. */
static void evict_entry(const char *key, const char *reason) {
    char binp[4096], metp[4096];
    snprintf(binp, sizeof(binp), "%s%c%s.bin",  CacheDir, DIRSEP_NATIVE, key);
    snprintf(metp, sizeof(metp), "%s%c%s.meta", CacheDir, DIRSEP_NATIVE, key);
    UNLINK(binp);
    UNLINK(metp);
    fprintf(stderr, "GPU kernel cache: evicted %s (%s)\n", key, reason);
}

/* Try to load + verify + clCreateProgramWithBinary for `key`.
 * On success: returns the cl_program, *err_out = CL_SUCCESS.
 * On any failure: evicts the entry, returns NULL.
 * On miss (no file): returns NULL, *err_out = CL_INVALID_PROGRAM. */
static cl_program try_load(const char *key, cl_context ctx, cl_device_id dev,
                           const char *build_opts, cl_int *err_out) {
    char binp[4096], metp[4096];
    snprintf(binp, sizeof(binp), "%s%c%s.bin",  CacheDir, DIRSEP_NATIVE, key);
    snprintf(metp, sizeof(metp), "%s%c%s.meta", CacheDir, DIRSEP_NATIVE, key);

    if (ACCESS(binp, 0) != 0) {
        if (err_out) *err_out = CL_INVALID_PROGRAM;
        return NULL;
    }

    void *bin = NULL; size_t binlen = 0;
    if (read_file_all(binp, &bin, &binlen) != 0 || binlen == 0) {
        evict_entry(key, "binary file unreadable");
        if (err_out) *err_out = CL_INVALID_BINARY;
        return NULL;
    }

    /* Verify SHA-256 from .meta (if present). Missing meta is treated
     * as a load failure to keep .bin and .meta paired. */
    void *meta_buf = NULL; size_t meta_len = 0;
    if (read_file_all(metp, &meta_buf, &meta_len) != 0) {
        free(bin);
        evict_entry(key, "meta missing");
        if (err_out) *err_out = CL_INVALID_BINARY;
        return NULL;
    }
    /* Ensure NUL-terminated for meta_get_value. */
    char *meta_str = (char *)realloc(meta_buf, meta_len + 1);
    if (!meta_str) { free(bin); free(meta_buf); evict_entry(key, "oom on meta"); if (err_out) *err_out = CL_OUT_OF_HOST_MEMORY; return NULL; }
    meta_str[meta_len] = 0;
    meta_buf = meta_str;

    char stored_hex[65] = "";
    if (meta_get_value(meta_str, "binary_sha256", stored_hex, sizeof(stored_hex)) != 0
        || strlen(stored_hex) != 64) {
        free(bin); free(meta_buf);
        evict_entry(key, "meta missing binary_sha256");
        if (err_out) *err_out = CL_INVALID_BINARY;
        return NULL;
    }
    unsigned char stored_dig[32];
    if (hex_decode(stored_hex, stored_dig, 32) != 0) {
        free(bin); free(meta_buf);
        evict_entry(key, "meta sha256 hex malformed");
        if (err_out) *err_out = CL_INVALID_BINARY;
        return NULL;
    }
    free(meta_buf);

    unsigned char actual_dig[32];
    const void *bin_chunks[1] = { bin };
    size_t       bin_lens[1]  = { binlen };
    sha256_chunks(bin_chunks, bin_lens, 1, actual_dig);
    if (memcmp(stored_dig, actual_dig, 32) != 0) {
        free(bin);
        evict_entry(key, "binary sha256 mismatch");
        if (err_out) *err_out = CL_INVALID_BINARY;
        return NULL;
    }

    cl_int berr = CL_SUCCESS, err = CL_SUCCESS;
    const unsigned char *bin_ptr = (const unsigned char *)bin;
    cl_program prog = clCreateProgramWithBinary(ctx, 1, &dev,
                                                &binlen, &bin_ptr,
                                                &berr, &err);
    free(bin);
    if (err != CL_SUCCESS || berr != CL_SUCCESS || !prog) {
        if (prog) clReleaseProgram(prog);
        evict_entry(key, "clCreateProgramWithBinary rejected entry");
        if (err_out) *err_out = err;
        return NULL;
    }

    err = clBuildProgram(prog, 1, &dev, build_opts, NULL, NULL);
    if (err != CL_SUCCESS) {
        clReleaseProgram(prog);
        evict_entry(key, "clBuildProgram on cached binary failed");
        if (err_out) *err_out = err;
        return NULL;
    }

    if (err_out) *err_out = CL_SUCCESS;
    return prog;
}

/* After successful source-compile + clBuildProgram, store the binary
 * to <key>.bin + sidecar to <key>.meta, and write the concatenated kernel
 * source to <key>.cl for static inspection. The .cl write is advisory
 * (failure logs a warning but does not abort the store). */
static void store_entry(const char *key, cl_program prog, cl_device_id dev,
                        const char *device_name, const char *driver_version,
                        const char *cl_version, const char *full_src) {
    /* Get binary size + bytes for our (single) device. */
    size_t bin_size = 0;
    cl_int err = clGetProgramInfo(prog, CL_PROGRAM_BINARY_SIZES,
                                   sizeof(bin_size), &bin_size, NULL);
    if (err != CL_SUCCESS || bin_size == 0) {
        fprintf(stderr,
            "GPU kernel cache: store %s skipped (binary size 0 / err=%d)\n",
            key, err);
        return;
    }
    unsigned char *bin = (unsigned char *)malloc(bin_size);
    if (!bin) return;
    err = clGetProgramInfo(prog, CL_PROGRAM_BINARIES, sizeof(bin), &bin, NULL);
    if (err != CL_SUCCESS) {
        free(bin);
        fprintf(stderr,
            "GPU kernel cache: store %s skipped (CL_PROGRAM_BINARIES err=%d)\n",
            key, err);
        return;
    }

    /* Atomic write of .bin via .tmp + rename. */
    char binp[4096], binp_tmp[4096];
    snprintf(binp,     sizeof(binp),     "%s%c%s.bin",     CacheDir, DIRSEP_NATIVE, key);
    snprintf(binp_tmp, sizeof(binp_tmp), "%s%c%s.bin.tmp", CacheDir, DIRSEP_NATIVE, key);
    FILE *fp = fopen(binp_tmp, "wb");
    if (!fp) { free(bin); return; }
    size_t wr = fwrite(bin, 1, bin_size, fp);
    fflush(fp);
    fclose(fp);
    if (wr != bin_size) { UNLINK(binp_tmp); free(bin); return; }
    if (RENAME_REPL(binp_tmp, binp) != 0) { UNLINK(binp_tmp); free(bin); return; }

    /* Compute SHA-256 of the binary for .meta. */
    unsigned char dig[32];
    char dighex[65];
    const void *chunks[1] = { bin }; size_t clens[1] = { bin_size };
    sha256_chunks(chunks, clens, 1, dig);
    hex_encode(dig, 32, dighex);
    free(bin);

    /* Write .meta atomically. */
    char metp[4096], metp_tmp[4096];
    snprintf(metp,     sizeof(metp),     "%s%c%s.meta",     CacheDir, DIRSEP_NATIVE, key);
    snprintf(metp_tmp, sizeof(metp_tmp), "%s%c%s.meta.tmp", CacheDir, DIRSEP_NATIVE, key);
    fp = fopen(metp_tmp, "w");
    if (!fp) return;
    fprintf(fp,
        "key=%s\n"
        "mdxfind_rev=%s\n"
        "device=%s\n"
        "driver=%s\n"
        "cl_version=%s\n"
        "binary_size=%zu\n"
        "binary_sha256=%s\n",
        key, MdxRev, device_name, driver_version, cl_version, bin_size, dighex);
    fflush(fp);
    fclose(fp);
    if (RENAME_REPL(metp_tmp, metp) != 0) { UNLINK(metp_tmp); return; }

    /* Write .cl source dump atomically (debug artifact — non-fatal on failure). */
    if (full_src && full_src[0] != '\0') {
        char clp[4096], clp_tmp[4096];
        snprintf(clp,     sizeof(clp),     "%s%c%s.cl",     CacheDir, DIRSEP_NATIVE, key);
        snprintf(clp_tmp, sizeof(clp_tmp), "%s%c%s.cl.tmp.%d", CacheDir, DIRSEP_NATIVE, key,
                 (int)getpid());
        FILE *clp_fp = fopen(clp_tmp, "w");
        if (clp_fp) {
            size_t slen = strlen(full_src);
            size_t clwr = fwrite(full_src, 1, slen, clp_fp);
            fflush(clp_fp);
            fclose(clp_fp);
            if (clwr != slen || RENAME_REPL(clp_tmp, clp) != 0) {
                UNLINK(clp_tmp);
                fprintf(stderr,
                    "GPU kernel cache: warning: could not write source dump %s\n", clp);
            }
        } else {
            fprintf(stderr,
                "GPU kernel cache: warning: could not open source dump %s\n", clp_tmp);
        }
    }
}

/* ============================================================
 * Public: build (or load from cache) a program
 * ============================================================ */

/* tsfprintf() lives in mdxfind.c -- it prefixes "[T+ S.SSSs] " and serializes
 * stderr across threads.  Forward-declared here, as gpu_opencl.c does, rather
 * than pulling in mdxfind.h. */
extern void tsfprintf(FILE *fp, const char *fmt, ...)
    __attribute__((format(printf, 2, 3)));

/* Announce a SOURCE compile, and its completion.
 *
 * A cold JIT is slow and, until now, completely silent.  Measured on this
 * fixture with the phase-2 UTF-32 walker: 62.87 s on a GTX 1080 under OpenCL,
 * against 1.42 s (Apple M1) and 0.97 s (M2 Max) under Metal.  On the OpenCL
 * host it also lands INSIDE the dispatch's own busy= accounting, so the run
 * shows no output, no progress and a GPU pegged at 100% busy -- which reads as
 * a hang.  It has twice been chased as one.
 *
 * Only the source-compile paths call this.  A cache HIT returns from try_load()
 * without coming through here, so these lines appearing at all is itself the
 * signal that there was no usable cached binary -- normally because
 * MDXFIND_CACHE is unset, or because the key changed (a new kernel, driver or
 * revision).
 *
 * Duration is the difference of the two [T+ ] stamps.  No clock call is made
 * here on purpose: this file carries _WIN32 branches for the cross-build and
 * clock_gettime is not uniformly available across them, whereas tsfprintf
 * already works everywhere this file compiles. */
static void get_str_info(cl_device_id dev, cl_device_info what,
                         char *out, size_t outlen);

static void announce_compile(cl_uint n_sources, const char *const *sources,
                             cl_device_id dev)
{
    char dname[256] = "";
    size_t bytes = 0;
    cl_uint i;

    for (i = 0; i < n_sources; i++)
        if (sources[i]) bytes += strlen(sources[i]);
    get_str_info(dev, CL_DEVICE_NAME, dname, sizeof dname);

    tsfprintf(stderr,
        "GPU kernel: compiling %u source segment%s, %zu KB%s%s "
        "-- no cached binary, this can take a minute\n",
        (unsigned)n_sources, n_sources == 1 ? "" : "s",
        (bytes + 1023) / 1024,
        dname[0] ? " for " : "", dname[0] ? dname : "");
}

static void announce_compiled(cl_int err)
{
    if (err == CL_SUCCESS)
        tsfprintf(stderr, "GPU kernel: compile finished\n");
    else
        tsfprintf(stderr, "GPU kernel: compile FAILED (err=%d)\n", (int)err);
}

static void get_str_info(cl_device_id dev, cl_device_info what, char *out, size_t outlen) {
    out[0] = 0;
    clGetDeviceInfo(dev, what, outlen, out, NULL);
    out[outlen - 1] = 0;
}

static cl_program build_program_raw(
    cl_context ctx, cl_device_id dev,
    cl_uint n_sources, const char **sources,
    const char *build_opts,
    const char *defines_str,
    cl_int *err_out)
{
    cl_int err = CL_SUCCESS;
    cl_program prog = NULL;

    /* ---- -D injection: the single OpenCL point (2026-09-11) ------------
     *
     * RULE_BUF_MAX -- the rule-walker scratch size -- must reach EVERY
     * program built from these sources, not just the rules kernels: the
     * unified template and five algorithm cores (md4, sha1dru, sha256,
     * md6256, md5_core) all reference RULE_BUF_LIMIT, which derives from it.
     * All 67 build sites funnel through here, so injecting once covers them
     * and a 68th cannot forget it.  The value comes from ONE host constant,
     * GPU_RULES_WALKER_BUF_ELEMS in gpujob.h, itself 2x the input-word gate.
     *
     * Folded into defines_str as well as build_opts ON PURPOSE: defines_str
     * feeds compute_key(), so changing the constant changes the cache key and
     * a stale cached binary built at the old size cannot be loaded.  Without
     * that, lowering the size would silently keep running yesterday's kernel.
     *
     * The kernels keep #ifndef fallbacks, which are reached only by
     * out-of-band compiles (gpu_rules_test.c, a standalone clang check).
     * Truncation here would silently drop the -D and produce a kernel with a
     * 40960-element buffer against a host that gates input at 1024, so it is
     * fatal rather than clamped.  Longest build_opts in the tree is 80 bytes.
     */
    char _opts_inj[512];
    char _defs_inj[512];
    {
        /* U32_BUF_ELEMS rides the SAME injection for the same reasons.  It
         * is the UTF-32 walker's element count, and an element there is a
         * uint32 -- so the same count costs 4x the private memory and it must
         * be tunable INDEPENDENTLY of RULE_BUF_MAX.  Default is
         * GPU_RULES_WALKER_BUF_ELEMS, which gives correctness parity with the
         * byte walker (2x the input-word gate, so a duplication verb on a
         * full-length word still fits).
         *
         * Folded into defines_str as well as build_opts, so the value is part
         * of the kernel-cache key: a binary built at a different size cannot be
         * silently reloaded.  That mattered when the size was a variable and it
         * still matters across builds. */
        /* U32_BUF_ELEMS is a COMPILE-TIME constant, not a dial.  It was
         * briefly overridable by MDXFIND_GPU_U32_BUF_ELEMS while the size was
         * being chosen; 2048 is the answer and the override is gone, because
         * MDXFIND_CACHE is the only environment input mdxfind takes and this is
         * the knob with a real consequence -- the UTF-32 walker's element is a
         * uint32, so the same element count costs 4x the private memory, and a
         * measured 6.0-6.5x per-thread against the byte walker.  A value that
         * decides occupancy should not be settable from the environment.
         *
         * 2048 is chosen for CORRECTNESS PARITY, not for memory: the input-word
         * gate is GPU_RULES_MAX_INPUT_LEN = 1024 BYTES, a 1024-byte UTF-8 word
         * is at most 1024 codepoints, and the byte walker's buffer is 2x its
         * gate so a duplication verb on a full-length word still fits.  At 1024
         * elements it would not, and `d`/`f`/`p` on a long word would become a
         * defined-behaviour divergence from the CPU. */
        int u32_elems = (int)GPU_RULES_WALKER_BUF_ELEMS;
        /* A placeholder run (gpujob.h GPU_CAND_MAX): every template build
         * takes the segment program; fixed for the run, and part of the
         * cache key like the two above.  Inert in sources without it. */
        char seg_o[96] = "", seg_d[96] = "";
        if (gpu_seg_run) {
            snprintf(seg_o, sizeof seg_o,
                     " -D GPU_TEMPLATE_HAS_SEGS=1 -D GPU_SEG_CAND_CAP=%d "
                     "-D GPU_SEG_RULE_LIMIT=%d", GPU_CAND_MAX, GPU_RULE_CPU_LIMIT);
            snprintf(seg_d, sizeof seg_d,
                     ",GPU_TEMPLATE_HAS_SEGS=1,GPU_SEG_CAND_CAP=%d,"
                     "GPU_SEG_RULE_LIMIT=%d", GPU_CAND_MAX, GPU_RULE_CPU_LIMIT);
        }
        int n1 = snprintf(_opts_inj, sizeof _opts_inj,
                          "%s%s-D RULE_BUF_MAX=%d -D U32_BUF_ELEMS=%d%s",
                          build_opts ? build_opts : "",
                          (build_opts && *build_opts) ? " " : "",
                          (int)GPU_RULES_WALKER_BUF_ELEMS, u32_elems, seg_o);
        int n2 = snprintf(_defs_inj, sizeof _defs_inj,
                          "%s%sRULE_BUF_MAX=%d,U32_BUF_ELEMS=%d%s",
                          defines_str ? defines_str : "",
                          (defines_str && *defines_str) ? "," : "",
                          (int)GPU_RULES_WALKER_BUF_ELEMS, u32_elems, seg_d);
        if (n1 < 0 || n1 >= (int)sizeof _opts_inj ||
            n2 < 0 || n2 >= (int)sizeof _defs_inj) {
            fprintf(stderr,
                "FATAL: %s:%d RULE_BUF_MAX / U32_BUF_ELEMS -D injection truncated "
                "(build_opts=%d defines=%d, caps %zu/%zu). A dropped -D would "
                "build the kernel at its fallback buffer size against a host "
                "that gates input at %d.\n",
                __FILE__, __LINE__, n1, n2,
                sizeof _opts_inj, sizeof _defs_inj,
                (int)GPU_RULES_MAX_INPUT_LEN);
            exit(1);
        }
        build_opts  = _opts_inj;
        defines_str = _defs_inj;
    }

    /* Disabled-cache path: plain compile-from-source. Caller checks
     * *err_out and pulls the build log from `prog` on non-CL_SUCCESS. */
    if (!gpu_kernel_cache_enabled()) {
        prog = clCreateProgramWithSource(ctx, n_sources, sources, NULL, &err);
        if (!prog) { if (err_out) *err_out = err; return NULL; }
        announce_compile(n_sources, sources, dev);
        err = clBuildProgram(prog, 1, &dev, build_opts ? build_opts : "", NULL, NULL);
        announce_compiled(err);
        if (err_out) *err_out = err;
        return prog;
    }

    /* Cache-enabled path. Compute key + names. */
    char device_name[256] = "", driver_version[128] = "", cl_version[128] = "";
    get_str_info(dev, CL_DEVICE_NAME,    device_name,    sizeof(device_name));
    get_str_info(dev, CL_DRIVER_VERSION, driver_version, sizeof(driver_version));
    get_str_info(dev, CL_DEVICE_VERSION, cl_version,     sizeof(cl_version));

    char key[25];
    compute_key(n_sources, sources, defines_str,
                device_name, driver_version, cl_version,
                MdxRev, key);

    /* Phase 1: lock-free cache load attempt (warm path). */
    prog = try_load(key, ctx, dev, build_opts ? build_opts : "", &err);
    if (prog) {
        if (err_out) *err_out = CL_SUCCESS;
        return prog;
    }

    /* Phase 2: cache miss (or failure-evicted). Take per-entry lock,
     * recheck (a peer may have just finished compiling), and either
     * load-or-compile.
     *
     * Lock target is <key>.lock — a dedicated never-unlinked sentinel
     * file. Using .meta would have a subtle race: store_entry's atomic
     * rename of .meta orphans the lock holder's fd onto the old inode
     * while peers see the new inode at the same path, so flocks would
     * land on different inodes and not serialize. .lock dodges this. */
    char lockp[4096];
    snprintf(lockp, sizeof(lockp), "%s%c%s.lock", CacheDir, DIRSEP_NATIVE, key);
    int lk = lock_acquire(lockp);
    if (lk < 0) {
        /* Couldn't lock — fall through to source compile without storing. */
        fprintf(stderr,
            "GPU kernel cache: lock %s failed — compiling without cache update\n",
            lockp);
        prog = clCreateProgramWithSource(ctx, n_sources, sources, NULL, &err);
        if (!prog) { if (err_out) *err_out = err; return NULL; }
        announce_compile(n_sources, sources, dev);
        err = clBuildProgram(prog, 1, &dev, build_opts ? build_opts : "", NULL, NULL);
        announce_compiled(err);
        if (err_out) *err_out = err;
        return prog;
    }

    /* Inside lock: recheck. */
    cl_int recheck_err = CL_SUCCESS;
    prog = try_load(key, ctx, dev, build_opts ? build_opts : "", &recheck_err);
    if (prog) {
        lock_release(lk);
        if (err_out) *err_out = CL_SUCCESS;
        return prog;
    }

    /* We're the compiler. Source-compile + store. */
    prog = clCreateProgramWithSource(ctx, n_sources, sources, NULL, &err);
    if (!prog) {
        lock_release(lk);
        if (err_out) *err_out = err;
        return NULL;
    }
    announce_compile(n_sources, sources, dev);
    err = clBuildProgram(prog, 1, &dev, build_opts ? build_opts : "", NULL, NULL);
    announce_compiled(err);
    if (err == CL_SUCCESS) {
        /* Concatenate all source segments for the .cl debug dump. */
        size_t total_src_len = 0;
        for (cl_uint si = 0; si < n_sources; si++)
            total_src_len += strlen(sources[si]);
        char *full_src = (char *)malloc(total_src_len + 1);
        if (full_src) {
            full_src[0] = '\0';
            for (cl_uint si = 0; si < n_sources; si++)
                strcat(full_src, sources[si]);
        }
        store_entry(key, prog, dev, device_name, driver_version, cl_version,
                    full_src ? full_src : "");
        free(full_src);
    }
    lock_release(lk);
    if (err_out) *err_out = err;
    return prog;
}

/* ---- A kernel that does not build is FATAL (2026-11-15) -----------
 *
 * Every OpenCL program in mdxfind is built through here, so this is the one
 * point where a build failure can be made impossible to ignore.  Callers used
 * to get NULL back and decide for themselves; most "decided" to fall back --
 * to the legacy MD5 kernel (an NTLMH batch on fglrx was hashed as MD5: 1 line
 * of 830, exit 0), to the slow MD5 template, to the CPU, or by disabling the
 * device.  Each of those is a clean-looking run that computed the wrong thing
 * or nothing.  There is no recoverable build failure: the source is ours and
 * fixed, so a program that does not build today will not build on retry.
 *
 * The caller's file:line and function name arrive through the macros in
 * gpu_kernel_cache.h; the function name says which kernel (e.g.
 * gpu_opencl_template_compile_ntlmh).
 *
 * A vendor compiler can also END THE PROCESS itself: LLVM's
 * report_fatal_error ("LLVM ERROR: Cannot select ...") calls exit(1) from
 * inside clBuildProgram, so control never returns here.  build_site (per
 * thread, since devices compile in parallel) records what is being built and
 * an atexit handler names it, so that case also leaves a file:line behind.
 *
 * A vendor compiler can also CRASH inside clBuildProgram (fglrx 1573.4:
 * SIGSEGV in aclCompile, SIGABRT under -cl-opt-disable; see
 * bugs/AMD-fglrx-compiler-bugs.md).  Ruling 2026-11-18: any of these means
 * the kernel cannot work on that GPU.  It is an "OpenCL compiler failure",
 * fatal, carrying whatever the compiler said, and the user bypasses that GPU
 * for that algorithm with -G.  The signal handler below turns a crash into
 * that message.  It is installed once and stays installed; a signal raised
 * while no build is in progress gets the previous disposition back and is
 * re-delivered, so an ordinary crash still dumps core as before. */
#define CC_FAIL_HINT \
    "This GPU cannot run this kernel; bypass it for this algorithm with -G.\n"
static __thread const char *build_site_file;
static __thread int         build_site_line;
static __thread const char *build_site_func;
static __thread cl_device_id build_site_dev;
static pthread_once_t build_site_once = PTHREAD_ONCE_INIT;

static void build_site_atexit(void)
{
    char host[256], dname[256];
    if (!build_site_file) return;
    mdx_gethostname(host, sizeof host);
    get_str_info(build_site_dev, CL_DEVICE_NAME, dname, sizeof dname);
    fflush(stdout);
    fprintf(stderr,
        "FATAL: OpenCL compiler failure: %s:%d (%s): the OpenCL compiler for "
        "%s on %s ended the process inside clBuildProgram; its own message, "
        "if any, is above. " CC_FAIL_HINT,
        build_site_file, build_site_line, build_site_func, dname, host);
    fflush(stderr);
}

#ifndef _WIN32
#include <signal.h>
/* The message is formatted BEFORE the build, because a signal handler may
 * not call stdio.  Per thread, since devices compile in parallel.  A crash
 * on some other thread (one the compiler made itself) while any build is in
 * progress gets the generic form. */
static __thread volatile sig_atomic_t build_site_armed;
static __thread char build_site_msg[1024];
static volatile sig_atomic_t build_site_active;
static const int build_site_sigs[4] = { SIGSEGV, SIGBUS, SIGILL, SIGABRT };
static struct sigaction build_site_old[4];

static void build_site_write(const char *s)
{
    size_t n = strlen(s);
    while (n > 0) {
        ssize_t w = write(2, s, n);
        if (w <= 0) return;
        s += w; n -= (size_t)w;
    }
}

static void build_site_signal(int sig)
{
    int i;
    if (build_site_armed || build_site_active > 0) {
        char num[8]; int k = 0, v = sig, d = 100;
        for (; d > 0; d /= 10) if (v >= d || k || d == 1) num[k++] = (char)('0' + (v / d) % 10);
        num[k] = 0;
        build_site_write(build_site_armed ? build_site_msg
            : "FATAL: OpenCL compiler failure: the OpenCL compiler crashed "
              "while a kernel was being built");
        build_site_write(" (signal ");
        build_site_write(num);
        build_site_write(") inside clBuildProgram; its own message, if any, "
                         "is above. " CC_FAIL_HINT);
        _exit(1);
    }
    for (i = 0; i < 4; i++)
        if (build_site_sigs[i] == sig) sigaction(sig, &build_site_old[i], NULL);
    raise(sig);   /* pending until return; a fault re-faults under the old disposition */
}

static void build_site_arm(void)
{
    char host[256], dname[256];
    mdx_gethostname(host, sizeof host);
    get_str_info(build_site_dev, CL_DEVICE_NAME, dname, sizeof dname);
    snprintf(build_site_msg, sizeof build_site_msg,
        "FATAL: OpenCL compiler failure: %s:%d (%s): the OpenCL compiler for "
        "%s on %s crashed",
        build_site_file, build_site_line, build_site_func, dname, host);
    __sync_fetch_and_add(&build_site_active, 1);
    build_site_armed = 1;
}

static void build_site_disarm(void)
{
    build_site_armed = 0;
    __sync_fetch_and_sub(&build_site_active, 1);
}
#else
static void build_site_arm(void) {}
static void build_site_disarm(void) {}
#endif

static void build_site_register(void)
{
    atexit(build_site_atexit);
#ifndef _WIN32
    {
        struct sigaction sa;
        int i;
        memset(&sa, 0, sizeof sa);
        sa.sa_handler = build_site_signal;
        sigemptyset(&sa.sa_mask);
        for (i = 0; i < 4; i++)
            if (sigaction(build_site_sigs[i], &sa, &build_site_old[i]) != 0) {
                fprintf(stderr, "FATAL: %s:%d sigaction(%d) failed: %s\n",
                        __FILE__, __LINE__, build_site_sigs[i], strerror(errno));
                exit(1);
            }
    }
#endif
}

cl_program gpu_kernel_cache_build_program_at(
    cl_context ctx, cl_device_id dev,
    cl_uint n_sources, const char **sources,
    const char *build_opts,
    const char *defines_str,
    cl_int *err_out,
    const char *file, int line, const char *func)
{
    cl_int err = CL_SUCCESS;
    cl_program prog;

    pthread_once(&build_site_once, build_site_register);
    build_site_file = file; build_site_line = line;
    build_site_func = func; build_site_dev  = dev;
    build_site_arm();
    prog = build_program_raw(ctx, dev, n_sources, sources, build_opts,
                             defines_str, &err);
    build_site_disarm();
    build_site_file = NULL;
    if (prog && err == CL_SUCCESS) {
        if (err_out) *err_out = CL_SUCCESS;
        return prog;
    }

    {
        char host[256], dname[256];
        size_t logsz = 0;
        char *log = NULL;
        mdx_gethostname(host, sizeof host);
        get_str_info(dev, CL_DEVICE_NAME, dname, sizeof dname);
        if (prog &&
            clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL,
                                  &logsz) == CL_SUCCESS && logsz > 0 &&
            (log = (char *)malloc(logsz + 1)) != NULL) {
            if (clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, logsz,
                                      log, NULL) != CL_SUCCESS)
                log[0] = 0;
            log[logsz] = 0;
        }
        fflush(stdout);
        fprintf(stderr,
            "FATAL: OpenCL compiler failure: %s:%d (%s): OpenCL kernel build "
            "failed on %s, host %s: %s err=%d, defines \"%s\", options \"%s\". "
            "Build log:\n%s\n" CC_FAIL_HINT,
            file, line, func, dname, host,
            prog ? "clBuildProgram" : "clCreateProgramWithSource", (int)err,
            defines_str ? defines_str : "", build_opts ? build_opts : "",
            log && log[0] ? log : "(empty)");
        fflush(stderr);
        exit(1);
    }
}
