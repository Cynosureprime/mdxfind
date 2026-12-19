/*
 * gpu_opencl.c — OpenCL GPU acceleration for mdxfind
 *
 * Cross-vendor: NVIDIA, AMD, Intel, Apple (via OpenCL compatibility).
 * Kernel source compiled at runtime via clCreateProgramWithSource.
 */

#if defined(OPENCL_GPU)

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include "opencl_dynload.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <pthread.h>
#include <sys/stat.h>   /* mkdir() — dynsize cache I/O (2026-05-09) */
#include <unistd.h>     /* unlink() — dynsize cache atomic write */
#include <errno.h>      /* strerror() — Phase 1a kernel A1 trace dump (2026-05-20) */
#include "gpu_opencl.h"
#include "gpu_kernel_cache.h"
#include "../mdxhost.h" /* mdx_gethostname() -- gethostname() is Winsock-only on Windows */
#include "job_types.h"
#include "gpujob.h"
#include "yarn.h"      /* launch()/join() for parallel device init (Memo C) */
#include "gpu_debug.h" /* GPU_DEBUG_FPRINTF -- compile-time gated on -DMDXFIND_GPU_DEBUG */
/* Phase 4 sub-phase 4a.1 (2026-05-21): hx codegen includes for the
 * production e347 dispatch path. Used by gpu_opencl_kernelb_codegen_kernel
 * lazy-init helper below to look up the hx_spec_entry, drive the walker,
 * and build through gpu_kernel_cache_build_program_ex. */
#include "../codegen/hx_spec.h"
#include "../codegen/hx_spec_entry.h"
#include "../codegen/hx_gen.h"   /* the generic hx walker's dialect */
#include "../codegen/hx_walker.h"
/* Sub-phase 5a.5 (2026-05-22): family admit-predicate helper. Used by
 * gpu_opencl_kernelb_dispatch_proto early gate to accept the seven 5a
 * MAKE_MD5PASS family JOB enums (e122/e159/e161/e163/e165/e167/e169)
 * alongside JOB_MD5MD5SALT. */
#include "gpu_codegen_eligible.h"


/* malloc_pinned() lives in mdxfind.c -- page-aligned + mlock helper for
 * GPU-upload host buffers. We don't pull in mdxfind.h (would drag the
 * whole world) so just forward-declare. Free-able with free() because the
 * underlying allocation is posix_memalign on POSIX and _aligned_malloc on
 * Windows; current callers (mdxfind.c) never free pinned buffers since
 * they live for the process lifetime, and B1 follows the same convention. */
extern void *malloc_pinned(size_t size, const char *reason);

/* tsfprintf() lives in mdxfind.c — startup-phase diagnostic stderr emit
 * with "[T+ S.SSSs] " prefix and thread-safe serialization. Forward-
 * declared here so we can timestamp init-phase events (kernel build,
 * compact-table upload, rule-program upload, overflow upload, selftest,
 * first dispatch, hashes_shown alloc) without pulling in mdxfind.h. */
extern void tsfprintf(FILE *fp, const char *fmt, ...)
    __attribute__((format(printf, 2, 3)));

/* ---- Multi-GPU device state ---- */
#define MAX_GPU_DEVICES 64
/* gpu_dispatch_mask_size[] is sized by GPUJOB_MAX_DEVS in gpujob.h, which the
 * replay indexes with the same device slot this file writes.  The two caps must
 * not drift, and a drift would be an out-of-bounds write on a large rig rather
 * than anything visible on a one-GPU desk. */
#if MAX_GPU_DEVICES > GPUJOB_MAX_DEVS
#error "MAX_GPU_DEVICES exceeds GPUJOB_MAX_DEVS (gpujob.h)"
#endif

/* ============================================================
 * Dynamic-sizer prototype (2026-05-09)
 * ============================================================
 *
 * Per-(GPU, kern_template_phase0_md5salt) feedback-loop control of
 *   - SALT_BATCH (compile-time, baked into kernel via -DSALT_BATCH=N)
 *   - salts_per_page (host-side outer-loop step)
 *
 * Always on. When MDXFIND_SPP is set, the feedback loop is bypassed (user
 * has pinned the value). The state lives only for the run: nothing is read
 * from or written to disk (2026-12-01, see dynsize_ensure_loaded).
 *
 * Modes 0-4 and 7 (e31, e350, e541, e542, e367, e347): the gate is on the
 * op AND `kern == d->kern_template_phase0_md5salt`.  e367 (mode 4) is tuned
 * by its own entry, dynsize_e367, because its per-pair work is ~2x the
 * others'.  Modes 5/6 (HMAC-MD5 KSALT/KPASS) share the kernel and stay
 * excluded.
 *
 * Spec: ~/.claude/projects/-Users-dlr-src-mdfind/memory/project_dynamic_spp_sizing_design.md
 *
 * Cache cadence: atexit ONLY (prototype). SIGKILL/TDR/OOM lose up to
 * N dispatches of learning. Acceptable for prototype.
 *
 * Deferred from this prototype:
 *   - N exploration (sticky N, design memo §5.3)
 *   - Cache invalidation rules (binary_rev / kernel_cache_key cross-check)
 *   - Multi-GPU separate cache entries for `multi_active` mode
 */
struct dynsize_entry {
    /* Active state (cold-loaded from cache or seeded on first dispatch) */
    uint32_t current_N;            /* SALT_BATCH bake-in value */
    uint32_t current_spp;          /* salts_per_page host-side step */
    uint32_t spp_cap_observed;     /* upper cliff guard, learned per-session */
    uint32_t initialized;          /* 0 = need cold start, 1 = active */

    /* Telemetry / control */
    double   ema_mhz;
    double   prev_window_ema_mhz;
    uint32_t convergence_count;
    uint32_t plateau_streak;
    double   loop_weight;

    /* Salt-retirement detection (see design memo §5.4) */
    uint64_t prev_nsalts_active;

    /* Death-spiral defense (2026-05-20 rev 1.181 refinement of the 17x
     * Pascal cold-start fix): per-session count of hard_wall_halve /
     * cliff_halve actions taken. Capped at DYNSIZE_MAX_HALVES_PER_SESSION
     * to prevent runaway halving from cratering spp to MIN. Not persisted
     * to cache — always starts at 0 on each session. */
    uint32_t halves_this_session;
};

/* dynsize control parameters (design memo §5.2) */
#define DYNSIZE_LOOP_WEIGHT_INIT     1.0
#define DYNSIZE_LOOP_WEIGHT_FLOOR    0.05
#define DYNSIZE_LOOP_WEIGHT_DECAY    0.99
#define DYNSIZE_EMA_ALPHA_MIN        0.05
#define DYNSIZE_EMA_ALPHA_MAX        0.5
#define DYNSIZE_SPP_GROW_FACTOR      1.5
#define DYNSIZE_SPP_SHRINK_FACTOR    1.5
#define DYNSIZE_SPP_MIN              64u
#define DYNSIZE_SPP_MAX              65536u
#define DYNSIZE_TARGET_WALL_NS       500000000ULL   /* 500 ms soft target */
#define DYNSIZE_HARD_WALL_NS         2000000000ULL  /* 2  s hard ceiling */
#define DYNSIZE_CLIFF_RATIO          0.5
#define DYNSIZE_PLATEAU_RATIO        0.01
#define DYNSIZE_PLATEAU_SETTLE       5
#define DYNSIZE_CLIFF_GUARD_COUNT    10  /* min convergence before cliff fires */
#define DYNSIZE_MAX_HALVES_PER_SESSION 3 /* runaway-halve cap per session (rev 1.181) */
#define DYNSIZE_SALT_RETIRE_DROP     0.20 /* >20% nsalts drop = workload shift */

/* dynsize forward declarations */
struct gpu_device;
static int      dynsize_is_enabled(void);
static int      dynsize_spp_pinned(void);
static int      dynsize_verbose(void);
static void     dynsize_compute_device_uuid(struct gpu_device *d, char *out, size_t outlen);
static void     dynsize_ensure_loaded(struct gpu_device *d, int dev_idx);
static uint32_t dynsize_compile_time_N(struct gpu_device *d, int dev_idx);
static void tpl_kernel_report(cl_kernel k, cl_device_id dev, int dev_idx,
                              const char *name);   /* occupancy diagnostic */

struct gpu_device {
    cl_context       ctx;
    cl_command_queue  queue;
    cl_program        prog;           /* selftest program (common only) */
    cl_program        fam_prog[FAM_COUNT]; /* per-family compiled programs */
    cl_device_id      dev;
    char              name[256];
    int               max_batch;     /* per-device batch limit (words per dispatch) */
    int               max_dispatch;  /* max work items per dispatch (0 = unlimited) */

    /* Compact table (read-only, uploaded once) */
    cl_mem b_compact_fp, b_compact_idx;
    cl_mem b_hash_data, b_hash_data_off, b_hash_data_len;
    /* P1 BF prefilter (2026-12-04): cache-resident bitmap keyed on the first
     * 128 digest bits; built in gpu_opencl_set_compact_table, read only by the
     * standalone bruteforce_phase0 kernel. bf_pf_mask == 0 => filter disabled
     * (probe every candidate); b_bf_prefilter is always a valid buffer so the
     * arg is always bindable. */
    cl_mem   b_bf_prefilter;
    cl_uint  bf_pf_mask;
    /* Save slots for the self-test table swap (mirror st_fp/st_idx/...): the
     * prefilter bitmap must track whichever compact table is bound. */
    cl_mem   st_bf_prefilter;
    cl_uint  st_bf_pf_mask;

    /* On-GPU dedup buffer for the rules-engine path. Allocated alongside
     * the compact table (size = hash_data_count + overflow_count uint slots),
     * zero-initialized at session start, persists across dispatches.
     * Per-target cracked-flag: kernel atomic_inc's hashes_shown[idx]; only
     * the lane that observes the prior value 0 actually emits a hit.
     * Repeat hits on already-cracked targets drop on-GPU. Theory #1 from
     * mdx-architect's 2026-04-30 7-theory analysis. */
    cl_mem b_hashes_shown;
    size_t hashes_shown_count;   /* slot count (== hash_data_count + overflow_count) */

    /* Salt buffers (updated per-snapshot) */
    cl_mem b_salt_data, b_salt_off, b_salt_len;
    size_t salt_data_cap;
    size_t salt_off_cap;
    int salts_count;

    /* Overflow (uploaded once) */
    cl_mem b_overflow_keys, b_overflow_hashes, b_overflow_offsets, b_overflow_lengths;

    /* Per-dispatch buffers */
    cl_mem b_hits, b_hit_count;
    cl_mem b_hexhashes, b_hexlens, b_params;
    size_t hexhash_cap, hexlens_cap;
    uint32_t *h_hits;    /* host-side hit buffer, grown by ocl_hits_reserve */
    size_t    h_hits_cap;/* records h_hits (and gpu_dispatch_hit_salt) hold */

    /* Memo B Phase B7.1-B7.5/B7.8: multi-position prepend+append mask
     * charsets for the template_phase0 kernel. Sized for up to
     * MASK_POS_CAP=16 prepend + 16 append = 32 total positions × 256
     * bytes = 8192 bytes (B7.8 lift; pre-B7.8 was 8+8=4096 bytes).
     * Layout follows the SLAB-PATH CONVENTION (gpu_kernels.cl
     * md5_mask_batch / gpu_mask_desc): rows [0..n_prepend) hold prepend
     * charsets, rows [n_prepend..n_prepend+n_append) hold append charsets.
     * Bound as the 15th kernel arg to template_phase0; the kernel
     * decomposes mask_idx into prepend_idx*append_combos+append_idx,
     * then per-position via successive divmod (last position innermost
     * within each section) and reads one byte per position from
     * mask_charsets[row * 256 + pidx_i].
     *
     * Allocated lazily in gpu_opencl_set_mask when a B7-eligible mask
     * configuration is detected; persists thereafter. When no mask is
     * active, the buffer holds a sentinel (4096 bytes of 0x00) so kernel
     * reads are well-defined; the kernel's (n_prepend>=1 || n_append>=1)
     * gate prevents any actual read of sentinel bytes.
     *
     * B7.1 single-position append: only row 0 populated, n_append==1.
     * B7.2 multi-position append (n_prepend==0): rows [0..n_append).
     * B7.3 single-position prepend: only row 0 populated, n_prepend==1.
     * B7.4 multi-position prepend (n_append==0): rows [0..n_prepend).
     * B7.5 combined: rows [0..n_prepend) prepend, [n_prepend..) append.
     * B7.6 user-defined classes: same layout, charset bytes from -1/-2/...
     * B7.8 cap lift: MASK_POS_CAP 8 -> 16 per side; buffer 4096 -> 8192
     *      bytes; mask_sizes 16 -> 32 uints. Same layout, larger bound.
     *
     * Backward-compat with B7.2: when n_prepend==0, append rows are at
     * [0..n_append) — bit-identical to B7.2's packing. Buffer sizing
     * grew from 2048 (8*256) to 4096 (16*256) bytes at B7.5, then to
     * 8192 (32*256) bytes at B7.8; the kernel's sentinel-allocation in
     * dispatch also grew to match. */
    cl_mem b_template_mask_charsets;
    cl_mem b_seg_ovf;          /* placeholder overflow counter (gpu_mask_seg.inc) */
    /* B7.2-B7.5/B7.8: per-position charset sizes. 32 uints (B7.8 lift
     * from 16); only the first (n_prepend + n_append) entries are valid.
     * Bound as the 16th kernel arg to template_phase0; the kernel reads
     * mask_sizes[i] inside the decomposition loop to know each position's
     * modulus. Sentinel allocation when no mask is active: 32 ones (so
     * any stray read produces psize==1, divmod loop terminates safely). */
    cl_mem b_template_mask_sizes;


    /* Memo B B1 (2026-05-04): coalesced rules-engine dispatch payload.
     *
     * b_dispatch_payload is ONE cl_mem holding {OCLParams params,
     * uint hit_count, uint word_offset[num_words], uchar packed_words[]}.
     * Layout offsets are deterministic from params.num_words; see the
     * payload comment in gpu_template.cl.
     *
     * h_dispatch_payload is the matching pinned host staging buffer
     * (malloc_pinned -- posix_memalign + mlock). The dispatch function
     * memcpy's params/word_offset/packed_buf into it, zeros the
     * hit_count word, then issues ONE clEnqueueWriteBuffer.
     *
     * Sizing: max payload = 128 (params) + 4 (hit_count)
     *                     + GPUBATCH_RULES_WOFF_SIZE (16384*4 = 64 KiB)
     *                     + GPUBATCH_RULES_PACKED_SIZE (16384*256 = 4 MiB)
     *                     ~= 4.06 MiB. Allocated lazily on first dispatch
     * with the ceiling sizing; never grown after.
     *
     * REPLACES the per-dispatch sequence in dispatch_md5_rules of:
     *   write b_packed_buf + write b_chunk_index + write b_params + write b_hit_count
     * = 4 host->GPU writes / dispatch.
     *
     * Per project_gpu_pcie_baseline_20260427.md, each clEnqueueWriteBuffer
     * pays a SUBMIT->START tax (~2.3 ms PCIe 3.0; ~50 us PCIe 4.0). One
     * write reclaims 3 of those per dispatch -- ~7 ms PCIe 3.0, ~150 us
     * PCIe 4.0. Pinning of the host source is preserved: the malloc_pinned
     * staging buffer matches the pattern the baseline numbers were
     * measured against.
     *
     * b_params / b_hit_count stay allocated for the paths that still bind
     * them.  (The packed-buffer pair and the env-gated validator that last
     * used it were removed 2026-11-15.) */
    cl_mem   b_dispatch_payload;
    size_t   dispatch_payload_cap;
    void    *h_dispatch_payload;
    size_t   h_dispatch_payload_cap;

    /* Phase 0/1 GPU rule expansion engine. The rule program (compiled
     * bytecode for the GPU-eligible subset of rules) is uploaded once
     * via gpu_opencl_set_rules() at session start; per-dispatch only
     * needs to upload the words batch. global_size = n_words * n_rules;
     * the kernel emits hits with (word_idx, rule_idx) for host replay. */
    /* (prog_md5_rules, compiled per device for kernels nothing dispatched,
     * and the env-gated md5_rules validator were removed 2026-11-15.) */
    int        u32_rules_uploaded;   /* combined program uploaded to this device */
    cl_mem     b_u32_case_tab;       /* the two 1:1 case tables, concatenated.
                                      * __global, not __constant: 26,048 bytes
                                      * of constant data put the rules program
                                      * 13 KB past NVIDIA's 64 KB bank and
                                      * ptxas refused the build. */

    /* Memo B B2 template path, and since B5 the only path for MD5.
     * Same kernel signature as the legacy md5_rules_phase0 it displaced,
     * so the dispatch_md5_rules call site just resolves a different
     * cl_kernel handle and leaves all the kernel-arg setup unchanged. See project_memo_b_dispatch_template.md
     * §3 (template body) and §4 (rollout path).
     *
     * Cache key (R3 mitigation): built via gpu_kernel_cache_build_-
     * program_ex with defines_str = "HASH_WORDS=4,HASH_BLOCK_BYTES=64"
     * so future SHA-1 / SHA-256 / SHA-512 instantiations of the same
     * source text produce distinct cache entries. */
    cl_program prog_template;
    cl_kernel  kern_template_phase0;
    /* Phase 1.9 Tranche A1 (2026-05-10): MD5 brute-force fast-path
     * template instantiation. Parallel to prog_template /
     * kern_template_phase0 (slow path MD5) — selected at dispatch time
     * when bf_fast_eligible is set on the jobg slot (unsalted JOB_MD5,
     * Numrules <= 1, append-only mask, napp in [1,8]) unless
     * MDXFIND_GPU_FAST_DISABLE=1 forces the slow path. Built lazily on
     * first eligible dispatch via gpu_opencl_template_md5_bf_compile();
     * kernel object created lazily via
     * gpu_opencl_template_md5_bf_kernel_lazy(). Cache key uses
     * defines_str = "HASH_WORDS=4,HASH_BLOCK_BYTES=64,BF_FAST_MD5=1"
     * so it does NOT collide with the slow MD5 path (which uses
     * "HASH_WORDS=4,HASH_BLOCK_BYTES=64"). A1 body in gpu_md5_bf.cl is
     * a verbatim copy of gpu_md5_core.cl rev 1.2; A2-A4 optimize. */
    cl_program prog_template_md5_bf;
    cl_kernel  kern_template_phase0_md5_bf;
    /* Standalone lean BF driver (A1/A1b, 2026-12-04): a separate program whose
     * kernel is "bruteforce_phase0" (NOT template_phase0), composed from a core
     * + gpu_bruteforce.cl without the rules walker / UTF-32 arm. Selected for
     * unsalted BF chunks (bf_num_masks > 0) of the eligible op set, built lazily
     * on first eligible dispatch. Indexed by BF-algo id: 0=MD5 (and MD5UC via
     * algo_mode), 1=SHA1, 2=SHA256. */
    cl_program prog_bruteforce[3];
    cl_kernel  kern_bruteforce[3];
    /* Memo B Phase B4 (2026-05-04): SHA1 template instantiation. Parallel
     * to prog_template / kern_template_phase0 (MD5) — resolved for
     * op == JOB_SHA1. Built lazily on first dispatch via
     * gpu_opencl_template_compile_sha1(); kernel object created lazily
     * via gpu_opencl_template_kernel_lazy_sha1(). Cache key uses
     * defines_str = "HASH_WORDS=5,HASH_BLOCK_BYTES=64" so distinct
     * algorithm tuples receive distinct cache entries even though
     * gpu_template.cl source text is identical (R3 mitigation). */
    cl_program prog_template_sha1;
    cl_kernel  kern_template_phase0_sha1;
    /* Memo B Phase B4 fan-out (2026-05-04): SHA256/SHA224/MD4 template
     * instantiations. Parallel to prog_template_sha1; resolved for
     * op == JOB_SHA256 / JOB_SHA224 / JOB_MD4. Cache keys distinguish
     * SHA256 (HASH_WORDS=8) from SHA224 (HASH_WORDS=7) via defines_str;
     * MD4 has the same defines_str as MD5 (HASH_WORDS=4) but distinct
     * source text (gpu_md4_core_str vs gpu_md5_core_str), and the cache
     * key hashes both source text and defines so distinct keys are
     * guaranteed. Built lazily on first dispatch; the dispatch site
     * resolves strictly on the op. */
    cl_program prog_template_sha256;
    cl_kernel  kern_template_phase0_sha256;
    cl_program prog_template_sha224;
    cl_kernel  kern_template_phase0_sha224;
    cl_program prog_template_md4;
    cl_kernel  kern_template_phase0_md4;
    /* End B4 fan-out fields. Process exit reclaims; per-program release on
     * teardown is intentionally absent (matches SHA1 rev 1.90 convention). */
    /* Memo B Phase B5 sub-batch 1 (2026-05-04): SHA384/SHA512 template
     * instantiations. First 64-bit-state algorithms in the family + first
     * 128-bit length encoding. Cache keys distinguish SHA512
     * (HASH_WORDS=16,HASH_BLOCK_BYTES=128) from SHA384 (HASH_WORDS=12).
     * Both use the same sha512_block primitive (gpu_common.cl). Built
     * lazily on first dispatch; per-algo strict op-match swap at
     * dispatch site (JOB_SHA384 / JOB_SHA512). */
    cl_program prog_template_sha384;
    cl_kernel  kern_template_phase0_sha384;
    cl_program prog_template_sha512;
    cl_kernel  kern_template_phase0_sha512;
    /* Memo B Phase B5 sub-batch 2 (2026-05-05): RIPEMD-160 / RIPEMD-320
     * template instantiations. RIPEMD-160 is the second 5-word-state
     * algorithm (after SHA1); shares HASH_WORDS=5 defines with SHA1 but
     * distinct source text (gpu_ripemd160_core_str vs gpu_sha1_core_str)
     * → distinct cache key per gpu_kernel_cache.c rev 1.5+. RIPEMD-320
     * is the FIRST 10-word-state algorithm in the family — needed new
     * EMIT_HIT_10{,_OR_OVERFLOW,_DEDUP_OR_OVERFLOW} macros in
     * gpu_common.cl rev 1.12. Both are LITTLE-ENDIAN per uint32 state
     * (matches MD5 / MD4 convention; no bswap32 in probe / emit). */
    cl_program prog_template_ripemd160;
    cl_kernel  kern_template_phase0_ripemd160;
    cl_program prog_template_ripemd320;
    cl_kernel  kern_template_phase0_ripemd320;
    /* Memo B Phase B5 sub-batch 3 (2026-05-06): BLAKE2 family template
     * instantiations. THREE algorithms wired (BLAKE2B-160 omitted —
     * JOB_BLAKE2B160 does not exist as a job type in mdxfind.c, see
     * brief deviation note in mdx-team-state.md):
     *   - BLAKE2S-256 (HASH_WORDS=8, HASH_BLOCK_BYTES=64): LE per uint32,
     *     10-round G compression (b2s_compress; existing in gpu_common.cl).
     *   - BLAKE2B-256 (HASH_WORDS=8, HASH_BLOCK_BYTES=128): LE per uint32
     *     pair (8 uint32 = first 4 ulong of internal 8-ulong state),
     *     12-round G compression (b2b_compress; NEW in gpu_common.cl
     *     rev 1.13).
     *   - BLAKE2B-512 (HASH_WORDS=16, HASH_BLOCK_BYTES=128): LE per uint32
     *     pair (full 8 ulong = 16 uint32), same compression as BLAKE2B-256.
     *
     * BLAKE2 distinct from MD-style hashes: state struct carries byte-
     * counter t[2] + finalization flag f[2] in addition to the digest
     * chaining h_ulong[]/h[]. Per-algo template_init / _finalize / _iterate
     * manipulate counter+flag; the shared template body never reads them.
     * No template_transform signature change — counter+flag stay INSIDE
     * the per-algo state struct. */
    cl_program prog_template_blake2s256;
    cl_kernel  kern_template_phase0_blake2s256;
    cl_program prog_template_blake2b256;
    cl_kernel  kern_template_phase0_blake2b256;
    cl_program prog_template_blake2b512;
    cl_kernel  kern_template_phase0_blake2b512;
    /* Memo B Phase B5 sub-batch 4 (2026-05-03): SHA3 / Keccak family template
     * instantiations. EIGHT algorithms wired: KECCAK-{224,256,384,512}
     * (suffix=0x01) and SHA3-{224,256,384,512} (suffix=0x06). Sponge
     * construction with rate=200-2*output_bytes (144/136/104/72) and
     * Keccak-f[1600] permutation (keccakf1600 in gpu_common.cl rev 1.14+).
     * State struct: ulong sp[25] (200 bytes), naturally LE per ulong;
     * decomposition to h[] is i*2/i*2+1 split per ulong (no bswap).
     * Per-algo cache keys differ via HASH_WORDS+HASH_BLOCK_BYTES tuple
     * (e.g. SHA3-256 has HASH_WORDS=8,HASH_BLOCK_BYTES=136 distinguishing
     * it from BLAKE2B-256's HASH_WORDS=8,HASH_BLOCK_BYTES=128). */
    cl_program prog_template_keccak224;
    cl_kernel  kern_template_phase0_keccak224;
    cl_program prog_template_keccak256;
    cl_kernel  kern_template_phase0_keccak256;
    cl_program prog_template_keccak384;
    cl_kernel  kern_template_phase0_keccak384;
    cl_program prog_template_keccak512;
    cl_kernel  kern_template_phase0_keccak512;
    cl_program prog_template_sha3_224;
    cl_kernel  kern_template_phase0_sha3_224;
    cl_program prog_template_sha3_256;
    cl_kernel  kern_template_phase0_sha3_256;
    cl_program prog_template_sha3_384;
    cl_kernel  kern_template_phase0_sha3_384;
    cl_program prog_template_sha3_512;
    cl_kernel  kern_template_phase0_sha3_512;
    /* Memo B Phase B5 sub-batch 5a (2026-05-03), Tier 1: SHA384RAW + SHA512RAW.
     * REUSE the existing SHA384/SHA512 compression cores (gpu_sha384_core.cl /
     * gpu_sha512_core.cl) — only template_iterate diverges (binary digest
     * re-fed instead of hex-encoded). Two new cl_program / cl_kernel pairs
     * because the kernel-cache key differs by source-text hash. defines_str
     * matches SHA384/SHA512 (HASH_WORDS=12/16, HASH_BLOCK_BYTES=128). */
    cl_program prog_template_sha384raw;
    cl_kernel  kern_template_phase0_sha384raw;
    cl_program prog_template_sha512raw;
    cl_kernel  kern_template_phase0_sha512raw;
    /* Memo B Phase B5 sub-batch 6 (2026-05-03), Tier A: MD5RAW + SHA1RAW + SHA256RAW.
     * REUSE the existing MD5/SHA1/SHA256 compression cores (gpu_md5_core.cl /
     * gpu_sha1_core.cl / gpu_sha256_core.cl) — only template_iterate diverges
     * (binary digest re-fed instead of hex-encoded). Three new cl_program /
     * cl_kernel pairs because the kernel-cache key differs by source-text hash.
     * defines_str matches MD5/SHA1/SHA256 (HASH_WORDS=4/5/8, HASH_BLOCK_BYTES=64). */
    cl_program prog_template_md5raw;
    cl_kernel  kern_template_phase0_md5raw;
    cl_program prog_template_sha1raw;
    cl_kernel  kern_template_phase0_sha1raw;
    cl_program prog_template_sha256raw;
    cl_kernel  kern_template_phase0_sha256raw;
    /* Memo B Phase B5 sub-batch 6 (2026-05-03), Tier C: SQL5 (MySQL 4.1+
     * password = SHA1(SHA1(p))). Per-algo template_state holds two SHA1
     * chains (inner/outer); template_finalize chains them; template_iterate
     * re-feeds UPPERCASE-hex of inner. defines_str matches SHA1 (HASH_WORDS=5,
     * HASH_BLOCK_BYTES=64). */
    cl_program prog_template_sql5;
    cl_kernel  kern_template_phase0_sql5;
    /* MD5SHA256 (e179, JOB_MD5SHA256=179): md5(hex64(sha256(p))), then
     * iterated MD5 on the 32-byte hex of the previous MD5.  The x01 MD5
     * message is exactly 64 bytes, so it takes TWO md5 blocks -- see the
     * header of gpu_md5sha256_core.cl.  defines_str matches plain MD5
     * (HASH_WORDS=4, HASH_BLOCK_BYTES=64); the cache entry is distinct by
     * source-text hash. */
    cl_program prog_template_md5sha256;
    cl_kernel  kern_template_phase0_md5sha256;
    /* Memo B Phase B6.11 (2026-05-06): SHA1DRU (Drupal SHA1, hashcat -m 7900,
     * JOB_SHA1DRU=404). First 1M-iteration algorithm on the unified template
     * path. Algorithm: SHA1(pass) followed by 1,000,000 iterations of
     * SHA1(hex_lc(state) || pass). Only the FINAL state is probed (host forces
     * params.max_iter=1 for JOB_SHA1DRU; the 1M loop runs INSIDE template_-
     * finalize). defines_str: HASH_WORDS=5,HASH_BLOCK_BYTES=64,BASE_ALGO=sha1,
     * ITER_COUNT=1000000 — same first two axes as SHA1/SHA1RAW/SQL5; the
     * ITER_COUNT token + distinct source-text disambiguate the cache entry. */
    cl_program prog_template_sha1dru;
    cl_kernel  kern_template_phase0_sha1dru;
    /* Memo B Phase B7.7b (2026-05-07): MD6256 (hashcat -m 17800,
     * JOB_MD6256=29). Final M5 closure from B9 gate-fail. MD6-256 single-
     * block leaf compression — algorithmically-largest single-compression
     * unsalted algo on the unified template path: 89-ulong N input,
     * 1753-ulong A working array (14 KB per work-item), 104 rounds × 16
     * words per compression. Per-iter probe like SQL5 (vs. SHA1DRU's
     * max_iter=1 internal loop). defines_str: HASH_WORDS=8,
     * HASH_BLOCK_BYTES=64,BASE_ALGO=md6. KNOWN ACCEPTED RISK: gfx1201
     * priv_mem may bust 43,024 B HARD GATE due to the 14 KB A[1753]
     * stack on top of RULE_BUF_MAX. Compile-only ship per user OPTION A;
     * integrated post-B7.9 validation will reveal gfx1201 status. Fall-
     * back: leave gpu_md6256unsalted.cl as gfx1201-only slab fallback. */
    cl_program prog_template_md6256;
    cl_kernel  kern_template_phase0_md6256;
    /* Memo B Phase B5 sub-batch 6 (2026-05-03), Tier B: NTLMH (NT password
     * hash = MD4(UTF-16LE(p)). 2026-09-15: the core computes BOTH CPU
     * variants — the real iconv("UTF-16LE//IGNORE","UTF-8") conversion and
     * the byte zero-extend — and probes both, via the
     * GPU_TEMPLATE_HAS_ALT_DIGEST hook in gpu_template.cl. It previously
     * computed the zero-extend alone, which left the iconv arm UNREACHABLE
     * on any non-ASCII candidate (the GPU claims the batch and the CPU
     * never redoes the work) and printed a clean "None found, sorry!".
     * defines_str matches MD4 (HASH_WORDS=4, HASH_BLOCK_BYTES=64). */
    cl_program prog_template_ntlmh;
    cl_kernel  kern_template_phase0_ntlmh;
    /* Memo B Phase B5 sub-batch 8 (2026-05-05): MD4UTF16 (-m e496).
     * MD4(UTF-16LE(p)) with an iter step for Maxiter > 1: each iter feeds
     * back the lowercase hex of the prior digest (32 ASCII chars)
     * zero-extended to UTF-16LE (64 bytes) and MD4'd.
     * 2026-09-15: iter == 1 now does the real UTF-8 -> UTF-16LE widening,
     * not a zero-extend. CPU JOB_MD4UTF16 (mdxfind.c, `case JOB_MD4UTF16`)
     * has NO zero-extend arm at all — unlike JOB_NTLMH, which has both —
     * so the old zero-extend core computed a digest the CPU never computes,
     * and e496 on the GPU could only ever miss on a non-ASCII candidate.
     * The "same hashcat-compat gap as NTLMH" framing in the pre-2026-09-15
     * comments here and at mdxfind.c:13248 was wrong on exactly that point.
     * 2026-10-05: iconv is gone from mdxfind entirely — the CPU arm is
     * U8TO16LE() over ruleproc32's strict decoder, and `len <= 0` on an
     * ill-formed candidate means the CPU produces NO digest. The kernel
     * mirrors that by clearing template_state.live, so the GPU refuses the
     * same inputs rather than emitting a digest the CPU would never show.
     * Do not re-describe this arm as an iconv conversion.
     * defines_str matches MD4 / NTLMH (HASH_WORDS=4,
     * HASH_BLOCK_BYTES=64). Distinct cache entry by source-text hash. */
    cl_program prog_template_md4utf16;
    cl_kernel  kern_template_phase0_md4utf16;
    /* Memo B Phase B5 sub-batch 7 (2026-05-05): MYSQL3 (-m e456).
     * Legacy MySQL OLD_PASSWORD() hash, 64-bit output. Per-byte arithmetic
     * accumulator (no MD-style block). The CPU JOB_MYSQL3 iter loop feeds
     * the lowercase-ASCII-hex of the prior 8-byte digest (16 ASCII chars)
     * back through mysql3() for x = 1..Maxiter. Probe uses HASH_WORDS=4
     * uint32 (h[2..3] zero); host zero-pad of HashDataBuf to 16 bytes
     * (mdxfind.c:36400-36412 rev 1.399+) makes the default 4-word probe
     * byte-exact for the 8-byte digest. defines_str matches MD5/MD4
     * (HASH_WORDS=4, HASH_BLOCK_BYTES=64); distinct cache entry by
     * source-text hash. */
    cl_program prog_template_mysql3;
    cl_kernel  kern_template_phase0_mysql3;
    /* Memo B Phase B5 sub-batch 6.5 (2026-05-05): WRL (-m e5).
     * Whirlpool 512-bit hash. Miyaguchi-Preneel over a 64-byte BE block
     * with 256-bit BE length in last 32 bytes of final block. The CPU
     * JOB_WRL iter loop feeds back the 128 lowercase ASCII hex chars
     * (prmd5 of 64-byte digest) for x = 1..Maxiter. defines_str
     * "HASH_WORDS=16,HASH_BLOCK_BYTES=64". Distinct cache entry by
     * source-text hash.
     *
     * DIAGNOSTIC: WRL has the same 16 KB __constant SBOX shape as
     * Streebog ([8][256] ulong) but a different access pattern (direct
     * ulong shift-then-mask vs. byte-pointer index). If WRL passes
     * gfx1201 100/100, the Streebog-deferred RDNA4 issue is
     * SBOG_LPS-specific (uchar/ulong aliasing), not 16 KB __constant
     * capacity. */
    cl_program prog_template_wrl;
    cl_kernel  kern_template_phase0_wrl;
    /* B5 sub-batch 5b retry (2026-05-06): Streebog-256 + Streebog-512 template
     * paths. SBOG_LPS is rewritten to mirror WRL_OP shift-then-mask access at
     * 16 KB __constant SBOB_SL64; sub-6.5 WRL ship validated this pattern on
     * gfx1201. See gpu_streebog{256,512}_core.cl. */
    cl_program prog_template_streebog256;
    cl_kernel  kern_template_phase0_streebog256;
    cl_program prog_template_streebog512;
    cl_kernel  kern_template_phase0_streebog512;
    /* Memo B Phase B6 (2026-05-06): salt-axis prereq — first two salted
     * variants. JOB_MD5SALT (hashcat -m 10): MD5(hex32(MD5(p)) || salt) —
     * double-MD5 chain. JOB_MD5SALTPASS (hashcat -m 20): MD5(salt || pass)
     * — simple PREPEND-salt MD5. Cores in gpu_md5salt_core.cl /
     * gpu_md5saltpass_core.cl; built with -DGPU_TEMPLATE_HAS_SALT=1 plus
     * SALT_POSITION=APPEND_TO_HEX32 / PREPEND in defines_str. The kernel
     * signature is 19 args (16 unsalted + 3 salt args appended under
     * #ifdef GPU_TEMPLATE_HAS_SALT in gpu_template.cl). */
    cl_program prog_template_md5salt;
    cl_kernel  kern_template_phase0_md5salt;
    cl_program prog_template_md5saltpass;
    cl_kernel  kern_template_phase0_md5saltpass;
    /* B6.1 SHA1 fan-out (2026-05-06): SHA1SALTPASS (hashcat -m 110) =
     * SHA1(salt || pass). First SHA-family salted variant on the unified
     * template path. defines_str disambiguates from MD5SALTPASS via
     * HASH_WORDS=5 (vs 4) + BASE_ALGO=sha1 token. Cores in
     * gpu_sha1saltpass_core.cl; built with -DGPU_TEMPLATE_HAS_SALT=1 plus
     * SALT_POSITION=PREPEND in defines_str. Same 19-arg kernel signature. */
    cl_program prog_template_sha1saltpass;
    cl_kernel  kern_template_phase0_sha1saltpass;
    /* B6.2 SHA256 fan-out (2026-05-06): SHA256SALTPASS (hashcat -m 1410) =
     * SHA256(salt || pass). Second SHA-family salted variant. defines_str
     * disambiguates from SHA1SALTPASS via HASH_WORDS=8 (vs 5) + BASE_ALGO=
     * sha256 token, and from MD5SALTPASS via HASH_WORDS=8 (vs 4) + BASE_-
     * ALGO=sha256 token. Cores in gpu_sha256saltpass_core.cl; built with
     * -DGPU_TEMPLATE_HAS_SALT=1 plus SALT_POSITION=PREPEND in defines_str.
     * Same 19-arg kernel signature. Iter loop differs from SHA1: 64-char
     * hex output exactly fills one block, so pad+length lands in a
     * second block (handled in template_iterate). */
    cl_program prog_template_sha256saltpass;
    cl_kernel  kern_template_phase0_sha256saltpass;
    /* B6.3 SHA224 fan-out (2026-05-06): SHA224SALTPASS (hashcat -m 1310) =
     * SHA224(salt || pass). Third SHA-family salted variant — reuses
     * sha256_block compression but truncates output to 7 uint32 words.
     * defines_str disambiguates from SHA256SALTPASS via HASH_WORDS=7
     * (vs 8) — same BASE_ALGO=sha256 since the compression primitive is
     * identical; from SHA1SALTPASS via HASH_WORDS=7 (vs 5) + BASE_ALGO=
     * sha256 token; from MD5SALTPASS via HASH_WORDS=7 (vs 4) + BASE_ALGO=
     * sha256 token. Cores in gpu_sha224saltpass_core.cl; built with
     * -DGPU_TEMPLATE_HAS_SALT=1 plus SALT_POSITION=PREPEND in defines_str.
     * Same 19-arg kernel signature. Iter hex output is 56 chars (28 bytes
     * × 2), fits in one block with room for pad+length. */
    cl_program prog_template_sha224saltpass;
    cl_kernel  kern_template_phase0_sha224saltpass;
    /* B6.4 MD5PASSSALT fan-out (2026-05-06): MD5PASSSALT (hashcat -m 10) =
     * MD5(pass || salt). First APPEND-shape salted variant on the codegen
     * path. Same MD-family LE compress as MD5SALTPASS (md5_block,
     * HASH_WORDS=4, EMIT_HIT_4) — only the salt POSITION at finalize time
     * differs. defines_str disambiguates from MD5SALTPASS via SALT_-
     * POSITION=APPEND (vs PREPEND); same BASE_ALGO=md5 + HASH_WORDS=4
     * axes. Authors finalize_append.cl.frag which unblocks future
     * SHA1PASSSALT + SHA256PASSSALT (both APPEND, but SHA-family BE).
     * Same 19-arg kernel signature as the PREPEND variants. */
    cl_program prog_template_md5passsalt;
    cl_kernel  kern_template_phase0_md5passsalt;
    /* B6.5 SHA1PASSSALT fan-out (2026-05-06): SHA1PASSSALT (hashcat -m 100) =
     * SHA1(pass || salt). First SHA-family APPEND-shape salted variant on
     * the codegen path. Same SHA-family BE compress as SHA1SALTPASS
     * (sha1_block, HASH_WORDS=5, EMIT_HIT_5) — only the salt POSITION at
     * finalize time differs. defines_str disambiguates from SHA1SALTPASS
     * via SALT_POSITION=APPEND (vs PREPEND); same BASE_ALGO=sha1 +
     * HASH_WORDS=5 axes. Authors finalize_append_be.cl.frag which unblocks
     * future SHA256PASSSALT (pure spec reuse — no further fragment work).
     * Same 19-arg kernel signature as the PREPEND siblings. */
    cl_program prog_template_sha1passsalt;
    cl_kernel  kern_template_phase0_sha1passsalt;
    /* B6.7 SHA256PASSSALT fan-out (2026-05-06): SHA256PASSSALT (hashcat -m 1410) =
     * SHA256(pass || salt). Second SHA-family APPEND-shape salted variant on
     * the codegen path — pure spec reuse. Same SHA-family BE compress as
     * SHA256SALTPASS (sha256_block, HASH_WORDS=8, EMIT_HIT_8) — only the salt
     * POSITION at finalize time differs. defines_str disambiguates from
     * SHA256SALTPASS via SALT_POSITION=APPEND (vs PREPEND); same BASE_ALGO=
     * sha256 + HASH_WORDS=8 axes. From SHA1PASSSALT via HASH_WORDS=8 +
     * BASE_ALGO=sha256 (both axes differ). Reuses sha256_style_salted.cl.tmpl
     * (B6.2) + finalize_append_be.cl.frag (B6.5) — no new templates or
     * fragments authored. Same 19-arg kernel signature as the other salted
     * template siblings. */
    cl_program prog_template_sha256passsalt;
    cl_kernel  kern_template_phase0_sha256passsalt;
    /* B6.9 SHA512 fan-out (2026-05-06): SHA512SALTPASS (hashcat -m 1710) =
     * SHA512(salt || pass). FIRST 64-bit-state salted variant on the codegen
     * path. Per-lane state[8] is uint64 (vs uint32 for MD5/SHA-1/SHA-2-32);
     * block size 128 bytes (vs 64); length field 128-bit BE (vs 64-bit BE).
     * Authors a sibling main template (sha512_style_salted.cl.tmpl) AND a
     * sibling fragment (finalize_prepend_be64.cl.frag) — width-bearing
     * constants belong in the template+fragment per the codegen-
     * reconsideration memo. Cores in gpu_sha512saltpass_core.cl; built with
     * -DGPU_TEMPLATE_HAS_SALT=1 plus HASH_WORDS=16 + HASH_BLOCK_BYTES=128 +
     * BASE_ALGO=sha512 in defines_str — distinct cache key from every other
     * salted template (the 128-byte block alone is unique to the SHA-384/512
     * family among salted variants on the codegen path). HARD GATE on
     * gfx1201 (3080 spill-region ceiling): priv_mem_size <= 43,024 B.
     * Unsalted SHA-512 reading was 42,520 B; salted finalize delta expected
     * ~0-50 B (same M[16] scratch + per-byte loop, plus one VGPR for the
     * salt-vs-pass branch index). Same 19-arg kernel signature as the
     * other salted template siblings. */
    cl_program prog_template_sha512saltpass;
    cl_kernel  kern_template_phase0_sha512saltpass;
    /* B6.10 SHA512PASSSALT fan-out (2026-05-06): SHA512PASSSALT (hashcat
     * -m 1720) = SHA512(pass || salt). FINAL B6 ladder step. APPEND-shape
     * sibling of B6.9's SHA512SALTPASS — same 64-bit-state SHA-512 family,
     * same 128-byte block, same 128-bit BE length field; only the salt
     * POSITION at template_finalize differs (APPEND vs PREPEND). Cores in
     * gpu_sha512passsalt_core.cl; built with -DGPU_TEMPLATE_HAS_SALT=1
     * plus HASH_WORDS=16 + HASH_BLOCK_BYTES=128 + SALT_POSITION=APPEND +
     * BASE_ALGO=sha512 in defines_str — disambiguated from SHA512SALTPASS
     * via the SALT_POSITION axis only (mirrors the SHA1PASSSALT vs
     * SHA1SALTPASS / SHA256PASSSALT vs SHA256SALTPASS / MD5PASSSALT vs
     * MD5SALTPASS pairings). HARD GATE on gfx1201 (3080 spill-region
     * ceiling): priv_mem_size <= 43,024 B. Sibling SHA512SALTPASS reading
     * was 42,032 B; expected delta ~0 B (same M[16] scratch + same per-
     * byte loop body, only the byte-source branch order swaps). Same
     * 19-arg kernel signature as the other salted template siblings. */
    cl_program prog_template_sha512passsalt;
    cl_kernel  kern_template_phase0_sha512passsalt;
    /* Family E HMAC-SHA384 carrier (2026-05-08): SHA384SALTPASS-shaped
     * carrier kernel for HMAC-SHA384 (e543) + HMAC-SHA384_KPASS (e796).
     * No JOB_SHA384SALTPASS algorithm exists in mdxfind; this template
     * kernel is reachable ONLY via the HMAC body branch in finalize_-
     * prepend_be64.cl.frag (HASH_WORDS == 12 && algo_mode >= 5u). The
     * mode-0 SHA384(salt||pass) main body is structurally unreachable
     * in production. defines_str disambiguates from SHA512SALTPASS via
     * HASH_WORDS=12 (vs 16) — same BASE_ALGO=sha512 since the
     * compression primitive is identical (sha512_block). Cores in
     * gpu_sha384saltpass_core.cl; built with -DGPU_TEMPLATE_HAS_SALT=1
     * plus HASH_WORDS=12 + HASH_BLOCK_BYTES=128 + BASE_ALGO=sha512 in
     * defines_str. Same 19-arg kernel signature as the other salted
     * template siblings. EMIT_HIT_12 (vs EMIT_HIT_16) emits 12 LE
     * uint32 = 48 bytes (matches HMAC-SHA384's 48-byte digest). */
    cl_program prog_template_sha384saltpass;
    cl_kernel  kern_template_phase0_sha384saltpass;
    /* Family G HMAC-RIPEMD-160 carrier (2026-05-08): RIPEMD160SALTPASS-shaped
     * carrier kernel for HMAC-RMD160 (e211) + HMAC-RMD160_KPASS (e798).
     * No JOB_RIPEMD160SALTPASS algorithm exists in mdxfind; this template
     * kernel is reachable ONLY via the HMAC body branch in finalize_-
     * prepend_rmd.cl.frag (HASH_WORDS == 5 && algo_mode >= 5u). The mode-0
     * RMD160(salt||pass) main body is structurally unreachable in
     * production. defines_str disambiguates from SHA1SALTPASS (HASH_WORDS=5
     * + BASE_ALGO=sha1) via the BASE_ALGO axis (BASE_ALGO=rmd160). Cores
     * in gpu_ripemd160saltpass_core.cl; built with -DGPU_TEMPLATE_HAS_SALT=1
     * plus HASH_WORDS=5 + HASH_BLOCK_BYTES=64 + BASE_ALGO=rmd160 in
     * defines_str. Same 19-arg kernel signature as the other salted
     * template siblings. EMIT_HIT_5 emits 5 LE uint32 = 20 bytes (matches
     * HMAC-RIPEMD-160's 20-byte digest). LE-direct probe / emit (no
     * bswap32; mirrors gpu_ripemd160_core.cl unsalted convention). */
    cl_program prog_template_ripemd160saltpass;
    cl_kernel  kern_template_phase0_ripemd160saltpass;
    /* Family H HMAC-RIPEMD-320 carrier (2026-05-08): RIPEMD320SALTPASS-shaped
     * carrier kernel for HMAC-RMD320 (e213) + HMAC-RMD320_KPASS (e799).
     * No JOB_RIPEMD320SALTPASS algorithm exists in mdxfind; this template
     * kernel is reachable ONLY via the HMAC body branch in finalize_-
     * prepend_rmd.cl.frag (HASH_WORDS == 10 && algo_mode >= 5u). The mode-0
     * RMD320(salt||pass) main body is structurally unreachable in
     * production. defines_str disambiguates from RIPEMD160SALTPASS via
     * HASH_WORDS=10 (vs 5) AND BASE_ALGO=rmd320 (vs rmd160) — distinct
     * compression primitive (rmd320_block has different per-step round
     * bodies + line/line' accumulation pattern, though the 2-arg call
     * signature is identical). Cores in gpu_ripemd320saltpass_core.cl;
     * built with -DGPU_TEMPLATE_HAS_SALT=1 plus HASH_WORDS=10 +
     * HASH_BLOCK_BYTES=64 + BASE_ALGO=rmd320 in defines_str. Same 19-arg
     * kernel signature as the other salted template siblings. EMIT_HIT_10
     * emits 10 LE uint32 = 40 bytes (matches HMAC-RMD320's 40-byte digest).
     * LE-direct probe / emit (no bswap32; mirrors gpu_ripemd320_core.cl
     * unsalted convention). */
    cl_program prog_template_ripemd320saltpass;
    cl_kernel  kern_template_phase0_ripemd320saltpass;
    /* Family I HMAC-BLAKE2S carrier (2026-05-08): hand-written Path A sibling
     * of the codegen-emitted salted cores. Single algo_mode (5) — no KPASS
     * sibling op. JOB_HMAC_BLAKE2S (e828) is the only op routed here; the
     * mode-0 BLAKE2S(salt||pass) main body is structurally unreachable in
     * production (no JOB_BLAKE2SSALTPASS algorithm exists in mdxfind). HMAC
     * body lives inline in template_finalize (NOT in a fragment — Path A
     * keeps the core self-contained). Cores in gpu_hmac_blake2s_core.cl;
     * built with -DGPU_TEMPLATE_HAS_SALT=1 plus HASH_WORDS=8 +
     * HASH_BLOCK_BYTES=64 + BASE_ALGO=blake2s + HMAC_KPASS=1 in defines_str.
     * Same 19-arg kernel signature as the other salted template siblings.
     * EMIT_HIT_8 emits 8 LE uint32 = 32 bytes (matches HMAC-BLAKE2S' 32-byte
     * digest). LE-direct probe / emit (no bswap32; mirrors BLAKE2S' native
     * byte order). Cache disambiguated from BLAKE2S256 unsalted via HAS_SALT=1
     * (axis absent in unsalted). Slab oracle retired in same commit:
     * gpu/gpu_hmac_blake2s.cl whole-file #if 0 wrap; previously held only
     * hmac_blake2s_kpass_batch. */
    cl_program prog_template_hmac_blake2s;
    cl_kernel  kern_template_phase0_hmac_blake2s;
    /* Family J HMAC-STREEBOG-256 carrier (2026-05-08): hand-written Path A
     * sibling of gpu_streebog256_core.cl. Two algo_modes: 5 = KSALT (e838),
     * 6 = KPASS (e837). The HMAC body lives inline in template_finalize
     * (NOT in a fragment — Path A keeps the core self-contained, mirrors
     * Family I HMAC-BLAKE2S precedent). Cores in gpu_hmac_streebog256_-
     * core.cl; built with -DGPU_TEMPLATE_HAS_SALT=1 plus HASH_WORDS=8 +
     * HASH_BLOCK_BYTES=64 + BASE_ALGO=streebog256 + HMAC_KSALTPASS=1 in
     * defines_str. Same 19-arg kernel signature as the other salted
     * template siblings. EMIT_HIT_8 emits 8 LE uint32 = 32 bytes (matches
     * HMAC-STREEBOG-256's 32-byte digest). LE-direct probe / emit (no
     * bswap32; mirrors Streebog-256's slab convention; the slab kernel
     * does NOT byte-reverse vs CPU's big-endian streebog_final because
     * GPU's streebog_hash_priv writes the internal h[] byte image
     * directly — net effect is post-reversal byte order on both sides).
     * Cache disambiguated from Streebog-256 unsalted (gpu_streebog256_-
     * core_str) via HAS_SALT=1 + HMAC_KSALTPASS=1 axes (absent in
     * unsalted defines_str). Slab kernels retired in same commit:
     * hmac_streebog256_kpass_batch + _ksalt_batch surgically deleted
     * from gpu/gpu_streebog.cl (KEEP streebog512 HMAC kernels — that's
     * Family K scope). */
    cl_program prog_template_hmac_streebog256;
    cl_kernel  kern_template_phase0_hmac_streebog256;
    /* Family K HMAC-STREEBOG-512 carrier (2026-05-08): hand-written Path A
     * sibling of gpu_streebog512_core.cl (mirrors Family J at HASH_WORDS=16
     * instead of 8). Two algo_modes: 5 = KSALT (e840), 6 = KPASS (e839).
     * The HMAC body lives inline in template_finalize (NOT in a fragment
     * - Path A keeps the core self-contained, mirrors Family J HMAC-
     * STREEBOG-256 precedent). Cores in gpu_hmac_streebog512_core.cl;
     * built with -DGPU_TEMPLATE_HAS_SALT=1 plus HASH_WORDS=16 +
     * HASH_BLOCK_BYTES=64 + BASE_ALGO=streebog512 + HMAC_KSALTPASS=1 in
     * defines_str. Same 19-arg kernel signature as the other salted
     * template siblings. EMIT_HIT_16 emits 16 LE uint32 = 64 bytes
     * (matches HMAC-STREEBOG-512's 64-byte digest). LE-direct probe /
     * emit (no bswap32; mirrors Streebog-512's slab convention; the slab
     * kernel does NOT byte-reverse vs CPU's HMAC body - Family K applies
     * the inner-reversal correctly for byte-exact CPU/GPU parity, parallel
     * to Family J's STREEBOG-256 fix). Cache disambiguated from Streebog-
     * 512 unsalted (gpu_streebog512_core_str) via HAS_SALT=1 +
     * HMAC_KSALTPASS=1 axes (absent in unsalted defines_str), and from
     * Family J HMAC-STREEBOG-256 via HASH_WORDS=16 vs 8 + BASE_ALGO=
     * streebog512 vs streebog256. Slab kernels retired in same commit:
     * hmac_streebog512_kpass_batch + _ksalt_batch surgically deleted from
     * gpu/gpu_streebog.cl (whole-file #if 0 wrap - file is empty post-
     * Family-K retirement; Family J retired the streebog256 HMAC kernels
     * earlier in same session, B10 retired unsalted streebog batches). */
    cl_program prog_template_hmac_streebog512;
    cl_kernel  kern_template_phase0_hmac_streebog512;
    /* PHPBB3 carrier (2026-05-08): hand-written Path A salted-template
     * kernel for JOB_PHPBB3 (e455). Single algo_mode; no KPASS/KSALT
     * siblings. Iterated MD5 chain INSIDE template_finalize (mirrors
     * SHA1DRU pattern at max_iter=1 forced host-side). The salt buffer
     * carries the FULL 12-byte "$H$<cost><8-byte salt>" prefix; iter
     * count is decoded from salt_bytes[3] via phpitoa64 reverse lookup.
     * Cores in gpu_phpbb3_core.cl; built with -DGPU_TEMPLATE_HAS_SALT=1
     * plus HASH_WORDS=4 + HASH_BLOCK_BYTES=64 + BASE_ALGO=phpbb3 in
     * defines_str. Same 19-arg kernel signature as the other salted
     * template siblings. EMIT_HIT_4 emits 4 LE uint32 = 16 bytes (MD5
     * digest). LE-direct probe / emit (no bswap32; mirrors MD5
     * convention). Cache disambiguated from MD5SALT family via
     * BASE_ALGO=phpbb3 (vs md5). Hit-replay: host calls checkhashbb
     * (not checkhashkey/checkhashsalt — PHPBB3 has its own bb-specific
     * digest format with phpitoa64-encoded output). */
    cl_program prog_template_phpbb3;
    cl_kernel  kern_template_phase0_phpbb3;
    /* MD5CRYPT carrier (2026-05-08): hand-written Path A salted-template
     * kernel for JOB_MD5CRYPT (e511). Single algo_mode; no KPASS/KSALT
     * siblings. Iterated MD5 chain (1000 fixed iters per BSD $1$
     * md5crypt) INSIDE template_finalize (mirrors PHPBB3 / SHA1DRU
     * pattern at max_iter=1 forced host-side). The salt buffer carries
     * the FULL "$1$<salt>$" prefix (variable length 5..12 bytes); the
     * raw salt is extracted inside the kernel by skipping the first
     * 3 bytes ("$1$") and reading until the next '$' or end of buffer.
     * Cores in gpu_md5crypt_core.cl; built with -DGPU_TEMPLATE_HAS_SALT=1
     * plus HASH_WORDS=4 + HASH_BLOCK_BYTES=64 + BASE_ALGO=md5crypt in
     * defines_str. Same 19-arg kernel signature as the other salted
     * template siblings. EMIT_HIT_4 emits 4 LE uint32 = 16 bytes (MD5
     * digest). LE-direct probe / emit (no bswap32; mirrors MD5
     * convention). Cache disambiguated from MD5SALT family via
     * BASE_ALGO=md5crypt (vs md5) and from PHPBB3 via BASE_ALGO=md5crypt
     * (vs phpbb3). Hit-replay: host calls hybrid_check + reconstructs
     * "$1$<salt>$<22-char-phpitoa64>" via md5crypt_b64encode (mirrors
     * existing slab arm at gpujob_opencl.c:1723). Phase 1 of the Unix-
     * crypt ladder (MD5CRYPT -> SHA256CRYPT -> SHA512CRYPT ->
     * SHA512CRYPTMD5). */
    cl_program prog_template_md5crypt;
    cl_kernel  kern_template_phase0_md5crypt;
    /* SHA256CRYPT carrier (2026-05-08): hand-written Path A salted-template
     * kernel for JOB_SHA256CRYPT (e512). Single algo_mode (0); no KPASS/
     * KSALT siblings. SHA-256 crypt chain (5 steps + variable-rounds main
     * loop, default 5000 iters; configurable via "rounds=N$" salt prefix)
     * INSIDE template_finalize. max_iter=1 forced host-side. The salt
     * buffer carries the FULL "$5$[rounds=N$]<salt>$" prefix; the kernel
     * parses and extracts raw_salt up to 16 bytes inline.
     *
     * Cores in gpu_shacrypt_core.cl (SHARED across SHA256CRYPT +
     * SHA512CRYPT + SHA512CRYPTMD5 — Phases 2 + 3 + 4); built with
     * -DGPU_TEMPLATE_HAS_SALT=1 plus HASH_WORDS=8 + HASH_BLOCK_BYTES=64 +
     * BASE_ALGO=sha256crypt in defines_str. Same 19-arg kernel signature
     * as the other salted template siblings. EMIT_HIT_8 emits 8 LE uint32
     * = 32 bytes (SHA-256 digest, full width). LE-direct probe / emit
     * (curin packed LE-byte-by-byte into st->h[i]; mirrors slab oracle
     * gpu_sha256crypt.cl). Cache disambiguated from every other salted
     * template via BASE_ALGO=sha256crypt (only this Phase-2 instance uses
     * it; Phase 3 will use sha512crypt). Hit-replay: host calls hybrid_-
     * check + reconstructs "$5$[rounds=N$]<salt>$<43-char-base64>" via
     * sha256crypt_b64encode (Phase 2-new helper at gpujob_opencl.c).
     * Phase 2 of the Unix-crypt ladder. */
    cl_program prog_template_sha256crypt;
    cl_kernel  kern_template_phase0_sha256crypt;
    /* SHA512CRYPT carrier (2026-05-08): hand-written Path A salted-template
     * kernel for JOB_SHA512CRYPT (e513). Single algo_mode (0); no KPASS/
     * KSALT pairing -- SHA512CRYPTMD5 (Phase 4) will overload algo_mode=1
     * on the same template program for MD5-preprocess.
     *
     * Cores in gpu_shacrypt_core.cl (SHARED across SHA256CRYPT +
     * SHA512CRYPT + SHA512CRYPTMD5 -- Phases 2 + 3 + 4); built with
     * -DGPU_TEMPLATE_HAS_SALT=1 plus HASH_WORDS=16 + HASH_BLOCK_BYTES=128
     * + BASE_ALGO=sha512crypt in defines_str. Same 19-arg kernel signature
     * as the other salted template siblings. EMIT_HIT_16 emits 16 LE
     * uint32 = 64 bytes (SHA-512 digest, full width). LE-direct probe /
     * emit (curin packed LE-byte-by-byte into st->h[i]; mirrors slab
     * oracle gpu_sha512crypt.cl). Cache disambiguated from every other
     * salted template via BASE_ALGO=sha512crypt (only this Phase-3
     * instance uses it; SHA512SALTPASS uses sha512 at HASH_WORDS=16,
     * SHA256CRYPT uses sha256crypt at HASH_WORDS=8). Hit-replay: host
     * calls hybrid_check + reconstructs "$6$[rounds=N$]<salt>$<86-char-
     * base64>" via sha512crypt_b64encode (Phase 3-new helper at
     * gpujob_opencl.c). Phase 3 of the Unix-crypt ladder. */
    cl_program prog_template_sha512crypt;
    cl_kernel  kern_template_phase0_sha512crypt;
    /* DESCRYPT carrier (2026-05-08, Unix-crypt Phase 5): hand-written Path A
     * carrier salted-template kernel for JOB_DESCRYPT (e500). Single algo_mode
     * (7); bespoke kernel; will NOT share with BCRYPT (BCRYPT will need its
     * own algo_modes for future BCRYPT variants). 25-iter DES Feistel chain
     * INSIDE template_finalize; max_iter=1 forced host-side. The salt buffer
     * carries the 2-byte phpitoa64 salt (gpu_pack_salts use_hashsalt=0;
     * extended-DES salts skipped via salt-pack saltlen!=2 filter). The kernel
     * computes pre-FP (l, r) which probes against the host-pre-FP'd compact
     * table (mdxfind.c:40402-40436 applies inverse FP at hash-load time so
     * the stored 16-byte entry is `4 il + 4 ir + 8 zero pad` = our 4-uint32
     * state with h[2..3] zero). HASH_WORDS=4. Phase 5 of the Unix-crypt
     * ladder (FINAL phase; Unix-crypt slab path fully retired across all 5
     * Unix-crypt ops). */
    cl_program prog_template_descrypt;
    cl_kernel  kern_template_phase0_descrypt;
    /* BCRYPT carrier (2026-05-08, Unix-crypt Phase 6): hand-written Path A
     * carrier salted-template kernel for JOB_BCRYPT (e450). Single algo_mode
     * (8); bespoke kernel; reserves algo_mode 8-15 for future BCRYPT family
     * variants. 2^cost Eksblowfish iter loop (cost parsed per-salt-string at
     * kernel entry, accept SIMT divergence) + final encryption of "Orphean-
     * BeholderScryDoubt" 64 times yields 6 BE uint32 = 24 bytes; swap to LE
     * for compact-table probe. HASH_WORDS=6, HASH_BLOCK_BYTES=64, HAS_SALT=1,
     * SALT_POSITION=PREPEND, BASE_ALGO=bcrypt. The kernel uses workgroup-
     * shared __local Eksblowfish S-boxes (4 KB per lane × BCRYPT_WG_SIZE=8
     * lanes = 32 KB per WG) via the GPU_TEMPLATE_HAS_LOCAL_BUFFER scaffold
     * extension to gpu_template.cl. max_iter=1 forced host-side (the
     * 2^cost iter loop is INTERNAL to the algorithm). 72-byte truncation
     * is HYBRID: host-side at the rules-engine pack site (mdxfind.c
     * ~11082) clamps pack_len = 72 + kernel-side defensive cap.
     * Compound siblings (BCRYPTMD5/BCRYPTSHA1/BCRYPTSHA512) remain CPU-only
     * via gpu_op_category default fall-through (returns GPU_CAT_NONE);
     * only the JOB_BCRYPT singleton routes through this template kernel.
     * Phase 6 of the slab-retirement ladder (final major slab kernel). */
    cl_program prog_template_bcrypt;
    cl_kernel  kern_template_phase0_bcrypt;
    cl_mem     b_rule_program;
    cl_mem     b_rule_offset;
    size_t     rule_program_cap;
    size_t     rule_offset_cap;
    int        gpu_n_rules;        /* 0 = set_rules not yet called */


    /* BF Phase 3 (2026-05-10): per-device bf_range_{start,end,pos} fields
     * deleted alongside the legacy bf_mode machinery in gpu_opencl_dispatch_-
     * batch. BF on GPU now flows exclusively through the chunk-as-job
     * producer at mdxfind.c:~48590 + rules-engine path; the atomic-cursor
     * mode that used these per-device ranges is retired. See
     * project_bf_chunk_as_job.md Phase 3. */

    /* Per-device dispatch state (was global — races with multi-GPU) */
    /* The compact table's shape as last uploaded to THIS device.  These were
     * file globals shared by every device; the self-test swaps a private
     * table into one device while the others keep running on the real one,
     * so they have to live with the buffers they describe. */
    uint64_t compact_mask;
    uint32_t hash_data_count;
    int overflow_count;
    /* The real table while a self-test's private one is bound
     * (gpu_opencl_selftest_begin/end). */
    int st_on;
    cl_mem st_fp, st_idx, st_data, st_off, st_len, st_shown;
    size_t st_shown_count;
    uint64_t st_mask;
    uint32_t st_count;
    int st_overflow;
    int gpu_op;
    int max_iter;
    uint64_t mask_resume;
    uint32_t salt_resume;
    uint64_t last_mask_start;

    /* Set to 1 in gpu_opencl_set_compact_table when the compact table
     * fails to load on this device (insufficient VRAM or buffer alloc
     * failure). EVERY hash kernel — rules engine, legacy packed, batch,
     * mask — probes the compact table; without it any dispatch on this
     * device would touch unbound buffers and trigger CL_OUT_OF_RESOURCES,
     * which the async error callback escalates to GPU_FATAL.
     *
     * Semantic: device-level disable, not rule-engine-level. When this
     * flag is set on device d, NO GPU work routes to device d at all.
     * All dispatch entry points (set_rules, dispatch_md5_rules,
     * dispatch_packed, dispatch_batch, warm_probe) early-return without
     * touching the device. The gpujob worker for this device is also
     * not spawned (see gpujob_init in gpujob_opencl.c) so the shared
     * GPUWorkHead queue's slots can never be consumed by a no-op'ing
     * worker that would silently drop words.
     *
     * When ALL devices end up disabled, num_active_devices==0 and
     * gpu_opencl_init's post-set_compact_table check (or rather the
     * caller's gpu_opencl_active_device_count() probe) flips ocl_ready
     * back to 0, so gpu_opencl_available() returns false and mdxfind
     * routes everything to the CPU FastRule walker — equivalent to
     * the user having passed -G none.
     *
     * History: introduced as `rule_engine_disabled` in rev 1.73 with
     * gates only on the rules-engine path. User correctly pointed out
     * that the legacy packed kernel ALSO probes the compact table, so
     * the gate must be device-level. Renamed to `device_disabled` and
     * extended to all dispatch paths in rev 1.74. */
    int device_disabled;

    /* Dynamic-sizer state (2026-05-09) for kern_template_phase0_md5salt.
     * Modes 0-3 share this entry. See block comment above struct gpu_device. */
    struct dynsize_entry dynsize_md5salt;
    struct dynsize_entry dynsize_e367;   /* e367 alone: ~2x e31's cost per pair, so a
                                         * shared EMA would read every e367 dispatch
                                         * in a mixed run as a cliff (2026-12-01) */

    /* Two-kernel pipeline prototype (Phase 4, 2026-05-19).
     * Gated behind MDXFIND_KERNEL_B_PROTO env flag; NULL when unset.
     * Sibling to prog_template / kern_template_phase0 — does NOT touch
     * any existing program/kernel slots. OpenCL only (Metal deferred per
     * design doc §10). */
    cl_program prog_kernel_a;             /* cand_rules_phase0 program (A1, rules) */
    cl_kernel  kern_kernel_a_rules;       /* extracted kernel object: cand_rules_phase0 */
    /* Phase 4 sub-phase 4a.3 (2026-05-22): prog_kernel_b + kern_kernel_b
     * fields removed along with the hand-written kernel B source files.
     * hx-codegen kernel B below is now the only OpenCL path for
     * JOB_MD5MD5SALT; MDXFIND_HX_CODEGEN=0 opt-out FATALs in the
     * dispatcher rather than routing to a deleted legacy kernel. */
    /* Phase 4 sub-phase 4a.1 (2026-05-21): codegen kernel B program /
     * kernel handles. Lazily populated on first JOB_MD5MD5SALT dispatch.
     * Built via gpu_kernel_cache_build_program_ex with defines_str sentinel
     * HX_CODEGEN_E347_V1 (D13.4.a) so the cache invalidates if either the
     * walker output OR the sentinel version changes.
     *
     * Sub-phase 5a.2 (2026-05-22): legacy single-program fields retained
     * for ABI continuity but the active path is the per-JOB slot map
     * `hx_codegen_slots[64]` below. The legacy fields now alias slot[0]
     * by convention when the lazy-init helper populates them for
     * JOB_MD5MD5SALT. New JOBs (e161 etc.) use the slot map exclusively.
     *
     * Sub-phase 5b.3a.0.2 (2026-05-27): slot cap bumped 16 -> 64 to
     * accommodate the Tier 3 HAVAL ship (15 new family members).
     * Post-Tier-3 active codegen entry count = 11 prior + 15 HAV + e347
     * = 27, comfortably below the new 64 cap; headroom carries through
     * Tier 4 (Snefru x2 + GOST) to 30 entries.
     */
    cl_program prog_kernel_b_codegen;     /* legacy: kernelb_hx_e347_phase0 program (5a.5: retire) */
    cl_kernel  kern_kernel_b_codegen;     /* legacy: extracted kernelb_hx_e347_phase0 (5a.5: retire) */
    struct hx_codegen_slot {
        int        job_enum;   /* 0 = empty slot */
        cl_program prog;
        cl_kernel  kern;
    } hx_codegen_slots[64];
    /* Generic hx walker (stage 1a): one template program per walker type,
     * its core generated from the type's hx program (codegen/hx_gen.c). */
    struct hxg_slot {
        int        op;         /* 0 = empty slot */
        cl_program prog;
        cl_kernel  kern;
    } hxg_slots[64];
    /* Phase 4 sub-phase 4a.3 (2026-05-22): Gate 6 register-pressure probe
     * fields removed (kernelb_priv_mem, kernelb_max_wg, kernelb_pref_wg,
     * kernelb_unavailable). The probe + soft-gate fallback to
     * template_phase0 made sense when the legacy hand-written kernel B
     * existed as a fallback target; with the legacy kernel deleted and
     * codegen as the only path, register-pressure failures FATAL via the
     * standard JIT-failure path. If a future probe of the codegen kernel
     * B is wanted, add fresh fields and run the probe against
     * kern_kernel_b_codegen at gpu_opencl_kernelb_codegen_kernel time. */
    /* Per-device buffers for proto dispatch. Allocated lazily at first proto
     * dispatch; sized worst-case (n_words * n_rules slots). All three use
     * create_min_buf + calloc + USE_HOST_PTR per hashcat host-buffer pattern.
     * b_proto_kernelA_state is exactly 12 bytes (3 uints); MIN_BUFFER_BYTES floor
     * applied via create_min_buf. */
    cl_mem     b_proto_packed_buf;        /* kernel A output: packed [len][bytes] candidates */
    cl_mem     b_proto_chunk_index;       /* kernel A output: per-slot byte offsets */
    cl_mem     b_proto_kernelA_state;     /* kernel A counters: [slot_counter, byte_counter, overflow_flag] */
    void      *h_proto_kernelA_state;     /* host calloc buffer for USE_HOST_PTR on b_proto_kernelA_state */
    size_t     b_proto_packed_cap;        /* allocated bytes in b_proto_packed_buf */
    size_t     b_proto_index_cap;         /* allocated bytes in b_proto_chunk_index */
    /* Host-side readback staging for proto hit replay (Phase 4, 2026-05-19).
     * Populated after kernel A completes; caller reads plaintext from
     * h_proto_packed_readback[h_proto_index_readback[slot_idx]] per §7.1.
     * Owned by gpu_opencl.c; do not free externally. */
    void      *h_proto_packed_readback;     /* host copy of b_proto_packed_buf post-kernel-A */
    size_t     h_proto_packed_readback_cap; /* allocated bytes */
    void      *h_proto_index_readback;      /* host copy of b_proto_chunk_index post-kernel-A */
    size_t     h_proto_index_readback_cap;  /* allocated bytes */

    /* RULE-AXIS CHUNKING (Option A, 2026-05-29). cand_cap_bytes: the
     * per-dispatch candidate-buffer cap for the codegen proto path, computed
     * once per device from CL_DEVICE_GLOBAL_MEM_SIZE (or MDXFIND_GPU_CAND_CAP_MB)
     * and cached. 0 = not yet computed (lazy init on first proto dispatch). */
    size_t     cand_cap_bytes;              /* per-dispatch candidate-buffer cap (0 = uncomputed) */

    /* SHAPE-2 resolved-plaintext arena for multi-chunk proto dispatch. When a
     * rules+codegen dispatch spans >1 rule chunk, each chunk's candidate buffer
     * is reused (clobbered by the next chunk's kernel A), so the host MUST
     * resolve every hit's plaintext into this chunk-independent arena BEFORE the
     * next chunk runs. Keyed by a GLOBAL hit ordinal (not the per-chunk slot):
     * h_proto_resolved_off[G] -> byte offset of hit G's [len][bytes] record in
     * h_proto_resolved_buf. The accessor (gpu_opencl_kernelb_proto_plaintext)
     * reads from here when proto_resolved_active is set; single-chunk (e347)
     * dispatch leaves it 0 and uses the legacy h_proto_index/packed path. Grown
     * lazily; only written for actual hits (rare) so real memory is tiny. */
    uint8_t   *h_proto_resolved_buf;        /* arena: packed [len][bytes] per global hit ordinal */
    size_t     h_proto_resolved_buf_cap;    /* allocated bytes */
    size_t     h_proto_resolved_buf_used;   /* bytes written so far this dispatch */
    uint32_t  *h_proto_resolved_off;        /* [G] -> byte offset into h_proto_resolved_buf */
    size_t     h_proto_resolved_off_cap;    /* allocated entries */
    int        proto_resolved_active;       /* 1 = accessor uses the arena (multi-chunk mode) */
};

static struct gpu_device gpu_devs[MAX_GPU_DEVICES];
static int num_gpu_devs = 0;
static int ocl_ready = 0;

/* Phase 5 stage-timing (2026-05-20): per-thread last-dispatch stage micros for
 * the kernel-B PROTO path. Populated inside gpu_opencl_kernelb_dispatch_proto
 * via clGetEventProfilingInfo, read by gpujob_opencl.c's trace emitter via
 * gpu_opencl_kernelb_last_stage_us(). Stored as __thread because the dispatcher
 * runs from per-slot worker threads (yarn pool). All four fields default to 0;
 * 0 means "profiling not available / dispatch did not fire / no event". */
static __thread uint64_t _kb_last_kernel_a_us    = 0;
static __thread uint64_t _kb_last_host_gap_us    = 0;
static __thread uint64_t _kb_last_kernel_b_us    = 0;
static __thread uint64_t _kb_last_queue_wait_a_us = 0;
static __thread int      _kb_last_stage_valid    = 0;

/* ============================================================
 * Dynamic-sizer prototype (2026-05-09) — implementation
 * See block comment + struct dynsize_entry above struct gpu_device.
 * ============================================================ */

/* Dynamic sizing is always on (2026-05-09 user direction) and has no opt-out;
 * salts-per-page is never pinned; the verbose trace is gone. All three were
 * env-driven until 2026-09-16 (MDXFIND_DYNSIZE, _SPP, _DYNSIZE_VERBOSE). They
 * stay as functions because the invariant is worth stating at each caller. */
static int dynsize_is_enabled(void) { return 1; }

/* MDXFIND_SPP pins salts_per_page and takes the servo's feedback out of the
 * loop for the md5salt template, which is how an spp sweep runs without a
 * rebuild per value.  Restored 2026-10-14 while chasing the e31 regression:
 * the priority comment at the spp_default selection still documents this as
 * source 1, but the reader had been reduced to a stub, so there was no way to
 * measure the optimum on a given device. */
static int dynsize_spp_pinned(void) {
    const char *e = getenv("MDXFIND_SPP");
    return (e && *e && atoi(e) > 0);
}

/* MDXFIND_DYNSIZE_VERBOSE=1 prints the servo's per-dispatch decision
 * (action, spp, wall, observed vs EMA).  Restored 2026-10-14: the reader was
 * stubbed to 0, so the one diagnostic that explains WHY the servo settles
 * where it does could not be turned on, and a servo stuck an order of
 * magnitude below the device looked exactly like a converged one. */
static int dynsize_verbose(void) {
    const char *e = getenv("MDXFIND_DYNSIZE_VERBOSE");
    return (e && *e && *e != '0');
}

/* FNV-1a 64-bit over (CL_DEVICE_NAME|CL_DRIVER_VERSION|CL_DEVICE_VENDOR).
 * 16 hex chars output. Stable identifier for per-device cache file. */
static void dynsize_compute_device_uuid(struct gpu_device *d, char *out, size_t outlen) {
    if (!out || outlen < 17) return;
    char devname[256] = {0}, drvver[256] = {0}, vendor[256] = {0};
    if (d && d->dev) {
        clGetDeviceInfo(d->dev, CL_DEVICE_NAME,    sizeof(devname), devname, NULL);
        clGetDeviceInfo(d->dev, CL_DRIVER_VERSION, sizeof(drvver),  drvver,  NULL);
        clGetDeviceInfo(d->dev, CL_DEVICE_VENDOR,  sizeof(vendor),  vendor,  NULL);
    }
    /* FNV-1a 64-bit */
    uint64_t h = 0xCBF29CE484222325ULL;
    const uint64_t prime = 0x100000001B3ULL;
    const char *bufs[3] = { devname, drvver, vendor };
    for (int i = 0; i < 3; i++) {
        const char *s = bufs[i];
        while (*s) { h ^= (uint8_t)*s++; h *= prime; }
        h ^= (uint8_t)'|'; h *= prime;
    }
    snprintf(out, outlen, "%016llx", (unsigned long long)h);
}

/* Idempotent initialiser. Called from the compile helper (eager) AND from the
 * salts_per_page derivation site (lazy fallback).
 *
 * The servo state is NOT persisted (2026-12-01).  It used to be loaded from and
 * saved to ~/.mdxfind/dynsize/<uuid>/kern_md5salt.txt, and every field of that
 * file was a property of the WORKLOAD that wrote it, not of the device: words
 * per batch, rules, masks and salt count all move the pairs/s figure.  A loaded
 * ema_mhz compared today's run against yesterday's; a loaded convergence_count
 * satisfied DYNSIZE_CLIFF_GUARD_COUNT before this run had measured anything, so
 * the first (JIT-laden) dispatch read as a cliff and halved; and the cliff set
 * spp_cap_observed, after which growth could never pass it.  Measured on fpga
 * (GTX 1080, e31, 25,000 salts, 1M words): a saved spp=96 ran 423 s and ended
 * at spp=96; a cold start ran the same 10M-word job in 102 s at spp=65536.
 * The cold start costs nothing measurable, so there is nothing to save. */
static void dynsize_seed(struct dynsize_entry *e) {
    e->current_N           = 64;
    e->current_spp         = 8192;
    e->spp_cap_observed    = DYNSIZE_SPP_MAX;
    e->ema_mhz             = 0.0;
    e->prev_window_ema_mhz = 0.0;
    e->convergence_count   = 0;
    e->plateau_streak      = 0;
    e->loop_weight         = DYNSIZE_LOOP_WEIGHT_INIT;
    e->prev_nsalts_active  = 0;
    e->halves_this_session = 0;
    e->initialized         = 1;
}

/* The servo entry an op is tuned by: e367 has its own (see dynsize_e367). */
static struct dynsize_entry *dynsize_entry_for(struct gpu_device *d, int op) {
    return (op == JOB_MD5_MD5SALTMD5PASS) ? &d->dynsize_e367 : &d->dynsize_md5salt;
}

static void dynsize_ensure_loaded(struct gpu_device *d, int dev_idx) {
    (void)dev_idx;
    if (!d) return;
    if (d->dynsize_md5salt.initialized) return;
    /* Seed at the empirical Pascal optimum (N=64 spp=8192): N=64 sustains
     * 2.03 GH/s on fpga GTX 1080 vs 0.52 GH/s at N=16 (2026-05-11); the
     * servo adapts spp from there. */
    dynsize_seed(&d->dynsize_md5salt);
    dynsize_seed(&d->dynsize_e367);
}

/* Used by the compile helper to choose -DSALT_BATCH=N. Falls back to
 * MDXFIND_SALT_BATCH env var, then default 64 (empirical Pascal
 * optimum per gpu_md5salt_core.cl rev 1.5 + 2026-05-11 fpga 1080
 * measurement: N=64 → 2.03 GH/s vs N=16 → 0.52 GH/s on e31). */
static uint32_t dynsize_compile_time_N(struct gpu_device *d, int dev_idx) {
    /* MDXFIND_SALT_BATCH override, restored 2026-10-14 for the e31 sweep.
     * N is SALT_BATCH: it is both baked into the kernel as -DSALT_BATCH=N
     * (site ~7915) and used to derive salt_axis at dispatch (site ~17135),
     * and those two MUST agree -- so the override belongs here, at the single
     * point both consumers read, rather than at either call site. */
    {
        const char *e = getenv("MDXFIND_SALT_BATCH");
        if (e && *e) {
            int v = atoi(e);
            if (v >= 1 && v <= 256) return (uint32_t)v;
        }
    }
    if (dynsize_is_enabled()) {
        dynsize_ensure_loaded(d, dev_idx);
        if (d->dynsize_md5salt.initialized) {
            return d->dynsize_md5salt.current_N;
        }
    }
    /* 64 is the batch; MDXFIND_SALT_BATCH used to override it. */
    return 64u;
}

/* Shared state (same across all devices) */
/* gpu_op, max_iter, mask_resume, salt_resume, last_mask_start are
 * per-device fields in struct gpu_device for multi-GPU safety */

extern int gpu_op_family(int op);

/* Mask state — defined at file scope below (gpu_opencl_set_mask).
 * Forward-declared here so early functions can read them. */
extern int gpu_mask_n_prepend;
extern int gpu_mask_n_append;
extern uint64_t gpu_mask_total;

/* Phase 1a sub-phase 1a.2 (2026-05-21): CPU mask machinery externs for the
 * A2 dispatch host-upload path. Globals defined in mdxfind.c lines 7474-
 * 7491. The A2 dispatcher reads MaskPrependPattern[] / MaskAppendPattern[]
 * directly and translates the signed classid (-1 for MASK_LITERAL) into
 * the 0xff byte sentinel at upload time (per D9.2.a).
 *
 * Struct definitions mirror mdxfind.c:7474-7475 byte-for-byte; tag names
 * MUST match exactly (struct compatibility across TUs requires identical
 * tag + members). Do NOT widen without coordinated change to mdxfind.c. */
#ifndef MASK_LITERAL_CPU
#define MASK_LITERAL_CPU (-1)
#endif
/* 2026-05-26: raised from 16 to 256 to match mdxfind.c MAX_MASK_POS.
 * Customer mask "?d?d?d?d?d?d?d?d?d?d@myecou.com" (21 positions) was
 * being silently truncated to 16 at parse time. The CPU mask iterator
 * now supports up to 256 positions; this extern array size MUST equal
 * the storage definition in mdxfind.c (currently MaskAppendPattern[256]
 * etc.) or pointer arithmetic across TUs goes UB. Existing call sites
 * here in gpu_opencl.c iterate MIN(MaskPrependLen, MAX_MASK_POS_CPU)
 * for safety; the kernel-side per-side cap of 16 is enforced by the
 * mdxfind.c upload guards plus the kernel-internal `if (npre > 16) npre
 * = 16` clamps. */
#ifndef MAX_MASK_POS_CPU
#define MAX_MASK_POS_CPU 256
#endif
#ifndef MASK_MAX_CLASSES_CPU
#define MASK_MAX_CLASSES_CPU 16
#endif
struct MaskClass { unsigned char chars[256]; int count; };
struct MaskPos   { int classid; unsigned char literal; };
extern struct MaskClass MaskClasses[MASK_MAX_CLASSES_CPU];
extern struct MaskPos   MaskAppendPattern[MAX_MASK_POS_CPU];
extern int                MaskAppendLen;
extern unsigned long long MaskAppendTotal;
extern struct MaskPos   MaskPrependPattern[MAX_MASK_POS_CPU];
extern int                MaskPrependLen;
extern int                Email;
/* -a: the dot width the last dispatch actually used, and the widest local it
 * had to clamp.  Reported at end of run, because a sweep that covered 13 of a
 * 23-character local is indistinguishable from a complete one otherwise. */
/* Defined in mdxfind.c, which is in every build; written here and read at the
 * end of the run.  Both are high-water marks across dispatches. */
extern int gpu_dot_width_used;
extern int gpu_dot_width_asked;
extern int                EmailLocal;
extern unsigned long long MaskPrependTotal;
extern unsigned long long MaskTotal;

#define GPU_MAX_HITS 32768

static uint32_t *h_hits = NULL;

/* ---- GPU Params struct: 128-byte uniform API (must match kernel) ----
 * All uint64 fields first (8-aligned), then uint32 fields, then reserved.
 * Identical layout for OpenCL and Metal. No padding holes.
 *
 * Memo B B1 (2026-05-04): cursor skeleton fields added at offsets 88-111
 * for two-cursor overflow restart (project_memo_b_dispatch_template.md §2,
 * project_memo_b_dispatch_template.md "B1" row of the phase ladder).
 *
 * Rules kernel does NOT read these in B1 -- they're declared so B3 can wire
 * them without bumping the struct layout again. Cursor=0 == today's
 * behavior is the locked contract. Host zeros all six on every dispatch.
 *
 * base_word_idx (80-83) + packed_size (84-87): formerly reserved32[0..1].
 * Packed kernels retired B7.9; renamed to their actual purpose per Phase 1.
 * Two-kernel pipeline (Phase 2+) uses base_word_idx as kernel A source word
 * and packed_size as total bytes in b_packed_buf. Rules dispatch path leaves
 * both zero (unused). Both fields coexist with cursor skeleton in 128 bytes.
 *
 * B6 salt-axis (2026-05-06): num_salts_per_page at offset 112 (was reserved64[0])
 * communicates salt-page size to the kernel for combined_ridx packing.
 * Populated only when the salt-axis is active; ignored by unsalted kernels. */
typedef struct {
    /* 8-byte fields (offset 0-31) */
    uint64_t compact_mask;    /*  0: hash table mask */
    uint64_t mask_start;      /*  8: mask keyspace offset for chunking */
    uint64_t mask_base0;      /* 16: pre-decomposed mask_start positions 0-7 */
    uint64_t mask_base1;      /* 24: pre-decomposed mask_start positions 8-15 */
    /* 4-byte fields (offset 32-79) */
    uint32_t num_words;       /* 32: words in this batch */
    uint32_t num_salts;       /* 36: salts for this dispatch */
    uint32_t salt_start;      /* 40: starting salt index */
    uint32_t max_probe;       /* 44: compact table max probe depth */
    uint32_t hash_data_count; /* 48: entries in hash_data */
    uint32_t max_hits;        /* 52: hit buffer capacity */
    uint32_t overflow_count;  /* 56: overflow table entries */
    uint32_t max_iter;        /* 60: iteration count from -i */
    uint32_t num_masks;       /* 64: mask combinations per chunk */
    uint32_t n_prepend;       /* 68: prepend mask positions (-N) */
    uint32_t n_append;        /* 72: append mask positions (-n) */
    uint32_t iter_count;      /* 76: per-dispatch iteration count (PHPBB3) */
    /* Named fields (offset 80-87): formerly reserved32[2]; renamed Phase 1. */
    uint32_t base_word_idx;   /* 80-83: source word index (was reserved32[0] / word_start).
                               *        Two-kernel pipeline (Phase 2+): kernel A source word.
                               *        Packed kernels (retired B7.9): chunk word offset. */
    uint32_t packed_size;     /* 84-87: bytes in packed candidate data (was reserved32[1]).
                               *        Two-kernel pipeline (Phase 2+): total b_packed_buf bytes. */
    /* B1 cursor skeleton — rules kernel reads as 0 in B1, B3 wires kernel logic. */
    uint32_t input_cursor_start;  /*  88: B3 input cursor (lanes < cursor early-return) */
    uint32_t rule_cursor_start;   /*  92: B3 rule cursor */
    uint32_t inner_iter;          /*  96: BF Phase 1.8 — kernel inner iter count
                                   *       for BF chunks. Repurposed from B3
                                   *       output_cursor_start (zero-read audit
                                   *       2026-05-10). 0 or 1 = bit-identical
                                   *       to today; >1 = each lane processes
                                   *       inner_iter mask values per (word,rule).
                                   *       Cap = 16. Unsalted BF only. */
    uint32_t overflow_first_set;  /* 100: B3 kernel sets to 1 on first overflow */
    uint32_t overflow_first_word; /* 104: B3 word_idx CAS-min target */
    uint32_t num_rules;           /* 108: source rule count for kernel A1/A3;
                                   *      reads as 1 when not applicable
                                   *      (sub-phase 1a.2 rename, was
                                   *      overflow_first_rule, unused in B3) */
    uint64_t num_salts_per_page; /* 112: B6 salt-axis paging (was reserved64[0]) */
    uint32_t algo_mode;          /* 120: B6.6 per-algorithm runtime variant flag (was reserved64[1] high half) */
    uint32_t mask_offset_per_word; /* 124: BF chunk: word stride per BF chunk; 0 == not a BF chunk. Default 0 = today's behavior. */
} OCLParams;

/* ---- Load kernel source from file ---- */
static char *load_kernel_file(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) {
        /* Try gpu/ prefix */
        char buf[512];
        snprintf(buf, sizeof(buf), "gpu/%s", path);
        f = fopen(buf, "r");
    }
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *src = (char *)malloc_lock(sz + 1,"load_kernel");
    fread(src, 1, sz, f);
    src[sz] = 0;
    fclose(f);
    return src;
}

/* ---- Path-a buffer-upload read-back probes (always-on instrumentation) ----
 * After every per-device buffer upload, read back a sentinel slice and
 * memcmp() against the host source. On mismatch, log one descriptive
 * line per failing device with offset/size/expected/actual context, then
 * abort() — the bug must be loud, not silent. Cost is ~12 reads of ~320
 * bytes per device per session, trivial vs run wall time.
 *
 * Compile-time always-on (no #ifdef gates) so the same binary runs on
 * ioblade and SHOOTER. CL_TRUE blocking read serializes against the
 * preceding clEnqueueWriteBuffer, so the probe sees the post-write state.
 */
static void gpu_readback_probe(int dev_idx, cl_command_queue queue, cl_mem buf,
                               size_t off, size_t len, const void *expected,
                               const char *site, const char *bufname) {
    if (!buf || len == 0) return;
    unsigned char tmp[512];
    if (len > sizeof(tmp)) len = sizeof(tmp);
    cl_int err = clEnqueueReadBuffer(queue, buf, CL_TRUE, off, len, tmp,
                                     0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "OpenCL GPU[%d]: PROBE %s/%s read err=%d (off=%zu len=%zu) — skipping verify\n",
                dev_idx, site, bufname, err, off, len);
        return;
    }
    if (memcmp(tmp, expected, len) == 0) return;
    /* Mismatch: dump first 32 bytes of expected vs actual. */
    char e_hex[3 * 32 + 1], a_hex[3 * 32 + 1];
    size_t dump_n = len < 32 ? len : 32;
    const unsigned char *ep = (const unsigned char *)expected;
    int p = 0;
    for (size_t i = 0; i < dump_n; i++) p += snprintf(e_hex + p, sizeof(e_hex) - p, "%02x ", ep[i]);
    p = 0;
    for (size_t i = 0; i < dump_n; i++) p += snprintf(a_hex + p, sizeof(a_hex) - p, "%02x ", tmp[i]);
    fprintf(stderr, "OpenCL GPU[%d]: PROBE FAIL %s/%s off=%zu len=%zu\n"
                    "  expected: %s\n"
                    "  actual:   %s\n",
            dev_idx, site, bufname, off, len, e_hex, a_hex);
    fflush(stderr);
    abort();
}

/* Public accessor: device name (CL_DEVICE_NAME), for end-of-run reports. */
const char *gpu_opencl_device_name(int dev_idx) {
    if (dev_idx < 0 || dev_idx >= num_gpu_devs) return "(unknown)";
    return gpu_devs[dev_idx].name;
}

/* BF Phase 1.6 (2026-05-09): per-device UUID for BF rate-EMA sidecar
 * persistence. Wraps the file-static dynsize_compute_device_uuid (FNV-1a
 * 64-bit over name|driver|vendor). Caller-supplied buffer (>= 17 bytes
 * for 16 hex + NUL). On out-of-range dev_idx, writes empty string. */
void gpu_opencl_dev_uuid(int dev_idx, char *out, size_t out_sz) {
    if (!out || out_sz == 0) return;
    out[0] = 0;
    if (dev_idx < 0 || dev_idx >= num_gpu_devs) return;
    dynsize_compute_device_uuid(&gpu_devs[dev_idx], out, out_sz);
}

/* Public accessor: device PCI BDF (best-effort). Tries CL_DEVICE_PCI_BUS_ID_NV
 * (NVIDIA) and CL_DEVICE_TOPOLOGY_AMD before falling back to a search-by-name
 * via lspci. Result format: "DDDD:BB:DD.F" or "BB:DD.F". Empty string if unknown. */
void gpu_opencl_device_bdf(int dev_idx, char *out, size_t out_sz) {
    if (out_sz == 0) return;
    out[0] = 0;
    if (dev_idx < 0 || dev_idx >= num_gpu_devs) return;
    cl_device_id dev = gpu_devs[dev_idx].dev;
    /* NVIDIA extension: CL_DEVICE_PCI_BUS_ID_NV (0x4008), CL_DEVICE_PCI_SLOT_ID_NV (0x4009) */
    cl_uint bus = 0, slot = 0;
    cl_int err1 = clGetDeviceInfo(dev, 0x4008, sizeof(bus), &bus, NULL);
    cl_int err2 = clGetDeviceInfo(dev, 0x4009, sizeof(slot), &slot, NULL);
    if (err1 == CL_SUCCESS && err2 == CL_SUCCESS) {
        snprintf(out, out_sz, "%02x:%02x.%x", bus & 0xff, (slot >> 3) & 0x1f, slot & 0x7);
        return;
    }
    /* AMD extension: CL_DEVICE_TOPOLOGY_AMD (0x4037) — struct {int, char unused[17], char bus, char dev, char fn} */
    struct { cl_uint type; char data[20]; } topo_amd;
    if (clGetDeviceInfo(dev, 0x4037, sizeof(topo_amd), &topo_amd, NULL) == CL_SUCCESS && topo_amd.type == 1) {
        unsigned char b = (unsigned char)topo_amd.data[17];
        unsigned char d = (unsigned char)topo_amd.data[18];
        unsigned char f = (unsigned char)topo_amd.data[19];
        snprintf(out, out_sz, "%02x:%02x.%x", b, d, f);
        return;
    }
    /* Fallback: leave empty (caller handles "BDF unknown"). */
}

/* ---- Embedded kernel sources (auto-generated from gpu_*.cl via cl2str.py --all) ---- */
#include "gpu_common_str.h"
#include "gpu_md5salt_str.h"
/* gpu_md5saltpass_str.h removed in B8 (2026-05-06): md5saltpass_batch +
 * md5passsalt_batch slab kernels retired — JOB_MD5SALTPASS / JOB_MD5PASSSALT
 * use the unified template path via B6 / B6.4 fan-out. RCS history retained
 * in gpu/RCS/gpu_md5saltpass.cl,v. */
/* gpu_md5iter_str.h removed in B12 (2026-05-08): the FAM_MD5ITER slab kernels
 * (md5_iter_lc + md5_iter_uc) had no live consumer — the rules-engine + tem-
 * plate paths handle JOB_MD5/JOB_MD5UC iteration. The only remaining caller
 * was warm_probe(JOB_MD5/JOB_MD5UC) which gracefully early-returns now that
 * dev_kerns[*][JOB_MD5/UC] resolves to NULL kernel handles. RCS history
 * retained at gpu/RCS/gpu_md5iter.cl,v. */
/* gpu_phpbb3_str.h removed in PHPBB3 carrier ship (2026-05-08): slab kernel
 * phpbb3_batch retired — JOB_PHPBB3 now routes through the unified template
 * path via the PHPBB3 carrier (gpu_phpbb3_core.cl) + max_iter=1 forced
 * dispatch. RCS history retains the slab kernel source at
 * gpu/RCS/gpu_phpbb3.cl,v. */
/* gpu_md5crypt_str.h removed in MD5CRYPT carrier ship (2026-05-08): slab kernel
 * md5crypt_batch retired — JOB_MD5CRYPT now routes through the unified
 * template path via the MD5CRYPT carrier (gpu_md5crypt_core.cl) + max_iter=1
 * forced dispatch. RCS history retains the slab kernel source at
 * gpu/RCS/gpu_md5crypt.cl,v. */
/* gpu_md5_md5saltmd5pass_str.h removed in B8 (2026-05-06): the slab kernel
 * md5_md5saltmd5pass_batch retired — JOB_MD5_MD5SALTMD5PASS uses the unified
 * MD5SALT template via params.algo_mode=4 (B6.8). RCS history retained in
 * gpu/RCS/gpu_md5_md5saltmd5pass.cl,v. */
/* Family B (2026-05-07): gpu_sha1_str.h removed — the FAM_SHA1 slab kernels
 * (hmac_sha1_ksalt_batch + hmac_sha1_kpass_batch) retired. JOB_HMAC_SHA1 /
 * JOB_HMAC_SHA1_KPASS now route through the SHA1SALTPASS unified template.
 * RCS history retained in gpu/RCS/gpu_sha1.cl,v. */
/* gpu_sha256_str.h removed in Family D (2026-05-08): hmac_sha256_ksalt_batch
 * + hmac_sha256_kpass_batch slab kernels retired post-template-path-ship;
 * gpu_sha256.cl whole-file deleted from working tree (mirrors Family J
 * pattern). JOB_HMAC_SHA256 / KPASS now route through SHA256SALTPASS
 * template via algo_mode 5/6 + RUNTIME-gated HMAC body (NEVER `#if`;
 * rev 1.7 Pascal NVIDIA ABORT lesson). RCS history retained at
 * gpu/RCS/gpu_sha256.cl,v. Final HMAC family in the ladder. */
/* gpu_md5mask_str.h removed in B12 (2026-05-08): the FAM_MD5MASK slab kernel
 * md5_mask_batch had no live consumer — JOB_MD5 mask coverage routes through
 * the unified template path (-n/-N integration in B6). The only remaining
 * caller was warm_probe(JOB_MD5) which gracefully early-returns now that
 * dev_kerns[*][JOB_MD5] resolves to a NULL kernel handle. RCS history
 * retained at gpu/RCS/gpu_md5mask.cl,v. */
/* gpu_descrypt_str.h removed in DESCRYPT carrier ship (2026-05-08, Unix-
 * crypt Phase 5): slab kernel descrypt_batch retired -- JOB_DESCRYPT now
 * routes through the unified template path via the hand-written Path A
 * carrier (gpu_descrypt_core.cl) at HASH_WORDS=4 + max_iter=1 forced
 * dispatch. The slab kernel oracle (algorithm correctness reference) is
 * preserved in RCS at gpu/RCS/gpu_descrypt.cl,v; the working tree no
 * longer carries the .cl/_str.h pair. probe_max_dispatch is anchored on
 * FAM_MD5SALT (hmac_md5_ksalt_batch), not FAM_DESCRYPT, so retirement
 * does not require a probe migration. Phase 5 is the FINAL phase of the
 * Unix-crypt ladder (Unix-crypt slab path fully retired across all 5
 * Unix-crypt ops: MD5CRYPT, SHA256CRYPT, SHA512CRYPT, SHA512CRYPTMD5,
 * DESCRYPT). */
#include "gpu_descrypt_core_str.h"
/* B7.9 (2026-05-07): chokepoint pack retirement. Five packed kernel _str.h
 * includes deleted (gpu_md5_packed_str.h, gpu_sha1_packed_str.h,
 * gpu_sha256_packed_str.h, gpu_md4_packed_str.h, gpu_sha512_packed_str.h).
 * The chokepoint pack at mdxfind.c:11199-11374 was retired in this same
 * commit; gpu_opencl_dispatch_packed() and packed_family() were also
 * removed. Mixed CPU+GPU rule workloads now CPU-fallback for the rule-
 * applied bytes (architect-accepted ~5% perf hit per
 * project_b76plus_mask_iter_closure.md §13 Q2 option A1). The 100%-GPU-
 * eligible workload (gpu_legacy_slot_unused == 1, dominant production
 * case) was already bypassing the chokepoint pack via gpu_skip_no_rule_pack
 * — no net change. RCS history retains the .cl + _str.h sources. */
/* B9 (2026-05-07): unsalted slab retirement. The legacy mask short-circuit
 * at mdxfind.c:10911-10951 was the sole reachability path for the 11 unsalted
 * slab kernels; that short-circuit + gpu_try_pack_unsalted() in mdxfind.c
 * were retired in this same commit. The 11 _str.h includes (md5/md4/sha1/
 * sha256/sha512/rmd160/blake2s256/keccak/md6256/wrl/mysql3 unsalted) are
 * gone alongside the .cl/.h sources. All GPU_CAT_MASK ops now route exclu-
 * sively through the unified template path (rules-engine kernel via
 * gpu_opencl_dispatch_md5_rules); a -n/-N mask over 16 positions per side
 * is FATAL at the mdxmain.c upload site while the GPU is active. The
 * gpu_opencl_dispatch_batch() function and the worker's slab dispatch
 * branch (gpujob_opencl.c) STAY — they remain load-bearing for SALTED /
 * SALTPASS ops (PHPBB3, MD5CRYPT, DESCRYPT, HMAC_*, SHA512CRYPT,
 * SHA256CRYPT, BCRYPT) packed via gpu_try_pack (the salted variant) at
 * non-mask-short-circuit call sites. RCS history retains the .cl + _str.h
 * sources. */
/* HMAC-SHA256 kernels (gpu_sha256.cl, FAM_SHA256) RETIRED in Family D
 * (2026-05-08); gpu_sha256.cl whole-file deleted from working tree.
 * JOB_HMAC_SHA256 / JOB_HMAC_SHA256_KPASS now route through the unified
 * SHA256SALTPASS template path via params.algo_mode = 5 / 6. RCS history
 * retained at gpu/RCS/gpu_sha256.cl,v. */
/* B11 cleanup (2026-05-08): 5 retired-kernel `.cl` files + their `_str.h`
 * pairs deleted from the working tree per feedback_remove_retired_gpu_-
 * kernels.md. The `_str.h` includes that previously lived here for
 * Families E/F (gpu_hmac_sha512), G (gpu_hmac_rmd160), H (gpu_hmac_-
 * rmd320), I (gpu_hmac_blake2s), J/K (gpu_streebog) are gone alongside
 * the .cl sources. All five family_source[] slots already NULL (above);
 * the five gpu_*_str symbols had no live readers. RCS history retains
 * the .cl + (where tracked) _str.h sources at gpu/RCS/. */
/* gpu_sha512crypt_str.h removed in SHA512CRYPTMD5 carrier ship (2026-05-08):
 * slab kernel sha512crypt_batch retired -- both JOB_SHA512CRYPT and
 * JOB_SHA512CRYPTMD5 now route through the unified template path via the
 * SHACRYPT shared core (gpu_shacrypt_core.cl at HASH_WORDS=16) +
 * max_iter=1 forced dispatch. SHA512CRYPTMD5's MD5-preprocess is host-
 * side at mdxfind.c:12256-12258. RCS history retains the slab kernel
 * source at gpu/RCS/gpu_sha512crypt.cl,v. probe_max_dispatch is anchored
 * on FAM_MD5SALT, not FAM_SHA512CRYPT, so retirement does not require a
 * probe migration. Phase 4 of the Unix-crypt ladder (final phase; Unix-
 * crypt slab path fully retired). */
/* gpu_sha256crypt_str.h removed in SHA256CRYPT carrier ship (2026-05-08):
 * slab kernel sha256crypt_batch retired -- JOB_SHA256CRYPT now routes
 * through the unified template path via the SHACRYPT shared core
 * (gpu_shacrypt_core.cl at HASH_WORDS=8) + max_iter=1 forced dispatch.
 * RCS history retains the slab kernel source at gpu/RCS/gpu_sha256crypt.cl,v.
 * Phase 2 of the Unix-crypt ladder. */
/* gpu_bcrypt_str.h removed in BCRYPT carrier ship (2026-05-08, Unix-crypt
 * Phase 6): slab kernel bcrypt_batch retired -- JOB_BCRYPT now routes
 * through the unified template path via the hand-written Path A carrier
 * (gpu_bcrypt_core.cl) at HASH_WORDS=6 + max_iter=1 forced dispatch. The
 * slab kernel oracle (algorithm correctness reference) is preserved in RCS
 * at gpu/RCS/gpu_bcrypt.cl,v; the working tree no longer carries the
 * .cl/_str.h pair. probe_max_dispatch is anchored on FAM_MD5SALT (hmac_-
 * md5_ksalt_batch), not FAM_BCRYPT, so retirement does not require a
 * probe migration (warm-probe sizing arms at gpu_opencl.c lines 2820 +
 * 12261 stay live -- they work regardless of slab/template since
 * is_bcrypt is derived from fam == FAM_BCRYPT). Phase 6 of the slab-
 * retirement ladder (final major slab kernel). Compound siblings BCRYPT-
 * MD5 (e451) / BCRYPTSHA1 (e452) / BCRYPTSHA512 (e967) remain CPU-only
 * via gpu_op_category default fall-through; only JOB_BCRYPT singleton
 * is GPU-accelerated. */
#include "gpu_bcrypt_core_str.h"
/* Phase 0/1 GPU rule expansion engine. See project_gpu_rule_engine_design.md. */
#include "gpu_md5_rules_str.h"
/* UTF-32 rule path (2026-09-13).  Three generated kernel sources plus the
 * header-only host side.  gpu_u32_tables_str.h and gpu_u32_walker_str.h are
 * generated from ../combining.h, ../latin_case.h and gpu_u32_walker.inc;
 * The walker is appended to the template programs ONLY when the UTF-32 path
 * is active, so a byte-mode run keeps its cache key.  (gpu_md5_rules32.cl,
 * the UTF-32 rules-program kernels, is no longer compiled: 2026-11-15.) */
/* gpu_u32_tables_str.h is deliberately NOT included: the tables are inlined
 * into gpu_u32_walker.cl by gen_u32_walker.py, so a second copy here would
 * declare every array twice. */
#include "gpu_u32_walker_str.h"
/* The HOST's copy of the two case tables, uploaded as a __global kernel
 * argument.  Generated alongside the device tables from ../latin_case.h. */
#include "gpu_u32_case_host.h"
#include "gpu_u32_host.h"
/* Memo B Phase B2 (2026-05-04): generic dispatch-template skeleton +
 * MD5 algorithm core. Template kernel (template_phase0) is resolved at
 * dispatch time for op == JOB_MD5, and is the only MD5 rules kernel
 * since B5. See project_memo_b_dispatch_template.md §3 (template body)
 * and the B2 row of the phase ladder. */
#include "gpu_md5_core_str.h"
/* Phase 1.9 Tranche A1 (2026-05-10): MD5 brute-force fast-path algorithm
 * core, side-by-side with gpu_md5_core_str. Same MD5 family geometry
 * (HASH_WORDS=4, HASH_BLOCK_BYTES=64) but distinguished in the kernel
 * cache key by an extra defines_str token "BF_FAST_MD5=1" so the two
 * compile to distinct cl_program / cl_kernel objects on each device.
 * A1 body is a verbatim copy of gpu_md5_core.cl rev 1.2 (correctness
 * gate); A2 inlines md5_block + pre-add hoists; A3 host-side mask
 * pre-explosion; A4 vendor intrinsics. Selected at dispatch time by
 * gpu_template_resolve_kernel when bf_fast_eligible is set on the
 * jobg slot (unsalted JOB_MD5, Numrules <= 1, npre==0, napp in [1,8])
 * unless MDXFIND_GPU_FAST_DISABLE=1 forces the slow path. See
 * project_bf_phase19_kernel_parity.md. */
#include "gpu_md5_bf_str.h"
/* Standalone lean brute-force driver (A1, 2026-12-04): composed with a core
 * INSTEAD of gpu_template_str, dropping the rules walker + UTF-32 arm that make
 * template_phase0 a ~25k-instruction / ~3k-spill kernel. See gpu_bruteforce.cl. */
#include "gpu_bruteforce_str.h"
/* Memo B Phase B4 (2026-05-04): SHA1 algorithm core for the generic
 * dispatch template. Parallel to gpu_md5_core_str — selected at template
 * compile time via defines_str = "HASH_WORDS=5,HASH_BLOCK_BYTES=64".
 * The same gpu_template.cl source text is used for both; the R3 cache-key
 * fix ensures distinct cache entries per (algorithm) instantiation. */
#include "gpu_sha1_core_str.h"
/* Memo B Phase B4 fan-out (2026-05-04): SHA256/SHA224/MD4 algorithm cores
 * for the generic dispatch template. Parallel to gpu_sha1_core_str —
 * selected at template compile time via defines_str (HASH_WORDS=8 / 7
 * respectively for SHA256/SHA224; HASH_WORDS=4 for MD4 — identical to
 * MD5 but distinct cache-key by source text). */
#include "gpu_sha256_core_str.h"
#include "gpu_sha224_core_str.h"
#include "gpu_md4_core_str.h"
/* Memo B Phase B5 sub-batch 1 (2026-05-04): SHA384/SHA512 algorithm cores.
 * First 64-bit-state algorithms in the family. Defines:
 *   SHA384: HASH_WORDS=12,HASH_BLOCK_BYTES=128 (truncates 6 ulong = 12 uint32)
 *   SHA512: HASH_WORDS=16,HASH_BLOCK_BYTES=128
 * Both share the sha512_block compression primitive (gpu_common.cl). */
#include "gpu_sha384_core_str.h"
#include "gpu_sha512_core_str.h"
/* Memo B Phase B5 sub-batch 2 (2026-05-05): RIPEMD-160 / RIPEMD-320 algorithm
 * cores. RIPEMD-160: 5 × uint32 LE state, 64-byte block, HASH_WORDS=5,
 * HASH_BLOCK_BYTES=64. RIPEMD-320: 10 × uint32 LE state (no merge of dual
 * pipeline at end), 64-byte block, HASH_WORDS=10. Both use LE message-word
 * layout (like MD5; UNLIKE the SHA family) and no-bswap probe / emit. The
 * compression primitives (rmd160_block / rmd320_block) live in gpu_common.cl. */
#include "gpu_ripemd160_core_str.h"
#include "gpu_ripemd320_core_str.h"
/* Memo B Phase B5 sub-batch 3 (2026-05-06): BLAKE2 family algorithm cores
 * for the generic dispatch template. Three algorithms wired:
 *   BLAKE2S-256:  HASH_WORDS=8,  HASH_BLOCK_BYTES=64  (LE per uint32,
 *                                                     b2s_compress)
 *   BLAKE2B-256:  HASH_WORDS=8,  HASH_BLOCK_BYTES=128 (4-of-8 ulong → 8
 *                                                     uint32 LE pairs,
 *                                                     b2b_compress NEW)
 *   BLAKE2B-512:  HASH_WORDS=16, HASH_BLOCK_BYTES=128 (full 8 ulong → 16
 *                                                     uint32 LE pairs)
 * BLAKE2 differs structurally from MD-style: state carries a byte counter
 * t[2] + finalization flag f[2] in addition to the digest chaining. The
 * counter+flag are kept INSIDE the per-algo state struct (Memo B brief §
 * sub-batch 3) so template_transform's signature is unchanged across the
 * 9 pre-existing cores. */
#include "gpu_blake2s256_core_str.h"
#include "gpu_blake2b256_core_str.h"
#include "gpu_blake2b512_core_str.h"
/* Memo B Phase B5 sub-batch 4 (2026-05-03): SHA3 / Keccak family algorithm
 * cores. EIGHT algorithms wired (KECCAK-{224,256,384,512} suffix=0x01,
 * SHA3-{224,256,384,512} suffix=0x06). Sponge construction with rate per
 * algorithm (HASH_BLOCK_BYTES = rate). Shared keccakf1600() in gpu_common.cl
 * rev 1.14+. EMIT_HIT widths reused across pairs (224→7, 256→8, 384→12,
 * 512→16). Keccak vs SHA3 differ ONLY in the suffix byte applied during
 * pad-finalize; same rate, same state shape, same h[] decomposition. */
#include "gpu_keccak224_core_str.h"
#include "gpu_keccak256_core_str.h"
#include "gpu_keccak384_core_str.h"
#include "gpu_keccak512_core_str.h"
#include "gpu_sha3_224_core_str.h"
#include "gpu_sha3_256_core_str.h"
#include "gpu_sha3_384_core_str.h"
#include "gpu_sha3_512_core_str.h"
/* Memo B Phase B5 sub-batch 5a (2026-05-03), Tier 1: SHA384RAW + SHA512RAW.
 * Mirror gpu_sha384_core.cl / gpu_sha512_core.cl byte-for-byte EXCEPT for
 * template_iterate, which re-feeds the BINARY digest (48/64 bytes) instead
 * of hex-encoding it. CPU references at mdxfind.c JOB_SHA384RAW (line 27744)
 * and JOB_SHA512RAW (line 27579). */
#include "gpu_sha384raw_core_str.h"
#include "gpu_sha512raw_core_str.h"
/* Memo B Phase B5 sub-batch 6 (2026-05-03), Tier A: MD5RAW + SHA1RAW + SHA256RAW.
 * Mirror gpu_md5_core.cl / gpu_sha1_core.cl / gpu_sha256_core.cl byte-for-byte
 * EXCEPT for template_iterate, which re-feeds the BINARY digest (16/20/32 bytes)
 * instead of hex-encoding it. CPU references at mdxfind.c JOB_MD5RAW (line 24237),
 * JOB_SHA1RAW (line 26321), and JOB_SHA256RAW (line 27405). */
#include "gpu_md5raw_core_str.h"
#include "gpu_sha1raw_core_str.h"
#include "gpu_sha256raw_core_str.h"
/* Memo B Phase B5 sub-batch 6 (2026-05-03), Tier C: SQL5. SHA1(SHA1(p))
 * with UPPERCASE-hex feedback in the iter step. Per-algo template_state
 * holds two SHA1 chains. CPU reference at mdxfind.c JOB_SQL5 (line 25301). */
#include "gpu_sql5_core_str.h"
/* MD5SHA256 (e179): SHA-256 of the candidate, hex-encoded to 64 ASCII
 * bytes, then iterated MD5.  SHA-256 is applied ONCE, at x01; the iter
 * step is MD5-only.  CPU reference at mdxfind.c `case JOB_MD5SHA256`. */
#include "gpu_md5sha256_core_str.h"
/* Memo B Phase B6.11 (2026-05-06): SHA1DRU (Drupal SHA1, hashcat -m 7900).
 * First 1M-iteration algorithm on the unified template path. SHA1(pass) +
 * 1M iters of SHA1(hex_lc(state) || pass); ONE probe at the final state.
 * Implementation puts the 1M-loop inside template_finalize and uses
 * max_iter=1 (host-forced) so the kernel's outer iter loop runs once and
 * never calls template_iterate (which is a stub). CPU reference at
 * mdxfind.c JOB_SHA1DRU (lines 14261-14285). */
#include "gpu_sha1dru_core_str.h"
/* Memo B Phase B7.7b (2026-05-07): MD6256 (-m 17800). Final M5 closure
 * from B9 gate-fail — JOB_MD6256 admitted to the rules-engine path.
 * MD6-256 single-block leaf compression with 89-ulong N input + 1753-ulong
 * A working array. defines_str: HASH_WORDS=8,HASH_BLOCK_BYTES=64,
 * BASE_ALGO=md6. CPU reference at mdxfind.c JOB_MD6256 (lines 25836-25855). */
#include "gpu_md6256_core_str.h"
/* Memo B Phase B5 sub-batch 6 (2026-05-03), Tier B: NTLMH. MD4 of the
 * UTF-16LE form of p, BOTH variants the CPU computes (iconv and byte
 * zero-extend) since 2026-09-15. CPU reference at mdxfind.c JOB_NTLMH
 * (case body at mdxfind.c:19254-19277). */
#include "gpu_ntlmh_core_str.h"
/* Memo B Phase B5 sub-batch 8 (2026-05-05): MD4UTF16 (-m e496).
 * MD4(iconv(UTF-8 -> UTF-16LE)(p)) since 2026-09-15, with iter loop
 * support (Maxiter > 1 feeds back hex of prior digest as
 * UTF-16LE-zero-extend input — hex is ASCII so the two agree there).
 * CPU reference at mdxfind.c JOB_MD4UTF16 (case body at
 * mdxfind.c:19070-19097). */
#include "gpu_md4utf16_core_str.h"
/* Memo B Phase B5 sub-batch 7 (2026-05-05): MYSQL3 (-m e456). Legacy MySQL
 * OLD_PASSWORD() hash, 64-bit output, per-byte arithmetic accumulator.
 * Iter step feeds back lowercase-hex (16 ASCII chars) of prior digest.
 * CPU reference at mdxfind.c JOB_MYSQL3 (line 25177-25187) and the
 * mysql3() function at mdxfind.c:3494-3513. */
#include "gpu_mysql3_core_str.h"
/* Memo B Phase B5 sub-batch 6.5 (2026-05-05): WRL (-m e5). Whirlpool
 * 512-bit hash. Miyaguchi-Preneel over 64-byte BE block; iter step
 * re-feeds 128 lowercase hex chars of prior digest. CPU reference at
 * mdxfind.c JOB_WRL (line 28014-28025). */
#include "gpu_wrl_core_str.h"
/* B5 sub-batch 5b retry (2026-05-06): Streebog-256/512 (-m e430/e431).
 * GOST R 34.11-2012. 64-byte block, 12-round LPS-keyed compression with
 * 16 KB __constant SBOB_SL64 + 768 B SBOB_RC64. SBOG_LPS rewritten to use
 * shift-then-mask access matching WRL_OP (RDNA4 gfx1201 mitigation). */
#include "gpu_streebog256_core_str.h"
#include "gpu_streebog512_core_str.h"
/* B6 salt-axis (2026-05-06): MD5SALT (hashcat -m 10) double-MD5 chain
 * MD5(hex32(MD5(p)) || salt). MD5SALTPASS (hashcat -m 20) simple
 * prepend MD5(salt || pass). Both compiled with -DGPU_TEMPLATE_HAS_SALT=1
 * plus distinct SALT_POSITION tokens (APPEND_TO_HEX32 / PREPEND) so the
 * kernel-cache key disambiguates them. CPU reference at mdxfind.c
 * JOB_MD5SALT (lines 21943-21974) and JOB_MD5SALTPASS (lines 15776-15832). */
#include "gpu_md5salt_core_str.h"
#include "gpu_md5saltpass_core_str.h"
/* B6.1 SHA1 fan-out (2026-05-06): SHA1SALTPASS (hashcat -m 110) =
 * SHA1(salt || pass). First SHA-family salted variant. Cache disambiguated
 * from MD5SALTPASS via HASH_WORDS=5 + BASE_ALGO=sha1 tokens. CPU reference
 * at mdxfind.c JOB_SHA1SALTPASS (lines 14369-14418). */
#include "gpu_sha1saltpass_core_str.h"
/* B6.2 SHA256 fan-out (2026-05-06): SHA256SALTPASS (hashcat -m 1410) =
 * SHA256(salt || pass). Second SHA-family salted variant. Cache
 * disambiguated from SHA1SALTPASS via HASH_WORDS=8 + BASE_ALGO=sha256
 * tokens (HASH_WORDS, BASE_ALGO both differ). CPU reference at mdxfind.c
 * JOB_SHA256SALTPASS (lines 27603-27651). */
#include "gpu_sha256saltpass_core_str.h"
/* B6.3 SHA224 fan-out (2026-05-06): SHA224SALTPASS (hashcat -m 1310) =
 * SHA224(salt || pass). Third SHA-family salted variant — sha256_block
 * compression with 7-word truncated output. Cache disambiguated from
 * SHA256SALTPASS via HASH_WORDS=7 (vs 8); from SHA1SALTPASS via
 * HASH_WORDS=7 + BASE_ALGO=sha256 (both axes differ); from MD5SALTPASS
 * via HASH_WORDS=7 + BASE_ALGO=sha256 (both axes differ). CPU reference
 * at mdxfind.c JOB_SHA224SALTPASS. */
#include "gpu_sha224saltpass_core_str.h"
/* B6.4 MD5PASSSALT fan-out (2026-05-06): first APPEND-shape salted variant.
 * Auto-generated by gpu/codegen/codegen.py from gpu/codegen/specs.py;
 * matches the unified template extension protocol used by MD5SALT,
 * MD5SALTPASS, SHA1SALTPASS, SHA256SALTPASS, SHA224SALTPASS. CPU reference
 * at mdxfind.c JOB_MD5PASSSALT. */
#include "gpu_md5passsalt_core_str.h"
/* B6.5 SHA1PASSSALT fan-out (2026-05-06): first SHA-family APPEND-shape
 * salted variant. Auto-generated by gpu/codegen/codegen.py from
 * gpu/codegen/specs.py; cache disambiguated from SHA1SALTPASS via
 * SALT_POSITION=APPEND (vs PREPEND); same BASE_ALGO=sha1 + HASH_WORDS=5
 * axes. Authors finalize_append_be.cl.frag which unblocks future
 * SHA-family APPEND variants (SHA256PASSSALT becomes pure spec reuse).
 * CPU reference at mdxfind.c JOB_SHA1PASSSALT (lines 14227-14270). */
#include "gpu_sha1passsalt_core_str.h"
/* B6.7 SHA256PASSSALT fan-out (2026-05-06): second SHA-family APPEND-shape
 * salted variant — pure spec reuse. Auto-generated by gpu/codegen/codegen.py
 * from gpu/codegen/specs.py; cache disambiguated from SHA256SALTPASS via
 * SALT_POSITION=APPEND (vs PREPEND); same BASE_ALGO=sha256 + HASH_WORDS=8
 * axes. Reuses sha256_style_salted.cl.tmpl + finalize_append_be.cl.frag
 * — no new template/fragment authored. CPU reference at mdxfind.c
 * JOB_SHA256PASSSALT (lines 27639-27677). */
#include "gpu_sha256passsalt_core_str.h"
/* B6.9 SHA512 fan-out (2026-05-06): SHA512SALTPASS — first 64-bit-state
 * salted variant. Auto-generated by gpu/codegen/codegen.py from
 * gpu/codegen/specs.py; cache disambiguated from every other salted
 * template via HASH_BLOCK_BYTES=128 (the 128-byte block is unique to
 * the SHA-384/512 family among salted variants on the codegen path) +
 * HASH_WORDS=16 + BASE_ALGO=sha512. Authors a sibling main template
 * (sha512_style_salted.cl.tmpl) AND a sibling fragment
 * (finalize_prepend_be64.cl.frag) — width-bearing constants
 * (block_size, word_width, length-field-width) live in the template
 * + fragment, not parameterized into the SHA-256 versions. CPU
 * reference at mdxfind.c JOB_SHA512SALTPASS (lines 13981-14023). */
#include "gpu_sha512saltpass_core_str.h"
/* B6.10 SHA512PASSSALT fan-out (2026-05-06): SHA512PASSSALT — second
 * 64-bit-state salted variant. FINAL B6 ladder step. APPEND-shape
 * sibling of SHA512SALTPASS (B6.9). Same SHA-512 family compression
 * + 8 ulong state + 128-byte block + 128-bit length field; only the
 * salt POSITION at template_finalize differs (APPEND vs PREPEND).
 * Cache disambiguated via SALT_POSITION=APPEND in defines_str (vs
 * PREPEND); same BASE_ALGO=sha512 + HASH_WORDS=16 + HASH_BLOCK_BYTES=128
 * axes — single-axis delta. Pure spec reuse on the SHA-512 main
 * template (sha512_style_salted.cl.tmpl, salt-position-agnostic per
 * B6.9), plus ONE new fragment authoring (finalize_append_be64.cl.frag —
 * sibling of finalize_prepend_be64.cl.frag, same width-bearing reasons
 * as the 32-bit BE APPEND/PREPEND pair). CPU reference at mdxfind.c
 * JOB_SHA512PASSSALT (lines 14069-14127). */
#include "gpu_sha512passsalt_core_str.h"
/* Family E HMAC-SHA384 carrier (2026-05-08): SHA384SALTPASS-shaped carrier
 * core. Auto-generated by gpu/codegen/codegen.py from gpu/codegen/specs.py
 * (sha384saltpass spec, template_enum_value=46). Carries HMAC-SHA384
 * (e543) and HMAC-SHA384_KPASS (e796) via the algo_mode 5/6 HMAC body in
 * finalize_prepend_be64.cl.frag (gated on HASH_WORDS == 12 && algo_mode
 * >= 5u). No JOB_SHA384SALTPASS algorithm exists in mdxfind; the mode-0
 * SHA384(salt||pass) main body is structurally unreachable in production
 * (host always sets algo_mode 5 or 6 for HMAC-SHA384 dispatch). Cache
 * disambiguated from SHA512SALTPASS via HASH_WORDS=12 (vs 16) — same
 * BASE_ALGO=sha512 since the compression primitive is identical
 * (sha512_block). EMIT_HIT_12 emits 6 ulong = 48 bytes (matches HMAC-
 * SHA384's 48-byte digest). CPU reference for the HMAC-SHA384 KSALT/KPASS
 * paths at mdxfind.c HMAC_start (line 29406+) / HMAC_KPASS_start (line
 * 29509+) cases JOB_HMAC_SHA384 (line 29369) / JOB_HMAC_SHA384_KPASS
 * (line 29522). */
#include "gpu_sha384saltpass_core_str.h"
/* Family G HMAC-RIPEMD-160 carrier (2026-05-08): RIPEMD160SALTPASS-shaped
 * carrier core. Auto-generated by gpu/codegen/codegen.py from gpu/codegen/-
 * specs.py (ripemd160saltpass spec, template_enum_value=48). Carries
 * HMAC-RMD160 (e211) and HMAC-RMD160_KPASS (e798) via the algo_mode 5/6
 * HMAC body in finalize_prepend_rmd.cl.frag (gated on HASH_WORDS == 5 &&
 * algo_mode >= 5u). No JOB_RIPEMD160SALTPASS algorithm exists in mdxfind;
 * the mode-0 RMD160(salt||pass) main body is structurally unreachable in
 * production (host always sets algo_mode 5 or 6 for HMAC-RMD160 dispatch).
 * Cache disambiguated from SHA1SALTPASS via BASE_ALGO=ripemd160 (vs sha1)
 * — same HASH_WORDS=5 + HASH_BLOCK_BYTES=64 axes; the BASE_ALGO axis is
 * load-bearing (ripemd160_block has different compression rounds and 2-arg
 * call signature vs sha1_block's BE compression). EMIT_HIT_5 emits 5 LE
 * uint32 = 20 bytes (matches HMAC-RMD160's 20-byte digest). CPU reference
 * for the HMAC-RMD160 KSALT/KPASS paths at mdxfind.c HMAC_start /
 * HMAC_KPASS_start cases JOB_HMAC_RMD160 (line 29391) / JOB_HMAC_RMD160_-
 * KPASS (line 29584). */
#include "gpu_ripemd160saltpass_core_str.h"
/* Family H HMAC-RIPEMD-320 carrier (2026-05-08): RIPEMD320SALTPASS-shaped
 * carrier core. Auto-generated by gpu/codegen/codegen.py from gpu/codegen/-
 * specs.py (ripemd320saltpass spec, template_enum_value=49). Carries
 * HMAC-RMD320 (e213) and HMAC-RMD320_KPASS (e799) via the algo_mode 5/6
 * HMAC body in finalize_prepend_rmd.cl.frag (gated on HASH_WORDS == 10 &&
 * algo_mode >= 5u). No JOB_RIPEMD320SALTPASS algorithm exists in mdxfind;
 * the mode-0 RMD320(salt||pass) main body is structurally unreachable in
 * production (host always sets algo_mode 5 or 6 for HMAC-RMD320 dispatch).
 * Cache disambiguated from RIPEMD160SALTPASS via HASH_WORDS=10 (vs 5) +
 * BASE_ALGO=rmd320 (vs rmd160). EMIT_HIT_10 emits 10 LE uint32 = 40 bytes
 * (matches HMAC-RMD320's 40-byte digest). CPU reference for the HMAC-
 * RMD320 KSALT/KPASS paths at mdxfind.c HMAC_start / HMAC_KPASS_start
 * cases JOB_HMAC_RMD320 (line 29428) / JOB_HMAC_RMD320_KPASS (line
 * 29616). */
#include "gpu_ripemd320saltpass_core_str.h"
/* Family I HMAC-BLAKE2S carrier (2026-05-08): Path A hand-written core for
 * HMAC-BLAKE2S (e828). Hand-written (vs codegen emission) because BLAKE2's
 * counter+flag state struct + 4-arg b2s_compress primitive don't fit the
 * codegen tool's MD-style fragment family. The HMAC body is inlined inside
 * template_finalize gated on algo_mode == 5u; no production
 * JOB_BLAKE2SSALTPASS exists, so mode-0 of this kernel is structurally
 * unreachable. Cache disambiguated from BLAKE2S256 unsalted core via the
 * HAS_SALT=1 axis (absent in the unsalted defines_str). CPU reference
 * for the HMAC-BLAKE2S path at mdxfind.c JOB_HMAC_BLAKE2S (line 30341).
 * Slab oracle (whole-file retired in same commit): gpu_hmac_blake2s.cl
 * hmac_blake2s_kpass_batch (lines 38-97). */
#include "gpu_hmac_blake2s_core_str.h"
/* Family J HMAC-STREEBOG-256 carrier (2026-05-08): hand-written Path A
 * sibling of gpu_streebog256_core.cl, mirrors Family I (HMAC-BLAKE2S)
 * structure. Two algo_modes: 5 = JOB_HMAC_STREEBOG256_KSALT (e838),
 * 6 = JOB_HMAC_STREEBOG256_KPASS (e837). Hand-written rather than codegen
 * because Streebog's compression primitive (streebog_g + streebog_hash_priv
 * with 16 KB __constant SBOB_SL64 table + 12-round AES-like rounds) doesn't
 * fit the codegen tool's MD-style fragment family. The HMAC body is
 * inlined inside template_finalize gated on algo_mode >= 5u (collapses
 * KSALT + KPASS to a single branch since the kernel-side math is identical;
 * the host's algo_mode setter and salt-Judy plumbing distinguishes the
 * two). No production JOB_STREEBOG256SALTPASS exists, so mode-0 of this
 * kernel is structurally unreachable. Cache disambiguated from STREEBOG-256
 * unsalted core via HAS_SALT=1 + HMAC_KSALTPASS=1 axes (absent in the
 * unsalted defines_str). CPU references for the HMAC-STREEBOG-256 paths at
 * mdxfind.c JOB_HMAC_STREEBOG256_KPASS (line 30764) + JOB_HMAC_STREEBOG256_-
 * KSALT (line 30822). Slab oracles surgically retired in same commit:
 * gpu_streebog.cl hmac_streebog256_kpass_batch (lines 837-900) +
 * hmac_streebog256_ksalt_batch (lines 902-966). KEEP streebog512 HMAC
 * kernels (Family K scope). */
#include "gpu_hmac_streebog256_core_str.h"
/* Family K HMAC-STREEBOG-512 carrier (2026-05-08): hand-written Path A
 * sibling of gpu_streebog512_core.cl, mirrors Family J at HASH_WORDS=16.
 * Two algo_modes: 5 = JOB_HMAC_STREEBOG512_KSALT (e840), 6 = JOB_HMAC_-
 * STREEBOG512_KPASS (e839). Hand-written rather than codegen because
 * Streebog's compression primitive (streebog_g + streebog_hash_priv with
 * 16 KB __constant SBOB_SL64 table + 12-round AES-like rounds) doesn't
 * fit the codegen tool's MD-style fragment family. The HMAC body is
 * inlined inside template_finalize gated on algo_mode >= 5u (collapses
 * KSALT + KPASS to a single branch since the kernel-side math is
 * identical; the host's algo_mode setter and salt-Judy plumbing
 * distinguishes the two). No production JOB_STREEBOG512SALTPASS exists,
 * so mode-0 of this kernel is structurally unreachable. Cache
 * disambiguated from STREEBOG-512 unsalted core via HAS_SALT=1 +
 * HMAC_KSALTPASS=1 axes (absent in the unsalted defines_str). Final
 * HMAC family in the ladder. CPU references for the HMAC-STREEBOG-512
 * paths at mdxfind.c JOB_HMAC_STREEBOG512_KPASS (line 30918) +
 * JOB_HMAC_STREEBOG512_KSALT (line 30975). Slab oracles surgically
 * retired in same commit: gpu_streebog.cl hmac_streebog512_kpass_batch
 * (lines 859-923) + hmac_streebog512_ksalt_batch (lines 925-989). */
#include "gpu_hmac_streebog512_core_str.h"
/* PHPBB3 carrier (2026-05-08): hand-written Path A salted-template core
 * for JOB_PHPBB3 (e455). Iterated MD5 chain (count decoded from salt
 * byte 3 via phpitoa64) INSIDE template_finalize; max_iter=1 forced
 * host-side. CPU reference: mdxfind.c JOB_PHPBB3 (lines 13415-13628).
 * Slab oracle: gpu_phpbb3.cl phpbb3_batch (retired in same commit). */
#include "gpu_phpbb3_core_str.h"
/* MD5CRYPT carrier (2026-05-08): hand-written Path A salted-template core
 * for JOB_MD5CRYPT (e511). Iterated MD5 chain (1000 fixed iters per BSD
 * $1$ md5crypt) INSIDE template_finalize; max_iter=1 forced host-side.
 * CPU reference: mdxfind.c JOB_MD5CRYPT (lines 13017-13117). Slab oracle:
 * gpu_md5crypt.cl md5crypt_batch (retired in same commit). Phase 1 of
 * the Unix-crypt ladder. */
#include "gpu_md5crypt_core_str.h"
/* SHACRYPT shared core (2026-05-08): hand-written Path A salted-template
 * core for JOB_SHA256CRYPT (e512), JOB_SHA512CRYPT (e513), and JOB_-
 * SHA512CRYPTMD5 (e510). 5-step glibc crypt-sha2 chain INSIDE template_-
 * finalize; rounds loop honors "rounds=N$" salt prefix (clamp 1000..
 * 999999999, default 5000). max_iter=1 forced host-side. CPU reference:
 * mdxfind.c shared crypt_round body at lines 12177-12290 + width-specific
 * b64 permutation tables at 12300+ (cryptlen=64) / 12753+ (cryptlen=32).
 * Slab oracles: gpu_sha256crypt.cl sha256crypt_batch (Phase 2 retirement)
 * + gpu_sha512crypt.cl sha512crypt_batch (Phase 3 retirement candidate).
 * Phase 2 ship 2026-05-08 instantiates this shared core at HASH_WORDS=8
 * for SHA256CRYPT only. Single include serves all Phase-2/3/4
 * instantiations -- HASH_WORDS, BASE_ALGO, and (Phase 4) algo_mode
 * tokens differ at compile time per gpu_opencl_template_compile_*
 * defines_str. */
#include "gpu_shacrypt_core_str.h"
/* Two-kernel pipeline Phase 2+3 kernel sources (Phase 4, 2026-05-19).
 * Gated behind MDXFIND_KERNEL_B_PROTO env flag at build time (program builds
 * are lazy and env-gated; includes are compile-time unconditional so the
 * linker sees the string constants regardless, which is fine — zero runtime
 * cost when the env flag is not set). */
#include "gpu_kernel_a_rules_str.h"   /* Phase 1a A1: renamed from gpu_cand_rules_str.h */
/* gpu_kernelb_md5md5salt_nocache_str.h: include removed 2026-05-22 per
 * Phase 4 sub-phase 4a.3. The hand-written kernel B (broken md5md5salt
 * variant) was deleted from the source tree; hx-codegen is the only
 * OpenCL path for JOB_MD5MD5SALT. RCS history retained under
 * gpu/RCS/gpu_kernelb_md5md5salt_nocache*.cl,v + *_str.h,v.
 *
 * gpu_kernelb_md5md5salt_cache_str.h: include removed 2026-05-20 per
 * salt-axis amortization spec row 4. Cache variant .cl preserved in RCS
 * for history; _str.h retired from build. */
#include "gpu_template_str.h"
/* Old monolithic kernel source removed — per-family compilation now.
 * See gpu_common_str.h + gpu_*_str.h
 *
 * REMOVED: ~300 lines of inline kernel string (kernel_source_embedded_unused)
 */

/* ---- List GPU devices and exit (called early from option parsing) ---- */
void gpu_opencl_list_devices(void) {
    if (opencl_dynload_init() != 0) {
        fprintf(stderr, "  OpenCL library not found.\n");
        exit(0);
    }
    cl_platform_id plats[8];
    cl_uint nplat = 0;
    cl_int err = clGetPlatformIDs(8, plats, &nplat);
    if (err != CL_SUCCESS || nplat == 0) {
        fprintf(stderr, "  No OpenCL platforms found.\n");
        exit(0);
    }
    int idx = 0;
    for (cl_uint p = 0; p < nplat; p++) {
        cl_device_id devs[64];
        cl_uint ndev = 0;
        err = clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, 64, devs, &ndev);
        if (err != CL_SUCCESS || ndev == 0) continue;
        for (cl_uint d = 0; d < ndev; d++) {
            char dname[256];
            cl_ulong gmem = 0;
            clGetDeviceInfo(devs[d], CL_DEVICE_NAME, sizeof(dname), dname, NULL);
            clGetDeviceInfo(devs[d], CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, NULL);
            fprintf(stderr, "  GPU[%d]: %s (%llu MB)\n", idx, dname,
                    (unsigned long long)(gmem / (1024*1024)));
            idx++;
        }
    }
    if (idx == 0) fprintf(stderr, "  No GPU devices found.\n");
    exit(0);
}

/* ---- GPU device filter ---- */
extern int gpu_device_filter_set;
extern int GPUForce;
extern int gpu_device_allowed[];

static int device_allowed(int idx) {
    if (!gpu_device_filter_set) return 1;
    if (idx < 0 || idx >= 64) return 0;
    return gpu_device_allowed[idx];
}

/* ---- Helper ---- */
#define OCL_CHECK(call, msg) do { cl_int _e = (call); if (_e != CL_SUCCESS) { \
    fprintf(stderr, "OpenCL error %d: %s\n", _e, msg); return -1; } } while(0)

static cl_mem dev_buf(struct gpu_device *d, size_t size, cl_mem_flags flags) {
    cl_int err;
    size_t alloc = size ? size : 4;
    cl_mem b = clCreateBuffer(d->ctx, flags, alloc, NULL, &err);
    if (!b || err != CL_SUCCESS)
        GPU_FATAL("dev_buf alloc size=%zu flags=0x%lx err=%d",
                  alloc, (unsigned long)flags, err);
    return b;
}

/* Allocate a cl_mem with a minimum allocation of MIN_BUFFER_BYTES.
 *
 * Why: NVIDIA's Windows OpenCL driver validates buffer-vs-signature
 * compatibility at clEnqueueNDRangeKernel time and rejects small (<256 B)
 * cl_mem objects against `__global uint *` / `__global ulong *` kernel
 * signatures with CL_INVALID_KERNEL_ARGS. The kernel side correctly guards
 * `if (gid < count)` before any access, but the static analyzer doesn't
 * honor those runtime guards. The fix is to over-allocate so the buffer
 * looks "real" to the validator, then write actual data into the prefix
 * and zero-pad the unused tail.
 *
 * Reproduced on Shooter's 12-GPU RTX 4090 Windows rig (bug2a/bug2b,
 * 2026-05-04). Linux NVIDIA always accepts these tiny buffers; Windows
 * NVIDIA rejects. ioblade Linux validation cannot reproduce locally —
 * the gates run on Linux are necessary-but-not-sufficient; Shooter's
 * Windows run is the definitive Truth Test.
 *
 * The split create + fill + write pattern (instead of CL_MEM_COPY_HOST_PTR
 * with a temporary padded host buffer) keeps the alloc identical for the
 * already-large case, and avoids any extra host allocation when the data
 * is large enough already.
 *
 * If host_data == NULL, the buffer is just zero-padded (no data write).
 * Suitable for read-write buffers that the kernel zero-inits / fills.
 */
#define MIN_BUFFER_BYTES 4096

/* Zero a device buffer, tolerating drivers that reject clEnqueueFillBuffer.
 *
 * The symbol resolving does NOT mean the call works. NVIDIA's OpenCL 1.2 on
 * Fermi (CUDA 9.0.368, Tesla M2070) returns CL_INVALID_OPERATION (-59) for a
 * fill on a buffer that the same device accepts via a host-staged write. That
 * is the case create_min_buf below has carried a fallback for since the
 * 1.1-era drivers; the dispatch-path site did not, and it turned the failure
 * into a SILENT wrong answer -- gp hashed 400,002 words, reported 0 hits and
 * exited 0, where the same binary found both planted hashes on a GTX 1080.
 *
 * Fills with a 1-byte pattern, so there is no multiple-of-pattern-size
 * constraint on the length. Returns CL_SUCCESS, or the last error if BOTH
 * routes fail -- which callers must treat as fatal, never as "degrade".
 */
static cl_int gpu_zero_buffer(cl_command_queue q, cl_mem buf, size_t bytes)
{
    cl_int err = CL_INVALID_OPERATION;
    if (p_clEnqueueFillBuffer) {
        unsigned char zero8 = 0;
        err = clEnqueueFillBuffer(q, buf, &zero8, sizeof(zero8),
                                  0, bytes, 0, NULL, NULL);
        if (err == CL_SUCCESS) return CL_SUCCESS;
    }
    {
        unsigned char *z = (unsigned char *)calloc(1, bytes);
        if (!z) return err;
        err = clEnqueueWriteBuffer(q, buf, CL_TRUE, 0, bytes, z, 0, NULL, NULL);
        free(z);
    }
    return err;
}

static cl_mem create_min_buf(cl_context ctx, cl_command_queue q,
                             cl_mem_flags flags, size_t actual_bytes,
                             const void *host_data, cl_int *err_out) {
    cl_int err;
    size_t alloc = actual_bytes < MIN_BUFFER_BYTES ? MIN_BUFFER_BYTES : actual_bytes;
    cl_mem buf = clCreateBuffer(ctx, flags, alloc, NULL, &err);
    if (err != CL_SUCCESS || !buf) {
        if (err_out) *err_out = err;
        return NULL;
    }
    /* Zero-pad the entire allocation first (covers tail if min-size was
     * applied, AND covers the data region for the no-host-data case).
     * gpu_zero_buffer fills with a 1-byte pattern: alloc is any byte count,
     * and a 4-byte pattern over a length that is not a multiple of 4 is
     * CL_INVALID_VALUE -- which Apple's OpenCL reports through the context
     * callback, fatally, before a fallback here could run. */
    {
        cl_int _e = gpu_zero_buffer(q, buf, alloc);
        if (_e != CL_SUCCESS)
            GPU_FATAL("create_min_buf zero fill alloc=%zu err=%d", alloc, _e);
    }
    /* Write actual data into the prefix. Blocking write so the buffer is
     * in its final state by the time we return — matches the prior
     * CL_MEM_COPY_HOST_PTR behavior these call sites expect. */
    if (host_data && actual_bytes > 0) {
        cl_int we = clEnqueueWriteBuffer(q, buf, CL_TRUE, 0, actual_bytes,
                                         host_data, 0, NULL, NULL);
        if (we != CL_SUCCESS) {
            clReleaseMemObject(buf);
            if (err_out) *err_out = we;
            return NULL;
        }
    }
    if (err_out) *err_out = CL_SUCCESS;
    return buf;
}

/* Per-family kernel source (concatenated with gpu_common_str at compile time) */
static const char *family_source[FAM_COUNT] = {
    [FAM_MD5SALT]            = gpu_md5salt_str,
    /* [FAM_MD5SALTPASS] retired in B8 (2026-05-06): slab kernels gone;
     * JOB_MD5SALTPASS / JOB_MD5PASSSALT now route through the template path.
     * Implicit NULL designated initializer; compile_families NULL-skips. */
    /* [FAM_MD5ITER] retired in B12 (2026-05-08): md5_iter_lc/uc slab kernels
     * gone; warm_probe NULL-skips. Implicit NULL designated initializer. */
    /* [FAM_PHPBB3] retired in PHPBB3 carrier ship (2026-05-08): slab
     * kernel phpbb3_batch gone; JOB_PHPBB3 now routes through the
     * unified template path via the PHPBB3 carrier (gpu_phpbb3_core.cl).
     * Implicit NULL designated initializer; compile_families NULL-skips. */
    /* [FAM_MD5CRYPT] retired in MD5CRYPT carrier ship (2026-05-08): slab
     * kernel md5crypt_batch gone; JOB_MD5CRYPT now routes through the
     * unified template path via the MD5CRYPT carrier (gpu_md5crypt_core.cl).
     * Implicit NULL designated initializer; compile_families NULL-skips. */
    /* [FAM_MD5_MD5SALTMD5PASS] retired in B8 (2026-05-06): slab kernel gone;
     * JOB_MD5_MD5SALTMD5PASS now routes through the MD5SALT template
     * (params.algo_mode=4). Implicit NULL designated initializer. */
    /* [FAM_SHA1] retired in Family B (2026-05-07): slab kernels gone;
     * JOB_HMAC_SHA1 / JOB_HMAC_SHA1_KPASS now route through the
     * SHA1SALTPASS unified template via params.algo_mode = 5 / 6.
     * Implicit NULL designated initializer; compile_families NULL-skips. */
    /* [FAM_SHA256] retired in Family D (2026-05-08): hmac_sha256_ksalt_batch
     * + hmac_sha256_kpass_batch slab kernels gone; JOB_HMAC_SHA256 / JOB_-
     * HMAC_SHA256_KPASS now route through the unified SHA256SALTPASS
     * template path via params.algo_mode = 5 / 6 + RUNTIME-gated HMAC body
     * (NEVER `#if HASH_WORDS == 8`; rev 1.7 Pascal NVIDIA ABORT lesson).
     * Implicit NULL designated initializer; compile_families NULL-skips.
     * gpu_sha256.cl whole-file deleted from working tree in same commit;
     * RCS history retained at gpu/RCS/gpu_sha256.cl,v. Final HMAC family
     * in the ladder. */
    /* [FAM_MD5MASK] retired in B12 (2026-05-08): md5_mask_batch slab kernel
     * gone; -n/-N mask coverage uses the unified template path. Implicit
     * NULL designated initializer. */
    /* [FAM_DESCRYPT] retired in DESCRYPT carrier ship (2026-05-08, Unix-
     * crypt Phase 5): slab kernel descrypt_batch gone; JOB_DESCRYPT now
     * routes through the unified template path via the hand-written Path A
     * carrier (gpu_descrypt_core.cl). Implicit NULL designated initializer;
     * compile_families NULL-skips. After this Phase 5 retirement, ALL
     * FIVE Unix-crypt ops (MD5CRYPT, SHA256CRYPT, SHA512CRYPT,
     * SHA512CRYPTMD5, DESCRYPT) are template-routed; the Unix-crypt slab
     * path is fully retired. RCS history retains the slab kernel source
     * at gpu/RCS/gpu_descrypt.cl,v. */
    /* B9 (2026-05-07): 11 FAM_*UNSALTED slab kernels retired. The legacy
     * mask short-circuit (mdxfind.c:10911-10951) was the sole reachability
     * path; that short-circuit + gpu_try_pack_unsalted() in mdxfind.c were
     * retired in this same commit. All GPU_CAT_MASK ops route exclusively
     * through the unified template path. Implicit NULL designated init-
     * ializers; compile_families NULL-skips:
     *   FAM_MD5UNSALTED, FAM_MD4UNSALTED, FAM_SHA1UNSALTED,
     *   FAM_SHA256UNSALTED, FAM_SHA512UNSALTED, FAM_WRLUNSALTED,
     *   FAM_MD6256UNSALTED, FAM_KECCAKUNSALTED, FAM_MYSQL3UNSALTED,
     *   FAM_RMD160UNSALTED, FAM_BLAKE2S256UNSALTED.
     * gpu_opencl_dispatch_batch() stays alive for SALTED/SALTPASS ops.
     * RCS history retains the .cl + _str.h sources. */
    /* [FAM_HMAC_SHA512] retired in Family F (2026-05-08): all slab kernels
     * gone. Family E (2026-05-08) retired hmac_sha384_{ksalt,kpass}_batch
     * (#if 0 wrapped); Family F retires hmac_sha512_{ksalt,kpass}_batch.
     * The gpu_hmac_sha512.cl file has zero live kernels after this commit;
     * the entire file is `#if 0`-wrapped as a retirement-record. JOB_HMAC_-
     * SHA384 / JOB_HMAC_SHA384_KPASS / JOB_HMAC_SHA512 / JOB_HMAC_SHA512_-
     * KPASS now all route through the unified template path (gpu_template.cl
     * + gpu_sha384saltpass_core.cl for SHA-384, + gpu_sha512saltpass_core.cl
     * for SHA-512) via params.algo_mode = 5 / 6. Implicit NULL designated
     * initializer; compile_families NULL-skips. RCS history retains the
     * kernel sources at gpu/RCS/gpu_hmac_sha512.cl,v. */
    /* [FAM_HMAC_RMD160] retired in Family G (2026-05-08): all slab kernels
     * gone. hmac_rmd160_{ksalt,kpass}_batch wrapped in #if 0; both ops
     * (JOB_HMAC_RMD160 / _KPASS) now route through the unified template
     * path (gpu_template.cl + gpu_ripemd160saltpass_core.cl) via params.
     * algo_mode = 5 / 6. Implicit NULL designated initializer; compile_-
     * families NULL-skips. RCS history retains the kernel sources at
     * gpu/RCS/gpu_hmac_rmd160.cl,v. */
    /* [FAM_HMAC_RMD320] retired in Family H (2026-05-08): all slab kernels
     * gone. hmac_rmd320_{ksalt,kpass}_batch wrapped in #if 0; both ops
     * (JOB_HMAC_RMD320 / _KPASS) now route through the unified template
     * path (gpu_template.cl + gpu_ripemd320saltpass_core.cl) via params.
     * algo_mode = 5 / 6. Implicit NULL designated initializer; compile_-
     * families NULL-skips. RCS history retains the kernel sources at
     * gpu/RCS/gpu_hmac_rmd320.cl,v. */
    /* [FAM_HMAC_BLAKE2S] retired in Family I (2026-05-08): the only slab
     * kernel hmac_blake2s_kpass_batch wrapped in #if 0. JOB_HMAC_BLAKE2S
     * (e828) now routes through the unified template path (gpu_template.cl
     * + gpu_hmac_blake2s_core.cl, hand-written Path A) via params.algo_mode
     * = 5. Implicit NULL designated initializer; compile_families NULL-
     * skips. RCS history retains the kernel sources at
     * gpu/RCS/gpu_hmac_blake2s.cl,v. */
    /* Family K retirement (2026-05-08): FAM_STREEBOG family_source set to
     * NULL. Post-Family-K, no live slab kernels remain in the file
     * (B10 retired unsalted streebog batches; Family J retired streebog256
     * HMACs; Family K retires streebog512 HMACs). The gpu_streebog.cl
     * file is whole-file #if 0 wrapped as a retirement-record. JOB_-
     * STREEBOG_32 / JOB_STREEBOG_64 route through gpu_streebog{256,512}_-
     * core.cl unsalted templates (B10); HMAC-STREEBOG-256/512 route
     * through gpu_hmac_streebog{256,512}_core.cl Path A carrier templates
     * (Families J/K). Implicit NULL designated initializer; compile_-
     * families NULL-skips. RCS history retains the kernel sources at
     * gpu/RCS/gpu_streebog.cl,v. */
    /* [FAM_STREEBOG]       = NULL (Family K retirement) */
    /* [FAM_SHA512CRYPT] retired in SHA512CRYPTMD5 carrier ship (2026-05-08):
     * slab kernel sha512crypt_batch gone; both JOB_SHA512CRYPT (Phase 3)
     * and JOB_SHA512CRYPTMD5 (Phase 4) now route through the unified
     * template path via the SHACRYPT shared core (gpu_shacrypt_core.cl
     * at HASH_WORDS=16). Implicit NULL designated initializer; compile_-
     * families NULL-skips. Phase 4 of the Unix-crypt ladder (final
     * phase; Unix-crypt slab path fully retired). */
    /* [FAM_SHA256CRYPT] retired in SHA256CRYPT carrier ship (2026-05-08):
     * slab kernel sha256crypt_batch gone; JOB_SHA256CRYPT now routes
     * through the unified template path via the SHACRYPT shared core
     * (gpu_shacrypt_core.cl at HASH_WORDS=8). Implicit NULL designated
     * initializer; compile_families NULL-skips. Phase 2 of the Unix-
     * crypt ladder. */
    /* [FAM_BCRYPT] retired in BCRYPT carrier ship (2026-05-08, Unix-crypt
     * Phase 6): slab kernel bcrypt_batch gone; JOB_BCRYPT now routes
     * through the unified template path via the hand-written Path A
     * carrier (gpu_bcrypt_core.cl) at HASH_WORDS=6. Implicit NULL
     * designated initializer; compile_families NULL-skips. RCS history
     * retains the slab kernel source at gpu/RCS/gpu_bcrypt.cl,v. Phase 6
     * of the slab-retirement ladder (final major slab kernel). Compound
     * siblings (BCRYPTMD5/BCRYPTSHA1/BCRYPTSHA512) remain CPU-only via
     * gpu_op_category default fall-through. */
    /* [FAM_MD5PACKED] retired in B7.9 (2026-05-07): chokepoint pack gone;
     * gpu_md5_packed_str no longer included. The FAM_MD5PACKED enum value
     * remains in gpujob.h for ABI stability with sibling builds; the
     * compile-families loop NULL-skips this slot. */
};

/* OpenCL async error callback — called by the driver on compute errors.
 *
 * The driver invokes this callback on its own thread when an
 * asynchronous compute fault is detected (out-of-resources, invalid
 * memory access, etc.). Previously this just logged the error and
 * returned, which let the next host-side dispatch run with corrupted
 * state — typically failing with CL_INVALID_EVENT and continuing to
 * silently produce wrong cracks. _Exit terminates the process
 * immediately without unwinding through the driver thread; the OpenCL
 * spec does not allow longjmp out of a driver callback, but _Exit is
 * async-signal-safe and process-wide. */
static void CL_CALLBACK ocl_error_callback(const char *errinfo,
    const void *private_info, size_t cb, void *user_data) {
    (void)private_info; (void)cb; (void)user_data;
    /* Apple's OpenCL also delivers compiler WARNINGS here, as
     * "OpenCL Build Warning : Compiler build log: ...". They are not
     * errors; the build itself reports failure through clBuildProgram. */
    if (strncmp(errinfo, "OpenCL Build Warning", 20) == 0) return;
    GPU_FATAL("OpenCL async error: %s", errinfo);
}

/* Parallel device-init control. Default 0 = parallel (one thread per device,
 * Memo C 2026-05-04). Set to 1 by `-G serial` CLI option to fall back to
 * the prior single-threaded init loop. Affects gpu_opencl_init() only. */
static int _serial_init = 0;
void gpu_opencl_set_serial_init(int serial) { _serial_init = serial ? 1 : 0; }

/* Per-device init thread payload — one of these per surviving device after
 * the blacklist filter runs. The thread populates the rc/max_dispatch fields
 * and (on failure) sets gpu_devs[di].device_disabled so downstream loops skip
 * the slot. Disjoint slot indices per thread → no shared writes to gpu_devs[]. */
struct init_thread_arg {
    int            di;             /* gpu_devs[] slot — disjoint per thread */
    cl_device_id   dev_id;
    int            all_dev_idx;    /* 0-based across all platforms, for log prefix */
    char           dname[256];
    cl_ulong       gmem;
    cl_uint        mhz;
    int            rc;             /* 0 success, -1 init failure (thread writes) */
    int            max_dispatch;   /* probe result (thread writes) */
};

/* Initialize one GPU device */
static int init_device(int di, cl_device_id dev_id) {
    struct gpu_device *d = &gpu_devs[di];
    cl_int err;

    d->dev = dev_id;
    clGetDeviceInfo(dev_id, CL_DEVICE_NAME, sizeof(d->name), d->name, NULL);

    d->ctx = clCreateContext(NULL, 1, &dev_id, ocl_error_callback, NULL, &err);
    if (!d->ctx) return -1;

    /* Out-of-order queue (theory #3, mdx-architect 2026-04-30). The
     * OpenCL 1.2 spec requires the driver to honor implicit data
     * dependencies on same-buffer reads/writes when ordering is
     * expressed via cl_event waitlists; NVIDIA, AMD ROCm, Intel and
     * Mali (Rusticl) all honor this. With OOO + per-call event chains
     * the driver can submit writes, kernel, and reads in parallel
     * where data dependencies allow, removing the per-dispatch
     * synchronous-blocking pipeline. Falls back to in-order queue
     * automatically on drivers that reject the property bit.
     *
     * Default: in-order. The OOO queue lost 4 cracks per run on mmt
     * (4070 Ti SUPER, NVIDIA driver) at -i 1: 21,285 vs canonical 21,289.
     * ioblade (4070 Ti regular + 3080 + RX 9070) was unaffected. Driver-
     * or hardware-specific OOO scheduler corner case (cross-buffer
     * implicit dependency tracking). Async writes + event chains alone
     * still give partial pipelining on in-order queues; OOO was a
     * 19%-disp_us bonus on ioblade, but correctness wins.
     *
     * MDXFIND_OOO_QUEUE=1 opts in to OOO for experiments / when the
     * underlying driver issue is fixed. Old env var name preserved
     * (MDXFIND_INORDER_QUEUE was the diagnostic toggle that confirmed
     * the bug; flipped the polarity). */
    cl_command_queue_properties qprops = 0;  /* default: in-order */
    /* The queue is always in-order. MDXFIND_OOO_QUEUE could switch it to
     * CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, which is known to LOSE CRACKS on
     * some NVIDIA drivers -- its own warning said so. Removed 2026-09-16. */
    /* MDXFIND_KERNEL_TRACE=1 opts the queue into CL_QUEUE_PROFILING_ENABLE
     * so per-kernel-event start/end timestamps can be retrieved via
     * clGetEventProfilingInfo. Adds negligible host-side cost when on; OFF
     * by default. Disaggregates pure GPU kernel time from disp_us (which
     * is wall-clock around the whole dispatch call: kernel + readback +
     * applyrule replay + checkhash). One-line additive change to the
     * existing OOO-queue plumbing. */
    /* No kernel-time profiling on the queue; MDXFIND_KERNEL_TRACE used to enable it. */
    /* Phase 5 stage-timing (2026-05-20): MDXFIND_DISPATCH_TRACE=1 also opts the
     * queue into profiling so the kernel-B PROTO dispatcher can disaggregate
     * kernel_a_us / host_gap_us / kernel_b_us / queue_wait_a_us from the
     * per-call wall_us. Profiling enable adds negligible runtime overhead
     * (host-side timestamp read on each event), and DISPATCH_TRACE is itself
     * an opt-in diagnostic mode — no impact when env var is unset. */
    /* No dispatch-stage profiling on the queue; MDXFIND_DISPATCH_TRACE used to enable it. */
    d->queue = clCreateCommandQueue(d->ctx, dev_id, qprops, &err);
    if (!d->queue && qprops != 0) {
        d->queue = clCreateCommandQueue(d->ctx, dev_id, 0, &err);
        if (d->queue) {
            fprintf(stderr, "OpenCL GPU[%d]: OOO queue rejected; using in-order queue\n", di);
        }
    }
    if (!d->queue) return -1;

    /* Compile common-only program (warms up NVIDIA driver state).
     * Routed through gpu_kernel_cache_build_program — when MDXFIND_CACHE is set,
     * the JIT result is persisted per (source-hash, device, driver, mdxfind_rev)
     * and replays in milliseconds on subsequent sessions. */
    {
        struct timespec _kb_t0, _kb_t1;
        clock_gettime(CLOCK_MONOTONIC, &_kb_t0);
        GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: kernel build START (common+selftest)\n", di);
        const char *sources[1] = { gpu_common_str };
        d->prog = gpu_kernel_cache_build_program(d->ctx, dev_id, 1, sources,
                                                 "-cl-std=CL1.2", &err);
        clock_gettime(CLOCK_MONOTONIC, &_kb_t1);
        double _kb_ms = (_kb_t1.tv_sec - _kb_t0.tv_sec) * 1e3
                      + (_kb_t1.tv_nsec - _kb_t0.tv_nsec) / 1e6;
        GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: kernel build DONE in %.2fs (common+selftest)\n",
                  di, _kb_ms / 1e3);
    }

    /* Compile only the md5salt family at init (needed for selftest/probe).
     * Other families are compiled later by gpu_opencl_compile_families(). */
    memset(d->fam_prog, 0, sizeof(d->fam_prog));
    {
        struct timespec _kb2_t0, _kb2_t1;
        clock_gettime(CLOCK_MONOTONIC, &_kb2_t0);
        GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: kernel build START (md5salt family)\n", di);
        const char *sources[2] = { gpu_common_str, family_source[FAM_MD5SALT] };
        d->fam_prog[FAM_MD5SALT] = gpu_kernel_cache_build_program(d->ctx, dev_id, 2, sources,
                                                                   "-cl-std=CL1.2", &err);
        if (d->fam_prog[FAM_MD5SALT] && err == CL_SUCCESS) {
            clock_gettime(CLOCK_MONOTONIC, &_kb2_t1);
            double _kb2_ms = (_kb2_t1.tv_sec - _kb2_t0.tv_sec) * 1e3
                           + (_kb2_t1.tv_nsec - _kb2_t0.tv_nsec) / 1e6;
            GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: kernel build DONE in %.2fs (md5salt family)\n",
                      di, _kb2_ms / 1e3);
        }
    }

    /* Scale batch size to GPU capability */
    cl_uint compute_units = 0;
    clGetDeviceInfo(dev_id, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(compute_units), &compute_units, NULL);
    if (compute_units < 8)
        d->max_batch = compute_units * 8;   /* tiny GPU: 4 CU -> 32 words */
    else
        d->max_batch = GPUBATCH_RULE_MAX;   /* 8+ CU: full 4192 */
    if (d->max_batch < 16) d->max_batch = 16;
    if (d->max_batch > GPUBATCH_RULE_MAX) d->max_batch = GPUBATCH_RULE_MAX;
    GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: %u compute units, batch size %d\n",
            di, compute_units, d->max_batch);

    /* Per-device dispatch buffers */
    /* Hit buffer sized for packed dispatch: up to GPU_PACKED_MAX_HITS (9.7MB).
     * Also used by standard dispatch (which needs at most GPU_MAX_HITS). */
    d->b_hits = clCreateBuffer(d->ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR,
                               GPU_PACKED_MAX_HITS * GPU_HIT_STRIDE * sizeof(uint32_t), NULL, &err);
    d->b_hit_count = clCreateBuffer(d->ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR,
                                     sizeof(uint32_t), NULL, &err);
    d->h_hits = (uint32_t *)malloc_lock(GPU_PACKED_MAX_HITS * GPU_HIT_STRIDE * sizeof(uint32_t),"device_init");
    d->h_hits_cap = GPU_PACKED_MAX_HITS;
    d->b_params = dev_buf(d, sizeof(OCLParams), CL_MEM_READ_ONLY);

    /* Dummy overflow buffers (replaced when overflow is loaded).
     *
     * NVIDIA Windows OpenCL driver validates buffer-vs-signature compatibility
     * at clEnqueueNDRangeKernel time and rejects 4-byte cl_mems against
     * `__global uint *` / `__global ulong *` kernel signatures with
     * CL_INVALID_KERNEL_ARGS. The kernel guards `if (overflow_count > 0)`
     * before any access (gpu_common.cl:225,293) so the buffer is never
     * actually read at runtime — but the static analyzer doesn't know that.
     *
     * Use MIN_BUFFER_BYTES zero-filled allocations to match the warm-probe
     * synthesizer pattern at lines 1600-1635 (AMD strict-bounds fix) and
     * the create_min_buf floor used elsewhere. The 256-byte literal that
     * lived here through 1.87 was *coincidentally* equal to the prior
     * MIN_BUFFER_BYTES value; rev 1.89 raises the floor to 4096 and these
     * placeholders must stay above the floor too, otherwise NVIDIA Windows
     * cold-JIT validation rejects them at the first md5_rules NDRange
     * call (CL_INVALID_KERNEL_ARGS, -52) for tiny-target workloads where
     * overflow_count == 0. Allocated via calloc so the placeholder zero
     * region is sized to MIN_BUFFER_BYTES at runtime (rather than a
     * compile-time-fixed static array, which would have to grow with the
     * floor). Static lifetime gives the driver a stable host pointer. */
    {
        uint8_t *_ovfl_placeholder_zero = (uint8_t *)calloc(1, MIN_BUFFER_BYTES);
        if (!_ovfl_placeholder_zero) {
            fprintf(stderr,
                "OpenCL GPU[%d]: overflow placeholder calloc(%d) failed; "
                "device init aborted\n", di, MIN_BUFFER_BYTES);
            return -1;
        }
        d->b_overflow_keys = clCreateBuffer(d->ctx,
            CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, MIN_BUFFER_BYTES,
            _ovfl_placeholder_zero, &err);
        d->b_overflow_hashes = clCreateBuffer(d->ctx,
            CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, MIN_BUFFER_BYTES,
            _ovfl_placeholder_zero, &err);
        d->b_overflow_offsets = clCreateBuffer(d->ctx,
            CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, MIN_BUFFER_BYTES,
            _ovfl_placeholder_zero, &err);
        d->b_overflow_lengths = clCreateBuffer(d->ctx,
            CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, MIN_BUFFER_BYTES,
            _ovfl_placeholder_zero, &err);
        /* CL_MEM_COPY_HOST_PTR has copied the data; safe to free now. */
        free(_ovfl_placeholder_zero);
    }

    d->salt_data_cap = 0;
    d->salt_off_cap = 0;
    d->salts_count = 0;
    d->hexhash_cap = 0;
    d->hexlens_cap = 0;

    return 0;
}

/* ---- Public API ---- */

/* Probe maximum reliable dispatch size for a GPU device.
 * Uses the live hmac_md5_ksalt_batch kernel with synthetic test data at
 * increasing power-of-2 salt counts. Each test uses 32 identical words
 * with a known HMAC-MD5(salt, password) result; the number of salts
 * scales up. When the GPU misses the known hit, we've found the dispatch
 * limit.
 *
 * 2026-05-07 (md5salt_iter retirement): switched from md5salt_iter (now
 * deleted) to hmac_md5_ksalt_batch. Shares the identical 17-arg slab
 * kernel signature, so the host-side input pack is unchanged; only the
 * expected fingerprint differs (HMAC-MD5(key=salt, msg=password) vs.
 * MD5(hexhash || salt)). The probe goal is dispatch-capacity, not
 * algorithmic validation of MD5SALT specifically — any deterministic
 * salted kernel suffices. hmac_md5_ksalt_batch remains live for e214.
 *
 * Returns 0 if all sizes pass (no limit needed). */
static int probe_max_dispatch(int di) {
    struct gpu_device *d = &gpu_devs[di];
    cl_int err = CL_INVALID_PROGRAM;

    cl_kernel test_kern = d->fam_prog[FAM_MD5SALT]
        ? clCreateKernel(d->fam_prog[FAM_MD5SALT], "hmac_md5_ksalt_batch", &err) : NULL;
    if (!test_kern) {
        GPU_FATAL("probe kernel hmac_md5_ksalt_batch create failed (err=%d) "
                  "on device %d", err, di);
    }

    /* Test word (password): bytes "61" of length 2 (hexlens[w]=2).
     * Test salt at index 0: "x" (1 byte). Salts 1..N-1: "y" (1 byte each).
     * Kernel computes HMAC-MD5(key=salt, msg=password).
     * Per-word hit set: salt 0 matches (HMAC-MD5(x, "61"));
     *                   salts 1..N-1 do not match (HMAC-MD5(y, "61")).
     * 32 words × 1 matching salt = 32 expected hits per dispatch.
     * If the dispatch is too large and corrupts computation, hits drop to 0. */

    /* HMAC-MD5(key="x", msg="61") = 7f0cc4b8483a35db7799134392754cd0
     * As LE uint32 words (matches kernel ohx,ohy,ohz,ohw): */
    uint32_t exp_hx = 0xb8c40c7fu, exp_hy = 0xdb353a48u;

    /* Build a 4-slot compact table (mask=3) with just this one hash */
    uint32_t compact_fp[4] = {0, 0, 0, 0};
    uint32_t compact_idx[4] = {0, 0, 0, 0};
    uint32_t fp = exp_hy;
    if (fp == 0) fp = 1;
    uint32_t pos = (exp_hx ^ exp_hy) & 3;
    compact_fp[pos] = fp;
    compact_idx[pos] = 0;

    /* hash_data: 16-byte hash at offset 0 (LE uint32 of HMAC-MD5(x,"61")) */
    uint32_t hash_data[4] = { exp_hx, exp_hy, 0x43139977u, 0xd04c7592u };
    uint64_t hash_off = 0;
    uint16_t hash_len = 16;

    /* Word: "61" in hex, padded to 256 bytes. First 2 bytes = 0x36,0x31 = "61" */
    /* 32 copies of the same word "61" in the hexhash buffer */
    unsigned char hexwords[32 * 256];
    uint16_t hexlens[32];
    memset(hexwords, 0, sizeof(hexwords));
    for (int w = 0; w < 32; w++) {
        hexwords[w * 256] = '6';
        hexwords[w * 256 + 1] = '1';
        hexlens[w] = 2;
    }

    /* Create GPU buffers for the test */
    cl_mem b_hexhash = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(hexwords), hexwords, &err);
    cl_mem b_hexlen = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(hexlens), hexlens, &err);
    cl_mem b_cfp = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(compact_fp), compact_fp, &err);
    cl_mem b_cidx = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(compact_idx), compact_idx, &err);
    cl_mem b_hdata = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(hash_data), hash_data, &err);
    cl_mem b_hoff = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(hash_off), &hash_off, &err);
    cl_mem b_hlen = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(hash_len), &hash_len, &err);

    /* Params buffer */
    OCLParams params;
    memset(&params, 0, sizeof(params));
    params.compact_mask = 3;
    params.num_words = 32;
    // params.salt_start = 0;
    params.max_probe = 4;
    params.hash_data_count = 1;
    params.max_hits = 256;
    params.overflow_count = 0;
    params.max_iter = 1;
    cl_mem b_params = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY, sizeof(params), NULL, &err);

    /* Hits */
    cl_mem b_hits = clCreateBuffer(d->ctx, CL_MEM_READ_WRITE, 256 * GPU_HIT_STRIDE * sizeof(uint32_t), NULL, &err);
    cl_mem b_hitcnt = clCreateBuffer(d->ctx, CL_MEM_READ_WRITE, sizeof(uint32_t), NULL, &err);

    /* Dummy overflow buffers (empty) */
    uint64_t dummy64 = 0;
    uint32_t dummy32 = 0;
    uint16_t dummy16 = 0;
    cl_mem b_okeys = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 8, &dummy64, &err);
    cl_mem b_ohash = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 4, &dummy32, &err);
    cl_mem b_ooff = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 4, &dummy32, &err);
    cl_mem b_olen = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 2, &dummy16, &err);

    /* Build salt buffer: salt[0] = "x", salt[1..max] = "y" */
    int max_salts = 4194304;
    char *salt_data = (char *)malloc_lock(max_salts,"salt_data");
    uint32_t *salt_off = (uint32_t *)malloc_lock(max_salts * sizeof(uint32_t),"Salt_off");
    uint16_t *salt_len = (uint16_t *)malloc_lock(max_salts * sizeof(uint16_t),"salt_len");
    salt_data[0] = 'x';
    for (int i = 1; i < max_salts; i++) salt_data[i] = 'y';
    for (int i = 0; i < max_salts; i++) { salt_off[i] = i; salt_len[i] = 1; }

    cl_mem b_sdata = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY, max_salts, NULL, &err);
    cl_mem b_soff = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY, max_salts * sizeof(uint32_t), NULL, &err);
    cl_mem b_slen = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY, max_salts * sizeof(uint16_t), NULL, &err);
    {
        cl_int _e;
        _e = clEnqueueWriteBuffer(d->queue, b_sdata, CL_TRUE, 0, max_salts, salt_data, 0, NULL, NULL);
        if (_e != CL_SUCCESS) GPU_FATAL("probe_max_dispatch write b_sdata dev=%d bytes=%d err=%d", di, max_salts, _e);
        _e = clEnqueueWriteBuffer(d->queue, b_soff, CL_TRUE, 0, max_salts * sizeof(uint32_t), salt_off, 0, NULL, NULL);
        if (_e != CL_SUCCESS) GPU_FATAL("probe_max_dispatch write b_soff dev=%d bytes=%zu err=%d", di, (size_t)max_salts * sizeof(uint32_t), _e);
        _e = clEnqueueWriteBuffer(d->queue, b_slen, CL_TRUE, 0, max_salts * sizeof(uint16_t), salt_len, 0, NULL, NULL);
        if (_e != CL_SUCCESS) GPU_FATAL("probe_max_dispatch write b_slen dev=%d bytes=%zu err=%d", di, (size_t)max_salts * sizeof(uint16_t), _e);
        _e = clFinish(d->queue);
        if (_e != CL_SUCCESS) GPU_FATAL("probe_max_dispatch clFinish (initial salt upload) dev=%d err=%d", di, _e);
    }
    free(salt_data); free(salt_off); free(salt_len);

    /* Set kernel args */
    int a = 0;
    clSetKernelArg(test_kern, a++, sizeof(cl_mem), &b_hexhash);
    clSetKernelArg(test_kern, a++, sizeof(cl_mem), &b_hexlen);
    clSetKernelArg(test_kern, a++, sizeof(cl_mem), &b_sdata);
    clSetKernelArg(test_kern, a++, sizeof(cl_mem), &b_soff);
    clSetKernelArg(test_kern, a++, sizeof(cl_mem), &b_slen);
    clSetKernelArg(test_kern, a++, sizeof(cl_mem), &b_cfp);
    clSetKernelArg(test_kern, a++, sizeof(cl_mem), &b_cidx);
    clSetKernelArg(test_kern, a++, sizeof(cl_mem), &b_params);
    clSetKernelArg(test_kern, a++, sizeof(cl_mem), &b_hdata);
    clSetKernelArg(test_kern, a++, sizeof(cl_mem), &b_hoff);
    clSetKernelArg(test_kern, a++, sizeof(cl_mem), &b_hlen);
    clSetKernelArg(test_kern, a++, sizeof(cl_mem), &b_hits);
    clSetKernelArg(test_kern, a++, sizeof(cl_mem), &b_hitcnt);
    clSetKernelArg(test_kern, a++, sizeof(cl_mem), &b_okeys);
    clSetKernelArg(test_kern, a++, sizeof(cl_mem), &b_ohash);
    clSetKernelArg(test_kern, a++, sizeof(cl_mem), &b_ooff);
    clSetKernelArg(test_kern, a++, sizeof(cl_mem), &b_olen);

    /* Test at increasing power-of-2 salt counts */
    static const int test_sizes[] = {
        1024, 2048, 4096, 8192, 16384, 32768, 65536,
        131072, 262144, 524288, 1048576, 2097152, 4194304, 0
    };

    int max_good = 0;
    for (int t = 0; test_sizes[t]; t++) {
        int nsalts = test_sizes[t];

        params.num_salts = nsalts;
        // params.salt_start = 0;
        {
            cl_int _e = clEnqueueWriteBuffer(d->queue, b_params, CL_TRUE, 0, sizeof(params), &params, 0, NULL, NULL);
            if (_e != CL_SUCCESS) GPU_FATAL("probe_max_dispatch write b_params dev=%d nsalts=%d err=%d", di, nsalts, _e);
        }

        /* Zero hit counter */
        uint32_t zero = 0;
        {
            cl_int _e = clEnqueueWriteBuffer(d->queue, b_hitcnt, CL_TRUE, 0, sizeof(zero), &zero, 0, NULL, NULL);
            if (_e != CL_SUCCESS) GPU_FATAL("probe_max_dispatch write b_hitcnt (zero) dev=%d nsalts=%d err=%d", di, nsalts, _e);
            _e = clFinish(d->queue);
            if (_e != CL_SUCCESS) GPU_FATAL("probe_max_dispatch clFinish (pre-NDRange) dev=%d nsalts=%d err=%d", di, nsalts, _e);
        }

        size_t global = (size_t)32 * nsalts;  /* 32 words * nsalts */
        size_t local = 128;
        global = ((global + local - 1) / local) * local;

        err = clEnqueueNDRangeKernel(d->queue, test_kern, 1, NULL, &global, &local, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            fprintf(stderr, "OpenCL GPU[%d]: probe dispatch error %d at %d salts\n", di, err, nsalts);
            break;
        }
        cl_int finish_err = clFinish(d->queue);

        /* Read hit count — should be exactly 32 (salt 0 matches for each of 32 words) */
        uint32_t nhits;
        {
            cl_int _e = clEnqueueReadBuffer(d->queue, b_hitcnt, CL_TRUE, 0, sizeof(nhits), &nhits, 0, NULL, NULL);
            if (_e != CL_SUCCESS) GPU_FATAL("probe_max_dispatch read b_hitcnt dev=%d nsalts=%d err=%d", di, nsalts, _e);
        }

        if (nhits == 32 && finish_err == CL_SUCCESS) {
            max_good = nsalts;
        } else {
            fprintf(stderr, "OpenCL GPU[%d]: probe FAIL at %d salts (%d items)"
                    " — got %u hits, expected 32, clFinish=%d\n",
                    di, nsalts, (int)global, nhits, finish_err);
            break;
        }
    }

    /* Cleanup */
    clReleaseKernel(test_kern);
    clReleaseMemObject(b_hexhash); clReleaseMemObject(b_hexlen);
    clReleaseMemObject(b_cfp); clReleaseMemObject(b_cidx);
    clReleaseMemObject(b_hdata); clReleaseMemObject(b_hoff); clReleaseMemObject(b_hlen);
    clReleaseMemObject(b_params); clReleaseMemObject(b_hits); clReleaseMemObject(b_hitcnt);
    clReleaseMemObject(b_sdata); clReleaseMemObject(b_soff); clReleaseMemObject(b_slen);
    clReleaseMemObject(b_okeys); clReleaseMemObject(b_ohash); clReleaseMemObject(b_ooff);
    clReleaseMemObject(b_olen);

    int last_tested = 0;
    for (int t = 0; test_sizes[t]; t++) last_tested = test_sizes[t];
    if (max_good >= last_tested)
        return 0;  /* all passed — no dispatch limit */
    return max_good;
}

/* Per-device init thread body (Memo C). Runs init_device + probe_max_dispatch
 * + Mali fixup for one slot. The slot index is pre-assigned by phase 1 of
 * gpu_opencl_init() so threads operate on disjoint gpu_devs[] entries with
 * no shared writes. Stderr lines all carry the OpenCL GPU[N] prefix so
 * concurrent writes interleave at line granularity but stay diagnosable. */
static void init_one_device_full(void *payload) {
    struct init_thread_arg *a = (struct init_thread_arg *)payload;
    a->rc = init_device(a->di, a->dev_id);
    if (a->rc != 0) {
        /* init_device returned -1 — slot's cl_context etc. are uninitialized.
         * Mark device_disabled so downstream loops (set_compact_table parallel
         * dispatch) skip it instead of touching the bad cl_* handles. */
        gpu_devs[a->di].device_disabled = 1;
        return;
    }
    tsfprintf(stderr, "OpenCL GPU[%d]: %s (%llu MB, %u MHz)\n",
            a->all_dev_idx, a->dname,
            (unsigned long long)(a->gmem / (1024*1024)), a->mhz);
    /* Phase I: selftest = probe_max_dispatch's per-size dispatch sweep. */
    struct timespec _st_t0, _st_t1;
    clock_gettime(CLOCK_MONOTONIC, &_st_t0);
    GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: selftest START\n", a->all_dev_idx);
    int max_disp = probe_max_dispatch(a->di);
    clock_gettime(CLOCK_MONOTONIC, &_st_t1);
    double _st_ms = (_st_t1.tv_sec - _st_t0.tv_sec) * 1e3
                  + (_st_t1.tv_nsec - _st_t0.tv_nsec) / 1e6;
    GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: selftest DONE in %.2fs\n",
              a->all_dev_idx, _st_ms / 1e3);
    /* Mali GPUs have a 17-bit salt dimension limit — silently drop work items
     * beyond 2^17 salts. Probe returns max_good in salts (not work items),
     * so convert: limit = max_salts * 32 test words. */
    if (strstr(a->dname, "Mali")) {
        if (max_disp > 0)
            max_disp *= 32;
        else
            max_disp = 4194304;  /* 2^17 * 32 */
    }
    a->max_dispatch = max_disp;
    if (max_disp == 0)
        GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: selftest passed all sizes (no dispatch limit)\n", a->all_dev_idx);
    else
        GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: dispatch limit = %d work items\n", a->all_dev_idx, max_disp);
}

int gpu_opencl_init(void) {
    if (opencl_dynload_init() != 0) return -1;

    cl_uint nplat = 0;
    cl_platform_id plats[8];
    cl_int err;

    clGetPlatformIDs(8, plats, &nplat);
    if (nplat == 0) { fprintf(stderr, "OpenCL: no platforms\n"); return -1; }

    /* Kernel sources are per-family, compiled in init_device */

    /* Enumerate all GPU devices across all platforms.
     * -G 0,2,4 or -G 0-2: select specific devices.
     * (-G list is handled earlier in main via gpu_opencl_list_devices) */
    int all_dev_idx = 0;

    /* === Memo C: parallel per-device init ===
     * Phase 1: enumerate platforms + devices, apply skip/blacklist, build a
     *          pending-list of (slot_idx, dev_id, all_dev_idx, name, mem, mhz)
     *          tuples. Slot indices are assigned monotonically here so threads
     *          operate on disjoint gpu_devs[] entries.
     * Phase 2: launch one thread per pending device (or run serially when the
     *          `-G serial` kill-option is set via gpu_opencl_set_serial_init).
     *          Each thread runs init_device + probe_max_dispatch + Mali fixup
     *          on its own slot — disjoint, no shared writes to gpu_devs[].
     * Phase 3: join all threads.
     * Phase 4: collect max_dispatch results, set num_gpu_devs to the highest
     *          assigned slot + 1. Failed slots remain in gpu_devs[] with
     *          device_disabled=1 (set by init_one_device_full on rc!=0).
     *          The downstream `for (i=0; i<num_gpu_devs; i++) if (device_disabled) skip`
     *          pattern (already established for set_compact_table failures)
     *          handles them transparently. */
    static struct init_thread_arg pending[MAX_GPU_DEVICES];
    int n_pending = 0;
    num_gpu_devs = 0;

    /* Phase 1: enumerate + filter (serial — fast, only API queries) */
    for (cl_uint p = 0; p < nplat; p++) {
        cl_device_id devs[64];
        cl_uint ndev = 0;
        err = clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, 64, devs, &ndev);
        if (err != CL_SUCCESS || ndev == 0) continue;

        for (cl_uint d = 0; d < ndev; d++) {
            char dname[256];
            cl_ulong gmem = 0;
            cl_uint mhz = 0;
            clGetDeviceInfo(devs[d], CL_DEVICE_NAME, sizeof(dname), dname, NULL);
            clGetDeviceInfo(devs[d], CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, NULL);
            clGetDeviceInfo(devs[d], CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(mhz), &mhz, NULL);

            if (!device_allowed(all_dev_idx)) {
                GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: %s - skipped\n", all_dev_idx, dname);
                all_dev_idx++;
                continue;
            }

            /* GPU Blacklist: suppress devices known to crash their OpenCL drivers.
             * Intel iGPUs (UHD/Iris/HD Graphics) crash in igdrcl64.dll on Windows.
             * AMD integrated GPUs (gfx1036 etc with few CUs) have stability issues.
             * Users can override with explicit -G <idx> to force-enable. */
            if (!gpu_device_filter_set) {
                char vendor[256] = {0};
                cl_uint cus = 0;
                clGetDeviceInfo(devs[d], CL_DEVICE_VENDOR, sizeof(vendor), vendor, NULL);
                clGetDeviceInfo(devs[d], CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus), &cus, NULL);
                int blacklisted = 0;
                if (strstr(vendor, "Intel"))
                    blacklisted = 1;
                if ((strstr(vendor, "AMD") || strstr(vendor, "Advanced Micro")) && cus <= 4)
                    blacklisted = 1;
                if (blacklisted) {
                    fprintf(stderr, "OpenCL GPU[%d]: %s - blacklisted (use -G %d to force)\n",
                            all_dev_idx, dname, all_dev_idx);
                    all_dev_idx++;
                    continue;
                }
            }

            if (n_pending < MAX_GPU_DEVICES) {
                struct init_thread_arg *a = &pending[n_pending];
                a->di           = n_pending;     /* monotonic slot assignment */
                a->dev_id       = devs[d];
                a->all_dev_idx  = all_dev_idx;
                strncpy(a->dname, dname, sizeof(a->dname) - 1);
                a->dname[sizeof(a->dname) - 1] = 0;
                a->gmem         = gmem;
                a->mhz          = mhz;
                a->rc           = -1;
                a->max_dispatch = 0;
                n_pending++;
            }
            all_dev_idx++;
        }
    }

    /* Phase 2 + 3: launch threads (or serial fallback) and join. */
    if (_serial_init || n_pending <= 1) {
        /* Serial fallback — exact same per-device sequence the parallel path
         * runs, just one at a time. Single-GPU rigs and `-G serial` land here. */
        for (int i = 0; i < n_pending; i++)
            init_one_device_full(&pending[i]);
    } else {
        thread *threads[MAX_GPU_DEVICES];
        for (int i = 0; i < n_pending; i++)
            threads[i] = launch(init_one_device_full, &pending[i]);
        for (int i = 0; i < n_pending; i++)
            join(threads[i]);
    }

    /* Phase 4: aggregate. num_gpu_devs covers all attempted slots; failed
     * slots are present with device_disabled=1 (set inside the thread body). */
    for (int i = 0; i < n_pending; i++) {
        if (pending[i].rc == 0)
            gpu_devs[i].max_dispatch = pending[i].max_dispatch;
    }
    num_gpu_devs = n_pending;

    if (num_gpu_devs == 0) {
        fprintf(stderr, "OpenCL: no GPU devices found\n");
        return -1;
    }

    GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU: %d device%s initialized\n",
            num_gpu_devs, num_gpu_devs > 1 ? "s" : "");
    ocl_ready = 1;
    return 0;
}

/* Compile additional kernel families on demand. Called from main() after
 * hash types are known. fam_mask is a bitmask of FAM_* values to compile. */
void gpu_opencl_compile_families(unsigned int fam_mask) {
    (void)fam_mask;  /* every live family is built at init */
    if (!ocl_ready) return;
    gpu_opencl_finalize_active_count();
}

void gpu_opencl_shutdown(void) {
    if (!ocl_ready) return;
    ocl_ready = 0;  /* prevent re-entry */
    for (int i = 0; i < num_gpu_devs; i++) {
        struct gpu_device *d = &gpu_devs[i];
        if (d->queue) {
            cl_int _e = clFinish(d->queue);  /* drain any pending GPU work */
            if (_e != CL_SUCCESS) GPU_FATAL("gpu_opencl_shutdown clFinish dev=%d err=%d", i, _e);
        }
        /* Skip CL object releases — NVIDIA driver may have already torn
         * down internal state by this point, causing NULL dereference
         * inside clReleaseKernel.  Process exit reclaims everything. */
        free(d->h_hits);
    }
}

int gpu_opencl_available(void) { return ocl_ready; }

/* Force the OpenCL path off for the rest of the run.
 *
 * gpu_opencl_available() is the single gate the rest of mdxfind consults, so
 * clearing ocl_ready is equivalent to -G none from here on. This existed only
 * as a side effect of gpu_opencl_finalize_active_count(), which clears the flag
 * ONLY when every device failed to register a compact table -- useless when the
 * devices are healthy and it is the TABLE that is absent.
 *
 * That gap had teeth. With zero hashes loaded (an empty -f file, or a hash file
 * whose lines none of the selected types can parse) mdxfind printed "GPU:
 * compact table not ready, GPU disabled" and then dispatched anyway, because
 * the message set nothing. The kernel indexed buffers sized from a zero-entry
 * table and faulted; NVIDIA reports a kernel fault at the next synchronising
 * call, so it surfaced as CL_OUT_OF_RESOURCES on a clEnqueueReadBuffer far from
 * the cause. Reproduced on both a Tesla M2070 and a GTX 1080, on 1.610 and
 * earlier, with `mdxfind -m e1 -G 0 -f /dev/null wordlist` dying where -G none
 * completes cleanly.
 */
void gpu_opencl_disable(const char *why) {
    if (!ocl_ready) return;              /* already off; stay quiet */
    ocl_ready = 0;
    tsfprintf(stderr, "OpenCL GPU: disabled for this run%s%s\n",
              why ? " -- " : "", why ? why : "");
}
int gpu_opencl_num_devices(void) { return num_gpu_devs; }

/* Per-device disable accessor — see gpu_opencl.h doc. */
int gpu_opencl_device_disabled(int dev_idx) {
    if (dev_idx < 0 || dev_idx >= num_gpu_devs) return 1;  /* OOB == disabled */
    return gpu_devs[dev_idx].device_disabled ? 1 : 0;
}

/* Count of non-disabled devices. */
int gpu_opencl_active_device_count(void) {
    int n = 0;
    for (int i = 0; i < num_gpu_devs; i++)
        if (!gpu_devs[i].device_disabled) n++;
    return n;
}

/* Called by mdxfind.c after the per-device set_compact_table loop. Logs
 * the active device count and, if zero, flips ocl_ready back to false
 * so gpu_opencl_available() returns 0 — equivalent to the user having
 * passed -G none. The compile-families / set-rules / set-mask paths
 * that follow this check in mdxfind.c all gate on gpu_opencl_available(),
 * so they become no-ops cleanly. */
void gpu_opencl_finalize_active_count(void) {
    int n_active = gpu_opencl_active_device_count();
    int n_total  = num_gpu_devs;
    if (n_active == n_total) {
        /* Quiet path: every device active — no need to mention disable
         * counts (they're zero). The per-device "compact table registered"
         * lines already covered the success case. */
        return;
    }
    tsfprintf(stderr, "OpenCL GPU: %d of %d device%s active\n",
            n_active, n_total, n_total == 1 ? "" : "s");
    if (n_active == 0) {
        tsfprintf(stderr, "OpenCL GPU: all devices disabled — falling back to CPU-only mode\n");
        ocl_ready = 0;
    }
}

/* hx codegen sub-phase 2a.1 (2026-05-21): JIT-compile a single source
 * string against device dev_idx for the codegen harness. Returns 0 on
 * success; FATAL on any clCreateProgramWithSource / clBuildProgram
 * failure per feedback_external_failures_are_fatal.md (file:line +
 * dev_idx + hostname + error code + build log).
 *
 * This is HARNESS-MODE only -- the resulting cl_program is released
 * before return. Sub-phase 2a.1 does not yet wire codegen output into
 * the runtime dispatch path. */
int gpu_opencl_jit_compile_source(int dev_idx, const char *src,
                                  const char *build_opts)
{
    char hostname[256];
    mdx_gethostname(hostname, sizeof(hostname));

    if (!ocl_ready) {
        fprintf(stderr,
            "FATAL: %s:%d hx codegen JIT requested but OpenCL not "
            "initialized on %s\n",
            __FILE__, __LINE__, hostname);
        exit(1);
    }
    if (dev_idx < 0 || dev_idx >= num_gpu_devs) {
        fprintf(stderr,
            "FATAL: %s:%d hx codegen JIT dev_idx=%d out of range "
            "[0..%d) on %s\n",
            __FILE__, __LINE__, dev_idx, num_gpu_devs, hostname);
        exit(1);
    }
    if (!src) {
        fprintf(stderr,
            "FATAL: %s:%d hx codegen JIT source pointer is NULL on %s\n",
            __FILE__, __LINE__, hostname);
        exit(1);
    }

    struct gpu_device *d = &gpu_devs[dev_idx];
    cl_int err = CL_SUCCESS;
    const char *sources[1] = { src };
    /* The shared builder makes any compiler failure fatal, with the
     * "OpenCL compiler failure" message (gpu_kernel_cache.c). */
    cl_program prog = gpu_kernel_cache_build_program(d->ctx, d->dev, 1, sources,
                          build_opts ? build_opts : "-cl-std=CL1.2", &err);
    fprintf(stderr,
            "hx codegen: trivial-spec JIT succeeded on %s dev[%d]\n",
            hostname, dev_idx);
    clReleaseProgram(prog);
    return 0;
}

/* hx codegen sub-phase 2a.3 (2026-05-21): like gpu_opencl_jit_compile_source
 * but PREPENDS gpu_common_str so the codegen-emitted source can call
 * md5_block, salt_pack_uint substitute via inline definition, OCLParams,
 * EMIT_HIT_4_DEDUP_OR_OVERFLOW, probe_compact_idx without textual
 * include preprocessing (clCreateProgramWithSource does not run cpp).
 *
 * Mirrors the gpu_common_str + family_source[] concatenation pattern used
 * everywhere else in this file (see for example lines 2741, 3261, 4483).
 *
 * FATAL on any error per feedback_external_failures_are_fatal.md. The
 * compiled program is released before return; harness mode only -- not
 * yet wired into the runtime dispatch path (Phase 4 territory). */
int gpu_opencl_jit_compile_source_with_common(int dev_idx, const char *src,
                                              const char *build_opts)
{
    char hostname[256];
    mdx_gethostname(hostname, sizeof(hostname));

    if (!ocl_ready) {
        fprintf(stderr,
            "FATAL: %s:%d hx codegen JIT requested but OpenCL not "
            "initialized on %s\n",
            __FILE__, __LINE__, hostname);
        exit(1);
    }
    if (dev_idx < 0 || dev_idx >= num_gpu_devs) {
        fprintf(stderr,
            "FATAL: %s:%d hx codegen JIT dev_idx=%d out of range "
            "[0..%d) on %s\n",
            __FILE__, __LINE__, dev_idx, num_gpu_devs, hostname);
        exit(1);
    }
    if (!src) {
        fprintf(stderr,
            "FATAL: %s:%d hx codegen JIT source pointer is NULL on %s\n",
            __FILE__, __LINE__, hostname);
        exit(1);
    }

    struct gpu_device *d = &gpu_devs[dev_idx];
    cl_int err = CL_SUCCESS;
    const char *sources[2] = { gpu_common_str, src };
    /* The shared builder makes any compiler failure fatal, with the
     * "OpenCL compiler failure" message (gpu_kernel_cache.c). */
    cl_program prog = gpu_kernel_cache_build_program(d->ctx, d->dev, 2, sources,
                          build_opts ? build_opts : "-cl-std=CL1.2", &err);
    fprintf(stderr,
            "hx codegen: e347 tp0 JIT (with gpu_common_str) succeeded on "
            "%s dev[%d]\n",
            hostname, dev_idx);
    clReleaseProgram(prog);
    return 0;
}

/* hx codegen sub-phase 2a.5 (2026-05-21): retain-the-program variant of
 * gpu_opencl_jit_compile_source_with_common. Builds the program with
 * gpu_common_str prepended, looks up entry_point_name, and hands BOTH
 * cl_program and cl_kernel back to the caller so the validation harness
 * can dispatch against actual data. Caller is responsible for
 * clReleaseKernel(*out_kernel) and clReleaseProgram(*out_program). FATAL
 * with full diagnostic on any failure (build, alloc, entry-point lookup)
 * per feedback_external_failures_are_fatal.md. */
int gpu_opencl_jit_compile_source_with_common_keep(
    int dev_idx, const char *src, const char *build_opts,
    const char *entry_point_name,
    cl_program *out_program, cl_kernel *out_kernel)
{
    char hostname[256];
    mdx_gethostname(hostname, sizeof(hostname));

    if (!ocl_ready) {
        fprintf(stderr,
            "FATAL: %s:%d hx codegen JIT (keep) requested but OpenCL not "
            "initialized on %s\n",
            __FILE__, __LINE__, hostname);
        exit(1);
    }
    if (dev_idx < 0 || dev_idx >= num_gpu_devs) {
        fprintf(stderr,
            "FATAL: %s:%d hx codegen JIT (keep) dev_idx=%d out of range "
            "[0..%d) on %s\n",
            __FILE__, __LINE__, dev_idx, num_gpu_devs, hostname);
        exit(1);
    }
    if (!src || !entry_point_name || !out_program || !out_kernel) {
        fprintf(stderr,
            "FATAL: %s:%d hx codegen JIT (keep) NULL arg: src=%p entry=%p "
            "out_prog=%p out_kern=%p on %s\n",
            __FILE__, __LINE__, (void*)src, (void*)entry_point_name,
            (void*)out_program, (void*)out_kernel, hostname);
        exit(1);
    }

    struct gpu_device *d = &gpu_devs[dev_idx];
    cl_int err = CL_SUCCESS;
    const char *sources[2] = { gpu_common_str, src };
    /* The shared builder makes any compiler failure fatal, with the
     * "OpenCL compiler failure" message (gpu_kernel_cache.c). */
    cl_program prog = gpu_kernel_cache_build_program(d->ctx, d->dev, 2, sources,
                          build_opts ? build_opts : "-cl-std=CL1.2", &err);

    cl_kernel kern = clCreateKernel(prog, entry_point_name, &err);
    if (err != CL_SUCCESS || !kern) {
        fprintf(stderr,
            "FATAL: %s:%d hx codegen (keep) clCreateKernel(\"%s\") "
            "failed on %s dev[%d] (err=%d)\n",
            __FILE__, __LINE__, entry_point_name, hostname, dev_idx, err);
        clReleaseProgram(prog);
        exit(1);
    }

    fprintf(stderr,
            "hx codegen: JIT (with common, retained) succeeded on %s "
            "dev[%d] entry=%s\n",
            hostname, dev_idx, entry_point_name);

    *out_program = prog;
    *out_kernel  = kern;
    return 0;
}

/* hx codegen sub-phase 2a.5 (2026-05-21): byte-exact validation harness
 * for the codegen-emitted e347 (MD5MD5SALT) kernel. The caller has
 * already JIT-compiled the kernel via _with_common_keep and uploaded
 * salts/compact-table via gpu_opencl_set_salts/set_compact_table.
 *
 * Given:
 *   - candidate plaintexts packed as [len_u8][bytes] (host-side)
 *   - per-candidate byte offsets into the packed buffer
 *   - n_salts (already set via set_salts; only the count is read here)
 *
 * Allocates the kernel B buffer quadruple (b_proto_packed_buf,
 * b_proto_chunk_index, OCLParams payload, b_hits, b_hit_count,
 * b_hashes_shown -- the last three reuse the device-resident fields),
 * sets all 16 kernel B args, enqueues, reads hits back.
 *
 * Returns 0 on success and populates *out_hits with up to *out_n_hits
 * hits in 19-uint32 stride. *out_n_hits is updated to the actual count.
 * FATAL on any setup or dispatch error. */
int gpu_opencl_e347_validate_dispatch(
    int dev_idx, cl_kernel kern,
    const unsigned char *packed_words, uint32_t packed_size,
    const uint32_t *word_offset, uint32_t num_words,
    uint32_t num_salts,
    uint32_t *out_hits, int *out_n_hits, int max_hits)
{
    char hostname[256];
    mdx_gethostname(hostname, sizeof(hostname));

    if (!ocl_ready || dev_idx < 0 || dev_idx >= num_gpu_devs) {
        fprintf(stderr,
            "FATAL: %s:%d e347 validate: OpenCL not ready or dev_idx=%d "
            "out of range on %s\n",
            __FILE__, __LINE__, dev_idx, hostname);
        exit(1);
    }
    if (!kern || !packed_words || !word_offset || !out_hits ||
        !out_n_hits || num_words == 0 || packed_size == 0 || num_salts == 0)
    {
        fprintf(stderr,
            "FATAL: %s:%d e347 validate: bad args on %s "
            "(kern=%p pw=%p wo=%p oh=%p onh=%p nw=%u ps=%u ns=%u)\n",
            __FILE__, __LINE__, hostname,
            (void*)kern, (void*)packed_words, (void*)word_offset,
            (void*)out_hits, (void*)out_n_hits,
            num_words, packed_size, num_salts);
        exit(1);
    }

    struct gpu_device *d = &gpu_devs[dev_idx];
    cl_int err = CL_SUCCESS;

    /* --- 1. Allocate / reuse kernel B input buffers ---
     * b_proto_packed_buf + b_proto_chunk_index are normally provisioned
     * by gpu_opencl_kernelb_alloc_buffers (lazy on first kernel A run).
     * For the validation harness we just allocate fresh ones sized for
     * the fixture; release at the end of this dispatch. */
    cl_mem b_packed = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY,
                                     packed_size, NULL, &err);
    if (err != CL_SUCCESS || !b_packed) {
        fprintf(stderr,
            "FATAL: %s:%d e347 validate: clCreateBuffer(b_packed %u B) "
            "failed on %s dev[%d] (err=%d)\n",
            __FILE__, __LINE__, packed_size, hostname, dev_idx, err);
        exit(1);
    }
    cl_mem b_chunk = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY,
                                    num_words * sizeof(uint32_t),
                                    NULL, &err);
    if (err != CL_SUCCESS || !b_chunk) {
        fprintf(stderr,
            "FATAL: %s:%d e347 validate: clCreateBuffer(b_chunk %u entries) "
            "failed on %s dev[%d] (err=%d)\n",
            __FILE__, __LINE__, num_words, hostname, dev_idx, err);
        exit(1);
    }
    err = clEnqueueWriteBuffer(d->queue, b_packed, CL_TRUE, 0,
                               packed_size, packed_words, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr,
            "FATAL: %s:%d e347 validate: write b_packed failed on %s "
            "dev[%d] (err=%d)\n",
            __FILE__, __LINE__, hostname, dev_idx, err);
        exit(1);
    }
    err = clEnqueueWriteBuffer(d->queue, b_chunk, CL_TRUE, 0,
                               num_words * sizeof(uint32_t),
                               word_offset, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr,
            "FATAL: %s:%d e347 validate: write b_chunk failed on %s "
            "dev[%d] (err=%d)\n",
            __FILE__, __LINE__, hostname, dev_idx, err);
        exit(1);
    }

    /* --- 2. Populate OCLParams payload ---
     * The codegen kernel reads base_word_idx, packed_size, num_words,
     * num_salts, salt_start, compact_mask, max_probe, hash_data_count,
     * max_hits, overflow_count. Re-use d->b_dispatch_payload if it
     * exists (created during normal dispatch); else allocate a temp. */
    OCLParams params;
    memset(&params, 0, sizeof(params));
    params.compact_mask     = d->compact_mask;
    params.num_words        = num_words;
    params.num_salts        = num_salts;
    params.salt_start       = 0;
    params.max_probe        = 128;          /* harness probe depth */
    params.hash_data_count  = (uint32_t)d->hash_data_count;
    params.max_hits         = (uint32_t)max_hits;
    params.overflow_count   = 0;
    params.max_iter         = 1;
    params.iter_count       = 1;
    params.num_rules        = 1;
    params.base_word_idx    = 0;
    params.packed_size      = packed_size;

    cl_mem b_payload = clCreateBuffer(d->ctx, CL_MEM_READ_WRITE,
                                      sizeof(OCLParams) + 32, NULL, &err);
    if (err != CL_SUCCESS || !b_payload) {
        fprintf(stderr,
            "FATAL: %s:%d e347 validate: clCreateBuffer(b_payload) failed "
            "on %s dev[%d] (err=%d)\n",
            __FILE__, __LINE__, hostname, dev_idx, err);
        exit(1);
    }
    {
        /* Write OCLParams to head; zero-init the 32-byte tail (the kernel
         * reads ovr_set at payload+100 and ovr_gid at payload+104 -- those
         * sit just past sizeof(OCLParams)=128 in the actual production
         * layout, but the codegen kernel uses payload+100/+104 directly
         * over the OCLParams struct head -- per the emitter we read at
         * offsets 100/104 which alias overflow_first_set + num_rules. For
         * harness purposes these are zeroed in `params` already. */
        unsigned char *plzero = (unsigned char *)calloc(1,
                                    sizeof(OCLParams) + 32);
        if (!plzero) {
            fprintf(stderr,
                "FATAL: %s:%d e347 validate: calloc(payload zero) failed\n",
                __FILE__, __LINE__);
            exit(1);
        }
        memcpy(plzero, &params, sizeof(OCLParams));
        err = clEnqueueWriteBuffer(d->queue, b_payload, CL_TRUE, 0,
                                   sizeof(OCLParams) + 32, plzero,
                                   0, NULL, NULL);
        free(plzero);
        if (err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d e347 validate: write b_payload failed on %s "
                "dev[%d] (err=%d)\n",
                __FILE__, __LINE__, hostname, dev_idx, err);
            exit(1);
        }
    }

    /* --- 3. Zero b_hit_count and reset b_hashes_shown ---
     * Both are device-resident across dispatches. */
    {
        uint32_t zero32 = 0;
        err = clEnqueueWriteBuffer(d->queue, d->b_hit_count, CL_TRUE, 0,
                                   sizeof(zero32), &zero32, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d e347 validate: zero b_hit_count failed on %s "
                "dev[%d] (err=%d)\n",
                __FILE__, __LINE__, hostname, dev_idx, err);
            exit(1);
        }
    }
    /* b_hashes_shown sizing: one uint per hash_data entry + overflow.
     * For the validation harness, the number of distinct plant slots ==
     * hash_data_count; allocate that many and zero them. */
    {
        size_t hs_bytes = (size_t)d->hash_data_count * sizeof(uint32_t);
        if (hs_bytes < 64) hs_bytes = 64;        /* MIN_BUFFER guard */
        if (!d->b_hashes_shown || d->hashes_shown_count < d->hash_data_count) {
            if (d->b_hashes_shown) clReleaseMemObject(d->b_hashes_shown);
            d->b_hashes_shown = clCreateBuffer(d->ctx, CL_MEM_READ_WRITE,
                                               hs_bytes, NULL, &err);
            if (err != CL_SUCCESS || !d->b_hashes_shown) {
                fprintf(stderr,
                    "FATAL: %s:%d e347 validate: alloc b_hashes_shown "
                    "(%zu B) failed on %s dev[%d] (err=%d)\n",
                    __FILE__, __LINE__, hs_bytes, hostname, dev_idx, err);
                exit(1);
            }
            d->hashes_shown_count = d->hash_data_count;
        }
        unsigned char *hz = (unsigned char *)calloc(1, hs_bytes);
        if (hz) {
            clEnqueueWriteBuffer(d->queue, d->b_hashes_shown, CL_TRUE, 0,
                                 hs_bytes, hz, 0, NULL, NULL);
            free(hz);
        }
    }

    /* --- 4. Allocate hits buffer ---
     * Reuse d->b_hits if large enough; else fresh. */
    size_t hits_bytes = (size_t)max_hits * GPU_HIT_STRIDE * sizeof(uint32_t);
    cl_mem b_hits_local = NULL;
    int use_local_hits = 0;
    if (!d->b_hits) {
        b_hits_local = clCreateBuffer(d->ctx, CL_MEM_READ_WRITE,
                                      hits_bytes, NULL, &err);
        if (err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d e347 validate: alloc b_hits (%zu B) failed "
                "on %s dev[%d] (err=%d)\n",
                __FILE__, __LINE__, hits_bytes, hostname, dev_idx, err);
            exit(1);
        }
        use_local_hits = 1;
    }
    cl_mem b_hits = use_local_hits ? b_hits_local : d->b_hits;

    /* --- 5. Set kernel B args (16 args per signature) --- */
    {
        int a = 0;
#define EH_ARG(n, sz, vp) do { cl_int _e = clSetKernelArg(kern, n, sz, vp); \
    if (_e != CL_SUCCESS) { \
        fprintf(stderr, "FATAL: %s:%d e347 validate: setarg %d on %s " \
                "dev[%d] err=%d\n", \
                __FILE__, __LINE__, n, hostname, dev_idx, _e); exit(1); } \
    } while (0)
        EH_ARG(a++, sizeof(cl_mem), &b_payload);
        EH_ARG(a++, sizeof(cl_mem), &b_packed);
        EH_ARG(a++, sizeof(cl_mem), &b_chunk);
        EH_ARG(a++, sizeof(cl_mem), &d->b_salt_data);
        EH_ARG(a++, sizeof(cl_mem), &d->b_salt_off);
        EH_ARG(a++, sizeof(cl_mem), &d->b_salt_len);
        EH_ARG(a++, sizeof(cl_mem), &d->b_compact_fp);
        EH_ARG(a++, sizeof(cl_mem), &d->b_compact_idx);
        EH_ARG(a++, sizeof(cl_mem), &d->b_hash_data);
        EH_ARG(a++, sizeof(cl_mem), &d->b_hash_data_off);
        EH_ARG(a++, sizeof(cl_mem), &b_hits);
        EH_ARG(a++, sizeof(cl_mem), &d->b_hit_count);
        EH_ARG(a++, sizeof(cl_mem), &d->b_overflow_keys);
        EH_ARG(a++, sizeof(cl_mem), &d->b_overflow_hashes);
        EH_ARG(a++, sizeof(cl_mem), &d->b_overflow_offsets);
        EH_ARG(a++, sizeof(cl_mem), &d->b_hashes_shown);
#undef EH_ARG
        (void)a;
    }

    /* --- 6. Enqueue ---
     * Grid: codegen kernel uses gid / num_salt_chunks for word_idx and
     * gid % num_salt_chunks for salt_chunk_idx; SALT_BATCH=64 inner loop
     * per thread. Logical threads = num_words * num_salt_chunks.
     *
     * Phase 5 sub-phase 5a.1+ fix (2026-05-22): the codegen kernel has
     * __attribute__((reqd_work_group_size(64,1,1))) from the 4a.1 R8 fix
     * in hx_emit_opencl.c rev 1.5. Passing NULL for local_work_size lets
     * the driver auto-pick a WG size, which conflicts with the kernel
     * attribute on Pascal and returns CL_INVALID_WORK_GROUP_SIZE (-54).
     * Fix: pad gsize up to a multiple of 64, pass lsize=64 explicitly.
     * The kernel's `if (word_idx >= params.num_words) return;` early
     * bailout (line ~291 of emitted source) handles the padding threads
     * cleanly. */
    {
        uint32_t num_salt_chunks =
            (num_salts + 64u - 1u) / 64u;
        if (num_salt_chunks == 0u) num_salt_chunks = 1u;
        size_t gsize_unpadded =
            (size_t)num_words * (size_t)num_salt_chunks;
        size_t lsize = 64;
        size_t gsize = ((gsize_unpadded + lsize - 1) / lsize) * lsize;
        err = clEnqueueNDRangeKernel(d->queue, kern, 1, NULL,
                                     &gsize, &lsize, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d e347 validate: enqueue (gsize=%zu) failed "
                "on %s dev[%d] (err=%d)\n",
                __FILE__, __LINE__, gsize, hostname, dev_idx, err);
            exit(1);
        }
        err = clFinish(d->queue);
        if (err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d e347 validate: clFinish failed on %s "
                "dev[%d] (err=%d)\n",
                __FILE__, __LINE__, hostname, dev_idx, err);
            exit(1);
        }
    }

    /* --- 7. Read hit_count then hits --- */
    uint32_t hcount = 0;
    err = clEnqueueReadBuffer(d->queue, d->b_hit_count, CL_TRUE, 0,
                              sizeof(uint32_t), &hcount, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr,
            "FATAL: %s:%d e347 validate: read hit_count failed on %s "
            "dev[%d] (err=%d)\n",
            __FILE__, __LINE__, hostname, dev_idx, err);
        exit(1);
    }
    if ((int)hcount > max_hits) hcount = (uint32_t)max_hits;
    if (hcount > 0) {
        err = clEnqueueReadBuffer(d->queue, b_hits, CL_TRUE, 0,
                                  (size_t)hcount * GPU_HIT_STRIDE * sizeof(uint32_t),
                                  out_hits, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d e347 validate: read b_hits (%u hits) failed "
                "on %s dev[%d] (err=%d)\n",
                __FILE__, __LINE__, hcount, hostname, dev_idx, err);
            exit(1);
        }
    }
    *out_n_hits = (int)hcount;

    /* --- 8. Release per-invocation buffers --- */
    clReleaseMemObject(b_packed);
    clReleaseMemObject(b_chunk);
    clReleaseMemObject(b_payload);
    if (use_local_hits && b_hits_local) clReleaseMemObject(b_hits_local);

    return 0;
}

/* hx codegen sub-phase 5a.2 (2026-05-22): validate-harness dispatch for
 * the MAKE_MD5PASS family kernel (entry-point kernelb_hx_codegen_phase0).
 *
 * Sibling to gpu_opencl_e347_validate_dispatch -- structurally identical
 * for the 16-arg bind, OCLParams payload setup, hits buffer alloc, and
 * readback. Two differences from e347 dispatch:
 *
 *   1. Per-thread topology: family is unsalted, so gsize is simply
 *      ceil(num_words, lsize=64) instead of num_words * num_salt_chunks.
 *      params.num_salts is forced to 1 (any nonzero) so the kernel's
 *      (unused) salt-table reads don't trip an empty-buffer fault on
 *      drivers that aggressively prefault.
 *
 *   2. The kernel ignores salts/salt_offsets/salt_lens, but the args
 *      MUST still be bound to a real cl_mem (NULL is rejected). Caller
 *      passes a single zero-filled salt entry to d->b_salt_data via
 *      gpu_opencl_set_salts() prior to invocation.
 *
 * Result: hits in 19-uint stride identical to e347. sidx field is
 * always 0 (per family kernel emit). digest comparison uses h0..h3
 * (4 uints / 16 bytes) -- the harness handles SHA1's full 20-byte
 * digest by comparing only the first 16 bytes in the round-trip diff;
 * the underlying HashDataBuf still holds the full 20-byte oracle entry
 * for any future round-trip readback. */
int gpu_opencl_kernelb_family_validate_dispatch(
    int dev_idx, cl_kernel kern,
    const unsigned char *packed_words, uint32_t packed_size,
    const uint32_t *word_offset, uint32_t num_words,
    uint32_t *out_hits, int *out_n_hits, int max_hits)
{
    char hostname[256];
    mdx_gethostname(hostname, sizeof(hostname));

    if (!ocl_ready || dev_idx < 0 || dev_idx >= num_gpu_devs) {
        fprintf(stderr,
            "FATAL: %s:%d family validate: OpenCL not ready or dev_idx=%d "
            "out of range on %s\n",
            __FILE__, __LINE__, dev_idx, hostname);
        exit(1);
    }
    if (!kern || !packed_words || !word_offset || !out_hits ||
        !out_n_hits || num_words == 0 || packed_size == 0)
    {
        fprintf(stderr,
            "FATAL: %s:%d family validate: bad args on %s "
            "(kern=%p pw=%p wo=%p oh=%p onh=%p nw=%u ps=%u)\n",
            __FILE__, __LINE__, hostname,
            (void*)kern, (void*)packed_words, (void*)word_offset,
            (void*)out_hits, (void*)out_n_hits,
            num_words, packed_size);
        exit(1);
    }

    struct gpu_device *d = &gpu_devs[dev_idx];
    cl_int err = CL_SUCCESS;

    /* 1. Allocate fresh kernel-B input buffers. */
    cl_mem b_packed = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY,
                                     packed_size, NULL, &err);
    if (err != CL_SUCCESS || !b_packed) {
        fprintf(stderr,
            "FATAL: %s:%d family validate: clCreateBuffer(b_packed %u B) "
            "failed on %s dev[%d] (err=%d)\n",
            __FILE__, __LINE__, packed_size, hostname, dev_idx, err);
        exit(1);
    }
    cl_mem b_chunk = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY,
                                    num_words * sizeof(uint32_t),
                                    NULL, &err);
    if (err != CL_SUCCESS || !b_chunk) {
        fprintf(stderr,
            "FATAL: %s:%d family validate: clCreateBuffer(b_chunk %u) "
            "failed on %s dev[%d] (err=%d)\n",
            __FILE__, __LINE__, num_words, hostname, dev_idx, err);
        exit(1);
    }
    err = clEnqueueWriteBuffer(d->queue, b_packed, CL_TRUE, 0,
                               packed_size, packed_words, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr,
            "FATAL: %s:%d family validate: write b_packed failed on %s "
            "dev[%d] (err=%d)\n",
            __FILE__, __LINE__, hostname, dev_idx, err);
        exit(1);
    }
    err = clEnqueueWriteBuffer(d->queue, b_chunk, CL_TRUE, 0,
                               num_words * sizeof(uint32_t),
                               word_offset, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr,
            "FATAL: %s:%d family validate: write b_chunk failed on %s "
            "dev[%d] (err=%d)\n",
            __FILE__, __LINE__, hostname, dev_idx, err);
        exit(1);
    }

    /* 2. OCLParams payload. num_salts=1 (kernel ignores; nonzero to
     * keep any driver-internal assertions on salt-table args happy). */
    OCLParams params;
    memset(&params, 0, sizeof(params));
    params.compact_mask     = d->compact_mask;
    params.num_words        = num_words;
    params.num_salts        = 1;
    params.salt_start       = 0;
    params.max_probe        = 128;
    params.hash_data_count  = (uint32_t)d->hash_data_count;
    params.max_hits         = (uint32_t)max_hits;
    params.overflow_count   = 0;
    params.max_iter         = 1;
    params.iter_count       = 1;
    params.num_rules        = 1;
    params.base_word_idx    = 0;
    params.packed_size      = packed_size;

    cl_mem b_payload = clCreateBuffer(d->ctx, CL_MEM_READ_WRITE,
                                      sizeof(OCLParams) + 32, NULL, &err);
    if (err != CL_SUCCESS || !b_payload) {
        fprintf(stderr,
            "FATAL: %s:%d family validate: clCreateBuffer(b_payload) "
            "failed on %s dev[%d] (err=%d)\n",
            __FILE__, __LINE__, hostname, dev_idx, err);
        exit(1);
    }
    {
        unsigned char *plzero =
            (unsigned char *)calloc(1, sizeof(OCLParams) + 32);
        if (!plzero) {
            fprintf(stderr,
                "FATAL: %s:%d family validate: calloc(payload) failed\n",
                __FILE__, __LINE__);
            exit(1);
        }
        memcpy(plzero, &params, sizeof(OCLParams));
        err = clEnqueueWriteBuffer(d->queue, b_payload, CL_TRUE, 0,
                                   sizeof(OCLParams) + 32, plzero,
                                   0, NULL, NULL);
        free(plzero);
        if (err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d family validate: write b_payload failed on "
                "%s dev[%d] (err=%d)\n",
                __FILE__, __LINE__, hostname, dev_idx, err);
            exit(1);
        }
    }

    /* 3. Zero b_hit_count and provision b_hashes_shown. */
    {
        uint32_t zero32 = 0;
        err = clEnqueueWriteBuffer(d->queue, d->b_hit_count, CL_TRUE, 0,
                                   sizeof(zero32), &zero32, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d family validate: zero b_hit_count failed on "
                "%s dev[%d] (err=%d)\n",
                __FILE__, __LINE__, hostname, dev_idx, err);
            exit(1);
        }
    }
    {
        size_t hs_bytes = (size_t)d->hash_data_count * sizeof(uint32_t);
        if (hs_bytes < 64) hs_bytes = 64;
        if (!d->b_hashes_shown || d->hashes_shown_count < d->hash_data_count) {
            if (d->b_hashes_shown) clReleaseMemObject(d->b_hashes_shown);
            d->b_hashes_shown = clCreateBuffer(d->ctx, CL_MEM_READ_WRITE,
                                               hs_bytes, NULL, &err);
            if (err != CL_SUCCESS || !d->b_hashes_shown) {
                fprintf(stderr,
                    "FATAL: %s:%d family validate: alloc b_hashes_shown "
                    "(%zu B) failed on %s dev[%d] (err=%d)\n",
                    __FILE__, __LINE__, hs_bytes, hostname, dev_idx, err);
                exit(1);
            }
            d->hashes_shown_count = d->hash_data_count;
        }
        unsigned char *hz = (unsigned char *)calloc(1, hs_bytes);
        if (hz) {
            clEnqueueWriteBuffer(d->queue, d->b_hashes_shown, CL_TRUE, 0,
                                 hs_bytes, hz, 0, NULL, NULL);
            free(hz);
        }
    }

    /* 4. Hits buffer. */
    size_t hits_bytes = (size_t)max_hits * GPU_HIT_STRIDE * sizeof(uint32_t);
    cl_mem b_hits_local = NULL;
    int use_local_hits = 0;
    if (!d->b_hits) {
        b_hits_local = clCreateBuffer(d->ctx, CL_MEM_READ_WRITE,
                                      hits_bytes, NULL, &err);
        if (err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d family validate: alloc b_hits (%zu B) "
                "failed on %s dev[%d] (err=%d)\n",
                __FILE__, __LINE__, hits_bytes, hostname, dev_idx, err);
            exit(1);
        }
        use_local_hits = 1;
    }
    cl_mem b_hits = use_local_hits ? b_hits_local : d->b_hits;

    /* 5. Set 16 args. The 4 salt-table args bind to device's salt
     * buffers (provisioned via gpu_opencl_set_salts before this call,
     * even though the kernel ignores them). */
    {
        int a = 0;
#define FA_ARG(n, sz, vp) do { cl_int _e = clSetKernelArg(kern, n, sz, vp); \
    if (_e != CL_SUCCESS) { \
        fprintf(stderr, "FATAL: %s:%d family validate: setarg %d on %s " \
                "dev[%d] err=%d\n", \
                __FILE__, __LINE__, n, hostname, dev_idx, _e); exit(1); } \
    } while (0)
        FA_ARG(a++, sizeof(cl_mem), &b_payload);
        FA_ARG(a++, sizeof(cl_mem), &b_packed);
        FA_ARG(a++, sizeof(cl_mem), &b_chunk);
        FA_ARG(a++, sizeof(cl_mem), &d->b_salt_data);
        FA_ARG(a++, sizeof(cl_mem), &d->b_salt_off);
        FA_ARG(a++, sizeof(cl_mem), &d->b_salt_len);
        FA_ARG(a++, sizeof(cl_mem), &d->b_compact_fp);
        FA_ARG(a++, sizeof(cl_mem), &d->b_compact_idx);
        FA_ARG(a++, sizeof(cl_mem), &d->b_hash_data);
        FA_ARG(a++, sizeof(cl_mem), &d->b_hash_data_off);
        FA_ARG(a++, sizeof(cl_mem), &b_hits);
        FA_ARG(a++, sizeof(cl_mem), &d->b_hit_count);
        FA_ARG(a++, sizeof(cl_mem), &d->b_overflow_keys);
        FA_ARG(a++, sizeof(cl_mem), &d->b_overflow_hashes);
        FA_ARG(a++, sizeof(cl_mem), &d->b_overflow_offsets);
        FA_ARG(a++, sizeof(cl_mem), &d->b_hashes_shown);
#undef FA_ARG
        (void)a;
    }

    /* 6. Enqueue. Per-thread (no salt chunks); pad to lsize=64
     * multiple to satisfy reqd_work_group_size(64,1,1) on the emitted
     * kernel. Kernel's `if (word_idx >= params.num_words) return;`
     * early-exits the padding threads. */
    {
        size_t lsize = 64;
        size_t gsize = ((num_words + lsize - 1) / lsize) * lsize;
        err = clEnqueueNDRangeKernel(d->queue, kern, 1, NULL,
                                     &gsize, &lsize, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d family validate: enqueue (gsize=%zu) failed "
                "on %s dev[%d] (err=%d)\n",
                __FILE__, __LINE__, gsize, hostname, dev_idx, err);
            exit(1);
        }
        err = clFinish(d->queue);
        if (err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d family validate: clFinish failed on %s "
                "dev[%d] (err=%d)\n",
                __FILE__, __LINE__, hostname, dev_idx, err);
            exit(1);
        }
    }

    /* 7. Read hit count + hits. */
    uint32_t hcount = 0;
    err = clEnqueueReadBuffer(d->queue, d->b_hit_count, CL_TRUE, 0,
                              sizeof(uint32_t), &hcount, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr,
            "FATAL: %s:%d family validate: read hit_count failed on %s "
            "dev[%d] (err=%d)\n",
            __FILE__, __LINE__, hostname, dev_idx, err);
        exit(1);
    }
    if ((int)hcount > max_hits) hcount = (uint32_t)max_hits;
    if (hcount > 0) {
        err = clEnqueueReadBuffer(d->queue, b_hits, CL_TRUE, 0,
                                  (size_t)hcount * GPU_HIT_STRIDE *
                                      sizeof(uint32_t),
                                  out_hits, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d family validate: read b_hits (%u hits) "
                "failed on %s dev[%d] (err=%d)\n",
                __FILE__, __LINE__, hcount, hostname, dev_idx, err);
            exit(1);
        }
    }
    *out_n_hits = (int)hcount;

    /* 8. Release per-invocation buffers. */
    clReleaseMemObject(b_packed);
    clReleaseMemObject(b_chunk);
    clReleaseMemObject(b_payload);
    if (use_local_hits && b_hits_local) clReleaseMemObject(b_hits_local);

    return 0;
}

/* hx codegen sub-phase 2a.5 (2026-05-21): cleanup pair for the keep
 * variant. Lets callers from TUs without OpenCL headers (mdxfind.c)
 * release the JIT-retained handles. Idempotent on NULL. */
void gpu_opencl_jit_release_keep(struct _cl_program *prog,
                                 struct _cl_kernel *kern)
{
    if (kern) clReleaseKernel((cl_kernel)kern);
    if (prog) clReleaseProgram((cl_program)prog);
}

/* BF Phase 3 (2026-05-10): the multi-GPU atomic-cursor BF machinery
 * (_bf_cursor, _bf_active, gpu_opencl_bf_start/stop/active/set_partition/
 * set_tail_start) has been retired. BF on GPU now flows exclusively
 * through the chunk-as-job producer at mdxfind.c:~48590 + the rules-
 * engine path in gpu_opencl_dispatch_md5_rules. The bf_mode arm inside
 * gpu_opencl_dispatch_batch is gone in this same commit. See
 * project_bf_chunk_as_job.md Phase 3. RCS history retains the prior
 * machinery (gpu_opencl.c rev 1.160). */

int gpu_opencl_max_batch(int dev_idx) {
    if (dev_idx < 0 || dev_idx >= num_gpu_devs) return GPUBATCH_MAX;
    return gpu_devs[dev_idx].max_batch;
}

/* BF Phase 3 (2026-05-10): gpu_opencl_bf_set_partition + gpu_opencl_bf_-
 * set_tail_start retired alongside the rest of the bf_partition_setup
 * machinery. RCS history retains the prior implementations (gpu_opencl.c
 * rev 1.160). */

/* The Phase 6.1 warm probe (gpu_opencl_warm_probe / _async / _wait) and
 * gpu_opencl_fam_rate were removed 2026-11-15: nothing read the rates it
 * stored once bf_partition_setup was retired, and its threads were never
 * joined.  RCS holds them (gpu_opencl.c 1.237). */

/* P1 BF prefilter bitmap builder (2026-12-04). Builds d->b_bf_prefilter +
 * d->bf_pf_mask from a target-hash set (hbuf/hoff/count/hlen), keyed on the
 * first 128 digest bits -- the SAME four LE uint32 words the probe compares and
 * the standalone bruteforce_phase0 kernel tests. Sized to stay ~L2-resident
 * (128 KB .. 1 MB). MUST be called at EVERY compact-table swap, or the bitmap
 * goes out of sync with the bound table and wrongly skips candidates -- the GPU
 * self-test catches exactly that (private 7-digest table vs a main-list bitmap:
 * ~1 of 7 passes by coincidence). Releases any prior bitmap; always leaves
 * b_bf_prefilter a valid buffer; bf_pf_mask == 0 disables the filter. */
static void gpu_opencl_build_bf_prefilter(struct gpu_device *d,
    const unsigned char *hbuf, const size_t *hoff, size_t count,
    const unsigned short *hlen, size_t mem_budget)
{
    cl_int pferr = CL_SUCCESS;
    if (d->b_bf_prefilter) { clReleaseMemObject(d->b_bf_prefilter); d->b_bf_prefilter = NULL; }
    d->bf_pf_mask = 0u;

    /* Size caps (the bloom is a pure optimization -- it never disables the
     * device or forces CPU; only the compact table does, above).
     *  - SPEED: a bloom bigger than the GPU L2 is just a random global read, no
     *    faster than the probe it skips. 1 MB is the value validated on the GTX
     *    1080 and fits the L2 of typical discrete GPUs. NVIDIA UNDER-REPORTS
     *    CL_DEVICE_GLOBAL_MEM_CACHE_SIZE (often 0 / L1), so the query is used
     *    ONLY to RAISE the cap on a genuinely big-cache GPU, never to shrink it
     *    below the known-good 1 MB -- shrinking it there collapsed the win.
     *  - AVAILABILITY: it must fit in whatever memory the compact table left,
     *    which binds last. */
    size_t cap = (size_t)(1024 * 1024);
    cl_ulong l2 = 0;
    clGetDeviceInfo(d->dev, CL_DEVICE_GLOBAL_MEM_CACHE_SIZE, sizeof(l2), &l2, NULL);
    if (l2 > 0 && (size_t)(l2 / 2) > cap) cap = (size_t)(l2 / 2);
    if (cap > (size_t)(8 * 1024 * 1024)) cap = (size_t)(8 * 1024 * 1024);
    if (mem_budget && cap > mem_budget) cap = mem_budget;
    uint64_t max_bits = (uint64_t)cap * 8ull;

    /* Target ~8x the digest count in bits (~12%% false positive), grown by
     * powers of two but never past the cache/memory cap. On a large list the
     * cap binds (higher FP but still cache-resident); on a small one the count
     * binds (tiny bloom, near-zero FP). */
    uint64_t B = (uint64_t)1 << 12;
    while ((B << 1) <= max_bits && B < (uint64_t)count * 8ull) B <<= 1;

    /* UTILITY FLOOR: if the capped bloom can't keep occupancy below ~50%
     * (B < 2x the digest count -> false positive > 50%% -> it mostly rejects
     * nothing and only adds a read), or the cap is tiny, skip it: filter
     * disabled, the GPU runs the direct probe. */
    if (count == 0 || B < (uint64_t)count * 2ull || cap < (size_t)(16 * 1024)) {
        uint32_t z = 0u;
        d->b_bf_prefilter = create_min_buf(d->ctx, d->queue, CL_MEM_READ_ONLY,
                                           sizeof(z), &z, &pferr);
        d->bf_pf_mask = 0u;
        return;
    }

    uint32_t pf_mask = (uint32_t)(B - 1);
    size_t   words   = (size_t)(B >> 5);
    uint32_t *pf = (uint32_t *)calloc(words, sizeof(uint32_t));
    if (pf) {
        for (size_t i = 0; i < count; i++) {
            const unsigned char *hp = hbuf + hoff[i];
            unsigned n  = hlen ? hlen[i] : 16u;
            unsigned nb = n < 16u ? n : 16u;
            uint32_t w[4] = {0u, 0u, 0u, 0u};
            for (unsigned b = 0; b < nb; b++)
                w[b >> 2] |= (uint32_t)hp[b] << ((b & 3u) * 8u);
            uint32_t idx = (w[0] ^ w[1] ^ w[2] ^ w[3]) & pf_mask;
            pf[idx >> 5] |= 1u << (idx & 31u);
        }
        d->b_bf_prefilter = create_min_buf(d->ctx, d->queue, CL_MEM_READ_ONLY,
                                           words * sizeof(uint32_t), pf, &pferr);
        if (pferr == CL_SUCCESS) d->bf_pf_mask = pf_mask;
        free(pf);
    }
    if (!d->b_bf_prefilter || pferr != CL_SUCCESS) {
        /* Host calloc or device alloc failed: keep the arg bindable, filter off,
         * GPU stays up (never FATAL, never CPU fallback over the bloom). */
        if (d->b_bf_prefilter) { clReleaseMemObject(d->b_bf_prefilter); d->b_bf_prefilter = NULL; }
        uint32_t z = 0u;
        d->b_bf_prefilter = create_min_buf(d->ctx, d->queue, CL_MEM_READ_ONLY,
                                           sizeof(z), &z, &pferr);
        d->bf_pf_mask = 0u;
    }
}

int gpu_opencl_set_compact_table(int dev_idx,
    uint32_t *compact_fp, uint32_t *compact_idx,
    uint64_t compact_size, uint64_t compact_mask,
    unsigned char *hash_data_buf, size_t hash_data_buf_size,
    size_t *hash_data_off, size_t hash_data_count,
    unsigned short *hash_data_len)
{
    if (!ocl_ready || dev_idx < 0 || dev_idx >= num_gpu_devs) return -1;
    struct gpu_device *d = &gpu_devs[dev_idx];
    /* Skip slots where init_device failed (parallel-init path: failed slots
     * remain in gpu_devs[] with device_disabled=1; their cl_context etc. are
     * uninitialized so any cl* call would crash). */
    if (d->device_disabled) return -1;
    cl_int err;

    /* Check if GPU has enough memory for the compact table + hash data */
    size_t needed = compact_size * sizeof(uint32_t) * 2   /* compact_fp + compact_idx */
                  + hash_data_buf_size                      /* hash_data_buf */
                  + hash_data_count * sizeof(uint64_t)      /* hash_data_off */
                  + hash_data_count * sizeof(uint16_t)      /* hash_data_len */
                  + GPU_MAX_HITS * GPU_HIT_STRIDE * sizeof(uint32_t)     /* hits buffer */
                  + 512 * 256;                              /* hexhash buffer */
    cl_ulong gpu_mem = 0;
    clGetDeviceInfo(d->dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gpu_mem), &gpu_mem, NULL);
    if (needed > (size_t)(gpu_mem * 0.8)) {
        fprintf(stderr, "OpenCL GPU[%d]: insufficient memory (%zuMB needed, %lluMB available) — DEVICE DISABLED, no GPU work routes here\n",
                dev_idx, needed / (1024*1024), (unsigned long long)(gpu_mem / (1024*1024)));
        d->device_disabled = 1;
        return -1;
    }

    d->compact_mask = compact_mask;
    d->hash_data_count = hash_data_count;

    /* Phase C: time the compact-table upload (CL_MEM_COPY_HOST_PTR is
     * implicit synchronous-ish copy, but timing the buffer-creates lets
     * us see how long the driver takes to provision + DMA the table to
     * VRAM). The "compact upload" wall = sum of all 5 buffer creates
     * for this device. */
    struct timespec _cu_t0, _cu_t1;
    clock_gettime(CLOCK_MONOTONIC, &_cu_t0);
    GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: compact upload START %zuMB\n",
              dev_idx, needed / (1024*1024));
    /* Allocate + upload via create_min_buf so per-target small workloads
     * (e.g. 6-hash compact table = 64 B fp/idx, ~96 B hash_data, 48 B
     * hash_data_off, 12 B hash_data_len) are padded to MIN_BUFFER_BYTES.
     * NVIDIA Windows cold-JIT validates buffer size at NDRange time
     * against kernel signature; small buffers are rejected with
     * CL_INVALID_KERNEL_ARGS even though kernel guards bound access.
     * Shooter 12-GPU RTX 4090 bug2b 2026-05-04. */
    d->b_compact_fp = create_min_buf(d->ctx, d->queue, CL_MEM_READ_ONLY,
                                     compact_size * sizeof(uint32_t),
                                     compact_fp, &err);
    if (err != CL_SUCCESS) goto alloc_fail;
    d->b_compact_idx = create_min_buf(d->ctx, d->queue, CL_MEM_READ_ONLY,
                                      compact_size * sizeof(uint32_t),
                                      compact_idx, &err);
    if (err != CL_SUCCESS) goto alloc_fail;
    d->b_hash_data = create_min_buf(d->ctx, d->queue, CL_MEM_READ_ONLY,
                                    hash_data_buf_size, hash_data_buf, &err);
    if (err != CL_SUCCESS) goto alloc_fail;

    uint64_t *off64 = (uint64_t *)malloc_lock(hash_data_count * sizeof(uint64_t),"gpu temp");
    for (size_t i = 0; i < hash_data_count; i++) off64[i] = hash_data_off[i];
    d->b_hash_data_off = create_min_buf(d->ctx, d->queue, CL_MEM_READ_ONLY,
                                        hash_data_count * sizeof(uint64_t),
                                        off64, &err);
    if (err != CL_SUCCESS) { free(off64); goto alloc_fail; }

    d->b_hash_data_len = create_min_buf(d->ctx, d->queue, CL_MEM_READ_ONLY,
                                        hash_data_count * sizeof(uint16_t),
                                        (void*)hash_data_len, &err);
    if (err != CL_SUCCESS) { free(off64); goto alloc_fail; }

    free(off64);

    /* BF prefilter bitmap: rebuilt here for the main table (read only by the
     * standalone bruteforce_phase0 kernel). The self-test swap rebuilds it too
     * (gpu_opencl_selftest_begin/_end), so it always matches the bound table.
     * Budget = memory the compact table left under the 0.8 ceiling; the bloom
     * is droppable, so a tight budget disables it, never the device. */
    {
        size_t budget = ((double)needed < gpu_mem * 0.8)
                      ? (size_t)(gpu_mem * 0.8) - needed : 0;
        gpu_opencl_build_bf_prefilter(d, hash_data_buf, hash_data_off,
                                      hash_data_count, hash_data_len, budget);
    }

    clock_gettime(CLOCK_MONOTONIC, &_cu_t1);
    {
        double _cu_ms = (_cu_t1.tv_sec - _cu_t0.tv_sec) * 1e3
                      + (_cu_t1.tv_nsec - _cu_t0.tv_nsec) / 1e6;
        double _cu_gbps = (_cu_ms > 0.001)
                        ? ((double)needed / (_cu_ms / 1e3) / (1024.0*1024*1024))
                        : 0.0;
        GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: compact upload DONE in %.2fs (%.2f GB/s)\n",
                  dev_idx, _cu_ms / 1e3, _cu_gbps);
    }

    /* Read-back probes: first 256 + last 256 bytes of each compact buffer. */
    {
        size_t fp_bytes = compact_size * sizeof(uint32_t);
        size_t head = fp_bytes < 256 ? fp_bytes : 256;
        gpu_readback_probe(dev_idx, d->queue, d->b_compact_fp, 0, head,
                           compact_fp, "set_compact", "b_compact_fp[head]");
        gpu_readback_probe(dev_idx, d->queue, d->b_compact_idx, 0, head,
                           compact_idx, "set_compact", "b_compact_idx[head]");
        if (fp_bytes > 512) {
            size_t off = fp_bytes - 256;
            gpu_readback_probe(dev_idx, d->queue, d->b_compact_fp, off, 256,
                               (const unsigned char *)compact_fp + off, "set_compact", "b_compact_fp[tail]");
            gpu_readback_probe(dev_idx, d->queue, d->b_compact_idx, off, 256,
                               (const unsigned char *)compact_idx + off, "set_compact", "b_compact_idx[tail]");
        }
    }

    GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: compact table registered (%llu slots, %u hashes, %zuMB)\n",
            dev_idx, (unsigned long long)compact_size, (unsigned)hash_data_count,
            needed / (1024*1024));
    return 0;

alloc_fail:
    fprintf(stderr, "OpenCL GPU[%d]: buffer allocation failed (err=%d) — DEVICE DISABLED, no GPU work routes here\n", dev_idx, err);
    if (d->b_compact_fp) { clReleaseMemObject(d->b_compact_fp); d->b_compact_fp = NULL; }
    if (d->b_compact_idx) { clReleaseMemObject(d->b_compact_idx); d->b_compact_idx = NULL; }
    if (d->b_hash_data) { clReleaseMemObject(d->b_hash_data); d->b_hash_data = NULL; }
    if (d->b_hash_data_off) { clReleaseMemObject(d->b_hash_data_off); d->b_hash_data_off = NULL; }
    if (d->b_hash_data_len) { clReleaseMemObject(d->b_hash_data_len); d->b_hash_data_len = NULL; }
    d->device_disabled = 1;
    return -1;
}

/* GPU self-test: bind a private compact table to one device, run one dispatch
 * against it, and put the real one back.  Nothing in the dispatch paths
 * changes: they read the table, its shape and the dedup buffer from the
 * device, and all three are swapped here.  b_hashes_shown is left NULL so
 * the dispatch allocates and zeroes a fresh one -- the real one holds the
 * run's dedup state and must not be touched.  The overflow buffers stay
 * bound; overflow_count 0 means the kernel never reads them. */
void gpu_opencl_selftest_begin(int dev_idx,
    const uint32_t *cfp, const uint32_t *cidx, uint64_t csize, uint64_t cmask,
    const unsigned char *hbuf, size_t hbuf_size,
    const size_t *hoff, size_t count, const unsigned short *hlen)
{
    if (dev_idx < 0 || dev_idx >= num_gpu_devs)
        GPU_FATAL("self-test begin: device %d out of range", dev_idx);
    struct gpu_device *d = &gpu_devs[dev_idx];
    if (d->st_on)
        GPU_FATAL("self-test begin: GPU[%d] already holds a private table", dev_idx);
    cl_int err = CL_SUCCESS;
    uint64_t off64[256];
    if (count == 0 || count > 256)
        GPU_FATAL("self-test begin: GPU[%d] table of %zu entries", dev_idx, count);
    for (size_t i = 0; i < count; i++) off64[i] = hoff[i];
    d->st_fp = d->b_compact_fp;      d->st_idx = d->b_compact_idx;
    d->st_data = d->b_hash_data;     d->st_off = d->b_hash_data_off;
    d->st_len = d->b_hash_data_len;  d->st_shown = d->b_hashes_shown;
    d->st_shown_count = d->hashes_shown_count;
    d->st_mask = d->compact_mask;    d->st_count = d->hash_data_count;
    d->st_overflow = d->overflow_count;
    d->st_on = 1;
    d->b_compact_fp = create_min_buf(d->ctx, d->queue, CL_MEM_READ_ONLY,
                                     csize * sizeof(uint32_t), cfp, &err);
    if (err == CL_SUCCESS)
        d->b_compact_idx = create_min_buf(d->ctx, d->queue, CL_MEM_READ_ONLY,
                                          csize * sizeof(uint32_t), cidx, &err);
    if (err == CL_SUCCESS)
        d->b_hash_data = create_min_buf(d->ctx, d->queue, CL_MEM_READ_ONLY,
                                        hbuf_size, hbuf, &err);
    if (err == CL_SUCCESS)
        d->b_hash_data_off = create_min_buf(d->ctx, d->queue, CL_MEM_READ_ONLY,
                                            count * sizeof(uint64_t), off64, &err);
    if (err == CL_SUCCESS)
        d->b_hash_data_len = create_min_buf(d->ctx, d->queue, CL_MEM_READ_ONLY,
                                            count * sizeof(uint16_t), hlen, &err);
    if (err != CL_SUCCESS)
        GPU_FATAL("self-test begin: GPU[%d] private table upload failed (err=%d)",
                  dev_idx, err);
    d->b_hashes_shown = NULL;
    d->hashes_shown_count = 0;
    d->compact_mask = cmask;
    d->hash_data_count = (uint32_t)count;
    d->overflow_count = 0;
    /* Swap the BF prefilter too: save the real bitmap and build one for the
     * private table, so the standalone kernel's bit-test matches what it probes.
     * (NULL out b_bf_prefilter first so the builder's release doesn't free the
     * saved real buffer.) Without this the self-test probes 7 digests against
     * the main-list bitmap and ~6 of 7 are wrongly skipped. */
    d->st_bf_prefilter = d->b_bf_prefilter;
    d->st_bf_pf_mask   = d->bf_pf_mask;
    d->b_bf_prefilter  = NULL;
    /* The private self-test table is tiny (<= 256 entries), so its bloom always
     * fits; pass a generous budget and let the cache cap size it. */
    gpu_opencl_build_bf_prefilter(d, hbuf, hoff, count, hlen, (size_t)-1);
}

void gpu_opencl_selftest_end(int dev_idx)
{
    if (dev_idx < 0 || dev_idx >= num_gpu_devs || !gpu_devs[dev_idx].st_on)
        GPU_FATAL("self-test end: GPU[%d] holds no private table", dev_idx);
    struct gpu_device *d = &gpu_devs[dev_idx];
    cl_int e = clFinish(d->queue);
    if (e != CL_SUCCESS)
        GPU_FATAL("self-test end: GPU[%d] clFinish err=%d", dev_idx, e);
    clReleaseMemObject(d->b_compact_fp);
    clReleaseMemObject(d->b_compact_idx);
    clReleaseMemObject(d->b_hash_data);
    clReleaseMemObject(d->b_hash_data_off);
    clReleaseMemObject(d->b_hash_data_len);
    if (d->b_hashes_shown) clReleaseMemObject(d->b_hashes_shown);
    d->b_compact_fp = d->st_fp;      d->b_compact_idx = d->st_idx;
    d->b_hash_data = d->st_data;     d->b_hash_data_off = d->st_off;
    d->b_hash_data_len = d->st_len;  d->b_hashes_shown = d->st_shown;
    d->hashes_shown_count = d->st_shown_count;
    d->compact_mask = d->st_mask;    d->hash_data_count = d->st_count;
    d->overflow_count = d->st_overflow;
    /* Restore the real BF prefilter bitmap; release the private one. */
    if (d->b_bf_prefilter) clReleaseMemObject(d->b_bf_prefilter);
    d->b_bf_prefilter = d->st_bf_prefilter;
    d->bf_pf_mask     = d->st_bf_pf_mask;
    d->st_bf_prefilter = NULL;
    d->st_on = 0;
}

int gpu_opencl_set_salts(int dev_idx,
    const char *salts, const uint32_t *salt_offsets,
    const uint16_t *salt_lens, int num_salts)
{
    if (!ocl_ready || dev_idx < 0 || dev_idx >= num_gpu_devs || num_salts <= 0) return -1;
    struct gpu_device *d = &gpu_devs[dev_idx];
    cl_int err;
    size_t salts_size = salt_offsets[num_salts - 1] + salt_lens[num_salts - 1];

    if (salts_size > d->salt_data_cap) {
        if (d->b_salt_data) clReleaseMemObject(d->b_salt_data);
        d->b_salt_data = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY, salts_size + 4096, NULL, &err);
        d->salt_data_cap = salts_size + 4096;
    }
    /* Reuse existing offset/length buffers if salt count hasn't grown —
     * repeated clReleaseMemObject/clCreateBuffer leaks NVIDIA driver state */
    size_t need_off = (size_t)num_salts * sizeof(uint32_t);
    size_t need_len = (size_t)num_salts * sizeof(uint16_t);
    if (need_off > d->salt_off_cap) {
        if (d->b_salt_off) clReleaseMemObject(d->b_salt_off);
        if (d->b_salt_len) clReleaseMemObject(d->b_salt_len);
        d->b_salt_off = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY, need_off, NULL, &err);
        d->b_salt_len = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY, need_len, NULL, &err);
        d->salt_off_cap = need_off;
    }

    {
        cl_int _e;
        _e = clEnqueueWriteBuffer(d->queue, d->b_salt_data, CL_TRUE, 0, salts_size, salts, 0, NULL, NULL);
        if (_e != CL_SUCCESS) GPU_FATAL("set_salts write b_salt_data dev=%d bytes=%zu nsalts=%d err=%d", dev_idx, salts_size, num_salts, _e);
        _e = clEnqueueWriteBuffer(d->queue, d->b_salt_off, CL_TRUE, 0, num_salts * sizeof(uint32_t), salt_offsets, 0, NULL, NULL);
        if (_e != CL_SUCCESS) GPU_FATAL("set_salts write b_salt_off dev=%d bytes=%zu nsalts=%d err=%d", dev_idx, (size_t)num_salts * sizeof(uint32_t), num_salts, _e);
        _e = clEnqueueWriteBuffer(d->queue, d->b_salt_len, CL_TRUE, 0, num_salts * sizeof(uint16_t), salt_lens, 0, NULL, NULL);
        if (_e != CL_SUCCESS) GPU_FATAL("set_salts write b_salt_len dev=%d bytes=%zu nsalts=%d err=%d", dev_idx, (size_t)num_salts * sizeof(uint16_t), num_salts, _e);
        _e = clFinish(d->queue);
        if (_e != CL_SUCCESS) GPU_FATAL("set_salts clFinish dev=%d nsalts=%d err=%d", dev_idx, num_salts, _e);
    }
    d->salts_count = num_salts;
    return 0;
}

int gpu_opencl_set_overflow(int dev_idx,
    const uint64_t *keys, const unsigned char *hashes,
    const uint32_t *offsets, const uint16_t *lengths, int count)
{
    if (!ocl_ready || dev_idx < 0 || dev_idx >= num_gpu_devs) return -1;
    struct gpu_device *d = &gpu_devs[dev_idx];
    cl_int err;

    /* count == 0: release any prior real buffers and bind MIN_BUFFER_BYTES
     * zero placeholders. NVIDIA Windows rejects sub-floor cl_mems against
     * `__global ulong *` etc. at NDRange time with CL_INVALID_KERNEL_ARGS;
     * the floor allocation matches the kernel signature breadth and is
     * never read because the kernel guards `overflow_count > 0`. The
     * floor (rev 1.89) tracks MIN_BUFFER_BYTES so this stays consistent
     * with the create_min_buf path and the static init in
     * gpu_opencl_init_device — see comment block there. */
    if (count <= 0) {
        uint8_t *_ovfl_placeholder_zero = (uint8_t *)calloc(1, MIN_BUFFER_BYTES);
        if (!_ovfl_placeholder_zero) {
            fprintf(stderr,
                "OpenCL GPU[%d]: overflow placeholder calloc(%d) failed\n",
                dev_idx, MIN_BUFFER_BYTES);
            return -1;
        }
        if (d->b_overflow_keys)    clReleaseMemObject(d->b_overflow_keys);
        if (d->b_overflow_hashes)  clReleaseMemObject(d->b_overflow_hashes);
        if (d->b_overflow_offsets) clReleaseMemObject(d->b_overflow_offsets);
        if (d->b_overflow_lengths) clReleaseMemObject(d->b_overflow_lengths);
        d->b_overflow_keys = clCreateBuffer(d->ctx,
            CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, MIN_BUFFER_BYTES,
            _ovfl_placeholder_zero, &err);
        d->b_overflow_hashes = clCreateBuffer(d->ctx,
            CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, MIN_BUFFER_BYTES,
            _ovfl_placeholder_zero, &err);
        d->b_overflow_offsets = clCreateBuffer(d->ctx,
            CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, MIN_BUFFER_BYTES,
            _ovfl_placeholder_zero, &err);
        d->b_overflow_lengths = clCreateBuffer(d->ctx,
            CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, MIN_BUFFER_BYTES,
            _ovfl_placeholder_zero, &err);
        free(_ovfl_placeholder_zero);
        d->overflow_count = 0;
        GPU_DEBUG_FPRINTF(stderr,
            "OpenCL GPU[%d]: overflow set to %dB zero-fill placeholder (count=0)\n",
            dev_idx, MIN_BUFFER_BYTES);
        return 0;
    }

    /* B5 sub-batch 7 (2026-05-05): the caller (gpujob_opencl.c:load_overflow)
     * zero-pads sub-128-bit overflow entries to 16 bytes so the GPU
     * 4xuint32 probe doesn't spill into the next entry. lengths[] keeps
     * the real digest length for CPU memcmp paths; for buffer sizing we
     * must use max(real_len, 16) so the upload covers the padded tail
     * of the LAST entry. Larger algorithms (>=16 bytes) are unaffected. */
    size_t last_pad_len = lengths[count - 1] < 16 ? 16 : lengths[count - 1];
    size_t total = offsets[count - 1] + last_pad_len;

    /* Phase G: time the overflow upload. */
    struct timespec _ov_t0, _ov_t1;
    clock_gettime(CLOCK_MONOTONIC, &_ov_t0);
    size_t _ov_total_bytes = count * sizeof(uint64_t)
                           + total
                           + count * sizeof(uint32_t)
                           + count * sizeof(uint16_t);
    GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: overflow upload START (%d entries, %.2f KB)\n",
              dev_idx, count, _ov_total_bytes / 1024.0);

    clReleaseMemObject(d->b_overflow_keys);
    clReleaseMemObject(d->b_overflow_hashes);
    clReleaseMemObject(d->b_overflow_offsets);
    clReleaseMemObject(d->b_overflow_lengths);

    d->b_overflow_keys = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                        count * sizeof(uint64_t), (void*)keys, &err);
    d->b_overflow_hashes = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                          total, (void*)hashes, &err);
    d->b_overflow_offsets = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                           count * sizeof(uint32_t), (void*)offsets, &err);
    d->b_overflow_lengths = clCreateBuffer(d->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                            count * sizeof(uint16_t), (void*)lengths, &err);
    d->overflow_count = count;
    clock_gettime(CLOCK_MONOTONIC, &_ov_t1);
    {
        double _ov_ms = (_ov_t1.tv_sec - _ov_t0.tv_sec) * 1e3
                      + (_ov_t1.tv_nsec - _ov_t0.tv_nsec) / 1e6;
        GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: overflow upload DONE in %.2fs\n",
                  dev_idx, _ov_ms / 1e3);
    }
    /* Read-back probes: first 64 bytes of each overflow buffer (and tail if large). */
    {
        size_t k_bytes = (size_t)count * sizeof(uint64_t);
        size_t k_head = k_bytes < 64 ? k_bytes : 64;
        gpu_readback_probe(dev_idx, d->queue, d->b_overflow_keys, 0, k_head,
                           keys, "set_overflow", "b_overflow_keys[head]");
        if (k_bytes > 128) {
            size_t off = k_bytes - 64;
            gpu_readback_probe(dev_idx, d->queue, d->b_overflow_keys, off, 64,
                               (const unsigned char *)keys + off, "set_overflow", "b_overflow_keys[tail]");
        }
        size_t h_head = total < 64 ? total : 64;
        gpu_readback_probe(dev_idx, d->queue, d->b_overflow_hashes, 0, h_head,
                           hashes, "set_overflow", "b_overflow_hashes[head]");
        if (total > 128) {
            size_t off = total - 64;
            gpu_readback_probe(dev_idx, d->queue, d->b_overflow_hashes, off, 64,
                               hashes + off, "set_overflow", "b_overflow_hashes[tail]");
        }
        size_t o_bytes = (size_t)count * sizeof(uint32_t);
        size_t o_head = o_bytes < 64 ? o_bytes : 64;
        gpu_readback_probe(dev_idx, d->queue, d->b_overflow_offsets, 0, o_head,
                           offsets, "set_overflow", "b_overflow_offsets[head]");
        size_t l_bytes = (size_t)count * sizeof(uint16_t);
        size_t l_head = l_bytes < 64 ? l_bytes : 64;
        gpu_readback_probe(dev_idx, d->queue, d->b_overflow_lengths, 0, l_head,
                           lengths, "set_overflow", "b_overflow_lengths[head]");
    }
    GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: %d overflow entries loaded\n", dev_idx, count);
    return 0;
}

void gpu_opencl_set_max_iter(int dev_idx, int max_iter) {
    if (dev_idx >= 0 && dev_idx < num_gpu_devs)
        gpu_devs[dev_idx].max_iter = (max_iter < 1) ? 1 : max_iter;
}
/* BF Phase 3b Tranche C (2026-05-10): gpu_opencl_set_mask_resume,
 * gpu_opencl_set_salt_resume, gpu_opencl_has_resume, and
 * gpu_opencl_last_mask_start removed. These helpers were referenced only
 * from the deleted slab dispatcher arm (gpu_opencl_dispatch_batch, retired
 * at gpu/gpu_opencl.c rev 1.164 / gpu/gpu_opencl.h rev 1.26 in Tranche B);
 * post-Tranche-B audit confirmed zero remaining callers in any live source
 * (only legacy mirrors under gpu/205/ and gpu/209/ reference them, and
 * those are snapshot directories not part of the iMac build). Mask/salt
 * resume state still lives on gpu_devs[] but is no longer exposed via
 * setter API; if a future feature needs it, expose a fresh API rather
 * than reviving these stubs. */
void gpu_opencl_set_op(int dev_idx, int op) {
    if (dev_idx >= 0 && dev_idx < num_gpu_devs)
        gpu_devs[dev_idx].gpu_op = op;
}
int gpu_opencl_get_op(int dev_idx) {
    if (dev_idx >= 0 && dev_idx < num_gpu_devs)
        return gpu_devs[dev_idx].gpu_op;
    return -1;
}

/* Mask mode state — accessed by gpujob for hit reconstruction.
 * gpu_mask_desc layout: [sizes[n_total], tables[n_total][256]]
 * sizes[i] = character count for position i
 * tables[i] = 256-byte character table for position i
 * Kernel indexes: ch = mask_desc[n_total + i*256 + (idx % mask_desc[i])] */
#ifndef MAX_MASK_POS
#define MAX_MASK_POS 32
#endif
/* MAX_MASK_POS is per side and both sides are packed here, hence the 2x
 * (the template accepts MASK_POS_CAP = 32 per side below). */
uint8_t gpu_mask_desc[2 * MAX_MASK_POS + 2 * MAX_MASK_POS * 256];
uint8_t gpu_mask_sizes[2 * MAX_MASK_POS];  /* for hit reconstruction */
int gpu_mask_n_prepend = 0;
int gpu_mask_n_append = 0;
uint64_t gpu_mask_total = 0;

int gpu_opencl_set_mask(const uint8_t *sizes, const uint8_t tables[][256],
                        int npre, int napp) {
    int ntotal = npre + napp;
    gpu_mask_n_prepend = npre;
    gpu_mask_n_append = napp;
    /* Pack: sizes first, then tables */
    memcpy(gpu_mask_desc, sizes, ntotal);
    memcpy(gpu_mask_sizes, sizes, ntotal);
    for (int i = 0; i < ntotal; i++)
        memcpy(gpu_mask_desc + ntotal + i * 256, tables[i], 256);
    gpu_mask_total = 1;
    for (int i = 0; i < ntotal; i++)
        gpu_mask_total *= gpu_mask_wire_size(sizes[i]);   /* 0 means 256 */
    /* Memo B Phase B7.1-B7.5/B7.8: upload the multi-position prepend+
     * append charsets and per-position sizes to the template path's
     * two dedicated buffers. The B7.5-eligible configuration is
     * (n_prepend in [0, MASK_POS_CAP], n_append in [0, MASK_POS_CAP],
     * n_prepend + n_append >= 1); for out-of-scope configurations we
     * still allocate sentinel buffers (so kernel args bind to valid
     * memory; the kernel's (n_prepend>=1 || n_append>=1) gate prevents
     * any actual read of sentinel bytes).
     *
     * mask_charsets buffer: MASK_TOTAL_CAP × 256 = 8192 bytes (B7.8;
     * pre-B7.8 was 4096 bytes at MASK_POS_CAP=8). Layout follows the
     * SLAB-PATH CONVENTION (gpu_kernels.cl md5_mask_batch /
     * gpu_mask_desc): rows [0..n_prepend) are prepend rows; rows
     * [n_prepend..n_prepend+n_append) are append rows. Row i at offset
     * i*256 holds the charset for that position. Unused rows are
     * zero-filled sentinel.
     *
     * mask_sizes buffer: MASK_TOTAL_CAP × sizeof(uint) = 128 bytes
     * (B7.8; pre-B7.8 was 64 bytes). mask_sizes[i] gives the modulus
     * for position i (in the same prepend-then-append order as
     * mask_charsets). The remaining entries hold a sentinel of 1 (so
     * any stray divmod-by-mask_sizes[i] terminates safely).
     *
     * Backward-compat with B7.2: when npre==0 and napp in [1, 8], rows
     * [0..napp) are append rows — bit-identical to B7.2's packing
     * (which had no prepend section). B7.8 keeps the same row layout
     * for npre/napp <= 8, just allows larger configurations. */
    {
        enum { MASK_POS_CAP = 32, MASK_TOTAL_CAP = MASK_POS_CAP * 2 };
        uint8_t  b7_charsets[MASK_TOTAL_CAP * 256];
        uint32_t b7_sizes[MASK_TOTAL_CAP];
        memset(b7_charsets, 0, sizeof(b7_charsets));
        for (int i = 0; i < MASK_TOTAL_CAP; i++) b7_sizes[i] = 1u;
        if (npre >= 0 && napp >= 0 && (npre + napp) >= 1
            && npre <= MASK_POS_CAP && napp <= MASK_POS_CAP) {
            /* Prepend rows [0..npre), then append rows [npre..npre+napp).
             * tables[i] is the 256-byte charset for position i in the
             * caller's (slab) layout: prepend [0..npre), append
             * [npre..npre+napp). We mirror that layout into the template
             * buffer one-to-one. */
            for (int i = 0; i < npre + napp; i++) {
                memcpy(b7_charsets + i * 256, tables[i], 256);
                b7_sizes[i] = gpu_mask_wire_size(sizes[i]); /* 0 means 256 */
            }
        }
        /* A placeholder run: the pair's segment program rides the last row
         * (gpu/gpu_mask_seg.inc SEG_ROW). */
        if (gpu_seg_run)
            memcpy(b7_charsets + 63 * 256, gpu_seg_prog, 256);
        for (int i = 0; i < num_gpu_devs; i++) {
            struct gpu_device *d = &gpu_devs[i];
            if (d->device_disabled) continue;   /* its context is not usable */
            if (d->b_template_mask_charsets) clReleaseMemObject(d->b_template_mask_charsets);
            if (d->b_template_mask_sizes) clReleaseMemObject(d->b_template_mask_sizes);
            d->b_template_mask_sizes = NULL;
            cl_int err, err2 = CL_SUCCESS;
            d->b_template_mask_charsets = clCreateBuffer(d->ctx,
                CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                sizeof(b7_charsets), b7_charsets, &err);
            if (err == CL_SUCCESS && d->b_template_mask_charsets)
                d->b_template_mask_sizes = clCreateBuffer(d->ctx,
                    CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                    sizeof(b7_sizes), b7_sizes, &err2);
            if (err == CL_SUCCESS && d->b_template_mask_charsets
                && err2 == CL_SUCCESS && d->b_template_mask_sizes)
                continue;
            {
                cl_int e = (err != CL_SUCCESS) ? err : err2;
                const char *what = (err != CL_SUCCESS || !d->b_template_mask_charsets)
                                   ? "b_template_mask_charsets" : "b_template_mask_sizes";
                /* Out of device memory is the one external failure allowed
                 * to return: -1 with the mask state of a run that never
                 * uploaded one.  The brute-force caller then runs the mask
                 * on the CPU; the -n/-N caller is FATAL (no CPU route there).
                 * Anything else is a defect: FATAL. */
                if (e != CL_MEM_OBJECT_ALLOCATION_FAILURE
                    && e != CL_OUT_OF_RESOURCES && e != CL_OUT_OF_HOST_MEMORY)
                    GPU_FATAL("%s clCreateBuffer err=%d on dev %d", what, e, i);
                fprintf(stderr,
                    "OpenCL GPU[%d]: insufficient memory for the mask tables "
                    "(%s err=%d) -- not uploaded\n", i, what, e);
                for (int k = 0; k < num_gpu_devs; k++) {
                    struct gpu_device *dk = &gpu_devs[k];
                    if (dk->b_template_mask_charsets) clReleaseMemObject(dk->b_template_mask_charsets);
                    if (dk->b_template_mask_sizes) clReleaseMemObject(dk->b_template_mask_sizes);
                    dk->b_template_mask_charsets = NULL;
                    dk->b_template_mask_sizes = NULL;
                }
                /* The state a run that never called set_mask has. */
                gpu_mask_n_prepend = 0;
                gpu_mask_n_append = 0;
                gpu_mask_total = 0;
                return -1;
            }
        }
    }
    GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU: mask mode: %d prepend + %d append = %llu combinations\n",
            npre, napp, (unsigned long long)gpu_mask_total);
    return 0;
}

/* B7.9 (2026-05-07): gpu_opencl_dispatch_packed() retired. The chokepoint
 * pack at mdxfind.c:11199-11374 was removed in this same commit and was
 * the sole production caller. The 5 packed kernel sources (md5/sha1/sha256
 * /md4/sha512_packed) have been deleted from the working tree per
 * feedback_remove_retired_gpu_kernels.md; RCS history retains them.
 *
 * Workloads that previously hit this path:
 *   - 100%-GPU-eligible rules (gpu_legacy_slot_unused == 1, the dominant
 *     production case): already bypassed the chokepoint pack via
 *     gpu_skip_no_rule_pack — no net change.
 *   - Mixed CPU+GPU rules (rl.ncpu > 0): CPU-rule outputs now CPU-fallback
 *     instead of GPU-dispatching to the packed kernel. Architect-accepted
 *     ~5% perf hit per project_b76plus_mask_iter_closure.md §13 Q2 option
 *     A1 (pure-retire variant).
 *   - GPU_CAT_MASK ops without a packed_family entry (KECCAK*, SHA3_*,
 *     RMD160, RMD320, BLAKE2*, MYSQL3, STREEBOG_*, WRL, MD6256, salted
 *     variants, ...): previously silent-zero-hit when chokepoint fired
 *     (packed_family returned -1 → dispatch_packed returned NULL). Now
 *     CPU-fallbacks correctly. Net behavior IMPROVES vs the prior path.
 */

/* ========================================================================
 * Phase 0/1 GPU rule expansion engine (md5_rules_phase0)
 *
 * The kernel does (word, rule) Cartesian product on-GPU: a single
 * dispatch with global_size == n_words * n_rules expands every word
 * by every rule, hashes the result, and probes the compact table.
 * Hits arrive as (word_idx, rule_idx, 0, hash); host replays
 * applyrule(words[word_idx], rules[rule_idx]) on a hit to recover
 * the plaintext.
 *
 * Two-step dispatch:
 *   1. gpu_opencl_set_rules() — once per session. Uploads the
 *      compiled rule program (concatenated post-packrules bytecodes
 *      separated by NUL) and per-rule offsets to GPU buffers.
 *      Caller has typically run classify_rules() first and is passing
 *      only the GPU-eligible subset.
 *   2. gpu_opencl_dispatch_md5_rules() — per word batch. Same packed
 *      [len][bytes] format as the existing dispatch_packed path —
 *      the chokepoint can reuse its packing.
 *
 * The kernel + classifier together are validated at 792/792 byte-exact
 * across RTX 4070 Ti SUPER, GTX 1080, and GTX 960 in the standalone
 * harness (see gpu_rules_test.c). HashMob 100k rule-set classifier
 * coverage is 99.99%.
 * ====================================================================== */

/* ====================================================================
 * The generic dispatch template (Memo B, phases B2 through B7).
 *
 * One kernel skeleton, gpu_template.cl, instantiated per algorithm
 * against a gpu_<algo>_core.cl that supplies template_finalize and
 * friends. Every instantiation has the same signature and the same wire
 * format as the md5_rules_phase0 kernel it replaced; only the cl_kernel
 * handle differs, which is what let the fan-out land one algorithm at a
 * time. gpu_template_resolve_kernel() below maps a job op to its handle.
 *
 * The notes that follow each document one templated algorithm: which
 * core file it is built from, its state width and block size, and
 * whatever was peculiar about wiring it. They are the fan-out's record
 * and are worth reading before adding the next one.
 *
 * Each note used to be attached to a GPU_TEMPLATE_<algo> id, the operand
 * of the MDXFIND_GPU_TEMPLATE env selector. The selector is gone (see
 * gpu_template_resolve_kernel) and so are the ids; the notes stay.
 * ==================================================================== */
/* Memo B Phase B4 fan-out (2026-05-04): SHA256/SHA224/MD4 instantiations.
 * Each is resolved over the MD5 template at the dispatch_md5_rules
 * kernel-handle site on dispatch op == JOB_<algo>. The B5 chokepoint
 * widening carried real mdxfind work down this path; gpu_rules_test
 * (-a sha256/sha224/md4) remains the per-algorithm validation gate. */
/* Memo B Phase B5 sub-batch 1 (2026-05-04): first 64-bit-state algos
 * in the template family. SHA384 = 6 ulong = 12 uint32 (HASH_WORDS=12);
 * SHA512 = 8 ulong = 16 uint32 (HASH_WORDS=16). Both use 128-byte blocks
 * (vs MD5/SHA1/SHA2-256/MD4's 64-byte blocks). */
/* Memo B Phase B5 sub-batch 2 (2026-05-05): RIPEMD-160 / RIPEMD-320.
 * RIPEMD-160 is the second 5-word-state algo (after SHA1); RIPEMD-320 is
 * the first 10-word-state algo (10 × uint32 LE; needed new EMIT_HIT_10
 * family in gpu_common.cl rev 1.12). Both are LE per uint32 state (match
 * MD5 / MD4 convention; UNLIKE the SHA family which is BE). */
/* Memo B Phase B5 sub-batch 3 (2026-05-06): BLAKE2 family. BLAKE2S-256
 * (8 uint32 LE state), BLAKE2B-256 (8 uint32 LE = first 4-of-8 ulong),
 * BLAKE2B-512 (16 uint32 LE = full 8 ulong). New b2b_compress primitive
 * in gpu_common.cl rev 1.13 (b2s_compress was already there since the
 * original gpu_blake2s256unsalted slab kernel). */
/* Memo B Phase B5 sub-batch 4 (2026-05-03): SHA3 / Keccak family. Sponge
 * construction (Keccak-f[1600] permutation; rate=200-2*output_bytes). Each
 * pair (Keccak/SHA3 of same output size) shares rate + EMIT_HIT width but
 * differs in suffix byte (0x01 plain Keccak, 0x06 SHA3 NIST FIPS 202). */
/* B5 sub-batch 5a Tier 1 (2026-05-03): SHA384RAW + SHA512RAW. Reuse
 * SHA384/SHA512 compression; binary-digest iter step. */
/* B5 sub-batch 6 Tier A (2026-05-03): MD5RAW + SHA1RAW + SHA256RAW. Reuse
 * MD5/SHA1/SHA256 compression; binary-digest iter step. */
/* B5 sub-batch 6 Tier C (2026-05-03): SQL5 (MySQL 4.1+ password). Compound
 * SHA1(SHA1(p)) with UPPERCASE-hex iter feedback. Two SHA1 chains in state. */
/* B5 sub-batch 6 Tier B (2026-05-03): NTLMH (NT password hash). MD4 of
 * UTF-16LE(p); since 2026-09-15 BOTH CPU variants (iconv + zero-extend). */
/* B5 sub-batch 8 (2026-05-05): MD4UTF16 (-m e496). MD4(iconv UTF-16LE(p))
 * since 2026-09-15, with iter loop support (Maxiter > 1 feeds back hex of
 * prior digest as UTF-16LE-zero-extend input). */
/* B5 sub-batch 7 (2026-05-05): MYSQL3 (-m e456). Legacy MySQL
 * OLD_PASSWORD() hash. 64-bit output. Per-byte arithmetic accumulator
 * loop with hex-feedback iter step (16 ASCII chars from prior digest).
 * Probe via the default 4-word path (h[2..3] zero); host zero-pad of
 * HashDataBuf (mdxfind.c:36400-36412 rev 1.399+) makes the 4-uint32
 * compare byte-exact for the 8-byte digest. */
/* B5 sub-batch 6.5 (2026-05-05): WRL (-m e5). Whirlpool 512-bit hash.
 * Miyaguchi-Preneel over 64-byte BE block; iter feeds back 128
 * lowercase hex chars. Diagnostic data point for RDNA4 gfx1201
 * Streebog-deferred issue (different __constant access pattern from
 * SBOG_LPS). */
/* B5 sub-batch 5b retry (2026-05-06): Streebog-256 + Streebog-512.
 * GOST R 34.11-2012. SBOG_LPS rewritten to shift-then-mask access pattern
 * matching WRL_OP — RDNA4 gfx1201 mitigation validated by sub-6.5 WRL ship
 * (16 KB __constant size identical, only access pattern differs). */
/* B6 salt-axis (2026-05-06): first two salted variants ship together —
 * MD5SALT (hashcat -m 10, JOB_MD5SALT=31) is the double-MD5 chain
 * MD5(hex32(MD5(p)) || salt); MD5SALTPASS (hashcat -m 20, JOB_MD5SALTPASS=
 * 394) is the simple prepend MD5(salt || pass). Two distinct cache keys
 * via SALT_POSITION=APPEND_TO_HEX32 vs PREPEND in defines_str. */
/* B6.1 SHA1 fan-out (2026-05-06): SHA1SALTPASS (hashcat -m 110, JOB_-
 * SHA1SALTPASS=385) is SHA1(salt || pass). First SHA-family salted variant.
 * Distinct cache key from MD5SALTPASS via HASH_WORDS=5 + BASE_ALGO=sha1
 * tokens in defines_str. */
/* B6.2 SHA256 fan-out (2026-05-06): SHA256SALTPASS (hashcat -m 1410, JOB_-
 * SHA256SALTPASS=412) is SHA256(salt || pass). Second SHA-family salted
 * variant. Distinct cache key from SHA1SALTPASS via HASH_WORDS=8 +
 * BASE_ALGO=sha256 tokens (both axes differ); from MD5SALTPASS via
 * HASH_WORDS=8 + BASE_ALGO=sha256 (both axes differ). 36/36 pairwise
 * distinct defines_str. */
/* B6.3 SHA224 fan-out (2026-05-06): SHA224SALTPASS (hashcat -m 1310, JOB_-
 * SHA224SALTPASS) is SHA224(salt || pass). Third SHA-family salted
 * variant — sha256_block compression with 7-word truncated output.
 * Distinct cache key from SHA256SALTPASS via HASH_WORDS=7 (vs 8) — same
 * BASE_ALGO=sha256 since the compression primitive is identical. From
 * SHA1SALTPASS via HASH_WORDS=7 + BASE_ALGO=sha256 (both axes differ).
 * From MD5SALTPASS via HASH_WORDS=7 + BASE_ALGO=sha256 (both axes
 * differ). 37/37 pairwise distinct defines_str. */
/* B6.4 MD5PASSSALT fan-out (2026-05-06): MD5PASSSALT (hashcat -m 10,
 * JOB_MD5PASSSALT=373) is MD5(pass || salt). First APPEND-shape salted
 * variant — distinct cache key from MD5SALTPASS (PREPEND) via SALT_-
 * POSITION=APPEND in defines_str; same BASE_ALGO=md5 + HASH_WORDS=4.
 * 38/38 pairwise distinct defines_str. */
/* B6.5 SHA1PASSSALT fan-out (2026-05-06): SHA1PASSSALT (hashcat -m 100,
 * JOB_SHA1PASSSALT=405) is SHA1(pass || salt). First SHA-family APPEND-
 * shape salted variant — distinct cache key from SHA1SALTPASS (PREPEND)
 * via SALT_POSITION=APPEND in defines_str; same BASE_ALGO=sha1 +
 * HASH_WORDS=5 axes. From MD5PASSSALT via HASH_WORDS=5 + BASE_ALGO=sha1
 * (both axes differ). 39/39 pairwise distinct defines_str. */
/* B6.7 SHA256PASSSALT fan-out (2026-05-06): SHA256PASSSALT (hashcat -m 1410,
 * JOB_SHA256PASSSALT=413) is SHA256(pass || salt). Second SHA-family APPEND-
 * shape salted variant — distinct cache key from SHA256SALTPASS (PREPEND)
 * via SALT_POSITION=APPEND in defines_str; same BASE_ALGO=sha256 +
 * HASH_WORDS=8 axes. From SHA1PASSSALT via HASH_WORDS=8 + BASE_ALGO=sha256
 * (both axes differ). 40/40 pairwise distinct defines_str. (Enum value 43
 * skips 40-42 — reserved for future fan-outs; the enum is a host-side cache
 * key and gaps are harmless.) */
/* B6.9 SHA512 fan-out (2026-05-06): SHA512SALTPASS (hashcat -m 1710,
 * JOB_SHA512SALTPASS=388) is SHA512(salt || pass). FIRST 64-bit-state
 * salted variant on the codegen path — sha512_block compression with
 * 8 × ulong state, 128-byte block, 128-bit length field. Distinct
 * cache key via HASH_BLOCK_BYTES=128 (unique among salted templates;
 * all others use 64-byte blocks) + HASH_WORDS=16 + BASE_ALGO=sha512.
 * 44/44 pairwise distinct defines_str. R2 risk on gfx1201 — unsalted
 * SHA-512 reading was 42,520 B priv_mem; HARD GATE 43,024 B (3080
 * spill-region ceiling). Salted finalize delta expected ~0-50 B. */
/* B6.10 SHA512PASSSALT fan-out (2026-05-06): SHA512PASSSALT (hashcat
 * -m 1720, JOB_SHA512PASSSALT=386) is SHA512(pass || salt). FINAL B6
 * ladder step. APPEND-shape sibling of SHA512SALTPASS (B6.9) — same
 * SHA-512 family compression + 8 × ulong state + 128-byte block +
 * 128-bit length field; only the salt POSITION at template_finalize
 * differs. Cache disambiguated from SHA512SALTPASS via SALT_POSITION=
 * APPEND (vs PREPEND); same BASE_ALGO=sha512 + HASH_WORDS=16 +
 * HASH_BLOCK_BYTES=128 axes. 45/45 pairwise distinct defines_str. */
/* Family E HMAC-SHA384 carrier (2026-05-08): SHA384SALTPASS-shaped carrier
 * for HMAC-SHA384 (e543) + HMAC-SHA384_KPASS (e796). No JOB_SHA384SALTPASS
 * algorithm in mdxfind; this enum value exists ONLY for cache-key
 * disambiguation in the gpu_kernel_cache layer. Distinct from
 * SHA512SALTPASS (44) and SHA512PASSSALT (45) via HASH_WORDS=12 (vs 16);
 * same BASE_ALGO=sha512 + HASH_BLOCK_BYTES=128. 46/46 pairwise distinct
 * defines_str. */
/* B6.11 SHA1DRU fan-out (2026-05-06): SHA1DRU (Drupal SHA1, hashcat -m 7900,
 * JOB_SHA1DRU=404). FIRST 1M-iteration algorithm on the unified template
 * path. Algorithm: SHA1(pass) followed by 1,000,000 iterations of
 * SHA1(hex_lc(state) || pass); ONE probe at the final state.
 *
 * Design: 1M loop INSIDE template_finalize, max_iter=1 host-forced so the
 * kernel's outer iter loop runs exactly once and template_iterate is a
 * stub. This matches CPU semantics exactly (mdxfind.c:14261-14285 has ONE
 * checkhash() call after the for-loop) and avoids 1M wasted compact-table
 * probes that would result if we put the loop in template_iterate with
 * max_iter=1000000.
 *
 * Cache key: HASH_WORDS=5,HASH_BLOCK_BYTES=64,BASE_ALGO=sha1,ITER_COUNT=1000000.
 * Distinct from SHA1 / SHA1RAW / SQL5 by the ITER_COUNT token AND by source
 * text (the iter body lives in template_finalize). 46/46 pairwise distinct
 * defines_str. */
/* B7.7b MD6256 fan-out (2026-05-07): MD6256 (hashcat -m 17800,
 * JOB_MD6256=29). Final M5 closure from B9 gate-fail. MD6-256 single-block
 * leaf compression — algorithmically-largest single-compression unsalted
 * algo (89-ulong N input + 1753-ulong A working array = 14 KB stack,
 * 104 rounds × 16 steps per compression). Per-iter probe like SQL5
 * (vs. SHA1DRU's max_iter=1 internal loop). Cache key: HASH_WORDS=8,
 * HASH_BLOCK_BYTES=64,BASE_ALGO=md6. Distinct from every prior template
 * core via BASE_ALGO=md6 (no other md6 algo on the template path) +
 * HASH_WORDS=8 (matches Streebog256/SHA256 family but BASE_ALGO axis
 * disambiguates). 47/47 pairwise distinct defines_str. KNOWN ACCEPTED
 * RISK: gfx1201 priv_mem may bust 43,024 B HARD GATE due to the 14 KB
 * A[1753] stack on top of RULE_BUF_MAX. Compile-only ship per user
 * 2026-05-07 OPTION A; integrated post-B7.9 validation will reveal
 * gfx1201 status. */
/* Family G HMAC-RIPEMD-160 carrier (2026-05-08): RIPEMD160SALTPASS-shaped
 * carrier for HMAC-RMD160 (e211) + HMAC-RMD160_KPASS (e798). No
 * JOB_RIPEMD160SALTPASS algorithm in mdxfind; this enum value exists ONLY
 * for cache-key disambiguation in the gpu_kernel_cache layer. Distinct
 * from SHA1SALTPASS (35) via BASE_ALGO=ripemd160 (vs sha1) — same
 * HASH_WORDS=5 + HASH_BLOCK_BYTES=64 axes; the BASE_ALGO axis is the
 * load-bearing differentiator (ripemd160_block has different compression
 * rounds + 2-arg call signature vs sha1_block's BE compression).
 * 48/48 pairwise distinct defines_str. */
/* Family H HMAC-RIPEMD-320 carrier (2026-05-08): RIPEMD320SALTPASS-shaped
 * carrier for HMAC-RMD320 (e213) + HMAC-RMD320_KPASS (e799). No
 * JOB_RIPEMD320SALTPASS algorithm in mdxfind; this enum value exists ONLY
 * for cache-key disambiguation in the gpu_kernel_cache layer. Distinct
 * from RIPEMD160SALTPASS (48) via HASH_WORDS=10 (vs 5) + BASE_ALGO=rmd320
 * (vs rmd160) — both axes load-bearing (rmd320_block has distinct round
 * bodies + line/line' cross-mix accumulation; HASH_WORDS=10 vs 5 also
 * affects EMIT_HIT_<N> + iter-loop block geometry). 49/49 pairwise
 * distinct defines_str. */
/* Family I HMAC-BLAKE2S carrier (2026-05-08): hand-written Path A sibling
 * for HMAC-BLAKE2S (e828) with single algo_mode (5). HASH_WORDS=8,
 * HASH_BLOCK_BYTES=64, BASE_ALGO=blake2s, HAS_SALT=1, HMAC_KPASS=1. Cache
 * key disambiguated from every prior salted/unsalted template via the
 * BASE_ALGO=blake2s + HAS_SALT=1 + HMAC_KPASS=1 triple — pairwise distinct
 * across the 49 prior templates. */
/* Family J HMAC-STREEBOG-256 carrier (2026-05-08): hand-written Path A
 * sibling of gpu_streebog256_core.cl for HMAC-STREEBOG256_KSALT (e838) +
 * HMAC-STREEBOG256_KPASS (e837) with two algo_modes (5/6). HASH_WORDS=8,
 * HASH_BLOCK_BYTES=64, BASE_ALGO=streebog256, HAS_SALT=1, HMAC_KSALTPASS=1.
 * Cache key disambiguated from gpu_streebog256_core_str (unsalted) via the
 * HAS_SALT=1 + HMAC_KSALTPASS=1 axes (absent in unsalted defines_str), and
 * from every other salted/unsalted template via BASE_ALGO=streebog256
 * (unique). 50/50 pairwise distinct defines_str. */
/* Family K HMAC-STREEBOG-512 carrier (2026-05-08): hand-written Path A
 * sibling of gpu_streebog512_core.cl for HMAC-STREEBOG512_KSALT (e840) +
 * HMAC-STREEBOG512_KPASS (e839) with two algo_modes (5/6). HASH_WORDS=16,
 * HASH_BLOCK_BYTES=64, BASE_ALGO=streebog512, HAS_SALT=1, HMAC_KSALTPASS=1.
 * Cache key disambiguated from gpu_streebog512_core_str (unsalted) via the
 * HAS_SALT=1 + HMAC_KSALTPASS=1 axes (absent in unsalted defines_str), and
 * from every other salted/unsalted template via BASE_ALGO=streebog512
 * (unique). 51/51 pairwise distinct defines_str. Final HMAC family
 * shipped in the ladder (HMAC LADDER COMPLETE: 19/21 algos; Family D
 * HMAC-SHA256 deferred per project_family_d_deferred.md). */
/* PHPBB3 carrier (2026-05-08): hand-written Path A salted-template
 * kernel for JOB_PHPBB3 (e455). Single algo_mode; iterated MD5 chain
 * INSIDE template_finalize (mirrors SHA1DRU pattern at max_iter=1
 * forced host-side). HASH_WORDS=4, HASH_BLOCK_BYTES=64, BASE_ALGO=
 * phpbb3, HAS_SALT=1. Cache key disambiguated from MD5SALT family
 * (HASH_WORDS=4 + HAS_SALT=1 + BASE_ALGO=md5) via the unique
 * BASE_ALGO=phpbb3 axis. 52/52 pairwise distinct defines_str.
 * Templated count delta: 55 -> 56. First iterated-crypt with salt-
 * carried iter count on the unified template path. */
/* MD5CRYPT carrier (2026-05-08): hand-written Path A salted-template
 * kernel for JOB_MD5CRYPT (e511). Single algo_mode; iterated MD5 chain
 * (1000 fixed iters per BSD $1$ md5crypt) INSIDE template_finalize
 * (mirrors PHPBB3 / SHA1DRU pattern at max_iter=1 forced host-side).
 * HASH_WORDS=4, HASH_BLOCK_BYTES=64, BASE_ALGO=md5crypt, HAS_SALT=1.
 * Cache key disambiguated from MD5SALT family (HASH_WORDS=4 + HAS_SALT=1
 * + BASE_ALGO=md5) via the unique BASE_ALGO=md5crypt axis, and from
 * PHPBB3 (BASE_ALGO=phpbb3) via the same axis. 53/53 pairwise distinct
 * defines_str. Templated count delta: 56 -> 57. Phase 1 of the Unix-
 * crypt ladder (MD5CRYPT -> SHA256CRYPT -> SHA512CRYPT ->
 * SHA512CRYPTMD5). */
/* SHA256CRYPT carrier (2026-05-08): hand-written Path A salted-template
 * kernel for JOB_SHA256CRYPT (e512). Single algo_mode; SHA-256 crypt
 * chain (5 steps + variable-rounds main loop, default 5000 iters,
 * configurable via "rounds=N$" salt prefix) INSIDE template_finalize
 * (mirrors PHPBB3 / SHA1DRU / MD5CRYPT pattern at max_iter=1 forced
 * host-side). HASH_WORDS=8, HASH_BLOCK_BYTES=64, BASE_ALGO=sha256crypt,
 * HAS_SALT=1. Cache key disambiguated from every prior salted template
 * via the unique BASE_ALGO=sha256crypt axis (no other template uses
 * this token at HASH_WORDS=8). Templated count delta: 57 -> 58. Phase
 * 2 of the Unix-crypt ladder. Shares the gpu_shacrypt_core.cl source
 * with Phase 3 (SHA512CRYPT at HASH_WORDS=16) + Phase 4 (SHA512CRYPTMD5
 * at HASH_WORDS=16, algo_mode=1 for the MD5-preprocess). */
/* SHA512CRYPT carrier (2026-05-08): hand-written Path A salted-template
 * kernel for JOB_SHA512CRYPT (e513). Single algo_mode; SHA-512 crypt
 * chain (5 steps + variable-rounds main loop, default 5000 iters,
 * configurable via "rounds=N$" salt prefix) INSIDE template_finalize
 * (mirrors PHPBB3 / SHA1DRU / MD5CRYPT / SHA256CRYPT pattern at max_-
 * iter=1 forced host-side). HASH_WORDS=16, HASH_BLOCK_BYTES=128,
 * BASE_ALGO=sha512crypt, HAS_SALT=1. Cache key disambiguated from
 * SHA512SALTPASS (BASE_ALGO=sha512 at the same other axes) and from
 * Phase 2 SHA256CRYPT (HASH_WORDS=8) via the unique BASE_ALGO=
 * sha512crypt axis. Templated count delta: 58 -> 59. Phase 3 of the
 * Unix-crypt ladder. Shares the gpu_shacrypt_core.cl source with
 * Phase 2 (SHA256CRYPT at HASH_WORDS=8) + Phase 4 (SHA512CRYPTMD5 at
 * HASH_WORDS=16, algo_mode=1 for the MD5-preprocess). SHA512CRYPTMD5
 * REMAINS on the slab path for now; Phase 4 will move it. */
/* DESCRYPT carrier (2026-05-08, Unix-crypt Phase 5): hand-written Path A
 * salted-template kernel for JOB_DESCRYPT (e500). Single algo_mode (7);
 * bespoke kernel that will NOT share with BCRYPT. 25-iter DES Feistel
 * chain (FIXED iteration count per Unix DES crypt(3) "old-style") INSIDE
 * template_finalize (mirrors PHPBB3 / MD5CRYPT / SHA256CRYPT / SHA512CRYPT
 * pattern at max_iter=1 forced host-side). HASH_WORDS=4 (state = pre-FP
 * (l, r) in h[0..1], h[2..3] zero-pad to match the host compact-table
 * layout 4 il + 4 ir + 8 zero pad), HASH_BLOCK_BYTES=64, BASE_ALGO=
 * descrypt, HAS_SALT=1. Cache key disambiguated from MD5SALT family
 * (HASH_WORDS=4 + HAS_SALT=1 + BASE_ALGO=md5) via BASE_ALGO=descrypt
 * axis, from PHPBB3 (BASE_ALGO=phpbb3) via the same axis, and from
 * MD5CRYPT (BASE_ALGO=md5crypt) via the same axis. Templated count
 * delta: 59 -> 60 (counting Phase 4 SHA512CRYPTMD5 reusing slot 56,
 * slot 57 is the next free integer; final templated count after Phase 5
 * = 60 algos on the unified template path). Phase 5 of the Unix-crypt
 * ladder (FINAL phase; Unix-crypt slab path fully retired across all 5
 * Unix-crypt ops: MD5CRYPT, SHA256CRYPT, SHA512CRYPT, SHA512CRYPTMD5,
 * DESCRYPT). */
/* BCRYPT carrier (2026-05-08, Unix-crypt Phase 6): hand-written Path A
 * salted-template kernel for JOB_BCRYPT (e450). Single algo_mode (8);
 * bespoke kernel that will NOT share with DESCRYPT or any other algo;
 * reserves algo_mode 8-15 for future BCRYPT family variants. 2^cost
 * Eksblowfish chain (cost parsed per-salt-string at kernel entry; SIMT
 * divergence accepted - slab pattern) INSIDE template_finalize (mirrors
 * PHPBB3 / MD5CRYPT / SHA256CRYPT / SHA512CRYPT / DESCRYPT pattern at
 * max_iter=1 forced host-side). HASH_WORDS=6 (24-byte output as 6 LE
 * uint32 in h[0..5]; first 4 LE words = 16 bytes probed against compact
 * table). HASH_BLOCK_BYTES=64. BASE_ALGO=bcrypt. HAS_SALT=1. SALT_-
 * POSITION=PREPEND. The salt buffer carries the FULL 28- or 29-byte
 * "$2[abkxy]$NN$<base64>" string; per-string parsing (cost decode,
 * variant prefix recognition, base64 decode) happens INSIDE the kernel.
 * Cache key disambiguated from every prior salted template at HASH_-
 * WORDS=6 via BASE_ALGO=bcrypt axis (no other algo uses HASH_WORDS=6 +
 * HAS_SALT=1). Workgroup-shared __local Eksblowfish S-boxes via
 * GPU_TEMPLATE_HAS_LOCAL_BUFFER=1 + GPU_TEMPLATE_LOCAL_BUFFER_PER_LANE=
 * 1024 (4 KB per lane) + BCRYPT_WG_SIZE=8 lanes (= 32 KB per WG, fits
 * Pascal 48 KB / RDNA 64 KB / Mali-T860 32 KB exactly). The dispatch
 * site at gpu_opencl.c:11724 sets `local = BCRYPT_WG_SIZE` when the
 * resolved kernel is kern_template_phase0_bcrypt to honor the kernel's
 * reqd_work_group_size attribute. Templated count delta: 60 -> 61.
 * Phase 6 of the slab-retirement ladder (final major slab kernel; only
 * HMAC-MD5 probe-anchor kernels remain in FAM_MD5SALT post-this
 * retirement). Compound siblings BCRYPTMD5 (e451) / BCRYPTSHA1 (e452) /
 * BCRYPTSHA512 (e967) remain CPU-only via gpu_op_category default
 * fall-through; only JOB_BCRYPT singleton uses this kernel. */

/* There is no template selector.  Every op below resolves to its template
 * kernel unconditionally, which is what production has always done.
 *
 * This is where gpu_template_enabled() used to live: 534 lines that read
 * MDXFIND_GPU_TEMPLATE and mapped it onto the GPU_TEMPLATE_* ids.  Leaving
 * it unset selected the production path, so the variable could not improve
 * a run -- it could only break one: setting it to an algorithm other than
 * the dispatched op made the resolver return NULL, and the caller then ran
 * the legacy MD5 kernel against non-MD5 work and emitted wrong digests.
 * The id space had rotted too -- SHA384SALTPASS and SHA1DRU were both 46,
 * so those two were indistinguishable, and 40-42 were unassigned.
 * Removed 2026-09-16; mdxfind takes no environment input but MDXFIND_CACHE. */

/* ----------------------------------------------------------------------
 * Source list for EVERY template instantiation, in one place.
 *
 * Order is load-bearing.  gpu_common.cl defines OCLParams and the address-
 * space macros; gpu_md5_rules.cl defines apply_rule(), which the UTF-32
 * walker still calls for BYTE-ONLY rules; gpu_u32_walker.cl then defines
 * apply_rule32(), u32_run_pair() and GPU_U32_WALKER_PRESENT, which is what
 * flips gpu_template.cl to its UTF-32 arm; the per-algorithm core supplies
 * template_init/template_finalize; gpu_template.cl is the kernel itself.
 *
 * The walker is appended ONLY when `-8` is active, for two reasons:
 *   - ~30 KB of constant tables and a second walker cost compile time and
 *     24 KB of per-lane private memory that a byte-mode run has no use for;
 *   - the source list is part of the kernel-cache key, so a byte-mode run
 *     keeps hitting the cache entries it already has.  Compiling the bigger
 *     program unconditionally would invalidate every cached template binary
 *     in the fleet on the first run of this build, 57 programs per device.
 *
 * `-8` is fixed at start-up, so a process never needs both shapes of a given
 * program and one cl_program slot per algorithm remains sufficient.  Callers
 * pass a `const char *sources[5]` and use the returned count.
 * ---------------------------------------------------------------------- */
/* A one-line source, prepended so its #define is visible to gpu_common.cl.
 * Cheaper and less error-prone than threading -DGPU_COMMON_LEAN through 57
 * per-algorithm compile helpers' option strings, and it lands in the
 * kernel-cache key automatically because the key covers the source list. */
static const char *gpu_common_lean_str =
    "/* prepended by gpu_template_sources() / gpu_opencl_kernelb_build_prog() */\n"
    "#define GPU_COMMON_LEAN 1\n";

static cl_uint gpu_template_sources(const char **sources, const char *core_str)
{
    cl_uint n = 0;
    /* Drop the TIGER / SNEFRU / GOST constant tables (28,672 bytes) that no
     * template core references.  Without this the STREEBOG family is 544 bytes
     * under NVIDIA's 64 KB constant bank in byte mode and 4,104 bytes OVER it
     * once the UTF-32 walker's tables join the program -- ptxas refuses the
     * build and six hash types stop working under `-8`.  See the gate comment
     * in gpu_common.cl. */
    sources[n++] = gpu_common_lean_str;
    sources[n++] = gpu_common_str;
    sources[n++] = gpu_md5_rules_str;
    if (gpu_u32_active()) sources[n++] = gpu_u32_walker_str;
    sources[n++] = core_str;
    sources[n++] = gpu_template_str;
    return n;
}

/* Build the template program for this device. Sources (in order):
 *   gpu_common_str        -- shared primitives (md5_block, OCLParams, ...)
 *   gpu_md5_rules_str     -- apply_rule (shared rules walker)
 *   gpu_md5_core_str      -- algorithm geometry + 4 extension fns
 *   gpu_template_str      -- this build's template_phase0 kernel
 *
 * Cache key (R3 mitigation): defines_str = "HASH_WORDS=4,HASH_BLOCK_BYTES=64"
 * so distinct algorithm tuples (when B4+ adds them) get distinct cache
 * keys even though gpu_template.cl source text is identical. */
static int gpu_opencl_template_compile(struct gpu_device *d, int dev_idx) {
    if (d->prog_template) return 0;             /* already built */
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_md5_core_str);
    const char *defines = "HASH_WORDS=4,HASH_BLOCK_BYTES=64";
    d->prog_template = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2",
        defines, &err);
    return 0;
}

/* Lazily create the template_phase0 kernel object on this device. */
static int gpu_opencl_template_kernel_lazy(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0) return 0;
    if (!d->prog_template) return -1;
    cl_int err;
    d->kern_template_phase0 = clCreateKernel(d->prog_template,
                                             "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the md5 template (err=%d) "
                  "on device %d", err, dev_idx);

    /* R2 instrumentation: probe per-lane private memory size for the
     * template kernel. Used to track register pressure across vendors;
     * relevant for B5 SHA-512 family (project_memo_b_dispatch_template.md
     * §7 R2: AMD gfx1201 budget = 64 VGPR; risk threshold ~60).
     *
     * CL_KERNEL_PRIVATE_MEM_SIZE returns bytes of private mem per work-
     * item (compiler-allocated; includes spilled registers). The "VGPR"
     * mapping isn't 1:1 across vendors but a relative reading captures
     * the cross-platform risk shape. One-shot stderr line on first
     * kernel build per device. */
    return 0;
}

/* ----------------------------------------------------------------------
 * Phase 1.9 Tranche A1 (2026-05-10): MD5 brute-force fast-path template
 * instantiation. Side-by-side with gpu_opencl_template_compile (slow MD5);
 * builds the SAME gpu_template.cl + gpu_md5_rules.cl source set BUT
 * substitutes gpu_md5_bf_str for gpu_md5_core_str in the algorithm-core
 * slot, and adds a distinct token to defines_str so the kernel cache
 * stores it as a separate cl_program. Selected at dispatch time by
 * gpu_template_resolve_kernel() when bf_fast_eligible is set on the
 * dispatching jobg slot; falls through to gpu_opencl_template_compile
 * (slow MD5) otherwise.
 *
 * A1 SCOPE: source skeleton only — gpu_md5_bf.cl body is byte-identical
 * to gpu_md5_core.cl rev 1.2. Perf parity to the slow path is the A1
 * gate. A2 inlines md5_block + round-constant pre-add hoist; A3 host
 * mask pre-explosion; A4 vendor intrinsics.
 *
 * Cache key (R3 mitigation): defines_str =
 * "HASH_WORDS=4,HASH_BLOCK_BYTES=64,BF_FAST_MD5=1". The trailing
 * BF_FAST_MD5=1 token differentiates this entry from the slow MD5
 * template's "HASH_WORDS=4,HASH_BLOCK_BYTES=64". The kernel-cache key
 * also includes the source-text hash, so even without BF_FAST_MD5=1
 * the entries would differ once A2 diverges the source — but the
 * defines_str disambiguation is cheap insurance against accidental
 * collision while A1 ships byte-identical bodies. The token is also
 * passed as a -D build_opt below; the OpenCL preprocessor sees it
 * during compilation (currently unused in source, kept for future
 * runtime branching if needed).
 *
 * The kernel name is still "template_phase0" — same gpu_template.cl
 * source defines exactly that one kernel; the algorithm core is
 * selected at source-array compose time, not at runtime. ---------- */

static int gpu_opencl_template_md5_bf_compile(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_md5_bf) return 0;       /* already built */
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_md5_bf_str);
    const char *defines = "HASH_WORDS=4,HASH_BLOCK_BYTES=64,BF_FAST_MD5=1";
    /* build_opts: pass BF_FAST_MD5=1 as -D so the preprocessor sees it
     * during compilation (currently unused in source; reserved for
     * runtime branching in A2-A4). -cl-std=CL1.2 matches the slow path. */
    d->prog_template_md5_bf = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DBF_FAST_MD5=1",
        defines, &err);
    return 0;
}

/* Lazily create the template_phase0 (BF-fast MD5 instantiation) kernel
 * object on this device. Mirrors gpu_opencl_template_kernel_lazy. */
static int gpu_opencl_template_md5_bf_kernel_lazy(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_md5_bf) return 0;
    if (!d->prog_template_md5_bf) return -1;
    cl_int err;
    d->kern_template_phase0_md5_bf = clCreateKernel(d->prog_template_md5_bf,
                                                    "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_md5_bf)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the md5_bf template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_md5_bf, d->dev, dev_idx, "md5_bf");
    return 0;
}

/* ----------------------------------------------------------------------
 * Standalone lean brute-force driver (A1, 2026-12-04).
 *
 * Composes [gpu_common_lean, gpu_common, <core>, gpu_bruteforce] -- it drops
 * gpu_md5_rules (the 76-opcode apply_rule) and the UTF-32 walker that make
 * template_phase0 a ~25k-instruction / ~3k-spill kernel (PTX measured on fpga).
 * The kernel is "bruteforce_phase0", arg-compatible with the unsalted
 * template_phase0, so the dispatch swap is kernel-handle-only. ---------- */
static cl_uint gpu_bruteforce_sources(const char **sources, const char *core_str)
{
    cl_uint n = 0;
    sources[n++] = gpu_common_lean_str;
    sources[n++] = gpu_common_str;
    sources[n++] = core_str;
    sources[n++] = gpu_bruteforce_str;
    return n;
}

/* Map an op to a BF-algo id (0=MD5, 1=SHA1, 2=SHA256), or -1 if the op has no
 * standalone BF driver. MD5UC shares the MD5 program (algo_mode handles the
 * inter-iteration uppercase; at x01 it is identical to MD5). */
static int gpu_bruteforce_algo_for_op(int op) {
    switch (op) {
        case JOB_MD5:    return 0;
        case JOB_MD5UC:  return 0;
        case JOB_SHA1:   return 1;
        case JOB_SHA256: return 2;
        default:         return -1;
    }
}

static int gpu_opencl_bruteforce_compile(struct gpu_device *d, int dev_idx, int algo) {
    (void)dev_idx;
    if (algo < 0 || algo > 2) return -1;
    if (d->prog_bruteforce[algo]) return 0;      /* already built */
    cl_int err = CL_SUCCESS;
    const char *core; const char *defines;
    switch (algo) {
        case 1: core = gpu_sha1_core_str;
                defines = "HASH_WORDS=5,HASH_BLOCK_BYTES=64,BF_STANDALONE=1"; break;
        case 2: core = gpu_sha256_core_str;
                defines = "HASH_WORDS=8,HASH_BLOCK_BYTES=64,BF_STANDALONE=1"; break;
        default: core = gpu_md5_bf_str;
                defines = "HASH_WORDS=4,HASH_BLOCK_BYTES=64,BF_STANDALONE=1"; break;
    }
    const char *sources[4];
    cl_uint nsrc = gpu_bruteforce_sources(sources, core);
    d->prog_bruteforce[algo] = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DBF_STANDALONE=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_bruteforce_kernel_lazy(struct gpu_device *d, int dev_idx, int algo) {
    if (algo < 0 || algo > 2) return -1;
    if (d->kern_bruteforce[algo]) return 0;
    if (!d->prog_bruteforce[algo]) return -1;
    cl_int err;
    static const char * const nm[3] = { "bf_md5", "bf_sha1", "bf_sha256" };
    d->kern_bruteforce[algo] = clCreateKernel(d->prog_bruteforce[algo],
                                              "bruteforce_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_bruteforce[algo])
        GPU_FATAL("clCreateKernel(bruteforce_phase0) failed for the standalone BF "
                  "%s driver (err=%d) on device %d", nm[algo], err, dev_idx);
    tpl_kernel_report(d->kern_bruteforce[algo], d->dev, dev_idx, nm[algo]);
    return 0;
}

/* ----------------------------------------------------------------------
 * Memo B Phase B4 (2026-05-04): SHA1 template instantiation.
 *
 * Parallel to gpu_opencl_template_compile / _kernel_lazy (MD5). Builds
 * the template program with gpu_sha1_core.cl in place of gpu_md5_core.cl
 * and HASH_WORDS=5 in defines_str so the cache key differs from MD5's.
 *
 * The kernel name is still "template_phase0" — gpu_template.cl exports
 * exactly that one kernel; the algorithm core is selected at link/include
 * time via the source set, not at runtime. SHA1 and MD5 instantiations
 * therefore share the kernel name but live in distinct cl_program /
 * cl_kernel objects on the device (prog_template_sha1 / kern_template_-
 * phase0_sha1).
 * ---------------------------------------------------------------------- */

/* Build the SHA1 template program for this device. Sources (in order):
 *   gpu_common_str        -- shared primitives (sha1_block, bswap32,
 *                            EMIT_HIT_5, OCLParams, probe_compact_idx, ...)
 *   gpu_md5_rules_str     -- apply_rule (algorithm-agnostic rules walker)
 *   gpu_sha1_core_str     -- SHA1 algorithm geometry + extension fns
 *   gpu_template_str      -- this build's template_phase0 kernel
 *
 * Cache key (R3 mitigation): defines_str = "HASH_WORDS=5,HASH_BLOCK_BYTES=64"
 * so the SHA1 instantiation receives a distinct cache entry from MD5's
 * (whose key includes HASH_WORDS=4). gpu_template.cl source text is
 * identical between the two. */
static int gpu_opencl_template_compile_sha1(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha1) return 0;        /* already built */
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha1_core_str);
    const char *defines = "HASH_WORDS=5,HASH_BLOCK_BYTES=64";
    d->prog_template_sha1 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2",
        defines, &err);
    return 0;
}

/* Lazily create the template_phase0 (SHA1 instantiation) kernel object.
 * Mirrors gpu_opencl_template_kernel_lazy (MD5) including the R2
 * private_mem_size probe. The probe value for SHA1 is logged with the
 * "SHA1" tag so cross-algorithm comparison is explicit in stderr. */

/* Occupancy diagnostic, env MDXFIND_KERNEL_INFO=1 (added 2026-09-28).
 * Restores the per-kernel reading deleted in rev 1.157. Private memory per
 * work-item is the proxy for register pressure, which decides occupancy and
 * therefore throughput -- the open question for a unified template kernel
 * that carries rule and mask machinery even for algorithms using neither.
 * Silent unless the env var is set, so no startup chatter returns. */
static void tpl_kernel_report(cl_kernel k, cl_device_id dev, int dev_idx,
                              const char *name)
{
    static int enabled = -1;
    if (enabled < 0) {
        const char *e = getenv("MDXFIND_KERNEL_INFO");
        enabled = (e && *e && *e != '0') ? 1 : 0;
    }
    if (!enabled || !k) return;
    size_t max_wg = 0, pref = 0;
    cl_ulong privmem = 0, localmem = 0;
    clGetKernelWorkGroupInfo(k, dev, CL_KERNEL_WORK_GROUP_SIZE,
                             sizeof(max_wg), &max_wg, NULL);
    clGetKernelWorkGroupInfo(k, dev, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE,
                             sizeof(pref), &pref, NULL);
    clGetKernelWorkGroupInfo(k, dev, CL_KERNEL_PRIVATE_MEM_SIZE,
                             sizeof(privmem), &privmem, NULL);
    clGetKernelWorkGroupInfo(k, dev, CL_KERNEL_LOCAL_MEM_SIZE,
                             sizeof(localmem), &localmem, NULL);
    fprintf(stderr, "KERNELINFO GPU[%d] %-26s max_wg=%-5zu pref_mult=%-4zu "
            "priv=%-7llu local=%llu\n", dev_idx, name, max_wg, pref,
            (unsigned long long)privmem, (unsigned long long)localmem);
}

static int gpu_opencl_template_kernel_lazy_sha1(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha1) return 0;
    if (!d->prog_template_sha1) return -1;
    cl_int err;
    d->kern_template_phase0_sha1 = clCreateKernel(d->prog_template_sha1,
                                                  "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha1)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha1 template (err=%d) "
                  "on device %d", err, dev_idx);

    /* R2 instrumentation: probe per-lane private memory size for the
     * SHA1 template kernel. Compare against MD5's reading to detect
     * register-pressure expansion. SHA1's W[80] schedule (320 bytes)
     * is larger than MD5's M[16] (64 bytes); expect SHA1's reading
     * to be moderately larger but well within the 256-byte gfx1201
     * budget for a well-optimized compiler. If the reading is >>240
     * bytes on AMD, that's the early signal that B5/B6 should
     * separate the SHA1 family from the MD5/SHA256 occupancy class. */
    return 0;
}

/* ----------------------------------------------------------------------
 * Memo B Phase B4 fan-out (2026-05-04): SHA256/SHA224/MD4 template
 * instantiations. Mirror gpu_opencl_template_compile_sha1 /
 * _kernel_lazy_sha1 exactly; each is selected at the dispatch_md5_rules
 * kernel-handle swap site under strict op-match (op == JOB_<algo>).
 *
 * R3 cache-key mitigation: each algorithm passes its own defines_str.
 *   SHA256: HASH_WORDS=8,HASH_BLOCK_BYTES=64
 *   SHA224: HASH_WORDS=7,HASH_BLOCK_BYTES=64  (output truncation; state
 *           struct still 8 words internally)
 *   MD4:    HASH_WORDS=4,HASH_BLOCK_BYTES=64  (identical to MD5; the
 *           kernel-cache key includes source text so MD4's distinct
 *           gpu_md4_core_str produces a distinct cache entry)
 *
 * The kernel name is still "template_phase0" for all instantiations —
 * gpu_template.cl exports exactly that one kernel; the algorithm core
 * is selected at compile/include time via the source set. Distinct
 * cl_program / cl_kernel objects per instantiation.
 * ---------------------------------------------------------------------- */

/* SHA256 template program build. */
static int gpu_opencl_template_compile_sha256(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha256) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha256_core_str);
    const char *defines = "HASH_WORDS=8,HASH_BLOCK_BYTES=64";
    d->prog_template_sha256 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2",
        defines, &err);
    tpl_kernel_report(d->kern_template_phase0_sha1, d->dev, dev_idx, "sha1");
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha256(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha256) return 0;
    if (!d->prog_template_sha256) return -1;
    cl_int err;
    d->kern_template_phase0_sha256 = clCreateKernel(d->prog_template_sha256,
                                                    "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha256)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha256 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha256, d->dev, dev_idx, "sha256");
    return 0;
}

/* SHA224 template program build. */
static int gpu_opencl_template_compile_sha224(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha224) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha224_core_str);
    const char *defines = "HASH_WORDS=7,HASH_BLOCK_BYTES=64";
    d->prog_template_sha224 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha224(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha224) return 0;
    if (!d->prog_template_sha224) return -1;
    cl_int err;
    d->kern_template_phase0_sha224 = clCreateKernel(d->prog_template_sha224,
                                                    "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha224)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha224 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha224, d->dev, dev_idx, "sha224");
    return 0;
}

/* MD4 template program build. */
static int gpu_opencl_template_compile_md4(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_md4) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_md4_core_str);
    const char *defines = "HASH_WORDS=4,HASH_BLOCK_BYTES=64";
    d->prog_template_md4 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_md4(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_md4) return 0;
    if (!d->prog_template_md4) return -1;
    cl_int err;
    d->kern_template_phase0_md4 = clCreateKernel(d->prog_template_md4,
                                                 "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_md4)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the md4 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_md4, d->dev, dev_idx, "md4");
    return 0;
}

/* ----------------------------------------------------------------------
 * Memo B Phase B5 sub-batch 1 (2026-05-04): SHA384/SHA512 template
 * instantiations. First 64-bit-state + first 128-bit length encoding
 * algorithms in the family. Mirror the gpu_opencl_template_compile_md4
 * / _kernel_lazy_md4 wiring exactly.
 *
 * R3 cache-key mitigation: each algorithm passes its own defines_str.
 *   SHA384: HASH_WORDS=12,HASH_BLOCK_BYTES=128
 *   SHA512: HASH_WORDS=16,HASH_BLOCK_BYTES=128
 *
 * Distinct cache entries per algorithm guaranteed via source-text +
 * defines hashing in gpu_kernel_cache_build_program_ex.
 *
 * R2 (register pressure): SHA-512 family uses W[80] schedule (80 × 8
 * = 640 bytes private scratch) — largest in the family so far. Memo B
 * §3 R2 flagged gfx1201 as the risk vendor. The lazy creation path
 * logs CL_KERNEL_PRIVATE_MEM_SIZE so production runs and harness runs
 * both report the reading. SHA-512's reading is the canary for whether
 * future B6 algorithms (BLAKE2B, SHA3-512, etc.) need a separate
 * occupancy strategy.
 * ---------------------------------------------------------------------- */

/* SHA384 template program build. */
static int gpu_opencl_template_compile_sha384(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha384) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha384_core_str);
    const char *defines = "HASH_WORDS=12,HASH_BLOCK_BYTES=128";
    d->prog_template_sha384 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha384(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha384) return 0;
    if (!d->prog_template_sha384) return -1;
    cl_int err;
    d->kern_template_phase0_sha384 = clCreateKernel(d->prog_template_sha384,
                                                    "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha384)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha384 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha384, d->dev, dev_idx, "sha384");
    return 0;
}

/* SHA512 template program build. */
static int gpu_opencl_template_compile_sha512(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha512) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha512_core_str);
    const char *defines = "HASH_WORDS=16,HASH_BLOCK_BYTES=128";
    d->prog_template_sha512 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha512(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha512) return 0;
    if (!d->prog_template_sha512) return -1;
    cl_int err;
    d->kern_template_phase0_sha512 = clCreateKernel(d->prog_template_sha512,
                                                    "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha512)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha512 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha512, d->dev, dev_idx, "sha512");
    return 0;
}

/* ----------------------------------------------------------------------
 * Memo B Phase B5 sub-batch 2 (2026-05-05): RIPEMD-160 / RIPEMD-320
 * template program build + lazy kernel creation.
 *
 * Mirror gpu_opencl_template_compile_sha384 / _kernel_lazy_sha384 wiring.
 *
 * R3 cache-key mitigation: each algorithm passes its own defines_str.
 *   RIPEMD-160: HASH_WORDS=5,HASH_BLOCK_BYTES=64
 *   RIPEMD-320: HASH_WORDS=10,HASH_BLOCK_BYTES=64
 *
 * RIPEMD-160 has the same defines_str as SHA1 — distinct cache entry
 * guaranteed by source-text hashing in gpu_kernel_cache_build_program_ex.
 * RIPEMD-320 has unique defines_str (HASH_WORDS=10 is unique to it in
 * the family today).
 *
 * R2 (register pressure): rmd160_block / rmd320_block fit on the same
 * private-memory budget as MD5/SHA1 — comparable to rmd160_block.
 * RIPEMD-320's dual-pipeline carries 10 working uint32 + 10 chaining
 * + the 80-step expansion, slightly above rmd160 footprint but well
 * within the gfx1201 budget.
 * ---------------------------------------------------------------------- */

/* RIPEMD-160 template program build. */
static int gpu_opencl_template_compile_ripemd160(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_ripemd160) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_ripemd160_core_str);
    const char *defines = "HASH_WORDS=5,HASH_BLOCK_BYTES=64";
    d->prog_template_ripemd160 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_ripemd160(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_ripemd160) return 0;
    if (!d->prog_template_ripemd160) return -1;
    cl_int err;
    d->kern_template_phase0_ripemd160 = clCreateKernel(d->prog_template_ripemd160,
                                                       "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_ripemd160)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the ripemd160 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_ripemd160, d->dev, dev_idx, "ripemd160");
    return 0;
}

/* RIPEMD-320 template program build. */
static int gpu_opencl_template_compile_ripemd320(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_ripemd320) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_ripemd320_core_str);
    const char *defines = "HASH_WORDS=10,HASH_BLOCK_BYTES=64";
    d->prog_template_ripemd320 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_ripemd320(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_ripemd320) return 0;
    if (!d->prog_template_ripemd320) return -1;
    cl_int err;
    d->kern_template_phase0_ripemd320 = clCreateKernel(d->prog_template_ripemd320,
                                                       "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_ripemd320)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the ripemd320 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_ripemd320, d->dev, dev_idx, "ripemd320");
    return 0;
}

/* ---- Memo B Phase B5 sub-batch 3: BLAKE2 family compile + lazy helpers ----
 *
 * Three algorithms wired (BLAKE2B-160 omitted: JOB_BLAKE2B160 is not
 * defined in mdxfind.c and would require new job-type plumbing beyond
 * pure GPU work).
 *
 * Each (compile, kernel_lazy) pair mirrors gpu_opencl_template_compile_-
 * ripemd320 / _kernel_lazy_ripemd320 exactly: source set is { common,
 * md5_rules (apply_rule), <algo>_core, template }, defines_str carries
 * the algorithm-specific HASH_WORDS / HASH_BLOCK_BYTES so kernel cache
 * gets a unique key. */
static int gpu_opencl_template_compile_blake2s256(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_blake2s256) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_blake2s256_core_str);
    const char *defines = "HASH_WORDS=8,HASH_BLOCK_BYTES=64";
    d->prog_template_blake2s256 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_blake2s256(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_blake2s256) return 0;
    if (!d->prog_template_blake2s256) return -1;
    cl_int err;
    d->kern_template_phase0_blake2s256 = clCreateKernel(d->prog_template_blake2s256,
                                                        "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_blake2s256)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the blake2s256 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_blake2s256, d->dev, dev_idx, "blake2s256");
    return 0;
}

static int gpu_opencl_template_compile_blake2b256(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_blake2b256) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_blake2b256_core_str);
    const char *defines = "HASH_WORDS=8,HASH_BLOCK_BYTES=128";
    d->prog_template_blake2b256 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_blake2b256(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_blake2b256) return 0;
    if (!d->prog_template_blake2b256) return -1;
    cl_int err;
    d->kern_template_phase0_blake2b256 = clCreateKernel(d->prog_template_blake2b256,
                                                        "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_blake2b256)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the blake2b256 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_blake2b256, d->dev, dev_idx, "blake2b256");
    return 0;
}

static int gpu_opencl_template_compile_blake2b512(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_blake2b512) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_blake2b512_core_str);
    const char *defines = "HASH_WORDS=16,HASH_BLOCK_BYTES=128";
    d->prog_template_blake2b512 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_blake2b512(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_blake2b512) return 0;
    if (!d->prog_template_blake2b512) return -1;
    cl_int err;
    d->kern_template_phase0_blake2b512 = clCreateKernel(d->prog_template_blake2b512,
                                                        "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_blake2b512)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the blake2b512 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_blake2b512, d->dev, dev_idx, "blake2b512");
    return 0;
}

/* ============================================================================
 * Memo B Phase B5 sub-batch 4 (2026-05-03): SHA3 / Keccak family
 * compile + lazy-kernel helpers.
 *
 * Eight algorithms, four shared rate values (144 / 136 / 104 / 72 bytes per
 * absorb-and-permute), two suffix bytes (0x01 plain Keccak, 0x06 SHA3 NIST
 * FIPS 202). Each algo has its own per-device cl_program + cl_kernel pair so
 * rate / output / suffix bake into the compiled kernel constants and the
 * driver can fold them through register allocation.
 *
 * Cache key (gpu_kernel_cache.c rev 1.5+) hashes BOTH source-text and
 * defines_str, so same-defines pairs (e.g. KECCAK-224 vs SHA3-224 both
 * have HASH_WORDS=7,HASH_BLOCK_BYTES=144) get distinct cache entries
 * because their core .cl source differs in the suffix-byte literal.
 *
 * R2 outlook: Keccak's 25-ulong state (200 bytes) plus 25-ulong B[]
 * scratch in keccakf1600 plus the 200-byte uchar block buffer in
 * absorb_pad pushes private memory above the BLAKE2 baseline. Compare
 * against SHA-512's ~42,520 B baseline on gfx1201; expect 42-44 KB.
 * ============================================================================ */

static int gpu_opencl_template_compile_keccak224(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_keccak224) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_keccak224_core_str);
    const char *defines = "HASH_WORDS=7,HASH_BLOCK_BYTES=144";
    d->prog_template_keccak224 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}
static int gpu_opencl_template_kernel_lazy_keccak224(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_keccak224) return 0;
    if (!d->prog_template_keccak224) return -1;
    cl_int err;
    d->kern_template_phase0_keccak224 = clCreateKernel(d->prog_template_keccak224,
                                                       "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_keccak224)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the keccak224 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_keccak224, d->dev, dev_idx, "keccak224");
    return 0;
}

static int gpu_opencl_template_compile_keccak256(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_keccak256) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_keccak256_core_str);
    const char *defines = "HASH_WORDS=8,HASH_BLOCK_BYTES=136";
    d->prog_template_keccak256 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}
static int gpu_opencl_template_kernel_lazy_keccak256(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_keccak256) return 0;
    if (!d->prog_template_keccak256) return -1;
    cl_int err;
    d->kern_template_phase0_keccak256 = clCreateKernel(d->prog_template_keccak256,
                                                       "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_keccak256)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the keccak256 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_keccak256, d->dev, dev_idx, "keccak256");
    return 0;
}

static int gpu_opencl_template_compile_keccak384(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_keccak384) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_keccak384_core_str);
    const char *defines = "HASH_WORDS=12,HASH_BLOCK_BYTES=104";
    d->prog_template_keccak384 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}
static int gpu_opencl_template_kernel_lazy_keccak384(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_keccak384) return 0;
    if (!d->prog_template_keccak384) return -1;
    cl_int err;
    d->kern_template_phase0_keccak384 = clCreateKernel(d->prog_template_keccak384,
                                                       "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_keccak384)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the keccak384 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_keccak384, d->dev, dev_idx, "keccak384");
    return 0;
}

static int gpu_opencl_template_compile_keccak512(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_keccak512) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_keccak512_core_str);
    const char *defines = "HASH_WORDS=16,HASH_BLOCK_BYTES=72";
    d->prog_template_keccak512 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}
static int gpu_opencl_template_kernel_lazy_keccak512(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_keccak512) return 0;
    if (!d->prog_template_keccak512) return -1;
    cl_int err;
    d->kern_template_phase0_keccak512 = clCreateKernel(d->prog_template_keccak512,
                                                       "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_keccak512)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the keccak512 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_keccak512, d->dev, dev_idx, "keccak512");
    return 0;
}

static int gpu_opencl_template_compile_sha3_224(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha3_224) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha3_224_core_str);
    const char *defines = "HASH_WORDS=7,HASH_BLOCK_BYTES=144";
    d->prog_template_sha3_224 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}
static int gpu_opencl_template_kernel_lazy_sha3_224(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha3_224) return 0;
    if (!d->prog_template_sha3_224) return -1;
    cl_int err;
    d->kern_template_phase0_sha3_224 = clCreateKernel(d->prog_template_sha3_224,
                                                      "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha3_224)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha3_224 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha3_224, d->dev, dev_idx, "sha3_224");
    return 0;
}

static int gpu_opencl_template_compile_sha3_256(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha3_256) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha3_256_core_str);
    const char *defines = "HASH_WORDS=8,HASH_BLOCK_BYTES=136";
    d->prog_template_sha3_256 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}
static int gpu_opencl_template_kernel_lazy_sha3_256(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha3_256) return 0;
    if (!d->prog_template_sha3_256) return -1;
    cl_int err;
    d->kern_template_phase0_sha3_256 = clCreateKernel(d->prog_template_sha3_256,
                                                      "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha3_256)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha3_256 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha3_256, d->dev, dev_idx, "sha3_256");
    return 0;
}

static int gpu_opencl_template_compile_sha3_384(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha3_384) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha3_384_core_str);
    const char *defines = "HASH_WORDS=12,HASH_BLOCK_BYTES=104";
    d->prog_template_sha3_384 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}
static int gpu_opencl_template_kernel_lazy_sha3_384(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha3_384) return 0;
    if (!d->prog_template_sha3_384) return -1;
    cl_int err;
    d->kern_template_phase0_sha3_384 = clCreateKernel(d->prog_template_sha3_384,
                                                      "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha3_384)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha3_384 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha3_384, d->dev, dev_idx, "sha3_384");
    return 0;
}

static int gpu_opencl_template_compile_sha3_512(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha3_512) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha3_512_core_str);
    const char *defines = "HASH_WORDS=16,HASH_BLOCK_BYTES=72";
    d->prog_template_sha3_512 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}
static int gpu_opencl_template_kernel_lazy_sha3_512(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha3_512) return 0;
    if (!d->prog_template_sha3_512) return -1;
    cl_int err;
    d->kern_template_phase0_sha3_512 = clCreateKernel(d->prog_template_sha3_512,
                                                      "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha3_512)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha3_512 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha3_512, d->dev, dev_idx, "sha3_512");
    return 0;
}

/* ----------------------------------------------------------------------
 * Memo B Phase B5 sub-batch 5a (2026-05-03), Tier 1: SHA384RAW + SHA512RAW
 * template program build + lazy kernel creation.
 *
 * REUSE the SHA384/SHA512 compression cores; only template_iterate
 * differs (binary-digest re-feed instead of hex). Per Memo B brief Tier 1
 * "Option B": ships full coverage including Maxiter > 1, replacing the
 * Option A chokepoint guard that would have skipped iter > 1.
 *
 * Cache key (R3): defines_str matches the SHA384/SHA512 entries
 * (HASH_WORDS=12/16, HASH_BLOCK_BYTES=128). Distinct cache entry by
 * source-text hash (only template_iterate changed).
 * ---------------------------------------------------------------------- */

static int gpu_opencl_template_compile_sha384raw(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha384raw) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha384raw_core_str);
    const char *defines = "HASH_WORDS=12,HASH_BLOCK_BYTES=128";
    d->prog_template_sha384raw = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha384raw(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha384raw) return 0;
    if (!d->prog_template_sha384raw) return -1;
    cl_int err;
    d->kern_template_phase0_sha384raw = clCreateKernel(d->prog_template_sha384raw,
                                                       "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha384raw)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha384raw template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha384raw, d->dev, dev_idx, "sha384raw");
    return 0;
}

static int gpu_opencl_template_compile_sha512raw(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha512raw) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha512raw_core_str);
    const char *defines = "HASH_WORDS=16,HASH_BLOCK_BYTES=128";
    d->prog_template_sha512raw = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha512raw(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha512raw) return 0;
    if (!d->prog_template_sha512raw) return -1;
    cl_int err;
    d->kern_template_phase0_sha512raw = clCreateKernel(d->prog_template_sha512raw,
                                                       "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha512raw)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha512raw template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha512raw, d->dev, dev_idx, "sha512raw");
    return 0;
}

/* ----------------------------------------------------------------------
 * Memo B Phase B5 sub-batch 6 (2026-05-03), Tier A: MD5RAW + SHA1RAW + SHA256RAW
 * template program build + lazy kernel creation.
 *
 * REUSE the MD5/SHA1/SHA256 compression cores; only template_iterate
 * differs (binary-digest re-feed instead of hex). Per Memo B brief Tier 1
 * Option B precedent: ships full coverage including Maxiter > 1.
 *
 * Cache key (R3): defines_str matches the MD5/SHA1/SHA256 entries
 * (HASH_WORDS=4/5/8, HASH_BLOCK_BYTES=64). Distinct cache entry by
 * source-text hash (only template_iterate changed).
 * ---------------------------------------------------------------------- */

static int gpu_opencl_template_compile_md5raw(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_md5raw) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_md5raw_core_str);
    const char *defines = "HASH_WORDS=4,HASH_BLOCK_BYTES=64";
    d->prog_template_md5raw = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_md5raw(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_md5raw) return 0;
    if (!d->prog_template_md5raw) return -1;
    cl_int err;
    d->kern_template_phase0_md5raw = clCreateKernel(d->prog_template_md5raw,
                                                    "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_md5raw)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the md5raw template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_md5raw, d->dev, dev_idx, "md5raw");
    return 0;
}

static int gpu_opencl_template_compile_sha1raw(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha1raw) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha1raw_core_str);
    const char *defines = "HASH_WORDS=5,HASH_BLOCK_BYTES=64";
    d->prog_template_sha1raw = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha1raw(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha1raw) return 0;
    if (!d->prog_template_sha1raw) return -1;
    cl_int err;
    d->kern_template_phase0_sha1raw = clCreateKernel(d->prog_template_sha1raw,
                                                     "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha1raw)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha1raw template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha1raw, d->dev, dev_idx, "sha1raw");
    return 0;
}

static int gpu_opencl_template_compile_sha256raw(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha256raw) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha256raw_core_str);
    const char *defines = "HASH_WORDS=8,HASH_BLOCK_BYTES=64";
    d->prog_template_sha256raw = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha256raw(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha256raw) return 0;
    if (!d->prog_template_sha256raw) return -1;
    cl_int err;
    d->kern_template_phase0_sha256raw = clCreateKernel(d->prog_template_sha256raw,
                                                       "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha256raw)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha256raw template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha256raw, d->dev, dev_idx, "sha256raw");
    return 0;
}

/* ----------------------------------------------------------------------
 * Memo B Phase B5 sub-batch 6 (2026-05-03), Tier C: SQL5 (MySQL 4.1+
 * password = SHA1(SHA1(p)))
 *
 * Two SHA1 chains in template_state; iter loop re-feeds UPPERCASE-hex of
 * inner SHA1. Cache key (R3): defines_str matches SHA1 / SHA1RAW
 * (HASH_WORDS=5, HASH_BLOCK_BYTES=64). Distinct cache entry by
 * source-text hash (SQL5 has the unique state-with-two-chains layout).
 * ---------------------------------------------------------------------- */

static int gpu_opencl_template_compile_sql5(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sql5) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sql5_core_str);
    const char *defines = "HASH_WORDS=5,HASH_BLOCK_BYTES=64";
    d->prog_template_sql5 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sql5(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sql5) return 0;
    if (!d->prog_template_sql5) return -1;
    cl_int err;
    d->kern_template_phase0_sql5 = clCreateKernel(d->prog_template_sql5,
                                                  "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sql5)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sql5 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sql5, d->dev, dev_idx, "sql5");
    return 0;
}

/* ----------------------------------------------------------------------
 * MD5SHA256 (e179, JOB_MD5SHA256=179): md5(hex64(sha256(p)))
 *
 * Composite core: one SHA-256 then a TWO-BLOCK MD5, because the hex of a
 * SHA-256 is exactly 64 bytes and fills an MD5 block completely.  The -i
 * loop re-hashes the 32-byte hex of the previous MD5 and never touches
 * SHA-256 again, so the per-lane state is the MD5 chain alone.
 *
 * Cache key (R3): defines_str = "HASH_WORDS=4,HASH_BLOCK_BYTES=64" -- the
 * same two axes as MD5 / MD5RAW; the distinct cache entry comes from the
 * source-text hash (the sha256 pre-pass and the two-block finalize are
 * unique to this core).
 * ---------------------------------------------------------------------- */

static int gpu_opencl_template_compile_md5sha256(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_md5sha256) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_md5sha256_core_str);
    const char *defines = "HASH_WORDS=4,HASH_BLOCK_BYTES=64";
    d->prog_template_md5sha256 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_md5sha256(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_md5sha256) return 0;
    if (!d->prog_template_md5sha256) return -1;
    cl_int err;
    d->kern_template_phase0_md5sha256 = clCreateKernel(d->prog_template_md5sha256,
                                                       "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_md5sha256)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the md5sha256 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_md5sha256, d->dev, dev_idx, "md5sha256");
    return 0;
}

/* ----------------------------------------------------------------------
 * Memo B Phase B6.11 (2026-05-06): SHA1DRU (Drupal SHA1, hashcat -m 7900,
 * JOB_SHA1DRU=404)
 *
 * First 1M-iteration algorithm on the unified template path. The 1M loop
 * runs INSIDE template_finalize (not template_iterate); host forces
 * params.max_iter=1 so the kernel's outer iter loop runs exactly once
 * and template_iterate is a stub. This matches CPU semantics exactly
 * (mdxfind.c:14261-14285 has ONE checkhash() after the 1M for-loop) and
 * avoids 1M wasted compact-table probes.
 *
 * Cache key (R3): defines_str =
 *   "HASH_WORDS=5,HASH_BLOCK_BYTES=64,BASE_ALGO=sha1,ITER_COUNT=1000000"
 * — same first two axes as SHA1 / SHA1RAW / SQL5; distinct cache entry by
 * the ITER_COUNT token + the source-text hash (the 1M-loop body is unique
 * to this core).
 * ---------------------------------------------------------------------- */

static int gpu_opencl_template_compile_sha1dru(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha1dru) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha1dru_core_str);
    const char *defines = "HASH_WORDS=5,HASH_BLOCK_BYTES=64,BASE_ALGO=sha1,ITER_COUNT=1000000";
    d->prog_template_sha1dru = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha1dru(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha1dru) return 0;
    if (!d->prog_template_sha1dru) return -1;
    cl_int err;
    d->kern_template_phase0_sha1dru = clCreateKernel(d->prog_template_sha1dru,
                                                     "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha1dru)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha1dru template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha1dru, d->dev, dev_idx, "sha1dru");
    return 0;
}

/* ----------------------------------------------------------------------
 * Memo B Phase B7.7b (2026-05-07): MD6256 (hashcat -m 17800,
 * JOB_MD6256=29)
 *
 * Final M5 closure from B9 gate-fail. MD6-256 single-block leaf
 * compression — algorithmically-largest single-compression unsalted algo
 * on the unified template path: 89-ulong N input, 1753-ulong A working
 * array (14 KB stack per work-item), 104 rounds × 16 steps per
 * compression. Per-iter probe like SQL5 (vs. SHA1DRU's max_iter=1
 * internal loop).
 *
 * Cache key (R3): defines_str = "HASH_WORDS=8,HASH_BLOCK_BYTES=64,
 * BASE_ALGO=md6". Distinct from every prior template core via BASE_ALGO=
 * md6 (no other md6 algo on the template path) + HASH_WORDS=8 (matches
 * Streebog256/SHA256 family but BASE_ALGO axis disambiguates).
 *
 * KNOWN ACCEPTED RISK: gfx1201 priv_mem may bust 43,024 B HARD GATE due
 * to the 14 KB A[1753] stack on top of RULE_BUF_MAX. Compile-only ship
 * per user 2026-05-07 OPTION A; integrated post-B7.9 validation will
 * reveal gfx1201 status. Fall-back: leave gpu_md6256unsalted.cl as
 * gfx1201-only slab fallback.
 * ---------------------------------------------------------------------- */

static int gpu_opencl_template_compile_md6256(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_md6256) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_md6256_core_str);
    const char *defines = "HASH_WORDS=8,HASH_BLOCK_BYTES=64,BASE_ALGO=md6";
    d->prog_template_md6256 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_md6256(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_md6256) return 0;
    if (!d->prog_template_md6256) return -1;
    cl_int err;
    d->kern_template_phase0_md6256 = clCreateKernel(d->prog_template_md6256,
                                                    "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_md6256)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the md6256 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_md6256, d->dev, dev_idx, "md6256");
    return 0;
}

/* ----------------------------------------------------------------------
 * Memo B Phase B5 sub-batch 6 (2026-05-03), Tier B: NTLMH (NT password
 * hash = MD4(UTF-16LE-zero-extend(p)))
 *
 * Hashcat-compatible single-variant. The iconv variant (utf-8 → UTF-16LE
 * for non-ASCII inputs) remains on CPU; the GPU template path implements
 * only the zero-extend variant, matching the existing slab kernel
 * md4utf16_unsalted_batch (gpu_md4unsalted.cl line 197+) semantic.
 *
 * Cache key (R3): defines_str matches MD4 / MD5 (HASH_WORDS=4,
 * HASH_BLOCK_BYTES=64). Distinct cache entry by source-text hash.
 * ---------------------------------------------------------------------- */

static int gpu_opencl_template_compile_ntlmh(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_ntlmh) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_ntlmh_core_str);
    const char *defines = "HASH_WORDS=4,HASH_BLOCK_BYTES=64";
    d->prog_template_ntlmh = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_ntlmh(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_ntlmh) return 0;
    if (!d->prog_template_ntlmh) return -1;
    cl_int err;
    d->kern_template_phase0_ntlmh = clCreateKernel(d->prog_template_ntlmh,
                                                   "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_ntlmh)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the ntlmh template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_ntlmh, d->dev, dev_idx, "ntlmh");
    return 0;
}

/* ----------------------------------------------------------------------
 * Memo B Phase B5 sub-batch 8 (2026-05-05): MD4UTF16 (-m e496)
 *
 * Same algorithm shape as NTLMH (MD4 of UTF-16LE-zero-extend(p)) but
 * supports the mdxfind -i / Maxiter loop. Iter > 1 feeds back the
 * lowercase hex of the prior digest (32 ASCII chars) zero-extended to
 * UTF-16LE (64 bytes) and MD4'd, matching CPU JOB_MD4UTF16 at
 * mdxfind.c:15059-15066.
 *
 * Cache key (R3): defines_str matches MD4 / NTLMH / MD5 (HASH_WORDS=4,
 * HASH_BLOCK_BYTES=64). Distinct cache entry by source-text hash
 * (template_iterate diverges from NTLMH).
 * ---------------------------------------------------------------------- */

static int gpu_opencl_template_compile_md4utf16(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_md4utf16) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_md4utf16_core_str);
    const char *defines = "HASH_WORDS=4,HASH_BLOCK_BYTES=64";
    d->prog_template_md4utf16 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_md4utf16(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_md4utf16) return 0;
    if (!d->prog_template_md4utf16) return -1;
    cl_int err;
    d->kern_template_phase0_md4utf16 = clCreateKernel(d->prog_template_md4utf16,
                                                      "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_md4utf16)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the md4utf16 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_md4utf16, d->dev, dev_idx, "md4utf16");
    return 0;
}

/* ----------------------------------------------------------------------
 * Memo B Phase B5 sub-batch 7 (2026-05-05): MYSQL3 (-m e456)
 *
 * Legacy MySQL OLD_PASSWORD() hash, 64-bit output. The per-byte arithmetic
 * accumulator runs entirely inside template_finalize; iter > 1 feeds back
 * the lowercase ASCII hex of the prior digest (16 chars total) and reruns
 * the per-byte loop. Probe path uses the default 4-word compare (h[0],
 * h[1] = byteswapped nr/nr2; h[2..3] zero); host zero-pad of HashDataBuf
 * (mdxfind.c:36400-36412 rev 1.399+) makes that compare byte-exact for
 * the 8-byte digest by guaranteeing the next-entry bytes are zero.
 *
 * Cache key (R3): defines_str matches MD4 / NTLMH / MD5 (HASH_WORDS=4,
 * HASH_BLOCK_BYTES=64). Distinct cache entry by source-text hash (the
 * per-byte MYSQL3 arithmetic loop is unique).
 * ---------------------------------------------------------------------- */

static int gpu_opencl_template_compile_mysql3(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_mysql3) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_mysql3_core_str);
    const char *defines = "HASH_WORDS=4,HASH_BLOCK_BYTES=64";
    d->prog_template_mysql3 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_mysql3(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_mysql3) return 0;
    if (!d->prog_template_mysql3) return -1;
    cl_int err;
    d->kern_template_phase0_mysql3 = clCreateKernel(d->prog_template_mysql3,
                                                    "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_mysql3)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the mysql3 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_mysql3, d->dev, dev_idx, "mysql3");
    return 0;
}

/* ----------------------------------------------------------------------
 * Memo B Phase B5 sub-batch 6.5 (2026-05-05): WRL (-m e5)
 *
 * Whirlpool 512-bit hash. Miyaguchi-Preneel construction over 64-byte
 * BIG-ENDIAN block; the compress is a 10-round AES-like permutation with
 * an 8x256 ulong S-box (16 KB total in __constant). Single-block IV is
 * all zeros; subsequent blocks use the prior digest as chain value and
 * XOR final state with the chain value (general M-P).
 *
 * Iter > 1 feeds back the lowercase ASCII hex of the prior 64-byte digest
 * (128 chars total). 128-byte hex string requires 2 full Whirlpool blocks
 * + 1 padding-only block (256-bit length encoding spills past byte 128).
 * Probe path uses HASH_WORDS=16 leading 16 bytes LE; matches the slab
 * kernel gpu_wrlunsalted.cl emit convention.
 *
 * Cache key (R3): defines_str = "HASH_WORDS=16,HASH_BLOCK_BYTES=64".
 * Distinct cache entry by source-text hash (16 KB SBOX + Miyaguchi-Preneel
 * compress is unique).
 *
 * DIAGNOSTIC (B5 sub-batch 5b 2026-05-05 hand-off): WRL has the same
 * 16 KB __constant ulong[8][256] SBOX shape as Streebog's SBOB_SL64 but
 * a structurally different access pattern — direct ulong indexing with
 * shift-then-mask in WRL_OP, vs uchar-from-ulong reinterpret in
 * SBOG_LPS. If gfx1201 corrupts the byte-pointer pattern only, WRL
 * passes 100/100 here while Streebog fails 4/100. If both fail in the
 * 1/33/65/97 lane pattern, the issue is generic to 16 KB __constant on
 * RDNA4 and both algos need __global mitigation.
 * ---------------------------------------------------------------------- */

static int gpu_opencl_template_compile_wrl(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_wrl) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_wrl_core_str);
    const char *defines = "HASH_WORDS=16,HASH_BLOCK_BYTES=64";
    d->prog_template_wrl = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_wrl(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_wrl) return 0;
    if (!d->prog_template_wrl) return -1;
    cl_int err;
    d->kern_template_phase0_wrl = clCreateKernel(d->prog_template_wrl,
                                                 "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_wrl)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the wrl template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_wrl, d->dev, dev_idx, "wrl");
    return 0;
}

/* B5 sub-batch 5b retry (2026-05-06): Streebog-256 template compile/lazy pair.
 * Sources: gpu_common, gpu_md5_rules, gpu_streebog256_core, gpu_template.
 * Defines: HASH_WORDS=8, HASH_BLOCK_BYTES=64. SBOG_LPS rewritten to
 * shift-then-mask byte extraction (RDNA4 gfx1201 mitigation per sub-6.5
 * diagnostic). */
static int gpu_opencl_template_compile_streebog256(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_streebog256) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_streebog256_core_str);
    const char *defines = "HASH_WORDS=8,HASH_BLOCK_BYTES=64";
    d->prog_template_streebog256 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, "-cl-std=CL1.2", defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_streebog256(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_streebog256) return 0;
    if (!d->prog_template_streebog256) return -1;
    cl_int err;
    d->kern_template_phase0_streebog256 = clCreateKernel(d->prog_template_streebog256,
                                                         "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_streebog256)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the streebog256 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_streebog256, d->dev, dev_idx, "streebog256");
    return 0;
}

/* B5 sub-batch 5b retry: Streebog-512 template compile/lazy pair. Same as
 * streebog256 but HASH_WORDS=16. */

/* Legacy AMD fglrx/Catalyst detection (2026-09-28).
 * The 1573.x driver's OPTIMISER segfaults inside libamdocl64 while building
 * the STREEBOG-512 program: 18 frames deep, no mdxfind frames, no CL error
 * code -- the process dies rather than the build failing. Qualified on gp1
 * (Tahiti, 1573.4 VM); gp2 reports the same 1573.4 driver. The 256-bit
 * sibling, identical but for digest width, compiles fine, so this is the
 * optimiser on one program rather than anything wrong with the source.
 * Deliberately narrow: keyed on AMD vendor AND a 1573. driver string, so
 * ROCm and RDNA parts are untouched -- disabling optimisation is not free
 * (measured -33.7% on a GTX 1080) and must not apply where it is not needed. */
static int gpu_is_legacy_fglrx(struct gpu_device *d)
{
    char vendor[128] = {0}, drv[128] = {0};
    if (clGetDeviceInfo(d->dev, CL_DEVICE_VENDOR, sizeof(vendor) - 1,
                        vendor, NULL) != CL_SUCCESS) return 0;
    if (clGetDeviceInfo(d->dev, CL_DRIVER_VERSION, sizeof(drv) - 1,
                        drv, NULL) != CL_SUCCESS) return 0;
    return (strstr(vendor, "Advanced Micro Devices") != NULL)
        && (strncmp(drv, "1573.", 5) == 0);
}

static int gpu_opencl_template_compile_streebog512(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_streebog512) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_streebog512_core_str);
    /* STREEBOG-512 ships -O0 for this program only (2026-09-28).
     * REQUIRED on AMD fglrx 1573.4: the optimiser SIGSEGVs inside
     * libamdocl64 during clBuildProgram, 18 frames deep with no mdxfind
     * frames and no CL error -- e431 could not run on Tahiti at all, while
     * the 256-bit sibling (identical but for digest width) compiles fine.
     * Uses -cl-opt-disable, the STANDARD OpenCL option. NOTE: -O0 is NOT
     * portable -- NVIDIA rejects it with CL_BUILD_PROGRAM_FAILURE (-11) and
     * the template path silently goes unavailable, which reads as a clean
     * run that simply finds nothing. Measured cost is recorded beside the
     * check-in; the likely cause of the AMD crash is unrolling the Streebog
     * permutation against its 16 KB __constant table until registers spill.
     * The defines string carries the flag too so the kernel-cache key
     * changes and no previously-cached optimised binary is replayed. */
    const char *defines = "HASH_WORDS=16,HASH_BLOCK_BYTES=64";
    const char *bopts   = "-cl-std=CL1.2";
    if (gpu_is_legacy_fglrx(d)) {
        /* defines carries the marker too, so the kernel-cache key differs
         * and an optimised binary cached elsewhere cannot be replayed. */
        defines = "HASH_WORDS=16,HASH_BLOCK_BYTES=64,OPTOFF=1";
        bopts   = "-cl-std=CL1.2 -cl-opt-disable";
    }
    d->prog_template_streebog512 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources, bopts, defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_streebog512(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_streebog512) return 0;
    if (!d->prog_template_streebog512) return -1;
    cl_int err;
    d->kern_template_phase0_streebog512 = clCreateKernel(d->prog_template_streebog512,
                                                         "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_streebog512)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the streebog512 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_streebog512, d->dev, dev_idx, "streebog512");
    return 0;
}

/* B6 salt-axis (2026-05-06): MD5SALT compile + lazy pair.
 * defines_str: HASH_WORDS=4,HASH_BLOCK_BYTES=64,HAS_SALT=1,SALT_POSITION=
 * APPEND_TO_HEX32. The HAS_SALT=1 token is structurally load-bearing —
 * gpu_template.cl gates the salt args on `#ifdef GPU_TEMPLATE_HAS_SALT`,
 * which we set via -DGPU_TEMPLATE_HAS_SALT=1 in the build options. The
 * defines_str entry is what the kernel-cache key hashes; the build-option
 * is what the OpenCL preprocessor sees. Both are required.
 *
 * Note: SALT_POSITION token is APPEND_TO_HEX32 (NOT plain APPEND). This
 * is the "double-MD5 chain" position: the salt is appended to the
 * 32-char hex encoding of the inner MD5 digest, not to the raw password.
 * Kernel-cache disambiguation from MD5SALTPASS (which uses PREPEND) is
 * via this token — the source files differ too, but defines_str is the
 * mechanically load-bearing disambiguator (R3 mitigation per Memo B §4). */
static int gpu_opencl_template_compile_md5salt(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_md5salt) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_md5salt_core_str);
    /* 2026-05-09 lane-batch experiment: GPU_TEMPLATE_HAS_PRE_SALT enables
     * the inner-MD5 hoist (template_pre_salt + template_finalize_post)
     * in gpu_template.cl + gpu_md5salt_core.cl. SALT_BATCH controls the
     * number of salts each lane processes serially after one inner+hex
     * computation.
     *
     * 2026-05-09 dynsize prototype: SALT_BATCH source priority:
     *   1. MDXFIND_SALT_BATCH env var (if set, [1..256])
     *   2. d->dynsize_md5salt.current_N, seeded at 64 every run
     * The defines_str entry mirrors SALT_BATCH so the kernel-cache key
     * disambiguates (a fresh JIT is needed if SALT_BATCH changes). */
    int salt_batch_env = (int)dynsize_compile_time_N(d, dev_idx);
    char defines_buf[160];
    snprintf(defines_buf, sizeof(defines_buf),
        "HASH_WORDS=4,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=APPEND_TO_HEX32,HAS_PRE_SALT=1,SALT_BATCH=%d",
        salt_batch_env);
    char build_opts_buf[200];
    snprintf(build_opts_buf, sizeof(build_opts_buf),
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1 "
        "-DGPU_TEMPLATE_HAS_PRE_SALT=1 -DSALT_BATCH=%d",
        salt_batch_env);
    d->prog_template_md5salt = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        build_opts_buf,
        defines_buf, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_md5salt(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_md5salt) return 0;
    if (!d->prog_template_md5salt) return -1;
    cl_int err;
    d->kern_template_phase0_md5salt = clCreateKernel(d->prog_template_md5salt,
                                                     "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_md5salt)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the md5salt template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_md5salt, d->dev, dev_idx, "md5salt");
    return 0;
}

/* B6 salt-axis (2026-05-06): MD5SALTPASS compile + lazy pair. Simple
 * MD5(salt || pass) — SALT_POSITION=PREPEND. */
static int gpu_opencl_template_compile_md5saltpass(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_md5saltpass) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_md5saltpass_core_str);
    const char *defines =
        "HASH_WORDS=4,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=PREPEND";
    d->prog_template_md5saltpass = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_md5saltpass(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_md5saltpass) return 0;
    if (!d->prog_template_md5saltpass) return -1;
    cl_int err;
    d->kern_template_phase0_md5saltpass = clCreateKernel(d->prog_template_md5saltpass,
                                                         "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_md5saltpass)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the md5saltpass template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_md5saltpass, d->dev, dev_idx, "md5saltpass");
    return 0;
}

/* B6.1 SHA1 fan-out (2026-05-06): SHA1SALTPASS compile + lazy pair. Simple
 * SHA1(salt || pass) — SALT_POSITION=PREPEND. Distinct cache key from
 * MD5SALTPASS (which also has PREPEND) via HASH_WORDS=5 + BASE_ALGO=sha1
 * tokens — both axes change, so kernel-cache 35/35 pairwise disambiguation
 * is preserved. */
static int gpu_opencl_template_compile_sha1saltpass(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha1saltpass) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha1saltpass_core_str);
    /* HASH_WORDS=5 (5 uint32 SHA1 state, vs MD5's 4) and BASE_ALGO=sha1
     * (per-family primitive disambiguator) are the two axes that distinguish
     * this entry's cache key from MD5SALTPASS's (which has HASH_WORDS=4 +
     * BASE_ALGO=md5; SALT_POSITION=PREPEND matches but isn't load-bearing
     * for disambiguation here). */
    const char *defines =
        "HASH_WORDS=5,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=PREPEND,BASE_ALGO=sha1";
    d->prog_template_sha1saltpass = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha1saltpass(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha1saltpass) return 0;
    if (!d->prog_template_sha1saltpass) return -1;
    cl_int err;
    d->kern_template_phase0_sha1saltpass = clCreateKernel(d->prog_template_sha1saltpass,
                                                          "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha1saltpass)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha1saltpass template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha1saltpass, d->dev, dev_idx, "sha1saltpass");
    return 0;
}

/* B6.2 SHA256 fan-out (2026-05-06): SHA256SALTPASS compile + lazy pair.
 * Simple SHA256(salt || pass) — SALT_POSITION=PREPEND. Distinct cache key
 * from SHA1SALTPASS via HASH_WORDS=8 + BASE_ALGO=sha256 tokens (both axes
 * differ). From MD5SALTPASS: HASH_WORDS=8 + BASE_ALGO=sha256 (both axes
 * differ). 36/36 pairwise disambiguation preserved. */
static int gpu_opencl_template_compile_sha256saltpass(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha256saltpass) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha256saltpass_core_str);
    /* HASH_WORDS=8 (8 uint32 SHA256 state, vs SHA1's 5 / MD5's 4) and
     * BASE_ALGO=sha256 (per-family primitive disambiguator) are the two
     * axes that distinguish this entry's cache key from both
     * SHA1SALTPASS and MD5SALTPASS. SALT_POSITION=PREPEND matches but
     * isn't load-bearing for disambiguation here. */
    const char *defines =
        "HASH_WORDS=8,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=PREPEND,BASE_ALGO=sha256";
    d->prog_template_sha256saltpass = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha256saltpass(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha256saltpass) return 0;
    if (!d->prog_template_sha256saltpass) return -1;
    cl_int err;
    d->kern_template_phase0_sha256saltpass = clCreateKernel(d->prog_template_sha256saltpass,
                                                            "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha256saltpass)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha256saltpass template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha256saltpass, d->dev, dev_idx, "sha256saltpass");
    return 0;
}

/* B6.3 SHA224 fan-out (2026-05-06): SHA224SALTPASS compile + lazy pair.
 * Simple SHA224(salt || pass) — SALT_POSITION=PREPEND. SHA224 reuses
 * the SHA256 compression primitive (sha256_block) but uses the SHA224
 * IV constants and truncates output to 7 uint32 words (28 bytes).
 * Distinct cache key from SHA256SALTPASS via HASH_WORDS=7 (vs 8) — same
 * BASE_ALGO=sha256 since the compression primitive is identical. From
 * SHA1SALTPASS: HASH_WORDS=7 + BASE_ALGO=sha256 (both axes differ).
 * From MD5SALTPASS: HASH_WORDS=7 + BASE_ALGO=sha256 (both axes differ).
 * 37/37 pairwise disambiguation preserved. */
static int gpu_opencl_template_compile_sha224saltpass(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha224saltpass) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha224saltpass_core_str);
    /* HASH_WORDS=7 (truncated SHA224 state, vs SHA256's 8) and
     * BASE_ALGO=sha256 (compression primitive — sha256_block is the
     * shared core; SHA224 differs only by IV constants and output
     * truncation, not the primitive itself). HASH_WORDS=7 is the
     * load-bearing axis here vs SHA256SALTPASS. */
    const char *defines =
        "HASH_WORDS=7,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=PREPEND,BASE_ALGO=sha256";
    d->prog_template_sha224saltpass = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha224saltpass(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha224saltpass) return 0;
    if (!d->prog_template_sha224saltpass) return -1;
    cl_int err;
    d->kern_template_phase0_sha224saltpass = clCreateKernel(d->prog_template_sha224saltpass,
                                                            "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha224saltpass)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha224saltpass template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha224saltpass, d->dev, dev_idx, "sha224saltpass");
    return 0;
}

/* B6.4 MD5PASSSALT fan-out (2026-05-06): first APPEND-shape salted variant
 * on the codegen path. defines_str disambiguates from MD5SALTPASS via
 * SALT_POSITION=APPEND (vs PREPEND); same BASE_ALGO=md5 + HASH_WORDS=4
 * axes. Same compression primitive (md5_block); only the byte-order
 * inside the M[] build at template_finalize differs (pass first, then
 * salt). 38/38 pairwise distinct defines_str preserved. */
static int gpu_opencl_template_compile_md5passsalt(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_md5passsalt) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_md5passsalt_core_str);
    /* SALT_POSITION=APPEND is the load-bearing axis here vs MD5SALTPASS
     * (PREPEND). HASH_WORDS=4 + BASE_ALGO=md5 match MD5SALTPASS exactly;
     * the kernel-cache key disambiguates only on SALT_POSITION. */
    const char *defines =
        "HASH_WORDS=4,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=APPEND,BASE_ALGO=md5";
    d->prog_template_md5passsalt = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_md5passsalt(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_md5passsalt) return 0;
    if (!d->prog_template_md5passsalt) return -1;
    cl_int err;
    d->kern_template_phase0_md5passsalt = clCreateKernel(d->prog_template_md5passsalt,
                                                         "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_md5passsalt)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the md5passsalt template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_md5passsalt, d->dev, dev_idx, "md5passsalt");
    return 0;
}

/* B6.5 SHA1PASSSALT fan-out (2026-05-06): first SHA-family APPEND-shape
 * salted variant. defines_str disambiguates from SHA1SALTPASS via
 * SALT_POSITION=APPEND (vs PREPEND); same BASE_ALGO=sha1 + HASH_WORDS=5
 * axes. Same compression primitive (sha1_block); only the byte-order
 * inside the M[] build at template_finalize differs (pass first, then
 * salt). 39/39 pairwise distinct defines_str preserved. */
static int gpu_opencl_template_compile_sha1passsalt(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha1passsalt) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha1passsalt_core_str);
    /* SALT_POSITION=APPEND is the load-bearing axis here vs SHA1SALTPASS
     * (PREPEND). HASH_WORDS=5 + BASE_ALGO=sha1 match SHA1SALTPASS exactly;
     * the kernel-cache key disambiguates only on SALT_POSITION. */
    const char *defines =
        "HASH_WORDS=5,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=APPEND,BASE_ALGO=sha1";
    d->prog_template_sha1passsalt = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha1passsalt(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha1passsalt) return 0;
    if (!d->prog_template_sha1passsalt) return -1;
    cl_int err;
    d->kern_template_phase0_sha1passsalt = clCreateKernel(d->prog_template_sha1passsalt,
                                                          "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha1passsalt)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha1passsalt template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha1passsalt, d->dev, dev_idx, "sha1passsalt");
    return 0;
}

/* B6.7 SHA256PASSSALT fan-out (2026-05-06): second SHA-family APPEND-shape
 * salted variant. Pure spec reuse — both the main template
 * (sha256_style_salted.cl.tmpl from B6.2) and the finalize fragment
 * (finalize_append_be.cl.frag from B6.5) are already shipped; codegen.py
 * routing extended to allow SHA256 + APPEND. defines_str disambiguates
 * from SHA256SALTPASS via SALT_POSITION=APPEND (vs PREPEND); same
 * BASE_ALGO=sha256 + HASH_WORDS=8 axes. From SHA1PASSSALT via
 * HASH_WORDS=8 + BASE_ALGO=sha256 (both axes differ). 40/40 pairwise
 * distinct defines_str preserved. */
static int gpu_opencl_template_compile_sha256passsalt(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha256passsalt) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha256passsalt_core_str);
    /* SALT_POSITION=APPEND is the load-bearing axis here vs SHA256SALTPASS
     * (PREPEND). HASH_WORDS=8 + BASE_ALGO=sha256 match SHA256SALTPASS
     * exactly; the kernel-cache key disambiguates only on SALT_POSITION. */
    const char *defines =
        "HASH_WORDS=8,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=APPEND,BASE_ALGO=sha256";
    d->prog_template_sha256passsalt = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha256passsalt(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha256passsalt) return 0;
    if (!d->prog_template_sha256passsalt) return -1;
    cl_int err;
    d->kern_template_phase0_sha256passsalt = clCreateKernel(d->prog_template_sha256passsalt,
                                                            "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha256passsalt)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha256passsalt template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha256passsalt, d->dev, dev_idx, "sha256passsalt");
    return 0;
}

/* B6.9 SHA512 fan-out (2026-05-06): SHA512SALTPASS compile + lazy pair.
 * Simple SHA512(salt || pass) — SALT_POSITION=PREPEND. FIRST 64-bit-state
 * salted variant on the codegen path. Distinct cache key from every other
 * salted template via HASH_BLOCK_BYTES=128 (the 128-byte block is unique
 * to the SHA-384/512 family among salted variants on the codegen path)
 * + HASH_WORDS=16 + BASE_ALGO=sha512. Authors a sibling main template
 * (sha512_style_salted.cl.tmpl) AND a sibling fragment
 * (finalize_prepend_be64.cl.frag). 44/44 pairwise distinct defines_str
 * preserved. R2 risk on gfx1201 — unsalted SHA-512 reading was 42,520 B
 * priv_mem; HARD GATE 43,024 B (3080 spill-region ceiling). */
static int gpu_opencl_template_compile_sha512saltpass(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha512saltpass) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha512saltpass_core_str);
    /* HASH_WORDS=16 + HASH_BLOCK_BYTES=128 + BASE_ALGO=sha512 — three
     * load-bearing axes, all distinct from every prior salted template.
     * HASH_BLOCK_BYTES=128 alone is unique to SHA-384/512 among salted
     * variants (every other salted core uses 64-byte blocks). */
    const char *defines =
        "HASH_WORDS=16,HASH_BLOCK_BYTES=128,HAS_SALT=1,"
        "SALT_POSITION=PREPEND,BASE_ALGO=sha512";
    d->prog_template_sha512saltpass = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha512saltpass(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha512saltpass) return 0;
    if (!d->prog_template_sha512saltpass) return -1;
    cl_int err;
    d->kern_template_phase0_sha512saltpass = clCreateKernel(d->prog_template_sha512saltpass,
                                                            "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha512saltpass)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha512saltpass template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha512saltpass, d->dev, dev_idx, "sha512saltpass");
    return 0;
}

/* B6.10 SHA512PASSSALT fan-out (2026-05-06): SHA512PASSSALT compile + lazy pair.
 * Simple SHA512(pass || salt) — SALT_POSITION=APPEND. FINAL B6 ladder step.
 * Second 64-bit-state salted variant on the codegen path; APPEND-shape sibling
 * of SHA512SALTPASS. Cache disambiguated from SHA512SALTPASS via SALT_POSITION=
 * APPEND (vs PREPEND); same BASE_ALGO=sha512 + HASH_WORDS=16 + HASH_BLOCK_BYTES=
 * 128 axes — single-axis delta. Pure spec reuse on the SHA-512 main template
 * + the new B6.10-authored finalize_append_be64.cl.frag. 45/45 pairwise
 * distinct defines_str preserved. HARD GATE 43,024 B gfx1201 priv_mem
 * (3080 spill-region ceiling); sibling SHA512SALTPASS reading was 42,032 B
 * (992 B headroom). Expected delta ~0 B (same M[16] scratch + same per-byte
 * loop body, only the byte-source branch order swaps). */
static int gpu_opencl_template_compile_sha512passsalt(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha512passsalt) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha512passsalt_core_str);
    /* HASH_WORDS=16 + HASH_BLOCK_BYTES=128 + SALT_POSITION=APPEND +
     * BASE_ALGO=sha512 — four load-bearing axes, of which only
     * SALT_POSITION differs from SHA512SALTPASS. The 128-byte block
     * remains unique to SHA-384/512 among salted variants. */
    const char *defines =
        "HASH_WORDS=16,HASH_BLOCK_BYTES=128,HAS_SALT=1,"
        "SALT_POSITION=APPEND,BASE_ALGO=sha512";
    d->prog_template_sha512passsalt = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha512passsalt(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha512passsalt) return 0;
    if (!d->prog_template_sha512passsalt) return -1;
    cl_int err;
    d->kern_template_phase0_sha512passsalt = clCreateKernel(d->prog_template_sha512passsalt,
                                                            "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha512passsalt)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha512passsalt template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha512passsalt, d->dev, dev_idx, "sha512passsalt");
    return 0;
}

/* Family E HMAC-SHA384 carrier (2026-05-08): SHA384SALTPASS-shaped carrier
 * compile + lazy pair. No JOB_SHA384SALTPASS algorithm in mdxfind; this
 * kernel carries HMAC-SHA384 (e543) + HMAC-SHA384_KPASS (e796) via the
 * algo_mode 5/6 HMAC body in finalize_prepend_be64.cl.frag (gated on
 * HASH_WORDS == 12 && algo_mode >= 5u). The mode-0 SHA384(salt||pass)
 * main body in the generated core is structurally unreachable in
 * production. Cache disambiguated from SHA512SALTPASS via HASH_WORDS=12
 * (vs 16); same BASE_ALGO=sha512 + HASH_BLOCK_BYTES=128 axes since the
 * compression primitive (sha512_block) is shared. 46/46 pairwise distinct
 * defines_str preserved. HARD GATE 43,024 B gfx1201 priv_mem (3080
 * spill-region ceiling); HMAC body adds ~+450-600 B over unsalted SHA-384
 * finalize — well under budget. */
static int gpu_opencl_template_compile_sha384saltpass(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha384saltpass) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_sha384saltpass_core_str);
    /* HASH_WORDS=12 + HASH_BLOCK_BYTES=128 + BASE_ALGO=sha512 — three
     * load-bearing axes. HASH_WORDS=12 distinguishes from SHA512SALTPASS
     * (16) and SHA512PASSSALT (16). HASH_BLOCK_BYTES=128 + BASE_ALGO=
     * sha512 keep SHA-384 in the SHA-512 family (sha512_block). */
    const char *defines =
        "HASH_WORDS=12,HASH_BLOCK_BYTES=128,HAS_SALT=1,"
        "SALT_POSITION=PREPEND,BASE_ALGO=sha512";
    d->prog_template_sha384saltpass = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha384saltpass(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha384saltpass) return 0;
    if (!d->prog_template_sha384saltpass) return -1;
    cl_int err;
    d->kern_template_phase0_sha384saltpass = clCreateKernel(d->prog_template_sha384saltpass,
                                                            "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha384saltpass)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha384saltpass template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha384saltpass, d->dev, dev_idx, "sha384saltpass");
    return 0;
}

/* Family G HMAC-RIPEMD-160 carrier (2026-05-08): RIPEMD160SALTPASS-shaped
 * carrier compile + lazy pair. No JOB_RIPEMD160SALTPASS algorithm in
 * mdxfind; this kernel carries HMAC-RMD160 (e211) + HMAC-RMD160_KPASS
 * (e798) via the algo_mode 5/6 HMAC body in finalize_prepend_rmd.cl.frag
 * (gated on HASH_WORDS == 5 && algo_mode >= 5u). The mode-0 RMD160(salt
 * ||pass) main body in the generated core is structurally unreachable in
 * production. Cache disambiguated from SHA1SALTPASS via BASE_ALGO=ripemd160
 * (vs sha1) — same HASH_WORDS=5 + HASH_BLOCK_BYTES=64 axes, but the
 * BASE_ALGO axis is load-bearing (ripemd160_block has different
 * compression and 2-arg call signature). 48/48 pairwise distinct
 * defines_str preserved. HARD GATE 43,024 B gfx1201 priv_mem (3080
 * spill-region ceiling); HMAC body adds ~+250-350 B over unsalted RMD160
 * finalize — well under budget. */
static int gpu_opencl_template_compile_ripemd160saltpass(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_ripemd160saltpass) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_ripemd160saltpass_core_str);
    /* HASH_WORDS=5 + HASH_BLOCK_BYTES=64 + BASE_ALGO=rmd160 — three
     * load-bearing axes. BASE_ALGO=rmd160 distinguishes from SHA1SALTPASS
     * (BASE_ALGO=sha1; same HASH_WORDS=5 + HASH_BLOCK_BYTES=64). The
     * compression primitive (rmd160_block, 2-arg) is distinct from
     * sha1_block (1-arg-state-pointer BE). The token is rmd160 (not
     * ripemd160) to match the actual primitive name in gpu_common.cl. */
    const char *defines =
        "HASH_WORDS=5,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=PREPEND,BASE_ALGO=rmd160";
    d->prog_template_ripemd160saltpass = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_ripemd160saltpass(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_ripemd160saltpass) return 0;
    if (!d->prog_template_ripemd160saltpass) return -1;
    cl_int err;
    d->kern_template_phase0_ripemd160saltpass = clCreateKernel(d->prog_template_ripemd160saltpass,
                                                               "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_ripemd160saltpass)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the ripemd160saltpass template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_ripemd160saltpass, d->dev, dev_idx, "ripemd160saltpass");
    return 0;
}

/* Family H HMAC-RIPEMD-320 carrier (2026-05-08): RIPEMD320SALTPASS-shaped
 * carrier compile + lazy pair. No JOB_RIPEMD320SALTPASS algorithm in
 * mdxfind; this kernel carries HMAC-RMD320 (e213) + HMAC-RMD320_KPASS
 * (e799) via the algo_mode 5/6 HMAC body in finalize_prepend_rmd.cl.frag
 * (gated on HASH_WORDS == 10 && algo_mode >= 5u). The mode-0 RMD320(salt
 * ||pass) main body in the generated core is structurally unreachable in
 * production. Cache disambiguated from RIPEMD160SALTPASS via HASH_WORDS=10
 * (vs 5) + BASE_ALGO=rmd320 (vs rmd160) — both axes load-bearing.
 * 49/49 pairwise distinct defines_str preserved. HARD GATE 43,024 B
 * gfx1201 priv_mem (3080 spill-region ceiling); HMAC body adds ~+250-450
 * B over unsalted RMD320 finalize (key_block + ipad + opad_block + M +
 * kstate[10] + istate[10] + ostate[10] uints). */
static int gpu_opencl_template_compile_ripemd320saltpass(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_ripemd320saltpass) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_ripemd320saltpass_core_str);
    /* HASH_WORDS=10 + HASH_BLOCK_BYTES=64 + BASE_ALGO=rmd320 — three
     * load-bearing axes. BASE_ALGO=rmd320 distinguishes from RIPEMD160-
     * SALTPASS (BASE_ALGO=rmd160; HASH_WORDS=5). The compression primitive
     * (rmd320_block, 2-arg) shares the call signature with rmd160_block
     * but the per-step round bodies and line/line' cross-mix accumulation
     * differ. */
    const char *defines =
        "HASH_WORDS=10,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=PREPEND,BASE_ALGO=rmd320";
    d->prog_template_ripemd320saltpass = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_ripemd320saltpass(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_ripemd320saltpass) return 0;
    if (!d->prog_template_ripemd320saltpass) return -1;
    cl_int err;
    d->kern_template_phase0_ripemd320saltpass = clCreateKernel(d->prog_template_ripemd320saltpass,
                                                               "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_ripemd320saltpass)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the ripemd320saltpass template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_ripemd320saltpass, d->dev, dev_idx, "ripemd320saltpass");
    return 0;
}

/* Family I HMAC-BLAKE2S carrier (2026-05-08): hand-written Path A sibling.
 * Single algo_mode (5); no KPASS sibling op exists for HMAC-BLAKE2S in
 * mdxfind. The kernel is built with HAS_SALT=1 + HMAC_KPASS=1 axes (cache-
 * key disambiguation from the unsalted BLAKE2S256 core). HMAC body lives
 * inline in template_finalize (not in a fragment); no codegen-tool entry.
 * R2: priv_mem reading expected within 41-43 KB band on gfx1201; HMAC body
 * adds ~+256 B over unsalted BLAKE2S finalize (key_block[64] + ipad_block
 * [320] + opad_block[96] + scratch + outer[8] + inner[8] uints in scope —
 * BLAKE2's chaining state is 8 uint32 vs RMD160's 5; comparable to Family
 * G/H reading). */
static int gpu_opencl_template_compile_hmac_blake2s(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_hmac_blake2s) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_hmac_blake2s_core_str);
    /* HASH_WORDS=8 + HASH_BLOCK_BYTES=64 + BASE_ALGO=blake2s + HAS_SALT=1
     * + HMAC_KPASS=1 — five-axis cache key. BASE_ALGO=blake2s + HMAC_KPASS=1
     * pairwise-distinguishes from every prior salted template (none use
     * blake2s + HMAC_KPASS=1). HAS_SALT=1 distinguishes from the unsalted
     * gpu_blake2s256_core.cl template (which has the same HASH_WORDS=8 +
     * HASH_BLOCK_BYTES=64 axes but no HAS_SALT). SALT_POSITION=PREPEND
     * mirrors other HMAC-* siblings even though the salt is consumed inline
     * by the HMAC body rather than concat-prepended (the SALT_POSITION axis
     * is informational at the cache layer; doesn't change kernel emission
     * for this hand-written core). */
    const char *defines =
        "HASH_WORDS=8,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=PREPEND,BASE_ALGO=blake2s,HMAC_KPASS=1";
    d->prog_template_hmac_blake2s = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_hmac_blake2s(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_hmac_blake2s) return 0;
    if (!d->prog_template_hmac_blake2s) return -1;
    cl_int err;
    d->kern_template_phase0_hmac_blake2s = clCreateKernel(d->prog_template_hmac_blake2s,
                                                          "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_hmac_blake2s)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the hmac_blake2s template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_hmac_blake2s, d->dev, dev_idx, "hmac_blake2s");
    return 0;
}

/* Family J HMAC-STREEBOG-256 carrier (2026-05-08): hand-written Path A
 * sibling. Two algo_modes: 5 = JOB_HMAC_STREEBOG256_KSALT (e838),
 * 6 = JOB_HMAC_STREEBOG256_KPASS (e837). The kernel is built with HAS_SALT=1
 * + HMAC_KSALTPASS=1 axes (cache-key disambiguation from the unsalted
 * Streebog-256 core). HMAC body lives inline in template_finalize gated
 * on algo_mode >= 5u (single branch covers both KSALT + KPASS since the
 * kernel-side math is identical; the host swaps salt vs pass via the
 * algo_mode setter and salt-Judy plumbing). R2: priv_mem reading expected
 * to be near the unsalted Streebog-256 carrier reading on GTX 1080 Pascal
 * (Streebog has 16 KB __constant SBOB_SL64 table dominating priv-mem
 * footprint; HMAC body adds ~+544 B = key_block[64] + ibuf[320] + obuf[96]
 * + inner[32] + hash[32]). Same shape as Family G/H/I — not expected to
 * bust the 43 KB gfx1201 hard gate but the Streebog-256 unsalted carrier
 * already documented elevated reading at sub-batch 5b. */
static int gpu_opencl_template_compile_hmac_streebog256(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_hmac_streebog256) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_hmac_streebog256_core_str);
    /* HASH_WORDS=8 + HASH_BLOCK_BYTES=64 + BASE_ALGO=streebog256 + HAS_SALT=1
     * + HMAC_KSALTPASS=1 — five-axis cache key. BASE_ALGO=streebog256 +
     * HMAC_KSALTPASS=1 pairwise-distinguishes from every prior salted
     * template (only this Family J core uses streebog256 + HMAC_KSALTPASS=1).
     * HAS_SALT=1 distinguishes from the unsalted gpu_streebog256_core.cl
     * template (which has the same HASH_WORDS=8 + HASH_BLOCK_BYTES=64 +
     * BASE_ALGO=streebog256 axes but no HAS_SALT). SALT_POSITION=PREPEND
     * mirrors other HMAC-* siblings even though the salt is consumed
     * inline by the HMAC body rather than concat-prepended (the
     * SALT_POSITION axis is informational at the cache layer; doesn't
     * change kernel emission for this hand-written core). */
    const char *defines =
        "HASH_WORDS=8,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=PREPEND,BASE_ALGO=streebog256,HMAC_KSALTPASS=1";
    d->prog_template_hmac_streebog256 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_hmac_streebog256(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_hmac_streebog256) return 0;
    if (!d->prog_template_hmac_streebog256) return -1;
    cl_int err;
    d->kern_template_phase0_hmac_streebog256 = clCreateKernel(d->prog_template_hmac_streebog256,
                                                              "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_hmac_streebog256)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the hmac_streebog256 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_hmac_streebog256, d->dev, dev_idx, "hmac_streebog256");
    return 0;
}

/* Family K HMAC-STREEBOG-512 carrier (2026-05-08): hand-written Path A
 * sibling at HASH_WORDS=16. Two algo_modes: 5 = JOB_HMAC_STREEBOG512_KSALT
 * (e840), 6 = JOB_HMAC_STREEBOG512_KPASS (e839). The kernel is built with
 * HAS_SALT=1 + HMAC_KSALTPASS=1 axes (cache-key disambiguation from the
 * unsalted Streebog-512 core). HMAC body lives inline in template_finalize
 * gated on algo_mode >= 5u (single branch covers both KSALT + KPASS since
 * the kernel-side math is identical; the host swaps salt vs pass via the
 * algo_mode setter and salt-Judy plumbing). R2: priv_mem reading expected
 * to be ~+352 B over Family J's HMAC-STREEBOG-256 reading on GTX 1080
 * Pascal (inner/hash are 64 bytes vs 32; obuf is 128 bytes vs 96; key/msg
 * staging unchanged). Final HMAC family in the ladder. */
static int gpu_opencl_template_compile_hmac_streebog512(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_hmac_streebog512) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_hmac_streebog512_core_str);
    /* HASH_WORDS=16 + HASH_BLOCK_BYTES=64 + BASE_ALGO=streebog512 + HAS_SALT=1
     * + HMAC_KSALTPASS=1 — five-axis cache key. BASE_ALGO=streebog512 +
     * HMAC_KSALTPASS=1 pairwise-distinguishes from every prior salted
     * template (only this Family K core uses streebog512 + HMAC_KSALTPASS=1).
     * HAS_SALT=1 distinguishes from the unsalted gpu_streebog512_core.cl
     * template (which has the same HASH_WORDS=16 + HASH_BLOCK_BYTES=64 +
     * BASE_ALGO=streebog512 axes but no HAS_SALT). SALT_POSITION=PREPEND
     * mirrors other HMAC-* siblings even though the salt is consumed
     * inline by the HMAC body rather than concat-prepended (the
     * SALT_POSITION axis is informational at the cache layer; doesn't
     * change kernel emission for this hand-written core). */
    const char *defines =
        "HASH_WORDS=16,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=PREPEND,BASE_ALGO=streebog512,HMAC_KSALTPASS=1";
    d->prog_template_hmac_streebog512 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_hmac_streebog512(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_hmac_streebog512) return 0;
    if (!d->prog_template_hmac_streebog512) return -1;
    cl_int err;
    d->kern_template_phase0_hmac_streebog512 = clCreateKernel(d->prog_template_hmac_streebog512,
                                                              "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_hmac_streebog512)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the hmac_streebog512 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_hmac_streebog512, d->dev, dev_idx, "hmac_streebog512");
    return 0;
}

/* PHPBB3 carrier (2026-05-08): hand-written Path A salted-template
 * sibling at HASH_WORDS=4 (MD5 width). Single algo_mode (the algorithm
 * is a single fixed shape; the iteration count is decoded inside the
 * kernel from salt_bytes[3], not selected via algo_mode). The kernel
 * is built with HAS_SALT=1 axis (cache-key disambiguation from MD5SALT
 * family + unsalted MD5 cores). The iterated MD5 chain lives inline in
 * template_finalize — NOT in template_iterate — so the kernel's outer
 * iter loop runs exactly once (max_iter=1 host-forced) and only the
 * FINAL state is probed (matches CPU semantics at mdxfind.c:13620
 * which has ONE checkhashbb call AFTER the inner for-loop). Mirrors
 * SHA1DRU pattern (B6.11 precedent at gpu_sha1dru_core.cl). */
static int gpu_opencl_template_compile_phpbb3(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_phpbb3) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_phpbb3_core_str);
    /* HASH_WORDS=4 + HASH_BLOCK_BYTES=64 + BASE_ALGO=phpbb3 + HAS_SALT=1 +
     * SALT_POSITION=PREPEND -- five-axis cache key. BASE_ALGO=phpbb3
     * pairwise-distinguishes from every prior salted template (only this
     * core uses BASE_ALGO=phpbb3); HAS_SALT=1 distinguishes from unsalted
     * MD5 cores (which share HASH_WORDS=4 + HASH_BLOCK_BYTES=64).
     * SALT_POSITION=PREPEND is informational at the cache layer (this
     * kernel doesn't concat-prepend the salt -- it consumes salt[4..11]
     * inline in step 1 of the chain). */
    const char *defines =
        "HASH_WORDS=4,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=PREPEND,BASE_ALGO=phpbb3";
    d->prog_template_phpbb3 = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_phpbb3(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_phpbb3) return 0;
    if (!d->prog_template_phpbb3) return -1;
    cl_int err;
    d->kern_template_phase0_phpbb3 = clCreateKernel(d->prog_template_phpbb3,
                                                    "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_phpbb3)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the phpbb3 template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_phpbb3, d->dev, dev_idx, "phpbb3");
    return 0;
}

/* MD5CRYPT carrier (2026-05-08): hand-written Path A salted-template
 * sibling at HASH_WORDS=4 (MD5 width). Single algo_mode (the algorithm
 * is a single fixed shape with FIXED 1000 iterations, vs PHPBB3's salt-
 * carried variable iter count). The kernel is built with HAS_SALT=1
 * axis (cache-key disambiguation from MD5SALT family + PHPBB3 + unsalted
 * MD5 cores). The iterated MD5 chain lives inline in template_finalize
 * -- NOT in template_iterate -- so the kernel's outer iter loop runs
 * exactly once (max_iter=1 host-forced) and only the FINAL state is
 * probed (matches CPU semantics at mdxfind.c:13071 which has ONE
 * hybrid_check call AFTER the inner for-loop). Mirrors PHPBB3 / SHA1DRU
 * pattern. */
static int gpu_opencl_template_compile_md5crypt(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_md5crypt) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_md5crypt_core_str);
    /* HASH_WORDS=4 + HASH_BLOCK_BYTES=64 + BASE_ALGO=md5crypt + HAS_SALT=1 +
     * SALT_POSITION=PREPEND -- five-axis cache key. BASE_ALGO=md5crypt
     * pairwise-distinguishes from every prior salted template (only this
     * core uses BASE_ALGO=md5crypt); HAS_SALT=1 distinguishes from unsalted
     * MD5 cores (which share HASH_WORDS=4 + HASH_BLOCK_BYTES=64).
     * SALT_POSITION=PREPEND is informational at the cache layer (this
     * kernel doesn't concat-prepend the salt -- it consumes salt_bytes
     * inline in steps 1+2+3 of the chain). */
    const char *defines =
        "HASH_WORDS=4,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=PREPEND,BASE_ALGO=md5crypt";
    d->prog_template_md5crypt = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_md5crypt(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_md5crypt) return 0;
    if (!d->prog_template_md5crypt) return -1;
    cl_int err;
    d->kern_template_phase0_md5crypt = clCreateKernel(d->prog_template_md5crypt,
                                                      "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_md5crypt)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the md5crypt template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_md5crypt, d->dev, dev_idx, "md5crypt");
    return 0;
}

/* SHA256CRYPT carrier (2026-05-08): hand-written Path A salted-template
 * sibling at HASH_WORDS=8 (SHA-256 width). Single algo_mode; the
 * algorithm is a single fixed shape with rounds count decoded INSIDE
 * the kernel from the salt prefix ("rounds=N$" optional, default 5000;
 * clamp 1000..999999999). The kernel built with HAS_SALT=1 axis (cache
 * key disambiguation from every prior salted template; only this Phase
 * 2 instance uses BASE_ALGO=sha256crypt at HASH_WORDS=8). The 5-step
 * SHA-crypt chain lives inline in template_finalize; the kernel's outer
 * iter loop runs exactly once (max_iter=1 host-forced) and only the
 * FINAL state is probed (matches CPU semantics at mdxfind.c:12290 which
 * has ONE checkhash-equivalent call AFTER the inner for-loop). Mirrors
 * PHPBB3 / SHA1DRU / MD5CRYPT pattern. Phase 2 of the Unix-crypt ladder. */
static int gpu_opencl_template_compile_sha256crypt(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha256crypt) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_shacrypt_core_str);
    /* HASH_WORDS=8 + HASH_BLOCK_BYTES=64 + BASE_ALGO=sha256crypt + HAS_SALT=1
     * + SALT_POSITION=PREPEND -- five-axis cache key. BASE_ALGO=sha256crypt
     * pairwise-distinguishes from every prior salted template at HASH_WORDS=8
     * (SHA256SALTPASS uses BASE_ALGO=sha256; SHA224SALTPASS uses HASH_WORDS=7).
     * Phase 3's SHA512CRYPT will use HASH_WORDS=16 + HASH_BLOCK_BYTES=128
     * + BASE_ALGO=sha512crypt against the SAME core source. */
    const char *defines =
        "HASH_WORDS=8,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=PREPEND,BASE_ALGO=sha256crypt";
    d->prog_template_sha256crypt = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha256crypt(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha256crypt) return 0;
    if (!d->prog_template_sha256crypt) return -1;
    cl_int err;
    d->kern_template_phase0_sha256crypt = clCreateKernel(d->prog_template_sha256crypt,
                                                         "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha256crypt)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha256crypt template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha256crypt, d->dev, dev_idx, "sha256crypt");
    return 0;
}

/* SHA512CRYPT carrier (2026-05-08): hand-written Path A salted-template
 * kernel for JOB_SHA512CRYPT (e513). 5-step glibc crypt-sha512 chain
 * (default 5000 iters; configurable via "rounds=N$" salt prefix decoded
 * INSIDE the kernel) runs INSIDE template_finalize; only the FINAL state
 * is probed (matches CPU semantics at mdxfind.c:12290 -- ONE checkhash-
 * equivalent call after the inner for-loop). Mirrors PHPBB3 / SHA1DRU /
 * MD5CRYPT / SHA256CRYPT pattern. Phase 3 of the Unix-crypt ladder.
 * Shares gpu_shacrypt_core.cl source with Phase 2 (SHA256CRYPT at
 * HASH_WORDS=8) and Phase 4 (SHA512CRYPTMD5 at HASH_WORDS=16,
 * algo_mode=1 for MD5-preprocess). */
static int gpu_opencl_template_compile_sha512crypt(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_sha512crypt) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_shacrypt_core_str);
    /* HASH_WORDS=16 + HASH_BLOCK_BYTES=128 + BASE_ALGO=sha512crypt + HAS_SALT=1
     * + SALT_POSITION=PREPEND -- five-axis cache key. BASE_ALGO=sha512crypt
     * pairwise-distinguishes from every prior salted template at HASH_WORDS=16
     * (SHA512SALTPASS uses BASE_ALGO=sha512). Phase 2's SHA256CRYPT uses
     * HASH_WORDS=8 + BASE_ALGO=sha256crypt against the SAME core source.
     * IMPORTANT: gpu_shacrypt_core.cl's #ifndef HASH_WORDS / #define
     * HASH_WORDS 8 default is for the SHA-256 case; the SHA-512 instance
     * MUST override via -DHASH_WORDS=16 + -DHASH_BLOCK_BYTES=128 in build_-
     * opts because gpu_kernel_cache_build_program_ex's `defines_str`
     * argument is used ONLY for cache-key disambiguation, NOT passed to
     * clBuildProgram as -D options. SHA384 (HASH_WORDS=12) gets its
     * default from gpu_sha384_core.cl's own #define HASH_WORDS 12.
     * SHA512SALTPASS (HASH_WORDS=16) gets its default from
     * gpu_sha512saltpass_core.cl's own #define HASH_WORDS 16. Our shared
     * core has TWO target widths (8 and 16) so we must explicitly pass
     * HASH_WORDS via build_opts for the non-default width. */
    const char *defines =
        "HASH_WORDS=16,HASH_BLOCK_BYTES=128,HAS_SALT=1,"
        "SALT_POSITION=PREPEND,BASE_ALGO=sha512crypt";
    d->prog_template_sha512crypt = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1 -DHASH_WORDS=16 -DHASH_BLOCK_BYTES=128",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_sha512crypt(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_sha512crypt) return 0;
    if (!d->prog_template_sha512crypt) return -1;
    cl_int err;
    d->kern_template_phase0_sha512crypt = clCreateKernel(d->prog_template_sha512crypt,
                                                         "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_sha512crypt)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the sha512crypt template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_sha512crypt, d->dev, dev_idx, "sha512crypt");
    return 0;
}

/* DESCRYPT carrier (2026-05-08, Unix-crypt Phase 5): hand-written Path A
 * salted-template kernel for JOB_DESCRYPT (e500). 25-iter DES Feistel
 * chain (FIXED iter count per Unix DES crypt(3) "old-style") runs INSIDE
 * template_finalize; only the FINAL state is probed. Mirrors PHPBB3 /
 * MD5CRYPT / SHA256CRYPT / SHA512CRYPT pattern at max_iter=1 forced
 * host-side. HASH_WORDS=4 (state = pre-FP (l, r) in h[0..1], h[2..3]
 * zero-pad to match the host compact-table layout). Phase 5 of the
 * Unix-crypt ladder (FINAL phase). */
/* ----------------------------------------------------------------------
 * DESCRYPT Phase 0a (2026-09-18).  ONE compile-time knob, deliberately
 * not an environment variable and not a CLI flag -- it exists so the
 * three increments can be priced separately and then left at 3.
 *
 *   0  pre-Phase-0a: __constant SP table, bit-loop PC-2, key schedule
 *      recomputed for every salt.
 *   1  + the 2 KB SP table in ONE workgroup-shared __local copy.
 *   2  + PC-2 from nibble tables built on device into the same __local
 *        block (448 more uints).
 *   3  + the key schedule hoisted out of the salt loop via
 *        GPU_TEMPLATE_HAS_PRE_SALT, which replaces the gid's salt axis
 *        with a salt_chunk axis of DESCRYPT_SALT_BATCH salts.
 *
 * Levels 1 and 2 need no host cooperation at all: the core defines
 * GPU_TEMPLATE_HAS_SHARED_LOCAL itself and its source string precedes
 * gpu_template.cl in gpu_template_sources().  Level 3 DOES, because the
 * host computes the NDRange and must divide the salt axis by the same
 * SALT_BATCH the kernel was built with -- see the salted-page recompute
 * near the `kern == d->kern_template_phase0_descrypt` arm below.
 *
 * DESCRYPT_SALT_BATCH is a plain constant, NOT dynsize_compile_time_N():
 * that servo is keyed to d->dynsize_md5salt and belongs to MD5SALT.
 * Sharing it would make two unrelated algorithms re-JIT each other. */
/* MEASURED 2026-09-18 on fpga.local (GTX 1080, driver 535.183.01), all
 * 4,096 salts of contest/history/descrypt-remaining-2026-09-18.txt, M
 * crypt/s (mdxfind's own h/s counts DES rounds, 25x this):
 *
 *   salts |   L0   |    L1   |    L2   |  L3(sb16) | L3(sb4)
 *       1 |  3.568 |   4.718 |   4.734 |    4.734  |  4.718
 *      16 | 10.908 |  38.061 |  38.061 |    9.169  | 25.416
 *     256 | 15.054 | 120.258 | 120.258 |  102.195  | 120.258
 *    4096 | 15.997 | 146.181 | 146.129 |  151.535  | 157.356
 *
 * SHIPPED LEVEL IS 1, and the two increments left off are left off for
 * reasons that are measurements, not taste:
 *
 *  - increment 2 (nibble-table PC-2) is EXACTLY NEUTRAL here -- 146.129
 *    against 146.181 -- and costs 10% on Metal.  It buys nothing and adds
 *    448 uints of __local plus an on-device table build.  Left compiled
 *    and correct; just not enabled.
 *  - increment 3 (the PRE_SALT hoist) is NOT a win on OpenCL, and the
 *    reason is structural rather than fixable by tuning: this template
 *    carries the salt on the GID, so replacing that axis with a
 *    salt_chunk axis DIVIDES THE AVAILABLE PARALLELISM BY SALT_BATCH.
 *    At 4,096 salts there is parallelism to spare and the hoist nets
 *    +3.7%; at 16 salts chunks_per_page collapses to 1, the salt axis
 *    disappears, and throughput falls 76%.  SALT_BATCH=4 recovers most
 *    of that (25.4 vs 38.1) and gains 7.6% at 4,096 -- so the sign of
 *    increment 3 depends on the salt count, and shipping it at ANY fixed
 *    SALT_BATCH trades a large loss on small salt lists for a small gain
 *    on large ones.  If it is ever wanted, the shape is a salt-count-aware
 *    SALT_BATCH chosen at JIT time (the salt count is known before the
 *    compile), not a constant.  Metal has no such tradeoff -- its
 *    template already runs the salt axis as an INNER loop -- and Metal
 *    therefore ships at level 3.  See gpu_metal.m. */
#ifndef DESCRYPT_PHASE0A_LEVEL
#define DESCRYPT_PHASE0A_LEVEL 1
#endif
#ifndef DESCRYPT_SALT_BATCH
#define DESCRYPT_SALT_BATCH    16
#endif
/* Increment 2 (the nibble-table PC-2) named separately from the level so
 * it can be switched off with 1 and 3 left on.  Follows the level unless
 * overridden; the only reason to override is a measurement. */
#ifndef DESCRYPT_PHASE0A_KS_TABLE
#define DESCRYPT_PHASE0A_KS_TABLE ((DESCRYPT_PHASE0A_LEVEL >= 2) ? 1 : 0)
#endif

static int gpu_opencl_template_compile_descrypt(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_descrypt) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_descrypt_core_str);
    /* HASH_WORDS=4 + HASH_BLOCK_BYTES=64 + BASE_ALGO=descrypt + HAS_SALT=1
     * + SALT_POSITION=PREPEND -- five-axis cache key. BASE_ALGO=descrypt
     * pairwise-distinguishes from every prior salted template at HASH_-
     * WORDS=4 (MD5SALT family uses BASE_ALGO=md5; PHPBB3 uses phpbb3;
     * MD5CRYPT uses md5crypt). The template default HASH_WORDS=4 in
     * gpu_descrypt_core.cl matches our target width, so HASH_WORDS does
     * NOT need an explicit -D in build_opts (per feedback_defines_via_-
     * build_opts.md: only NON-default widths need the -D). The build_-
     * opts pattern matches MD5CRYPT / PHPBB3 (also HASH_WORDS=4 default,
     * no -DHASH_WORDS override). */
    /* Phase 0a: the level token joins the cache key so a level change
     * re-JITs rather than reusing a program built at another level.  The
     * source-text hash would catch a .cl edit on its own, but not a host
     * -D change with the .cl untouched. */
    char defines_buf[192];
    char build_opts_buf[256];
#if DESCRYPT_PHASE0A_LEVEL >= 3
    snprintf(defines_buf, sizeof(defines_buf),
        "HASH_WORDS=4,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=PREPEND,BASE_ALGO=descrypt,"
        "PHASE0A=%d,KS_TABLE=%d,HAS_PRE_SALT=1,SALT_BATCH=%d",
        DESCRYPT_PHASE0A_LEVEL, DESCRYPT_PHASE0A_KS_TABLE,
        DESCRYPT_SALT_BATCH);
    snprintf(build_opts_buf, sizeof(build_opts_buf),
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1 "
        "-DDESCRYPT_PHASE0A=%d -DDESCRYPT_KS_TABLE=%d "
        "-DGPU_TEMPLATE_HAS_PRE_SALT=1 -DSALT_BATCH=%d",
        DESCRYPT_PHASE0A_LEVEL, DESCRYPT_PHASE0A_KS_TABLE,
        DESCRYPT_SALT_BATCH);
#else
    snprintf(defines_buf, sizeof(defines_buf),
        "HASH_WORDS=4,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=PREPEND,BASE_ALGO=descrypt,PHASE0A=%d,KS_TABLE=%d",
        DESCRYPT_PHASE0A_LEVEL, DESCRYPT_PHASE0A_KS_TABLE);
    snprintf(build_opts_buf, sizeof(build_opts_buf),
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1 "
        "-DDESCRYPT_PHASE0A=%d -DDESCRYPT_KS_TABLE=%d",
        DESCRYPT_PHASE0A_LEVEL, DESCRYPT_PHASE0A_KS_TABLE);
#endif
    const char *defines = defines_buf;
    d->prog_template_descrypt = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        build_opts_buf,
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_descrypt(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_descrypt) return 0;
    if (!d->prog_template_descrypt) return -1;
    cl_int err;
    d->kern_template_phase0_descrypt = clCreateKernel(d->prog_template_descrypt,
                                                      "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_descrypt)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the descrypt template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_descrypt, d->dev, dev_idx, "descrypt");
    return 0;
}

/* BCRYPT carrier (2026-05-08, Unix-crypt Phase 6): hand-written Path A
 * salted-template kernel for JOB_BCRYPT (e450). 2^cost Eksblowfish chain
 * (cost parsed per-salt-string at kernel entry; SIMT divergence accepted
 * per Q3 user decision) runs INSIDE template_finalize; only the FINAL
 * state is probed. Mirrors PHPBB3 / MD5CRYPT / SHA256CRYPT / SHA512CRYPT
 * / DESCRYPT pattern at max_iter=1 forced host-side. HASH_WORDS=6
 * (24-byte output as 6 LE uint32; first 4 words = 16 bytes probed against
 * compact table). Workgroup-shared __local Eksblowfish state via
 * GPU_TEMPLATE_HAS_LOCAL_BUFFER scaffold extension (4 KB per lane × 8
 * lanes = 32 KB per WG). Phase 6 of the slab-retirement ladder (final
 * major slab kernel). */
static int gpu_opencl_template_compile_bcrypt(struct gpu_device *d, int dev_idx) {
    if (d->prog_template_bcrypt) return 0;
    cl_int err = CL_SUCCESS;
    const char *sources[6];
    cl_uint nsrc = gpu_template_sources(sources, gpu_bcrypt_core_str);
    /* HASH_WORDS=6 + HASH_BLOCK_BYTES=64 + BASE_ALGO=bcrypt + HAS_SALT=1
     * + SALT_POSITION=PREPEND + GPU_TEMPLATE_HAS_LOCAL_BUFFER=1 +
     * GPU_TEMPLATE_LOCAL_BUFFER_PER_LANE=1024 + BCRYPT_WG_SIZE=8 -- eight-
     * axis cache key. BASE_ALGO=bcrypt + HASH_WORDS=6 pairwise-distinguish
     * from every prior salted template (no other algo uses HASH_WORDS=6
     * + HAS_SALT=1). Per feedback_defines_via_build_opts.md: NON-default
     * macro values MUST be passed as -D<NAME>=<value> in build_opts (the
     * defines_str is cache-key only). HASH_WORDS=6 is NOT the core's
     * default (the gpu_bcrypt_core.cl `#ifndef HASH_WORDS / #define
     * HASH_WORDS 6 / #endif` does match HASH_WORDS=6 already, but for
     * defensive consistency with the SHA512CRYPT precedent we pass it
     * explicitly via -D), so include it in build_opts.
     * GPU_TEMPLATE_HAS_LOCAL_BUFFER and GPU_TEMPLATE_LOCAL_BUFFER_PER_LANE
     * gate the gpu_template.cl scaffold's __local sbox_pool declaration +
     * 8-arg template_finalize call (only THIS carrier compile defines
     * them; all other instantiations remain byte-identical pre-Phase-6
     * per R-S1). BCRYPT_WG_SIZE pins reqd_work_group_size at kernel-
     * function scope. */
    const char *defines =
        "HASH_WORDS=6,HASH_BLOCK_BYTES=64,HAS_SALT=1,"
        "SALT_POSITION=PREPEND,BASE_ALGO=bcrypt,"
        "GPU_TEMPLATE_HAS_LOCAL_BUFFER=1,"
        "GPU_TEMPLATE_LOCAL_BUFFER_PER_LANE=1024,"
        "BCRYPT_WG_SIZE=8";
    d->prog_template_bcrypt = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, nsrc, sources,
        "-cl-std=CL1.2 -DGPU_TEMPLATE_HAS_SALT=1 "
        "-DGPU_TEMPLATE_HAS_LOCAL_BUFFER=1 "
        "-DGPU_TEMPLATE_LOCAL_BUFFER_PER_LANE=1024 "
        "-DBCRYPT_WG_SIZE=8 "
        "-DHASH_WORDS=6 -DHASH_BLOCK_BYTES=64",
        defines, &err);
    return 0;
}

static int gpu_opencl_template_kernel_lazy_bcrypt(struct gpu_device *d, int dev_idx) {
    if (d->kern_template_phase0_bcrypt) return 0;
    if (!d->prog_template_bcrypt) return -1;
    cl_int err;
    d->kern_template_phase0_bcrypt = clCreateKernel(d->prog_template_bcrypt,
                                                    "template_phase0", &err);
    if (err != CL_SUCCESS || !d->kern_template_phase0_bcrypt)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the bcrypt template (err=%d) "
                  "on device %d", err, dev_idx);
    tpl_kernel_report(d->kern_template_phase0_bcrypt, d->dev, dev_idx, "bcrypt");
    return 0;
}

/* Upload the GPU-eligible rule program to device memory. Idempotent
 * within a session — a second call replaces the prior rule set.
 *
 * rule_program: post-packrules bytecodes for each GPU-eligible rule,
 *               concatenated and NUL-separated.
 * prog_len:     total bytes including all NUL terminators.
 * rule_offset:  byte offset of each rule's bytecode within rule_program.
 * n_rules:      number of GPU-eligible rules.
 *
 * Returns 0 on success, -1 on failure. The kernel declares rule_program
 * as __constant; if prog_len exceeds the device's CL_DEVICE_MAX_-
 * CONSTANT_BUFFER_SIZE (typically 64 KB), the build/dispatch will fail —
 * callers should fall back to CPU rule expansion in that case. */
/* gpu_opencl_set_rules_ex -- the real uploader.
 *
 * `off_entries` is the number of ENTRIES in rule_offset[], which is NOT the
 * same as the number of rules: the UTF-32 path passes a table of 2 * n_rules
 * (first half byte-stream offsets, second half the UTF-32 offsets plus the two
 * capability bits) while `n_rules` keeps meaning "rules", because that is what
 * the kernel divides gid by.  Conflating them would leave the second half
 * unuploaded and every lane would read capability bits out of uninitialised
 * device memory.
 *
 * The public gpu_opencl_set_rules() below is a thin wrapper with
 * off_entries == n_rules, so mdxfind.c's call site is unchanged. */
static int gpu_opencl_set_rules_ex(int dev_idx,
    const unsigned char *rule_program, uint32_t prog_len,
    const uint32_t *rule_offset, int n_rules, int off_entries)
{
    if (!ocl_ready || dev_idx < 0 || dev_idx >= num_gpu_devs) return -1;
    if (!rule_program || prog_len == 0 || !rule_offset || n_rules <= 0) return -1;
    struct gpu_device *d = &gpu_devs[dev_idx];
    cl_int err;

    /* Don't upload rules to a disabled device. See d->device_disabled doc. */
    if (d->device_disabled) {
        GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: skipping rule program upload (device disabled)\n", dev_idx);
        return -1;
    }

    /* This backend carries the UTF-32 walker (gpu_u32_walker.cl, appended to
     * every template program under -8), so it may claim the capability.  A
     * backend that cannot run the walker must NOT -- see
     * gpu_u32_set_backend_capable. */
    gpu_u32_set_backend_capable(1);

    /* Phase E: time the rule-program + offset upload. */
    struct timespec _ru_t0, _ru_t1;
    clock_gettime(CLOCK_MONOTONIC, &_ru_t0);
    GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: rule program upload START (%.2fMB, %d rules, %d offset entries)\n",
              dev_idx, prog_len / (1024.0 * 1024), n_rules, off_entries);

    /* Grow / (re)create the rule_program buffer. __constant so the
     * kernel can take advantage of the device's constant cache.
     * Buffer is reallocated if the new program is larger than the
     * current allocation; keeping a stale buffer of the same size
     * avoids churn when callers re-upload an identical rule set.
     * Routed through create_min_buf so the synthetic-only no-rule pass
     * (mdxfind 1.380 routing for `-i5` / iter-only no-rules MD5 unsalted
     * workloads) gets a 256B-floored, zero-padded allocation rather than
     * a 1B (single NUL) buffer. NVIDIA Windows cold-JIT validates buffer
     * size at NDRange time against kernel signature; tiny buffers are
     * rejected with CL_INVALID_KERNEL_ARGS even though kernel guards
     * bound access via rule_offset[rule_idx] and rule_idx < n_rules.
     * The kernel reads rule_program[rpos] only with rpos < rule_offset
     * for valid rule_idx, so the zero-padded tail is unread by valid
     * lanes. Just (GTX 1650 Win64) bug3a 2026-05-04. */
    if (!d->b_rule_program || (size_t)prog_len > d->rule_program_cap) {
        if (d->b_rule_program) clReleaseMemObject(d->b_rule_program);
        d->b_rule_program = create_min_buf(d->ctx, d->queue,
            CL_MEM_READ_ONLY, prog_len, rule_program, &err);
        if (err != CL_SUCCESS || !d->b_rule_program) {
            fprintf(stderr, "OpenCL GPU[%d]: b_rule_program alloc failed "
                    "(prog_len=%u, err=%d)\n", dev_idx, prog_len, err);
            d->b_rule_program = NULL;
            return -1;
        }
        d->rule_program_cap = prog_len;
    } else {
        /* Reuse path: existing buffer is large enough; just rewrite
         * the prefix. The 256B floor/zero-pad already established at
         * first allocation persists across re-uploads. */
        err = clEnqueueWriteBuffer(d->queue, d->b_rule_program, CL_TRUE, 0,
                                   prog_len, rule_program, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            /* Fail-fast: rule program is uploaded once at session
             * start; a failure here means every subsequent dispatch
             * reads garbage. */
            GPU_FATAL("b_rule_program upload err=%d on dev %d (prog_len=%u)",
                      err, dev_idx, prog_len);
        }
    }
    /* Read-back probe: first 64 bytes, plus last 64 if program > 128. */
    {
        size_t head = prog_len < 64 ? prog_len : 64;
        gpu_readback_probe(dev_idx, d->queue, d->b_rule_program, 0, head,
                           rule_program, "set_rules", "b_rule_program[head]");
        if (prog_len > 128) {
            size_t off = prog_len - 64;
            gpu_readback_probe(dev_idx, d->queue, d->b_rule_program, off, 64,
                               rule_program + off, "set_rules", "b_rule_program[tail]");
        }
    }

    /* Rule offsets buffer. Same 256B-floor + zero-pad rationale as
     * b_rule_program above: synthetic-only no-rule pass has n_rules=1
     * → off_bytes=4, well below NVIDIA Windows NDRange-time minimum
     * buffer threshold. Kernel reads rule_offset[rule_idx] only when
     * rule_idx < n_rules; tail bytes unread by valid lanes. */
    size_t off_bytes = (size_t)off_entries * sizeof(uint32_t);
    if (!d->b_rule_offset || off_bytes > d->rule_offset_cap) {
        if (d->b_rule_offset) clReleaseMemObject(d->b_rule_offset);
        d->b_rule_offset = create_min_buf(d->ctx, d->queue,
            CL_MEM_READ_ONLY, off_bytes, rule_offset, &err);
        if (err != CL_SUCCESS || !d->b_rule_offset) {
            fprintf(stderr, "OpenCL GPU[%d]: b_rule_offset alloc failed (err=%d)\n",
                    dev_idx, err);
            d->b_rule_offset = NULL;
            return -1;
        }
        d->rule_offset_cap = off_bytes;
    } else {
        /* Reuse path: existing buffer large enough; rewrite prefix. */
        err = clEnqueueWriteBuffer(d->queue, d->b_rule_offset, CL_TRUE, 0,
                                   off_bytes, rule_offset, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            /* Fail-fast: rule offsets uploaded once at session start;
             * a failure here means every subsequent dispatch reads
             * garbage. */
            GPU_FATAL("b_rule_offset upload err=%d on dev %d (off_bytes=%zu)",
                      err, dev_idx, off_bytes);
        }
    }
    /* Read-back probe: first 64 bytes, plus last 64 if buffer > 128. */
    {
        size_t head = off_bytes < 64 ? off_bytes : 64;
        gpu_readback_probe(dev_idx, d->queue, d->b_rule_offset, 0, head,
                           rule_offset, "set_rules", "b_rule_offset[head]");
        if (off_bytes > 128) {
            size_t off = off_bytes - 64;
            gpu_readback_probe(dev_idx, d->queue, d->b_rule_offset, off, 64,
                               (const unsigned char *)rule_offset + off, "set_rules", "b_rule_offset[tail]");
        }
    }

    d->gpu_n_rules = n_rules;


    clock_gettime(CLOCK_MONOTONIC, &_ru_t1);
    {
        double _ru_ms = (_ru_t1.tv_sec - _ru_t0.tv_sec) * 1e3
                      + (_ru_t1.tv_nsec - _ru_t0.tv_nsec) / 1e6;
        GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: rule program upload DONE in %.2fs\n",
                  dev_idx, _ru_ms / 1e3);
    }
    return 0;
}

/* The public entry point mdxfind.c calls.  Byte-stream program, one offset
 * per rule. */
int gpu_opencl_set_rules(int dev_idx,
    const unsigned char *rule_program, uint32_t prog_len,
    const uint32_t *rule_offset, int n_rules)
{
    return gpu_opencl_set_rules_ex(dev_idx, rule_program, prog_len,
                                   rule_offset, n_rules, n_rules);
}

/* ==== UTF-32 rule program: built and uploaded at FIRST DISPATCH ========
 *
 * NOT at set_rules time, and the reason is an ordering fact that no host-side
 * test could have found.  mdxfind.c assigns `gpu_rule_slot` AFTER the
 * srl_thread_fn fan-out that calls set_rules -- launch at mdxfind.c:53462,
 * `gpu_rule_slot = slot;` at :53471 -- so at set_rules time that pointer is
 * still NULL and there is no way to map a device rule index back to its
 * Rules[] entry, which is where the rule's retained SOURCE TEXT lives.  The
 * UTF-32 stream is compiled from that source, because the byte bytecode cannot
 * be decompiled.
 *
 * First dispatch happens long after, so the map is set by then.  Found by the
 * first run on real hardware, which refused loudly rather than quietly
 * uploading a byte-only program and measuring the baseline -- exactly what the
 * fail-loud discipline is for.
 *
 * The program is built ONCE PER SESSION (identical bytes for every device,
 * and packrule32 over a large rule file is not free) and uploaded once per
 * device.
 */
static int gpu_opencl_u32_rules_lazy(struct gpu_device *d, int dev_idx)
{
    static pthread_mutex_t u32_lk = PTHREAD_MUTEX_INITIALIZER;
    static const unsigned char *u32_prog_c = NULL;
    static const uint32_t      *u32_offs_c = NULL;
    static uint32_t             u32_len    = 0;
    static int                  u32_nrules = 0;
    static int                  u32_built  = 0;

    if (d->u32_rules_uploaded) return 0;

    pthread_mutex_lock(&u32_lk);
    /* The pre-filter builds at rule-load time (that timing is what makes the
     * tier-3 membership clawback effective), so by first dispatch the program
     * normally already exists.  Ask the module for it rather than reaching into
     * its cache: there is one copy and only the module that filled it should be
     * able to hand it out. */
    if (!u32_built && gpu_u32_get_program(&u32_prog_c, &u32_len,
                                          &u32_offs_c, &u32_nrules)) {
        u32_built = 1;
        gpu_u32_dev_prog   = u32_prog_c;
        gpu_u32_dev_offs   = u32_offs_c;
        gpu_u32_dev_nrules = u32_nrules;
        fprintf(stderr,
            "GPU rule engine: UTF-32 path ON — %d device rules, program %u "
            "bytes, %d offset entries, gpu_legacy_slot_unused=%d\n",
            u32_nrules, u32_len, u32_nrules * 2, gpu_legacy_slot_unused);
    }
    if (!u32_built) {
        /* The pre-filter did not run or could not build.  That is a wiring
         * error, not a configuration: gpu_u32_active() is true, so -8 is on and
         * the backend claimed capability, and the only caller that builds the
         * program is mdxfind.c's rule-pack block. */
        pthread_mutex_unlock(&u32_lk);
        fprintf(stderr,
            "FATAL: %s:%d the UTF-32 device path is active but no rule program "
            "was built. gpu_u32_membership_prefilter() must be called from the "
            "rule-pack block, after the membership fill loop.\n",
            __FILE__, __LINE__);
        exit(1);
    }
    pthread_mutex_unlock(&u32_lk);

    /* The case tables, uploaded once per device.  Generated from
     * ../latin_case.h by gen_u32_tables.py so they cannot drift from the CPU
     * engine's table; see gpu_u32_case_host.h. */
    if (!d->b_u32_case_tab) {
        cl_int cerr;
        d->b_u32_case_tab = clCreateBuffer(d->ctx,
            CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            sizeof(gpu_u32_case_host), (void *)gpu_u32_case_host, &cerr);
        if (cerr != CL_SUCCESS || !d->b_u32_case_tab) {
            GPU_FATAL("b_u32_case_tab alloc failed (err=%d, %zu bytes) on dev %d",
                      cerr, sizeof(gpu_u32_case_host), dev_idx);
        }
    }

    if (gpu_opencl_set_rules_ex(dev_idx, u32_prog_c, u32_len, u32_offs_c,
                                u32_nrules, u32_nrules * 2) != 0) {
        fprintf(stderr,
            "FATAL: %s:%d re-upload of the combined UTF-32 rule program failed "
            "on device %d.\n", __FILE__, __LINE__, dev_idx);
        exit(1);
    }
    d->u32_rules_uploaded = 1;
    return 0;
}

/* B5 chokepoint widening (2026-05-04): single entry point that resolves
 * the appropriate per-op template kernel handle, ensuring it has been
 * compiled and instantiated lazily on this device. Replaces the 5-branch
 * if-ladder previously inlined at the dispatch_md5_rules kernel-handle
 * swap site.
 *
 * Returns the per-op template kernel for every op in the switch below.
 * There is no selector and no way to ask for a different one: the op being
 * dispatched picks the kernel. (Until 2026-09-16 an MDXFIND_GPU_TEMPLATE
 * env var could force a mismatch here, which returned NULL and left the
 * caller running the legacy MD5 kernel against non-MD5 work. It is gone.)
 *
 * Returns NULL only for an op with no template kernel; a program build or
 * kernel-create failure exits inside the helpers.  The one
 * caller treats NULL as fatal.  (Until 2026-11-15 this comment said a NULL
 * was "a degraded-but-noisy state, not a silent miscompute": the caller in
 * fact ran the legacy MD5 kernel against any op, and an NTLMH batch whose
 * template failed to build on fglrx was hashed as MD5, exit 0.)
 *
 * Per-op template handles touched (struct gpu_device fields):
 *   JOB_MD5     -> kern_template_phase0        (gpu_md5_core.cl    + gpu_template.cl)
 *   JOB_MD4     -> kern_template_phase0_md4    (gpu_md4_core.cl    + gpu_template.cl)
 *   JOB_SHA1    -> kern_template_phase0_sha1   (gpu_sha1_core.cl   + gpu_template.cl)
 *   JOB_SHA224  -> kern_template_phase0_sha224 (gpu_sha224_core.cl + gpu_template.cl)
 *   JOB_SHA256  -> kern_template_phase0_sha256 (gpu_sha256_core.cl + gpu_template.cl)
 *   JOB_SHA384  -> kern_template_phase0_sha384 (gpu_sha384_core.cl + gpu_template.cl) [B5]
 *   JOB_SHA512  -> kern_template_phase0_sha512 (gpu_sha512_core.cl + gpu_template.cl) [B5]
 *   JOB_RMD160  -> kern_template_phase0_ripemd160 (gpu_ripemd160_core.cl + gpu_template.cl) [B5 sb2]
 *   JOB_RMD320  -> kern_template_phase0_ripemd320 (gpu_ripemd320_core.cl + gpu_template.cl) [B5 sb2] */
/* The generic hx walker's template kernel for op on this device, built on
 * first use: the OpenCL dialect, then the type's generated core, as the core
 * source of an ordinary template program. The kernel cache keys on the
 * source text, so a rebuilt program is cached like any other. */
static cl_kernel gpu_hxg_kernel(struct gpu_device *d, int dev_idx, int op) {
    const char *core = gpu_hx_generic_core(op), *dia = hx_gen_dialect(HXG_OPENCL);
    const char *sources[6];
    struct hxg_slot *sl = NULL;
    char defines[64], lean[160], *src;
    size_t a, b;
    cl_uint nsrc;
    cl_int err = CL_SUCCESS;
    int i;
    for (i = 0; i < 64; i++) {
        if (d->hxg_slots[i].op == op) return d->hxg_slots[i].kern;
        if (!sl && d->hxg_slots[i].op == 0) sl = &d->hxg_slots[i];
    }
    if (!core) GPU_FATAL("op %d is not a generic hx walker type", op);
    if (!sl) GPU_FATAL("more than 64 generic hx walker types on device %d", dev_idx);
    a = strlen(dia); b = strlen(core);
    src = malloc(a + b + 1);
    if (!src) GPU_FATAL("out of memory for the generic hx core of op %d", op);
    memcpy(src, dia, a);
    memcpy(src + a, core, b + 1);
    nsrc = gpu_template_sources(sources, src);
    /* The lean common file drops the Tiger, Snefru and GOST tables; a body
     * that needs one asks for it back (GPU_COMMON_WANT_* in gpu_common.cl). */
    {
        static const char *want[][2] = {
            { "HXB_TIGER", "#define GPU_COMMON_WANT_TIGER 1\n" },
            { "HXB_SNE",   "#define GPU_COMMON_WANT_SNEFRU 1\n" },
            { "HXB_GOST",  "#define GPU_COMMON_WANT_GOST 1\n" },
        };
        int w, any = 0;
        lean[0] = 0;
        for (w = 0; w < 3; w++)
            if (strstr(core, want[w][0])) {
                if (!any) snprintf(lean, sizeof lean, "#define GPU_COMMON_LEAN 1\n");
                strncat(lean, want[w][1], sizeof lean - strlen(lean) - 1);
                any = 1;
            }
        if (any) {
            if (sources[0] != gpu_common_lean_str)
                GPU_FATAL("gpu_template_sources no longer starts with the lean define (op %d)", op);
            sources[0] = lean;
        }
    }
    snprintf(defines, sizeof defines, "HXG_OP=%d", op);
    sl->prog = gpu_kernel_cache_build_program_ex(d->ctx, d->dev, nsrc, sources,
                                                 "-cl-std=CL1.2", defines, &err);
    free(src);
    sl->kern = clCreateKernel(sl->prog, "template_phase0", &err);
    if (err != CL_SUCCESS || !sl->kern)
        GPU_FATAL("clCreateKernel(template_phase0) failed for the generic hx core of "
                  "op %d (err=%d) on device %d", op, err, dev_idx);
    tpl_kernel_report(sl->kern, d->dev, dev_idx, "hx");
    sl->op = op;
    return sl->kern;
}

static cl_kernel gpu_template_resolve_kernel(struct gpu_device *d, int dev_idx, int op) {
    if (gpu_hx_generic(op)) return gpu_hxg_kernel(d, dev_idx, op);
    switch (op) {
        case JOB_MD5:
        /* B7.7a (2026-05-07): JOB_MD5UC reuses the MD5 template kernel.
         * Iter=1 is byte-exact between MD5 and MD5UC; the UC variant
         * differs only in the inter-iter hex encoding (lowercase vs
         * uppercase) which is selected at runtime via params.algo_mode
         * (set in the algo_mode setter elsewhere in this file). The
         * gpu_md5_core.cl template_iterate branches on algo_mode to
         * pick md5_to_hex_uc vs md5_to_hex_lc. No new kernel handle. */
        case JOB_MD5UC:
            if (gpu_opencl_template_compile(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy(d, dev_idx) == 0)
                return d->kern_template_phase0;
            break;
        case JOB_MD4:
            if (gpu_opencl_template_compile_md4(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_md4(d, dev_idx) == 0)
                return d->kern_template_phase0_md4;
            break;
        case JOB_SHA1:
            if (gpu_opencl_template_compile_sha1(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha1(d, dev_idx) == 0)
                return d->kern_template_phase0_sha1;
            break;
        case JOB_SHA224:
            if (gpu_opencl_template_compile_sha224(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha224(d, dev_idx) == 0)
                return d->kern_template_phase0_sha224;
            break;
        case JOB_SHA256:
            if (gpu_opencl_template_compile_sha256(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha256(d, dev_idx) == 0)
                return d->kern_template_phase0_sha256;
            break;
        case JOB_SHA384:
            if (gpu_opencl_template_compile_sha384(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha384(d, dev_idx) == 0)
                return d->kern_template_phase0_sha384;
            break;
        case JOB_SHA512:
            if (gpu_opencl_template_compile_sha512(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha512(d, dev_idx) == 0)
                return d->kern_template_phase0_sha512;
            break;
        case JOB_RMD160:
            if (gpu_opencl_template_compile_ripemd160(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_ripemd160(d, dev_idx) == 0)
                return d->kern_template_phase0_ripemd160;
            break;
        case JOB_RMD320:
            if (gpu_opencl_template_compile_ripemd320(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_ripemd320(d, dev_idx) == 0)
                return d->kern_template_phase0_ripemd320;
            break;
        /* B5 sub-batch 3 (2026-05-06): BLAKE2 family. Three variants
         * wired (BLAKE2B-160 omitted — JOB_BLAKE2B160 is not defined in
         * mdxfind.c; would require new job-type plumbing beyond GPU work). */
        case JOB_BLAKE2S256:
            if (gpu_opencl_template_compile_blake2s256(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_blake2s256(d, dev_idx) == 0)
                return d->kern_template_phase0_blake2s256;
            break;
        case JOB_BLAKE2B256:
            if (gpu_opencl_template_compile_blake2b256(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_blake2b256(d, dev_idx) == 0)
                return d->kern_template_phase0_blake2b256;
            break;
        case JOB_BLAKE2B512:
            if (gpu_opencl_template_compile_blake2b512(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_blake2b512(d, dev_idx) == 0)
                return d->kern_template_phase0_blake2b512;
            break;
        /* B5 sub-batch 4 (2026-05-03): SHA3 / Keccak family. Eight variants;
         * sponge construction. Pairs (Keccak/SHA3 of same output size) share
         * rate + EMIT_HIT width but distinct suffix-byte literal in the core. */
        case JOB_KECCAK224:
            if (gpu_opencl_template_compile_keccak224(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_keccak224(d, dev_idx) == 0)
                return d->kern_template_phase0_keccak224;
            break;
        case JOB_KECCAK256:
            if (gpu_opencl_template_compile_keccak256(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_keccak256(d, dev_idx) == 0)
                return d->kern_template_phase0_keccak256;
            break;
        case JOB_KECCAK384:
            if (gpu_opencl_template_compile_keccak384(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_keccak384(d, dev_idx) == 0)
                return d->kern_template_phase0_keccak384;
            break;
        case JOB_KECCAK512:
            if (gpu_opencl_template_compile_keccak512(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_keccak512(d, dev_idx) == 0)
                return d->kern_template_phase0_keccak512;
            break;
        case JOB_SHA3_224:
            if (gpu_opencl_template_compile_sha3_224(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha3_224(d, dev_idx) == 0)
                return d->kern_template_phase0_sha3_224;
            break;
        case JOB_SHA3_256:
            if (gpu_opencl_template_compile_sha3_256(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha3_256(d, dev_idx) == 0)
                return d->kern_template_phase0_sha3_256;
            break;
        case JOB_SHA3_384:
            if (gpu_opencl_template_compile_sha3_384(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha3_384(d, dev_idx) == 0)
                return d->kern_template_phase0_sha3_384;
            break;
        case JOB_SHA3_512:
            if (gpu_opencl_template_compile_sha3_512(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha3_512(d, dev_idx) == 0)
                return d->kern_template_phase0_sha3_512;
            break;
        /* B5 sub-batch 5a Tier 1 (2026-05-03): SHA384RAW + SHA512RAW. */
        case JOB_SHA384RAW:
            if (gpu_opencl_template_compile_sha384raw(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha384raw(d, dev_idx) == 0)
                return d->kern_template_phase0_sha384raw;
            break;
        case JOB_SHA512RAW:
            if (gpu_opencl_template_compile_sha512raw(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha512raw(d, dev_idx) == 0)
                return d->kern_template_phase0_sha512raw;
            break;
        /* B5 sub-batch 6 Tier A (2026-05-03): MD5RAW + SHA1RAW + SHA256RAW. */
        case JOB_MD5RAW:
            if (gpu_opencl_template_compile_md5raw(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_md5raw(d, dev_idx) == 0)
                return d->kern_template_phase0_md5raw;
            break;
        case JOB_SHA1RAW:
            if (gpu_opencl_template_compile_sha1raw(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha1raw(d, dev_idx) == 0)
                return d->kern_template_phase0_sha1raw;
            break;
        case JOB_SHA256RAW:
            if (gpu_opencl_template_compile_sha256raw(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha256raw(d, dev_idx) == 0)
                return d->kern_template_phase0_sha256raw;
            break;
        /* B5 sub-batch 6 Tier C (2026-05-03): SQL5. */
        case JOB_SQL5:
            if (gpu_opencl_template_compile_sql5(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sql5(d, dev_idx) == 0)
                return d->kern_template_phase0_sql5;
            break;
        /* MD5SHA256 (e179): sha256 pre-pass + two-block MD5 finalize. */
        case JOB_MD5SHA256:
            if (gpu_opencl_template_compile_md5sha256(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_md5sha256(d, dev_idx) == 0)
                return d->kern_template_phase0_md5sha256;
            break;
        /* B6.11 SHA1DRU (2026-05-06): Drupal SHA1; first 1M-iter algo on
         * template path. 1M loop in template_finalize; max_iter=1 forced. */
        case JOB_SHA1DRU:
            if (gpu_opencl_template_compile_sha1dru(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha1dru(d, dev_idx) == 0)
                return d->kern_template_phase0_sha1dru;
            break;
        /* PHPBB3 carrier (2026-05-08): JOB_PHPBB3 (e455). Iterated MD5
         * chain INSIDE template_finalize (iter count decoded from
         * salt[3]); max_iter=1 forced host-side at the rules-engine
         * pack site so kernel's outer iter loop runs exactly once.
         * Mirrors SHA1DRU dispatch shape. */
        case JOB_PHPBB3:
            if (gpu_opencl_template_compile_phpbb3(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_phpbb3(d, dev_idx) == 0)
                return d->kern_template_phase0_phpbb3;
            break;
        /* MD5CRYPT carrier (2026-05-08): JOB_MD5CRYPT (e511). Iterated
         * MD5 chain INSIDE template_finalize (FIXED 1000 iters per BSD
         * $1$ md5crypt); max_iter=1 forced host-side at the rules-engine
         * pack site so kernel's outer iter loop runs exactly once.
         * Mirrors PHPBB3 dispatch shape. Phase 1 of the Unix-crypt
         * ladder. */
        case JOB_MD5CRYPT:
            if (gpu_opencl_template_compile_md5crypt(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_md5crypt(d, dev_idx) == 0)
                return d->kern_template_phase0_md5crypt;
            break;
        /* SHA256CRYPT carrier (2026-05-08): JOB_SHA256CRYPT (e512). 5-step
         * SHA-crypt chain INSIDE template_finalize (default 5000 rounds,
         * configurable via "rounds=N$" salt prefix). max_iter=1 forced
         * host-side at the rules-engine pack site so kernel's outer iter
         * loop runs exactly once. Mirrors MD5CRYPT dispatch shape. Phase
         * 2 of the Unix-crypt ladder. Shares gpu_shacrypt_core.cl source
         * with Phase 3 (SHA512CRYPT) and Phase 4 (SHA512CRYPTMD5). */
        case JOB_SHA256CRYPT:
            if (gpu_opencl_template_compile_sha256crypt(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha256crypt(d, dev_idx) == 0)
                return d->kern_template_phase0_sha256crypt;
            break;
        /* SHA512CRYPT carrier (2026-05-08): JOB_SHA512CRYPT (e513). 5-step
         * SHA-crypt chain INSIDE template_finalize (default 5000 rounds,
         * configurable via "rounds=N$" salt prefix). max_iter=1 forced
         * host-side at the rules-engine pack site so kernel's outer iter
         * loop runs exactly once. Mirrors SHA256CRYPT dispatch shape.
         * Phase 3 of the Unix-crypt ladder. Shares gpu_shacrypt_core.cl
         * source with Phase 2 (SHA256CRYPT at HASH_WORDS=8) and Phase 4
         * (SHA512CRYPTMD5 at HASH_WORDS=16, algo_mode=1 for MD5-pre-
         * process). SHA512CRYPTMD5 REMAINS on the slab path for now. */
        case JOB_SHA512CRYPT:
            if (gpu_opencl_template_compile_sha512crypt(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha512crypt(d, dev_idx) == 0)
                return d->kern_template_phase0_sha512crypt;
            break;
        /* SHA512CRYPTMD5 carrier (2026-05-08): JOB_SHA512CRYPTMD5 (e510)
         * REUSES the same compiled program/kernel as Phase 3 SHA512CRYPT
         * (both BASE_ALGO=sha512crypt + HASH_WORDS=16 + HAS_SALT=1 +
         * SALT_POSITION=PREPEND -- pairwise-identical cache key). The
         * MD5-preprocess of the password is performed HOST-side at
         * mdxfind.c:12256-12258 BEFORE gpu_try_pack: the 32-char MD5
         * hex of the original password is substituted into job->pass,
         * and the GPU runs the IDENTICAL SHA-512 crypt chain over the
         * 32-byte hex string. No kernel change; algo_mode stays 0u.
         * Skipping the slot/compile-helper/lazy-helper trio that an
         * algo_mode=1 kernel-side approach would require. Phase 4 of
         * the Unix-crypt ladder (final phase). */
        case JOB_SHA512CRYPTMD5:
            if (gpu_opencl_template_compile_sha512crypt(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha512crypt(d, dev_idx) == 0)
                return d->kern_template_phase0_sha512crypt;
            break;
        /* DESCRYPT carrier (2026-05-08, Unix-crypt Phase 5): JOB_DESCRYPT
         * (e500). 25-iter DES Feistel chain INSIDE template_finalize.
         * max_iter=1 forced host-side at the rules-engine pack site so
         * kernel's outer iter loop runs exactly once. Bespoke Path A core
         * (gpu_descrypt_core.cl); will NOT share with BCRYPT (BCRYPT will
         * need its own algo_modes for future variants). Phase 5 of the
         * Unix-crypt ladder (FINAL phase; Unix-crypt slab path fully
         * retired across all 5 Unix-crypt ops). */
        case JOB_DESCRYPT:
            if (gpu_opencl_template_compile_descrypt(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_descrypt(d, dev_idx) == 0)
                return d->kern_template_phase0_descrypt;
            break;
        /* BCRYPT carrier (2026-05-08, Unix-crypt Phase 6): JOB_BCRYPT (e450).
         * 2^cost Eksblowfish chain INSIDE template_finalize; cost parsed per-
         * salt-string at kernel entry (SIMT divergence accepted per Q3).
         * max_iter=1 forced host-side. Bespoke Path A core (gpu_bcrypt_core.cl);
         * will NOT share with DESCRYPT or any other algo (reserves algo_mode
         * 8-15 for future BCRYPT family variants). Compound siblings BCRYPTMD5
         * (e451) / BCRYPTSHA1 (e452) / BCRYPTSHA512 (e967) remain CPU-only
         * via gpu_op_category default fall-through; only JOB_BCRYPT singleton
         * is admitted to the rules-engine path here. Phase 6 of the slab-
         * retirement ladder (final major slab kernel). */
        case JOB_BCRYPT:
            if (gpu_opencl_template_compile_bcrypt(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_bcrypt(d, dev_idx) == 0)
                return d->kern_template_phase0_bcrypt;
            break;
        /* B7.7b MD6256 (2026-05-07): MD6-256; final M5 closure. Single-block
         * leaf compression with 14 KB A[1753] stack; per-iter probe like SQL5. */
        case JOB_MD6256:
            if (gpu_opencl_template_compile_md6256(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_md6256(d, dev_idx) == 0)
                return d->kern_template_phase0_md6256;
            break;
        /* B5 sub-batch 6 Tier B (2026-05-03): NTLMH. */
        case JOB_NTLMH:
            if (gpu_opencl_template_compile_ntlmh(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_ntlmh(d, dev_idx) == 0)
                return d->kern_template_phase0_ntlmh;
            break;
        /* B5 sub-batch 8 (2026-05-05): MD4UTF16. */
        case JOB_MD4UTF16:
            if (gpu_opencl_template_compile_md4utf16(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_md4utf16(d, dev_idx) == 0)
                return d->kern_template_phase0_md4utf16;
            break;
        /* B5 sub-batch 7 (2026-05-05): MYSQL3. */
        case JOB_MYSQL3:
            if (gpu_opencl_template_compile_mysql3(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_mysql3(d, dev_idx) == 0)
                return d->kern_template_phase0_mysql3;
            break;
        /* B5 sub-batch 6.5 (2026-05-05): WRL. */
        case JOB_WRL:
            if (gpu_opencl_template_compile_wrl(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_wrl(d, dev_idx) == 0)
                return d->kern_template_phase0_wrl;
            break;
        /* B5 sub-batch 5b retry (2026-05-06): Streebog-256 + Streebog-512. */
        case JOB_STREEBOG_32:
            if (gpu_opencl_template_compile_streebog256(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_streebog256(d, dev_idx) == 0)
                return d->kern_template_phase0_streebog256;
            break;
        case JOB_STREEBOG_64:
            if (gpu_opencl_template_compile_streebog512(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_streebog512(d, dev_idx) == 0)
                return d->kern_template_phase0_streebog512;
            break;
        /* B6 salt-axis (2026-05-06): MD5SALT + MD5SALTPASS — first two
         * salted variants on the unified template path. The kernel that
         * comes back from these arms has signature 19 (16 unsalted + 3
         * salt args appended under #ifdef GPU_TEMPLATE_HAS_SALT in
         * gpu_template.cl). The dispatcher's SETARG block detects this
         * via kern_is_salted_template and binds the extra args. */
        /* B6.6 (2026-05-06): JOB_MD5SALT family — 4 algorithms share the
         * SAME kernel via params.algo_mode runtime flag. e31 MD5SALT (mode 0),
         * e350 MD5UCSALT (mode 1), e541 MD5revMD5SALT (mode 2), e542
         * MD5sub8_24SALT (mode 3). All resolve to kern_template_phase0_md5salt;
         * the inner-digest hex encoding step in finalize_append_to_hex32.cl.frag
         * branches on params.algo_mode. No new GPU_TEMPLATE_* enums; no new
         * specs.py entries. CPU reference: mdxfind.c:22055-22072.
         * B6.8 (2026-05-06): JOB_MD5_MD5SALTMD5PASS joins as algo_mode=4.
         * MD5(hex32(MD5(salt)) || hex32(MD5(pass))) — outer MD5 over a
         * 64-byte intermediate; salt-hex is pre-computed by the host
         * (saltsnap[].hashsalt) and packed into salt_buf via
         * gpujob_opencl.c gpu_pack_salts(use_hashsalt=1). CPU reference:
         * mdxfind.c:17027-17075. Templated count remains 43 — no new
         * GPU_TEMPLATE_* enum value. */
        case JOB_MD5SALT:
        case JOB_MD5UCSALT:
        case JOB_MD5revMD5SALT:
        case JOB_MD5sub8_24SALT:
        case JOB_MD5MD5SALT:      /* e347: algo_mode 7 (2026-11-13) */
        case JOB_MD5_MD5SALTMD5PASS:
        /* Family A (2026-05-07): JOB_HMAC_MD5 (e214) + JOB_HMAC_MD5_KPASS
         * (e792) join the SAME GPU template kernel as e31 MD5SALT via
         * params.algo_mode = 5 / 6. The HMAC body branches at the top of
         * template_finalize and returns early — bypasses the double-MD5
         * chain entirely. No new GPU_TEMPLATE_* enum value; cache key is
         * disambiguated by params.algo_mode at host pack time. */
        case JOB_HMAC_MD5:
        case JOB_HMAC_MD5_KPASS:
            if (gpu_opencl_template_compile_md5salt(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_md5salt(d, dev_idx) == 0)
                return d->kern_template_phase0_md5salt;
            break;
        case JOB_MD5SALTPASS:
            if (gpu_opencl_template_compile_md5saltpass(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_md5saltpass(d, dev_idx) == 0)
                return d->kern_template_phase0_md5saltpass;
            break;
        /* B6.1 SHA1 fan-out (2026-05-06): SHA1SALTPASS — first SHA-family
         * salted variant. Same 19-arg kernel signature as MD5SALTPASS
         * (16 unsalted + 3 salt args under #ifdef GPU_TEMPLATE_HAS_SALT).
         * Family B (2026-05-07): JOB_HMAC_SHA1 (e215) + JOB_HMAC_SHA1_KPASS
         * (e793) join the SAME GPU template kernel as e385 SHA1SALTPASS via
         * params.algo_mode = 5 / 6. The HMAC body branches at the top of
         * template_finalize (gated on HASH_WORDS == 5) and returns early —
         * bypasses the SHA1(salt||pass) chain entirely. No new GPU_TEMPLATE_*
         * enum value; cache key is disambiguated by params.algo_mode at
         * host pack time. */
        case JOB_SHA1SALTPASS:
        case JOB_HMAC_SHA1:
        case JOB_HMAC_SHA1_KPASS:
            if (gpu_opencl_template_compile_sha1saltpass(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha1saltpass(d, dev_idx) == 0)
                return d->kern_template_phase0_sha1saltpass;
            break;
        /* B6.2 SHA256 fan-out (2026-05-06): SHA256SALTPASS — second SHA-family
         * salted variant. Same 19-arg kernel signature; cache disambiguated
         * from SHA1SALTPASS / MD5SALTPASS via HASH_WORDS=8 + BASE_ALGO=sha256
         * tokens.
         * Family D (2026-05-08): JOB_HMAC_SHA256 (e217) + JOB_HMAC_SHA256_KPASS
         * (e795) join the SAME GPU template kernel as e412 SHA256SALTPASS via
         * params.algo_mode = 5 / 6. The HMAC body branches at the top of
         * template_finalize (gated on RUNTIME `if (HASH_WORDS == 8 && algo_-
         * mode >= 5u)`, NEVER `#if HASH_WORDS == 8` — see prominent comment
         * in finalize_prepend_be.cl.frag) and returns early — bypasses the
         * SHA256(salt||pass) chain entirely. No new GPU_TEMPLATE_* enum
         * value; cache key is disambiguated by params.algo_mode at host
         * pack time. Mirrors Family A/B/C/E/F/G/H/J/K pattern. Final HMAC
         * family in the ladder. */
        case JOB_SHA256SALTPASS:
        case JOB_HMAC_SHA256:
        case JOB_HMAC_SHA256_KPASS:
            if (gpu_opencl_template_compile_sha256saltpass(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha256saltpass(d, dev_idx) == 0)
                return d->kern_template_phase0_sha256saltpass;
            break;
        /* B6.3 SHA224 fan-out (2026-05-06): SHA224SALTPASS — third SHA-family
         * salted variant. Same 19-arg kernel signature; cache disambiguated
         * from SHA256SALTPASS via HASH_WORDS=7 (vs 8) — same BASE_ALGO=sha256
         * since the compression primitive is identical (sha256_block).
         * Family C (2026-05-07): JOB_HMAC_SHA224 (e216) + JOB_HMAC_SHA224_KPASS
         * (e794) join the SAME GPU template kernel as e832 SHA224SALTPASS via
         * params.algo_mode = 5 / 6. The HMAC body branches at the top of
         * template_finalize (gated on HASH_WORDS == 7) and returns early —
         * bypasses the SHA224(salt||pass) chain entirely. No new GPU_TEMPLATE_*
         * enum value; cache key is disambiguated by params.algo_mode at
         * host pack time. Mirrors Family A and Family B pattern. */
        case JOB_SHA224SALTPASS:
        case JOB_HMAC_SHA224:
        case JOB_HMAC_SHA224_KPASS:
            if (gpu_opencl_template_compile_sha224saltpass(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha224saltpass(d, dev_idx) == 0)
                return d->kern_template_phase0_sha224saltpass;
            break;
        /* B6.4 MD5PASSSALT fan-out (2026-05-06): MD5PASSSALT — first
         * APPEND-shape salted variant. Same 19-arg kernel signature;
         * cache disambiguated from MD5SALTPASS via SALT_POSITION=APPEND
         * (vs PREPEND) — same BASE_ALGO=md5 + HASH_WORDS=4. */
        case JOB_MD5PASSSALT:
            if (gpu_opencl_template_compile_md5passsalt(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_md5passsalt(d, dev_idx) == 0)
                return d->kern_template_phase0_md5passsalt;
            break;
        /* B6.5 SHA1PASSSALT fan-out (2026-05-06): SHA1PASSSALT — first
         * SHA-family APPEND-shape salted variant. Same 19-arg kernel
         * signature; cache disambiguated from SHA1SALTPASS via SALT_-
         * POSITION=APPEND (vs PREPEND) — same BASE_ALGO=sha1 +
         * HASH_WORDS=5. */
        case JOB_SHA1PASSSALT:
        case JOB_SHA1PASSUSERPASSUSER:  /* e1063: same kernel, algo_mode 1 */
            if (gpu_opencl_template_compile_sha1passsalt(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha1passsalt(d, dev_idx) == 0)
                return d->kern_template_phase0_sha1passsalt;
            break;
        /* B6.7 SHA256PASSSALT fan-out (2026-05-06): SHA256PASSSALT — second
         * SHA-family APPEND-shape salted variant. Same 19-arg kernel
         * signature; cache disambiguated from SHA256SALTPASS via
         * SALT_POSITION=APPEND (vs PREPEND) — same BASE_ALGO=sha256 +
         * HASH_WORDS=8. */
        case JOB_SHA256PASSSALT:
            if (gpu_opencl_template_compile_sha256passsalt(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha256passsalt(d, dev_idx) == 0)
                return d->kern_template_phase0_sha256passsalt;
            break;
        /* B6.9 SHA512 fan-out (2026-05-06): SHA512SALTPASS — first 64-bit-
         * state salted variant. Same 19-arg kernel signature; cache
         * disambiguated from every other salted template via
         * HASH_BLOCK_BYTES=128 (unique among salted variants on the
         * codegen path) + HASH_WORDS=16 + BASE_ALGO=sha512.
         * Family F (2026-05-08): JOB_HMAC_SHA512 (e218) + JOB_HMAC_SHA512_KPASS
         * (e797) join the SAME GPU template kernel as e388 SHA512SALTPASS via
         * params.algo_mode = 5 / 6. The HMAC body branches at the top of
         * template_finalize (gated on HASH_WORDS == 16 in finalize_prepend_-
         * be64.cl.frag) and returns early — bypasses the SHA512(salt||pass)
         * chain entirely. No new GPU_TEMPLATE_* enum value; cache key is
         * disambiguated from SHA384SALTPASS carrier by HASH_WORDS=16 (vs 12).
         * Mirrors Family E pattern. */
        case JOB_SHA512SALTPASS:
        case JOB_HMAC_SHA512:
        case JOB_HMAC_SHA512_KPASS:
            if (gpu_opencl_template_compile_sha512saltpass(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha512saltpass(d, dev_idx) == 0)
                return d->kern_template_phase0_sha512saltpass;
            break;
        /* B6.10 SHA512PASSSALT fan-out (2026-05-06): SHA512PASSSALT — second
         * 64-bit-state salted variant; APPEND-shape sibling of SHA512SALTPASS.
         * FINAL B6 ladder step. Same 19-arg kernel signature; cache
         * disambiguated from SHA512SALTPASS via SALT_POSITION=APPEND
         * (vs PREPEND); same BASE_ALGO=sha512 + HASH_WORDS=16 +
         * HASH_BLOCK_BYTES=128 axes — single-axis delta. */
        case JOB_SHA512PASSSALT:
            if (gpu_opencl_template_compile_sha512passsalt(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha512passsalt(d, dev_idx) == 0)
                return d->kern_template_phase0_sha512passsalt;
            break;
        /* Family E HMAC-SHA384 carrier (2026-05-08): JOB_HMAC_SHA384 (e543) +
         * JOB_HMAC_SHA384_KPASS (e796) resolve to the SHA384SALTPASS-shaped
         * carrier kernel via params.algo_mode = 5 / 6. The HMAC body branches
         * at the top of template_finalize (gated on HASH_WORDS == 12) and
         * returns early. There is no production JOB_SHA384SALTPASS dispatch;
         * mode-0 of this kernel is dead in production. Cache key is
         * disambiguated from SHA512SALTPASS / SHA512PASSSALT via HASH_WORDS=12
         * (vs 16) — same BASE_ALGO=sha512 + HASH_BLOCK_BYTES=128 axes. */
        /* e812 SHA384SALTPASS reaches mode 0 of this same carrier: algo_mode
         * defaults to 0 (params are memset before the chain), and the kernel's
         * own header notes the SHA-384(salt||pass) body is "reachable only via
         * algo_mode<5 which the host never sets". It is set now. */
        case JOB_SHA384SALTPASS:
        case JOB_HMAC_SHA384:
        case JOB_HMAC_SHA384_KPASS:
            if (gpu_opencl_template_compile_sha384saltpass(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_sha384saltpass(d, dev_idx) == 0)
                return d->kern_template_phase0_sha384saltpass;
            break;
        /* Family G HMAC-RIPEMD-160 carrier (2026-05-08): JOB_HMAC_RMD160 (e211)
         * + JOB_HMAC_RMD160_KPASS (e798) resolve to the RIPEMD160SALTPASS-
         * shaped carrier kernel via params.algo_mode = 5 / 6. The HMAC body
         * branches at the top of template_finalize (gated on HASH_WORDS == 5
         * in finalize_prepend_rmd.cl.frag) and returns early. There is no
         * production JOB_RIPEMD160SALTPASS dispatch; mode-0 of this kernel
         * is dead in production. Cache key is disambiguated from
         * SHA1SALTPASS via BASE_ALGO=ripemd160 (vs sha1) — same HASH_WORDS=5
         * + HASH_BLOCK_BYTES=64 axes. */
        case JOB_HMAC_RMD160:
        case JOB_HMAC_RMD160_KPASS:
            if (gpu_opencl_template_compile_ripemd160saltpass(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_ripemd160saltpass(d, dev_idx) == 0)
                return d->kern_template_phase0_ripemd160saltpass;
            break;
        /* Family H HMAC-RIPEMD-320 carrier (2026-05-08): JOB_HMAC_RMD320 (e213)
         * + JOB_HMAC_RMD320_KPASS (e799) resolve to the RIPEMD320SALTPASS-
         * shaped carrier kernel via params.algo_mode = 5 / 6. The HMAC body
         * branches at the top of template_finalize (gated on HASH_WORDS == 10
         * in finalize_prepend_rmd.cl.frag) and returns early. There is no
         * production JOB_RIPEMD320SALTPASS dispatch; mode-0 of this kernel
         * is dead in production. Cache key is disambiguated from
         * RIPEMD160SALTPASS via HASH_WORDS=10 (vs 5) + BASE_ALGO=rmd320
         * (vs rmd160). */
        case JOB_HMAC_RMD320:
        case JOB_HMAC_RMD320_KPASS:
            if (gpu_opencl_template_compile_ripemd320saltpass(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_ripemd320saltpass(d, dev_idx) == 0)
                return d->kern_template_phase0_ripemd320saltpass;
            break;
        /* Family I HMAC-BLAKE2S carrier (2026-05-08): JOB_HMAC_BLAKE2S (e828)
         * resolves to a hand-written Path A salted-template kernel. Single
         * algo_mode (5); no KPASS sibling op. The HMAC body lives inline in
         * template_finalize (gated on algo_mode == 5u in
         * gpu_hmac_blake2s_core.cl) and returns early. There is no production
         * JOB_BLAKE2SSALTPASS dispatch; mode-0 of this kernel is dead in
         * production. Cache key disambiguated from BLAKE2S256 unsalted via
         * HAS_SALT=1 + HMAC_KPASS=1 axes (absent in unsalted defines_str). */
        case JOB_HMAC_BLAKE2S:
            if (gpu_opencl_template_compile_hmac_blake2s(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_hmac_blake2s(d, dev_idx) == 0)
                return d->kern_template_phase0_hmac_blake2s;
            break;
        /* Family J HMAC-STREEBOG-256 carrier (2026-05-08): JOB_HMAC_STREEBOG256_-
         * KSALT (e838) + JOB_HMAC_STREEBOG256_KPASS (e837) resolve to the
         * hand-written Path A salted-template kernel via params.algo_mode
         * = 5 / 6 (collapsed to a single >=5u branch in the kernel since
         * the math is identical; the host's salt-Judy plumbing distinguishes
         * the two by routing Typeuser vs Typesalt as the salt buffer).
         * The HMAC body branches at the top of template_finalize (gated on
         * algo_mode >= 5u inline in gpu_hmac_streebog256_core.cl — NOT in
         * a fragment; Path A keeps the core self-contained) and returns
         * early. There is no production JOB_STREEBOG256SALTPASS dispatch;
         * mode-0 of this kernel is dead in production. Cache key
         * disambiguated from STREEBOG-256 unsalted (gpu_streebog256_core_str)
         * via HAS_SALT=1 + HMAC_KSALTPASS=1 axes (absent in unsalted
         * defines_str). */
        case JOB_HMAC_STREEBOG256_KSALT:
        case JOB_HMAC_STREEBOG256_KPASS:
            if (gpu_opencl_template_compile_hmac_streebog256(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_hmac_streebog256(d, dev_idx) == 0)
                return d->kern_template_phase0_hmac_streebog256;
            break;
        /* Family K HMAC-STREEBOG-512 carrier (2026-05-08): JOB_HMAC_STREEBOG512_-
         * KSALT (e840) + JOB_HMAC_STREEBOG512_KPASS (e839) resolve to the
         * hand-written Path A salted-template kernel via params.algo_mode
         * = 5 / 6 (collapsed to a single >=5u branch in the kernel since
         * the math is identical; the host's salt-Judy plumbing distinguishes
         * the two by routing Typesalt as the salt buffer for both ops -
         * mirrors Family J pattern since both KSALT and KPASS have
         * TYPEOPT_NEEDSALT). The HMAC body branches at the top of
         * template_finalize (gated on algo_mode >= 5u inline in
         * gpu_hmac_streebog512_core.cl - NOT in a fragment; Path A keeps
         * the core self-contained) and returns early. There is no
         * production JOB_STREEBOG512SALTPASS dispatch; mode-0 of this
         * kernel is dead in production. Cache key disambiguated from
         * STREEBOG-512 unsalted (gpu_streebog512_core_str) via HAS_SALT=1 +
         * HMAC_KSALTPASS=1 axes (absent in unsalted defines_str), and
         * from Family J HMAC-STREEBOG-256 via HASH_WORDS=16 vs 8. Final
         * HMAC family in the ladder. */
        case JOB_HMAC_STREEBOG512_KSALT:
        case JOB_HMAC_STREEBOG512_KPASS:
            if (gpu_opencl_template_compile_hmac_streebog512(d, dev_idx) == 0 &&
                gpu_opencl_template_kernel_lazy_hmac_streebog512(d, dev_idx) == 0)
                return d->kern_template_phase0_hmac_streebog512;
            break;
        default:
            break;
    }
    return NULL;
}


/* ======================================================================
 * Two-kernel pipeline prototype — Phase 4, 2026-05-19.
 * Deliverable 2: Kernel A + B program builds.
 * Deliverable 3: Gate 6 register-pressure probe.
 * Deliverable 4: Sibling dispatch entry point.
 *
 * ALL THREE FUNCTIONS were gated behind an MDXFIND_KERNEL_B_PROTO env var,
 * which is gone as of 2026-09-16 (this file no longer reads it).  They return
 * early without touching any existing GPU state, exactly as the unset case
 * always did, so existing paths are bit-for-bit unchanged.
 * ====================================================================== */

/* Phase 4 sub-phase 4a.3 (2026-05-22): KERNELB_PRIV_MEM_CAP + Gate 6
 * soft-gate probe removed. The probe targeted the now-deleted legacy
 * hand-written kernel B (gpu_kernelb_md5md5salt_nocache.cl) so the
 * code-on-the-other-side-of-the-cap could fall back to template_phase0.
 * Now that codegen kernel B is the only OpenCL path for JOB_MD5MD5SALT,
 * any register-pressure failure surfaces as a JIT/dispatch FATAL via
 * the standard external-failure path. If pressure introspection is
 * wanted in the future, add fresh fields and probe
 * kern_kernel_b_codegen inside gpu_opencl_kernelb_codegen_kernel. */

/* Deliverable 2: Lazy-build the kernel A1 (cand_rules_phase0) program.
 *
 * Phase 4 sub-phase 4a.3 (2026-05-22): the kernel B build half was
 * removed along with the hand-written gpu_kernelb_md5md5salt_nocache.cl
 * source; production kernel B is now built on demand by
 * gpu_opencl_kernelb_codegen_kernel. This function now builds A1 only.
 * All failures FATAL (feedback_external_failures_are_fatal.md): the
 * build error prints the build log and exit(1).
 *
 * Returns 0 on success. The historical "-1 soft-gate" return path was
 * tied to Gate 6 and is gone — there is no soft-gate fallback for the
 * codegen kernel B; failures FATAL on the codegen side. */
static int gpu_opencl_kernelb_build_prog(struct gpu_device *d, int dev_idx)
{
    if (d->prog_kernel_a)
        return 0;  /* already built */

    cl_int err = CL_SUCCESS;

    /* ---- Kernel A1 (rules-only) + common: cand_rules_phase0 entry point ---- */
    if (!d->prog_kernel_a) {
        /* Kernel A1's sources.  Under `-8` the shared byte walker
         * (gpu_md5_rules.cl) and the UTF-32 walker are inserted BEFORE
         * gpu_kernel_a_rules.cl, and the kernel file's own private copy of the
         * opcode table / case_flip_mask / apply_rule is preprocessed out by
         * GPU_U32_WALKER_PRESENT -- see the note above region A there.  The
         * substitution is byte-exact: the three OpenCL copies of that span are
         * code-identical once comments are stripped.
         *
         * Order is load-bearing and is why the shared copy has to come in at
         * all: u32_run_pair() calls apply_rule(), and gpu_template.cl-style
         * source ordering cannot put the walker between apply_rule and a
         * kernel that live in the SAME file. */
        const char *sources_a[5] = {
            gpu_common_lean_str,     /* see gpu_template_sources() */
            gpu_common_str,
            gpu_kernel_a_rules_str,  /* Phase 1a A1: renamed source */
            NULL, NULL
        };
        cl_uint nsrc_a = 3;
        if (gpu_u32_active()) {
            sources_a[2] = gpu_md5_rules_str;
            sources_a[3] = gpu_u32_walker_str;
            sources_a[4] = gpu_kernel_a_rules_str;
            nsrc_a = 5;
        }
        char opts_buf[320];
        char key_buf[320];
        /* One build: the PROFILE_VARIANT timing stubs and the Knob G uint4
         * writes it used to select between were removed 2026-11-14. */
        snprintf(opts_buf, sizeof(opts_buf),
            "-cl-std=CL1.2 -DKERNEL_A_VARIANT=1");
        snprintf(key_buf, sizeof(key_buf),
            "KERNEL_A_VARIANT=1,SLOTLEN=2");
        if (gpu_u32_active()) {
            /* The source list is part of the cache key, but make the `-8`
             * shape explicit in the key text too: a byte-mode run and a `-8`
             * run of the same build must never share a kernel-A binary. */
            size_t kl = strlen(key_buf);
            snprintf(key_buf + kl, sizeof(key_buf) - kl, ",U32=1");
        }
        const char *opts = opts_buf;
        const char *key  = key_buf;
        d->prog_kernel_a = gpu_kernel_cache_build_program_ex(
            d->ctx, d->dev, nsrc_a, sources_a,
            opts, key, &err);
        d->kern_kernel_a_rules = clCreateKernel(d->prog_kernel_a,
                                                "cand_rules_phase0", &err);
        if (err != CL_SUCCESS || !d->kern_kernel_a_rules) {
            fprintf(stderr,
                "FATAL: %s:%d OpenCL GPU[%d]: clCreateKernel(cand_rules_phase0) "
                "failed (err=%d)\n",
                __FILE__, __LINE__, dev_idx, err);
            exit(1);
        }
    }

    /* Phase 4 sub-phase 4a.3 (2026-05-22): the legacy hand-written kernel
     * B build block (gpu_kernelb_md5md5salt_nocache.cl + Gate 6 soft-gate
     * register-pressure probe) was removed here. The hand-written kernel
     * was retired with its source file from the working tree; the
     * codegen-emitted kernelb_hx_e347_phase0 is now the only OpenCL path
     * for JOB_MD5MD5SALT and is built on demand by
     * gpu_opencl_kernelb_codegen_kernel. RCS history of the deleted
     * sources retained at gpu/RCS/gpu_kernelb_md5md5salt_nocache*.cl,v
     * and *_str.h,v. */

    return 0;
}

/* gpu_opencl_kernelb_ensure_proto_bufs — allocate (or grow) the three
 * per-device buffers used by the proto dispatch: b_proto_packed_buf,
 * b_proto_chunk_index, b_proto_kernelA_state.
 *
 * RETURNS 0 on success. Any allocation failure is FATAL per
 * feedback_external_failures_are_fatal.md.
 *
 * Buffer discipline (feedback_hashcat_host_buffer_pattern.md):
 *   - calloc() host buffer first, then CL_MEM_USE_HOST_PTR + sync write.
 *   - create_min_buf() enforces MIN_BUFFER_BYTES floor for all three.
 *   - No VirtualLock/mlock (driver handles pinning internally).
 *   - No hardcoded literals (feedback_min_buffer_bytes_discipline.md). */
static int gpu_opencl_kernelb_ensure_proto_bufs(
        struct gpu_device *d, int dev_idx,
        size_t need_packed_bytes,   /* worst-case b_proto_packed_buf size */
        size_t need_index_slots)    /* worst-case number of candidate slots */
{
    cl_int err;
    size_t need_index_bytes = need_index_slots * sizeof(uint32_t);

    /* b_proto_packed_buf: grow if needed */
    if (!d->b_proto_packed_buf || need_packed_bytes > d->b_proto_packed_cap) {
        if (d->b_proto_packed_buf) clReleaseMemObject(d->b_proto_packed_buf);
        /* Alloc: READ_WRITE (kernel A writes, kernel B reads). No host_data.
         * Zeroed via the create_min_buf path (host_data=NULL). */
        d->b_proto_packed_buf = create_min_buf(d->ctx, d->queue,
            CL_MEM_READ_WRITE, need_packed_bytes,
            NULL, &err);
        if (!d->b_proto_packed_buf || err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d OpenCL GPU[%d]: b_proto_packed_buf alloc "
                "(%zu bytes) failed (err=%d)\n",
                __FILE__, __LINE__, dev_idx, need_packed_bytes, err);
            exit(1);
        }
        d->b_proto_packed_cap = need_packed_bytes;
    }

    /* b_proto_chunk_index: grow if needed */
    if (!d->b_proto_chunk_index || need_index_bytes > d->b_proto_index_cap) {
        if (d->b_proto_chunk_index) clReleaseMemObject(d->b_proto_chunk_index);
        d->b_proto_chunk_index = create_min_buf(d->ctx, d->queue,
            CL_MEM_READ_WRITE, need_index_bytes,
            NULL, &err);
        if (!d->b_proto_chunk_index || err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d OpenCL GPU[%d]: b_proto_chunk_index alloc "
                "(%zu bytes) failed (err=%d)\n",
                __FILE__, __LINE__, dev_idx, need_index_bytes, err);
            exit(1);
        }
        d->b_proto_index_cap = need_index_bytes;
    }

    /* b_proto_kernelA_state: 12 bytes (3 uints), fixed size.
     * Allocate once; zero before each dispatch (below in dispatch fn).
     * Uses calloc + USE_HOST_PTR pattern per hashcat discipline. */
    if (!d->b_proto_kernelA_state) {
        size_t state_bytes = 3u * sizeof(uint32_t);  /* 12 bytes */
        if (!d->h_proto_kernelA_state) {
            d->h_proto_kernelA_state = calloc(1, state_bytes < MIN_BUFFER_BYTES
                                              ? MIN_BUFFER_BYTES : state_bytes);
            if (!d->h_proto_kernelA_state) {
                fprintf(stderr,
                    "FATAL: %s:%d OpenCL GPU[%d]: h_proto_kernelA_state calloc failed\n",
                    __FILE__, __LINE__, dev_idx);
                exit(1);
            }
        }
        d->b_proto_kernelA_state = create_min_buf(d->ctx, d->queue,
            CL_MEM_READ_WRITE, state_bytes,
            NULL, &err);
        if (!d->b_proto_kernelA_state || err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d OpenCL GPU[%d]: b_proto_kernelA_state alloc failed (err=%d)\n",
                __FILE__, __LINE__, dev_idx, err);
            exit(1);
        }
    }

    return 0;
}

/* gpu_opencl_hx_codegen_enabled — Phase 4 sub-phase 4a.1 (2026-05-21)
 * D13.3.a opt-out accessor.
 *
 * Phase 4 sub-phase 4a.3 (2026-05-22): the hand-written kernel B fall-
 * back path has been deleted from the source tree, so MDXFIND_HX_CODEGEN
 * does NOT actually select between codegen and a legacy kernel anymore;
 * codegen is the only OpenCL path for JOB_MD5MD5SALT. The accessor is
 * preserved so the dispatcher can detect a stale MDXFIND_HX_CODEGEN=0
 * environment and emit a FATAL deprecation message rather than silently
 * change behavior. Returns 1 when the env is unset or anything other
 * than the literal string "0"; returns 0 when MDXFIND_HX_CODEGEN=0. */
int gpu_opencl_hx_codegen_enabled(void)
{
    return 1;   /* hx codegen is always on; MDXFIND_HX_CODEGEN=0 used to disable */
}

/* gpu_experiment_rules_codegen_md5_enabled REMOVED 2026-05-31 by
 * project_codegen_auto_dispatch_spec_2026-05-31.md (D1.c: retire user-
 * visible env flag entirely; add MDXFIND_GPU_BACKEND={auto|legacy|
 * codegen} as developer/test FORCE override; preserve a 1-version
 * deprecation WARNING shim for MDXFIND_EXPERIMENT_RULES_CODEGEN_MD5).
 *
 * The auto-dispatcher (gpu/codegen_auto_dispatch.c) replaces this
 * accessor at the route gate (gpu/gpujob_opencl.c) AND at the proto
 * dispatcher admission predicate (further down this file). The
 * deprecation shim is in codegen_auto_dispatch_deprecation_check(),
 * invoked automatically on first codegen_auto_dispatch_pick() call.
 *
 */

/* The kernel-A harness dispatchers A2 (masks), A3 (rules+masks) and A4
 * (brute force), their programs, the A2/A3/A4 mask-wire upload and the
 * trace dump were removed 2026-11-14 (checklist 72): the variant that
 * selected them was hardwired 0, so none could run.  RCS holds them. */

/* Phase 4 sub-phase 4a.1 (2026-05-21): hx codegen kernel B lazy-init
 * helper for JOB_MD5MD5SALT production dispatch.
 *
 * On first call per (device, process) returns a freshly JIT'd
 * `kernelb_hx_e347_phase0` cl_kernel built from the hx walker's emitted
 * source, cached on the device struct. On subsequent calls returns the
 * cached handle (fast path).
 *
 * FATAL on any failure (hx spec lookup, walker, JIT, kernel extraction)
 * per feedback_external_failures_are_fatal.md. Diagnostic includes file:
 * line, hostname, dev_idx, error code, and dumped emitted-source path so
 * post-mortem inspection is possible on the unhappy path.
 *
 * Cache integration: source-hash + defines_str sentinel HX_CODEGEN_E347_V1
 * per D13.4.a. Walker output is deterministic given (hx_program bytecode,
 * specialization); source-hash auto-invalidates on hx.8 / walker / common
 * source changes. Sentinel reserves a manual bump path for behavior
 * changes that don't change source bytes.
 *
 * NEVER silent fallback to broken kernel. The dispatcher selects the
 * legacy hand-written path only via the MDXFIND_HX_CODEGEN=0 opt-out;
 * inside this helper any failure is FATAL. */
/* Phase 5 sub-phase 5a.2 (2026-05-22): parameterized lazy-init.
 * Replaces the JOB_MD5MD5SALT-only `gpu_opencl_kernelb_codegen_kernel`
 * with a per-JOB slot-map variant. Linear scan over d->hx_codegen_slots
 * for the requested job_enum; on miss, lookup hx_specs_data, build
 * specialization per job_enum, emit kernel source, JIT-compile via
 * gpu_kernel_cache_build_program_ex with per-family cache sentinel,
 * extract kernel by entry-point name (e347 uses kernelb_hx_e347_phase0;
 * family members use kernelb_hx_codegen_phase0).
 *
 * The legacy single-program fields (prog_kernel_b_codegen +
 * kern_kernel_b_codegen) are still populated when JOB_MD5MD5SALT
 * specifically initializes for backward-compat with any 5a.1-era
 * reader; future sub-phases (5a.5+) drop the alias.
 *
 * FATAL on any failure per feedback_external_failures_are_fatal.md.
 */

/* Per-family cache sentinel selector. Different sentinels per pattern
 * so a walker-output change in one family doesn't invalidate caches of
 * unrelated patterns (and a manual sentinel bump is per-family). */
static const char *codegen_sentinel_for_job(int job_enum)
{
    if (job_enum == JOB_MD5MD5SALT) return "HX_CODEGEN_E347_V1";
    /* Iter v1 (2026-05-31, project_codegen_iteration_v1_spec_-
     * 2026-05-31.md, D5.a): bump the unsalted-single sentinel from
     * (formerly implicit V1) to V2. Invalidates any pre-iter-v1
     * cached Batch-1 program lacking the runtime iter loop so a
     * mid-session upgrade rebuilds. Per spec §11 row 4. */
    if (job_enum == JOB_MD5 || job_enum == JOB_MD4
        || job_enum == JOB_SHA1RAW || job_enum == JOB_SHA256RAW
        || job_enum == JOB_MD5RAW) {
        return "HX_CODEGEN_UNSALTED_SINGLE_V2";
    }
    /* All MAKE_MD5PASS family members share a single sentinel because
     * the emitter is shared; per-primitive bodies are inline in the
     * same output. Bump to V2 when any per-primitive body changes. */
    return "HX_CODEGEN_FAMILY_MD5PASS_V1";
}

/* Per-family entry-point name selector. e347 keeps its source-revision
 * continuous name; family kernels use a shared entry-point name (each
 * kernel lives in its own program, so collision is impossible). */
static const char *codegen_entry_point_for_job(int job_enum)
{
    if (job_enum == JOB_MD5MD5SALT) return "kernelb_hx_e347_phase0";
    return "kernelb_hx_codegen_phase0";
}

static cl_kernel
gpu_opencl_kernelb_codegen_kernel_for(struct gpu_device *d, int dev_idx,
                                      int job_enum)
{
    /* 1. Linear scan slot map for warm-path hit. */
    for (int s = 0;
         s < (int)(sizeof(d->hx_codegen_slots) /
                   sizeof(d->hx_codegen_slots[0]));
         s++) {
        if (d->hx_codegen_slots[s].job_enum == job_enum &&
            d->hx_codegen_slots[s].kern) {
            return d->hx_codegen_slots[s].kern;
        }
    }

    char hostname[256];
    mdx_gethostname(hostname, sizeof(hostname));

    /* 2. Resolve entry + validate. */
    const struct hx_spec_entry *entry = hx_specs_lookup(job_enum);
    if (!entry || entry->is_outlier || entry->compile_failed
        || !entry->program) {
        fprintf(stderr,
            "FATAL: %s:%d hx codegen e%d lookup failed on %s dev[%d] "
            "(entry=%p outlier=%d compile_failed=%d program=%p)\n",
            __FILE__, __LINE__, job_enum, hostname, dev_idx,
            (void*)entry,
            entry ? (int)entry->is_outlier : -1,
            entry ? (int)entry->compile_failed : -1,
            entry ? (void*)entry->program : NULL);
        exit(1);
    }

    /* 3. Build specialization per job_enum. */
    struct hx_specialization spec;
    memset(&spec, 0, sizeof(spec));
    spec.iter_count_if_fixed = 1;
    spec.has_rules           = 1;
    spec.has_masks           = 0;
    spec.has_bf              = 0;
    spec.iter_shape          = HX_ITER_NONE;
    spec.digest_endianness   = HX_DIGEST_LE;
    spec.emit_width          = 16;
    if (job_enum == JOB_MD5MD5SALT) {
        spec.salt_minlen       = 1;
        spec.salt_maxlen       = 64;
        spec.salt_count_regime = HX_SALT_BATCH_64;
    } else {
        /* Family MD5PASS: unsalted. HX_SALT_SINGLE is the closest enum
         * value (no HX_SALT_NONE exists); the emitter ignores
         * salt_count_regime for the family pattern anyway. */
        spec.salt_minlen       = 0;
        spec.salt_maxlen       = 0;
        spec.salt_count_regime = HX_SALT_SINGLE;
    }

    /* 4. Emit kernel source via walker (entry param required for 5a.2+
     * family emitters that read entry->call_names sidecar). */
    char *src = NULL;
    size_t src_cap = 0;
    int rc = hx_emit_kernel(entry->program, &spec, HX_BACKEND_OPENCL,
                            entry, &src, &src_cap);
    if (rc != 0 || !src) {
        fprintf(stderr,
            "FATAL: %s:%d hx codegen e%d walker rc=%d on %s dev[%d] "
            "(src=%p cap=%zu)\n",
            __FILE__, __LINE__, job_enum, rc, hostname, dev_idx,
            (void*)src, src_cap);
        if (src) free(src);
        exit(1);
    }

    /* 5. Source dump per-job for post-mortem: debug only, off unless
     * MDXFIND_HX_CODEGEN_DUMP names a directory (codegen/hx_dump.c, shared
     * with the Metal sites).  The user names the place, so nothing here
     * assumes /tmp or any other platform path.  A requested dump that
     * fails is FATAL, as on Metal: the user asked for the file. */
    char dump_path[4096];
    {
        char dump_name[128];
        snprintf(dump_name, sizeof(dump_name),
                 "codegen-e%d-%d-dev%d.cl",
                 job_enum, (int)getpid(), dev_idx);
        if (hx_dump_source(src, "MDXFIND_HX_CODEGEN_DUMP", dump_name,
                           dump_path, sizeof(dump_path)) < 0) {
            fprintf(stderr,
                "FATAL: %s:%d hx codegen e%d: requested source dump failed "
                "on %s dev[%d]\n",
                __FILE__, __LINE__, job_enum, hostname, dev_idx);
            exit(1);
        }
    }

    /* 6. JIT compile via cache. */
    cl_int err = CL_SUCCESS;
    const char *sources[2] = { gpu_common_str, src };
    const char *sentinel = codegen_sentinel_for_job(job_enum);
    cl_program prog = gpu_kernel_cache_build_program_ex(
        d->ctx, d->dev, 2, sources,
        "-cl-std=CL1.2 -DSALT_BATCH=64 -DKERNELB_WG_SIZE=64",
        sentinel,
        &err);

    /* 7. Extract kernel by per-family entry-point name. */
    const char *entry_name = codegen_entry_point_for_job(job_enum);
    cl_kernel kern = clCreateKernel(prog, entry_name, &err);
    if (err != CL_SUCCESS || !kern) {
        fprintf(stderr,
            "FATAL: %s:%d hx codegen e%d clCreateKernel(\"%s\") failed on "
            "%s dev[%d] (err=%d) -- source dumped to %s\n",
            __FILE__, __LINE__, job_enum, entry_name, hostname, dev_idx,
            err, dump_path);
        clReleaseProgram(prog);
        free(src);
        exit(1);
    }

    /* 8. Find empty slot; cache. */
    int placed_slot = -1;
    for (int s = 0;
         s < (int)(sizeof(d->hx_codegen_slots) /
                   sizeof(d->hx_codegen_slots[0]));
         s++) {
        if (d->hx_codegen_slots[s].job_enum == 0 &&
            d->hx_codegen_slots[s].kern == NULL) {
            d->hx_codegen_slots[s].job_enum = job_enum;
            d->hx_codegen_slots[s].prog     = prog;
            d->hx_codegen_slots[s].kern     = kern;
            placed_slot = s;
            break;
        }
    }
    if (placed_slot < 0) {
        fprintf(stderr,
            "FATAL: %s:%d hx codegen e%d: hx_codegen_slots[] full on %s "
            "dev[%d] (cap=%d). 5b raises cap to 64; bump now if you hit "
            "this in 5a.\n",
            __FILE__, __LINE__, job_enum, hostname, dev_idx,
            (int)(sizeof(d->hx_codegen_slots) /
                  sizeof(d->hx_codegen_slots[0])));
        clReleaseKernel(kern);
        clReleaseProgram(prog);
        free(src);
        exit(1);
    }

    /* Legacy alias for JOB_MD5MD5SALT readers (5a.1-era). 5a.5 retires. */
    if (job_enum == JOB_MD5MD5SALT) {
        d->prog_kernel_b_codegen = prog;
        d->kern_kernel_b_codegen = kern;
    }

    fprintf(stderr,
        "OpenCL GPU[%d]: hx codegen e%d kernel B JIT'd via cache "
        "(source %zu bytes, entry=%s sentinel=%s slot=%d dump=%s) on %s\n",
        dev_idx, job_enum, strlen(src), entry_name, sentinel,
        placed_slot, dump_path, hostname);

    free(src);
    return kern;
}

/* Backward-compat shim retained for the existing kernel-B production
 * dispatcher call site (~line 12609). 5a.5 inlines the per-job call.
 */
static cl_kernel
gpu_opencl_kernelb_codegen_kernel(struct gpu_device *d, int dev_idx)
{
    return gpu_opencl_kernelb_codegen_kernel_for(d, dev_idx,
                                                 JOB_MD5MD5SALT);
}

/* RULE-AXIS CHUNKING (Option A, 2026-05-29). Compute (once per device) the
 * per-dispatch candidate-buffer cap for the codegen proto path. Cached on
 * d->cand_cap_bytes (0 = uncomputed). Policy (spec §1b):
 *   cap = clamp(GPU_RULES_CAND_CAP_FRACTION * CL_DEVICE_GLOBAL_MEM_SIZE,
 *               GPU_RULES_CAND_CAP_MIN_MB, GPU_RULES_CAND_CAP_MAX_MB)
 * Env override MDXFIND_GPU_CAND_CAP_MB (read once; >0 sets cap directly,
 * still clamped to MIN so a too-small value can't starve a single chunk).
 * Returns the cap in bytes. */
static size_t gpu_opencl_proto_cand_cap_bytes(struct gpu_device *d, int dev_idx)
{
    if (d->cand_cap_bytes != 0) return d->cand_cap_bytes;

    const size_t cap_min = (size_t)GPU_RULES_CAND_CAP_MIN_MB * 1024u * 1024u;
    const size_t cap_max = (size_t)GPU_RULES_CAND_CAP_MAX_MB * 1024u * 1024u;

    /* Always derived from device global memory; MDXFIND_GPU_CAND_CAP_MB used
     * to pin it. */
    size_t cap = 0;
    if (cap == 0) {
        cl_ulong gmem = 0;
        clGetDeviceInfo(d->dev, CL_DEVICE_GLOBAL_MEM_SIZE,
                        sizeof(gmem), &gmem, NULL);
        if (gmem == 0) gmem = cap_min;   /* defensive: query failed */
        cap = (size_t)((double)gmem * GPU_RULES_CAND_CAP_FRACTION);
    }
    if (cap < cap_min) cap = cap_min;
    if (cap > cap_max) cap = cap_max;

    d->cand_cap_bytes = cap;
    {
        static int _warned[MAX_GPU_DEVICES] = {0};
        if (dev_idx >= 0 && dev_idx < MAX_GPU_DEVICES && !_warned[dev_idx]) {
            _warned[dev_idx] = 1;
            fprintf(stderr,
                "OpenCL GPU[%d]: rules+codegen candidate-buffer cap = %zu MB "
                "(rule-axis chunking)\n",
                dev_idx, cap / (1024u * 1024u));
        }
    }
    return cap;
}

/* Bytes one kernel-A slot can take: the 2-byte length plus the longest
 * candidate cand_rules_phase0 can emit (KA_BUF_BYTES in gpu_kernel_a_rules.cl:
 * RULE_BUF_MAX 2048, or U32_OUT_BYTES 8192 under -8), rounded up to 16.  The
 * buffer was sized at 256 per slot when the length was one byte clamped at 255;
 * that bound is what made overflow "impossible by construction", and with
 * whole-length slots it has to be this one instead (2026-11-14, the OpenCL twin
 * of mtl_proto_slot_bytes() in gpu_metal.m). */
static size_t gpu_opencl_proto_slot_bytes(void)
{
    return gpu_u32_active() ? (size_t)(2u + 8192u + 14u)
                            : (size_t)(2u + 2048u + 14u);
}

/* Set per proto dispatch: the -n/-N mask is bound for kernel B's args 16/17
 * and params.n_prepend/n_append (MAKE_MD5PASS family only).  Read by the
 * gpujob_opencl.c replay to rebuild the candidate.  Per device, because each
 * device's gpujob thread dispatches and replays its own batches. */
int gpu_opencl_proto_mask_on[GPUJOB_MAX_DEVS];
/* This job's slice of the mask (checklist 70): set from the jobg range at
 * gpu_opencl_kernelb_dispatch_proto entry, resolved below, written into the
 * kernel-B params (mask_start = first index, mask_base0 = count). */
static uint64_t gpu_opencl_proto_mfirst[GPUJOB_MAX_DEVS];
static uint64_t gpu_opencl_proto_mcount[GPUJOB_MAX_DEVS];

/* Resolve whether this family dispatch applies the mask on the device, and
 * FATAL when a masked run's mask did not reach the device: kernel B would hash
 * the bare candidates and the CPU has already skipped them.  Mirrors the gate
 * in gpu_metal_kernelb_dispatch_proto. */
static int gpu_opencl_proto_mask_resolve(struct gpu_device *d, int dev_idx, int op)
{
    int fam = gpu_codegen_kernelb_family_md5pass_eligible(op);
    int on = fam && gpu_mask_total > 0
             && (gpu_mask_n_prepend + gpu_mask_n_append) >= 1
             && d->b_template_mask_charsets != NULL
             && d->b_template_mask_sizes != NULL;
    if (fam && MaskTotal > 0
        && (!on || (unsigned long long)gpu_mask_total != MaskTotal)) {
        char hn[256];
        mdx_gethostname(hn, sizeof(hn));
        fprintf(stderr,
            "FATAL: %s:%d OpenCL GPU[%d]: op=%d runs with a %llu-candidate "
            "mask, but the device mask is %s (%llu combinations, %d+%d "
            "positions) on %s -- kernel B would hash the bare candidates\n",
            __FILE__, __LINE__, dev_idx, op, MaskTotal,
            on ? "a different size" : "not bound",
            (unsigned long long)gpu_mask_total, gpu_mask_n_prepend,
            gpu_mask_n_append, hn);
        exit(1);
    }
    if (dev_idx >= 0 && dev_idx < MAX_GPU_DEVICES) {
        /* The job's range: a count of 0 means the whole mask (an unchunked
         * job), as for the template dispatch. */
        uint64_t first = on ? gpu_opencl_proto_mfirst[dev_idx] : 0u;
        uint64_t cnt   = on ? gpu_opencl_proto_mcount[dev_idx] : 1u;
        if (on && cnt == 0u) { first = 0u; cnt = (uint64_t)gpu_mask_total; }
        if (on && (first >= (uint64_t)gpu_mask_total
                   || cnt > (uint64_t)gpu_mask_total - first)) {
            char hn[256];
            mdx_gethostname(hn, sizeof(hn));
            fprintf(stderr,
                "FATAL: %s:%d OpenCL GPU[%d]: op=%d family mask range "
                "[%llu, +%llu) lies outside the %llu-candidate mask on %s\n",
                __FILE__, __LINE__, dev_idx, op, (unsigned long long)first,
                (unsigned long long)cnt, (unsigned long long)gpu_mask_total, hn);
            exit(1);
        }
        gpu_opencl_proto_mfirst[dev_idx] = first;
        gpu_opencl_proto_mcount[dev_idx] = cnt;
        gpu_opencl_proto_mask_on[dev_idx] = on;
        /* The mask size this dispatch iterates, for the gpujob hash
         * accounting (gpujob.h): without it a masked family batch was
         * counted at mask 1, or at whatever a template dispatch on this
         * device published last.  This job's slice, not the whole mask. */
        gpu_dispatch_mask_size[dev_idx] = on ? cnt : 1u;
    }
    return on;
}

/* Bind the family kernel's two extra args (16/17, the -n/-N tables).  When no
 * mask is bound the hit buffer stands in: n_prepend + n_append are 0, so the
 * kernel never reads them. */
static void gpu_opencl_proto_bind_mask_args(struct gpu_device *d, int dev_idx,
                                            cl_kernel kb, int mask_on)
{
    cl_mem mc = mask_on ? d->b_template_mask_charsets : d->b_hits;
    cl_mem ms = mask_on ? d->b_template_mask_sizes    : d->b_hits;
    cl_int e1 = clSetKernelArg(kb, 16, sizeof(cl_mem), &mc);
    cl_int e2 = clSetKernelArg(kb, 17, sizeof(cl_mem), &ms);
    if (e1 != CL_SUCCESS || e2 != CL_SUCCESS) {
        char hn[256];
        mdx_gethostname(hn, sizeof(hn));
        fprintf(stderr,
            "FATAL: %s:%d OpenCL GPU[%d]: family kernel B mask args 16/17 "
            "failed (err=%d/%d) on %s\n",
            __FILE__, __LINE__, dev_idx, e1, e2, hn);
        exit(1);
    }
}

/* Make room for `need` hit records in d->h_hits, and in the device's
 * gpu_dispatch_hit_salt array (indexed by the same hit ordinal), keeping what
 * is there.  A dispatch call collects every hit of its batch, re-running the
 * kernel each time the device hit buffer fills, so the host side has no upper
 * bound: a found hash is never dropped for want of room.  Failure is FATAL. */
static void ocl_hits_reserve(struct gpu_device *d, int dev_idx, size_t need)
{
    size_t cap = d->h_hits_cap ? d->h_hits_cap : (size_t)GPU_PACKED_MAX_HITS;
    uint32_t *nh;
    if (need <= d->h_hits_cap) return;
    while (cap < need) cap *= 2;
    nh = (uint32_t *)realloc(d->h_hits, cap * GPU_HIT_STRIDE * sizeof(uint32_t));
    if (nh == NULL)
        GPU_FATAL("h_hits realloc(%zu records) failed on dev %d", cap, dev_idx);
    d->h_hits = nh;
    if (gpu_dispatch_hit_salt[dev_idx]) {
        uint32_t *ns = (uint32_t *)realloc(gpu_dispatch_hit_salt[dev_idx],
                                           cap * sizeof(uint32_t));
        if (ns == NULL)
            GPU_FATAL("hit_salt realloc(%zu) failed on dev %d", cap, dev_idx);
        gpu_dispatch_hit_salt[dev_idx] = ns;
    }
    d->h_hits_cap = cap;
}

/* Kernel B sets the B3 overflow flag (payload offset 100) when its hit buffer
 * is full, and the hits it could not store cleared their dedup bits
 * (EMIT_HIT_*_DEDUP_OR_OVERFLOW), so running the SAME kernel B again emits
 * exactly those.  Call only after this run's hits have been read: returns 1
 * having reset the hit counter and the flag for that re-run, 0 when the run
 * was complete.  Was a FATAL once a batch passed GPU_PACKED_MAX_HITS. */
static int gpu_opencl_proto_take_ovr(struct gpu_device *d, int dev_idx,
                                     int op, const char *where)
{
    uint32_t ovr[2] = { 0u, 0xFFFFFFFFu };
    uint32_t zero32 = 0u;
    cl_int err = clEnqueueReadBuffer(d->queue, d->b_dispatch_payload, CL_TRUE,
                                     100, sizeof(ovr[0]), &ovr[0], 0, NULL, NULL);
    if (err != CL_SUCCESS)
        GPU_FATAL("%s kernel B overflow-flag read err=%d (op=%d) on dev %d",
                  where, err, op, dev_idx);
    if (ovr[0] == 0u) return 0;
    ovr[0] = 0u;
    err = clEnqueueWriteBuffer(d->queue, d->b_dispatch_payload, CL_TRUE,
                               100, sizeof(ovr), ovr, 0, NULL, NULL);
    if (err == CL_SUCCESS)
        err = clEnqueueWriteBuffer(d->queue, d->b_hit_count, CL_TRUE,
                                   0, sizeof(zero32), &zero32, 0, NULL, NULL);
    if (err != CL_SUCCESS)
        GPU_FATAL("%s kernel B overflow re-run reset err=%d (op=%d) on dev %d",
                  where, err, op, dev_idx);
    return 1;
}

/* RULE-AXIS CHUNKING (Option A, 2026-05-29) — multi-chunk proto dispatch.
 *
 * Invoked from gpu_opencl_kernelb_dispatch_proto ONLY when num_rule_chunks > 1
 * (the full num_words x n_rules candidate buffer would exceed the per-device
 * cap). The single-chunk case stays on the verbatim legacy body in the caller
 * (e347 / small-rule PRODUCTION safety). This helper:
 *
 *   - Uploads the WORD payload ONCE (word_offset + packed_words); inside the
 *     loop only the 128-byte OCLParams header is re-uploaded per chunk. This
 *     is the Option-A perf payoff (words reused across all rule chunks).
 *   - Zeroes b_hashes_shown ONCE before the loop so cross-chunk dedup matches
 *     the single-dispatch path byte-for-byte (a word cracking the same hash
 *     under rules in different chunks is emitted exactly once).
 *   - For each disjoint rule sub-range [rule_start, rule_start+rule_count):
 *       set params.num_rules=rule_count, params.rule_cursor_start=rule_start;
 *       zero kernel-A state; enqueue A; read state; on overflow halve K and
 *       re-issue (bounded; FATAL only at K==1); enqueue B (same args /
 *       grid as the single-dispatch path); read hit_count + hits; targeted
 *       hits-only readback for THIS chunk; then IMMEDIATELY resolve each hit's
 *       plaintext into d->h_proto_resolved_* keyed by a global hit ordinal G,
 *       BEFORE the next chunk's kernel A clobbers b_proto_packed_buf.
 *   - After the loop: copy the accumulated rewritten hit records into d->h_hits
 *     (each entry[0] = its global ordinal G) and set proto_resolved_active so
 *     gpu_opencl_kernelb_proto_plaintext reads the arena. The caller's decode
 *     loop (gpujob_opencl.c) is UNCHANGED (SHAPE 2).
 *
 * Returns d->h_hits with *nhits_out = total accumulated hits (capped at
 * GPU_PACKED_MAX_HITS). All external failures are FATAL with file:line+op. */
static uint32_t *gpu_opencl_kernelb_dispatch_proto_chunked(
    struct gpu_device *d, int dev_idx,
    const char *packed_words, uint32_t packed_size,
    const uint32_t *word_offset, uint32_t num_words,
    int op, uint32_t n_rules, size_t K, size_t num_rule_chunks,
    int exp_md5, int *nhits_out)
{
    cl_int err;
    char hostname[256];
    mdx_gethostname(hostname, sizeof(hostname));

    *nhits_out = 0;
    d->proto_resolved_active = 1;          /* accessor uses the arena */
    d->h_proto_resolved_buf_used = 0;      /* reset arena for this dispatch */

    /* One-shot per-device marker: confirms the MULTI-CHUNK path was entered
     * (vs the verbatim single-dispatch e347 path). Greppable for validation. */
    {
        static int _chunked_first[MAX_GPU_DEVICES] = {0};
        if (dev_idx >= 0 && dev_idx < MAX_GPU_DEVICES && !_chunked_first[dev_idx]) {
            _chunked_first[dev_idx] = 1;
            fprintf(stderr,
                "OpenCL GPU[%d]: rules+codegen MULTI-CHUNK path entered "
                "(n_rules=%u K=%zu num_rule_chunks=%zu num_words=%u op=%d)\n",
                dev_idx, n_rules, K, num_rule_chunks, num_words, op);
        }
    }

    /* --- A. One-time word-payload upload (Option A payoff) ------------- *
     * Largest chunk's candidate buffer = num_words * K * slot bytes
     * (gpu_opencl_proto_slot_bytes(): 2-byte length + candidate + pad). The
     * last chunk may be smaller but sizing to K's worst case once avoids
     * realloc churn. */
    size_t cap_slots  = (size_t)num_words * K;
    size_t cap_packed = cap_slots * gpu_opencl_proto_slot_bytes();
    int mask_on = gpu_opencl_proto_mask_resolve(d, dev_idx, op);
    if (cap_packed < MIN_BUFFER_BYTES) cap_packed = MIN_BUFFER_BYTES;
    if (gpu_opencl_kernelb_ensure_proto_bufs(d, dev_idx, cap_packed, cap_slots) < 0)
        return NULL;

    size_t payload_woff_bytes = (size_t)num_words * sizeof(uint32_t);
    size_t payload_size = 128u + 4u + payload_woff_bytes + (size_t)packed_size;
    if (!d->b_dispatch_payload || payload_size > d->dispatch_payload_cap) {
        if (d->b_dispatch_payload) clReleaseMemObject(d->b_dispatch_payload);
        void *new_host = calloc(1, payload_size);
        if (!new_host) {
            fprintf(stderr,
                "FATAL: %s:%d OpenCL GPU[%d] on %s: chunked dispatch_payload "
                "calloc(%zu) failed\n",
                __FILE__, __LINE__, dev_idx, hostname, payload_size);
            exit(1);
        }
        if (d->h_dispatch_payload) free(d->h_dispatch_payload);
        d->h_dispatch_payload = new_host;
        d->h_dispatch_payload_cap = payload_size;
        /* READ_WRITE: kernel B sets the overflow flag at offset 100. */
        d->b_dispatch_payload = clCreateBuffer(d->ctx,
            CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR,
            payload_size, d->h_dispatch_payload, &err);
        if (!d->b_dispatch_payload || err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d OpenCL GPU[%d] on %s: chunked b_dispatch_payload "
                "alloc(%zu) failed (err=%d)\n",
                __FILE__, __LINE__, dev_idx, hostname, payload_size, err);
            exit(1);
        }
        d->dispatch_payload_cap = payload_size;
    }

    /* Base OCLParams (word-feed shape stays fixed across chunks; only
     * num_rules / rule_cursor_start / packed_size change per chunk). */
    {
        uint8_t *staging = (uint8_t *)d->h_dispatch_payload;
        OCLParams params;
        memset(&params, 0, sizeof(params));
        params.compact_mask     = d->compact_mask;
        params.num_words        = num_words;
        params.num_rules        = (uint32_t)K;   /* per-chunk; set per chunk below */
        params.max_probe        = 256;
        params.hash_data_count  = d->hash_data_count;
        params.max_hits         = GPU_PACKED_MAX_HITS;
        params.overflow_count   = d->overflow_count;
        /* Iter v1 (2026-05-31): see gpu_opencl_kernelb_dispatch_proto
         * (non-chunked path above) for rationale. */
        params.max_iter         = (d->max_iter < 1) ? 1u : (uint32_t)d->max_iter;
        params.salt_start       = 0;
        params.num_salts        = (uint32_t)d->salts_count;
        params.base_word_idx    = 0;
        params.rule_cursor_start = 0;            /* set per chunk below */
        params.packed_size      = (uint32_t)cap_packed;
        memcpy(staging, &params, sizeof(params));
        uint32_t zero32 = 0;
        memcpy(staging + 128, &zero32, 4);
        memcpy(staging + 132, word_offset, payload_woff_bytes);
        memcpy(staging + 132 + payload_woff_bytes, packed_words, packed_size);
        /* UTF-32 path: identical to the non-chunked twin -- see the long note
         * there.  The per-chunk OCLParams re-upload below rewrites num_words /
         * num_rules / rule_cursor_start / packed_size out of this same staging
         * buffer, so num_masks set here survives every chunk. */
        if (gpu_u32_active()) {
            uint32_t *pwoff = (uint32_t *)(staging + 132);
            const unsigned char *ppk =
                (const unsigned char *)(staging + 132 + payload_woff_bytes);
            uint32_t cls_counts[3];
            gpu_u32_tag_word_offsets(pwoff, num_words, ppk, cls_counts);
            ((OCLParams *)staging)->num_masks = (uint32_t)d->gpu_n_rules;
        }
        /* -E / -a: tag each word's local-part length into the PAYLOAD COPY's
         * word_offset, bits 22-29.  Outside the gpu_u32_active() block on
         * purpose: -E is independent of -8, so this must run in byte mode too.
         * Both taggers are non-destructive, so their order does not matter.
         * NEVER the jobg slot's array -- the host hit replay reads that one and
         * masks nothing; see gpu_u32_tag_word_offsets. */
        if (EmailLocal || Email) {
            gpu_tag_head_lens((uint32_t *)(staging + 132), num_words,
                              (const unsigned char *)(staging + 132 + payload_woff_bytes));
        }
    }
    err = clEnqueueWriteBuffer(d->queue, d->b_dispatch_payload, CL_TRUE,
                               0, payload_size, d->h_dispatch_payload,
                               0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr,
            "FATAL: %s:%d OpenCL GPU[%d] on %s: chunked payload write failed (err=%d)\n",
            __FILE__, __LINE__, dev_idx, hostname, err);
        exit(1);
    }

    /* --- B. One-time b_hashes_shown alloc + zero (cross-chunk dedup) ---- *
     * Zeroed ONCE for the whole word-batch so a hash cracked in chunk c is
     * not re-emitted in chunk c' (matches single-dispatch dedup). */
    {
        size_t _hs_need = (size_t)d->hash_data_count + (size_t)d->overflow_count;
        if (_hs_need == 0) _hs_need = 1;
        size_t _hs_bytes = _hs_need * sizeof(uint32_t);
        if (_hs_bytes < MIN_BUFFER_BYTES) _hs_bytes = MIN_BUFFER_BYTES;
        if (!d->b_hashes_shown || _hs_need > d->hashes_shown_count) {
            if (d->b_hashes_shown) clReleaseMemObject(d->b_hashes_shown);
            cl_int _hs_err;
            d->b_hashes_shown = clCreateBuffer(d->ctx, CL_MEM_READ_WRITE,
                                               _hs_bytes, NULL, &_hs_err);
            if (_hs_err != CL_SUCCESS || !d->b_hashes_shown) {
                fprintf(stderr,
                    "FATAL: %s:%d GPU[%d] on %s: chunked b_hashes_shown alloc "
                    "failed (err=%d, %zu slots)\n",
                    __FILE__, __LINE__, dev_idx, hostname, _hs_err, _hs_need);
                exit(1);
            }
            d->hashes_shown_count = _hs_need;
        }
        size_t _hs_active = _hs_need * sizeof(uint32_t);
        cl_int _fe = gpu_zero_buffer(d->queue, d->b_hashes_shown, _hs_active);
        if (_fe != CL_SUCCESS)
            GPU_FATAL("GPU[%d] b_hashes_shown zero fill %zu bytes err=%d",
                      dev_idx, _hs_active, _fe);
    }
    if (!d->b_hits || !d->h_hits) {
        fprintf(stderr,
            "FATAL: %s:%d OpenCL GPU[%d] on %s: b_hits/h_hits not allocated "
            "before chunked proto dispatch\n",
            __FILE__, __LINE__, dev_idx, hostname);
        exit(1);
    }

    /* --- C. Accumulation arena sizing (lazy, grown to caps) ------------ *
     * GPU_PACKED_MAX_HITS hit offsets to start, each record up to
     * gpu_opencl_proto_slot_bytes(); the offsets and the arena grow on demand. */
    {
        size_t off_cap_need = (size_t)GPU_PACKED_MAX_HITS;
        if (!d->h_proto_resolved_off || off_cap_need > d->h_proto_resolved_off_cap) {
            free(d->h_proto_resolved_off);
            d->h_proto_resolved_off = (uint32_t *)calloc(off_cap_need, sizeof(uint32_t));
            if (!d->h_proto_resolved_off) {
                fprintf(stderr,
                    "FATAL: %s:%d GPU[%d] on %s: h_proto_resolved_off calloc(%zu) failed\n",
                    __FILE__, __LINE__, dev_idx, hostname, off_cap_need);
                exit(1);
            }
            d->h_proto_resolved_off_cap = off_cap_need;
        }
        /* Arena grows on demand below; seed a modest initial block. */
        if (!d->h_proto_resolved_buf) {
            size_t seed = 1u * 1024u * 1024u;   /* 1 MB; enough for ~4K hits */
            d->h_proto_resolved_buf = (uint8_t *)malloc(seed);
            if (!d->h_proto_resolved_buf) {
                fprintf(stderr,
                    "FATAL: %s:%d GPU[%d] on %s: h_proto_resolved_buf malloc(%zu) failed\n",
                    __FILE__, __LINE__, dev_idx, hostname, seed);
                exit(1);
            }
            d->h_proto_resolved_buf_cap = seed;
        }
    }

    /* The accumulated rewritten hit records (entry[0] = global ordinal G).
     * We write directly into d->h_hits as we go (ocl_hits_reserve grows it). */
    uint32_t G = 0;                 /* global hit ordinal */
    cl_kernel ka = d->kern_kernel_a_rules;
    cl_kernel kb = gpu_opencl_kernelb_codegen_kernel_for(d, dev_idx, op);
    const uint32_t wg_size = 64u;

    /* Phase 1 stage-timing accumulators (2026-05-29 PERF AGENT, UNCOMMITTED):
     * the single-dispatch path captures per-stage micros into the __thread
     * statics _kb_last_kernel_a_us / _kb_last_host_gap_us / _kb_last_kernel_b_us
     * so the gpujob_opencl.c trace emitter (path=kernelB_saltaxis line) can
     * print them. The chunked path was leaving them at 0 (mdx-team-state #343
     * handoff item). Capture per-chunk events, accumulate kernel A+B device
     * time, and compute host_gap = (last_b_end - first_a_start)
     * - sum(kernel_a) - sum(kernel_b). Both kernels run in the same in-order
     * queue so the first-A-start and last-B-end bracket all chunked GPU work.
     * Profiling is enabled only when MDXFIND_DISPATCH_TRACE / MDXFIND_KERNEL_-
     * TRACE is set (queue created with CL_QUEUE_PROFILING_ENABLE — see
     * gpu_opencl.c queue-properties block); when off, events still capture
     * but clGetEventProfilingInfo returns CL_PROFILING_INFO_NOT_AVAILABLE
     * and we silently skip the accumulation. */
    uint64_t _ka_us_sum = 0, _kb_us_sum = 0;
    cl_ulong _first_a_start = 0, _last_b_end = 0;
    int _stage_valid_any = 0;
    /* Slot-waste statistics (knob A/B leverage analysis): aggregate
     * actual_slots and actual_byte_count across all chunks to compute the
     * average emit_len (= (sum_bytes - sum_slots) / sum_slots; minus one
     * length byte per slot). Also track per-chunk max emit-bytes as a rough
     * cap proxy. */
    uint64_t _slot_sum_slots = 0, _slot_sum_bytes = 0;
    uint32_t _slot_max_bytes_per_chunk = 0, _slot_max_slots_per_chunk = 0;

    /* --- D. Rule-chunk loop -------------------------------------------- */
    for (size_t c = 0; c < num_rule_chunks; c++) {
        size_t rule_start = c * K;
        size_t rule_count = (n_rules - rule_start < K) ? (n_rules - rule_start) : K;

        /* Bounded halve-K retry on overflow (impossible by construction, but
         * retained as belt-and-braces per spec §1e). */
        size_t this_K = rule_count;
        size_t sub_start = rule_start;
        while (sub_start < rule_start + rule_count) {
            size_t this_count = (rule_start + rule_count - sub_start < this_K)
                              ? (rule_start + rule_count - sub_start) : this_K;
            size_t sub_slots  = (size_t)num_words * this_count;
            size_t sub_packed = sub_slots * gpu_opencl_proto_slot_bytes();
            if (sub_packed < MIN_BUFFER_BYTES) sub_packed = MIN_BUFFER_BYTES;
            if (gpu_opencl_kernelb_ensure_proto_bufs(d, dev_idx, sub_packed, sub_slots) < 0)
                return NULL;

            /* Zero kernel-A state for this sub-chunk. */
            memset(d->h_proto_kernelA_state, 0, 3u * sizeof(uint32_t));
            err = clEnqueueWriteBuffer(d->queue, d->b_proto_kernelA_state, CL_TRUE,
                                       0, 3u * sizeof(uint32_t),
                                       d->h_proto_kernelA_state, 0, NULL, NULL);
            if (err != CL_SUCCESS) {
                fprintf(stderr,
                    "FATAL: %s:%d GPU[%d] on %s: chunked kernelA_state zero-write "
                    "(chunk=%zu) failed (err=%d)\n",
                    __FILE__, __LINE__, dev_idx, hostname, c, err);
                exit(1);
            }

            /* Set this sub-chunk's rule sub-range in the OCLParams header. */
            {
                OCLParams *p = (OCLParams *)d->h_dispatch_payload;
                p->num_words        = num_words;
                p->num_rules        = (uint32_t)this_count;     /* rule_count */
                p->rule_cursor_start= (uint32_t)sub_start;      /* rule_start  */
                p->packed_size      = (uint32_t)sub_packed;     /* kernel-A capacity */
                p->base_word_idx    = 0;
                err = clEnqueueWriteBuffer(d->queue, d->b_dispatch_payload, CL_TRUE,
                                           0, sizeof(OCLParams), d->h_dispatch_payload,
                                           0, NULL, NULL);
                if (err != CL_SUCCESS) {
                    fprintf(stderr,
                        "FATAL: %s:%d GPU[%d] on %s: chunked A-params re-upload "
                        "(chunk=%zu) failed (err=%d)\n",
                        __FILE__, __LINE__, dev_idx, hostname, c, err);
                    exit(1);
                }
            }

            /* Enqueue kernel A for this sub-chunk.
             * _ev_a + _chunk_ev_b are captured at outer-scope so the
             * post-readback profiling read (below) can disaggregate per-stage
             * timing for the Phase 1 stage-timing wire-up (UNCOMMITTED). */
            cl_event _ev_a = NULL;
            cl_event _chunk_ev_b = NULL;
            {
                int a = 0;
#define KARGC(k, n, s, v) do { cl_int _e = clSetKernelArg(k, n, s, v); \
    if (_e != CL_SUCCESS) { \
        fprintf(stderr, "FATAL: %s:%d GPU[%d] on %s: chunked kernel A arg %d (chunk=%zu) failed (err=%d)\n", \
                __FILE__, __LINE__, dev_idx, hostname, n, c, _e); exit(1); } } while(0)
                KARGC(ka, a++, sizeof(cl_mem), &d->b_dispatch_payload);
                KARGC(ka, a++, sizeof(cl_mem), &d->b_rule_program);
                KARGC(ka, a++, sizeof(cl_mem), &d->b_rule_offset);
                KARGC(ka, a++, sizeof(cl_mem), &d->b_proto_packed_buf);
                KARGC(ka, a++, sizeof(cl_mem), &d->b_proto_chunk_index);
                KARGC(ka, a++, sizeof(cl_mem), &d->b_proto_kernelA_state);
                /* UTF-32 path: case_tab is declared last in
                 * cand_rules_phase0's signature under #ifdef
                 * GPU_U32_WALKER_PRESENT, so it binds last and only when the
                 * walker is in the source list -- the same predicate. */
                if (gpu_u32_active())
                    KARGC(ka, a++, sizeof(cl_mem), &d->b_u32_case_tab);
#undef KARGC
                size_t gsize_a = (size_t)num_words * this_count;
                size_t lsize_a = 64;
                gsize_a = ((gsize_a + lsize_a - 1) / lsize_a) * lsize_a;
                err = clEnqueueNDRangeKernel(d->queue, ka, 1, NULL,
                                             &gsize_a, &lsize_a, 0, NULL, &_ev_a);
                if (err != CL_SUCCESS) {
                    fprintf(stderr,
                        "FATAL: %s:%d GPU[%d] on %s: chunked kernel A enqueue "
                        "(chunk=%zu) failed (err=%d)\n",
                        __FILE__, __LINE__, dev_idx, hostname, c, err);
                    exit(1);
                }
            }

            /* Read kernel-A state. */
            uint32_t state[3] = {0, 0, 0};
            err = clEnqueueReadBuffer(d->queue, d->b_proto_kernelA_state, CL_TRUE,
                                      0, 3u * sizeof(uint32_t), state, 0, NULL, NULL);
            if (err != CL_SUCCESS) {
                fprintf(stderr,
                    "FATAL: %s:%d GPU[%d] on %s: chunked kernelA_state readback "
                    "(chunk=%zu) failed (err=%d)\n",
                    __FILE__, __LINE__, dev_idx, hostname, c, err);
                exit(1);
            }
            uint32_t actual_slots      = state[0];
            uint32_t actual_byte_count = state[1];
            uint32_t overflow_flag     = state[2];

            if (overflow_flag) {
                /* The buffer holds gpu_opencl_proto_slot_bytes() per (word,
                 * rule), so this cannot happen.  It used to halve K and
                 * re-issue, a path no run could reach; fatal now, as the
                 * Metal twin (2026-11-14). */
                fprintf(stderr,
                    "FATAL: %s:%d GPU[%d] on %s: chunked kernel A overflow "
                    "(chunk=%zu sub_start=%zu slots=%u bytes=%u cap=%zu op=%d) "
                    "-- the candidate buffer is sized so this cannot happen\n",
                    __FILE__, __LINE__, dev_idx, hostname, c, sub_start,
                    actual_slots, actual_byte_count, sub_packed, op);
                if (_ev_a && p_clReleaseEvent) p_clReleaseEvent(_ev_a);
                exit(1);
            }

            if (actual_slots == 0) {
                /* Phase 1: still account for kernel-A device time on empty
                 * spans (it ran and consumed GPU time). */
                if (_ev_a && p_clGetEventProfilingInfo) {
                    cl_ulong a_start = 0, a_end = 0;
                    cl_int pe1 = p_clGetEventProfilingInfo(_ev_a,
                        CL_PROFILING_COMMAND_START, sizeof(a_start), &a_start, NULL);
                    cl_int pe2 = p_clGetEventProfilingInfo(_ev_a,
                        CL_PROFILING_COMMAND_END,   sizeof(a_end),   &a_end,   NULL);
                    if (pe1 == CL_SUCCESS && pe2 == CL_SUCCESS) {
                        _ka_us_sum += (uint64_t)(a_end - a_start) / 1000ULL;
                        if (_first_a_start == 0 || a_start < _first_a_start)
                            _first_a_start = a_start;
                        if (a_end > _last_b_end) _last_b_end = a_end;
                        _stage_valid_any = 1;
                    }
                }
                if (_ev_a && p_clReleaseEvent) p_clReleaseEvent(_ev_a);
                sub_start += this_count;   /* no candidates this span; advance */
                continue;
            }

            /* Set kernel-B params: num_words = slot count, packed_size = actual. */
            {
                OCLParams *p = (OCLParams *)d->h_dispatch_payload;
                p->num_words   = actual_slots;
                p->packed_size = actual_byte_count;
                p->salt_start  = 0;
                p->n_prepend   = mask_on ? (uint32_t)gpu_mask_n_prepend : 0u;
                p->n_append    = mask_on ? (uint32_t)gpu_mask_n_append  : 0u;
                p->mask_start  = gpu_opencl_proto_mfirst[dev_idx];
                p->mask_base0  = gpu_opencl_proto_mcount[dev_idx];
                /* Mask lanes per slot (checklist 76, gpujob.h); 0 = none. */
                p->mask_base1  = mask_on ? gpu_mask_lanes(actual_slots,
                                     gpu_opencl_proto_mcount[dev_idx],
                                     GPU_MASK_LANE_TARGET) : 0u;
                p->overflow_first_set  = 0u;
                p->overflow_first_word = 0xFFFFFFFFu;
                err = clEnqueueWriteBuffer(d->queue, d->b_dispatch_payload, CL_TRUE,
                                           0, sizeof(OCLParams), d->h_dispatch_payload,
                                           0, NULL, NULL);
                if (err != CL_SUCCESS) {
                    fprintf(stderr,
                        "FATAL: %s:%d GPU[%d] on %s: chunked B-params re-upload "
                        "(chunk=%zu) failed (err=%d)\n",
                        __FILE__, __LINE__, dev_idx, hostname, c, err);
                    exit(1);
                }
                uint32_t zero32 = 0;
                err = clEnqueueWriteBuffer(d->queue, d->b_dispatch_payload, CL_TRUE,
                                           128, sizeof(uint32_t), &zero32,
                                           0, NULL, NULL);
                if (err != CL_SUCCESS) {
                    fprintf(stderr,
                        "FATAL: %s:%d GPU[%d] on %s: chunked B hit_count zero-write "
                        "(chunk=%zu) failed (err=%d)\n",
                        __FILE__, __LINE__, dev_idx, hostname, c, err);
                    exit(1);
                }
            }
            /* Zero b_hit_count (per-chunk; we drain hits each chunk). */
            {
                uint32_t zero32 = 0;
                err = clEnqueueWriteBuffer(d->queue, d->b_hit_count, CL_TRUE,
                                           0, sizeof(uint32_t), &zero32,
                                           0, NULL, NULL);
                if (err != CL_SUCCESS) {
                    fprintf(stderr,
                        "FATAL: %s:%d GPU[%d] on %s: chunked b_hit_count zero-write "
                        "(chunk=%zu) failed (err=%d)\n",
                        __FILE__, __LINE__, dev_idx, hostname, c, err);
                    exit(1);
                }
            }

            /* Bind + enqueue kernel B (identical 16-arg signature + grid to the
             * single-dispatch path). b_hashes_shown is NOT re-zeroed here.
             * kbc_redispatch: kernel B again over the same kernel-A output
             * after its hit buffer filled (gpu_opencl_proto_take_ovr). */
        kbc_redispatch:
            /* hx codegen is unconditional; the MDXFIND_HX_CODEGEN=0 opt-out and
             * its FATAL diagnostic were removed 2026-09-16. */
            {
                int a = 0;
#define KBC(n, s, v) do { cl_int _e = clSetKernelArg(kb, n, s, v); \
    if (_e != CL_SUCCESS) { \
        fprintf(stderr, "FATAL: %s:%d GPU[%d] on %s: chunked kernel B arg %d (chunk=%zu) failed (err=%d)\n", \
                __FILE__, __LINE__, dev_idx, hostname, n, c, _e); exit(1); } } while(0)
                KBC(a++, sizeof(cl_mem), &d->b_dispatch_payload);
                KBC(a++, sizeof(cl_mem), &d->b_proto_packed_buf);
                KBC(a++, sizeof(cl_mem), &d->b_proto_chunk_index);
                KBC(a++, sizeof(cl_mem), &d->b_salt_data);
                KBC(a++, sizeof(cl_mem), &d->b_salt_off);
                KBC(a++, sizeof(cl_mem), &d->b_salt_len);
                KBC(a++, sizeof(cl_mem), &d->b_compact_fp);
                KBC(a++, sizeof(cl_mem), &d->b_compact_idx);
                KBC(a++, sizeof(cl_mem), &d->b_hash_data);
                KBC(a++, sizeof(cl_mem), &d->b_hash_data_off);
                KBC(a++, sizeof(cl_mem), &d->b_hits);
                KBC(a++, sizeof(cl_mem), &d->b_hit_count);
                KBC(a++, sizeof(cl_mem), &d->b_overflow_keys);
                KBC(a++, sizeof(cl_mem), &d->b_overflow_hashes);
                KBC(a++, sizeof(cl_mem), &d->b_overflow_offsets);
                KBC(a++, sizeof(cl_mem), &d->b_hashes_shown);
#undef KBC
                if (gpu_codegen_kernelb_family_md5pass_eligible(op))
                    gpu_opencl_proto_bind_mask_args(d, dev_idx, kb, mask_on);
                uint32_t nsalts_packed = (uint32_t)d->salts_count;
                uint32_t num_salt_chunks = (nsalts_packed + wg_size - 1u) / wg_size;
                if (num_salt_chunks == 0u) num_salt_chunks = 1u;
                size_t gsize_b, lsize_b = (size_t)wg_size;
                /* One lane per candidate for the unsalted kernels (the family
                 * loops masks and rounds inside the lane, as on Metal). */
                if (exp_md5 || gpu_codegen_kernelb_family_md5pass_eligible(op)) {
                    /* x the family's mask lanes per slot (checklist 76). */
                    uint64_t fl = ((OCLParams *)d->h_dispatch_payload)->mask_base1;
                    if (fl == 0u) fl = 1u;
                    gsize_b = ((size_t)actual_slots * (size_t)fl + wg_size - 1u) / wg_size;
                    gsize_b *= wg_size;
                } else {
                    gsize_b = (size_t)actual_slots * (size_t)num_salt_chunks
                            * (size_t)wg_size;
                }
                cl_event _ev_b = NULL;
                err = clEnqueueNDRangeKernel(d->queue, kb, 1, NULL,
                                             &gsize_b, &lsize_b, 0, NULL, &_ev_b);
                if (err != CL_SUCCESS) {
                    fprintf(stderr,
                        "FATAL: %s:%d GPU[%d] on %s: chunked kernel B enqueue "
                        "(chunk=%zu) failed (err=%d)\n",
                        __FILE__, __LINE__, dev_idx, hostname, c, err);
                    exit(1);
                }
                /* Stash kernel-B event for post-readback profiling read. */
                _chunk_ev_b = _ev_b;
            }

            /* Read hit_count for this chunk. */
            uint32_t hcount = 0;
            err = clEnqueueReadBuffer(d->queue, d->b_hit_count, CL_TRUE,
                                      0, sizeof(uint32_t), &hcount, 0, NULL, NULL);
            if (err != CL_SUCCESS) {
                fprintf(stderr,
                    "FATAL: %s:%d GPU[%d] on %s: chunked b_hit_count readback "
                    "(chunk=%zu) failed (err=%d)\n",
                    __FILE__, __LINE__, dev_idx, hostname, c, err);
                exit(1);
            }
            /* The kernel stores at most max_hits (the device buffer); the
             * count runs on past it on overflow, and the rest come from the
             * kernel B re-run below. */
            if (hcount > (uint32_t)GPU_PACKED_MAX_HITS)
                hcount = (uint32_t)GPU_PACKED_MAX_HITS;

            /* Phase 1 (UNCOMMITTED) per-chunk stage timing. The b_hit_count
             * CL_TRUE readback above has drained the queue (in-order, no
             * event-chain), so both kernel events are complete and
             * clGetEventProfilingInfo will return real device-nanosecond
             * timestamps when the queue was created with
             * CL_QUEUE_PROFILING_ENABLE (gated by MDXFIND_DISPATCH_TRACE /
             * MDXFIND_KERNEL_TRACE). When profiling is OFF the calls return
             * CL_PROFILING_INFO_NOT_AVAILABLE and we leave the accumulators
             * at 0 — the trace emitter silently shows 0 for the path stages,
             * same as today. */
            if (_ev_a && _chunk_ev_b && p_clGetEventProfilingInfo) {
                cl_ulong a_start = 0, a_end = 0, b_start = 0, b_end = 0;
                cl_int pe1 = p_clGetEventProfilingInfo(_ev_a,
                    CL_PROFILING_COMMAND_START, sizeof(a_start), &a_start, NULL);
                cl_int pe2 = p_clGetEventProfilingInfo(_ev_a,
                    CL_PROFILING_COMMAND_END,   sizeof(a_end),   &a_end,   NULL);
                cl_int pe3 = p_clGetEventProfilingInfo(_chunk_ev_b,
                    CL_PROFILING_COMMAND_START, sizeof(b_start), &b_start, NULL);
                cl_int pe4 = p_clGetEventProfilingInfo(_chunk_ev_b,
                    CL_PROFILING_COMMAND_END,   sizeof(b_end),   &b_end,   NULL);
                if (pe1 == CL_SUCCESS && pe2 == CL_SUCCESS
                    && pe3 == CL_SUCCESS && pe4 == CL_SUCCESS) {
                    _ka_us_sum += (uint64_t)(a_end - a_start) / 1000ULL;
                    _kb_us_sum += (uint64_t)(b_end - b_start) / 1000ULL;
                    if (_first_a_start == 0 || a_start < _first_a_start)
                        _first_a_start = a_start;
                    if (b_end > _last_b_end)
                        _last_b_end = b_end;
                    _stage_valid_any = 1;
                }
            }
            if (_ev_a && p_clReleaseEvent) p_clReleaseEvent(_ev_a);
            if (_chunk_ev_b && p_clReleaseEvent) p_clReleaseEvent(_chunk_ev_b);
            _ev_a = NULL;
            _chunk_ev_b = NULL;

            /* Slot-waste counters: aggregate post-rule emit byte traffic so the
             * report can compute average emit_len (= (sum_bytes-2*sum_slots) /
             * sum_slots, the 2-byte length header subtracted). */
            _slot_sum_slots += (uint64_t)actual_slots;
            _slot_sum_bytes += (uint64_t)actual_byte_count;
            if (actual_byte_count > _slot_max_bytes_per_chunk)
                _slot_max_bytes_per_chunk = actual_byte_count;
            if (actual_slots > _slot_max_slots_per_chunk)
                _slot_max_slots_per_chunk = actual_slots;

            if (hcount > 0) {
                /* Read this chunk's hit records into a scratch (reuse d->h_hits
                 * tail region is unsafe; read into d->h_hits[G..] only after
                 * resolve). Read into a small local buffer per chunk. */
                size_t hbytes = (size_t)hcount * GPU_HIT_STRIDE * sizeof(uint32_t);
                uint32_t *chunk_hits = (uint32_t *)malloc(hbytes);
                if (!chunk_hits) {
                    fprintf(stderr,
                        "FATAL: %s:%d GPU[%d] on %s: chunked chunk_hits malloc(%zu) "
                        "failed (chunk=%zu)\n",
                        __FILE__, __LINE__, dev_idx, hostname, hbytes, c);
                    exit(1);
                }
                err = clEnqueueReadBuffer(d->queue, d->b_hits, CL_TRUE,
                                          0, hbytes, chunk_hits, 0, NULL, NULL);
                if (err != CL_SUCCESS) {
                    fprintf(stderr,
                        "FATAL: %s:%d GPU[%d] on %s: chunked b_hits readback "
                        "(chunk=%zu) failed (err=%d)\n",
                        __FILE__, __LINE__, dev_idx, hostname, c, err);
                    exit(1);
                }

                /* Resolve EACH hit's plaintext into the arena NOW (before the
                 * next chunk's kernel A clobbers b_proto_packed_buf). */
                for (uint32_t hi = 0; hi < hcount; hi++) {
                    uint32_t *he = chunk_hits + (size_t)hi * GPU_HIT_STRIDE;
                    uint32_t slot = he[0];

                    /* Was a FATAL past GPU_PACKED_MAX_HITS (before that a
                     * silent `break`): both arrays grow now, without bound. */
                    if (G == 0xFFFFFFFFu)
                        GPU_FATAL("chunked proto hit ordinal overflows uint32 "
                                  "(chunk=%zu op=%d) on dev %d", c, op, dev_idx);
                    if ((size_t)G >= d->h_proto_resolved_off_cap) {
                        size_t nc = d->h_proto_resolved_off_cap * 2u;
                        uint32_t *no = (uint32_t *)realloc(
                            d->h_proto_resolved_off, nc * sizeof(uint32_t));
                        if (!no)
                            GPU_FATAL("chunked h_proto_resolved_off realloc(%zu) "
                                      "failed on dev %d", nc, dev_idx);
                        d->h_proto_resolved_off = no;
                        d->h_proto_resolved_off_cap = nc;
                    }
                    ocl_hits_reserve(d, dev_idx, (size_t)G + 1u);

                    /* A hit whose slot cannot be resolved is a hit the replay
                     * would drop with nothing printed; the CPU skipped the
                     * candidate, so that is a lost recovery.  Fatal
                     * (2026-11-14), like the rest of this path. */
                    if ((size_t)slot >= sub_slots) {
                        fprintf(stderr,
                            "FATAL: %s:%d GPU[%d] on %s: chunked proto hit names "
                            "slot %u outside kernel A's %zu (chunk=%zu op=%d)\n",
                            __FILE__, __LINE__, dev_idx, hostname, slot,
                            sub_slots, c, op);
                        exit(1);
                    }
                    uint32_t wpos = 0;
                    err = clEnqueueReadBuffer(d->queue, d->b_proto_chunk_index,
                                              CL_TRUE,
                                              (size_t)slot * sizeof(uint32_t),
                                              sizeof(uint32_t), &wpos, 0, NULL, NULL);
                    if (err != CL_SUCCESS) {
                        fprintf(stderr,
                            "FATAL: %s:%d GPU[%d] on %s: chunked targeted chunk_index "
                            "readback (chunk=%zu slot=%u) failed (err=%d)\n",
                            __FILE__, __LINE__, dev_idx, hostname, c, slot, err);
                        exit(1);
                    }
                    /* [len lo][len hi][bytes]: read the length, then the bytes. */
                    uint8_t lenb[2] = {0, 0};
                    if ((size_t)wpos + 2u <= (size_t)actual_byte_count) {
                        err = clEnqueueReadBuffer(d->queue, d->b_proto_packed_buf,
                                                  CL_TRUE, (size_t)wpos, 2u,
                                                  lenb, 0, NULL, NULL);
                        if (err != CL_SUCCESS) {
                            fprintf(stderr,
                                "FATAL: %s:%d GPU[%d] on %s: chunked targeted length "
                                "readback (chunk=%zu slot=%u wpos=%u) failed (err=%d)\n",
                                __FILE__, __LINE__, dev_idx, hostname, c, slot,
                                wpos, err);
                            exit(1);
                        }
                    }
                    uint32_t plen = (uint32_t)lenb[0] | ((uint32_t)lenb[1] << 8);
                    if ((size_t)wpos + 2u > (size_t)actual_byte_count
                        || (size_t)wpos + 2u + plen > (size_t)actual_byte_count) {
                        fprintf(stderr,
                            "FATAL: %s:%d GPU[%d] on %s: chunked proto hit names "
                            "slot %u (wpos=%u plen=%u) outside kernel A's output "
                            "(bytes=%u chunk=%zu op=%d)\n",
                            __FILE__, __LINE__, dev_idx, hostname, slot, wpos,
                            plen, actual_byte_count, c, op);
                        exit(1);
                    }

                    /* Grow arena if needed. [len lo][len hi][bytes] */
                    size_t rec_bytes = (size_t)2u + plen;
                    if (d->h_proto_resolved_buf_used + rec_bytes
                            > d->h_proto_resolved_buf_cap) {
                        size_t newcap = d->h_proto_resolved_buf_cap * 2u;
                        while (newcap < d->h_proto_resolved_buf_used + rec_bytes)
                            newcap *= 2u;
                        uint8_t *nb = (uint8_t *)realloc(d->h_proto_resolved_buf, newcap);
                        if (!nb) {
                            fprintf(stderr,
                                "FATAL: %s:%d GPU[%d] on %s: chunked resolved arena "
                                "realloc(%zu) failed\n",
                                __FILE__, __LINE__, dev_idx, hostname, newcap);
                            exit(1);
                        }
                        d->h_proto_resolved_buf = nb;
                        d->h_proto_resolved_buf_cap = newcap;
                    }

                    /* Store record at arena offset; record offset keyed by G. */
                    size_t arena_off = d->h_proto_resolved_buf_used;
                    err = clEnqueueReadBuffer(d->queue, d->b_proto_packed_buf,
                                              CL_TRUE, (size_t)wpos, rec_bytes,
                                              d->h_proto_resolved_buf + arena_off,
                                              0, NULL, NULL);
                    if (err != CL_SUCCESS) {
                        fprintf(stderr,
                            "FATAL: %s:%d GPU[%d] on %s: chunked targeted packed_buf "
                            "readback (chunk=%zu slot=%u wpos=%u bytes=%zu) failed "
                            "(err=%d)\n",
                            __FILE__, __LINE__, dev_idx, hostname, c, slot,
                            wpos, rec_bytes, err);
                        exit(1);
                    }
                    if (arena_off > 0xFFFFFFFFu)
                        GPU_FATAL("chunked resolved arena offset %zu overflows "
                                  "uint32 (op=%d) on dev %d", arena_off, op, dev_idx);
                    d->h_proto_resolved_buf_used += rec_bytes;
                    d->h_proto_resolved_off[G] = (uint32_t)arena_off;

                    /* Rewrite hit record into d->h_hits at ordinal G: entry[0]=G,
                     * entries [1..18] copied verbatim from the chunk hit. */
                    uint32_t *out = d->h_hits + (size_t)G * GPU_HIT_STRIDE;
                    out[0] = G;
                    for (int w = 1; w < GPU_HIT_STRIDE; w++) out[w] = he[w];
                    G++;
                }
                free(chunk_hits);
            }

            /* Hit buffer full: re-run kernel B for the hits it could not
             * store (the resolved ones above keep their dedup bits). */
            if (gpu_opencl_proto_take_ovr(d, dev_idx, op, "chunked"))
                goto kbc_redispatch;

            sub_start += this_count;   /* advance past this (sub)span */
        } /* while sub_start */
    } /* for chunks */

    *nhits_out = (int)G;

    /* Phase 1 stage-timing publish (2026-05-29, UNCOMMITTED).
     * Push the aggregate kernel A+B device time + derived host_gap into the
     * per-thread last-stage statics so gpujob_opencl.c's trace emitter
     * (path=kernelB_saltaxis line) prints non-zero values for the chunked
     * path. host_gap is computed as the wall span of the chunked dispatch
     * on the device clock (first kernel-A start -> last kernel-B end)
     * MINUS the sum of all kernel A+B device times — i.e., the total time
     * the GPU was idle while the host did per-chunk bookkeeping
     * (state readback, hit readback, targeted plaintext fetches, kernel B
     * argbinds, b_hit_count zero-write, etc.).
     *
     * The wall_us field that gpujob_opencl.c already measures is the
     * caller-observed dispatch wall, which includes the one-time word-payload
     * write before the loop and the helper return — the on-device span is
     * the more direct measure of "kernel A+B+gap". */
    if (_stage_valid_any) {
        _kb_last_kernel_a_us = _ka_us_sum;
        _kb_last_kernel_b_us = _kb_us_sum;
        uint64_t span_us = (uint64_t)(_last_b_end - _first_a_start) / 1000ULL;
        uint64_t kernels_us = _ka_us_sum + _kb_us_sum;
        _kb_last_host_gap_us = (span_us > kernels_us)
                             ? (span_us - kernels_us) : 0;
        _kb_last_queue_wait_a_us = 0;     /* not measured on chunked path */
        _kb_last_stage_valid = 1;
    }

    /* Per-dispatch one-shot diagnostic for the perf-investigation report.
     * Emits ONCE per device per process for the chunked path: total chunks
     * issued, aggregate slot+byte traffic, derived average emit_len, and the
     * per-chunk peak. Greppable for the Phase 1 bandwidth analysis. Cheap
     * (single fprintf per dispatch, gated to first-fire). Drop after the
     * investigation closes. */
    if (_stage_valid_any) {
        static int _bw_first[MAX_GPU_DEVICES] = {0};
        if (dev_idx >= 0 && dev_idx < MAX_GPU_DEVICES && !_bw_first[dev_idx]) {
            _bw_first[dev_idx] = 1;
            double avg_emit_len = 0.0;
            if (_slot_sum_slots > 0) {
                /* sum_bytes = sum_slots * (2 + avg_emit_len). */
                avg_emit_len = ((double)_slot_sum_bytes / (double)_slot_sum_slots) - 2.0;
            }
            uint64_t span_us = (uint64_t)(_last_b_end - _first_a_start) / 1000ULL;
            uint64_t kernels_us = _ka_us_sum + _kb_us_sum;
            uint64_t gap_us = (span_us > kernels_us) ? (span_us - kernels_us) : 0;
            fprintf(stderr,
                "[perf-chunked] GPU[%d]: chunks=%zu K=%zu num_words=%u n_rules=%u "
                "ka_us=%llu kb_us=%llu gap_us=%llu span_us=%llu G=%u "
                "slot_sum=%llu byte_sum=%llu avg_emit_len=%.1f "
                "max_slots_per_chunk=%u max_bytes_per_chunk=%u\n",
                dev_idx, num_rule_chunks, K, num_words, n_rules,
                (unsigned long long)_ka_us_sum,
                (unsigned long long)_kb_us_sum,
                (unsigned long long)gap_us,
                (unsigned long long)span_us,
                G,
                (unsigned long long)_slot_sum_slots,
                (unsigned long long)_slot_sum_bytes,
                avg_emit_len,
                _slot_max_slots_per_chunk,
                _slot_max_bytes_per_chunk);
        }
    }

    return d->h_hits;
}

/* Deliverable 4: Sibling dispatch entry point.
 *
 * gpu_opencl_kernelb_dispatch_proto — two-kernel pipeline prototype dispatch
 * for JOB_MD5MD5SALT via the cand_rules_phase0 (A) + kernelb_md5md5salt_*
 * (B) kernel pair.
 *
 * CALLER CONTRACT:
 *   - gpu_opencl_set_rules() must have been called on dev_idx.
 *   - gpu_opencl_set_salts() must have been called with at least 1 salt.
 *   - packed_words/packed_size/word_offset/num_words follow the same
 *     convention as gpu_opencl_dispatch_md5_rules().
 *
 * RETURN: pointer to d->h_hits (same as gpu_opencl_dispatch_md5_rules),
 *   or NULL on failure / env-flag not set / device disabled.
 *
 * This function is a SIBLING to gpu_opencl_dispatch_md5_rules — it does
 * NOT call, modify, or replace that function. */
uint32_t *gpu_opencl_kernelb_dispatch_proto(int dev_idx,
    const char *packed_words, uint32_t packed_size,
    const uint32_t *word_offset, uint32_t num_words,
    int op, uint64_t mask_start, uint32_t mask_count, int *nhits_out)
{
    *nhits_out = 0;
    if (dev_idx >= 0 && dev_idx < GPUJOB_MAX_DEVS) {
        gpu_opencl_proto_mfirst[dev_idx] = mask_start;
        gpu_opencl_proto_mcount[dev_idx] = mask_count;
    }

    /* Phase 4 sub-phase 4a.1 (2026-05-21): production gate for
     * JOB_MD5MD5SALT. Codegen-via-this-dispatcher is the new production
     * default; the legacy MDXFIND_KERNEL_B_PROTO + MDXFIND_KERNEL_A_PROTO
     * env-flag predicates are dropped here so default `-m e347 -G 0`
     * routes through the proto dispatcher (which now selects the codegen
     * kernel B via gpu_opencl_kernelb_codegen_kernel; the legacy
     * hand-written kernel remains reachable only via MDXFIND_HX_CODEGEN=0
     * inside the kernel-selection block below). Per
     * feedback_gpu_init_gate_for_non_gpu_ops_dispatch.md the parallel
     * mdxfind.c need_gpu override has also been broadened.
     *
     * Sub-phase 5a.5 (2026-05-22): the seven 5a-eligible MAKE_MD5PASS
     * family JOB enums (e122/e159/e161/e163/e165/e167/e169) are accepted
     * via the gpu_codegen_kernelb_family_md5pass_eligible() helper.
     * The kernel-selection block below uses gpu_opencl_kernelb_codegen_-
     * kernel_for(d, dev_idx, op) to look up the right per-JOB cl_kernel
     * (per-JOB slot map established in 5a.2). Family kernels share the
     * 16-arg signature with e347; bound salt buffers are IGNORED by the
     * family body since the family is unsalted -- the upstream gpujob_-
     * opencl.c route gate uploads a zero-byte placeholder salt entry
     * for family ops so the bound salt buffers are non-NULL. */
    /* Auto-dispatcher (2026-05-31): admission predicate for the proto
     * dispatcher. Originally env-gated on MDXFIND_EXPERIMENT_RULES_-
     * CODEGEN_MD5=1; with the env retirement (per project_codegen_-
     * auto_dispatch_spec_2026-05-31.md), the upstream route gate at
     * gpu/gpujob_opencl.c is the SOLE admission control point. If the
     * route gate's auto-dispatcher pick was LEGACY, the proto path
     * isn't invoked for these ops -- so checking the op set alone here
     * is correct.
     *
     * The 4 unsalted single-hash primitives (MD5/MD4/SHA1RAW/SHA256RAW)
     * are admitted unconditionally at this gate; whether the upstream
     * actually routes them here is the auto-dispatcher's decision.
     * JOB_MD5RAW (e33) intentionally excluded (binary-output variant).
     * The local flag name `_exp_md5` is retained for diff hygiene; its
     * semantic role is "unsalted-single codegen route active". */
    int _exp_md5 = (op == JOB_MD5 || op == JOB_MD4
                    || op == JOB_SHA1RAW || op == JOB_SHA256RAW);
    if (op != JOB_MD5MD5SALT
        && !gpu_codegen_kernelb_family_md5pass_eligible(op)
        && !_exp_md5) {
        return NULL;
    }

    if (!ocl_ready || dev_idx < 0 || dev_idx >= num_gpu_devs) return NULL;
    if (!packed_words || packed_size == 0 || !word_offset || num_words == 0) return NULL;

    struct gpu_device *d = &gpu_devs[dev_idx];
    if (d->device_disabled) return NULL;

    /* Upload the COMBINED byte+UTF-32 rule program and the case tables before
     * anything reads d->gpu_n_rules, because this call REPLACES it with the
     * UTF-32 rule count -- the pre-filter admits rules the byte compiler
     * refuses, so the two counts are not always equal and a grid sized from the
     * byte count would walk the wrong number of rules.
     *
     * The template path gets this from gpu_opencl_dispatch_md5_rules; the
     * kernel-A/B path does not go through that function at all, so without this
     * the device still holds the BYTE-ONLY program: rule_offset has n_rules
     * entries rather than 2*n_rules, the read of the second half is past the
     * end, b_u32_case_tab is NULL, and every pair falls to the byte engine.
     * Not loud -- e347 and the five MAKE_MD5PASS ops simply reported 0 hits
     * with the pipeline visibly firing and the candidate count right. The Metal
     * twin needs no equivalent because metal_upload_rules_lazy runs on every
     * rules dispatch and carries the `-8` swap itself. */
    if (gpu_u32_active()) (void)gpu_opencl_u32_rules_lazy(d, dev_idx);

    if (d->gpu_n_rules <= 0) return NULL;

    /* Build kernel A + B programs (lazy, once per device). */
    if (gpu_opencl_kernelb_build_prog(d, dev_idx) < 0) {
        /* Gate 6 soft-gate: return NULL so caller falls through to
         * template_phase0 via the existing rules-engine dispatch path. */
        return NULL;
    }

    /* Gate 8 stderr marker per feedback_verify_gpu_fired_post_build.md:
     * confirm kernel B actually fires (not silent CPU fallback). Emitted
     * on first dispatch per device, gated on GPU_DEBUG_FPRINTF so it
     * fires in debug builds and can be grepped from stderr. */
    {
        static int _kernelb_first[MAX_GPU_DEVICES] = {0};
        if (dev_idx >= 0 && dev_idx < MAX_GPU_DEVICES
            && !_kernelb_first[dev_idx]) {
            _kernelb_first[dev_idx] = 1;
            GPU_DEBUG_FPRINTF(stderr,
                "OpenCL GPU[%d]: kernel B PROTO dispatch fired "
                "(op=JOB_MD5MD5SALT=%d, n_words=%u, n_rules=%d)\n",
                dev_idx, op, num_words, d->gpu_n_rules);
            /* Always print this marker to stderr regardless of debug build
             * so Phase 4 validation can grep for it. */
            fprintf(stderr,
                "OpenCL GPU[%d]: kernel B PROTO dispatch fired "
                "(op=%d n_words=%u n_rules=%d)\n",
                dev_idx, op, num_words, d->gpu_n_rules);
        }
    }

    cl_int err;
    uint32_t n_rules  = (uint32_t)d->gpu_n_rules;

    /* RULE-AXIS CHUNKING (Option A, 2026-05-29). Decide whether the full
     * (word x rule) candidate buffer fits the per-device cap in ONE dispatch.
     *   max_packed_full = num_words * n_rules * gpu_opencl_proto_slot_bytes()
     *   K (rules/chunk)  = max(1, cap_bytes / (num_words * slot bytes))
     *   num_rule_chunks  = ceil(n_rules / K)
     * If num_rule_chunks <= 1 the dispatch degenerates to the EXISTING single-
     * dispatch body below — bit-identical to the pre-chunking path (e347 /
     * small-rule-count PRODUCTION safety, spec §1e/I4). Only num_rule_chunks
     * > 1 enters the dedicated multi-chunk helper (rule-axis loop +
     * resolved-plaintext arena), which fully owns the dispatch and returns. */
    {
        size_t cap_bytes = gpu_opencl_proto_cand_cap_bytes(d, dev_idx);
        size_t per_word_rule_bytes = (size_t)num_words * gpu_opencl_proto_slot_bytes();
        size_t K = (per_word_rule_bytes > 0)
                 ? (cap_bytes / per_word_rule_bytes) : (size_t)n_rules;
        if (K == 0) K = 1;
        size_t num_rule_chunks = ((size_t)n_rules + K - 1) / K;

        if (num_rule_chunks > 1) {
            /* Multi-chunk path: dedicated helper owns the whole dispatch. */
            return gpu_opencl_kernelb_dispatch_proto_chunked(
                d, dev_idx, packed_words, packed_size, word_offset,
                num_words, op, n_rules, K, num_rule_chunks, _exp_md5,
                nhits_out);
        }
        /* Single-chunk degenerate path: make sure the accessor uses the
         * LEGACY h_proto_* staging (a prior multi-chunk dispatch on this
         * device may have left proto_resolved_active=1). */
        d->proto_resolved_active = 0;
    }

    /* Phase 5 stage-timing (2026-05-20): per-kernel cl_events captured below
     * so clGetEventProfilingInfo can disaggregate kernel A vs kernel B vs
     * host-gap (kernel A end -> kernel B start) timing from the call-site
     * wall_us. Only consumed when queue was created with CL_QUEUE_PROFILING_-
     * ENABLE (MDXFIND_DISPATCH_TRACE or MDXFIND_KERNEL_TRACE env vars).
     * Events are released at the end of this function regardless of profiling
     * enable state — passing NULL to clReleaseEvent is well-defined no-op. */
    cl_event _kb_ev_a = NULL;
    cl_event _kb_ev_b = NULL;

    /* --- 1. Size and (re)allocate prototype buffers ---
     *
     * Worst-case slot count = num_words * n_rules (all (word,rule) pairs
     * emit a candidate — rejection-free, no-op-free upper bound).
     * Worst-case packed bytes = slot_count * gpu_opencl_proto_slot_bytes()
     * (2-byte length + the longest candidate kernel A can emit), so kernel
     * A cannot overflow. */
    size_t max_slots       = (size_t)num_words * (size_t)n_rules;
    size_t max_packed      = max_slots * gpu_opencl_proto_slot_bytes();
    int mask_on = gpu_opencl_proto_mask_resolve(d, dev_idx, op);
    if (max_packed < MIN_BUFFER_BYTES) max_packed = MIN_BUFFER_BYTES;

    if (gpu_opencl_kernelb_ensure_proto_bufs(d, dev_idx, max_packed, max_slots) < 0)
        return NULL;

    /* --- 2. Zero-init b_proto_kernelA_state before each dispatch ---
     * Contract S7.2: host zeroes slot_counter, byte_counter, overflow_flag
     * before kernel A dispatch. Using a synchronous write of zeros
     * (calloc buffer) per hashcat host-buffer discipline. */
    memset(d->h_proto_kernelA_state, 0, 3u * sizeof(uint32_t));
    err = clEnqueueWriteBuffer(d->queue, d->b_proto_kernelA_state, CL_TRUE,
                               0, 3u * sizeof(uint32_t),
                               d->h_proto_kernelA_state,
                               0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr,
            "FATAL: %s:%d OpenCL GPU[%d]: b_proto_kernelA_state zero-write "
            "failed (err=%d)\n",
            __FILE__, __LINE__, dev_idx, err);
        exit(1);
    }

    /* --- 3. Assemble payload for kernel A ---
     * Payload layout mirrors md5_rules_phase0: [OCLParams][hit_count=0]
     * [word_offset[num_words]][packed_words...].
     * We reuse d->b_dispatch_payload for the payload upload (same format).
     * OCLParams.packed_size = max_packed (capacity for kernel A). */
    size_t payload_woff_bytes = (size_t)num_words * sizeof(uint32_t);
    size_t payload_size = 128u + 4u + payload_woff_bytes + (size_t)packed_size;

    /* Grow dispatch_payload if needed. */
    if (!d->b_dispatch_payload || payload_size > d->dispatch_payload_cap) {
        if (d->b_dispatch_payload) clReleaseMemObject(d->b_dispatch_payload);
        void *new_host = calloc(1, payload_size);
        if (!new_host) {
            fprintf(stderr,
                "FATAL: %s:%d OpenCL GPU[%d]: proto dispatch_payload "
                "calloc(%zu) failed\n",
                __FILE__, __LINE__, dev_idx, payload_size);
            exit(1);
        }
        if (d->h_dispatch_payload) free(d->h_dispatch_payload);
        d->h_dispatch_payload = new_host;
        d->h_dispatch_payload_cap = payload_size;

        /* READ_WRITE: kernel B sets the overflow flag at offset 100. */
        d->b_dispatch_payload = clCreateBuffer(d->ctx,
            CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR,
            payload_size, d->h_dispatch_payload, &err);
        if (!d->b_dispatch_payload || err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d OpenCL GPU[%d]: proto b_dispatch_payload "
                "alloc(%zu) failed (err=%d)\n",
                __FILE__, __LINE__, dev_idx, payload_size, err);
            exit(1);
        }
        d->dispatch_payload_cap = payload_size;
    }

    /* Fill payload in host staging buffer. */
    {
        uint8_t *staging = (uint8_t *)d->h_dispatch_payload;

        /* OCLParams at offset 0. */
        OCLParams params;
        memset(&params, 0, sizeof(params));
        params.compact_mask     = d->compact_mask;
        params.num_words        = num_words;
        params.num_rules        = n_rules;         /* sub-phase 1a.2 rename */
        params.max_probe        = 256;
        params.hash_data_count  = d->hash_data_count;
        params.max_hits         = GPU_PACKED_MAX_HITS;
        params.overflow_count   = d->overflow_count;
        /* Iter v1 (2026-05-31, project_codegen_iteration_v1_spec_-
         * 2026-05-31.md): thread the user's -i value from the device-
         * resident d->max_iter (set by gpu_opencl_set_max_iter from
         * Maxiter at gpujob init). The codegen kernel B unsalted-single
         * body now wraps probe with a runtime for-loop over [1..mi].
         * Pre-iter-v1 hardcoded 1; legacy md5_rules_phase0 always read
         * this field, so the codegen path now matches that contract. */
        params.max_iter         = (d->max_iter < 1) ? 1u : (uint32_t)d->max_iter;
        params.salt_start       = 0;               /* kernel B reads this; host sets per salt-page below */
        params.num_salts        = (uint32_t)d->salts_count;
        /* base_word_idx: set to 0 here; will be overwritten per-chunk if chunking
         * is ever added. For the prototype single-dispatch case, 0 is correct
         * (all widx values are absolute from 0). */
        params.base_word_idx    = 0;
        params.packed_size      = (uint32_t)max_packed;  /* capacity for kernel A */
        memcpy(staging, &params, sizeof(params));

        /* hit_count at offset 128. */
        uint32_t zero32 = 0;
        memcpy(staging + 128, &zero32, 4);

        /* word_offset array at offset 132. */
        memcpy(staging + 132, word_offset, payload_woff_bytes);

        /* packed_words at offset 132 + woff_bytes. */
        memcpy(staging + 132 + payload_woff_bytes, packed_words, packed_size);
    
        /* UTF-32 path.  Two things the byte path does not need, both on the
         * PAYLOAD COPY and never on the caller's array (the hit replay in
         * gpujob_opencl.c reads g->word_offset back and masks nothing):
         *
         *  - the per-word CLASS in word_offset bits 30-31, which is what
         *    routes each (word, rule) pair to an engine.  Without it every
         *    word reads as class A and the byte engine silently answers for
         *    class-W words -- a correct-looking run with wrong candidates.
         *  - params.num_masks as the base of rule_offset's SECOND half.
         *    It is 0 on every byte-mode kernel-A dispatch and unread by
         *    cand_rules_phase0; params.num_rules cannot serve because it is
         *    the per-CHUNK rule count under rule-axis chunking. */
        if (gpu_u32_active()) {
            uint32_t *pwoff = (uint32_t *)(staging + 132);
            const unsigned char *ppk =
                (const unsigned char *)(staging + 132 + payload_woff_bytes);
            uint32_t cls_counts[3];
            gpu_u32_tag_word_offsets(pwoff, num_words, ppk, cls_counts);
            ((OCLParams *)staging)->num_masks = (uint32_t)d->gpu_n_rules;
        }
        /* -E / -a: tag each word's local-part length into the PAYLOAD COPY's
         * word_offset, bits 22-29.  Outside the gpu_u32_active() block on
         * purpose: -E is independent of -8, so this must run in byte mode too.
         * Both taggers are non-destructive, so their order does not matter.
         * NEVER the jobg slot's array -- the host hit replay reads that one and
         * masks nothing; see gpu_u32_tag_word_offsets. */
        if (EmailLocal || Email) {
            gpu_tag_head_lens((uint32_t *)(staging + 132), num_words,
                              (const unsigned char *)(staging + 132 + payload_woff_bytes));
        }
    }

    /* Upload payload to GPU. CL_TRUE = synchronous per hashcat pattern. */
    err = clEnqueueWriteBuffer(d->queue, d->b_dispatch_payload, CL_TRUE,
                               0, payload_size, d->h_dispatch_payload,
                               0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr,
            "FATAL: %s:%d OpenCL GPU[%d]: proto dispatch_payload write "
            "failed (err=%d)\n",
            __FILE__, __LINE__, dev_idx, err);
        exit(1);
    }

    /* --- 4. Set kernel A args and enqueue (6-arg signature per gpu_kernel_a_rules.cl) ---
     *   arg 0: __global uchar *payload
     *   arg 1: __global const uchar *rule_program
     *   arg 2: __global const uint *rule_offset
     *   arg 3: __global uchar *b_packed_buf      (proto exclusive)
     *   arg 4: __global uint *b_chunk_index       (proto exclusive)
     *   arg 5: __global volatile uint *b_kernelA_state */
    {
        cl_kernel ka = d->kern_kernel_a_rules;
        int a = 0;
        cl_int e;
#define KARG(k, n, s, v) do { cl_int _e = clSetKernelArg(k, n, s, v); \
    if (_e != CL_SUCCESS) { \
        fprintf(stderr, "FATAL: %s:%d GPU[%d]: kernel A arg %d failed (err=%d)\n", \
                __FILE__, __LINE__, dev_idx, n, _e); exit(1); } } while(0)
        KARG(ka, a++, sizeof(cl_mem), &d->b_dispatch_payload);
        KARG(ka, a++, sizeof(cl_mem), &d->b_rule_program);
        KARG(ka, a++, sizeof(cl_mem), &d->b_rule_offset);
        KARG(ka, a++, sizeof(cl_mem), &d->b_proto_packed_buf);
        KARG(ka, a++, sizeof(cl_mem), &d->b_proto_chunk_index);
        KARG(ka, a++, sizeof(cl_mem), &d->b_proto_kernelA_state);
        /* UTF-32 path: see the chunked twin above. */
        if (gpu_u32_active())
            KARG(ka, a++, sizeof(cl_mem), &d->b_u32_case_tab);
#undef KARG
        (void)e;

        /* global_size = num_words * n_rules (same as md5_rules_phase0 geometry) */
        size_t gsize_a = (size_t)num_words * (size_t)n_rules;
        size_t lsize_a = 64;  /* conservative; matches rules-engine WG=64 */
        /* Pad global to WG multiple. */
        gsize_a = ((gsize_a + lsize_a - 1) / lsize_a) * lsize_a;

        /* Phase 5 stage-timing (2026-05-20): capture kernel A event for
         * clGetEventProfilingInfo readback after both kernels complete.
         * Profiling-enable check is done at the readback site, not here —
         * passing a non-NULL event arg is safe regardless of queue props
         * (returns a valid event the host can wait on or release). */
        err = clEnqueueNDRangeKernel(d->queue, ka, 1,
                                     NULL, &gsize_a, &lsize_a,
                                     0, NULL, &_kb_ev_a);
        if (err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d OpenCL GPU[%d]: kernel A enqueue failed (err=%d)\n",
                __FILE__, __LINE__, dev_idx, err);
            exit(1);
        }
    }

    /* --- 5. Read back b_proto_kernelA_state to bridge slot_counter -> params.num_words ---
     * FIFO ordering in a single in-order queue guarantees kernel A completes
     * before this CL_TRUE read returns. NO explicit event chain (design §2
     * + feedback_hashcat_host_buffer_pattern.md — the Win-NVIDIA event-chain
     * failure mode from Shooter rev 1.85->1.91). */
    uint32_t state[3] = {0, 0, 0};
    err = clEnqueueReadBuffer(d->queue, d->b_proto_kernelA_state, CL_TRUE,
                              0, 3u * sizeof(uint32_t), state,
                              0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr,
            "FATAL: %s:%d OpenCL GPU[%d]: b_proto_kernelA_state readback "
            "failed (err=%d)\n",
            __FILE__, __LINE__, dev_idx, err);
        exit(1);
    }

    uint32_t actual_slots      = state[0];  /* KERNELA_STATE_SLOT_COUNTER */
    uint32_t actual_byte_count = state[1];  /* KERNELA_STATE_BYTE_COUNTER */
    uint32_t overflow_flag     = state[2];  /* KERNELA_STATE_OVERFLOW_FLAG */


    /* --- 5b. Host-side hit-replay staging (Phase 4, 2026-05-19; targeted-
     * readback rewrite 2026-05-29). Per contract §7.1 the matched plaintext is
     * at h_proto_packed_readback[h_proto_index_readback[slot]]. Kernel B reads
     * the candidate buffer DIRECTLY from its GPU cl_mem (b_proto_packed_buf +
     * b_proto_chunk_index args) — so the host copy is NOT needed by the kernels;
     * it exists solely so the host can map a hit slot -> plaintext for the
     * replay below (gpu_opencl_kernelb_proto_plaintext, called from
     * gpujob_opencl.c). Hits are RARE, so copying the ENTIRE candidate buffer
     * (GB-scale on rule-heavy workloads) every dispatch dominated GPU time
     * (host_gap was 71-93%). We now:
     *   (a) allocate the host staging buffers to the worst-case caps here
     *       (cheap calloc; NO PCIe traffic) so the accessor's bounds checks
     *       pass and the post-kernel-B targeted writes land in-bounds; AND
     *   (b) populate them with a TARGETED, hits-only readback AFTER kernel B
     *       (below, just past the hit-count read) — a handful of small reads
     *       (KB, not GB) instead of the full buffer.
     * The whole-buffer readback for the MDXFIND_KERNEL_A_TRACE dump channel
     * was removed with that env var's last reader (2026-11-14).
     * Skip if overflow or zero-slot (no hits possible). */
    {
        if (!overflow_flag && actual_slots > 0) {
            /* Ensure host staging is large enough (allocation only — no copy). */
            if (actual_byte_count > d->h_proto_packed_readback_cap) {
                free(d->h_proto_packed_readback);
                d->h_proto_packed_readback = calloc(1, actual_byte_count + MIN_BUFFER_BYTES);
                if (!d->h_proto_packed_readback) {
                    fprintf(stderr, "FATAL: %s:%d GPU[%d]: h_proto_packed_readback calloc failed\n",
                            __FILE__, __LINE__, dev_idx);
                    exit(1);
                }
                d->h_proto_packed_readback_cap = actual_byte_count + MIN_BUFFER_BYTES;
            }
            size_t index_bytes = (size_t)actual_slots * sizeof(uint32_t);
            if (index_bytes > d->h_proto_index_readback_cap) {
                free(d->h_proto_index_readback);
                d->h_proto_index_readback = calloc(1, index_bytes + MIN_BUFFER_BYTES);
                if (!d->h_proto_index_readback) {
                    fprintf(stderr, "FATAL: %s:%d GPU[%d]: h_proto_index_readback calloc failed\n",
                            __FILE__, __LINE__, dev_idx);
                    exit(1);
                }
                d->h_proto_index_readback_cap = index_bytes + MIN_BUFFER_BYTES;
            }

        }

    }

    if (overflow_flag) {
        /* The buffer holds gpu_opencl_proto_slot_bytes() per (word, rule), so
         * this cannot happen.  It used to print a line and skip kernel B,
         * which dropped every candidate of the batch: the CPU had already
         * skipped them (C2.3), so the run ended clean with them unhashed.
         * Fatal, per external-failures-are-fatal (2026-11-14, as Metal). */
        char hn[256];
        mdx_gethostname(hn, sizeof(hn));
        fprintf(stderr,
            "FATAL: %s:%d OpenCL GPU[%d]: kernel A overflow "
            "(slots=%u bytes=%u packed_cap=%zu op=%d) on %s -- the "
            "candidate buffer is sized so this cannot happen\n",
            __FILE__, __LINE__, dev_idx, actual_slots, actual_byte_count,
            max_packed, op, hn);
        exit(1);
    }

    if (actual_slots == 0) {
        /* Kernel A produced zero candidates (all rejected or no-op-suppressed).
         * No kernel B dispatch needed. */
        *nhits_out = 0;
        return d->h_hits;
    }

    /* --- 6. Update params for kernel B ---
     * Contract §7.3: packed_size transitions from capacity (pre-A)
     * to actual (pre-B). num_words transitions from input count to
     * output slot count. */
    {
        uint8_t *staging = (uint8_t *)d->h_dispatch_payload;
        OCLParams *p = (OCLParams *)staging;
        p->num_words   = actual_slots;        /* output: slot count from kernel A */
        p->packed_size = actual_byte_count;   /* output: bytes written by kernel A */
        /* base_word_idx stays 0 (single-chunk dispatch in prototype). */
        /* salt_start: use 0 for single-salt prototype dispatch. A multi-salt
         * loop would issue one kernel B per salt, incrementing salt_start. */
        p->salt_start  = 0;
        /* -n/-N positions for the family kernel (0 = no mask). */
        p->n_prepend   = mask_on ? (uint32_t)gpu_mask_n_prepend : 0u;
        p->n_append    = mask_on ? (uint32_t)gpu_mask_n_append  : 0u;
        /* This job's mask slice (checklist 70); mask_base0 is the count. */
        p->mask_start  = gpu_opencl_proto_mfirst[dev_idx];
        p->mask_base0  = gpu_opencl_proto_mcount[dev_idx];
        /* Mask lanes per slot (checklist 76, gpujob.h); 0 = none. */
        p->mask_base1  = mask_on ? gpu_mask_lanes(actual_slots,
                             gpu_opencl_proto_mcount[dev_idx],
                             GPU_MASK_LANE_TARGET) : 0u;
        /* B3 overflow ledger, read back after kernel B. */
        p->overflow_first_set  = 0u;
        p->overflow_first_word = 0xFFFFFFFFu;
    }

    /* Re-upload the updated OCLParams section (only first 128 bytes changed). */
    err = clEnqueueWriteBuffer(d->queue, d->b_dispatch_payload, CL_TRUE,
                               0, sizeof(OCLParams), d->h_dispatch_payload,
                               0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr,
            "FATAL: %s:%d OpenCL GPU[%d]: proto params re-upload failed (err=%d)\n",
            __FILE__, __LINE__, dev_idx, err);
        exit(1);
    }

    /* Zero hit_count for kernel B (at payload offset 128). */
    {
        uint32_t zero32 = 0;
        err = clEnqueueWriteBuffer(d->queue, d->b_dispatch_payload, CL_TRUE,
                                   128, sizeof(uint32_t), &zero32,
                                   0, NULL, NULL);
        if (err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d OpenCL GPU[%d]: proto hit_count zero-write failed (err=%d)\n",
                __FILE__, __LINE__, dev_idx, err);
            exit(1);
        }
    }

    /* Hit buffer: NO pre-zero needed (2026-05-29). Previously the host did a
     * memset of the entire 1M-entry x HIT_STRIDE host buffer (~80 MB) plus a
     * synchronous CL_TRUE clEnqueueWriteBuffer of the same ~80 MB to the device
     * EVERY dispatch — gratuitous whole-buffer host traffic that dominated
     * host_gap on rule-light workloads (measured ~14-15 ms of a ~17 ms gap on
     * Pascal GTX 1080). It is redundant: every EMIT_HIT_* macro in gpu_common.cl
     * fully writes all HIT_STRIDE words of each slot it claims (meaningful
     * fields + an explicit zero-fill of the tail), and the host reads back only
     * the first hit_count slots (see step 9 below), all of which were claimed
     * and fully written by the kernel. Stale data beyond hit_count is never
     * read. Only the atomic slot counter (b_hit_count + payload offset 128)
     * needs zeroing; both are zeroed elsewhere (the payload hit_count at ~128
     * above, b_hit_count just below). */
    if (!d->b_hits || !d->h_hits) {
        /* h_hits / b_hits should already be allocated by gpu_opencl_init. */
        fprintf(stderr,
            "FATAL: %s:%d OpenCL GPU[%d]: b_hits/h_hits not allocated before proto dispatch\n",
            __FILE__, __LINE__, dev_idx);
        exit(1);
    }

    /* Phase 4 proto (2026-05-19): allocate b_hashes_shown if not yet allocated.
     * The EMIT_HIT_4_DEDUP_OR_OVERFLOW macro accesses hashes_shown[matched_idx]
     * when probe_compact_idx finds a match. Without this, passing NULL causes a
     * GPU crash (CL_OUT_OF_RESOURCES on the subsequent readback).
     * Sized to d->hash_data_count + d->overflow_count, same discipline as
     * dispatch_md5_rules. Uses MIN_BUFFER_BYTES floor per
     * feedback_min_buffer_bytes_discipline.md. */
    {
        size_t _hs_need = (size_t)d->hash_data_count + (size_t)d->overflow_count;
        if (_hs_need == 0) _hs_need = 1;
        if (!d->b_hashes_shown || _hs_need > d->hashes_shown_count) {
            if (d->b_hashes_shown) clReleaseMemObject(d->b_hashes_shown);
            size_t _hs_bytes = _hs_need * sizeof(uint32_t);
            if (_hs_bytes < MIN_BUFFER_BYTES) _hs_bytes = MIN_BUFFER_BYTES;
            cl_int _hs_err;
            d->b_hashes_shown = clCreateBuffer(d->ctx, CL_MEM_READ_WRITE,
                                               _hs_bytes, NULL, &_hs_err);
            if (_hs_err != CL_SUCCESS || !d->b_hashes_shown) {
                fprintf(stderr,
                    "FATAL: %s:%d GPU[%d]: proto b_hashes_shown alloc failed "
                    "(err=%d, %zu slots)\n",
                    __FILE__, __LINE__, dev_idx, _hs_err, _hs_need);
                exit(1);
            }
            d->hashes_shown_count = _hs_need;
            /* Zero-init: must start cleared so dedup bitfield is clean. */
            cl_int _fe = gpu_zero_buffer(d->queue, d->b_hashes_shown, _hs_bytes);
            if (_fe != CL_SUCCESS)
                GPU_FATAL("GPU[%d] b_hashes_shown zero fill %zu bytes err=%d",
                          dev_idx, _hs_bytes, _fe);
        } else {
            /* Buffer exists and is big enough: re-zero just the active slots. */
            size_t _hs_active = _hs_need * sizeof(uint32_t);
            cl_int _fe = gpu_zero_buffer(d->queue, d->b_hashes_shown, _hs_active);
            if (_fe != CL_SUCCESS)
                GPU_FATAL("GPU[%d] b_hashes_shown zero fill %zu bytes err=%d",
                          dev_idx, _hs_active, _fe);
        }
    }
    /* Also zero b_hit_count on device. */
    {
        uint32_t zero32 = 0;
        err = clEnqueueWriteBuffer(d->queue, d->b_hit_count, CL_TRUE,
                                   0, sizeof(uint32_t), &zero32,
                                   0, NULL, NULL);
        if (err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d OpenCL GPU[%d]: proto b_hit_count zero-write failed (err=%d)\n",
                __FILE__, __LINE__, dev_idx, err);
            exit(1);
        }
    }

    /* --- 7. Set kernel B args ---
     * Single kernel B (fine-grain salt-major + __local inner cache,
     * rev 1.4 rewrite 2026-05-20 per
     * project_two_kernel_kernelb_fine_grain_2026-05-20.md). Topology:
     *   1 WG = 1 (word, salt_chunk_of_WG_SIZE) pair
     *   1 thread = 1 (word, salt) tuple
     *   reqd_work_group_size(64,1,1) attribute on the kernel; host MUST
     *   pass lsize_b = wg_size (not NULL) to honor the attribute.
     *
     * Phase 4 sub-phase 4a.1 (2026-05-21): production kernel B is the
     * hx-codegen-emitted kernelb_hx_e347_phase0. Identical 16-arg
     * signature and reqd_work_group_size(64,1,1) attribute as the
     * historical hand-written kernel (R8 fix in hx_emit_opencl.c rev
     * 1.5) so all binding code below and the lsize=64 launch is
     * unchanged.
     *
     * Phase 4 sub-phase 4a.3 (2026-05-22): MDXFIND_HX_CODEGEN=0 opt-out
     * removed. The hand-written kernel B source files were deleted from
     * the working tree; codegen is the only OpenCL path for
     * JOB_MD5MD5SALT. The opt-out is retained ONLY as a FATAL diagnostic
     * so users who set MDXFIND_HX_CODEGEN=0 (e.g. from documentation
     * snapshots dated before 2026-05-22) get a clear deprecation message
     * rather than a silent behavior change. */
    /* hx codegen is unconditional; the MDXFIND_HX_CODEGEN=0 opt-out and
     * its FATAL diagnostic were removed 2026-09-16. */
    /* Sub-phase 5a.5 (2026-05-22): per-JOB kernel lookup. The 5a.1-era
     * shim gpu_opencl_kernelb_codegen_kernel() (which hardcoded
     * JOB_MD5MD5SALT) is retired here in favor of the per-JOB
     * _for(d, dev_idx, op) variant established in 5a.2. e347 hits the
     * same slot it always did; the 7 family JOBs each get their own
     * slot (lazy-init on first dispatch). */
    cl_kernel kb = gpu_opencl_kernelb_codegen_kernel_for(d, dev_idx, op);

    /* Kernel B arg layout (16 args, matching kernelb_md5md5salt_nocache_phase0
     * signature; salt-axis amortization, SALT_BATCH=64):
     *   arg  0: __global const uchar *payload
     *   arg  1: __global const uchar *b_packed_buf
     *   arg  2: __global const uint  *b_chunk_index
     *   arg  3: __global const uchar *salts
     *   arg  4: __global const uint  *salt_offsets
     *   arg  5: __global const ushort *salt_lens
     *   arg  6: __global const uint  *compact_fp
     *   arg  7: __global const uint  *compact_idx
     *   arg  8: __global const uchar *hash_data_buf
     *   arg  9: __global const ulong *hash_data_off
     *   arg 10: __global uint        *hits
     *   arg 11: __global volatile uint *hit_count
     *   arg 12: __global const ulong *overflow_keys
     *   arg 13: __global const uchar *overflow_hashes
     *   arg 14: __global const uint  *overflow_offsets
     *   arg 15: __global volatile uint *hashes_shown */
    {
        int a = 0;
#define KB_ARG(n, s, v) do { cl_int _e = clSetKernelArg(kb, n, s, v); \
    if (_e != CL_SUCCESS) { \
        fprintf(stderr, "FATAL: %s:%d GPU[%d]: kernel B arg %d failed (err=%d)\n", \
                __FILE__, __LINE__, dev_idx, n, _e); exit(1); } } while(0)
        KB_ARG(a++, sizeof(cl_mem), &d->b_dispatch_payload);
        KB_ARG(a++, sizeof(cl_mem), &d->b_proto_packed_buf);
        KB_ARG(a++, sizeof(cl_mem), &d->b_proto_chunk_index);
        KB_ARG(a++, sizeof(cl_mem), &d->b_salt_data);
        KB_ARG(a++, sizeof(cl_mem), &d->b_salt_off);
        KB_ARG(a++, sizeof(cl_mem), &d->b_salt_len);
        KB_ARG(a++, sizeof(cl_mem), &d->b_compact_fp);
        KB_ARG(a++, sizeof(cl_mem), &d->b_compact_idx);
        KB_ARG(a++, sizeof(cl_mem), &d->b_hash_data);
        KB_ARG(a++, sizeof(cl_mem), &d->b_hash_data_off);
        KB_ARG(a++, sizeof(cl_mem), &d->b_hits);
        KB_ARG(a++, sizeof(cl_mem), &d->b_hit_count);
        KB_ARG(a++, sizeof(cl_mem), &d->b_overflow_keys);
        KB_ARG(a++, sizeof(cl_mem), &d->b_overflow_hashes);
        KB_ARG(a++, sizeof(cl_mem), &d->b_overflow_offsets);
        KB_ARG(a++, sizeof(cl_mem), &d->b_hashes_shown);
#undef KB_ARG
        (void)a;
        /* args 16/17: the family kernel's -n/-N tables. */
        if (gpu_codegen_kernelb_family_md5pass_eligible(op))
            gpu_opencl_proto_bind_mask_args(d, dev_idx, kb, mask_on);
    }

    /* --- 8. Enqueue kernel B ---
     * Fine-grain dispatch (rev 1.4 rewrite per fine-grain spec section
     * 4.1): grid in THREADS = actual_slots * num_salt_chunks * wg_size,
     * where num_salt_chunks = ceil(N_salts / wg_size). Local size MUST
     * be wg_size (not NULL) so the driver honors the kernel's
     * reqd_work_group_size(64,1,1) attribute.
     *
     * Each WG processes one (word, salt_chunk_of_wg_size) pair: thread 0
     * computes inner MD5 into __local inner_cache[4]; barrier; all 64
     * lanes compute outer + probe with consecutive lanes hitting
     * consecutive salt indices (coalesced salt-buffer reads).
     *
     * N_salts=1 (single-salt) collapses to num_salt_chunks=1: WG has
     * one active lane (tid=0) doing both inner and outer; the 63 other
     * lanes early-return on the salt_base+salt_local guard. Behavior
     * is correctness-equivalent to the Phase 4 single-salt dispatch
     * path though slightly wasteful on lanes; acceptable for prototype.
     * N_salts=0 is guarded upstream at gpujob_opencl.c:1005-1009.
     *
     * FIFO in same queue guarantees kernel A data is visible.
     *
     * kb_redispatch: kernel B again over the same kernel-A output after its
     * hit buffer filled; the hits append at kb_have (step 9). */
    uint32_t kb_have = 0;
kb_redispatch:
    if (_kb_ev_b && p_clReleaseEvent) {
        p_clReleaseEvent(_kb_ev_b);
        _kb_ev_b = NULL;
    }
    {
        /* wg_size mirrors the -DKERNELB_WG_SIZE=64 build_opt passed to
         * gpu_kernel_cache_build_program_ex above. If the dispatcher
         * ever supports a runtime-tunable WG size, both must move in
         * lockstep (the reqd_work_group_size attribute rejects any
         * mismatch at JIT/dispatch time). */
        const uint32_t wg_size = 64u;
        uint32_t nsalts_packed = (uint32_t)d->salts_count;
        uint32_t num_salt_chunks =
            (nsalts_packed + wg_size - 1u) / wg_size;
        if (num_salt_chunks == 0u) num_salt_chunks = 1u;  /* guard nsalts==0 */
        size_t gsize_b;
        size_t lsize_b = (size_t)wg_size;

        /* S1 grid geometry (experiment 2026-05-29): the unsalted MD5
         * codegen kernel B (kernelb_hx_codegen_phase0) is 1 lane per
         * candidate — its body is `word_idx = gid; if (word_idx >=
         * params.num_words) return;` with NO salt fan-out (the 4 salt
         * args are ignored). Running it with the salt-fanned e347 grid
         * (actual_slots * num_salt_chunks * wg_size) would launch 64x
         * the lanes for N_salts==1 (63/64 early-return) — correct but it
         * would badly skew the benchmark. So for the unsalted experiment
         * op we launch exactly actual_slots lanes, padded up to a wg_size
         * multiple to honor the reqd_work_group_size(64,1,1) attribute.
         * The salted e347 / family path keeps the salt-fanned formula. */
        /* The MAKE_MD5PASS family kernel is one lane per candidate too (it
         * loops masks and rounds inside the lane, as on Metal). */
        if (_exp_md5 || gpu_codegen_kernelb_family_md5pass_eligible(op)) {
            /* x the family's mask lanes per slot (checklist 76). */
            uint64_t fl = ((OCLParams *)d->h_dispatch_payload)->mask_base1;
            if (fl == 0u) fl = 1u;
            gsize_b = ((size_t)actual_slots * (size_t)fl + wg_size - 1u) / wg_size;
            gsize_b *= wg_size;
        } else {
            gsize_b =
                (size_t)actual_slots * (size_t)num_salt_chunks * (size_t)wg_size;
        }

        /* Phase 5 stage-timing (2026-05-20): capture kernel B event. See
         * declaration site comment. */
        err = clEnqueueNDRangeKernel(d->queue, kb, 1,
                                     NULL, &gsize_b, &lsize_b,
                                     0, NULL, &_kb_ev_b);
        if (err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d OpenCL GPU[%d]: kernel B enqueue failed (err=%d)\n",
                __FILE__, __LINE__, dev_idx, err);
            exit(1);
        }
    }

    /* --- 9. Read back hits ---
     * CL_TRUE ensures kernel B completes before we read.
     * hit_count is at b_hit_count (standalone buffer per existing design). */
    {
        uint32_t hcount = 0;
        err = clEnqueueReadBuffer(d->queue, d->b_hit_count, CL_TRUE,
                                  0, sizeof(uint32_t), &hcount,
                                  0, NULL, NULL);
        if (err != CL_SUCCESS) {
            fprintf(stderr,
                "FATAL: %s:%d OpenCL GPU[%d]: proto b_hit_count readback failed (err=%d)\n",
                __FILE__, __LINE__, dev_idx, err);
            exit(1);
        }

        /* At most max_hits (the device buffer) are stored; the count runs
         * on past it on overflow and the re-run below brings the rest. */
        if (hcount > (uint32_t)GPU_PACKED_MAX_HITS)
            hcount = (uint32_t)GPU_PACKED_MAX_HITS;

        if (hcount > 0) {
            if ((uint64_t)kb_have + hcount > 0xFFFFFFFFull)
                GPU_FATAL("proto hit count overflows uint32 (op=%d) on dev %d",
                          op, dev_idx);
            ocl_hits_reserve(d, dev_idx, (size_t)kb_have + hcount);
            err = clEnqueueReadBuffer(d->queue, d->b_hits, CL_TRUE,
                                      0,
                                      (size_t)hcount * GPU_HIT_STRIDE * sizeof(uint32_t),
                                      d->h_hits + (size_t)kb_have * GPU_HIT_STRIDE,
                                      0, NULL, NULL);
            if (err != CL_SUCCESS) {
                fprintf(stderr,
                    "FATAL: %s:%d OpenCL GPU[%d]: proto b_hits readback failed (err=%d)\n",
                    __FILE__, __LINE__, dev_idx, err);
                exit(1);
            }

            /* --- 9b. Targeted, hits-only plaintext readback (2026-05-29). ---
             * The whole-candidate-buffer readback was removed from the hot path
             * (§5b above). The host now copies ONLY the candidates that actually
             * hit, into the same h_proto_* staging the replay accessor reads.
             * gpu_opencl_kernelb_proto_plaintext(slot) does:
             *     wpos = h_proto_index_readback[slot];
             *     plen = h_proto_packed_readback[wpos];
             *     plaintext = &h_proto_packed_readback[wpos + 1];
             * so for each hit we (1) read the single uint32 chunk_index[slot]
             * from the GPU to learn wpos, store it at h_proto_index_readback[slot];
             * (2) read the 2-byte length, then the whole [len lo][len hi][bytes]
             * record from b_proto_packed_buf at wpos into
             * h_proto_packed_readback[wpos].  Skip when the host staging already
             * holds the full buffer (trace mode) -- no point re-reading.  A
             * duplicate hit slot is harmless (idempotent rewrite).  A slot that
             * does not resolve is FATAL: the replay would drop it silently
             * (2026-11-14). */
            if (d->h_proto_index_readback &&
                d->h_proto_packed_readback) {
                for (uint32_t _hi = kb_have; _hi < kb_have + hcount; _hi++) {
                    uint32_t _slot = d->h_hits[(size_t)_hi * GPU_HIT_STRIDE + 0];
                    size_t _idx_off = (size_t)_slot * sizeof(uint32_t);
                    if (_slot >= actual_slots
                        || _idx_off + sizeof(uint32_t) > d->h_proto_index_readback_cap) {
                        fprintf(stderr,
                            "FATAL: %s:%d GPU[%d]: proto hit names slot %u "
                            "outside kernel A's %u (op=%d)\n",
                            __FILE__, __LINE__, dev_idx, _slot, actual_slots, op);
                        exit(1);
                    }
                    /* (1) Read this slot's byte offset into the packed buffer. */
                    uint32_t _wpos = 0;
                    err = clEnqueueReadBuffer(d->queue, d->b_proto_chunk_index,
                                              CL_TRUE, _idx_off,
                                              sizeof(uint32_t), &_wpos,
                                              0, NULL, NULL);
                    if (err != CL_SUCCESS) {
                        fprintf(stderr,
                            "FATAL: %s:%d GPU[%d]: targeted chunk_index readback "
                            "(slot=%u) failed (err=%d)\n",
                            __FILE__, __LINE__, dev_idx, _slot, err);
                        exit(1);
                    }
                    /* (2) The 2-byte length, then the whole record. */
                    uint8_t _lb[2] = {0, 0};
                    if ((size_t)_wpos + 2u <= (size_t)actual_byte_count) {
                        err = clEnqueueReadBuffer(d->queue, d->b_proto_packed_buf,
                                                  CL_TRUE, (size_t)_wpos, 2u, _lb,
                                                  0, NULL, NULL);
                        if (err != CL_SUCCESS) {
                            fprintf(stderr,
                                "FATAL: %s:%d GPU[%d]: targeted length readback "
                                "(slot=%u wpos=%u) failed (err=%d)\n",
                                __FILE__, __LINE__, dev_idx, _slot, _wpos, err);
                            exit(1);
                        }
                    }
                    size_t _want = 2u + ((size_t)_lb[0] | ((size_t)_lb[1] << 8));
                    if ((size_t)_wpos + 2u > (size_t)actual_byte_count
                        || (size_t)_wpos + _want > (size_t)actual_byte_count
                        || (size_t)_wpos + _want > d->h_proto_packed_readback_cap) {
                        fprintf(stderr,
                            "FATAL: %s:%d GPU[%d]: proto hit slot %u record "
                            "(wpos=%u bytes=%zu) is outside kernel A's output "
                            "(%u bytes, op=%d)\n",
                            __FILE__, __LINE__, dev_idx, _slot, _wpos, _want,
                            actual_byte_count, op);
                        exit(1);
                    }
                    err = clEnqueueReadBuffer(d->queue, d->b_proto_packed_buf,
                                              CL_TRUE, (size_t)_wpos, _want,
                                              (uint8_t *)d->h_proto_packed_readback
                                                  + _wpos,
                                              0, NULL, NULL);
                    if (err != CL_SUCCESS) {
                        fprintf(stderr,
                            "FATAL: %s:%d GPU[%d]: targeted packed_buf readback "
                            "(slot=%u wpos=%u want=%zu) failed (err=%d)\n",
                            __FILE__, __LINE__, dev_idx, _slot, _wpos, _want, err);
                        exit(1);
                    }
                    /* Store wpos so the accessor maps slot -> wpos -> plaintext. */
                    ((uint32_t *)d->h_proto_index_readback)[_slot] = _wpos;
                }
            }
            kb_have += hcount;
        }
        /* Hit buffer full: re-run kernel B for the hits it could not store
         * (the ones read above keep their dedup bits). */
        if (gpu_opencl_proto_take_ovr(d, dev_idx, op, "single"))
            goto kb_redispatch;
        if (kb_have > 0x7FFFFFFFu)
            GPU_FATAL("proto hit count %u exceeds the int return (op=%d) on dev %d",
                      kb_have, op, dev_idx);
        *nhits_out = (int)kb_have;
    }

    /* --- 10. Per-stage profiling readback (Phase 5, 2026-05-20) ---
     * Both kernels have already completed at this point (the CL_TRUE
     * b_hit_count read above synchronously drained the queue). Query the
     * per-event start/end timestamps to disaggregate kernel A vs kernel B
     * vs host-gap vs queue-wait from the call-site wall_us measured in
     * gpujob_opencl.c. Profiling info is only valid when the queue was
     * created with CL_QUEUE_PROFILING_ENABLE — fall back to zeros + a
     * one-shot stderr warning otherwise.
     *
     * Persisted in __thread statics so the trace emitter in
     * gpujob_opencl.c can read them via gpu_opencl_kernelb_last_stage_us()
     * without changing the dispatch-proto return signature. */
    _kb_last_kernel_a_us     = 0;
    _kb_last_host_gap_us     = 0;
    _kb_last_kernel_b_us     = 0;
    _kb_last_queue_wait_a_us = 0;
    _kb_last_stage_valid     = 0;

    if (_kb_ev_a && _kb_ev_b && p_clGetEventProfilingInfo) {
        cl_ulong a_submit = 0, a_start = 0, a_end = 0;
        cl_ulong b_start  = 0, b_end   = 0;
        cl_int pe1 = p_clGetEventProfilingInfo(_kb_ev_a,
            CL_PROFILING_COMMAND_SUBMIT, sizeof(a_submit), &a_submit, NULL);
        cl_int pe2 = p_clGetEventProfilingInfo(_kb_ev_a,
            CL_PROFILING_COMMAND_START,  sizeof(a_start),  &a_start,  NULL);
        cl_int pe3 = p_clGetEventProfilingInfo(_kb_ev_a,
            CL_PROFILING_COMMAND_END,    sizeof(a_end),    &a_end,    NULL);
        cl_int pe4 = p_clGetEventProfilingInfo(_kb_ev_b,
            CL_PROFILING_COMMAND_START,  sizeof(b_start),  &b_start,  NULL);
        cl_int pe5 = p_clGetEventProfilingInfo(_kb_ev_b,
            CL_PROFILING_COMMAND_END,    sizeof(b_end),    &b_end,    NULL);
        if (pe1 == CL_SUCCESS && pe2 == CL_SUCCESS && pe3 == CL_SUCCESS &&
            pe4 == CL_SUCCESS && pe5 == CL_SUCCESS) {
            /* All event timestamps are device nanoseconds, monotonic. */
            _kb_last_kernel_a_us     = (uint64_t)(a_end   - a_start)  / 1000ULL;
            _kb_last_kernel_b_us     = (uint64_t)(b_end   - b_start)  / 1000ULL;
            /* host_gap = kernel A end -> kernel B start (host bookkeeping +
             * readback time observed from the device-clock perspective).
             * Guard against pathological negative (kernel B start before A
             * end — impossible on in-order queue but defensive). */
            _kb_last_host_gap_us     = (b_start > a_end)
                                       ? (uint64_t)(b_start - a_end) / 1000ULL
                                       : 0;
            _kb_last_queue_wait_a_us = (a_start > a_submit)
                                       ? (uint64_t)(a_start - a_submit) / 1000ULL
                                       : 0;
            _kb_last_stage_valid = 1;
        }
        /* else: no profiling on this queue -- the normal case since the
         * MDXFIND_DISPATCH_TRACE / MDXFIND_KERNEL_TRACE switches that enabled it
         * went (2026-09-16).  The stage fields stay 0.  This used to print a
         * WARN on every proto run, a false alarm once the MAKE_MD5PASS family
         * reached this path on OpenCL (2026-11-14). */
    } else if (!p_clGetEventProfilingInfo) {
        static __thread int _warned = 0;
        if (!_warned) {
            _warned = 1;
            fprintf(stderr,
                "WARN: %s:%d GPU[%d]: clGetEventProfilingInfo unavailable in "
                "loaded OpenCL ICD — proto stage-timing disabled.\n",
                __FILE__, __LINE__, dev_idx);
        }
    }

    if (_kb_ev_a && p_clReleaseEvent) p_clReleaseEvent(_kb_ev_a);
    if (_kb_ev_b && p_clReleaseEvent) p_clReleaseEvent(_kb_ev_b);

    return d->h_hits;
}

/* Phase 5 stage-timing accessor (2026-05-20): exposes the per-thread last-
 * dispatch stage-timing micros captured inside
 * gpu_opencl_kernelb_dispatch_proto. All output pointers are optional (NULL
 * skips). Returns 1 if the last call produced valid timings (queue was
 * profiling-enabled and clGetEventProfilingInfo succeeded), 0 otherwise.
 *
 * Stage definitions:
 *   *ka_us  — kernel A execution time on the device (CL_PROFILING_COMMAND_END
 *             minus _START on the kernel A event).
 *   *gap_us — host-side gap between kernel A end and kernel B start, as
 *             observed in device-clock domain. Includes the b_proto_-
 *             kernelA_state readback + packed_buf/index readbacks + kernel B
 *             argbinds. This is the chunk we are most curious about.
 *   *kb_us  — kernel B execution time on the device.
 *   *qa_us  — kernel A queue wait (CL_PROFILING_COMMAND_START minus _SUBMIT).
 *             Useful as a "GPU contention" signal — should be ~0 if the
 *             device is otherwise idle. */
int gpu_opencl_kernelb_last_stage_us(uint64_t *ka_us, uint64_t *gap_us,
                                     uint64_t *kb_us, uint64_t *qa_us)
{
    if (ka_us)  *ka_us  = _kb_last_kernel_a_us;
    if (gap_us) *gap_us = _kb_last_host_gap_us;
    if (kb_us)  *kb_us  = _kb_last_kernel_b_us;
    if (qa_us)  *qa_us  = _kb_last_queue_wait_a_us;
    return _kb_last_stage_valid;
}

/* Accessor for proto hit replay (Phase 4, 2026-05-19).
 * Called by mdxfind.c chokepoint to decode plaintext from the
 * candidate buffer after gpu_opencl_kernelb_dispatch_proto returns.
 *
 * hit_widx is entry[0] from the hit buffer (= slot_idx when base_word_idx=0).
 * Returns pointer to plaintext bytes and sets *plen_out to byte count.
 * Returns NULL if slot_idx is out of range or readback was not done. */
const char *gpu_opencl_kernelb_proto_plaintext(
        int dev_idx, uint32_t hit_widx, int *plen_out)
{
    if (plen_out) *plen_out = 0;
    if (dev_idx < 0 || dev_idx >= num_gpu_devs) return NULL;
    struct gpu_device *d = &gpu_devs[dev_idx];

    /* RULE-AXIS CHUNKING (Option A, 2026-05-29): multi-chunk mode resolves
     * plaintext from the per-device arena keyed by the GLOBAL hit ordinal G
     * (= hit_widx). The dispatcher copied each hit's [len][bytes] record into
     * h_proto_resolved_buf BEFORE the next chunk clobbered b_proto_packed_buf,
     * and recorded its arena byte offset at h_proto_resolved_off[G]. Single-
     * chunk (e347 / small-rule-count) dispatch leaves proto_resolved_active=0
     * and takes the verbatim legacy h_proto_index/packed path below. */
    if (d->proto_resolved_active) {
        if (!d->h_proto_resolved_off || !d->h_proto_resolved_buf) return NULL;
        uint32_t G = hit_widx;
        if ((size_t)G >= d->h_proto_resolved_off_cap) return NULL;
        size_t arena_off = d->h_proto_resolved_off[G];
        /* [len lo][len hi][bytes] -- kernel A's 2-byte length (2026-11-14). */
        if (arena_off + 2 > d->h_proto_resolved_buf_used) return NULL;
        uint32_t plen = (uint32_t)d->h_proto_resolved_buf[arena_off]
                      | ((uint32_t)d->h_proto_resolved_buf[arena_off + 1] << 8);
        if (arena_off + 2 + plen > d->h_proto_resolved_buf_used) return NULL;
        if (plen_out) *plen_out = (int)plen;
        return (const char *)(d->h_proto_resolved_buf + arena_off + 2);
    }

    if (!d->h_proto_index_readback || !d->h_proto_packed_readback) return NULL;

    /* slot_idx == hit_widx (base_word_idx=0 in single-chunk prototype). */
    uint32_t slot_idx = hit_widx;
    /* Bounds check: index_readback covers [0, actual_slots). Use the
     * readback cap as the upper bound (zero-initialized beyond written range). */
    size_t index_byte_off = (size_t)slot_idx * sizeof(uint32_t);
    if (index_byte_off + sizeof(uint32_t) > d->h_proto_index_readback_cap) return NULL;

    uint32_t wpos = ((const uint32_t *)d->h_proto_index_readback)[slot_idx];
    if ((size_t)wpos + 2 > d->h_proto_packed_readback_cap) return NULL;

    /* [len lo][len hi][bytes] -- kernel A's 2-byte length (2026-11-14). */
    const uint8_t *packed = (const uint8_t *)d->h_proto_packed_readback;
    uint32_t plen = (uint32_t)packed[wpos] | ((uint32_t)packed[wpos + 1] << 8);
    if ((size_t)wpos + 2 + plen > d->h_proto_packed_readback_cap) return NULL;

    if (plen_out) *plen_out = (int)plen;
    return (const char *)(packed + wpos + 2);
}

/* Dispatch md5_rules_phase0 against a packed words batch. Validator
 * path (MDXFIND_GPU_VALIDATOR=1, env-gated diagnostic) reuses the older
 * packed_buf upload buffer (b_packed_buf, b_chunk_index) with the same
 * [len][bytes] format. Production path uses the coalesced
 * b_dispatch_payload (Memo B B1, ~line 8330+ below).
 *
 * Caller must have invoked gpu_opencl_set_rules() at least once on
 * this device. global_size = num_words * gpu_n_rules.
 *
 * Returns hits in d->h_hits; sets *nhits_out to the kernel's atomic
 * hit_count (capped at GPU_PACKED_MAX_HITS for buffer safety). */
/* Does the OpenCL rules-engine dispatch actually serve this op?
 *
 * This is the allowlist that used to sit inline at the top of
 * gpu_opencl_dispatch_md5_rules. It is the authoritative answer to "can the
 * OpenCL backend compute this type", so it is now callable -- the dispatch
 * still consults it, and opencl_rules_engine_preflight() in gpujob_opencl.c
 * consults the SAME function before any word is packed.
 *
 * Why that matters: an op admitted to mdxfind's GPU activation set but absent
 * here was dispatched, refused at this gate, and its words were never walked
 * by the CPU either -- a zero indistinguishable from an honest negative. e812
 * SHA384SALTPASS sat in exactly that state from 2026-05-13 until 2026-09-30.
 * Metal has had a preflight for this class (metal_rules_engine_preflight);
 * OpenCL had none, and had no callable notion of "supported" to build one on.
 *
 * Returns 1 when the dispatch will serve the op, 0 when it will refuse.
 */
int gpu_opencl_op_supported(int op)
{
    if (gpu_hx_generic(op)) return 1;   /* the generic hx walker */
    if (op != JOB_MD5 && op != JOB_MD5UC && op != JOB_MD4 &&
        op != JOB_SHA1 && op != JOB_SHA224 && op != JOB_SHA256 &&
        op != JOB_SHA384 && op != JOB_SHA512 &&
        op != JOB_RMD160 && op != JOB_RMD320 &&
        op != JOB_BLAKE2S256 && op != JOB_BLAKE2B256 && op != JOB_BLAKE2B512 &&
        /* B5 sub-batch 4 (2026-05-03): SHA3 / Keccak family. */
        op != JOB_KECCAK224 && op != JOB_KECCAK256 &&
        op != JOB_KECCAK384 && op != JOB_KECCAK512 &&
        op != JOB_SHA3_224 && op != JOB_SHA3_256 &&
        op != JOB_SHA3_384 && op != JOB_SHA3_512 &&
        /* B5 sub-batch 5a Tier 1 (2026-05-03): SHA384RAW + SHA512RAW. */
        op != JOB_SHA384RAW && op != JOB_SHA512RAW &&
        /* B5 sub-batch 6 Tier A (2026-05-03): MD5RAW + SHA1RAW + SHA256RAW. */
        op != JOB_MD5RAW && op != JOB_SHA1RAW && op != JOB_SHA256RAW &&
        /* B5 sub-batch 6 Tier C (2026-05-03): SQL5. */
        op != JOB_SQL5 &&
        /* MD5SHA256 (e179): md5(hex64(sha256(p))) with MD5-only iteration.
         * Composite core, sha256 pre-pass plus a TWO-BLOCK md5 finalize
         * (gpu_md5sha256_core.cl). Unsalted, so the dispatch geometry is
         * the MD5 one and nothing else here changes. This entry is the
         * load-bearing one: without it the dispatch refuses op=179 at the
         * gate above BEFORE gpu_template_resolve_kernel runs, the words
         * are not walked by the CPU either, and the run reports 0 hits and
         * exit 0 -- the e812 failure this function's header describes. */
        op != JOB_MD5SHA256 &&
        /* B6.11 (2026-05-06): SHA1DRU — Drupal SHA1, first 1M-iter algo on
         * template path. 1M loop runs INSIDE template_finalize; max_iter=1
         * forced at the dispatch params site. */
        op != JOB_SHA1DRU &&
        /* B7.7b (2026-05-07): MD6256 — MD6-256; final M5 closure. Single-
         * block leaf compression with 14 KB A[1753] working array; per-
         * iter probe like SQL5 (no max_iter forcing). */
        op != JOB_MD6256 &&
        /* B5 sub-batch 6 Tier B (2026-05-03): NTLMH. */
        op != JOB_NTLMH &&
        /* B5 sub-batch 8 (2026-05-05): MD4UTF16. */
        op != JOB_MD4UTF16 &&
        /* B5 sub-batch 7 (2026-05-05): MYSQL3. */
        op != JOB_MYSQL3 &&
        /* B5 sub-batch 6.5 (2026-05-05): WRL. */
        op != JOB_WRL &&
        /* B5 sub-batch 5b retry (2026-05-06): Streebog-256 + Streebog-512. */
        op != JOB_STREEBOG_32 && op != JOB_STREEBOG_64 &&
        /* B6 salt-axis (2026-05-06): MD5SALT + MD5SALTPASS — first two
         * salted variants on the unified template path.
         * B6.1 SHA1 fan-out (2026-05-06): SHA1SALTPASS — first SHA-family
         * salted variant. Same template path; distinct cache key via
         * HASH_WORDS=5 + BASE_ALGO=sha1 in defines_str.
         * B6.2 SHA256 fan-out (2026-05-06): SHA256SALTPASS — second
         * SHA-family salted variant. HASH_WORDS=8 + BASE_ALGO=sha256
         * tokens disambiguate from SHA1SALTPASS and MD5SALTPASS.
         * B6.3 SHA224 fan-out (2026-05-06): SHA224SALTPASS — third
         * SHA-family salted variant. HASH_WORDS=7 + BASE_ALGO=sha256
         * tokens disambiguate from SHA256SALTPASS (HASH_WORDS=7 vs 8). */
        op != JOB_MD5SALT && op != JOB_MD5SALTPASS &&
        op != JOB_SHA1SALTPASS &&
        op != JOB_SHA256SALTPASS &&
        op != JOB_SHA224SALTPASS &&
        /* B6.4 MD5PASSSALT fan-out (2026-05-06): first APPEND-shape salted
         * variant. Same dispatch geometry as the PREPEND siblings. */
        op != JOB_MD5PASSSALT &&
        /* B6.5 SHA1PASSSALT fan-out (2026-05-06): first SHA-family APPEND-
         * shape salted variant. Same dispatch geometry; only finalize-time
         * salt position differs from SHA1SALTPASS. */
        op != JOB_SHA1PASSSALT &&
        op != JOB_SHA1PASSUSERPASSUSER &&  /* e1063: SHA1PASSSALT kernel, algo_mode 1 */
        /* B6.7 SHA256PASSSALT fan-out (2026-05-06): second SHA-family
         * APPEND-shape salted variant. Same dispatch geometry; only
         * finalize-time salt position differs from SHA256SALTPASS. */
        op != JOB_SHA256PASSSALT &&
        /* B6.9 SHA512 fan-out (2026-05-06): SHA512SALTPASS — first
         * 64-bit-state salted variant. Same dispatch geometry; differs
         * in kernel internal width (8 ulong state + 128-byte block +
         * 128-bit length field). Host-side wiring is identical to the
         * other salted templates. */
        op != JOB_SHA512SALTPASS &&
        /* e812 SHA384SALTPASS: same dispatch geometry as SHA512SALTPASS;
         * the kernel-internal width differs only in HASH_WORDS (12 vs 16).
         * Without this entry the dispatch returns NULL at the entry gate
         * with "unsupported op=812" BEFORE gpu_template_resolve_kernel is
         * ever called -- so no template compile is attempted, no KERNELINFO
         * line is printed, and the run reports 0 hits and exit 0. */
        op != JOB_SHA384SALTPASS &&
        /* B6.10 SHA512PASSSALT fan-out (2026-05-06): SHA512PASSSALT —
         * second 64-bit-state salted variant; APPEND-shape sibling of
         * SHA512SALTPASS. FINAL B6 ladder step. Same dispatch geometry;
         * only finalize-time salt position differs from SHA512SALTPASS. */
        op != JOB_SHA512PASSSALT &&
        /* B6.6 (2026-05-06): MD5SALT family variants. e350/e541/e542 all
         * dispatch to the SAME kernel as e31 MD5SALT via params.algo_mode.
         * B6.8 (2026-05-06): JOB_MD5_MD5SALTMD5PASS (e367) joins as
         * algo_mode=4 — outer MD5 over (hex32(MD5(salt)) || hex32(MD5(pass))).
         * Salt-hex pre-computed by host (saltsnap[].hashsalt). */
        op != JOB_MD5UCSALT && op != JOB_MD5revMD5SALT && op != JOB_MD5sub8_24SALT &&
        op != JOB_MD5MD5SALT &&   /* e347: algo_mode 7 */
        op != JOB_MD5_MD5SALTMD5PASS &&
        /* Family A (2026-05-07): JOB_HMAC_MD5 (e214) + JOB_HMAC_MD5_KPASS
         * (e792) — sixth + seventh MD5SALT-template-kernel-sharing
         * variants. Both resolve to kern_template_phase0_md5salt via the
         * resolver above and run the HMAC body branch in template_finalize
         * (algo_mode 5/6). Without this allowlist entry the dispatch
         * function emits "unsupported op=214" / "unsupported op=792" and
         * returns NULL — silent drop, no actual GPU work. */
        op != JOB_HMAC_MD5 && op != JOB_HMAC_MD5_KPASS &&
        /* Family B (2026-05-07): JOB_HMAC_SHA1 (e215) + JOB_HMAC_SHA1_KPASS
         * (e793) — share the SHA1SALTPASS GPU template kernel via
         * params.algo_mode = 5 / 6. Resolver above maps both ops to
         * kern_template_phase0_sha1saltpass; this allowlist gate must
         * accept them or dispatch returns NULL with "unsupported op=215"
         * / "unsupported op=793" warning. (Family A 2026-05-07 lesson:
         * missing entry-gate entry = silent CPU fallback for word_idx>0.) */
        op != JOB_HMAC_SHA1 && op != JOB_HMAC_SHA1_KPASS &&
        /* Family C (2026-05-07): JOB_HMAC_SHA224 (e216) + JOB_HMAC_SHA224_KPASS
         * (e794) — share the SHA224SALTPASS GPU template kernel via
         * params.algo_mode = 5 / 6. Resolver above maps both ops to
         * kern_template_phase0_sha224saltpass; this allowlist gate must
         * accept them or dispatch returns NULL with "unsupported op=216"
         * / "unsupported op=794" warning. */
        op != JOB_HMAC_SHA224 && op != JOB_HMAC_SHA224_KPASS &&
        /* Family D (2026-05-08): JOB_HMAC_SHA256 (e217) + JOB_HMAC_SHA256_KPASS
         * (e795) — share the SHA256SALTPASS GPU template kernel via
         * params.algo_mode = 5 / 6. Resolver above maps both ops to
         * kern_template_phase0_sha256saltpass; this allowlist gate must
         * accept them or dispatch returns NULL with "unsupported op=217"
         * / "unsupported op=795" warning. The HMAC body uses RUNTIME gate
         * `if (HASH_WORDS == 8 && algo_mode >= 5u)` in finalize_prepend_-
         * be.cl.frag (NEVER preprocessor `#if`; rev 1.7 ABORT lesson).
         * Final HMAC family in the ladder. */
        op != JOB_HMAC_SHA256 && op != JOB_HMAC_SHA256_KPASS &&
        /* Family E HMAC-SHA384 carrier (2026-05-08): JOB_HMAC_SHA384 (e543) +
         * JOB_HMAC_SHA384_KPASS (e796) — share the SHA384SALTPASS-shaped
         * carrier GPU template kernel via params.algo_mode = 5 / 6.
         * Resolver above maps both ops to kern_template_phase0_-
         * sha384saltpass; this allowlist gate must accept them or dispatch
         * returns NULL with "unsupported op=543" / "unsupported op=796"
         * warning. (Family A 2026-05-07 lesson: missing entry-gate entry =
         * silent CPU fallback for word_idx>0.) */
        op != JOB_HMAC_SHA384 && op != JOB_HMAC_SHA384_KPASS &&
        /* Family F (2026-05-08): JOB_HMAC_SHA512 (e218) + JOB_HMAC_SHA512_KPASS
         * (e797) — share the SHA512SALTPASS GPU template kernel via
         * params.algo_mode = 5 / 6. Resolver above maps both ops to
         * kern_template_phase0_sha512saltpass; this allowlist gate must
         * accept them or dispatch returns NULL with "unsupported op=218"
         * / "unsupported op=797" warning. */
        op != JOB_HMAC_SHA512 && op != JOB_HMAC_SHA512_KPASS &&
        /* Family G HMAC-RIPEMD-160 carrier (2026-05-08): JOB_HMAC_RMD160
         * (e211) + JOB_HMAC_RMD160_KPASS (e798) — share the RIPEMD160-
         * SALTPASS-shaped carrier GPU template kernel via params.algo_mode
         * = 5 / 6. Resolver above maps both ops to kern_template_phase0_-
         * ripemd160saltpass; this allowlist gate must accept them or
         * dispatch returns NULL with "unsupported op=211" / "unsupported
         * op=798" warning. (Family A 2026-05-07 lesson: missing entry-gate
         * entry = silent CPU fallback for word_idx>0.) */
        op != JOB_HMAC_RMD160 && op != JOB_HMAC_RMD160_KPASS &&
        /* Family H HMAC-RIPEMD-320 carrier (2026-05-08): JOB_HMAC_RMD320
         * (e213) + JOB_HMAC_RMD320_KPASS (e799) — share the RIPEMD320-
         * SALTPASS-shaped carrier GPU template kernel via params.algo_mode
         * = 5 / 6. Resolver above maps both ops to kern_template_phase0_-
         * ripemd320saltpass; this allowlist gate must accept them or
         * dispatch returns NULL with "unsupported op=213" / "unsupported
         * op=799" warning. (Family A 2026-05-07 lesson: missing entry-gate
         * entry = silent CPU fallback for word_idx>0.) */
        op != JOB_HMAC_RMD320 && op != JOB_HMAC_RMD320_KPASS &&
        /* Family I HMAC-BLAKE2S carrier (2026-05-08): JOB_HMAC_BLAKE2S (e828)
         * — single algo_mode (5); no KPASS sibling op exists in mdxfind for
         * HMAC-BLAKE2S. Resolver above maps the op to kern_template_phase0_-
         * hmac_blake2s; this allowlist gate must accept it or dispatch returns
         * NULL with "unsupported op=828" warning. (Family A 2026-05-07 lesson:
         * missing entry-gate entry = silent CPU fallback for word_idx>0.) */
        op != JOB_HMAC_BLAKE2S &&
        /* Family J HMAC-STREEBOG-256 carrier (2026-05-08): JOB_HMAC_STREEBOG256_-
         * KSALT (e838) + JOB_HMAC_STREEBOG256_KPASS (e837) — share the Path A
         * hand-written carrier GPU template kernel via params.algo_mode = 5 / 6.
         * Resolver above maps both ops to kern_template_phase0_hmac_streebog256;
         * this allowlist gate must accept them or dispatch returns NULL with
         * "unsupported op=838" / "unsupported op=837" warning. (Family A
         * 2026-05-07 lesson: missing entry-gate entry = silent CPU fallback
         * for word_idx>0.) */
        op != JOB_HMAC_STREEBOG256_KSALT && op != JOB_HMAC_STREEBOG256_KPASS &&
        /* Family K HMAC-STREEBOG-512 carrier (2026-05-08): JOB_HMAC_STREEBOG512_-
         * KSALT (e840) + JOB_HMAC_STREEBOG512_KPASS (e839) - share the Path A
         * hand-written carrier GPU template kernel via params.algo_mode = 5 / 6.
         * Resolver above maps both ops to kern_template_phase0_hmac_streebog512;
         * this allowlist gate must accept them or dispatch returns NULL with
         * "unsupported op=840" / "unsupported op=839" warning. (Family A
         * 2026-05-07 lesson: missing entry-gate entry = silent CPU fallback
         * for word_idx>0.) Final HMAC family in the ladder. */
        op != JOB_HMAC_STREEBOG512_KSALT && op != JOB_HMAC_STREEBOG512_KPASS &&
        /* PHPBB3 carrier (2026-05-08): JOB_PHPBB3 (e455) routes through
         * the hand-written Path A salted-template kernel via the
         * resolver case above. This allowlist gate must accept it or
         * dispatch returns NULL with "unsupported op=455" warning.
         * (Family A 2026-05-07 lesson: missing entry-gate entry =
         * silent CPU fallback for word_idx>0.) Mirrors SHA1DRU pattern
         * minus the iter-count-from-salt detail (no entry-gate
         * difference). */
        op != JOB_PHPBB3 &&
        /* MD5CRYPT carrier (2026-05-08): JOB_MD5CRYPT (e511) routes
         * through the hand-written Path A salted-template kernel via
         * the resolver case above. This allowlist gate must accept it
         * or dispatch returns NULL with "unsupported op=511" warning.
         * Mirrors PHPBB3 entry-gate pattern. */
        op != JOB_MD5CRYPT &&
        /* SHA256CRYPT carrier (2026-05-08): JOB_SHA256CRYPT (e512) routes
         * through the hand-written Path A salted-template kernel via the
         * resolver case above. This allowlist gate must accept it or
         * dispatch returns NULL with "unsupported op=512" warning.
         * Mirrors MD5CRYPT entry-gate pattern. Phase 2 of the Unix-crypt
         * ladder. */
        op != JOB_SHA256CRYPT &&
        /* SHA512CRYPT carrier (2026-05-08): JOB_SHA512CRYPT (e513) routes
         * through the hand-written Path A salted-template kernel via the
         * resolver case above. This allowlist gate must accept it or
         * dispatch returns NULL with "unsupported op=513" warning.
         * Mirrors SHA256CRYPT entry-gate pattern. Phase 3 of the Unix-
         * crypt ladder. */
        op != JOB_SHA512CRYPT &&
        /* SHA512CRYPTMD5 carrier (2026-05-08): JOB_SHA512CRYPTMD5 (e510)
         * REUSES Phase 3 SHA512CRYPT's compiled kernel. This allowlist
         * gate must accept it or dispatch returns NULL with "unsupported
         * op=510" warning. The salted-kernel-safety allowlist + kern_is_-
         * salted_template OR-chain (sites further below) test the
         * resolved kern HANDLE, not the op -- both ops resolve to the
         * SAME d->kern_template_phase0_sha512crypt handle, so no extra
         * sibling-pair edits are needed at those sites. Phase 4 of the
         * Unix-crypt ladder. */
        op != JOB_SHA512CRYPTMD5 &&
        /* DESCRYPT carrier (2026-05-08, Unix-crypt Phase 5): JOB_DESCRYPT
         * (e500) routes through the hand-written Path A salted-template
         * kernel via the resolver case above. This allowlist gate must
         * accept it or dispatch returns NULL with "unsupported op=500"
         * warning. Mirrors SHA512CRYPT entry-gate pattern. Phase 5 of
         * the Unix-crypt ladder (FINAL phase; Unix-crypt slab path fully
         * retired). */
        op != JOB_DESCRYPT &&
        /* BCRYPT carrier (2026-05-08, Unix-crypt Phase 6): JOB_BCRYPT
         * (e450) routes through the hand-written Path A salted-template
         * kernel via the resolver case above. This allowlist gate must
         * accept it or dispatch returns NULL with "unsupported op=450"
         * warning. Compound siblings (BCRYPTMD5/BCRYPTSHA1/BCRYPTSHA512)
         * are NOT admitted here -- they remain CPU-only via gpu_op_-
         * category default fall-through. Phase 6 of the slab-retirement
         * ladder (final major slab kernel). */
        op != JOB_BCRYPT)
        return 0;
    return 1;
}

uint32_t *gpu_opencl_dispatch_md5_rules(int dev_idx,
    const char *packed_words, uint32_t packed_size,
    const uint32_t *word_offset, uint32_t num_words,
    int op, int *nhits_out,
    uint64_t mask_start, uint32_t mask_offset_per_word, uint32_t bf_num_masks,
    uint32_t inner_iter,
    int bf_fast_eligible)
{
    *nhits_out = 0;
    if (!ocl_ready || dev_idx < 0 || dev_idx >= num_gpu_devs) return NULL;
    if (!packed_words || packed_size == 0 || !word_offset || num_words == 0) return NULL;
    struct gpu_device *d = &gpu_devs[dev_idx];
    /* Device-level disable. See d->device_disabled doc. The gpujob worker
     * for this device is also not spawned (see gpujob_init), so this
     * early-return is a defensive last line of defense rather than the
     * primary gate — but we keep it so the function is safe in isolation. */
    if (d->device_disabled) return NULL;
    if (d->gpu_n_rules <= 0) {
        fprintf(stderr, "OpenCL GPU[%d]: dispatch_md5_rules called before "
                "set_rules (n_rules=%d)\n",
                dev_idx, d->gpu_n_rules);
        return NULL;
    }
    /* B5 chokepoint widening (2026-05-04 sub-batch 1; 2026-05-05 sub-batch 2):
     * the gate at mdxfind.c (around the gpu_rules_engine_active condition)
     * now permits {MD5, MD4, SHA1, SHA224, SHA256, SHA384, SHA512, RMD160,
     * RMD320}. The dispatch path picks the right per-op template kernel
     * via gpu_template_resolve_kernel() at the swap site below.
     *   - SHA384/SHA512: B5 sub-batch 1 (first 64-bit-state algos)
     *   - RMD160/RMD320: B5 sub-batch 2 (LE-per-uint32, 5/10-word state) */
    /* B7.9 (2026-05-07): JOB_MD5UC added here. B7.7a (2026-05-07) wired
     * MD5UC into the host-side rules-engine admit list (mdxfind.c:10287)
     * and the template resolver (case JOB_MD5UC at ~line 7500 above), but
     * missed adding JOB_MD5UC to THIS dispatch-side admit list. Pre-B7.9
     * the chokepoint pack masked the gap (MD5UC iter==1 is byte-equivalent
     * to MD5; the packed kernel's hard-coded LC hex is wrong only for
     * iter>1 inter-iter rebuild). With the chokepoint pack retired, MD5UC
     * MUST be in this admit list or it silently produces zero cracks.
     * The template kernel handles UC via params.algo_mode=1 (set at the
     * algo_mode setter ~line 8400 below) — md5_to_hex_uc fires inter-iter,
     * matching the CPU MDstart at mdxfind.c:25386 (prmd5UC vs prmd5). */
    /* Allowlist moved to gpu_opencl_op_supported() so the preflight in
     * gpujob_opencl.c can consult the same truth before any word is packed. */
    if (!gpu_opencl_op_supported(op)) {
        fprintf(stderr, "OpenCL GPU[%d]: dispatch_md5_rules: unsupported op=%d\n",
                dev_idx, op);
        return NULL;
    }
    cl_int err;

    /* Phase H: log the first dispatch per device. Static per-device
     * flag — emitted exactly once per process per device. The "10
     * second pause" Shooter reports between "12 gpujob threads
     * started" and the first comfort line is bracketed by these
     * lines + the warm-probe lines + hashes_shown alloc lines. */
    {
        static int _first_dispatch_logged[MAX_GPU_DEVICES] = {0};
        if (dev_idx >= 0 && dev_idx < MAX_GPU_DEVICES
            && !_first_dispatch_logged[dev_idx]) {
            _first_dispatch_logged[dev_idx] = 1;
            GPU_DEBUG_FPRINTF(stderr, "OpenCL GPU[%d]: first dispatch issued\n", dev_idx);
        }
    }


    /* ----------------------------------------------------------------
     * Memo B B1 (2026-05-04): coalesced dispatch payload.
     *
     * REPLACED 4 host->GPU writes with 1. Old layout was:
     *   write b_packed_buf  (4 MiB)
     *   write b_chunk_index (64 KiB word_offset)
     *   write b_params      (128 B)
     *   write b_hit_count   (4 B zero)
     * = 4 separate clEnqueueWriteBuffer calls per dispatch, each paying
     * a SUBMIT->START tax (~2.3 ms PCIe 3.0; ~50 us PCIe 4.0).
     *
     * New layout: ONE clEnqueueWriteBuffer into b_dispatch_payload with
     *   offset 0   : OCLParams params (128 B)
     *   offset 128 : uint hit_count (4 B, init 0)
     *   offset 132 : uint word_offset[num_words] (4*num_words B)
     *   offset 132+4*num_words : packed_words (packed_size B)
     *
     * Kernel reads layout via deterministic offsets from params.num_words;
     * see md5_rules_phase0 in gpu/gpu_md5_rules.cl.
     *
     * Pinning is preserved -- the host staging buffer is malloc_pinned
     * (posix_memalign + mlock), the same path the
     * project_gpu_pcie_baseline_20260427.md numbers were measured against.
     *
     * Alignment audit (rev 1.89, 2026-05-04, in response to bug2d/bug3a
     * Win+NVIDIA CL_INVALID_KERNEL_ARGS hypothesis): the kernel is
     * gpu_md5_rules.cl md5_rules_phase0. It reads `payload` only via:
     *   - `OCLParams params = *((__global const OCLParams *)payload)` at
     *     offset 0.  cl_mem base alignment is at minimum
     *     CL_DEVICE_MEM_BASE_ADDR_ALIGN bits (typically >= 1024); the
     *     8-byte natural alignment of OCLParams.compact_mask is therefore
     *     trivially satisfied.
     *   - `__global volatile uint *hit_count = (__global volatile uint *)
     *     (payload + 128)`.  Offset 128 is 16-byte aligned.
     *   - `__global const uint *word_offset = (__global const uint *)
     *     (payload + 132)`.  Offset 132 is 4-byte aligned (132 / 4 = 33),
     *     which is the natural alignment for `uint`.  Indexed reads
     *     `word_offset[wi]` are scalar uint reads -- no vload2/4/16.
     *   - `__global const uchar *words = payload + (132 + 4*n_words)`.
     *     uchar requires 1-byte alignment; satisfied trivially.
     * The follow-on `apply_rule(prog, buf, len)` and `md5_buf(buf, ...)`
     * operate on the private `__attribute__((aligned(16))) uchar buf[]`
     * stack array -- their vload16 calls go through private memory, never
     * through `payload` or any global pointer derived from it.
     * Therefore: NO global-memory vector access on payload, no risk of
     * NVIDIA Win cold-JIT validator rejecting the kernel for misaligned
     * vload at NDRange time.  The current 132-byte starting offset for
     * word_offset is safe; padding to 144 is unnecessary.  This audit was
     * performed because Shooter's bug2d (12-GPU RTX 4090) and Just's
     * bug3a (single GTX 1650) both hit the same -52 class on
     * md5_rules_phase0; the ARG_TRACE block below names the offending arg.
     * --------------------------------------------------------------- */
    size_t wo_size = (size_t)num_words * sizeof(uint32_t);
    size_t payload_pkt_off = 132u + wo_size;
    size_t payload_size = payload_pkt_off + (size_t)packed_size;

    /* Lazy alloc / grow paired host + device buffers (rev 1.91, 2026-05-04).
     * Adopted hashcat's host-buffer pattern: regular calloc + CL_MEM_USE_HOST_PTR
     * + sync CL_TRUE WriteBuffer. The driver wraps our host buffer and handles
     * pinning internally — NVIDIA Windows pin-on-demand becomes driver-internal,
     * not the user's VirtualLock fight against Windows working-set quota. ZERO
     * manual VirtualLock/mlock in hashcat's main code path; they ship millions
     * of users on Win NVIDIA via this pattern. ARG_TRACE in 1.89 confirmed our
     * 14 kernel args were all valid at NDRange time yet -52 still fired on
     * Shooter's 12-RTX-4090 + Just's GTX 1650; the failing layer was the
     * malloc_pinned + plain clCreateBuffer(NULL) + CL_FALSE async-write chain.
     * This converts ONLY the per-device dispatch_payload pair; slot pool
     * packed_buf / word_offset stay on the existing path until validated. */
    if (!d->b_dispatch_payload || payload_size > d->dispatch_payload_cap) {
        if (d->b_dispatch_payload) clReleaseMemObject(d->b_dispatch_payload);
        free(d->h_dispatch_payload);
        d->h_dispatch_payload = calloc(1, payload_size);
        if (!d->h_dispatch_payload) {
            GPU_FATAL("h_dispatch_payload calloc fail on dev %d (size=%zu)",
                      dev_idx, payload_size);
        }
        /* CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR: device buffer wraps our
         * host calloc'd region. Driver pins as needed (NVIDIA via internal
         * cuMemHostRegister-equivalent on both platforms; AMD ROCm via its
         * own pin pool). Kernel reads params/word_offset/words AND writes
         * hit_count via atomic_inc on the EMIT_HIT_4 macro. */
        d->b_dispatch_payload = clCreateBuffer(d->ctx,
            CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR,
            payload_size, d->h_dispatch_payload, &err);
        if (err != CL_SUCCESS || !d->b_dispatch_payload) {
            GPU_FATAL("b_dispatch_payload alloc err=%d on dev %d (size=%zu)",
                      err, dev_idx, payload_size);
        }
        d->dispatch_payload_cap = payload_size;
        d->h_dispatch_payload_cap = payload_size;
    }

    /* Device hit buffer capacity per kernel run (b_hits holds
     * GPU_PACKED_MAX_HITS records).  A run that fills it is re-run for the
     * remainder (B3 overflow loop below); the host buffer grows. */
    uint32_t b3_max_hits_cap = GPU_PACKED_MAX_HITS;

    /* Memo B Phase B7.1-B7.5/B7.8: derive mask_size for the third
     * dispatch axis. The B7.5-eligible configuration is (n_prepend in
     * [0, MASK_POS_CAP=16], n_append in [0, MASK_POS_CAP=16] post-B7.8;
     * pre-B7.8 cap was 8 per side), n_prepend + n_append >= 1);
     * chokepoint at mdxfind.c gates on this so dispatches that arrive
     * here have either no mask (mask_size==1) or a configuration
     * matching B7.5. mask_size = gpu_mask_total =
     * product(mask_sizes[0..n_prepend+n_append)) — the full Cartesian
     * count. */
    uint32_t b71_mask_size = 1;
    int b7_mask_eligible =
        (gpu_mask_n_prepend >= 0 && gpu_mask_n_prepend <= 32 &&
         gpu_mask_n_append  >= 0 && gpu_mask_n_append  <= 16 &&
         (gpu_mask_n_prepend + gpu_mask_n_append) >= 1 &&
         gpu_mask_total > 0 && gpu_mask_total <= 0xFFFFFFFFu);
    if (b7_mask_eligible) {
        b71_mask_size = (uint32_t)gpu_mask_total;
    }


    /* BF chunk-as-job Phase 2 (2026-05-10): effective_mask_size is the
     * kernel's per-word mask iteration range. For BF chunks (bf_num_masks
     * > 0) this is the chunk's per-word slice; for non-BF dispatches it
     * equals b71_mask_size (full keyspace). The salted-pack num_salts
     * pack at line ~10410 / per-page rewrite at line ~11607 must use
     * effective_mask_size so the layered axis (mask_size * salts_per_page)
     * matches what the kernel will iterate. The unsalted pack at line
     * ~10420 already uses the bf_num_masks override; lifting it to a
     * named local keeps both arms in sync. */
    uint32_t effective_mask_size = (bf_num_masks > 0u)
        ? bf_num_masks : b71_mask_size;
    /* The pre-radix axis size when -a multiplies a dot radix in, else 0
     * (gpujob.h gpu_dispatch_dot_base; checklist 74). */
    uint32_t dot_base = 0u;

    /* -a dot axis (plan sections 5, 15).  The dot sweep rides the mask axis as
     * its OUTERMOST digit, so all the host has to do is multiply 2^N into the
     * axis size; the kernel divides the prepend/append product back out and
     * what remains is the dot bitmask.  No params field, no flag, no width
     * crossing to the device.
     *
     * It is applied to effective_mask_size, NOT to b71_mask_size, and that
     * ordering is the whole of a defect found on 2026-10-31: with a mask
     * present, `bf_num_masks` OVERRIDES b71_mask_size a few lines below, so a
     * radix multiplied in before that point was simply discarded.  Measured on
     * fpga -- `-a -r` alone recovered 1 of 1 on the device, and `-a -r -n ?d`
     * recovered 0 while the CPU found it -- which is the three-axis cross
     * product silently losing its outermost axis.  The Metal twin applies the
     * shift after its own override and was already correct.
     *
     * N is the widest local part in THIS batch, which is cheap to find and
     * tight because the input is length-ordered (section 3) -- a batch is a
     * contiguous run of near-equal local lengths, so one width fits it with
     * little waste.  That is the third thing the ordering turns out to buy.
     *
     * Then N is clamped to what the grid can hold.  mask_size is launch-wide,
     * so it enters the NDRange as n_words x n_rules x 2^N x spp against
     * MDX_NDRANGE_HARD; section 15 computes that 16,384 words with 10 rules
     * leaves N = 13.  Clamping N loses coverage of longer locals, and the clamp
     * is REPORTED for that reason -- a sweep that covered 13 of a 23-character
     * local looks exactly like one that covered all of it.
     *
     * Section 15 argues for narrowing the WORD axis instead, trading measured
     * throughput for coverage.  That is a refinement and is deliberately not
     * done here: it belongs at the pack site in mdxfind.c, which chooses the
     * batch, not at the dispatch which only sees the batch it was handed. */
    if (Email && num_words > 0 && packed_words && word_offset) {
        uint32_t dot_w = 0, i;
        for (i = 0; i < num_words; i++) {
            uint32_t off = word_offset[i] & WOFF_H_OFF_MASK;
            if (off + 2u > packed_size) continue;
            uint32_t wl = (uint32_t)(uint8_t)packed_words[off]
                        | ((uint32_t)(uint8_t)packed_words[off + 1] << 8);
            const char *w = packed_words + off + 2;
            uint32_t h = wl, j;
            if (off + 2u + wl > packed_size) continue;
            /* A placeholder entry carries its local part's length
             * (head16, the dotless local): its key may hold an '@'. */
            if (gpu_seg_run && off + 4u + wl <= packed_size)
                h = (uint32_t)(uint8_t)packed_words[off + 2 + wl]
                  | ((uint32_t)(uint8_t)packed_words[off + 3 + wl] << 8);
            else
                for (j = 0; j < wl; j++) if (w[j] == '@') { h = j; break; }
            if (h > dot_w) dot_w = h;
        }
        /* GPU_EMAIL_DOT_WIDTH_MAX (gpujob.h), not WOFF_DOT_WIDTH_MAX: the
         * latter is a DEVICE macro in gpu_common.cl and a .cl is not a C
         * translation unit, so host code cannot see it.  The two are the same
         * number and the regress suite asserts that, along with mdxfind.c's
         * EMAIL_DOT_WIDTH_MAX -- one value under three names, in three files
         * that cannot share a header. */
        if (dot_w > (uint32_t)GPU_EMAIL_DOT_WIDTH_MAX)
            dot_w = (uint32_t)GPU_EMAIL_DOT_WIDTH_MAX;
        if ((int)dot_w > gpu_dot_width_asked) gpu_dot_width_asked = (int)dot_w;

        /* Clamp to the NDRange ceiling, counting the synthetic no-rule pass. */
        {
            unsigned long long lanes =
                (unsigned long long)num_words
                * ((unsigned long long)d->gpu_n_rules + 1ULL)
                * (unsigned long long)effective_mask_size;
            if (lanes < 1ULL) lanes = 1ULL;
            while (dot_w > 0u &&
                   lanes * (1ULL << dot_w) > (unsigned long long)MDX_NDRANGE_HARD)
                dot_w--;
        }
        if (dot_w > 0u) {
            dot_base = effective_mask_size;   /* C: the job's slice, pre-radix */
            effective_mask_size <<= dot_w;
            if ((int)dot_w > gpu_dot_width_used) gpu_dot_width_used = (int)dot_w;
        }
    }
    /* Hand the hit replay the base it must decode against (gpujob.h).  This is
     * the ONLY place the value exists after the dot radix and the grid clamp,
     * so it is the only honest place to publish it.  For every non-`-a`
     * dispatch it equals the expression the replay used to compute for itself
     * -- bf_num_masks when chunked, else gpu_mask_total when the mask is
     * eligible, else 1 -- so nothing but `-a` changes. */
    if (dev_idx >= 0 && dev_idx < GPUJOB_MAX_DEVS) {
        gpu_dispatch_mask_size[dev_idx] = (uint64_t)effective_mask_size;
        gpu_dispatch_dot_base[dev_idx]  = (uint64_t)dot_base;
    }

    /* B6 salt-axis (2026-05-06; §13.2 row 16.5): derive is-salted at the
     * pack site (op-direct). Row 17's `kern_is_salted_template` covers
     * the same condition at the kernel-arg-binding site (kernel-handle-
     * derived). Both signals exist intentionally at different code sites:
     * row 16.5's flag drives host pack (num_salts / num_salts_per_page /
     * salt_start population) BEFORE the kernel handle is resolved; row
     * 17's flag drives SETARG of the 3 salt args AFTER the kernel handle
     * is known. */
    /* B6.1 SHA1 fan-out (2026-05-06): JOB_SHA1SALTPASS joins the salted-
     * pack op set. Same salt-page outer loop, same num_salts_per_page
     * derivation, same 1024-salt page cap.
     * B6.2 SHA256 fan-out (2026-05-06): JOB_SHA256SALTPASS joins. Same
     * geometry; only the per-algorithm core (and resolved kernel handle)
     * differs.
     * B6.3 SHA224 fan-out (2026-05-06): JOB_SHA224SALTPASS joins. Same
     * geometry; sha256_block compression core, output truncated to 7 words. */
    /* B6.4 MD5PASSSALT fan-out (2026-05-06): JOB_MD5PASSSALT joins. Same
     * salt-page outer loop, same num_salts_per_page derivation. Salt
     * position (APPEND vs PREPEND of the PREPEND siblings) only changes
     * the byte order inside template_finalize; the host-side salt-pack
     * geometry is identical.
     * B6.5 SHA1PASSSALT fan-out (2026-05-06): JOB_SHA1PASSSALT joins —
     * SHA-family APPEND-shape sibling. Same salt-pack geometry; SHA1
     * compression + 5-word state matches SHA1SALTPASS, BE byte placement
     * + APPEND order matches MD5PASSSALT (modulo BE/LE). */
    int is_salted_pack = (op == JOB_MD5SALT || op == JOB_MD5SALTPASS ||
                          op == JOB_SHA1SALTPASS ||
                          op == JOB_SHA256SALTPASS ||
                          op == JOB_SHA224SALTPASS ||
                          op == JOB_MD5PASSSALT ||
                          op == JOB_SHA1PASSSALT ||
                          op == JOB_SHA1PASSUSERPASSUSER ||  /* e1063 */
                          /* B6.7 SHA256PASSSALT fan-out (2026-05-06):
                           * second SHA-family APPEND-shape salted variant.
                           * Same salt-pack geometry as the other salted
                           * siblings. */
                          op == JOB_SHA256PASSSALT ||
                          /* B6.9 SHA512 fan-out (2026-05-06): SHA512SALTPASS
                           * — first 64-bit-state salted variant. Same
                           * salt-pack geometry as the SHA-256 family
                           * (1024-salt page cap, num_salts_per_page
                           * derivation, salt_start advance). The kernel
                           * width difference (8 ulong state + 128-byte
                           * block + 128-bit length) is invisible to host
                           * salt-pack — only the salt buffer is read by
                           * the kernel's template_finalize. */
                          op == JOB_SHA512SALTPASS ||
                          /* e812 SHA384SALTPASS: same salt-pack geometry as
                           * SHA512SALTPASS (1024-salt page cap, num_salts_-
                           * per_page derivation, salt_start advance). The
                           * HASH_WORDS=12 width difference is invisible to
                           * host salt-pack. Without this entry num_salts /
                           * num_salts_per_page / salt_start are packed with
                           * the UNSALTED geometry (num_salts_per_page = 0)
                           * and the kernel never reads the salt. */
                          op == JOB_SHA384SALTPASS ||
                          /* B6.10 SHA512PASSSALT fan-out (2026-05-06):
                           * SHA512PASSSALT — second 64-bit-state salted
                           * variant; APPEND-shape sibling. FINAL B6
                           * ladder step. Same salt-pack geometry as
                           * SHA512SALTPASS — only the byte order inside
                           * template_finalize differs (APPEND vs
                           * PREPEND), invisible to host salt-pack.
                           * Without this entry the salt-page outer
                           * loop runs only one page and silently
                           * produces partial cracks (lesson from B6.9). */
                          op == JOB_SHA512PASSSALT ||
                          /* B6.6 (2026-05-06): MD5SALT family variants
                           * share kernel via params.algo_mode. */
                          op == JOB_MD5UCSALT ||
                          op == JOB_MD5revMD5SALT ||
                          op == JOB_MD5sub8_24SALT ||
                          op == JOB_MD5MD5SALT ||
                          /* B6.8 (2026-05-06): JOB_MD5_MD5SALTMD5PASS
                           * (e367) shares the MD5SALT kernel via
                           * algo_mode=4. Salt-pack geometry identical
                           * to MD5SALT — the hashsalt (32-byte hex) is
                           * packed in place of raw salt by gpu_pack_salts
                           * with use_hashsalt=1. */
                          op == JOB_MD5_MD5SALTMD5PASS ||
                          /* Family A (2026-05-07): HMAC-MD5 (e214) +
                           * HMAC-MD5_KPASS (e792) share the MD5SALT
                           * GPU kernel via algo_mode=5 / 6. Salt-pack
                           * geometry identical to MD5SALT — raw salt
                           * bytes (use_hashsalt=0). For KSALT (e214) the
                           * "salt" source is Typeuser (HMAC key); for
                           * KPASS (e792) it's Typesalt (HMAC message).
                           * gpu_salt_judy() resolves the right Judy. */
                          op == JOB_HMAC_MD5 ||
                          op == JOB_HMAC_MD5_KPASS ||
                          /* Family B (2026-05-07): HMAC-SHA1 (e215) +
                           * HMAC-SHA1_KPASS (e793) share the SHA1SALTPASS
                           * GPU kernel via algo_mode=5 / 6. Salt-pack
                           * geometry identical to SHA1SALTPASS — raw salt
                           * bytes (use_hashsalt=0). For KSALT (e215) the
                           * "salt" source is Typeuser (HMAC key); for
                           * KPASS (e793) it's Typesalt (HMAC message).
                           * gpu_salt_judy() resolves the right Judy. */
                          op == JOB_HMAC_SHA1 ||
                          op == JOB_HMAC_SHA1_KPASS ||
                          /* Family C (2026-05-07): HMAC-SHA224 (e216) +
                           * HMAC-SHA224_KPASS (e794) share the SHA224SALTPASS
                           * GPU kernel via algo_mode=5 / 6. Salt-pack
                           * geometry identical to SHA224SALTPASS — raw salt
                           * bytes (use_hashsalt=0). For KSALT (e216) the
                           * "salt" source is Typeuser (HMAC key); for
                           * KPASS (e794) it's Typesalt (HMAC message).
                           * gpu_salt_judy() resolves the right Judy. */
                          op == JOB_HMAC_SHA224 ||
                          op == JOB_HMAC_SHA224_KPASS ||
                          /* Family D (2026-05-08): HMAC-SHA256 (e217) +
                           * HMAC-SHA256_KPASS (e795) share the SHA256SALTPASS
                           * GPU kernel via algo_mode=5 / 6. Salt-pack
                           * geometry identical to SHA256SALTPASS — raw salt
                           * bytes (use_hashsalt=0). For KSALT (e217) the
                           * "salt" source is Typeuser (HMAC key); for
                           * KPASS (e795) it's Typesalt (HMAC message).
                           * gpu_salt_judy() resolves the right Judy. The
                           * HMAC body uses RUNTIME gate (NEVER `#if`;
                           * Pascal NVIDIA rev 1.7 ABORT lesson). Final
                           * HMAC family in the ladder. */
                          op == JOB_HMAC_SHA256 ||
                          op == JOB_HMAC_SHA256_KPASS ||
                          /* Family E HMAC-SHA384 carrier (2026-05-08):
                           * HMAC-SHA384 (e543) + HMAC-SHA384_KPASS (e796)
                           * share the SHA384SALTPASS-shaped carrier GPU
                           * kernel via algo_mode=5 / 6. Salt-pack geometry
                           * identical to SHA512SALTPASS (1024-salt page
                           * cap, num_salts_per_page derivation, salt_-
                           * start advance). For KSALT (e543) the "salt"
                           * source is Typeuser (HMAC key); for KPASS
                           * (e796) it's Typesalt (HMAC message). gpu_-
                           * salt_judy() resolves the right Judy. The
                           * kernel-internal width difference (HASH_WORDS=12
                           * vs SHA-512's 16) is invisible to host salt-
                           * pack — only the salt buffer is read by the
                           * kernel's template_finalize HMAC body. */
                          op == JOB_HMAC_SHA384 ||
                          op == JOB_HMAC_SHA384_KPASS ||
                          /* Family F (2026-05-08): HMAC-SHA512 ops share the
                           * SHA512SALTPASS GPU kernel via algo_mode=5/6. Salt-
                           * pack geometry identical to SHA512SALTPASS (1024-
                           * salt page cap, num_salts_per_page derivation,
                           * salt_start advance). For KSALT (e218) the "salt"
                           * source is Typeuser (HMAC key); for KPASS (e797)
                           * it's Typesalt (HMAC message). gpu_salt_judy()
                           * resolves the right Judy. */
                          op == JOB_HMAC_SHA512 ||
                          op == JOB_HMAC_SHA512_KPASS ||
                          /* Family G HMAC-RIPEMD-160 carrier (2026-05-08):
                           * HMAC-RMD160 (e211) + HMAC-RMD160_KPASS (e798)
                           * share the RIPEMD160SALTPASS-shaped carrier GPU
                           * kernel via algo_mode=5/6. Salt-pack geometry
                           * identical to SHA1SALTPASS (1024-salt page cap,
                           * num_salts_per_page derivation, salt_start
                           * advance) — same 64-byte block, 32-bit state
                           * width. For KSALT (e211) the "salt" source is
                           * Typeuser (HMAC key); for KPASS (e798) it's
                           * Typesalt (HMAC message). gpu_salt_judy()
                           * resolves the right Judy. The kernel-internal
                           * BASE_ALGO=ripemd160 (vs sha1) is invisible to
                           * host salt-pack — only the salt buffer is read
                           * by the kernel's template_finalize HMAC body. */
                          op == JOB_HMAC_RMD160 ||
                          op == JOB_HMAC_RMD160_KPASS ||
                          /* Family H HMAC-RIPEMD-320 carrier (2026-05-08):
                           * HMAC-RMD320 (e213) + HMAC-RMD320_KPASS (e799)
                           * share the RIPEMD320SALTPASS-shaped carrier GPU
                           * kernel via algo_mode=5/6. Salt-pack geometry
                           * identical to RIPEMD160SALTPASS (1024-salt page
                           * cap, num_salts_per_page derivation, salt_start
                           * advance) — same 64-byte block, 32-bit state
                           * width. For KSALT (e213) the "salt" source is
                           * Typeuser (HMAC key); for KPASS (e799) it's
                           * Typesalt (HMAC message). gpu_salt_judy()
                           * resolves the right Judy. The kernel-internal
                           * width difference (HASH_WORDS=10 vs RMD160's 5)
                           * is invisible to host salt-pack — only the salt
                           * buffer is read by the kernel's template_-
                           * finalize HMAC body. */
                          op == JOB_HMAC_RMD320 ||
                          op == JOB_HMAC_RMD320_KPASS ||
                          /* Family I HMAC-BLAKE2S carrier (2026-05-08):
                           * HMAC-BLAKE2S (e828) — single algo_mode (5); no
                           * KPASS sibling op exists. Routes via the hand-
                           * written Path A kern_template_phase0_hmac_blake2s.
                           * Salt-pack geometry identical to BLAKE2S256
                           * unsalted at the host layer (1024-salt page cap,
                           * num_salts_per_page derivation, salt_start
                           * advance) — same 64-byte block, 32-bit state
                           * width. The "salt" source is Typesalt (HMAC
                           * message; the password is the HMAC key inside
                           * the kernel). gpu_salt_judy() resolves Typesalt.
                           * The kernel-internal HMAC body inlines salt
                           * bytes as the BLAKE2S inner-block message —
                           * invisible to host salt-pack. */
                          op == JOB_HMAC_BLAKE2S ||
                          /* Family J HMAC-STREEBOG-256 carrier (2026-05-08):
                           * HMAC-STREEBOG256_KSALT (e838) + HMAC-STREEBOG256_-
                           * KPASS (e837) — share the Path A hand-written
                           * carrier GPU kernel via algo_mode=5/6. Salt-pack
                           * geometry identical to BLAKE2S256 unsalted at the
                           * host layer (1024-salt page cap, num_salts_per_page
                           * derivation, salt_start advance) — same 64-byte
                           * block, 32-bit state width. UNLIKE Families A-H
                           * whose KSALT siblings have TYPEOPT_NEEDUSER (salt-
                           * data in Typeuser), Streebog-256 HMAC has
                           * TYPEOPT_NEEDSALT for BOTH ops — salt-data lives
                           * in Typesalt[op]. gpu_salt_judy() routes both ops
                           * to the Typesalt default arm. The kernel-internal
                           * HMAC body uses algo_mode 5 vs 6 to swap the
                           * (key, msg) source mapping between `data` and
                           * `salt_bytes` (see template_finalize in
                           * gpu_hmac_streebog256_core.cl). */
                          op == JOB_HMAC_STREEBOG256_KSALT ||
                          op == JOB_HMAC_STREEBOG256_KPASS ||
                          /* Family K HMAC-STREEBOG-512 carrier (2026-05-08):
                           * HMAC-STREEBOG512_KSALT (e840) + HMAC-STREEBOG512_-
                           * KPASS (e839) - share the Path A hand-written
                           * carrier GPU kernel via algo_mode=5/6. Salt-pack
                           * geometry identical to Family J STREEBOG-256 at the
                           * host layer (1024-salt page cap, num_salts_per_page
                           * derivation, salt_start advance) - same 64-byte
                           * block, 32-bit state width at host-pack level
                           * (kernel-internal HASH_WORDS=16 vs 8 invisible to
                           * host pack). Same TYPEOPT_NEEDSALT routing as
                           * Family J - BOTH ops route via Typesalt through
                           * gpu_salt_judy() default arm. Final HMAC family
                           * in the ladder. */
                          op == JOB_HMAC_STREEBOG512_KSALT ||
                          op == JOB_HMAC_STREEBOG512_KPASS ||
                          /* PHPBB3 carrier (2026-05-08): JOB_PHPBB3
                           * (e455) — routes through the hand-written
                           * Path A salted-template kernel. Salt-pack
                           * geometry identical to MD5SALT at the host
                           * layer (1024-salt page cap, num_salts_per_-
                           * page derivation, salt_start advance) —
                           * only the salt CONTENT is per-PHPBB3 (the
                           * 12-byte "$H$<cost><8-byte salt>" prefix).
                           * gpu_pack_salts(use_hashsalt=0) packs the
                           * raw 12-byte salt prefix from saltsnap[].-
                           * salt; the kernel reads salt_bytes[3] (cost
                           * char) + salt_bytes[4..11] (salt) inside
                           * template_finalize. */
                          op == JOB_PHPBB3 ||
                          /* MD5CRYPT carrier (2026-05-08): JOB_MD5CRYPT
                           * (e511) — routes through the hand-written
                           * Path A salted-template kernel. Salt-pack
                           * geometry identical to PHPBB3 at the host
                           * layer (1024-salt page cap, num_salts_per_-
                           * page derivation, salt_start advance) -- only
                           * the salt CONTENT is per-MD5CRYPT (variable-
                           * length "$1$<salt>$" prefix; 5..12 bytes).
                           * gpu_pack_salts(use_hashsalt=0) packs the
                           * raw "$1$<salt>$" prefix from saltsnap[].salt;
                           * the kernel extracts the raw salt by skipping
                           * salt_bytes[0..2] ("$1$") and reading until
                           * '$' or end-of-buffer (cap 8 bytes) inside
                           * template_finalize. Phase 1 of the Unix-
                           * crypt ladder. */
                          op == JOB_MD5CRYPT ||
                          /* SHA256CRYPT carrier (2026-05-08): JOB_SHA256CRYPT
                           * (e512) -- routes through the hand-written
                           * Path A salted-template kernel. Salt-pack
                           * geometry identical to MD5CRYPT/PHPBB3 at the
                           * host layer (1024-salt page cap, num_salts_-
                           * per_page derivation, salt_start advance) --
                           * only the salt CONTENT is per-SHA256CRYPT
                           * (variable-length "$5$[rounds=N$]<salt>$"
                           * prefix). gpu_pack_salts(use_hashsalt=0)
                           * packs the raw prefix from saltsnap[].salt;
                           * the kernel parses + extracts raw_salt up
                           * to 16 bytes inside template_finalize.
                           * Phase 2 of the Unix-crypt ladder. */
                          op == JOB_SHA256CRYPT ||
                          /* SHA512CRYPT carrier (2026-05-08): JOB_SHA512CRYPT
                           * (e513) -- routes through the hand-written
                           * Path A salted-template kernel. Salt-pack
                           * geometry identical to SHA256CRYPT at the host
                           * layer (1024-salt page cap, num_salts_per_page
                           * derivation, salt_start advance) -- only the
                           * salt CONTENT is per-SHA512CRYPT (variable-
                           * length "$6$[rounds=N$]<salt>$" prefix; b64
                           * tail at 86 chars vs SHA256CRYPT's 43 but tail
                           * is excluded from the salt prefix scan).
                           * gpu_pack_salts(use_hashsalt=0) packs the raw
                           * prefix from saltsnap[].salt; the kernel
                           * parses + extracts raw_salt up to 16 bytes
                           * inside template_finalize. Phase 3 of the
                           * Unix-crypt ladder. */
                          op == JOB_SHA512CRYPT ||
                          /* SHA512CRYPTMD5 carrier (2026-05-08): JOB_-
                           * SHA512CRYPTMD5 (e510) -- REUSES Phase 3
                           * SHA512CRYPT's compiled kernel. Salt-pack
                           * geometry IDENTICAL to JOB_SHA512CRYPT (both
                           * use Typesalt with the same "$6$[rounds=N$]
                           * <salt>$" prefix; mdxfind.c:47077-47087 inserts
                           * the same line into BOTH Judy arrays).
                           * gpu_pack_salts(use_hashsalt=0). The MD5-pre-
                           * process happens HOST-side at mdxfind.c:12256-
                           * 12258 before gpu_try_pack; the salt path is
                           * unchanged from SHA512CRYPT. Phase 4 of the
                           * Unix-crypt ladder. */
                          op == JOB_SHA512CRYPTMD5 ||
                          /* DESCRYPT carrier (2026-05-08, Unix-crypt
                           * Phase 5): JOB_DESCRYPT (e500) -- routes
                           * through the hand-written Path A salted-
                           * template kernel. Salt-pack geometry
                           * identical to MD5CRYPT/PHPBB3 at the host
                           * layer (1024-salt page cap, num_salts_per_-
                           * page derivation, salt_start advance) -- only
                           * the salt CONTENT is per-DESCRYPT (the
                           * 2-byte phpitoa64 salt). gpu_pack_salts_op
                           * (use_hashsalt=0, op=JOB_DESCRYPT) packs the
                           * 2-byte salt from saltsnap[].salt with
                           * extended-DES `_CCCCSSSS` 9-char salts SKIPPED
                           * via the saltlen != 2 filter; the kernel
                           * reads salt_bytes[0..1] inside template_-
                           * finalize. Without this entry the salt-page
                           * outer loop runs only one page (n_pages=1
                           * with num_salts_per_page=0) and silently
                           * drops cracks for words whose hash matches
                           * any salt OTHER than salt index 0 (Phase 5
                           * 2026-05-08 fpga smoke caught: 1/5 cracks
                           * with the only matching salt being the one
                           * sentinel-0; the other 4 silent CPU fallback
                           * via Typedone[] without the host iterating
                           * salts on GPU). Phase 5 of the Unix-crypt
                           * ladder (FINAL phase). */
                          op == JOB_DESCRYPT ||
                          /* BCRYPT carrier (2026-05-08, Unix-crypt
                           * Phase 6): JOB_BCRYPT (e450) -- routes
                           * through the hand-written Path A salted-
                           * template kernel. Salt-pack geometry
                           * identical to MD5CRYPT/PHPBB3/DESCRYPT at
                           * the host layer (1024-salt page cap, num_-
                           * salts_per_page derivation, salt_start
                           * advance) -- only the salt CONTENT is per-
                           * BCRYPT (the 28- or 29-byte "$2[abkxy]$NN$
                           * <base64>" prefix). gpu_pack_salts(use_-
                           * hashsalt=0) packs the salt prefix from
                           * saltsnap[].salt; the kernel reads salt_-
                           * bytes[0..salt_len) and parses cost +
                           * variant + raw-salt inside template_finalize.
                           * Without this entry the salt-page outer
                           * loop runs only one page and silently drops
                           * cracks (Phase 5 DESCRYPT fpga smoke lesson:
                           * the 5th sibling-site is load-bearing). Phase
                           * 6 of the slab-retirement ladder (final
                           * major slab kernel). */
                          op == JOB_BCRYPT ||
                          /* a generic hx walker type with a salt or user:
                           * the same salt-page geometry */
                          gpu_hx_generic_channel(op) != 0);

    /* B6 salt-axis (2026-05-06; §13.4 row 27): derive salts_per_page +
     * n_pages for the outer salt-page loop. Initial cap of 1024 per
     * Memo B §3 R1 — keeps n_rules * mask_size * num_salts_per_page well
     * below the uint32 ceiling (4.29 G) for all realistic workloads. The
     * loop body re-writes first 132 bytes of b_dispatch_payload at the
     * start of each iteration to advance salt_start; hits accumulate
     * across pages into d->h_hits with NO per-page reset (each emitted
     * hit's combined_ridx encodes the global salt index unambiguously
     * via salt_local + salt_start, so de-dup is not needed across pages).
     *
     * For unsalted ops, n_pages = 1 and salts_per_page = 0 — the outer
     * loop runs exactly once and the OCLParams.num_salts_per_page slot
     * stays at 0 (kernel reads it as 0 → coerces to 1 → preserves
     * pre-B6 dispatch geometry byte-exact). */
    uint32_t salts_per_page = 0;
    uint32_t n_pages        = 1;
    uint32_t total_salts    = 0;
    if (is_salted_pack) {
        total_salts    = (uint32_t)d->salts_count;
        /* salts_per_page source priority (2026-05-09 dynsize prototype):
         *   1. MDXFIND_SPP env (user pin) — bypasses dynsize feedback
         *   2. dynsize cache (MDXFIND_DYNSIZE=1) for kern_template_phase0_md5salt
         *   3. Default 8192 (post-2026-05-20 fix; was 1024 pre-experiment)
         * Range cap [1, 65536] applied uniformly.
         *
         * 17x Maxwell MDXFIND_DYNSIZE=0 regression fix (2026-05-20): the
         * pre-experiment 1024 fallback was tuned against historical small
         * fixtures; on a 589940-salt-589 GH/s workload Maxwell GTX 960
         * measured 0.113 GH/s at spp_default=1024 vs 0.546 GH/s at
         * spp=8192. Bumping the fallback to 8192 aligns with the dynsize
         * cold-start seed at line 1182 and the documented empirical Pascal
         * optimum from gpu_md5salt_core.cl rev 1.5. */
        uint32_t spp_default = 8192u;
        {
            const char *sppenv = getenv("MDXFIND_SPP");
            if (sppenv && *sppenv && atoi(sppenv) > 0) {
                uint32_t v = (uint32_t)atoi(sppenv);
                if (v < DYNSIZE_SPP_MIN) v = DYNSIZE_SPP_MIN;
                if (v > DYNSIZE_SPP_MAX) v = DYNSIZE_SPP_MAX;
                spp_default = v;
            } else if (dynsize_is_enabled() &&
                       (op == JOB_MD5SALT || op == JOB_MD5UCSALT ||
                        op == JOB_MD5revMD5SALT || op == JOB_MD5sub8_24SALT ||
                        op == JOB_MD5MD5SALT || op == JOB_MD5_MD5SALTMD5PASS)) {
                /* Dynsize gate at salts_per_page derivation:
                 * `kern` is not in scope at this site (the kernel is
                 * resolved further down). Use op-based gate covering
                 * algo_modes 0-4 and 7:
                 *   JOB_MD5SALT       (e31,  mode 0)
                 *   JOB_MD5UCSALT     (e350, mode 1)
                 *   JOB_MD5revMD5SALT (e541, mode 2)
                 *   JOB_MD5sub8_24SALT(e542, mode 3)
                 *   JOB_MD5_MD5SALTMD5PASS (e367, mode 4) -- its OWN
                 *     entry, dynsize_e367 (2026-12-01): ~2x the per-pair
                 *     work, so sharing an EMA would mistune both.
                 *   JOB_MD5MD5SALT    (e347, mode 7)
                 * Modes 5/6 (HMAC-MD5) also resolve to
                 * kern_template_phase0_md5salt and stay EXCLUDED.
                 *
                 * The post-dispatch feedback site uses kern == ...
                 * equality (kern is in scope there). The two gates
                 * MUST agree on which dispatches are dynsize-targeted;
                 * keep them in sync if either changes. */
                dynsize_ensure_loaded(d, dev_idx);
                struct dynsize_entry *de = dynsize_entry_for(d, op);
                if (de->initialized &&
                    de->current_spp >= DYNSIZE_SPP_MIN &&
                    de->current_spp <= DYNSIZE_SPP_MAX) {
                    spp_default = de->current_spp;
                }
            }
        }
        salts_per_page = (total_salts < spp_default) ? total_salts : spp_default;
        /* Work-size guard (2026-07-29): the salt axis rides inside the single
         * 1-D global work size at the dispatch below
         * (global = num_words * n_rules * effective_mask_size * salt_axis,
         *  with salt_axis <= salts_per_page).  AMD GPUs bound a 1-D global
         * work size to the 32-bit global-ID range, so a large salted hashlist
         * (salts_per_page up to 8192) times a high rule count overflows it and
         * clEnqueueNDRangeKernel fails with CL_INVALID_GLOBAL_WORK_SIZE (-63)
         * -- e.g. 512 words * 20215 rules * 8192 salts = 8.5e10 >> 2^32.  Cap
         * salts_per_page so the product stays under the device ceiling; the
         * n_pages computation just below grows to keep every salt covered
         * (correctness preserved -- fewer salts per page, more pages).  Env
         * override MDXFIND_GPU_MAX_GLOBAL for devices whose real limit differs. */
        if (salts_per_page > 0u) {
            /* ~2^32 - 1M; headroom for the local round-up at dispatch.
             * MDXFIND_GPU_MAX_GLOBAL used to override this ceiling; the
             * salts_per_page capping below -- which is the actual
             * CL_INVALID_GLOBAL_WORK_SIZE fix -- is unconditional. */
            const uint64_t max_global = 0xFFF00000ULL;
            uint64_t per_salt = (uint64_t)num_words
                              * (uint64_t)d->gpu_n_rules
                              * (uint64_t)effective_mask_size;
            if (per_salt > 0ull) {
                uint64_t spp_cap = max_global / per_salt;
                if (spp_cap < 1ull) spp_cap = 1ull; /* per-salt work alone at the ceiling; enqueue may still error and is caught by the existing GPU_FATAL */
                if ((uint64_t)salts_per_page > spp_cap)
                    salts_per_page = (uint32_t)spp_cap;
            }
        }
        if (salts_per_page == 0u) {
            /* Defensive: salts_count == 0 should have been caught upstream
             * (gpujob_opencl.c:618 stale-salt protection). Treat as a no-
             * op dispatch — caller will see *nhits_out = 0. */
            n_pages = 1;
        } else {
            n_pages = (total_salts + salts_per_page - 1u) / salts_per_page;
            if (n_pages == 0u) n_pages = 1u;
        }
    }

    /* Pack the payload struct in host staging memory. */
    {
        unsigned char *p = (unsigned char *)d->h_dispatch_payload;
        OCLParams *pparams = (OCLParams *)p;
        memset(pparams, 0, sizeof(*pparams));
        pparams->compact_mask = d->compact_mask;
        pparams->num_words = num_words;
        pparams->num_masks = (uint32_t)d->gpu_n_rules;
        /* B7.1: num_salts repurposed as mask_size for the template path.
         * The slab-path salted kernels read num_salts directly; the rules-
         * engine / template path doesn't dispatch salted ops, so the slot
         * is free to repurpose here. Consistent with num_masks already
         * being repurposed as n_rules in this dispatch.
         *
         * B6 salt-axis (2026-05-06): when is_salted_pack is true, num_salts
         * carries the LAYERED axis = mask_size * num_salts_per_page so the
         * kernel can recover both via division by num_salts_per_page (see
         * gpu_template.cl:171 under #ifdef GPU_TEMPLATE_HAS_SALT). The host
         * outer salt-page loop overwrites these three fields (num_salts,
         * num_salts_per_page, salt_start) at the start of each iteration. */
        if (is_salted_pack) {
            uint32_t this_page_salts =
                (total_salts < salts_per_page) ? total_salts : salts_per_page;
            if (this_page_salts == 0u) this_page_salts = 1u;
            /* Phase 2 BF chunk-as-job (2026-05-10): use effective_mask_size
             * (= bf_num_masks for BF chunks, b71_mask_size otherwise) so
             * the layered axis num_salts = mask_size * num_salts_per_page
             * matches what the kernel will iterate. Pre-Phase-2 this used
             * b71_mask_size unconditionally; salted BF would over-pack
             * num_salts by gpu_mask_total/bf_num_masks (typically 100s-1000s)
             * and the kernel would compute mask_size = num_salts /
             * num_salts_per_page = full-keyspace, then mask_idx % mask_size
             * would access charsets beyond the chunk's per-word slice. */
            pparams->num_salts          = effective_mask_size * this_page_salts;
            pparams->num_salts_per_page = (uint64_t)this_page_salts;
            pparams->salt_start         = 0u;  /* page 0 starts at salt 0 */
        } else {
            /* Tranche 1 BF chunk-as-job (2026-05-09): when the dispatcher is
             * called with a non-zero bf_num_masks, override mask_size for the
             * kernel. The kernel derives mask_size = num_salts/num_salts_per_page
             * (and unsalted coerces num_salts_per_page=0 -> 1), so num_salts
             * IS the mask_size on the unsalted path. Default (bf_num_masks==0)
             * preserves existing behavior bit-identically. Phase 2: this is
             * now effective_mask_size (= bf_num_masks for BF, b71_mask_size
             * otherwise) — same value the salted arm uses. */
            pparams->num_salts          = effective_mask_size;
            pparams->num_salts_per_page = 0u;  /* unsalted: kernel coerces 0->1 */
            pparams->salt_start         = 0u;
        }
        pparams->n_prepend = (uint32_t)gpu_mask_n_prepend;
        pparams->n_append  = (uint32_t)gpu_mask_n_append;
        /* -a: the dot digit is mask_idx_local / C, not / the full position
         * product (checklist 74).  Unread by the template when 0. */
        pparams->mask_base0 = (uint64_t)dot_base;
        /* Tranche 1 BF chunk-as-job (2026-05-09): cursor + per-word stride.
         * Default 0/0 = today's behavior (kernel mask_idx unchanged). The
         * Tranche 2 kernel edit adds these into mask_idx; until then the
         * fields are present but ignored on the kernel side. */
        pparams->mask_start            = mask_start;
        pparams->mask_offset_per_word  = mask_offset_per_word;
        /* BF Phase 1.8 (2026-05-10): inner_iter — number of mask values each
         * work-item processes for the same (word, rule). Host coerces 0→1
         * here so unsalted-BF callers can pass 0 to mean "today's behavior".
         * Cap = 16 (enforced by adaptive_bf_chunk_size servo). Kernel applies
         * the same coercion defensively. Default 0 (memset) for non-BF. */
        pparams->inner_iter            = (inner_iter == 0u) ? 1u : inner_iter;
        if (pparams->inner_iter > 16u) pparams->inner_iter = 16u;
        /* B6.6 (2026-05-06): per-algorithm runtime variant flag. MD5SALT
         * family (e31/e350/e541/e542) shares one kernel; algo_mode selects
         * the inner-digest hex-encoding variant. 0=LC (e31), 1=UC (e350),
         * 2=REV (e541), 3=SLICE (e542). All other algos: 0 (default; no
         * variant logic in their fragments — the unused parameter is
         * documented in each fragment via `(void)algo_mode`).
         * B6.8 (2026-05-06): mode 4 = JOB_MD5_MD5SALTMD5PASS (e367) —
         * outer MD5 over (hex32(MD5(salt)) || hex32(MD5(pass))). Salt-hex
         * pre-computed by host; pass-hex computed in the fragment. */
        /* B7.7a (2026-05-07): JOB_MD5UC also uses algo_mode=1 (uppercase
         * hex). Distinct from JOB_MD5UCSALT (salted MD5 with UC inner
         * digest) which is in the SALT family — the kernel branch
         * differs (template_iterate UC vs salted-finalize UC). For the
         * unsalted MD5 template kernel, algo_mode=1 selects md5_to_hex_uc
         * in the iter loop; iter=1 byte-exact since UC only fires
         * inter-iter (mirrors the CPU path at mdxfind.c:25386 MDstart). */
        if (op == JOB_MD5UCSALT || op == JOB_MD5UC) pparams->algo_mode = 1u;
        else if (op == JOB_MD5revMD5SALT)         pparams->algo_mode = 2u;
        else if (op == JOB_MD5sub8_24SALT)        pparams->algo_mode = 3u;
        else if (op == JOB_MD5MD5SALT)            pparams->algo_mode = 7u;  /* e347 */
        else if (op == JOB_MD5_MD5SALTMD5PASS)    pparams->algo_mode = 4u;
        /* e1063 SHA1PASSUSERPASSUSER rides the SHA1PASSSALT kernel; mode 1
         * makes finalize_append_be hash (pass || salt) twice. */
        else if (op == JOB_SHA1PASSUSERPASSUSER)  pparams->algo_mode = 1u;
        /* Family A (2026-05-07): HMAC-MD5 modes share the MD5SALT
         * template kernel; algo_mode 5 = KSALT (e214: key=salt,msg=pass),
         * 6 = KPASS (e792: key=pass,msg=salt). The HMAC body at the top
         * of template_finalize returns early after writing the digest. */
        else if (op == JOB_HMAC_MD5)              pparams->algo_mode = 5u;
        else if (op == JOB_HMAC_MD5_KPASS)        pparams->algo_mode = 6u;
        /* Family B (2026-05-07): HMAC-SHA1 modes share the SHA1SALTPASS
         * template kernel; algo_mode 5 = KSALT (e215: key=salt,msg=pass),
         * 6 = KPASS (e793: key=pass,msg=salt). The HMAC body at the top
         * of template_finalize (gated on HASH_WORDS==5) returns early
         * after writing the digest. */
        else if (op == JOB_HMAC_SHA1)             pparams->algo_mode = 5u;
        else if (op == JOB_HMAC_SHA1_KPASS)       pparams->algo_mode = 6u;
        /* Family C (2026-05-07): HMAC-SHA224 modes share the SHA224SALTPASS
         * template kernel; algo_mode 5 = KSALT (e216: key=salt,msg=pass),
         * 6 = KPASS (e794: key=pass,msg=salt). The HMAC body at the top
         * of template_finalize (gated on HASH_WORDS==7) returns early
         * after writing the digest. */
        else if (op == JOB_HMAC_SHA224)           pparams->algo_mode = 5u;
        else if (op == JOB_HMAC_SHA224_KPASS)     pparams->algo_mode = 6u;
        /* Family D (2026-05-08): HMAC-SHA256 modes share the SHA256SALTPASS
         * template kernel; algo_mode 5 = KSALT (e217: key=salt,msg=pass),
         * 6 = KPASS (e795: key=pass,msg=salt). The HMAC body at the top
         * of template_finalize uses the RUNTIME gate `if (HASH_WORDS == 8
         * && algo_mode >= 5u)` (see prominent CRITICAL comment in
         * finalize_prepend_be.cl.frag forbidding `#if HASH_WORDS == 8`
         * conversion; rev 1.7 / Pascal NVIDIA failure 2026-05-07).
         * Returns early after writing the full 8-word digest (no
         * truncation, unlike Family C SHA224 which drops h[7]). */
        else if (op == JOB_HMAC_SHA256)           pparams->algo_mode = 5u;
        else if (op == JOB_HMAC_SHA256_KPASS)     pparams->algo_mode = 6u;
        /* Family E HMAC-SHA384 carrier (2026-05-08): HMAC-SHA384 modes
         * share the SHA384SALTPASS-shaped carrier template kernel;
         * algo_mode 5 = KSALT (e543: key=salt,msg=pass), 6 = KPASS
         * (e796: key=pass,msg=salt). The HMAC body at the top of
         * template_finalize (gated on HASH_WORDS==12 in finalize_-
         * prepend_be64.cl.frag) returns early after writing the
         * 6-ulong digest into st->state[0..5] (template_state_to_h
         * decomposes into st->h[0..11], 12 LE uint32 = 48 bytes). */
        else if (op == JOB_HMAC_SHA384)           pparams->algo_mode = 5u;
        else if (op == JOB_HMAC_SHA384_KPASS)     pparams->algo_mode = 6u;
        /* Family F (2026-05-08): HMAC-SHA512 modes share the SHA512SALTPASS
         * template kernel; algo_mode 5 = KSALT (e218: key=salt,msg=pass),
         * 6 = KPASS (e797: key=pass,msg=salt). The HMAC body at the top of
         * template_finalize (gated on HASH_WORDS==16 in finalize_prepend_-
         * be64.cl.frag) returns early after writing the 8-ulong digest into
         * st->state[0..7] (template_state_to_h decomposes into st->h[0..15],
         * 16 LE uint32 = 64 bytes; no truncation vs SHA-384's 6-word). */
        else if (op == JOB_HMAC_SHA512)           pparams->algo_mode = 5u;
        else if (op == JOB_HMAC_SHA512_KPASS)     pparams->algo_mode = 6u;
        /* Family G HMAC-RIPEMD-160 carrier (2026-05-08): HMAC-RMD160 modes
         * share the RIPEMD160SALTPASS-shaped carrier template kernel;
         * algo_mode 5 = KSALT (e211: key=salt,msg=pass), 6 = KPASS (e798:
         * key=pass,msg=salt). The HMAC body at the top of template_-
         * finalize (gated on HASH_WORDS==5 in finalize_prepend_rmd.cl.frag)
         * returns early after writing the 5-uint32 digest directly into
         * st->h[0..4] (LE-native; no bswap32 vs SHA-1/SHA-2 cores). */
        else if (op == JOB_HMAC_RMD160)           pparams->algo_mode = 5u;
        else if (op == JOB_HMAC_RMD160_KPASS)     pparams->algo_mode = 6u;
        /* Family H HMAC-RIPEMD-320 carrier (2026-05-08): HMAC-RMD320 modes
         * share the RIPEMD320SALTPASS-shaped carrier template kernel;
         * algo_mode 5 = KSALT (e213: key=salt, msg=pass), 6 = KPASS (e799:
         * key=pass, msg=salt). The HMAC body at the top of template_-
         * finalize (gated on HASH_WORDS==10 in finalize_prepend_rmd.cl.frag)
         * returns early after writing the 10-uint32 digest directly into
         * st->h[0..9] (LE-native; no bswap32 vs SHA-1/SHA-2 cores). */
        else if (op == JOB_HMAC_RMD320)           pparams->algo_mode = 5u;
        else if (op == JOB_HMAC_RMD320_KPASS)     pparams->algo_mode = 6u;
        /* Family I HMAC-BLAKE2S carrier (2026-05-08): HMAC-BLAKE2S routes
         * to the hand-written Path A kernel; algo_mode 5 = key=$pass,
         * msg=$salt (the only HMAC-BLAKE2S shape in mdxfind — there is no
         * KSALT sibling op). The HMAC body at the top of template_finalize
         * (gated on algo_mode == 5u in gpu_hmac_blake2s_core.cl) returns
         * early after writing the 8-uint32 LE digest into st->h[0..7]. */
        else if (op == JOB_HMAC_BLAKE2S)          pparams->algo_mode = 5u;
        /* Family J HMAC-STREEBOG-256 carrier (2026-05-08): HMAC-STREEBOG-256
         * modes share the hand-written Path A carrier kernel; algo_mode
         * 5 = KSALT (e838: key=salt, msg=pass), 6 = KPASS (e837: key=pass,
         * msg=salt). The HMAC body at the top of template_finalize (gated
         * on algo_mode >= 5u in gpu_hmac_streebog256_core.cl, single
         * branch covering both modes since math is identical) returns early
         * after writing the 32-byte digest (8 LE uint32) into st->h[0..7].
         * The host's gpu_salt_judy() resolves Typeuser (KSALT, key source) or
         * Typesalt (KPASS, msg source) per the conventional HMAC role mapping. */
        else if (op == JOB_HMAC_STREEBOG256_KSALT) pparams->algo_mode = 5u;
        else if (op == JOB_HMAC_STREEBOG256_KPASS) pparams->algo_mode = 6u;
        /* Family K HMAC-STREEBOG-512 carrier (2026-05-08): HMAC-STREEBOG-512
         * modes share the hand-written Path A carrier kernel; algo_mode
         * 5 = KSALT (e840: key=salt, msg=pass), 6 = KPASS (e839: key=pass,
         * msg=salt). The HMAC body at the top of template_finalize (gated
         * on algo_mode >= 5u in gpu_hmac_streebog512_core.cl, single
         * branch covering both modes since math is identical) returns early
         * after writing the 64-byte digest (16 LE uint32) into st->h[0..15].
         * BOTH ops route via Typesalt through gpu_salt_judy() default arm
         * (TYPEOPT_NEEDSALT for both KSALT and KPASS - mirrors Family J
         * STREEBOG-256). Final HMAC family in the ladder. */
        else if (op == JOB_HMAC_STREEBOG512_KSALT) pparams->algo_mode = 5u;
        else if (op == JOB_HMAC_STREEBOG512_KPASS) pparams->algo_mode = 6u;
        /* PHPBB3 carrier (2026-05-08): JOB_PHPBB3 (e455) -- single algo_mode
         * (0; the algorithm is a single fixed shape; the iteration count
         * is decoded inside the kernel from salt_bytes[3] via phpitoa64
         * reverse lookup, NOT selected via algo_mode). Explicit set for
         * clarity; redundant with the default-arm 0u below. */
        else if (op == JOB_PHPBB3)                 pparams->algo_mode = 0u;
        /* MD5CRYPT carrier (2026-05-08): JOB_MD5CRYPT (e511) -- single
         * algo_mode (0; BSD $1$ md5crypt is a single fixed shape with
         * FIXED 1000-iteration count, no algo_mode-controlled variants).
         * Explicit set for clarity; redundant with the default-arm 0u
         * below. Phase 1 of the Unix-crypt ladder. */
        else if (op == JOB_MD5CRYPT)               pparams->algo_mode = 0u;
        /* SHA256CRYPT carrier (2026-05-08): JOB_SHA256CRYPT (e512) --
         * single algo_mode (0; the algorithm is a single fixed shape;
         * the rounds count is decoded INSIDE the kernel from the
         * "rounds=N$" optional salt prefix, NOT selected via algo_mode).
         * Phase 4 SHA512CRYPTMD5 will introduce algo_mode=1 against the
         * same shared core (selecting MD5-preprocess of the password
         * before feeding into the SHA-512 chain). Explicit set for
         * clarity; redundant with the default-arm 0u below. Phase 2 of
         * the Unix-crypt ladder. */
        else if (op == JOB_SHA256CRYPT)            pparams->algo_mode = 0u;
        /* SHA512CRYPT carrier (2026-05-08): JOB_SHA512CRYPT (e513) --
         * single algo_mode (0; the algorithm is a single fixed shape;
         * the rounds count is decoded INSIDE the kernel from the
         * "rounds=N$" optional salt prefix, NOT selected via algo_mode).
         * Phase 4 SHA512CRYPTMD5 will introduce algo_mode=1 against the
         * same shared core at HASH_WORDS=16 (selecting MD5-preprocess
         * of the password before feeding into the SHA-512 chain).
         * Explicit set for clarity; redundant with the default-arm 0u
         * below. Phase 3 of the Unix-crypt ladder. */
        else if (op == JOB_SHA512CRYPT)            pparams->algo_mode = 0u;
        /* SHA512CRYPTMD5 carrier (2026-05-08): JOB_SHA512CRYPTMD5 (e510)
         * -- algo_mode = 1u selects the KERNEL-SIDE MD5-preprocess of
         * the password BEFORE the SHA-crypt chain runs. The kernel
         * (gpu_shacrypt_core.cl rev 1.3+ at HASH_WORDS=16, BASE_ALGO=
         * sha512crypt) runs the SAME compiled program as SHA512CRYPT;
         * the algo_mode=1u branch in template_finalize replaces the
         * private pw[] buffer with the 32-char ASCII-hex of MD5(pw),
         * sets plen=32, then continues into the unmodified SHA-crypt
         * chain. This is correct under rules: rules apply to the
         * original password BEFORE gpu_try_pack; the kernel sees the
         * post-rule plaintext and MD5-preprocesses THAT (matching CPU
         * semantics where checkhash applies rules first, then crypt-
         * round computes MD5(post-rule) inside JOB_SHA512CRYPTMD5
         * dispatch at mdxfind.c:12199-12212). The HOST-side substitution
         * at mdxfind.c:12256-12258 lives only in the slab-path arm of
         * gpu_try_pack and is INERT for the rules-engine path (which
         * packs raw `cur` directly at mdxfind.c:11017-11021); kernel-
         * side preprocess is the unifying fix. Phase 4 of the Unix-
         * crypt ladder. */
        else if (op == JOB_SHA512CRYPTMD5)         pparams->algo_mode = 1u;
        /* DESCRYPT carrier (2026-05-08, Unix-crypt Phase 5): JOB_DESCRYPT
         * (e500). algo_mode = 7u (next free integer; 0 default + 1
         * SHA512CRYPTMD5/MD5UC + 2 MD5revMD5SALT + 3 MD5sub8_24SALT + 4
         * MD5_MD5SALTMD5PASS + 5 HMAC KSALT family + 6 HMAC KPASS family
         * = 0..6 used). DESCRYPT is bespoke and will NOT share with
         * BCRYPT (BCRYPT will need its own algo_modes for future BCRYPT
         * variants like BCRYPTMD5). The kernel ignores algo_mode (single-
         * mode algorithm); the value matters only for cache-key
         * consistency with the defines_str BASE_ALGO=descrypt. Phase 5
         * of the Unix-crypt ladder (FINAL phase). */
        else if (op == JOB_DESCRYPT)              pparams->algo_mode = 7u;
        /* BCRYPT carrier (2026-05-08, Unix-crypt Phase 6): JOB_BCRYPT
         * (e450). algo_mode = 8u (next free integer after DESCRYPT's 7;
         * 0..7 used). BCRYPT is bespoke and reserves algo_mode 8-15 for
         * future BCRYPT-family kernel-side variants (e.g., BCRYPTMD5
         * could claim 9 if it ever gets dedicated kernel-side preprocess-
         * ing). The kernel ignores algo_mode (single-mode algorithm; only
         * JOB_BCRYPT routes here -- compound siblings are CPU-only); the
         * value matters only for cache-key consistency with the defines_-
         * str BASE_ALGO=bcrypt. Phase 6 of the slab-retirement ladder
         * (final major slab kernel). */
        else if (op == JOB_BCRYPT)                pparams->algo_mode = 8u;
        else                                      pparams->algo_mode = 0u;
        pparams->max_probe = 256;
        pparams->hash_data_count = d->hash_data_count;
        pparams->max_hits = b3_max_hits_cap;
        pparams->overflow_count = d->overflow_count;
        /* Iteration count threaded through from the per-device max_iter
         * (set by gpu_opencl_set_max_iter at gpujob_init from Maxiter). */
        pparams->max_iter = d->max_iter < 1 ? 1 : d->max_iter;
        /* B6.11 SHA1DRU (2026-05-06): JOB_SHA1DRU's 1M-iteration loop is
         * INSIDE template_finalize; the kernel's outer iter loop must run
         * exactly ONCE so only the FINAL state (after 1M inner iterations)
         * is probed. CPU semantics at mdxfind.c:14261-14285 also probe
         * exactly once after the for-loop. Force max_iter=1 regardless of
         * user `-i` (which doesn't apply to SHA1DRU at the CPU level either
         * — the 1M is hardcoded in the algorithm). Without this override,
         * `-i N` would cause N redundant emits at iter levels 1..N for the
         * same final state (different `mask = 1u << (iter & 31)` values
         * defeat the hashes_shown dedup). */
        if (op == JOB_SHA1DRU) pparams->max_iter = 1;
        /* Family A (2026-05-07): HMAC-MD5 has no CPU iter loop; the CPU
         * paths at mdxfind.c:29250 (KSALT) + mdxfind.c:29423 (KPASS)
         * compute exactly one HMAC and call checkhashkey/checkhashsalt
         * once per (word, salt). The kernel's outer iter loop must run
         * exactly ONCE — without this override `-i N` would emit N
         * redundant hits at iter levels 1..N for the same final digest.
         * Mirror SHA1DRU pattern (max_iter=1). */
        if (op == JOB_HMAC_MD5 || op == JOB_HMAC_MD5_KPASS)
            pparams->max_iter = 1;
        /* Family B (2026-05-07): HMAC-SHA1 has no CPU iter loop either
         * — same rationale as Family A. CPU paths at mdxfind.c:29301
         * (KSALT) + mdxfind.c:29454 (KPASS) compute exactly one HMAC
         * per (word, salt). Force max_iter=1. */
        if (op == JOB_HMAC_SHA1 || op == JOB_HMAC_SHA1_KPASS)
            pparams->max_iter = 1;
        /* Family C (2026-05-07): HMAC-SHA224 has no CPU iter loop either
         * — same rationale as Families A and B. CPU paths at HMAC_start
         * (mdxfind.c:29406, KSALT case JOB_HMAC_SHA224 at line 29326) +
         * HMAC_KPASS_start (mdxfind.c:29509, KPASS case JOB_HMAC_SHA224_-
         * KPASS at line 29479) compute exactly one HMAC per (word, salt).
         * Force max_iter=1. */
        if (op == JOB_HMAC_SHA224 || op == JOB_HMAC_SHA224_KPASS)
            pparams->max_iter = 1;
        /* Family D (2026-05-08): HMAC-SHA256 has no CPU iter loop either —
         * same rationale as Families A/B/C. CPU paths at HMAC_start
         * (mdxfind.c:29581, KSALT case JOB_HMAC_SHA256) + HMAC_KPASS_start
         * (mdxfind.c:29734, KPASS case JOB_HMAC_SHA256_KPASS) compute
         * exactly one HMAC per (word, salt). Force max_iter=1. */
        if (op == JOB_HMAC_SHA256 || op == JOB_HMAC_SHA256_KPASS)
            pparams->max_iter = 1;
        /* Family E HMAC-SHA384 carrier (2026-05-08): HMAC-SHA384 has no
         * CPU iter loop either — same rationale as Families A/B/C. CPU
         * paths at HMAC_start (mdxfind.c:29369, KSALT case JOB_HMAC_-
         * SHA384) + HMAC_KPASS_start (mdxfind.c:29522, KPASS case JOB_-
         * HMAC_SHA384_KPASS) compute exactly one HMAC per (word, salt).
         * Force max_iter=1. */
        if (op == JOB_HMAC_SHA384 || op == JOB_HMAC_SHA384_KPASS)
            pparams->max_iter = 1;
        /* Family F (2026-05-08): HMAC-SHA512 has no CPU iter loop either —
         * same rationale as Families A/B/C/E. CPU paths at HMAC_start
         * (mdxfind.c:29400, KSALT case JOB_HMAC_SHA512) + HMAC_KPASS_start
         * (mdxfind.c:29553, KPASS case JOB_HMAC_SHA512_KPASS) compute
         * exactly one HMAC per (word, salt). Force max_iter=1. */
        if (op == JOB_HMAC_SHA512 || op == JOB_HMAC_SHA512_KPASS)
            pparams->max_iter = 1;
        /* Family G HMAC-RIPEMD-160 carrier (2026-05-08): HMAC-RMD160 has no
         * CPU iter loop either — same rationale as Families A/B/C/E/F. CPU
         * paths at HMAC_start (mdxfind.c:29391, KSALT case JOB_HMAC_RMD160)
         * + HMAC_KPASS_start (mdxfind.c:29584, KPASS case JOB_HMAC_RMD160_-
         * KPASS) compute exactly one HMAC per (word, salt). Force max_iter=1. */
        if (op == JOB_HMAC_RMD160 || op == JOB_HMAC_RMD160_KPASS)
            pparams->max_iter = 1;
        /* Family H HMAC-RIPEMD-320 carrier (2026-05-08): HMAC-RMD320 has no
         * CPU iter loop either — same rationale as Families A/B/C/E/F/G.
         * CPU paths at HMAC_start (mdxfind.c:29428, KSALT case JOB_HMAC_-
         * RMD320) + HMAC_KPASS_start (mdxfind.c:29616, KPASS case JOB_-
         * HMAC_RMD320_KPASS) compute exactly one HMAC per (word, salt).
         * Force max_iter=1. */
        if (op == JOB_HMAC_RMD320 || op == JOB_HMAC_RMD320_KPASS)
            pparams->max_iter = 1;
        /* Family I HMAC-BLAKE2S carrier (2026-05-08): HMAC-BLAKE2S has no
         * CPU iter loop either — same rationale as Families A/B/C/E/F/G/H.
         * CPU path at mdxfind.c:30391 calls checkhashsalt(curin, 64, s1,
         * saltlen, 0, job) with iter=0 sentinel (suppresses xNN suffix);
         * single HMAC per (word, salt). Force max_iter=1 to prevent the
         * kernel's outer iter loop from emitting redundant hits at iter
         * levels 1..N for the same final state. */
        if (op == JOB_HMAC_BLAKE2S)
            pparams->max_iter = 1;
        /* Family J HMAC-STREEBOG-256 carrier (2026-05-08): HMAC-STREEBOG-256
         * has no CPU iter loop either — same rationale as Families A/B/C/E/F/-
         * G/H/I. CPU paths at JOB_HMAC_STREEBOG256_KPASS (mdxfind.c:30764) +
         * JOB_HMAC_STREEBOG256_KSALT (mdxfind.c:30822) compute exactly one
         * HMAC per (word, salt) and call checkhashsalt with iter=0 sentinel.
         * Force max_iter=1 to prevent redundant hits at iter levels 1..N. */
        if (op == JOB_HMAC_STREEBOG256_KSALT || op == JOB_HMAC_STREEBOG256_KPASS)
            pparams->max_iter = 1;
        /* Family K HMAC-STREEBOG-512 carrier (2026-05-08): HMAC-STREEBOG-512
         * has no CPU iter loop either - same rationale as Families A/B/C/E/F/-
         * G/H/I/J. CPU paths at JOB_HMAC_STREEBOG512_KPASS (mdxfind.c:30918) +
         * JOB_HMAC_STREEBOG512_KSALT (mdxfind.c:30975) compute exactly one
         * HMAC per (word, salt) and call checkhashsalt with iter=0 sentinel.
         * Force max_iter=1 to prevent redundant hits at iter levels 1..N. */
        if (op == JOB_HMAC_STREEBOG512_KSALT || op == JOB_HMAC_STREEBOG512_KPASS)
            pparams->max_iter = 1;
        /* PHPBB3 carrier (2026-05-08): JOB_PHPBB3 (e455). The internal
         * iter loop (count = 1 << itoa64(salt[3]); typically 128..2^30
         * iters) lives INSIDE template_finalize (mirrors SHA1DRU's
         * 1M-loop-in-finalize pattern). Only the FINAL state is probed
         * (CPU semantics at mdxfind.c:13620 calls checkhashbb ONCE
         * after the for-loop). Force max_iter=1 so the kernel's outer
         * iter loop runs exactly once and template_iterate (a stub) is
         * never called; user `-i N` would otherwise emit N redundant
         * hits at iter levels 1..N for the same final state. */
        if (op == JOB_PHPBB3)
            pparams->max_iter = 1;
        /* MD5CRYPT carrier (2026-05-08): JOB_MD5CRYPT (e511). The
         * internal iter loop (FIXED 1000 iters per BSD $1$ md5crypt)
         * lives INSIDE template_finalize (mirrors PHPBB3 / SHA1DRU
         * pattern). Only the FINAL state is probed (CPU semantics at
         * mdxfind.c:13071 calls hybrid_check ONCE after the for-loop).
         * Force max_iter=1 so the kernel's outer iter loop runs exactly
         * once and template_iterate (a stub) is never called; user
         * `-i N` would otherwise emit N redundant hits at iter levels
         * 1..N for the same final state. Phase 1 of the Unix-crypt
         * ladder. */
        if (op == JOB_MD5CRYPT)
            pparams->max_iter = 1;
        /* SHA256CRYPT carrier (2026-05-08): JOB_SHA256CRYPT (e512). The
         * internal rounds loop (default 5000 iters; configurable via
         * "rounds=N$" salt prefix decoded INSIDE the kernel) lives
         * INSIDE template_finalize (mirrors MD5CRYPT pattern; only the
         * FINAL state is probed -- CPU semantics at mdxfind.c:12290
         * calls the b64 reconstruction ONCE after the inner for-loop).
         * Force max_iter=1 so the kernel's outer iter loop runs exactly
         * once and template_iterate (a stub) is never called; user
         * `-i N` would otherwise emit N redundant hits at iter levels
         * 1..N for the same final state. Phase 2 of the Unix-crypt
         * ladder. */
        if (op == JOB_SHA256CRYPT)
            pparams->max_iter = 1;
        /* SHA512CRYPT carrier (2026-05-08): JOB_SHA512CRYPT (e513). The
         * internal rounds loop (default 5000 iters; configurable via
         * "rounds=N$" salt prefix decoded INSIDE the kernel) lives
         * INSIDE template_finalize (mirrors SHA256CRYPT pattern; only
         * the FINAL state is probed -- CPU semantics at mdxfind.c:12290
         * calls the b64 reconstruction ONCE after the inner for-loop).
         * Force max_iter=1 so the kernel's outer iter loop runs exactly
         * once and template_iterate (a stub) is never called; user
         * `-i N` would otherwise emit N redundant hits at iter levels
         * 1..N for the same final state. Phase 3 of the Unix-crypt
         * ladder. */
        if (op == JOB_SHA512CRYPT)
            pparams->max_iter = 1;
        /* SHA512CRYPTMD5 carrier (2026-05-08): JOB_SHA512CRYPTMD5 (e510).
         * Same internal-iter shape as SHA512CRYPT (5-step chain + variable-
         * rounds main loop INSIDE template_finalize); only the FINAL
         * state is probed -- CPU semantics at mdxfind.c:12290 calls the
         * b64 reconstruction ONCE after the inner for-loop (with the MD5-
         * hex-substituted password). Force max_iter=1 so the kernel's
         * outer iter loop runs exactly once. Phase 4 of the Unix-crypt
         * ladder. */
        if (op == JOB_SHA512CRYPTMD5)
            pparams->max_iter = 1;
        /* DESCRYPT carrier (2026-05-08, Unix-crypt Phase 5): JOB_DESCRYPT
         * (e500). The 25-iter DES Feistel loop (FIXED iter count per Unix
         * DES crypt(3) "old-style") lives INSIDE template_finalize;
         * mirrors PHPBB3 / MD5CRYPT / SHA256CRYPT / SHA512CRYPT pattern.
         * Only the FINAL state is probed (CPU semantics at mdxfind.c:
         * 23673 calls JSLG once after the bsd_crypt_des for-loop). Force
         * max_iter=1 so the kernel's outer iter loop runs exactly once
         * and template_iterate (a stub) is never called; user `-i N`
         * would otherwise emit N redundant hits at iter levels 1..N for
         * the same final state. Phase 5 of the Unix-crypt ladder (FINAL
         * phase). */
        if (op == JOB_DESCRYPT)
            pparams->max_iter = 1;
        /* BCRYPT carrier (2026-05-08, Unix-crypt Phase 6): JOB_BCRYPT
         * (e450). The 2^cost Eksblowfish iter loop (cost parsed per-
         * salt-string at kernel entry; 4..31 range clamped) lives INSIDE
         * template_finalize; mirrors PHPBB3 / MD5CRYPT / SHA256CRYPT /
         * SHA512CRYPT / DESCRYPT pattern. Only the FINAL state is probed
         * (CPU semantics: bcrypt yields a single 24-byte digest per
         * crypt_rn call). Force max_iter=1 so the kernel's outer iter
         * loop runs exactly once and template_iterate (a stub) is never
         * called; user `-i N` would otherwise emit N redundant hits at
         * iter levels 1..N for the same final state. Phase 6 of the
         * slab-retirement ladder (final major slab kernel). */
        if (op == JOB_BCRYPT)
            pparams->max_iter = 1;
        /* B3 cursor protocol fields (Memo B §2):
         *   input_cursor_start / rule_cursor_start: 0 on first dispatch;
         *     advanced on re-issue when overflow_first_set was 1.
         *   inner_iter (BF Phase 1.8, was output_cursor_start): set by caller
         *     for BF chunks; left 0 here (memset above) so non-BF dispatches
         *     stay bit-identical. Host coercion 0->1 happens in kernel.
         *   overflow_first_set: kernel sets to 1 if any lane overflowed.
         *   overflow_first_word: SENTINEL 0xFFFFFFFFu so first overflowing
         *     lane wins CAS-min on its lane gid (kernel writes gid here,
         *     host re-derives word/rule via div/mod n_words).
         *   num_rules: sub-phase 1a.2 renamed slot (was
         *     overflow_first_rule, unused in B3); A1/A3 dispatchers set
         *     pre-enqueue. No defensive zero-write needed here. */
        pparams->input_cursor_start  = 0;
        pparams->rule_cursor_start   = 0;
        pparams->overflow_first_set  = 0;
        pparams->overflow_first_word = 0xFFFFFFFFu;

        /* hit_count slot (offset 128). Kernel atomic_inc's it; init zero. */
        uint32_t *phit = (uint32_t *)(p + 128);
        *phit = 0;

        /* word_offset[] (offset 132). */
        memcpy(p + 132, word_offset, wo_size);

        /* packed_words[] (offset 132+wo_size). */
        memcpy(p + payload_pkt_off, packed_words, packed_size);

        /* ---- UTF-32 path: tag the per-word class into bits 30-31 -------
         *
         * DONE ON THE PAYLOAD COPY, deliberately and necessarily.  The
         * caller's word_offset[] is the jobg slot's array: it is reused
         * across dispatches AND it is read back by the host hit replay
         * (gpujob_opencl.c, `uint32_t pos = g->word_offset[widx];`), which
         * masks nothing.  Tagging it in place would corrupt the emitted
         * plaintext of every crack while the digest stayed right -- the
         * signature of a bug nothing downstream can detect.
         *
         * The class is re-derived here with classify_utf8() over the packed
         * bytes rather than carried down from mdxfind.c's LineInfo.enc.  Same
         * function, same bytes (the pack site writes the post-$HEX[] string
         * that classify_utf8 already ran on), no edit to a file another agent
         * is editing, and the two can be cross-checked against each other.
         *
         * Cost is one byte scan over at most GPU_RULES_MAX_WORDS_PER_BATCH
         * words per DISPATCH, against up to 1.6 billion lanes in it. */
        /* ONE predicate for the tag AND the kernel swap AND the replay.  They
         * were separate tests for one revision and the mismatch was immediate:
         * the tag went into word_offset bits 30-31 while the BYTE kernel ran,
         * and that kernel masks NOTHING, so every word offset carried bit 30 --
         * wild global reads and `md5_rules ovr-state read err=-5`.  Tagging an
         * array whose reader does not mask it has bitten three times in this
         * feature; sharing the predicate is what stops a fourth. */
        if (gpu_u32_active()) {
            uint32_t *pwoff = (uint32_t *)(p + 132);
            const unsigned char *ppk = (const unsigned char *)(p + payload_pkt_off);
            uint32_t cls_counts[3];
            gpu_u32_tag_word_offsets(pwoff, num_words, ppk, cls_counts);
            /* The per-batch class PARTITION lived here and is GONE, not
             * disabled.  It was measured WRONG: 14,687 recovered against the
             * CPU's 15,950 with the two sets DISJOINT, because the partition is
             * applied to the PAYLOAD COPY -- it has to be, the caller's array
             * is the jobg slot's and the hit replay reads it back -- so the
             * device's word_idx indexed the PERMUTED order while the replay
             * resolved the UNPERMUTED array.  Every emitted plaintext belonged
             * to a different word.  Reviving it needs either a
             * payload-lane -> widx permutation handed to the replay, or the tag
             * and permutation moved onto the caller's array with the replay
             * masking bits 30-31; it is not a matter of re-enabling a flag. */
            /* One line per session, not per dispatch: the class mix is a
             * property of the wordlist and 1.2K dispatches of it is noise. */
            {
                static int said = 0;
                if (!said) {
                    said = 1;
                    fprintf(stderr,
                        "GPU rule engine: first UTF-32 batch — word classes "
                        "A(ascii)=%u W(utf8-wide)=%u I(undecodable)=%u of %u\n",
                        cls_counts[0], cls_counts[1], cls_counts[2], num_words);
                }
            }
        }
        /* -E / -a: tag each word's local-part length into the PAYLOAD COPY's
         * word_offset, bits 22-29.  Outside the gpu_u32_active() block on
         * purpose: -E is independent of -8, so this must run in byte mode too.
         * Both taggers are non-destructive, so their order does not matter.
         * NEVER the jobg slot's array -- the host hit replay reads that one and
         * masks nothing; see gpu_u32_tag_word_offsets. */
        if (EmailLocal || Email) {
            gpu_tag_head_lens((uint32_t *)(p + 132), num_words,
                              (const unsigned char *)(p + payload_pkt_off));
        }
    }

    /* ONE coalesced host->GPU write — synchronous (CL_TRUE) per hashcat
     * pattern. With CL_MEM_USE_HOST_PTR the driver may optimize this to
     * an internal flush/sync (no actual DMA copy on unified-memory
     * implementations); we keep the call for spec correctness so devices
     * that need an explicit transfer get one. CL_TRUE drops the event
     * chain — NDRange below uses (0, NULL) wait_list. */
    err = clEnqueueWriteBuffer(d->queue, d->b_dispatch_payload, CL_TRUE,
                               0, payload_size, d->h_dispatch_payload,
                               0, NULL, NULL);
    if (err != CL_SUCCESS) {
        GPU_FATAL("b_dispatch_payload write err=%d on dev %d (size=%zu)",
                  err, dev_idx, payload_size);
    }

    /* Memo B B1 verification gate: emit one [pipe] line per dispatch
     * with the host->GPU write count. Was 4 (b_packed_buf + b_chunk_index
     * + b_params + b_hit_count); now 1 (b_dispatch_payload). The gate
     * for B1 sign-off is "n_writes=1 in every rules-engine dispatch
     * trace line" -- if you ever see n_writes != 1 here, B1 has a bug. */
    {
        static int _pipe_trace_cached = -1;
        if (_pipe_trace_cached == -1) {
            const char *e = NULL /* was MDXFIND_PIPE_TRACE */;
            _pipe_trace_cached = (e && *e && *e != '0') ? 1 : 0;
        }
        if (_pipe_trace_cached == 1) {
            /* n_writes=1 is constant since 1.91 conversion to hashcat
             * pattern (one sync CL_TRUE write). Was tracking w_count under
             * the old async pattern; now hardcoded for the contract gate. */
            GPU_DEBUG_FPRINTF(stderr,
                    "[pipe] dev=%d path=rules n_writes=1 payload_bytes=%zu "
                    "params_bytes=%zu woff_bytes=%zu packed_bytes=%u\n",
                    dev_idx, payload_size,
                    sizeof(OCLParams), wo_size, packed_size);
        }
    }

    /* On-GPU dedup buffer (theory #1, mdx-architect 2026-04-30). One
     * uint slot per loaded target (compact entries + overflow entries).
     * Allocated lazily here at first rules dispatch — by now both
     * gpu_opencl_set_compact_table and gpu_opencl_set_overflow have run.
     * Persists across all subsequent dispatches; only zero-initialized
     * once. The kernel uses atomic_inc to gate hit emission: only the
     * first lane to crack a given target (prior count == 0) emits. The
     * host-side dedup gate at mdxfind.c:8044 is the safety net.
     *
     * Sizing: hash_data_count + overflow_count slots, 4 bytes each.
     * For HashMob.100k × rockyou-class workloads this is ~152 MB on the
     * GPU plus the same on host (zero buffer). 4090 has 24 GB; fits 100x.
     *
     * OpenCL 1.2 atomic_inc requires uint (32-bit). Hashcat's hashes_shown
     * is also u32 per slot; we follow the same convention. */
    {
        size_t need_slots = (size_t)d->hash_data_count + (size_t)d->overflow_count;
        if (need_slots == 0) need_slots = 1;   /* avoid 0-byte buffer */
        if (!d->b_hashes_shown || need_slots > d->hashes_shown_count) {
            /* MDXFIND_PIN_TRACE=1 enables the per-device hashes_shown
             * START line; the existing "allocated" line is the DONE.
             * Gated because 12 simultaneous 144MB allocations is the
             * candidate cause of the "10 second pause" Shooter
             * reports — visible when diagnosing, not in normal output. */
            static int _ht_trace_cached = -1;
            if (_ht_trace_cached == -1) {
                const char *_e = NULL /* was MDXFIND_PIN_TRACE */;
                _ht_trace_cached = (_e && *_e && *_e != '0') ? 1 : 0;
            }
            struct timespec _hs_t0, _hs_t1;
            clock_gettime(CLOCK_MONOTONIC, &_hs_t0);
            if (_ht_trace_cached) {
                GPU_DEBUG_FPRINTF(stderr,
                    "OpenCL GPU[%d]: hashes_shown alloc START %zuMB\n",
                    dev_idx, (need_slots * sizeof(uint32_t)) / (1024*1024));
            }
            if (d->b_hashes_shown) clReleaseMemObject(d->b_hashes_shown);
            size_t bytes = need_slots * sizeof(uint32_t);
            /* Apply MIN_BUFFER_BYTES floor: tiny workloads (6 hashes, 0
             * overflow → 24 B) trip Windows NVIDIA's cold-JIT static
             * validator (CL_INVALID_KERNEL_ARGS at NDRange) even though
             * the kernel guards `if (gid < total_targets)`. Allocate the
             * floor and zero-fill the entire region. Shooter 12-GPU RTX
             * 4090 bug2b 2026-05-04: dev that just allocated a 24-byte
             * hashes_shown was always the one that crashed dispatch. */
            size_t alloc_bytes = bytes < MIN_BUFFER_BYTES ? MIN_BUFFER_BYTES : bytes;
            d->b_hashes_shown = clCreateBuffer(d->ctx, CL_MEM_READ_WRITE,
                                               alloc_bytes, NULL, &err);
            if (err != CL_SUCCESS || !d->b_hashes_shown) {
                /* Same shape as the zero-init failure below: this warned about
                 * a degradation it did not perform, then returned NULL, which
                 * abandons the dispatch and yields a clean exit 0 with no hits. */
                GPU_FATAL("hashes_shown alloc failed dev=%d slots=%zu bytes=%zu err=%d",
                          dev_idx, need_slots, alloc_bytes, err);
            }
            /* Zero-initialize the FULL allocation (including any min-size
             * tail). The buffer persists across dispatches; this runs
             * exactly once per session (or on grow, which shouldn't happen
             * since hash_data_count + overflow_count is fixed at load
             * time). */
            err = gpu_zero_buffer(d->queue, d->b_hashes_shown, alloc_bytes);
            {
                cl_int _e = clFinish(d->queue);
                if (_e != CL_SUCCESS) GPU_FATAL("hashes_shown zero-init clFinish dev=%d alloc=%zu err=%d", dev_idx, alloc_bytes, _e);
            }
            clock_gettime(CLOCK_MONOTONIC, &_hs_t1);
            if (err != CL_SUCCESS) {
                /* Both the fill and the host-staged write failed. The old
                 * code warned "on-GPU dedup disabled, host dedup still
                 * active" and returned NULL -- but returning NULL abandons
                 * the DISPATCH, so the caller saw no hits at all. The message
                 * described a graceful degradation that was never implemented,
                 * and the run looked clean while computing nothing. A GPU
                 * operation that fails has to be loud. */
                GPU_FATAL("hashes_shown zero-init failed (fill and host stage) "
                          "dev=%d alloc=%zu err=%d", dev_idx, alloc_bytes, err);
            }
            d->hashes_shown_count = need_slots;
            if (_ht_trace_cached) {
                double _hs_ms = (_hs_t1.tv_sec - _hs_t0.tv_sec) * 1e3
                              + (_hs_t1.tv_nsec - _hs_t0.tv_nsec) / 1e6;
                GPU_DEBUG_FPRINTF(stderr,
                    "OpenCL GPU[%d]: hashes_shown alloc DONE in %.2fs (%zu slots, %zuMB)\n",
                    dev_idx, _hs_ms / 1e3, need_slots, bytes / (1024*1024));
            }
            GPU_DEBUG_FPRINTF(stderr,
                "OpenCL GPU[%d]: hashes_shown allocated (%zu slots, %zuMB) - "
                "on-GPU dedup active\n",
                dev_idx, need_slots, bytes / (1024*1024));
        }
    }

    /* B1: params + hit_count + word_offset + packed_words are already
     * written into b_dispatch_payload by the single coalesced
     * clEnqueueWriteBuffer above. The old separate b_params write and
     * b_hit_count zero-fill have been deleted -- both fields live inside
     * the payload now. The kernel reads them at deterministic offsets
     * (params @ 0; hit_count @ 128; word_offset @ 132; words @ 132+4*N).
     * See gpu/gpu_md5_rules.cl md5_rules_phase0 kernel header for the
     * layout contract. */

    /* Set kernel args. Order MUST match the template_phase0 declaration in
     * gpu/gpu_template.cl (payload buffer first, then everything else).
     *
     * The op being dispatched picks its template kernel; there is no other
     * kernel to run instead.  A program that fails to build has already
     * exited inside gpu_kernel_cache_build_program_at with its build log, and
     * a kernel-create failure inside its _kernel_lazy helper, so NULL here
     * means the op has no template arm at all.  Fatal: until 2026-11-15 this
     * line substituted the legacy MD5 kernel,
     * and an NTLMH batch whose template failed to build on fglrx was hashed
     * as MD5 -- 1 line of 830 found, exit 0. */
    cl_kernel kern = gpu_template_resolve_kernel(d, dev_idx, op);
    if (!kern)
        GPU_FATAL("op=%d has no arm in gpu_template_resolve_kernel "
                  "(device %d)", op, dev_idx);
    /* UTF-32 path.  Runs AFTER the template resolver and BEFORE the BF-fast
     * swap below, and it is op-agnostic: every template instantiation carries
     * the UTF-32 arm (gpu_template.cl, #ifdef GPU_U32_WALKER_PRESENT), so the
     * resolved template kernel is already the right kernel and all this block
     * does is make sure the device has the tagged rule program and the case
     * tables.  (It also used to refuse the legacy byte kernel under -8, or
     * swap md5_rules_mixed_phase0 in for MD5; the resolver result is now the
     * only kernel, so that went with the fallback, 2026-11-15.) */
    if (gpu_u32_active()) {
        /* Uploads the combined byte+UTF-32 rule program and the case tables
         * for this device.  Returns 0 or exits; there is no soft failure. */
        (void)gpu_opencl_u32_rules_lazy(d, dev_idx);
    }
    /* Phase 1.9 Tranche A1 (2026-05-10): BF-fast MD5 kernel swap. The
     * standard resolver picked the slow MD5 template
     * (d->kern_template_phase0) for JOB_MD5; if the dispatch is BF-fast
     * eligible (host-side gate: unsalted JOB_MD5, Numrules<=1, append-
     * only mask, napp in [1,8]) and the BF-fast template compile +
     * kernel lazy succeed on this device, swap to
     * d->kern_template_phase0_md5_bf. The two kernels share the
     * "template_phase0" name + signature; A1's BF-fast body is byte-
     * identical to the slow path, so the swap is byte-exact and
     * provides the integration surface for A2-A4 perf work. A BF-fast
     * build failure exits inside the build call; a kernel-create failure
     * is fatal here (it used to keep the slow kernel silently). The swap
     * is gated on
     * `kern == d->kern_template_phase0` so we never accidentally
     * displace a salted-op kernel or a non-MD5 algorithm's template.
     * Op==JOB_MD5UC reuses kern_template_phase0 (algo_mode=1) and is
     * NOT eligible for the BF-fast path in A1 — the producer-side
     * gate restricts to JOB_MD5 only. */
    /* Standalone lean BF driver swap (A1, 2026-12-04). A pure unsalted
     * brute-force chunk (bf_num_masks > 0) for the eligible op set runs on the
     * lean "bruteforce_phase0" kernel instead of the 25k-instruction
     * template_phase0 (PTX-measured 3k spills/candidate on fpga; the cause of
     * the 0.614 GH/s MD5 BF ceiling). Arg-compatible, so the 16-arg unsalted
     * binding below is unchanged. Gated on kern == the base unsalted template
     * kernel so a salted/other arm is never displaced; it precedes the
     * in-template bf_fast swap below and (once kern is swapped) makes it inert
     * for these chunks. A1 wires MD5 only; A1b adds SHA1/SHA256; A3 retires the
     * in-template bf_fast path if the standalone wins. */
    int bf_standalone = 0;
    {
        int bfalgo = gpu_bruteforce_algo_for_op(op);
        /* Base template kernel this op resolved to; only displace that, never a
         * salted/other arm. 0=MD5(+MD5UC), 1=SHA1, 2=SHA256. */
        cl_kernel base = (bfalgo == 1) ? d->kern_template_phase0_sha1
                       : (bfalgo == 2) ? d->kern_template_phase0_sha256
                       : d->kern_template_phase0;
        /* BF chunk test is mask_offset_per_word, NOT bf_num_masks: a chunked
         * wordlist -n/-N job sets bf_num_masks too (mdxfind.c "range travels
         * for ANY chunked job"), and the lean kernel ignores rules, -E/-a/-k
         * and truncates words at 255 bytes -- so a wordlist mask job on it
         * hashed word+mask for every rule lane and the replay labelled it with
         * the lane's rule.  bf_offset_per_word is nonzero only on a BF chunk
         * (mdxmain.c BF producer, mdxfind.c self-test nbf); every other jobg
         * resets it to 0. */
        if (!is_salted_pack && !gpu_u32_active() && mask_offset_per_word > 0u &&
            bfalgo >= 0 && kern == base)
        {
            if (gpu_opencl_bruteforce_compile(d, dev_idx, bfalgo) != 0 ||
                gpu_opencl_bruteforce_kernel_lazy(d, dev_idx, bfalgo) != 0 ||
                d->kern_bruteforce[bfalgo] == NULL)
                GPU_FATAL("standalone BF kernel (algo %d) unavailable on device %d",
                          bfalgo, dev_idx);
            kern = d->kern_bruteforce[bfalgo];
            bf_standalone = 1;
        }
    }
    if (bf_fast_eligible && op == JOB_MD5 &&
        kern == d->kern_template_phase0)
    {
        if (gpu_opencl_template_md5_bf_compile(d, dev_idx) != 0 ||
            gpu_opencl_template_md5_bf_kernel_lazy(d, dev_idx) != 0 ||
            d->kern_template_phase0_md5_bf == NULL)
            GPU_FATAL("BF-fast MD5 template kernel unavailable on device %d",
                      dev_idx);
        kern = d->kern_template_phase0_md5_bf;
    }
    /* B6 salt-axis (2026-05-06): a salted pack must be served by one of the
     * salted template kernels below. */
    if (is_salted_pack &&
        kern != d->kern_template_phase0_md5salt &&
        kern != d->kern_template_phase0_md5saltpass &&
        kern != d->kern_template_phase0_sha1saltpass &&
        kern != d->kern_template_phase0_sha256saltpass &&
        kern != d->kern_template_phase0_sha224saltpass &&
        /* B6.4 MD5PASSSALT fan-out (2026-05-06): first APPEND-shape salted
         * variant. Add to the salted-kernel-safety allowlist. */
        kern != d->kern_template_phase0_md5passsalt &&
        /* B6.5 SHA1PASSSALT fan-out (2026-05-06): first SHA-family APPEND-
         * shape salted variant. Add to the salted-kernel-safety allowlist. */
        kern != d->kern_template_phase0_sha1passsalt &&
        /* B6.7 SHA256PASSSALT fan-out (2026-05-06): second SHA-family
         * APPEND-shape salted variant. Add to the salted-kernel-safety
         * allowlist. */
        kern != d->kern_template_phase0_sha256passsalt &&
        /* B6.9 SHA512 fan-out (2026-05-06): SHA512SALTPASS — first
         * 64-bit-state salted variant. Add to the salted-kernel-safety
         * allowlist. */
        kern != d->kern_template_phase0_sha512saltpass &&
        /* B6.10 SHA512PASSSALT fan-out (2026-05-06): SHA512PASSSALT —
         * second 64-bit-state salted variant; APPEND-shape sibling.
         * FINAL B6 ladder step. */
        kern != d->kern_template_phase0_sha512passsalt &&
        /* Family E HMAC-SHA384 carrier (2026-05-08): SHA384SALTPASS-shaped
         * template kernel for HMAC-SHA384 ops via algo_mode=5/6. Without
         * this entry the salted-kernel-safety gate skips dispatch and CPU
         * picks up only word_idx=0 via Typedone[] oracle. */
        kern != d->kern_template_phase0_sha384saltpass &&
        /* Family G HMAC-RIPEMD-160 carrier (2026-05-08): RIPEMD160SALTPASS-
         * shaped template kernel for HMAC-RMD160 ops via algo_mode=5/6.
         * Without this entry the salted-kernel-safety gate skips dispatch
         * and CPU picks up only word_idx=0 via Typedone[] oracle. */
        kern != d->kern_template_phase0_ripemd160saltpass &&
        /* Family H HMAC-RIPEMD-320 carrier (2026-05-08): RIPEMD320SALTPASS-
         * shaped template kernel for HMAC-RMD320 ops via algo_mode=5/6.
         * Without this entry the salted-kernel-safety gate skips dispatch
         * and CPU picks up only word_idx=0 via Typedone[] oracle. */
        kern != d->kern_template_phase0_ripemd320saltpass &&
        /* Family I HMAC-BLAKE2S carrier (2026-05-08): hand-written Path A
         * carrier template kernel for HMAC-BLAKE2S (e828) via algo_mode=5.
         * Without this entry the salted-kernel-safety gate skips dispatch
         * and CPU picks up only word_idx=0 via Typedone[] oracle.
         * (Family E 2026-05-08 lesson: missing salted-kernel-safety entry
         * = "WARN salted kernel for op=N unavailable" + silent CPU
         * fallback. Sibling sites 3 (this gate) and 4 (kern_is_salted_-
         * template at line ~9530+) ALWAYS appear together for salted
         * templates — extending one means extending both.) */
        kern != d->kern_template_phase0_hmac_blake2s &&
        /* Family J HMAC-STREEBOG-256 carrier (2026-05-08): hand-written
         * Path A carrier template kernel for HMAC-STREEBOG256_KSALT (e838)
         * + HMAC-STREEBOG256_KPASS (e837) via algo_mode=5/6. Without this
         * entry the salted-kernel-safety gate skips dispatch with the
         * "salted kernel for op=N unavailable" warning + CPU picks up
         * only word_idx=0 via Typedone[] oracle. */
        kern != d->kern_template_phase0_hmac_streebog256 &&
        /* Family K HMAC-STREEBOG-512 carrier (2026-05-08): hand-written
         * Path A carrier template kernel for HMAC-STREEBOG512_KSALT (e840)
         * + HMAC-STREEBOG512_KPASS (e839) via algo_mode=5/6. Without this
         * entry the salted-kernel-safety gate skips dispatch with the
         * "salted kernel for op=N unavailable" warning + CPU picks up
         * only word_idx=0 via Typedone[] oracle. Final HMAC family in
         * the ladder. */
        kern != d->kern_template_phase0_hmac_streebog512 &&
        /* PHPBB3 carrier (2026-05-08): hand-written Path A salted-
         * template kernel for JOB_PHPBB3 (e455). Without this entry
         * the salted-kernel-safety gate skips dispatch with the
         * "salted kernel for op=455 unavailable" warning + CPU picks
         * up only word_idx=0 via Typedone[] oracle. Sibling site to
         * the kern_is_salted_template OR-chain below; per
         * feedback_architect_host_wiring_reflex.md sites 3+4 ALWAYS
         * appear together for salted templates. */
        kern != d->kern_template_phase0_phpbb3 &&
        /* MD5CRYPT carrier (2026-05-08): hand-written Path A salted-
         * template kernel for JOB_MD5CRYPT (e511). Without this entry
         * the salted-kernel-safety gate skips dispatch with the
         * "salted kernel for op=511 unavailable" warning + CPU picks
         * up only word_idx=0 via Typedone[] oracle. Sibling site to
         * the kern_is_salted_template OR-chain below. */
        kern != d->kern_template_phase0_md5crypt &&
        /* SHA256CRYPT carrier (2026-05-08): hand-written Path A salted-
         * template kernel for JOB_SHA256CRYPT (e512). Without this entry
         * the salted-kernel-safety gate skips dispatch with the
         * "salted kernel for op=512 unavailable" warning + CPU picks
         * up only word_idx=0 via Typedone[] oracle. Sibling site to
         * the kern_is_salted_template OR-chain below. Phase 2 of the
         * Unix-crypt ladder. */
        kern != d->kern_template_phase0_sha256crypt &&
        /* SHA512CRYPT carrier (2026-05-08): hand-written Path A salted-
         * template kernel for JOB_SHA512CRYPT (e513). Without this entry
         * the salted-kernel-safety gate skips dispatch with the
         * "salted kernel for op=513 unavailable" warning + CPU picks
         * up only word_idx=0 via Typedone[] oracle. Sibling site to
         * the kern_is_salted_template OR-chain below; per
         * feedback_architect_host_wiring_reflex.md sites 3+4 ALWAYS
         * appear together for salted templates. Phase 3 of the Unix-
         * crypt ladder. */
        kern != d->kern_template_phase0_sha512crypt &&
        /* DESCRYPT carrier (2026-05-08, Unix-crypt Phase 5): hand-written
         * Path A salted-template kernel for JOB_DESCRYPT (e500). Without
         * this entry the salted-kernel-safety gate skips dispatch with
         * the "salted kernel for op=500 unavailable" warning + CPU picks
         * up only word_idx=0 via Typedone[] oracle. Sibling site to the
         * kern_is_salted_template OR-chain below; per feedback_architect_-
         * host_wiring_reflex.md sites 3+4 ALWAYS appear together for
         * salted templates. Phase 5 of the Unix-crypt ladder (FINAL
         * phase). */
        kern != d->kern_template_phase0_descrypt &&
        /* BCRYPT carrier (2026-05-08, Unix-crypt Phase 6): hand-written
         * Path A salted-template kernel for JOB_BCRYPT (e450). Without
         * this entry the salted-kernel-safety gate skips dispatch with
         * the "salted kernel for op=450 unavailable" warning + CPU picks
         * up only word_idx=0 via Typedone[] oracle. Sibling site to the
         * kern_is_salted_template OR-chain below; per feedback_architect_-
         * host_wiring_reflex.md sites 3+4 ALWAYS appear together for
         * salted templates. Phase 6 of the slab-retirement ladder (final
         * major slab kernel). */
        kern != d->kern_template_phase0_bcrypt &&
        /* a salted generic hx walker core carries the salted signature */
        !gpu_hx_generic_channel(op)) {
        /* Build and kernel-create failures exit before this point, so a
         * salted pack reaching an unsalted kernel is a wiring defect (an
         * op mapped to the wrong arm, or a salted kernel missing from this
         * list).  It used to warn once and return NULL -- "CPU will catch
         * up via Typedone[]" -- which in fact recovered word 0 only. */
        GPU_FATAL("salted op=%d resolved to an unsalted kernel on device %d",
                  op, dev_idx);
    }

    /* B7.1/B7.2: ensure b_template_mask_charsets and b_template_mask_sizes
     * are bound on every dispatch. Production runs without -n / -N never
     * call gpu_opencl_set_mask, so the buffers would be NULL — but the
     * kernel signature requires them. Lazy-allocate sentinels here; the
     * kernel's (n_prepend == 0 && n_append >= 1) gate prevents any actual
     * read of the sentinel charsets, and mask_sizes sentinel of all-1s
     * makes any stray loop iteration's divmod terminate safely.
     *
     * Every kernel dispatched here is a template_phase0 instantiation, so
     * the mask args are always bound.  (A kern_is_template flag used to
     * exclude the legacy md5_rules_phase0 and md5_rules_mixed_phase0
     * kernels, which take neither; neither can be dispatched since the
     * resolver fallback was removed, 2026-11-15.) */
    /* B6 salt-axis (2026-05-06; §11 row 17): parallel flag for the salted
     * variants. Compares the resolved kernel handle against the per-device
     * salted-template kernel slots. SETARG block below binds 3 extra args
     * (salt_buf, salt_off, salt_lens) under this flag — args 17/18/19 in
     * the kernel signature, gated by #ifdef GPU_TEMPLATE_HAS_SALT in
     * gpu_template.cl. Row 16.5's `is_salted_pack` is the OP-direct twin
     * derived earlier (drives host pack); this flag is the KERNEL-handle
     * twin (drives kernel-arg binding). Both signals point to the same
     * condition but at different code sites — intentional duplicate. */
    int kern_is_salted_template =
        (kern == d->kern_template_phase0_md5salt) ||
        (kern == d->kern_template_phase0_md5saltpass) ||
        (kern == d->kern_template_phase0_sha1saltpass) ||
        (kern == d->kern_template_phase0_sha256saltpass) ||
        (kern == d->kern_template_phase0_sha224saltpass) ||
        /* B6.4 MD5PASSSALT fan-out (2026-05-06): first APPEND-shape salted
         * variant. SETARG block below binds 3 extra salt args under this
         * flag. */
        (kern == d->kern_template_phase0_md5passsalt) ||
        /* B6.5 SHA1PASSSALT fan-out (2026-05-06): first SHA-family APPEND-
         * shape salted variant. SETARG block below binds 3 extra salt
         * args under this flag. */
        (kern == d->kern_template_phase0_sha1passsalt) ||
        /* B6.7 SHA256PASSSALT fan-out (2026-05-06): second SHA-family
         * APPEND-shape salted variant. SETARG block below binds 3 extra
         * salt args under this flag. */
        (kern == d->kern_template_phase0_sha256passsalt) ||
        /* B6.9 SHA512 fan-out (2026-05-06): SHA512SALTPASS — first
         * 64-bit-state salted variant. SETARG block below binds 3 extra
         * salt args under this flag. */
        (kern == d->kern_template_phase0_sha512saltpass) ||
        /* B6.10 SHA512PASSSALT fan-out (2026-05-06): SHA512PASSSALT —
         * second 64-bit-state salted variant; APPEND-shape sibling.
         * FINAL B6 ladder step. */
        (kern == d->kern_template_phase0_sha512passsalt) ||
        /* Family E HMAC-SHA384 carrier (2026-05-08): SHA384SALTPASS-shaped
         * template kernel; must bind salt args 17/18/19 like other salted
         * templates. */
        (kern == d->kern_template_phase0_sha384saltpass) ||
        /* Family G HMAC-RIPEMD-160 carrier (2026-05-08): RIPEMD160SALTPASS-
         * shaped template kernel; must bind salt args 17/18/19 like other
         * salted templates. Without this flag the kernel runs with empty
         * salt buffer → silent miscompute (wrong digests for ANY word). */
        (kern == d->kern_template_phase0_ripemd160saltpass) ||
        /* Family H HMAC-RIPEMD-320 carrier (2026-05-08): RIPEMD320SALTPASS-
         * shaped template kernel; must bind salt args 17/18/19 like other
         * salted templates. Without this flag the kernel runs with empty
         * salt buffer → silent miscompute (wrong digests for ANY word). */
        (kern == d->kern_template_phase0_ripemd320saltpass) ||
        /* Family I HMAC-BLAKE2S carrier (2026-05-08): hand-written Path A
         * salted-template kernel; must bind salt args 17/18/19 like other
         * salted templates. The kernel's HMAC body reads salt_buf via the
         * template_finalize HAS_SALT signature (salt_bytes/salt_len/algo_mode
         * trio) and consumes it as the BLAKE2S inner-block message. Without
         * this flag the kernel runs with empty salt buffer → silent
         * miscompute (wrong digests for ANY word). */
        (kern == d->kern_template_phase0_hmac_blake2s) ||
        /* Family J HMAC-STREEBOG-256 carrier (2026-05-08): hand-written
         * Path A salted-template kernel; must bind salt args 17/18/19 like
         * other salted templates. The kernel's HMAC body reads salt_buf via
         * the template_finalize HAS_SALT signature (salt_bytes/salt_len/-
         * algo_mode trio) and consumes it as the STREEBOG-256 inner-block
         * message. Without this flag the kernel runs with empty salt buffer
         * → silent miscompute (wrong digests for ANY word). */
        (kern == d->kern_template_phase0_hmac_streebog256) ||
        /* Family K HMAC-STREEBOG-512 carrier (2026-05-08): hand-written
         * Path A salted-template kernel; must bind salt args 17/18/19 like
         * other salted templates. The kernel's HMAC body reads salt_buf via
         * the template_finalize HAS_SALT signature (salt_bytes/salt_len/-
         * algo_mode trio) and consumes it as the STREEBOG-512 inner-block
         * message. Without this flag the kernel runs with empty salt buffer
         * - silent miscompute (wrong digests for ANY word). Final HMAC
         * family in the ladder. */
        (kern == d->kern_template_phase0_hmac_streebog512) ||
        /* PHPBB3 carrier (2026-05-08): hand-written Path A salted-
         * template kernel; must bind salt args 17/18/19 like other
         * salted templates. The kernel's template_finalize reads
         * salt_bytes[3] (cost char -> iter count) + salt_bytes[4..11]
         * (8-byte salt for step 1) via the HAS_SALT signature
         * (salt_bytes/salt_len/algo_mode trio). Without this flag the
         * kernel runs with empty salt buffer -> silent miscompute (zero
         * iter count + zero salt bytes -> wrong digests for ANY word).
         * Sibling site to the salted-kernel-safety allowlist above; per
         * feedback_architect_host_wiring_reflex.md sites 3+4 ALWAYS
         * appear together for salted templates. */
        (kern == d->kern_template_phase0_phpbb3) ||
        /* MD5CRYPT carrier (2026-05-08): hand-written Path A salted-
         * template kernel; must bind salt args 17/18/19 like other
         * salted templates. The kernel's template_finalize reads
         * salt_bytes[0..2] ("$1$" prefix) + salt_bytes[3..] (raw salt
         * up to 8 bytes, terminated by '$') via the HAS_SALT signature
         * (salt_bytes/salt_len/algo_mode trio). Without this flag the
         * kernel runs with empty salt buffer -> silent miscompute
         * (zero salt bytes -> wrong digests for ANY word). Sibling
         * site to the salted-kernel-safety allowlist above. */
        (kern == d->kern_template_phase0_md5crypt) ||
        /* SHA256CRYPT carrier (2026-05-08): hand-written Path A salted-
         * template kernel; must bind salt args 17/18/19 like other
         * salted templates. The kernel's template_finalize reads
         * salt_bytes[0..2] ("$5$" prefix) and optionally "rounds=N$"
         * decoding, then raw salt up to 16 bytes (terminated by '$' or
         * end) via the HAS_SALT signature (salt_bytes/salt_len/algo_-
         * mode trio). Without this flag the kernel runs with empty salt
         * buffer -> silent miscompute (zero salt bytes -> wrong digests
         * for ANY word). Sibling site to the salted-kernel-safety
         * allowlist above; per feedback_architect_host_wiring_reflex.md
         * sites 3+4 ALWAYS appear together for salted templates. Phase
         * 2 of the Unix-crypt ladder. */
        (kern == d->kern_template_phase0_sha256crypt) ||
        /* SHA512CRYPT carrier (2026-05-08): hand-written Path A salted-
         * template kernel; must bind salt args 17/18/19 like other
         * salted templates. The kernel's template_finalize reads
         * salt_bytes[0..2] ("$6$" prefix) and optionally "rounds=N$"
         * decoding, then raw salt up to 16 bytes (terminated by '$' or
         * end) via the HAS_SALT signature (salt_bytes/salt_len/algo_-
         * mode trio). Without this flag the kernel runs with empty salt
         * buffer -> silent miscompute (zero salt bytes -> wrong digests
         * for ANY word). Sibling site to the salted-kernel-safety
         * allowlist above; per feedback_architect_host_wiring_reflex.md
         * sites 3+4 ALWAYS appear together for salted templates. Phase
         * 3 of the Unix-crypt ladder. */
        (kern == d->kern_template_phase0_sha512crypt) ||
        /* DESCRYPT carrier (2026-05-08, Unix-crypt Phase 5): hand-written
         * Path A salted-template kernel; must bind salt args 17/18/19
         * like other salted templates. The kernel's template_finalize
         * reads salt_bytes[0..1] (2-char phpitoa64 salt) via the
         * HAS_SALT signature (salt_bytes/salt_len/algo_mode trio).
         * Without this flag the kernel runs with empty salt buffer ->
         * silent miscompute (zero salt -> saltbits=0 -> wrong DES output
         * for ANY word). Sibling site to the salted-kernel-safety
         * allowlist above; per feedback_architect_host_wiring_reflex.md
         * sites 3+4 ALWAYS appear together for salted templates. Phase
         * 5 of the Unix-crypt ladder (FINAL phase). */
        (kern == d->kern_template_phase0_descrypt) ||
        /* BCRYPT carrier (2026-05-08, Unix-crypt Phase 6): hand-written
         * Path A salted-template kernel; must bind salt args 17/18/19
         * like other salted templates. The kernel's template_finalize
         * reads salt_bytes[0..salt_len) (28- or 29-byte "$2[abkxy]$NN$
         * <base64>" prefix; cost + variant + raw-salt parsed inline)
         * via the HAS_SALT signature (salt_bytes/salt_len/algo_mode
         * trio). Without this flag the kernel runs with empty salt
         * buffer -> silent miscompute (no salt parse -> wrong bcrypt
         * output for ANY word). Sibling site to the salted-kernel-safety
         * allowlist above; per feedback_architect_host_wiring_reflex.md
         * sites 3+4 ALWAYS appear together for salted templates. Phase
         * 6 of the slab-retirement ladder (final major slab kernel). */
        (kern == d->kern_template_phase0_bcrypt) ||
        /* the generic hx walker: its kernel is per op, and a salted core is
         * compiled with GPU_TEMPLATE_HAS_SALT (codegen/hx_gen.c) */
        (gpu_hx_generic_channel(op) != 0);
    if (!d->b_template_mask_charsets) {
        /* B7.3+: sentinel widened to 16 rows (8 prepend + 8 append) ×
         * 256 bytes = 4096 bytes, matching the B7.5-capable layout. */
        uint8_t sentinel[16 * 256];
        memset(sentinel, 0, sizeof(sentinel));
        cl_int merr;
        d->b_template_mask_charsets = clCreateBuffer(d->ctx,
            CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            sizeof(sentinel), sentinel, &merr);
        if (merr != CL_SUCCESS || !d->b_template_mask_charsets) {
            GPU_FATAL("b_template_mask_charsets sentinel alloc err=%d "
                      "on dev %d", merr, dev_idx);
        }
    }
    if (!d->b_template_mask_sizes) {
        /* B7.3+: sentinel widened to 16 entries (8 prepend + 8 append). */
        uint32_t sentinel_sizes[16];
        for (int i = 0; i < 16; i++) sentinel_sizes[i] = 1u;
        cl_int merr;
        d->b_template_mask_sizes = clCreateBuffer(d->ctx,
            CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            sizeof(sentinel_sizes), sentinel_sizes, &merr);
        if (merr != CL_SUCCESS || !d->b_template_mask_sizes) {
            GPU_FATAL("b_template_mask_sizes sentinel alloc err=%d "
                      "on dev %d", merr, dev_idx);
        }
    }

    {
        /* Fail-fast SETARG: B1 (rev 1.79) coalesced 16 args -> 14 but the
         * bind block continued to ignore clSetKernelArg return codes. A
         * silent CL_INVALID_ARG_* during bind surfaces only later as
         * CL_INVALID_KERNEL_ARGS at clEnqueueNDRangeKernel, naming the
         * kernel but not the offending arg. Shooter's 12-GPU RTX 4090
         * Win+NVIDIA cold-JIT crash (2026-05-04) requires this to identify
         * which arg the driver rejects. Pure instrumentation -- no
         * behavioral change on the success path. See
         * mdx-team-state.md mdx-debug 2026-05-04 entry.
         *
         * B7.1/B7.2 (2026-05-05/06): template_phase0 takes mask_charsets
         * and mask_sizes at indices 14 and 15. */
#define SETARG(K, IDX, SZ, P) do {                                              \
    cl_int _e = clSetKernelArg((K), (IDX), (SZ), (P));                          \
    if (_e != CL_SUCCESS)                                                       \
        GPU_FATAL("clSetKernelArg(arg %d, kern md5_rules) on dev %d failed: %d",\
                  (int)(IDX), dev_idx, (int)_e);                                \
} while (0)
        int a = 0;
        SETARG(kern, a++, sizeof(cl_mem), &d->b_dispatch_payload); /* coalesced */
        SETARG(kern, a++, sizeof(cl_mem), &d->b_rule_program);     /* __constant */
        SETARG(kern, a++, sizeof(cl_mem), &d->b_rule_offset);
        SETARG(kern, a++, sizeof(cl_mem), &d->b_compact_fp);
        SETARG(kern, a++, sizeof(cl_mem), &d->b_compact_idx);
        SETARG(kern, a++, sizeof(cl_mem), &d->b_hash_data);
        SETARG(kern, a++, sizeof(cl_mem), &d->b_hash_data_off);
        SETARG(kern, a++, sizeof(cl_mem), &d->b_hash_data_len);
        SETARG(kern, a++, sizeof(cl_mem), &d->b_hits);
        SETARG(kern, a++, sizeof(cl_mem), &d->b_overflow_keys);
        SETARG(kern, a++, sizeof(cl_mem), &d->b_overflow_hashes);
        SETARG(kern, a++, sizeof(cl_mem), &d->b_overflow_offsets);
        SETARG(kern, a++, sizeof(cl_mem), &d->b_overflow_lengths);
        SETARG(kern, a++, sizeof(cl_mem), &d->b_hashes_shown);     /* on-GPU dedup */
        SETARG(kern, a++, sizeof(cl_mem), &d->b_template_mask_charsets); /* B7.1 */
        SETARG(kern, a++, sizeof(cl_mem), &d->b_template_mask_sizes);    /* B7.2 */
        if (bf_standalone) {
            /* Standalone BF driver: two extra args (16,17) -- the prefilter
             * bitmap + its mask. Never salted and never UTF-32 (the swap gates
             * on !gpu_u32_active()), so those arg blocks below do not apply. */
            SETARG(kern, a++, sizeof(cl_mem),  &d->b_bf_prefilter);
            SETARG(kern, a++, sizeof(cl_uint), &d->bf_pf_mask);
        }
        if (kern_is_salted_template) {
            /* B6 salt-axis (2026-05-06; §11 row 18): three appended args
             * for the salted template variants. The buffers are uploaded
             * by gpu_opencl_set_salts() at the gpujob_opencl.c:605 sync
             * point (widened in gpujob_opencl.c §11 row 20 to fire for
             * MASK + gpu_salt_judy(g->op) != NULL configurations). The
             * lengths buffer is ushort (uint16_t) per §13.3 — the slab
             * convention at gpu_md5salt.cl:3, host populated as uint16_t
             * at gpu_opencl.c:2580-2591. */
            SETARG(kern, a++, sizeof(cl_mem), &d->b_salt_data);  /* salt_buf  */
            SETARG(kern, a++, sizeof(cl_mem), &d->b_salt_off);   /* salt_off  */
            SETARG(kern, a++, sizeof(cl_mem), &d->b_salt_len);   /* salt_lens */
        }
        /* UTF-32 path on a TEMPLATE kernel: case_tab is declared LAST in
         * template_phase0's signature -- after the two mask args and after
         * the three salt args -- under #ifdef GPU_U32_WALKER_PRESENT.  So
         * this bind must come last too, and it must fire under exactly the
         * condition that put the walker in the source list, which is
         * gpu_u32_active() (see gpu_template_sources).  Binding it when the
         * walker is absent is CL_INVALID_ARG_INDEX; NOT binding it when the
         * walker is present leaves case_tab unbound and every case verb on
         * the UTF-32 arm reads from nowhere. */
        if (gpu_u32_active()) {
            SETARG(kern, a++, sizeof(cl_mem), &d->b_u32_case_tab);
        }
        /* A placeholder run: seg_ovf is the template's last argument
         * (GPU_TEMPLATE_HAS_SEGS), zeroed once and read after each dispatch. */
        if (gpu_seg_run) {
            if (!d->b_seg_ovf) {
                cl_uint zero = 0;
                cl_int serr;
                d->b_seg_ovf = clCreateBuffer(d->ctx,
                    CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                    sizeof(cl_uint), &zero, &serr);
                if (serr != CL_SUCCESS || !d->b_seg_ovf)
                    GPU_FATAL("placeholder overflow counter alloc err=%d on dev %d",
                              serr, dev_idx);
            }
            SETARG(kern, a++, sizeof(cl_mem), &d->b_seg_ovf);
        }
#undef SETARG
    }

    /* Per-arg diagnostic trace (env-gated, one-shot per device).
     *
     * MDXFIND_ARG_TRACE=1 prints driver-side state for each of the 14
     * kernel args at first dispatch. For each cl_mem we query
     * CL_MEM_SIZE and CL_MEM_FLAGS via clGetMemObjectInfo so the values
     * reflect what the OpenCL runtime actually sees -- not what the
     * host source thinks it allocated.
     *
     * Goal: when Shooter / Just / any Win+NVIDIA user hits the
     * CL_INVALID_KERNEL_ARGS class at clEnqueueNDRangeKernel, the
     * MDXFIND_ARG_TRACE=1 stderr names exactly which arg has what
     * size/flags. That dataset definitively answers the buffer-size
     * hypothesis without another round-trip.
     *
     * One-shot per device (static per-device flag), default off so
     * normal runs don't pay the 14 clGetMemObjectInfo calls. */
    {
        static int _arg_trace_cached = -1;
        if (_arg_trace_cached == -1) {
            const char *e = NULL /* was MDXFIND_ARG_TRACE */;
            _arg_trace_cached = (e && *e && *e != '0') ? 1 : 0;
        }
        if (_arg_trace_cached == 1) {
            static int _arg_trace_logged[MAX_GPU_DEVICES] = {0};
            if (dev_idx >= 0 && dev_idx < MAX_GPU_DEVICES
                && !_arg_trace_logged[dev_idx]) {
                _arg_trace_logged[dev_idx] = 1;
                /* Hardcoded names match the SETARG order above (14 args).
                 * Update both blocks together if the kernel signature
                 * changes. */
                static const char * const _arg_names[] = {
                    "payload",          /*  0 */
                    "rule_program",     /*  1 */
                    "rule_offset",      /*  2 */
                    "compact_fp",       /*  3 */
                    "compact_idx",      /*  4 */
                    "hash_data",        /*  5 */
                    "hash_data_off",    /*  6 */
                    "hash_data_len",    /*  7 */
                    "hits",             /*  8 */
                    "overflow_keys",    /*  9 */
                    "overflow_hashes",  /* 10 */
                    "overflow_offsets", /* 11 */
                    "overflow_lengths", /* 12 */
                    "hashes_shown",     /* 13 */
                };
                cl_mem _arg_bufs[14] = {
                    d->b_dispatch_payload,
                    d->b_rule_program,
                    d->b_rule_offset,
                    d->b_compact_fp,
                    d->b_compact_idx,
                    d->b_hash_data,
                    d->b_hash_data_off,
                    d->b_hash_data_len,
                    d->b_hits,
                    d->b_overflow_keys,
                    d->b_overflow_hashes,
                    d->b_overflow_offsets,
                    d->b_overflow_lengths,
                    d->b_hashes_shown,
                };
                for (int ai = 0; ai < 14; ai++) {
                    cl_mem buf = _arg_bufs[ai];
                    size_t buf_size = 0;
                    cl_mem_flags buf_flags = 0;
                    if (buf) {
                        clGetMemObjectInfo(buf, CL_MEM_SIZE,
                                           sizeof(buf_size), &buf_size, NULL);
                        clGetMemObjectInfo(buf, CL_MEM_FLAGS,
                                           sizeof(buf_flags), &buf_flags, NULL);
                    }
                    /* Stringify the salient flag bits. The driver may set
                     * other bits (alloc_host_ptr, copy_host_ptr, host_*);
                     * we surface the ones that affect kernel-arg validation. */
                    const char *rwstr =
                        (buf_flags & CL_MEM_READ_ONLY)  ? "READ_ONLY"  :
                        (buf_flags & CL_MEM_WRITE_ONLY) ? "WRITE_ONLY" :
                        (buf_flags & CL_MEM_READ_WRITE) ? "READ_WRITE" :
                                                          "(none)";
                    GPU_DEBUG_FPRINTF(stderr,
                        "[arg] dev=%d kern=md5_rules a=%d name=%s "
                        "buf_size=%zu flags=%s cl_mem=%p\n",
                        dev_idx, ai, _arg_names[ai],
                        buf_size, rwstr, (void *)buf);
                }
                fflush(stderr);
            }
        }
    }

    /* global_size = num_words * n_rules * mask_size, rounded up to
     * local_size. B7.1: mask_size > 1 only when the chokepoint admitted
     * a single-position append mask (n_prepend == 0, n_append == 1) —
     * see b71_mask_size derivation above. mask_size == 1 (no mask) keeps
     * the dispatch global_size identical to pre-B7. */
    size_t local = 64;
    /* BCRYPT carrier (2026-05-08, Unix-crypt Phase 6): the BCRYPT template
     * kernel pins WG=BCRYPT_WG_SIZE (8) at compile time via reqd_work_-
     * group_size attribute (gpu_template.cl rev 1.x §15.B mechanism (i)).
     * Override `local = 8` here so clEnqueueNDRangeKernel honors the
     * kernel's required WG size; otherwise the driver rejects with
     * CL_INVALID_WORK_GROUP_SIZE on Win NVIDIA NDRange validation
     * (architect §15 R-S2 + Win NVIDIA preflight per
     * feedback_win_nvidia_coverage_gap.md). The 32 KB __local sbox_pool
     * footprint per WG (8 lanes × 4 KB) fits Pascal 48 KB / RDNA 64 KB /
     * Mali-T860 32 KB exactly. */
    if (kern == d->kern_template_phase0_bcrypt) {
        local = 8;  /* must match BCRYPT_WG_SIZE in gpu_common.cl */
    } else {
        /* Experiment 2026-09-28 (env MDXFIND_TPL_LOCAL): the template
         * dispatch has always used a hardcoded work-group size of 64. The
         * md5salt kernel reports max_wg=256, so it has been running at a
         * quarter of its permitted group size, untuned.
         * Clamped to the kernel's own maximum so an over-large value cannot
         * fail the enqueue. */
        const char *e = getenv("MDXFIND_TPL_LOCAL");
        if (e && *e) {
            int v = atoi(e);
            if (v >= 1 && v <= 1024) {
                size_t kmax = 0;
                clGetKernelWorkGroupInfo(kern, d->dev, CL_KERNEL_WORK_GROUP_SIZE,
                                         sizeof(kmax), &kmax, NULL);
                if (kmax == 0 || (size_t)v <= kmax) local = (size_t)v;
            }
        }
    }
    /* BF chunk-as-job (2026-05-09 Tranche 3): when bf_num_masks > 0 the
     * kernel's mask axis is the chunk's per-word range (bf_num_masks),
     * NOT the full gpu_mask_total keyspace. Using b71_mask_size here would
     * over-launch by (gpu_mask_total / bf_num_masks)× and burn billions
     * of redundant work-items. The OCLParams.num_salts pack at line ~10420
     * already uses `bf_num_masks > 0u ? bf_num_masks : b71_mask_size` for
     * the kernel's mask_size; this enqueue must mirror that. */
    /* effective_mask_size, NOT a second copy of its defining expression.
     *
     * This line used to recompute `bf_num_masks > 0 ? bf_num_masks :
     * b71_mask_size` for itself, which was the same value -- until the -a dot
     * radix had to move onto effective_mask_size so it would survive the
     * bf_num_masks override (see the dot block above).  Then one copy carried
     * the radix and this one did not, so the NDRange lost its mask factor: the
     * grid became num_words x n_rules, every lane resolved to word 0, and a
     * batch recovered exactly its FIRST word.  Measured on fpga -- 10 of 10
     * known answers before, 5 after, one per width-keyed batch, with the DEVICE
     * reporting 5 hits so it was the grid and not the replay.
     *
     * Two copies of one expression, which is the failure gpu/CLAUDE.md already
     * records for the word-offset class tag. There is now one. */
    size_t kernel_mask_size = (size_t)effective_mask_size;
    size_t total = (size_t)num_words * (size_t)d->gpu_n_rules
                   * kernel_mask_size;
    /* The kernels bound themselves with a 32-bit
     * `total = n_words * n_rules * mask_size` while this computation is
     * 64-bit.  When the two disagree the kernel retires every lane above the
     * wrapped value, and because the host counters are 64-bit the run still
     * reports the full keyspace and exits clean -- the defect fixed in the -n
     * mask producer on 2026-09-23, which cost 22 of 23 matches on a
     * production sweep and read as an honest negative.  Any producer that
     * arrives here over-range has the same bug, so refuse rather than compute
     * a fraction of the work and call it a completed run. */
    if ((unsigned long long)total > 0xFFFFFFFFULL) {
        fprintf(stderr,
            "FATAL %s:%d: dispatch of %llu work-items (num_words=%llu "
            "n_rules=%llu mask_size=%llu) exceeds the 32-bit lane bound the "
            "kernel enforces; the producer must chunk this job.\n",
            __FILE__, __LINE__, (unsigned long long)total,
            (unsigned long long)num_words,
            (unsigned long long)d->gpu_n_rules,
            (unsigned long long)kernel_mask_size);
        exit(1);
    }
    size_t global = ((total + local - 1) / local) * local;

    /* B3 overflow loop (Memo B §2). On a non-overflow dispatch the loop
     * body runs exactly once.  When the device hit buffer fills, the kernel
     * sets overflow_first_set and every unstored hit clears its dedup bit;
     * the host appends the stored hits to d->h_hits (grown by
     * ocl_hits_reserve, no upper bound), resets hit_count and the flag, and
     * re-runs the SAME packed buffer, until a run completes without
     * overflow.  No hit is dropped. */
    uint32_t total_hits = 0;
    cl_event kern_event = NULL;
    int last_dispatch_kern_us_emitted = 0;
    /* Tracks re-runs across the FINAL salt_page only, for the INFO line
     * at the function tail; reset on each salt_page. */
    int reissue_count = 0;

    /* B6 salt-axis (2026-05-06; §13.4 row 27): outer salt-page loop.
     * For unsalted ops n_pages == 1 — loop runs exactly once, no per-
     * iteration param re-write (the original full coalesced write
     * supplied everything), backward-compat byte-exact with pre-B6.
     *
     * For salted ops the loop steps through salt pages, advancing
     * salt_start by salts_per_page each iteration, recomputing
     * num_salts (= mask_size * this_page_salts) for the final page
     * which may have fewer salts. d->h_hits accumulates across pages
     * with NO per-page reset — combined_ridx encodes the global salt
     * index so de-dup is structurally unnecessary. The reissue counter
     * (B3 inner loop) resets per page so the safety cap stays
     * meaningful per-page.
     *
     * The host buffer grows across pages as needed (ocl_hits_reserve). */

    /* Dynsize prototype (2026-05-09): wall-time measurement around the
     * salt-page outer loop. Used as the feedback signal in lieu of
     * kern_ns — captures cliffs, TDR, dispatch overhead. Only active
     * when MDXFIND_DYNSIZE=1 AND op is one of modes 0-3 AND the kernel
     * handle is kern_template_phase0_md5salt (defensive — op==MD5SALT
     * implies that kernel today, but the dual check guards against
     * future kernel-handle remap). MUST stay in sync with the salts_-
     * per_page derivation site's op-based gate. */
    /* 17x Pascal cold-start regression fix (2026-05-20 rev 1.180-1.181):
     * Originally this gate fired any time dynsize was enabled and SPP was
     * not pinned. Empirical: on Pascal GTX 1080 with default env (DYNSIZE
     * on, SPP unset) e31 throughput was 0.105 GH/s vs 1.82 GH/s with
     * MDXFIND_SPP=8192. GPU was 100 percent busy in both cases (busy=5.6s
     * idle=0.0s), ruling out dispatch overhead / TDR / queue starvation.
     * The mechanism: first-dispatch wall is JIT+upload-inflated (~6s) which
     * tripped hard_wall_halve (DYNSIZE_HARD_WALL_NS=2s), halving spp.
     * Subsequent dispatches with smaller spp have MORE pages, with EACH
     * page-dispatch contributing to total outer-loop wall — total wall
     * INCREASES with each halve, tripping hard_wall again. Death spiral
     * ends at DYNSIZE_SPP_MIN=64, persisted to cache via atexit, infecting
     * future sessions.
     *
     * Rev 1.180 (Component A) gated the WHOLE dynsize_target on
     * convergence_count > 0 — safe but disabled the servo on cold-start
     * (chicken-and-egg: convergence_count never increments without
     * dynsize_target firing, atexit cache-write also gates on same).
     *
     * Rev 1.181 refinement: restore servo activation by removing the
     * gate from dynsize_target. Instead, gate the specific halve branches:
     * (a) hard_wall_halve on convergence_count > 0 (first-dispatch wall
     *     is JIT-inflated; skip aggressive halve until a clean measurement
     *     is in hand), AND on halves_this_session < DYNSIZE_MAX_HALVES_-
     *     PER_SESSION=3 (death-spiral cap).
     * (b) cliff_halve already gated on convergence_count > CLIFF_GUARD=10;
     *     extend with the same halves_this_session cap.
     * Other servo branches (EMA seed, grow_spp, cautious shrink, plateau)
     * are safe on cold-start and fire normally. */
    int dynsize_target = dynsize_is_enabled() && !dynsize_spp_pinned() &&
                         (op == JOB_MD5SALT || op == JOB_MD5UCSALT ||
                          op == JOB_MD5revMD5SALT || op == JOB_MD5sub8_24SALT ||
                          op == JOB_MD5MD5SALT || op == JOB_MD5_MD5SALTMD5PASS) &&
                         (kern == d->kern_template_phase0_md5salt);
    struct timespec t_dispatch_start = {0}, t_dispatch_end = {0};
    if (dynsize_target) {
        clock_gettime(CLOCK_MONOTONIC, &t_dispatch_start);
    }
    for (uint32_t salt_page = 0; salt_page < n_pages; salt_page++) {
        /* Per-page params + state setup. For salt_page == 0 in the
         * unsalted path the initial full coalesced write at line
         * ~6984 already loaded everything; skip the redundant first-
         * 132-bytes re-write (preserves backward-compat byte-exact /
         * MDXFIND_PIPE_TRACE n_writes count). For salt_page > 0 OR
         * is_salted_pack, we re-write the params + hit_count slice
         * before the inner loop. */
        if (is_salted_pack) {
            uint32_t this_page_start = salt_page * salts_per_page;
            uint32_t remaining       = (this_page_start < total_salts)
                                       ? (total_salts - this_page_start)
                                       : 0u;
            uint32_t this_page_salts = (remaining < salts_per_page)
                                       ? remaining : salts_per_page;
            if (this_page_salts == 0u) break;  /* defensive: total_salts==0 */
            OCLParams *pparams = (OCLParams *)d->h_dispatch_payload;
            pparams->salt_start         = this_page_start;
            pparams->num_salts_per_page = (uint64_t)this_page_salts;
            /* Phase 2 BF chunk-as-job (2026-05-10): per-page rewrite must
             * mirror the initial pack at line ~10410; use effective_mask_size
             * so salted BF chunks pack the chunk's per-word range, not the
             * full keyspace. */
            pparams->num_salts          = effective_mask_size * this_page_salts;
            pparams->input_cursor_start  = 0;
            pparams->rule_cursor_start   = 0;
            /* inner_iter (BF Phase 1.8): salted re-write preserves the value
             * the initial pack set (servo forces 1 on salted; safe to leave). */
            pparams->overflow_first_set  = 0;
            pparams->overflow_first_word = 0xFFFFFFFFu;
            uint32_t *phit = (uint32_t *)((unsigned char *)d->h_dispatch_payload + 128);
            *phit = 0;
            cl_int werr = clEnqueueWriteBuffer(d->queue, d->b_dispatch_payload,
                CL_TRUE, 0, 132, d->h_dispatch_payload, 0, NULL, NULL);
            if (werr != CL_SUCCESS) {
                GPU_FATAL("md5_rules salt-page param write err=%d on dev %d "
                          "(salt_page=%u)", werr, dev_idx, salt_page);
            }
            /* Recompute global dispatch size for this page. The mask_size
             * + n_words + n_rules axes don't change, but the salt axis
             * shrinks on the final page if total_salts isn't an exact
             * multiple of salts_per_page.
             *
             * 2026-05-09 lane-batch experiment: when the kernel is the
             * md5salt-template (compiled with GPU_TEMPLATE_HAS_PRE_SALT),
             * the salt axis is replaced by a chunks-per-page axis of
             * size ceil(this_page_salts / SALT_BATCH). The kernel reads
             * the same SALT_BATCH macro at compile time and bounds its
             * inner loop accordingly. MDXFIND_SALT_BATCH must agree
             * with the value baked into the kernel JIT. */
            {
                size_t local2 = local;
                size_t salt_axis = (size_t)this_page_salts;
#if DESCRYPT_PHASE0A_LEVEL >= 3
                /* DESCRYPT Phase 0a increment 3: the DESCRYPT program is
                 * also built with GPU_TEMPLATE_HAS_PRE_SALT, so its salt
                 * axis is a salt_chunk axis of DESCRYPT_SALT_BATCH salts.
                 * Without this arm the host would launch this_page_salts
                 * work-items while the kernel's own `total` covers only
                 * ceil(this_page_salts / SALT_BATCH) of them -- the surplus
                 * lanes bound-check out and the dispatch does SALT_BATCH x
                 * the work for the same result. */
                if (kern == d->kern_template_phase0_descrypt) {
                    salt_axis = ((size_t)this_page_salts
                                 + (size_t)DESCRYPT_SALT_BATCH - 1)
                              / (size_t)DESCRYPT_SALT_BATCH;
                    if (salt_axis == 0) salt_axis = 1;
                } else
#endif
                if (kern == d->kern_template_phase0_md5salt) {
                    /* Host/kernel SALT_BATCH agreement: draw from the same
                     * source of truth that the kernel's -DSALT_BATCH=N was
                     * built with at compile time. dynsize_compile_time_N()
                     * encapsulates the cache/env/default precedence. The
                     * prior hardcoded `sb=16` + separate env-var check
                     * drifted out of agreement with the kernel's baked-in
                     * N whenever cache loaded a non-default current_N (and
                     * silently after 2026-05-11 fix that seeds cold-start
                     * N=64). Mismatch caused (kernel_N / host_sb)× NDRange
                     * over-dispatch — lanes bound-check out of the inner
                     * salt loop without hashing, wasting GPU cycles. e.g.
                     * host_sb=16 + kernel_N=64 → 4× over-dispatch → ~4×
                     * effective rate loss on fpga 1080 (820 MH/s vs the
                     * 2.03 GH/s seen with explicit env var override). */
                    int sb = (int)dynsize_compile_time_N(d, dev_idx);
                    salt_axis = ((size_t)this_page_salts + (size_t)sb - 1)
                              / (size_t)sb;
                    if (salt_axis == 0) salt_axis = 1;
                }
                /* Phase 2 BF chunk-as-job (2026-05-10): salted-page global
                 * recompute must use effective_mask_size for BF chunks (the
                 * kernel iterates bf_num_masks per word, not the full
                 * gpu_mask_total keyspace). Pre-Phase-2 b71_mask_size here
                 * was correct for non-BF salted dispatches; effective_-
                 * mask_size collapses to b71_mask_size when bf_num_masks==0
                 * so non-BF behavior is bit-identical. */
                size_t total2 = (size_t)num_words * (size_t)d->gpu_n_rules
                              * (size_t)effective_mask_size
                              * salt_axis;
                global = ((total2 + local2 - 1) / local2) * local2;
            }
        }

        /* Reset the per-page re-run counter (reported at function tail). */
        reissue_count = 0;

    for (;;) {
        if (kern_event) {
            clReleaseEvent(kern_event);
            kern_event = NULL;
        }

        /* No wait_list: the dispatch_payload write above (or the params
         * re-write at the end of the previous loop iteration) was
         * synchronous (CL_TRUE) per 1.91 hashcat-pattern conversion --
         * the host already blocked until the write completed. */
        err = clEnqueueNDRangeKernel(d->queue, kern, 1, NULL, &global, &local,
                                     0, NULL, &kern_event);
        if (err != CL_SUCCESS) {
            /* Fail-fast: a failed kernel enqueue leaves the write events
             * in an inconsistent state. mmt run #77 silent-failure pattern. */
            GPU_FATAL("md5_rules dispatch error %d on dev %d "
                      "(global=%zu, n_words=%u, n_rules=%d, reissue=%d)",
                      err, dev_idx, global, num_words, d->gpu_n_rules,
                      reissue_count);
        }

        /* Read overflow status + hit_count in one batch.
         * Layout (matches OCLParams + payload):
         *   offset 100: overflow_first_set  (uint32)
         *   offset 104: overflow_first_word (uint32, lane gid CAS-min)
         *   offset 108: num_rules           (uint32, A1/A3 rule count;
         *                                    sub-phase 1a.2 rename, was
         *                                    overflow_first_rule)
         *   offset 128: hit_count           (uint32)
         * One read of 12 bytes from offset 100 + one read of 4 bytes from
         * offset 128 is two clEnqueueReadBuffer calls; the alternative is
         * one larger read (e.g., 32 bytes from 100..131 covering the gap)
         * which is wasteful but a single driver call. We pick two reads
         * (12 B and 4 B) with the second one piggybacking on the same
         * kernel event for sync. */
        uint32_t ovr_state[3] = { 0, 0, 0 };
        uint32_t raw_nhits = 0;
        {
            /* Both reads wait on kern_event (out-of-order queue safety,
             * mirrors the pre-B3 hit-count read pattern). The first read
             * is CL_TRUE so the host blocks until it completes; the
             * second read uses NULL wait_list because at that point the
             * kernel has already drained (the first read consumed the
             * sync). */
            cl_int rerr = clEnqueueReadBuffer(d->queue, d->b_dispatch_payload,
                CL_TRUE, 100, sizeof(ovr_state), ovr_state,
                1, &kern_event, NULL);
            if (rerr != CL_SUCCESS)
                GPU_FATAL("md5_rules ovr-state read err=%d on dev %d "
                          "(reissue=%d)", rerr, dev_idx, reissue_count);
        }
        {
            cl_int rerr = clEnqueueReadBuffer(d->queue, d->b_dispatch_payload,
                CL_TRUE, 128, sizeof(raw_nhits), &raw_nhits,
                0, NULL, NULL);
            if (rerr != CL_SUCCESS)
                GPU_FATAL("md5_rules hit-count read err=%d on dev %d "
                          "(reissue=%d)", rerr, dev_idx, reissue_count);
        }
        if (gpu_seg_run) {
            cl_uint ovf = 0;
            cl_int rerr = clEnqueueReadBuffer(d->queue, d->b_seg_ovf, CL_TRUE,
                0, sizeof(ovf), &ovf, 0, NULL, NULL);
            if (rerr != CL_SUCCESS)
                GPU_FATAL("placeholder overflow counter read err=%d on dev %d",
                          rerr, dev_idx);
            gpu_seg_ovf_check(ovf, dev_idx, "OpenCL", __FILE__, __LINE__);
        }

        /* Cap raw_nhits at the per-dispatch GPU buffer cap. The kernel's
         * EMIT_HIT_4_OR_OVERFLOW macro short-circuits writes once a slot
         * exceeds max_hits (the lane CAS-mins overflow_gid instead), but
         * atomic_add still increments hit_count regardless -- so
         * raw_nhits can exceed b3_max_hits_cap. Cap to the readable range. */
        uint32_t emitted = (raw_nhits > b3_max_hits_cap)
                           ? b3_max_hits_cap : raw_nhits;

        /* A count past the device buffer with no overflow flag is a kernel
         * that dropped hits without saying so: nothing can re-run them. */
        if (raw_nhits > b3_max_hits_cap && ovr_state[0] == 0)
            GPU_FATAL("md5_rules kernel counted %u hits for a %u-hit buffer "
                      "without signalling overflow on dev %d (op=%d); %u lost",
                      raw_nhits, b3_max_hits_cap, dev_idx, op,
                      raw_nhits - b3_max_hits_cap);

        /* Append this dispatch's hits to d->h_hits[total_hits..]; the host
         * buffer grows to take them all (was capped at GPU_PACKED_MAX_HITS
         * for the whole call, the rest dropped). */
        if (emitted > 0) {
            uint32_t to_read = emitted;
            if ((uint64_t)total_hits + to_read > 0x7FFFFFFFull)
                GPU_FATAL("md5_rules hit total exceeds the int return on dev %d "
                          "(op=%d)", dev_idx, op);
            ocl_hits_reserve(d, dev_idx, (size_t)total_hits + to_read);
            {
                /* Use kern_event as wait_list (out-of-order safety, see
                 * pre-B3 comment about mmt -i 1 cracks loss). */
                cl_int rerr = clEnqueueReadBuffer(d->queue, d->b_hits, CL_TRUE,
                    0, (size_t)to_read * GPU_HIT_STRIDE * sizeof(uint32_t),
                    &d->h_hits[(size_t)total_hits * GPU_HIT_STRIDE],
                    kern_event ? 1 : 0, kern_event ? &kern_event : NULL, NULL);
                if (rerr != CL_SUCCESS)
                    GPU_FATAL("md5_rules hits readback err=%d on dev %d "
                              "(emitted=%u reissue=%d)",
                              rerr, dev_idx, emitted, reissue_count);
                /* B6 salt-axis (2026-05-06): post-process slot[1] to convert
                 * page-local combined_ridx into a UNIFIED-across-pages
                 * format that host hit-replay (gpujob_opencl.c) can decode
                 * without needing per-hit page metadata.
                 *
                 * Kernel emits: combined_ridx = X * nspp + salt_local
                 *   where X = rule_idx*mask_size + mask_idx,
                 *         nspp = params.num_salts_per_page (this page),
                 *         salt_local = lane's local salt index in [0, nspp).
                 *
                 * Host hit-replay needs: combined_ridx_global =
                 *                        X * total_salts + salt_idx_global
                 *   where total_salts = d->salts_count (full snapshot),
                 *         salt_idx_global = salt_start + salt_local.
                 *
                 * Decompose-and-rebuild: divmod by nspp to recover X and
                 * salt_local; then add salt_start; then recompose using
                 * total_salts as the divisor. Cheap loop, runs only when
                 * is_salted_pack. Unsalted dispatches skip this entirely. */
                if (is_salted_pack) {
                    OCLParams *pparams = (OCLParams *)d->h_dispatch_payload;
                    uint32_t nspp = (uint32_t)pparams->num_salts_per_page;
                    uint32_t salt_start_now = pparams->salt_start;
                    if (nspp == 0u) nspp = 1u;
                    /* The salt goes OUT of band (gpujob.h): X * salts_count
                     * wrapped uint32 above 32768 salts under a 131072 BF
                     * mask.  X alone fits, because the kernel's X * nspp did. */
                    if (!gpu_dispatch_hit_salt[dev_idx])
                        gpu_dispatch_hit_salt[dev_idx] = (uint32_t *)malloc_lock(
                            d->h_hits_cap * sizeof(uint32_t), "hit_salt");
                    uint32_t *hsalt = gpu_dispatch_hit_salt[dev_idx];
                    for (uint32_t hi = 0; hi < to_read; hi++) {
                        uint32_t *entry = &d->h_hits[
                            (size_t)(total_hits + hi) * GPU_HIT_STRIDE];
                        uint32_t cri = entry[1];
                        entry[1] = cri / nspp;
                        hsalt[total_hits + hi] = salt_start_now + cri % nspp;
                    }
                }
                total_hits += to_read;
                if (is_salted_pack) gpu_dispatch_hit_salt_n[dev_idx] = total_hits;
            }
        }

        /* Kernel profiling: only emit on the FIRST dispatch (re-issues
         * are diagnostic and would clutter the trace). Existing test
         * expectations are one [kern] line per logical dispatch. */
        if (!last_dispatch_kern_us_emitted &&
            kern_event && p_clGetEventProfilingInfo) {
            const char *_e = NULL /* was MDXFIND_KERNEL_TRACE */;
            if (_e && *_e && *_e != '0') {
                cl_ulong t_queued = 0, t_submit = 0, t_start = 0, t_end = 0;
                cl_int _pe1 = clGetEventProfilingInfo(kern_event,
                    CL_PROFILING_COMMAND_QUEUED, sizeof(t_queued), &t_queued, NULL);
                cl_int _pe2 = clGetEventProfilingInfo(kern_event,
                    CL_PROFILING_COMMAND_SUBMIT, sizeof(t_submit), &t_submit, NULL);
                cl_int _pe3 = clGetEventProfilingInfo(kern_event,
                    CL_PROFILING_COMMAND_START, sizeof(t_start), &t_start, NULL);
                cl_int _pe4 = clGetEventProfilingInfo(kern_event,
                    CL_PROFILING_COMMAND_END, sizeof(t_end), &t_end, NULL);
                if (_pe1 == CL_SUCCESS && _pe2 == CL_SUCCESS &&
                    _pe3 == CL_SUCCESS && _pe4 == CL_SUCCESS) {
                    unsigned long long kern_ns   = (unsigned long long)(t_end    - t_start);
                    unsigned long long submit_ns = (unsigned long long)(t_start  - t_submit);
                    unsigned long long queued_ns = (unsigned long long)(t_submit - t_queued);
                    GPU_DEBUG_FPRINTF(stderr,
                        "[kern] dev=%d path=rules words=%u rules=%d hits=%u "
                        "queued_ns=%llu submit_ns=%llu kern_ns=%llu kern_us=%llu\n",
                        dev_idx, num_words, d->gpu_n_rules, raw_nhits,
                        queued_ns, submit_ns, kern_ns, kern_ns / 1000ULL);
                    fflush(stderr);
                }
            }
            last_dispatch_kern_us_emitted = 1;
        }

        /* Overflow check: if no lane signaled overflow_first_set, this
         * dispatch consumed all remaining lanes -- we're done. */
        if (ovr_state[0] == 0) break;

        /* Overflow: the device hit buffer filled.  Every hit the kernel could
         * not store cleared its dedup bit (EMIT_HIT_*_DEDUP_OR_OVERFLOW) and
         * the stored ones keep theirs, so running the SAME dispatch again
         * delivers exactly the remainder; each re-run stores up to
         * b3_max_hits_cap new hits, so the loop ends.  The cursor is NOT
         * advanced: the (rule, word) cursor this used to derive from the
         * first overflowing gid ignored the mask and salt axes of the gid,
         * so it skipped lanes whose hits had not been stored. */
        ++reissue_count;
        if (emitted == 0)
            GPU_FATAL("md5_rules overflow with no hit stored on dev %d "
                      "(op=%d raw=%u re-run=%d): cannot make progress",
                      dev_idx, op, raw_nhits, reissue_count);
        {
            OCLParams *pparams = (OCLParams *)d->h_dispatch_payload;
            pparams->overflow_first_set  = 0;
            pparams->overflow_first_word = 0xFFFFFFFFu;
            uint32_t *phit = (uint32_t *)((unsigned char *)d->h_dispatch_payload + 128);
            *phit = 0;
        }
        cl_int werr = clEnqueueWriteBuffer(d->queue, d->b_dispatch_payload,
            CL_TRUE, 0, 132, d->h_dispatch_payload, 0, NULL, NULL);
        if (werr != CL_SUCCESS) {
            GPU_FATAL("md5_rules overflow re-run write err=%d on dev %d "
                      "(reissue=%d)", werr, dev_idx, reissue_count);
        }
    } /* end inner B3 cursor-restart loop */
    } /* end outer salt-page loop (B6 §13.4 row 27) */

    /* Dynsize prototype (2026-05-09): post-dispatch feedback update.
     * Runs ONCE per gpu_opencl_dispatch_md5_rules call when:
     *   - MDXFIND_DYNSIZE=1
     *   - MDXFIND_SPP NOT set (user hasn't pinned)
     *   - Kernel == kern_template_phase0_md5salt (algo_modes 0-3 only)
     * Algorithm follows project_dynamic_spp_sizing_design.md §5:
     *   EMA-smoothed observed_mhz; hard-wall halve; cliff-detection halve;
     *   geometric grow on positive slope; geometric shrink on negative;
     *   plateau decay; salt-retirement guard.
     * N exploration (§5.3) is DEFERRED for the prototype. */
    if (dynsize_target) {
        clock_gettime(CLOCK_MONOTONIC, &t_dispatch_end);
        uint64_t wall_ns =
            (uint64_t)(t_dispatch_end.tv_sec  - t_dispatch_start.tv_sec)  * 1000000000ULL +
            (uint64_t)(t_dispatch_end.tv_nsec - t_dispatch_start.tv_nsec);
        if (wall_ns < 1) wall_ns = 1; /* paranoia */

        /* Per-PAGE wall (2026-10-14).  wall_ns spans the WHOLE salt_page
         * loop, but salts_per_page only decides how the dispatch's fixed
         * total work (num_words x total_salts) is CHUNKED -- n_pages is
         * ceil(total_salts / salts_per_page), so shrinking spp does not
         * shrink wall_ns, it ENLARGES it by adding kernel launches.  The
         * 500 ms / 2 s thresholds below describe one launch, so comparing
         * them against the whole-loop wall inverted the control loop: a
         * dispatch over the 2 s ceiling halved spp, which raised the wall,
         * which halved again -- the death spiral that pinned fpga.local and
         * mmt at DYNSIZE_SPP_MIN.  The per-page wall IS proportional to spp,
         * so the actuator now moves the quantity it is judged on.
         * observed_mhz keeps using the TOTAL wall: `pairs` counts all pages,
         * so that ratio is already the correct throughput. */
        uint64_t wall_ns_page = wall_ns / (n_pages ? (uint64_t)n_pages : 1ULL);
        if (wall_ns_page < 1) wall_ns_page = 1;

        struct dynsize_entry *e = dynsize_entry_for(d, op);

        /* "pairs" = candidates explored on the GPU this call.
         * Phase 2 BF chunk-as-job (2026-05-10): use effective_mask_size
         * for BF chunks (= bf_num_masks per word). For non-BF dispatches
         * effective_mask_size == b71_mask_size, so pre-Phase-2 dynsize
         * feedback is unchanged. Without this substitution dynsize would
         * over-count BF dispatches by gpu_mask_total/bf_num_masks, biasing
         * the EMA upward on BF runs (and mistune subsequent dispatches). */
        uint64_t pairs = (uint64_t)num_words *
                         (uint64_t)d->gpu_n_rules *
                         (uint64_t)effective_mask_size *
                         (uint64_t)salts_per_page *
                         (uint64_t)n_pages;
        double observed_mhz = (double)pairs / (double)wall_ns * 1000.0;

        /* Salt-retirement guard (§5.4): if nsalts active dropped >20%
         * from the last call AND throughput dropped <20%, treat as
         * workload shift, NOT regression. Hold (N, spp); skip adjust. */
        uint64_t cur_nsalts = (uint64_t)total_salts;
        int salt_retiring = 0;
        if (e->prev_nsalts_active > 0 && cur_nsalts > 0) {
            double salt_drop = 1.0 - ((double)cur_nsalts / (double)e->prev_nsalts_active);
            if (salt_drop > DYNSIZE_SALT_RETIRE_DROP) {
                /* Significant salt drop. Hold pattern. */
                salt_retiring = 1;
            }
        }
        e->prev_nsalts_active = cur_nsalts;

        /* EMA update (§5.1): alpha scales with loop_weight */
        double alpha = e->loop_weight * 0.5;
        if (alpha < DYNSIZE_EMA_ALPHA_MIN) alpha = DYNSIZE_EMA_ALPHA_MIN;
        if (alpha > DYNSIZE_EMA_ALPHA_MAX) alpha = DYNSIZE_EMA_ALPHA_MAX;
        if (e->ema_mhz <= 0.0) {
            e->ema_mhz = observed_mhz;
        } else {
            e->ema_mhz = alpha * observed_mhz + (1.0 - alpha) * e->ema_mhz;
        }

        const char *action = "hold";
        if (salt_retiring) {
            action = "salt_retire_hold";
        } else if (wall_ns_page > DYNSIZE_HARD_WALL_NS &&
                   e->current_spp > DYNSIZE_SPP_MIN &&
                   e->convergence_count > 0 &&
                   e->halves_this_session < DYNSIZE_MAX_HALVES_PER_SESSION) {
            /* Hard wall trip: halve spp, lock cap, re-elevate gain.
             * Rev 1.181: gated on convergence_count > 0 — first dispatch's
             * wall includes JIT compile + salt upload (~6s on Pascal cold
             * start), which would otherwise trip this branch immediately.
             * Also gated on halves_this_session cap — prevents death-
             * spiral (halve -> more pages -> longer total wall -> halve
             * again -> ...) that previously drove spp to MIN=64 and
             * persisted the corrupted state to cache. */
            uint32_t new_spp = e->current_spp / 2;
            if (new_spp < DYNSIZE_SPP_MIN) new_spp = DYNSIZE_SPP_MIN;
            e->spp_cap_observed = new_spp; /* lock cap */
            e->current_spp = new_spp;
            e->loop_weight = e->loop_weight * 1.5;
            if (e->loop_weight > 1.0) e->loop_weight = 1.0;
            e->plateau_streak = 0;
            e->halves_this_session++;  /* rev 1.181 */
            action = "hard_wall_halve";
        } else if (e->convergence_count > DYNSIZE_CLIFF_GUARD_COUNT &&
                   observed_mhz < e->ema_mhz * DYNSIZE_CLIFF_RATIO &&
                   e->current_spp > DYNSIZE_SPP_MIN &&
                   e->halves_this_session < DYNSIZE_MAX_HALVES_PER_SESSION) {
            /* Cliff detected: halve, lock cap. Gated on current_spp >
             * MIN — at the floor, halving is a no-op and would just
             * keep ramping loop_weight without changing state.
             * Rev 1.181: also gated on halves_this_session cap (shared
             * with hard_wall_halve) — same death-spiral protection. */
            uint32_t new_spp = e->current_spp / 2;
            if (new_spp < DYNSIZE_SPP_MIN) new_spp = DYNSIZE_SPP_MIN;
            e->spp_cap_observed = e->current_spp; /* the value JUST before cliff */
            e->current_spp = new_spp;
            e->loop_weight = e->loop_weight * 1.5;
            if (e->loop_weight > 1.0) e->loop_weight = 1.0;
            e->plateau_streak = 0;
            e->halves_this_session++;  /* rev 1.181 */
            action = "cliff_halve";
        } else {
            /* Standard slope-based adjust. Lessons from fpga 100K smoke
             * 2026-05-09 (death-spiral fix):
             *   - Comparing instantaneous obs_mhz to ema and shrinking
             *     on small negative diffs creates a death spiral — each
             *     shrink hurts throughput (smaller batch -> more dispatch
             *     overhead -> lower MH/s -> shrinks again).
             *   - Shrink path must be gated by wall_ns being TOO LONG,
             *     not just observed_mhz dipping. The hard-wall and cliff
             *     branches above already cover the "wall too long" case.
             *   - In the steady-state range (target_wall < wall_ns <
             *     hard_wall, no cliff), the only adjustment is GROW or
             *     PLATEAU. Shrink without wall pressure is ill-conditioned.
             *   - We still grow on positive slope (room to scale up). */
            double diff = observed_mhz - e->ema_mhz;
            double thresh = DYNSIZE_PLATEAU_RATIO * e->ema_mhz;
            int wall_under_target = (wall_ns_page < DYNSIZE_TARGET_WALL_NS);
            int wall_in_band      = (wall_ns_page >= DYNSIZE_TARGET_WALL_NS &&
                                     wall_ns_page < DYNSIZE_HARD_WALL_NS);

            if (diff > thresh && e->current_spp < e->spp_cap_observed &&
                wall_under_target) {
                /* Positive slope AND wall has headroom -> grow. */
                uint32_t new_spp = (uint32_t)((double)e->current_spp *
                                              DYNSIZE_SPP_GROW_FACTOR);
                if (new_spp > e->spp_cap_observed) new_spp = e->spp_cap_observed;
                if (new_spp > DYNSIZE_SPP_MAX) new_spp = DYNSIZE_SPP_MAX;
                if (new_spp != e->current_spp) {
                    e->current_spp = new_spp;
                    e->plateau_streak = 0;
                    action = "grow_spp";
                } else {
                    e->plateau_streak++;
                    action = "at_cap";
                }
            } else if (wall_in_band && diff < -thresh * 5.0) {
                /* In-band wall AND large negative diff (>5%): cautious
                 * shrink. The 5x widening (vs the 1% grow threshold)
                 * resists noise-driven shrink without ignoring genuine
                 * regressions. The hard-wall and cliff branches catch
                 * worse trips. */
                uint32_t new_spp = (uint32_t)((double)e->current_spp /
                                              DYNSIZE_SPP_SHRINK_FACTOR);
                if (new_spp < DYNSIZE_SPP_MIN) new_spp = DYNSIZE_SPP_MIN;
                if (new_spp != e->current_spp) {
                    e->current_spp = new_spp;
                    e->plateau_streak = 0;
                    action = "shrink_spp";
                } else {
                    e->plateau_streak++;
                    action = "at_floor";
                }
            } else {
                /* Plateau / wall-under-target with small slope. Count
                 * streak; decay weight when settled. */
                e->plateau_streak++;
                if (e->plateau_streak > DYNSIZE_PLATEAU_SETTLE) {
                    /* Upward probe (2026-10-14).  The grow branch above fires
                     * only on a POSITIVE slope, and a positive slope is what
                     * growing produces -- so without this, any operating
                     * point whose throughput is merely steady is a stable
                     * fixed point and the servo has no way to explore.  That
                     * is how spp=64 survived: the EMA agreed with the
                     * measurement, diff was ~0, and "settled" was reported
                     * for a configuration running an order of magnitude below
                     * the device.  A settled plateau with wall headroom is
                     * exactly when probing costs least, and the cliff and
                     * cautious-shrink branches already undo a bad probe. */
                    if (wall_under_target && e->current_spp < e->spp_cap_observed) {
                        uint32_t new_spp = (uint32_t)((double)e->current_spp *
                                                      DYNSIZE_SPP_GROW_FACTOR);
                        if (new_spp > e->spp_cap_observed) new_spp = e->spp_cap_observed;
                        if (new_spp > DYNSIZE_SPP_MAX)     new_spp = DYNSIZE_SPP_MAX;
                        if (new_spp != e->current_spp) {
                            e->current_spp = new_spp;
                            e->plateau_streak = 0;
                            action = "plateau_probe_up";
                        } else {
                            action = "at_cap";
                        }
                    } else {
                        e->loop_weight = e->loop_weight * 0.95;
                        if (e->loop_weight < DYNSIZE_LOOP_WEIGHT_FLOOR)
                            e->loop_weight = DYNSIZE_LOOP_WEIGHT_FLOOR;
                        action = "plateau_decay";
                    }
                } else {
                    action = "plateau";
                }
            }
        }

        /* Per-dispatch weight decay regardless of branch */
        e->loop_weight = e->loop_weight * DYNSIZE_LOOP_WEIGHT_DECAY;
        if (e->loop_weight < DYNSIZE_LOOP_WEIGHT_FLOOR)
            e->loop_weight = DYNSIZE_LOOP_WEIGHT_FLOOR;

        e->convergence_count++;

        if (dynsize_verbose()) {
            GPU_DEBUG_FPRINTF(stderr,
                "[dynsize] dev=%d kern=md5salt N=%u spp=%u spp_cap=%u "
                "obs_mhz=%.1f ema=%.1f weight=%.3f conv=%u "
                "plateau=%u wall_ms=%llu wall_pg_ms=%llu pages=%u "
                "pairs=%llu action=%s\n",
                dev_idx, e->current_N, e->current_spp, e->spp_cap_observed,
                observed_mhz, e->ema_mhz, e->loop_weight,
                e->convergence_count, e->plateau_streak,
                (unsigned long long)(wall_ns / 1000000ULL),
                (unsigned long long)(wall_ns_page / 1000000ULL),
                n_pages,
                (unsigned long long)pairs, action);
        }
    }

    /* Cleanup + tail diagnostics (mirror the pre-B3 path). */
    if (kern_event) {
        clReleaseEvent(kern_event);
        kern_event = NULL;
    }

    *nhits_out = total_hits;

    /* Overflow note: the device hit buffer filled and the kernel was
     * re-run for the rest (rate-limited; total_hits covers every re-run). */
    {
        static __thread uint32_t _ovr_seen = 0;
        if (reissue_count > 0) {
            if ((_ovr_seen++ & 0x3F) == 0) {
                fprintf(stderr,
                    "INFO: rules-engine hit buffer full dev=%d: "
                    "%d re-run(s), %u total hits collected [overflow "
                    "#%u]\n",
                    dev_idx, reissue_count, total_hits, _ovr_seen);
            }
        }
    }

    return (total_hits > 0) ? d->h_hits : NULL;
}

/* BF Phase 3b Tranche B (2026-05-10): gpu_opencl_dispatch_batch retired.
 * Sole caller (slab arm in gpu/gpujob_opencl.c) and sole producer of slab
 * format slots (gpu_try_pack in mdxfind.c) both deleted in this same
 * commit. The slab-dispatch path is structurally gone; all GPU traffic
 * now flows through gpu_opencl_dispatch_md5_rules via the rules-engine
 * chokepoint pack. The B7.9 (2026-05-07) defensive-abort at gpu/gpujob_-
 * opencl.c:2423 already proved no packed=1/rules_engine=0 slots reach
 * the worker; Tranche A 2026-05-10 then proved zero gpu_try_pack callers
 * remain; Tranche B retires the function body. probe_max_dispatch (at
 * gpu_opencl.c:2630, FAM_MD5SALT capacity probe) uses dedicated probe-
 * internal dispatch (clEnqueueNDRangeKernel direct) and does not depend
 * on this function. RCS history retains the prior implementation
 * (gpu/gpu_opencl.c rev 1.163). The accompanying slab word_stride table
 * formerly at the head of this function is retired with it. */

#endif /* OPENCL_GPU */
