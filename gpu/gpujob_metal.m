/*
 * $Revision: 1.2 $
 * $Log: gpujob_metal.m,v $
 * Revision 1.2  2026/05/22 00:00:00  dlr
 * Phase 4 sub-phase 4a.2b wire gpu_metal_kernelb_dispatch_proto into the JOB_MD5MD5SALT route gate. New branch fires after the harness-mode A1 A2 A3 A4 arms when MDXFIND_KERNEL_A_VARIANT is not set so developer-set harness invocations still take precedence. No env-flag gate codegen kernel B is production for e347 on Metal post-4a.2b. Mirrors OpenCL twin gpujob_opencl.c JOB_MD5MD5SALT route which calls gpu_opencl_kernelb_dispatch_proto unconditionally. Underlying dispatcher internally runs kernel A1 cand_rules_phase0 then codegen kernelb_hx_e347_phase0 returns h_hits with nhits set. MDXFIND_HX_CODEGEN equal 0 opt out not supported on Metal underlying dispatcher FATAL exits no legacy hand written kernel B path exists. Standard dispatch fallback at gpu_metal_dispatch_md5_rules reached only when proto path is not fired non e347 ops.
 *
 * Revision 1.1  2026/05/12 16:23:33  dlr
 * Initial check-in: Phase 2a Metal port GPU worker thread. Single-device gpujob_metal.m, mirrors gpu_gpujob_opencl.c structurally (~3844 LOC OpenCL twin); 784 LOC here strips multi-device, BF telemetry, slab dispatcher, salt-snapshot, hashcat-style mask, and trace-channel scaffolding (memo Phase 2a sections 3-4). Surface: gpujob_init/_shutdown/_available/_batch_max/_queue_depth/_free_count/_print_share_line/_get_free/_get_free_rules/_try_get_free/_submit/_return_free/_overflow_preload_all, gpu_op_category. JOB_MD5 unsalted-with-rules only (rules-engine sole producer of packed slots; slab path retired). Hit-replay collapses 3-axis OpenCL decompose to 1-axis (mask_size=1, nsalts=1). Sentinel op==2000 shutdown protocol matches OpenCL twin. Plain Objective-C (NOT Obj-C++); -fobjc-arc; matches gpu_metal.m build flags. Isolated compile passes on iMac AMD Radeon Pro 580X. Symbols replace Phase 1 stubs at end of gpu_metal.m.
 *
 *
 */
/* gpujob_metal.m — Phase 2a Metal port of the GPU worker thread.
 *
 * Mirrors gpu/gpujob_opencl.c structurally (~3844 LOC OpenCL twin); this
 * file targets ~700 LOC by stripping the OpenCL twin's multi-device, BF
 * telemetry, slab dispatcher, salt-snapshot, hashcat-style mask, and
 * trace-channel scaffolding. Phase 2a scope (memo §3 + §4):
 *
 *   - Single device (mtl_device set by gpu_metal_init in gpu_metal.m).
 *   - One worker thread.
 *   - JOB_MD5 only (GPU_CAT_UNSALTED via gpu_op_category).
 *   - rules_engine path only — every g->packed=1 slot is g->rules_engine=1.
 *     The slab dispatcher (retired in OpenCL B7.9) was never carried over
 *     to Metal; the rules-engine pack is the sole producer.
 *   - Hit-replay decodes (widx, ridx, iter) via simple divmod (mask_size==1
 *     in Phase 2a; salt_size==1 — no salt axis Phase 2a).
 *
 * Phase 2a non-goals (memo §1, §4 reshape):
 *   - BF chunk telemetry (bf_dev_wall_us/_chunk_total/_first_dispatch_done).
 *   - _max_salt_count / _max_salt_bytes sizing.
 *   - Multi-device share-line printing (single-line single-device summary).
 *   - MDXFIND_DISPATCH_TRACE / MDXFIND_PIPE_TRACE env hooks.
 *   - PCIe LnkSta capture (lspci is Linux-only; macOS has no equivalent).
 *
 * --- Public surface (replaces Phase 1 gpujob stubs in gpu_metal.m) ---
 *
 *   gpujob_init(num_jobg)     — allocate jobg pool + spawn worker thread.
 *   gpujob_shutdown()         — drain queues, send sentinel, join worker.
 *   gpujob_available()        — 1 if init succeeded.
 *   gpujob_batch_max()        — real per-dispatch word cap.
 *   gpujob_queue_depth()      — outstanding work-queue length.
 *   gpujob_free_count()       — free pool slot count.
 *   gpujob_print_share_line() — single-line per-device summary at shutdown.
 *   gpu_op_category(op)       — Phase 2a: JOB_MD5 -> GPU_CAT_UNSALTED.
 *   gpujob_get_free(...)      — pull a slot from the legacy free-list.
 *   gpujob_get_free_rules(...) — pull from rules free-list (same shape).
 *   gpujob_try_get_free()     — non-blocking variant.
 *   gpujob_submit(g)          — enqueue a filled slot.
 *   gpujob_return_free(g)     — return a slot without submitting.
 *   gpujob_overflow_preload_all() — Phase 2a: single-device passthrough.
 *
 * --- Sentinel protocol ---
 *
 *   Shutdown sends one jobg with op==2000 per worker thread. The worker
 *   pops it, returns the slot to its origin pool by slot_kind, and breaks
 *   out of its dispatch loop. Same protocol as the OpenCL twin (gpu/
 *   gpujob_opencl.c:718). The sentinel op value 2000 is hard-coded; no
 *   gpujob.h constant for it (mirroring OpenCL choice).
 *
 * --- ARC + Objective-C interaction ---
 *
 *   This file is plain Objective-C (NOT Obj-C++). Compiled with
 *   `-fobjc-arc` (same flags as gpu_metal.m). The host file gpu_metal.m
 *   owns the MTLDevice / MTLCommandQueue / MTLLibrary / PSO statics
 *   (mtl_device etc. are file-static there); this TU calls the public
 *   API gpu_metal_dispatch_md5_rules() to dispatch a batch.
 *
 *   Rationale for not touching the statics directly: avoiding a separate
 *   accessor adds ~6 LOC to gpu_metal.m and keeps the device/queue
 *   ownership scoped to its TU. Memo §3 row 6 lists "real gpu_metal_-
 *   dispatch_md5_rules" as a main-session EDIT — the worker thread here
 *   calls through that single entry point (matches the OpenCL pattern:
 *   gpujob_opencl.c calls gpu_opencl_dispatch_md5_rules(), it doesn't
 *   reach into gpu/gpu_opencl.c's static cl_device statics).
 *
 * --- $Log keyword corruption guard ---
 *
 *   This file will see many commits; per feedback_rcs_log_comment_bug.md
 *   the first ci -l MUST be followed by `rcs -ko gpujob_metal.m` to
 *   disable keyword expansion (otherwise a *.cl-style multi-line $Log
 *   eventually corrupts a `* /` close-comment). All RCS keywords above
 *   appear in a single $Revision / $Log pair to ease that transition.
 */

#if defined(METAL_GPU)

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <stdatomic.h>
#include <time.h>
#include <Judy.h>

#include "mdxfind.h"
#include "job_types.h"
#include "gpujob.h"
#include "gpu_metal.h"
#include "yarn.h"
/* Sub-phase 5a.5 (2026-05-22): family admit-predicate helper for the
 * JOB_MD5MD5SALT route-gate widening to the seven 5a-eligible
 * MAKE_MD5PASS family JOB enums. */
#include "gpu_codegen_eligible.h"
/* The UTF-32 replay.  Mirrors the include at gpu/gpujob_opencl.c:44 and for
 * the same non-negotiable reason: the replay must reproduce the ENGINE the
 * DEVICE chose for this (word, rule), not re-decide it.  Calling applyrule()
 * unconditionally on a UTF-32 hit emits the byte engine's answer -- a correct
 * digest beside a plaintext that does not hash to it -- and on OpenCL that
 * was all 15,165 recovered lines of a measured run. */
#include "gpu_u32_host.h"
/* Metal hit-merge fix 2026-05-30 (project_metal_hit_merge_debug_spec_-
 * 2026-05-30.md): hx_primitive_for_job + hx_primitive_digest_bytes for
 * the dedicated _proto_fired hit-replay block's family-digest-width
 * lookup. Mirrors gpu/gpujob_opencl.c rev 1.156 include layout. */
#include "../codegen/hx_emit_primitives.h"
/* Auto-dispatcher (2026-05-31): capability+perf matrix that picks
 * codegen vs legacy backend per (op, iter, rules, mask, bf). Replaces
 * the user-visible MDXFIND_EXPERIMENT_RULES_CODEGEN_MD5 env-flag opt-in
 * shipped 2026-05-29. Per spec project_codegen_auto_dispatch_spec_-
 * 2026-05-31.md. */
#include "codegen_auto_dispatch.h"

/* Sub-phase 5a.5 (2026-05-22): CPU full-digest recompute helper used by
 * the standard hit-replay path for unsalted family JOBs whose digest
 * exceeds 16 bytes (probe width). Defined in mdxfind.c just above the
 * validate harness (was static prior to 5a.5; de-staticized for
 * cross-TU access). Returns digest length in bytes or -1 on error. */
extern int oracle_compute_md5pass_family_iter(int job_enum, const char *pass,
                                              int plen, int iter,
                                              unsigned char *out);
extern int gpu_metal_proto_mask_on;   /* gpu_metal.m: kernel B applied -n/-N */
extern int oracle_compute_md5pass_family(int job_enum, const char *pass,
                                         int plen, unsigned char *out);

/* Iter v1.1 (2026-05-31): unsalted single-hash CPU primitives for the
 * SHA1RAW/SHA256RAW full-digest recompute branch in the hit-replay
 * block below. The hit record carries only the first 16 bytes; for
 * digest widths > 16 bytes (SHA1RAW=20B, SHA256RAW=32B) the verifier
 * needs the FULL digest. MD4 (16B) fits in the hit record and never
 * triggers recompute, but the extern is declared for symmetry. */
extern void mysha1(char *, int, unsigned char *);
extern void mysha256(char *, int, unsigned char *);
extern void MD4(char *, int, unsigned char *);
/* Iter v1.2 (2026-05-31): prmd5 extern for SHA1/SHA256 hex-feedback iter
 * chain recompute. Lower-case hex of digest; mirrors CPU JOB_SHA1 /
 * JOB_SHA256 iter loop (mdxfind.c:28666 / :29088). Defined mdxfind.c:4600. */
extern char *prmd5(unsigned char *md5, char *out, int len);

/* User directive 2026-05-17: debug stderr emissions in GPU paths MUST NOT
 * live in the shipped binary. See gpu/gpu_debug.h. */
#include "gpu_debug.h"

/* GPU_FATAL: fail-fast for a runtime GPU failure, per
 * feedback_external_failures_are_fatal.md.  Used by the silent-zero
 * backstop in the dispatch path below. */
#include "gpu_fatal.h"

/* OUTBUFSIZE is mdxfind.c's #define (OUTBUFSIZE (MAXLINE+MAXLINE) at line 160)
 * — NOT exposed via mdxfind.h. gpujob_opencl.c carries its own re-definition
 * at line 534; we mirror that pattern. The OpenCL twin uses (1024 * 1024) =
 * 1 MB which is much larger than (MAXLINE+MAXLINE = 80 KB); the larger size
 * accommodates batch output buffering across many concurrent hits. Phase 2a
 * sticks with the 1 MB OpenCL-twin choice for behavioural parity. */
#define OUTBUFSIZE (1024 * 1024)

#import <Foundation/Foundation.h>
#import <dispatch/dispatch.h>

/* ---- External globals from mdxfind.c ----
 *
 * The OpenCL twin reaches into a wider set of externs (Maxiter, Printall,
 * pause flags, salt globals, etc.). Phase 2a's worker only needs the
 * unsalted + rules-engine subset; we extern just what we touch. */
extern int Printall;
/* -C: see the note in gpu/gpujob_opencl.c.  Mirrored here because the Metal
 * path has its own MTL_PV_DEC and its own match_flags gates. */
extern int Contfound;
extern int Maxiter;
extern volatile int MDXpause;
extern volatile int MDXpaused_count;

extern atomic_ullong Tothash;
extern atomic_ullong Totfound;
extern atomic_ullong Totrules_gpu;

/* Rules-engine globals (set by classify_rules in mdxfind.c main).
 * gpu_rule_program is the NUL-separated bytecode the kernel reads;
 * gpu_rule_slot[ridx] is the 1-BASED rule slot (the job->Ruleindex /
 * RuleCnt[] index); subtract 1 to index the host's Rules[] length-prefixed
 * buffer for hit-replay applyrule.  Slot 0 = synthetic `:` no-rule pass. */
extern unsigned char *gpu_rule_program;
extern uint32_t      *gpu_rule_offsets;
extern int           *gpu_rule_slot;
extern int            gpu_rule_count;
extern int            Email;
extern int            EmailLocal;
extern char          *Rules;
extern unsigned int   Numrules;

/* Phase 2b row 5: mask descriptor cache. Owned by gpu_metal.m (file-scope
 * non-static; mirrors gpu/gpu_opencl.c's gpu_mask_* externs at lines
 * ~3993-3996 + the gpu/gpujob_opencl.c externs at lines 242-245, 263).
 * Hit-replay reads these to reconstruct the prepend/append bytes for the
 * hit's mask_idx_local. Stays at zero when no mask has been uploaded
 * (gpu_metal_set_mask not called) — the gate gpu_mask_total > 1 below
 * skips the decode entirely in that case. */
/* -a: the dot-axis replay below needs it, same as the OpenCL twin. */
extern int      Email;
extern int      gpu_mask_n_prepend;
extern int      gpu_mask_n_append;
extern uint64_t gpu_mask_total;
extern uint8_t  gpu_mask_sizes[];
/* 0 means 256 on the mask wire: the per-position size crosses as uint8_t and
 * ?b has 256 members, so (uint8_t)256 is 0. See gpu/gpu_opencl.h. Reading a
 * raw 0 here reconstructs the wrong plaintext for a hit, which is worse than
 * missing it. */
#define MASK_WIRE_SZ(v) ((v) ? (unsigned)(v) : 256u)
/* Phase 1a sub-phase 1a.2 (2026-05-21): MaskTotal extern for A2 dispatch
 * arm in the chokepoint. Defined in mdxfind.c line 7482. */
extern unsigned long long MaskTotal;

/* BF chunk-as-job servo feedback (mdxfind.c:10626-10644, defined
 * unconditionally -- NOT inside an OPENCL_GPU gate, so a Metal-only build
 * links them).  adaptive_bf_chunk_size() sizes the next brute-force chunk
 * from these, and its bootstrap wait blocks until every live device has
 * stored a wall: without a writer on this backend the wait cannot be
 * satisfied and every multi-chunk BF op would stall to the 180 s safety
 * cap.  The OpenCL twin writes them at gpu/gpujob_opencl.c:1437-1465.
 *
 * bf_dev_first_dispatch_done suppresses the FIRST dispatch per slot: on
 * Metal that one carries the per-family PSO JIT, which is the same
 * contamination the OpenCL side excludes for clBuildProgram. */
extern _Atomic uint64_t bf_dev_wall_us[];
extern _Atomic unsigned long long gpu_dispatch_seq;  /* heartbeat */
extern _Atomic uint64_t bf_dev_chunk_total[];
extern _Atomic int      bf_dev_first_dispatch_done[];
extern _Atomic uint32_t bf_chunks_done;   /* producer run-ahead bound */
/* Charset rows live in the MTLBuffer owned by gpu_metal.m; the host-side
 * descriptor for hit-replay reconstruction needs the actual character
 * tables, so gpujob_metal.m would need a pointer to them. Phase 2b
 * accesses the original (host) tables via gpu_mask_tables_host[] —
 * see below. The decision NOT to extern-into the MTLBuffer is per
 * Phase 2b architect §3: the OpenCL twin uses gpu_mask_desc which IS
 * the host descriptor (the device buffer is a copy); we mirror that
 * pattern. */
extern uint8_t  gpu_mask_charsets_host[][256];

/* CPU hit-replay entry point. The OpenCL twin uses both checkhash (no
 * salt) and checkhashsalt (salted). Phase 2c extends Metal hit-replay
 * with checkhashsalt for JOB_MD5SALT (mirrors gpu/gpujob_opencl.c arm
 * at line 2347 + 1702). Phase 2c only routes JOB_MD5SALT through
 * checkhashsalt at iter > 1; JOB_MD5SALT at iter==1 uses checkhashkey
 * (matches CPU path at mdxfind.c:22198/22207). We pull in
 * checkhashkey too for the iter==1 case. */
extern int checkhash(union HashU *curin, int len, int x, struct job *job);
/* mdxfind.c: hand one GPU hit to the type's own CPU code (the generic hx
 * walker's replay). */
extern void cpu_confirm_enqueue(int op, const char *plain, int plen, int ruleindex,
                                const unsigned char *key, int keylen, int keykind,
                                const unsigned char *digest, int dlen, int iter);
extern int checkhashsalt(union HashU *curin, int len, char *salt,
                         int saltlen, int x, struct job *job);
extern int checkhashkey(union HashU *curin, int len, char *salt,
                        struct job *job);
extern int checkhashkeylen(union HashU *curin, int len, char *key,
    int keylen, struct job *job);
/* Phase 2d.8a hit-replay externs:
 *   - checkhashbb: PHPBB3 (JOB_PHPBB3) -- bb-specific 32-hex output with
 *     phpitoa64-encoded 22-char hash + salt prefix. Mirrors
 *     gpujob_opencl.c extern at line 42.
 *   - hybrid_check + md5crypt_b64encode + prfound: MD5CRYPT (JOB_MD5CRYPT)
 *     -- hybrid_check probes the 16-byte binary MD5 digest;
 *     md5crypt_b64encode reconstructs the 22-char phpitoa64 hash;
 *     prfound emits "$1$<salt>$<22>" output via the synthetic job. Mirrors
 *     gpujob_opencl.c externs at lines 39-41. */
extern int checkhashbb(union HashU *curin, int len, char *salt, struct job *job);
extern int hybrid_check(const unsigned char *, int, int *, unsigned short **);
extern void md5crypt_b64encode(const unsigned char *, char *);
extern void prfound(struct job *job, char *str);

/* Phase 2d.9a DESCRYPT hit-replay externs. JudyJ[JOB_DESCRYPT] holds
 * the 13-char crypt(3) hashes loaded at startup; the hit-replay arm
 * probes by reconstructing the 13-char string from the GPU's pre-FP
 * (l, r) pair via the metal_des_reconstruct helper below. Mirrors
 * gpu/gpujob_opencl.c externs at line 53 (JudyJ) and the static
 * des_reconstruct function at line 462 (duplicated below; see
 * comment there for the project_hx_algo_dedup.md citation). */
extern Pvoid_t JudyJ[];

/* Phase 2d.8b SHACRYPT triple hit-replay helpers.
 *
 * sha{256,512}crypt_b64encode: glibc crypt-sha{256,512} byte-permutation
 * b64 encoders. SHA256CRYPT produces 43 chars from a 32-byte digest; SHA-
 * 512CRYPT produces 86 chars from a 64-byte digest. SHA512CRYPTMD5 reuses
 * the SHA512CRYPT encoder (same output format $6$...). Ported verbatim
 * from gpu/gpujob_opencl.c:100-126 (sha256crypt) + :155-184 (sha512crypt).
 *
 * The byte permutation tables match mdxfind.c:37036-37041 (sha512_perm
 * [21][3] verbatim) and the implicit order from mdxfind.c:12964 (cas =
 * (h[31]<<8)|h[30]) for the sha256 final tuple.
 *
 * phpitoa64 is the b64 alphabet "./0-9A-Za-z" defined in mdxfind.c:2811;
 * we need an extern declaration here for the encoders. */
extern char phpitoa64[];

/* Encode a 32-byte SHA-256 digest into the 43-char SHA256CRYPT base64
 * format (glibc crypt-sha256 layout). Output 43 chars + NUL.
 * Ported verbatim from gpu/gpujob_opencl.c:100-126. */
static inline void sha256crypt_b64encode(const unsigned char *in, char *out) {
    /* The 10 three-byte tuples that produce 4 b64 chars each. */
    static const unsigned char order3[10][3] = {
        { 0, 10, 20}, {21,  1, 11}, {12, 22,  2}, { 3, 13, 23},
        {24,  4, 14}, {15, 25,  5}, { 6, 16, 26}, {27,  7, 17},
        {18, 28,  8}, { 9, 19, 29}
    };
    int j = 0;
    for (int i = 0; i < 10; i++) {
        unsigned int v = ((unsigned int)in[order3[i][0]] << 16)
                       | ((unsigned int)in[order3[i][1]] << 8)
                       |  (unsigned int)in[order3[i][2]];
        out[j++] = phpitoa64[v & 0x3f]; v >>= 6;
        out[j++] = phpitoa64[v & 0x3f]; v >>= 6;
        out[j++] = phpitoa64[v & 0x3f]; v >>= 6;
        out[j++] = phpitoa64[v & 0x3f];
    }
    /* Final 2-byte tuple -> 3 b64 chars. (high << 8) | low, in[31] = high,
     * in[30] = low (matches mdxfind.c:12964 cas = (h[31] << 8) | h[30]). */
    {
        unsigned int v = ((unsigned int)in[31] << 8) | (unsigned int)in[30];
        out[j++] = phpitoa64[v & 0x3f]; v >>= 6;
        out[j++] = phpitoa64[v & 0x3f]; v >>= 6;
        out[j++] = phpitoa64[v & 0x3f];
    }
    out[j] = 0;  /* j == 43 */
}

/* Encode a 64-byte SHA-512 digest into the 86-char SHA512CRYPT base64
 * format (glibc crypt-sha512 layout). Output 86 chars + NUL.
 * Ported verbatim from gpu/gpujob_opencl.c:155-184. */
static inline void sha512crypt_b64encode(const unsigned char *in, char *out) {
    /* The 21 three-byte tuples that produce 4 b64 chars each.
     * Mirrors mdxfind.c:37036-37041 sha512_perm[21][3] verbatim. */
    static const unsigned char order3[21][3] = {
        { 0, 21, 42}, {22, 43,  1}, {44,  2, 23}, { 3, 24, 45},
        {25, 46,  4}, {47,  5, 26}, { 6, 27, 48}, {28, 49,  7},
        {50,  8, 29}, { 9, 30, 51}, {31, 52, 10}, {53, 11, 32},
        {12, 33, 54}, {34, 55, 13}, {56, 14, 35}, {15, 36, 57},
        {37, 58, 16}, {59, 17, 38}, {18, 39, 60}, {40, 61, 19},
        {62, 20, 41}
    };
    int j = 0;
    for (int i = 0; i < 21; i++) {
        unsigned int v = ((unsigned int)in[order3[i][0]] << 16)
                       | ((unsigned int)in[order3[i][1]] << 8)
                       |  (unsigned int)in[order3[i][2]];
        out[j++] = phpitoa64[v & 0x3f]; v >>= 6;
        out[j++] = phpitoa64[v & 0x3f]; v >>= 6;
        out[j++] = phpitoa64[v & 0x3f]; v >>= 6;
        out[j++] = phpitoa64[v & 0x3f];
    }
    /* Final 1-byte tuple -> 2 b64 chars. Just in[63] (matches mdxfind.c
     * cryptlen==64 path's final cas = curin.h[63] at line 12775). */
    {
        unsigned int v = (unsigned int)in[63];
        out[j++] = phpitoa64[v & 0x3f]; v >>= 6;
        out[j++] = phpitoa64[v & 0x3f];
    }
    out[j] = 0;  /* j == 86 */
}

/* Phase 2d.9a: metal_des_reconstruct -- rebuild the 13-char crypt(3)
 * DES hash from the GPU's pre-FP (l, r) pair + 2-char phpitoa64 salt.
 * Ported byte-for-byte from gpu/gpujob_opencl.c des_reconstruct at line
 * 462 (the OpenCL-side helper is `static` and only linked into the
 * OPENCL_GPU TU, so we duplicate here with a citation per project_hx_-
 * algo_dedup.md discipline). Applies the inverse FP permutation
 * (DES_FP[64] table; final-permutation byte-position lookup) byte-by-
 * byte to (il, ir) -> (r0, r1), then phpitoa64-encodes the 64-bit
 * post-FP block as salt[0..1] + 11 base64 chars.
 *
 * Output buffer `out` must hold at least 14 bytes (13 chars + NUL). */
static void metal_des_reconstruct(uint32_t gl, uint32_t gr,
                                  const char *salt, char *out) {
    static const unsigned char DES_FP[64] = {
        40, 8,48,16,56,24,64,32,39, 7,47,15,55,23,63,31,
        38, 6,46,14,54,22,62,30,37, 5,45,13,53,21,61,29,
        36, 4,44,12,52,20,60,28,35, 3,43,11,51,19,59,27,
        34, 2,42,10,50,18,58,26,33, 1,41, 9,49,17,57,25
    };
    uint32_t il = gl, ir = gr;
    /* Apply FP to (il, ir) -> (r0, r1) */
    uint32_t r0 = 0, r1 = 0;
    for (int i = 0; i < 32; i++) {
        int b = DES_FP[i] - 1;
        uint32_t src = (b < 32) ? il : ir;
        if (src & (1u << (31 - (b % 32)))) r0 |= (1u << (31 - i));
    }
    for (int i = 0; i < 32; i++) {
        int b = DES_FP[32 + i] - 1;
        uint32_t src = (b < 32) ? il : ir;
        if (src & (1u << (31 - (b % 32)))) r1 |= (1u << (31 - i));
    }
    /* Encode: salt + 11 base64 chars */
    out[0] = salt[0]; out[1] = salt[1];
    uint32_t v;
    v = r0 >> 8;
    out[2] = phpitoa64[(v>>18)&0x3f]; out[3] = phpitoa64[(v>>12)&0x3f];
    out[4] = phpitoa64[(v>>6)&0x3f];  out[5] = phpitoa64[v&0x3f];
    v = (r0 << 16) | ((r1 >> 16) & 0xffff);
    out[6] = phpitoa64[(v>>18)&0x3f]; out[7] = phpitoa64[(v>>12)&0x3f];
    out[8] = phpitoa64[(v>>6)&0x3f];  out[9] = phpitoa64[v&0x3f];
    v = r1 << 2;
    out[10] = phpitoa64[(v>>12)&0x3f]; out[11] = phpitoa64[(v>>6)&0x3f];
    out[12] = phpitoa64[v&0x3f];
    out[13] = 0;
}

/* Phase 2d.9b BCRYPT hit-replay extern. JudyJ[JOB_BCRYPT] holds the
 * 60-char $2[abxy]$NN$<22-b64-salt><31-b64-hash> crypt(3) hashes loaded
 * at startup; the hit-replay arm reconstructs the 31-char b64 hash
 * portion from the GPU's 24-byte digest via bf_encode_23 (below), splices
 * it onto the salt prefix from Typesalt, and probes JudyJ[JOB_BCRYPT]
 * for the full 60-char string. JudyJ is already externed above for
 * JOB_DESCRYPT in Phase 2d.9a -- no new extern needed; we just reuse
 * the [JOB_BCRYPT] slot. */

/* Phase 2d.9b: bf_encode_23 -- encode 23 raw bytes (bcrypt's 24-byte
 * digest with the trailing byte truncated by BF_encode) into 31 base64
 * characters using bcrypt's custom alphabet ("./ABCDEFGHIJKLMNOPQRSTUV-
 * WXYZabcdefghijklmnopqrstuvwxyz0123456789"). Ported byte-for-byte
 * from gpu/gpujob_opencl.c bf_encode_23 at line 497-531 (the OpenCL-
 * side helper is `static` and only linked into the OPENCL_GPU TU, so
 * we duplicate here with a citation per project_hx_algo_dedup.md
 * discipline -- same pattern as metal_des_reconstruct above).
 *
 * Output buffer `out` must hold at least 32 bytes (31 chars + NUL).
 * `raw` must point to 23 readable bytes; sourced from curin.i[0..5]
 * reinterpreted as a 24-byte LE stream (first 23 are encoded, byte 24
 * is the kernel's BE->LE swap zero pad which BF_encode discards). */
static void metal_bf_encode_23(const unsigned char *raw, char *out) {
    static const char bf_itoa64[] =
        "./ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    const unsigned char *sp = raw;
    char *dp = out;
    int bytes_left = 23;
    while (bytes_left > 0) {
        unsigned int c1 = *sp++;
        *dp++ = bf_itoa64[c1 >> 2];
        c1 = (c1 & 0x03) << 4;
        if (--bytes_left <= 0) { *dp++ = bf_itoa64[c1]; break; }
        unsigned int c2 = *sp++;
        c1 |= c2 >> 4;
        *dp++ = bf_itoa64[c1];
        c1 = (c2 & 0x0f) << 2;
        if (--bytes_left <= 0) { *dp++ = bf_itoa64[c1]; break; }
        unsigned int c3 = *sp++;
        c1 |= c3 >> 6;
        *dp++ = bf_itoa64[c1];
        *dp++ = bf_itoa64[c3 & 0x3f];
        bytes_left--;
    }
    *dp = 0;
}

/* Phase 2d.3.1: hash-words-per-op helper. Mirrors the OpenCL twin's
 * gpu_hash_words() at gpu/gpujob_opencl.c:3773 — but Metal builds don't
 * compile gpujob_opencl.c (OPENCL_GPU gate), so we duplicate the lookup
 * here for the ops Metal currently supports. The hit-replay decode loop
 * reads exactly this many uint32 words from the hits buffer entry into
 * curin.i[]. Prior to Phase 2d.3.1 the loop hardcoded 4 (MD4/MD5
 * digest); SHA-1 needs 5 (20-byte digest), and the host's hybrid_check
 * comparison reads the full digest length so missing bytes 16..19 made
 * the SHA-1 GPU path produce garbage matches.
 *
 * The OpenCL twin covers many more ops (SHA-256/384/512, BLAKE2,
 * STREEBOG, Keccak, HMAC, ...). Add entries here as Metal ports catch
 * up. The default arm returns 4 (MD4/MD5 digest width) so any not-yet-
 * registered op falls through to the prior behavior; if a new op is
 * misconfigured the worst case is the prior bug class. */
static int metal_gpu_hash_words(int op)
{
    switch (op) {
    case JOB_SHA1:        /* 160-bit raw SHA-1 = 5 uint32 */
    case JOB_SHA1RAW:     /* Phase 2d.3.2: 5 uint32 (binary-digest re-feed) */
    case JOB_SHA1DRU:     /* Phase 2d.3.3: 5 uint32 (1M-iter Drupal SHA-1) */
    case JOB_SHA1PASSSALT: /* Phase 2d.3.4: 5 uint32 (sha1(pass||salt)) */
    case JOB_SHA1PASSUSERPASSUSER: /* e1063: sha1passsalt carrier, algo_mode 1 */
    case JOB_SHA1SALTPASS: /* Phase 2d.3.5: 5 uint32 (sha1(salt||pass)) */
    case JOB_RMD160:      /* Phase 2d.6.1: 5 uint32 (RIPEMD-160 LE; FIRST RIPEMD-family) */
    /* Sub-phase 5a.5 (2026-05-22): family hit-replay width. The codegen
     * family kernel emits only 4 uint32 hash words to the hit record
     * (probe uses first 16 bytes for compact_fp), but checkhash needs
     * the algorithm's true hexlen for output formatting. checkhash's
     * full-digest verification against HashDataBuf uses the FULL stored
     * hash; the 4-uint probe match plus full-width compare correctly
     * filters false positives for digest widths > 16 bytes. */
    case JOB_RMD160MD5PASS: /* e159: rmd160(hex32(md5(pass))||pass) = 20 bytes = 5 uint32 */
    case JOB_SHA1MD5PASS:   /* e161: sha1(hex32(md5(pass))||pass)   = 20 bytes = 5 uint32 */
    case JOB_HAV160_3MD5PASS: /* Sub-phase 5b.3a Tier 3: e133 = 20 bytes = 5 uint32 */
    case JOB_HAV160_4MD5PASS: /* Sub-phase 5b.3b Tier 3: e135 = 20 bytes = 5 uint32 */
    case JOB_HAV160_5MD5PASS: /* Sub-phase 5b.3c Tier 3: e137 = 20 bytes = 5 uint32 */
    case JOB_HMAC_SHA1_KPASS:       /* e793 KPASS = 5 uint32 */
    case JOB_HMAC_SHA1:           /* e215 KSALT = 5 uint32 */
    case JOB_HMAC_RMD160:         /* e211 KSALT = 5 uint32 */
    case JOB_HMAC_RMD160_KPASS:     /* e798 KPASS = 5 uint32 */
    case JOB_SQL5:        /* e259: MySQL 4.1+ = sha1(sha1_raw(pass)) = 20 bytes
                           * = 5 uint32.  WITHOUT this arm the default arm
                           * returns 4 and the hit compare comes up empty --
                           * a silent GPU zero, which is how the first attempt
                           * at serving this op on Metal failed. */
        return 5;
    case JOB_RMD320:      /* Phase 2d.6.2: 10 uint32 (RIPEMD-320 LE; widest mask-category digest) */
    case JOB_HMAC_RMD320_KPASS:     /* e799 KPASS = 10 uint32 */
    case JOB_HMAC_RMD320:         /* e213 KSALT = 10 uint32 */
        return 10;
    case JOB_SHA224:           /* Forward-stage 2d.4.x: 7 uint32 (28-byte digest) */
    case JOB_SHA224SALTPASS:   /* Forward-stage 2d.4.x: 7 uint32 (sha224(salt||pass)) */
    case JOB_KECCAK224:        /* Phase 2d.7b.2: 7 uint32 (Keccak-224 = 28-byte LE digest) */
    case JOB_SHA3_224:         /* Phase 2d.7b.5: 7 uint32 (SHA3-224 = 28-byte LE digest) */
    case JOB_SHA224MD5PASS:    /* Sub-phase 5a.5: e163 = 28 bytes = 7 uint32 (family codegen) */
    case JOB_HAV224_3MD5PASS:  /* Sub-phase 5b.3a Tier 3: e145 = 28 bytes = 7 uint32 */
    case JOB_HAV224_4MD5PASS:  /* Sub-phase 5b.3b Tier 3: e147 = 28 bytes = 7 uint32 */
    case JOB_HAV224_5MD5PASS:  /* Sub-phase 5b.3c Tier 3: e149 = 28 bytes = 7 uint32 */
    case JOB_HMAC_SHA224_KPASS:     /* e794 KPASS = 7 uint32 */
    case JOB_HMAC_SHA224:         /* e216 KSALT = 7 uint32 */
        return 7;
    case JOB_SHA256:           /* Phase 2d.4.1: 8 uint32 (raw SHA-256, 32-byte digest) -- CANARY */
    case JOB_SHA256RAW:        /* Forward-stage 2d.4.x: 8 uint32 (binary-digest re-feed) */
    case JOB_SHA256SALTPASS:   /* Forward-stage 2d.4.x: 8 uint32 (sha256(salt||pass)) */
    case JOB_SHA256PASSSALT:   /* Forward-stage 2d.4.x: 8 uint32 (sha256(pass||salt)) */
    case JOB_BLAKE2S256:       /* Phase 2d.7a.1: 8 uint32 (BLAKE2S-256 = 32-byte LE digest) */
    case JOB_BLAKE2B256:       /* Phase 2d.7a.2: 8 uint32 (BLAKE2B truncated to 32 bytes) */
    case JOB_KECCAK256:        /* Phase 2d.7b.1: 8 uint32 (Keccak-256 = 32-byte LE digest) -- CANARY (FIRST Keccak/SHA-3 sponge family) */
    case JOB_SHA3_256:         /* Phase 2d.7b.6: 8 uint32 (SHA3-256 = 32-byte LE digest) */
    case JOB_STREEBOG_32:      /* Phase 2d.7c.1: 8 uint32 (Streebog-256 = 32-byte LE digest) -- CANARY (FIRST Streebog family, in-body uchar* cast translator extension) */
    case JOB_HMAC_BLAKE2S:     /* Phase 2d.7d.1: 8 uint32 (HMAC-BLAKE2S = 32-byte LE digest) -- CANARY (FIRST HMAC family on Metal) */
    case JOB_HMAC_STREEBOG256_KSALT: /* Phase 2d.7d.2: 8 uint32 (HMAC-STREEBOG-256 KSALT = 32-byte LE digest) */
    case JOB_HMAC_STREEBOG256_KPASS: /* Phase 2d.7d.2: 8 uint32 (HMAC-STREEBOG-256 KPASS = 32-byte LE digest; shares kernel with KSALT) */
    case JOB_SHA256CRYPT:      /* Phase 2d.8b: 8 uint32 (SHA-256 crypt = 32-byte LE digest; SHACRYPT shared core at HASH_WORDS=8) -- canary for the SHACRYPT triple */
    case JOB_SHA256MD5PASS:    /* Sub-phase 5a.5: e165 = 32 bytes = 8 uint32 (family codegen) */
    case JOB_HAV256MD5PASS:    /* Sub-phase 5b.3a Tier 3: e151 = 32 bytes = 8 uint32 */
    case JOB_HAV256_4MD5PASS:  /* Sub-phase 5b.3b Tier 3: e153 = 32 bytes = 8 uint32 */
    case JOB_HAV256_5MD5PASS:  /* Sub-phase 5b.3c Tier 3: e155 = 32 bytes = 8 uint32 */
    case JOB_SNE256MD5PASS:    /* Sub-phase 5b.4a Tier 4: e177 = 32 bytes = 8 uint32 (Snefru-256) */
    case JOB_GOSTMD5PASS:      /* Sub-phase 5b.4b Tier 4: e125 = 32 bytes = 8 uint32 (GOST R 34.11-94) */
    case JOB_HMAC_SHA256_KPASS:     /* e795 KPASS = 8 uint32 */
    case JOB_HMAC_SHA256:         /* e217 KSALT = 8 uint32 */
    case JOB_MD6256:           /* e29: MD6-256 = 32 bytes = 8 uint32 */
        return 8;
    case JOB_SHA384:           /* Forward-stage 2d.5.x: 12 uint32 (48-byte digest) */
    case JOB_SHA384RAW:        /* Forward-stage 2d.5.x: 12 uint32 (binary-digest re-feed) */
    case JOB_SHA384SALTPASS:   /* Forward-stage 2d.5.x: 12 uint32 (sha384(salt||pass)) */
    case JOB_KECCAK384:        /* Phase 2d.7b.3: 12 uint32 (Keccak-384 = 48-byte LE digest) */
    case JOB_SHA3_384:         /* Phase 2d.7b.7: 12 uint32 (SHA3-384 = 48-byte LE digest) */
    case JOB_SHA384MD5PASS:    /* Sub-phase 5a.5: e167 = 48 bytes = 12 uint32 (family codegen) */
    case JOB_HMAC_SHA384_KPASS:     /* e796 KPASS = 12 uint32 */
    case JOB_HMAC_SHA384:         /* e543 KSALT = 12 uint32 */
        return 12;
    case JOB_SHA512:           /* Phase 2d.5.1: 16 uint32 (raw SHA-512, 64-byte digest) -- CANARY (FIRST 64-bit-state family) */
    case JOB_SHA512RAW:        /* Forward-stage 2d.5.x: 16 uint32 (binary-digest re-feed) */
    case JOB_SHA512SALTPASS:   /* Forward-stage 2d.5.x: 16 uint32 (sha512(salt||pass)) */
    case JOB_SHA512PASSSALT:   /* Forward-stage 2d.5.x: 16 uint32 (sha512(pass||salt)) */
    case JOB_BLAKE2B512:       /* Phase 2d.7a.3: 16 uint32 (BLAKE2B-512 = full 64-byte LE digest) */
    case JOB_KECCAK512:        /* Phase 2d.7b.4: 16 uint32 (Keccak-512 = 64-byte LE digest) */
    case JOB_SHA3_512:         /* Phase 2d.7b.8: 16 uint32 (SHA3-512 = 64-byte LE digest) */
    case JOB_STREEBOG_64:      /* Phase 2d.7c.2: 16 uint32 (Streebog-512 = 64-byte LE digest) */
    case JOB_HMAC_STREEBOG512_KSALT: /* Phase 2d.7d.3: 16 uint32 (HMAC-STREEBOG-512 KSALT = 64-byte LE digest) */
    case JOB_HMAC_STREEBOG512_KPASS: /* Phase 2d.7d.3: 16 uint32 (HMAC-STREEBOG-512 KPASS = 64-byte LE digest; shares kernel with KSALT) */
    case JOB_SHA512CRYPT:      /* Phase 2d.8b: 16 uint32 (SHA-512 crypt = 64-byte LE digest; SHACRYPT shared core at HASH_WORDS=16) */
    case JOB_SHA512CRYPTMD5:   /* Phase 2d.8b: 16 uint32 (SHA-512 crypt with MD5-preprocess = 64-byte LE digest; SHACRYPT shared core at HASH_WORDS=16; algo_mode=1u) */
    case JOB_SHA512MD5PASS:    /* Sub-phase 5a.5: e169 = 64 bytes = 16 uint32 (family codegen) */
    case JOB_WRLMD5PASS:       /* Sub-phase 5b.2a Tier 2: e173 = 64 bytes = 16 uint32 (family codegen) */
    case JOB_WRL:              /* e5: Whirlpool = 64 bytes = 16 uint32 */
    case JOB_HMAC_SHA512_KPASS:     /* e797 KPASS = 16 uint32 */
    case JOB_HMAC_SHA512:         /* e218 KSALT = 16 uint32 */
        return 16;
    case JOB_MD5:         /* 128-bit MD5 / MD4 / MD5RAW / MD4UTF16 = 4 uint32 */
    case JOB_MD5UC:       /* 2026-08-30: e2 uppercase-hex-feedback MD5;
                           * same 4 uint32 digest as MD5 (the default arm
                           * would already return 4, but per feedback_-
                           * metal_hash_words_width_helper.md every live
                           * op is listed explicitly rather than relying
                           * on the default). */
    case JOB_MD4:
    case JOB_MD5RAW:
    case JOB_MD4UTF16:
    /* e179 MD5SHA256: the DIGEST is an MD5, 4 uint32.  The interior
     * SHA-256 is 8 words wide but never leaves template_finalize, so it
     * has no bearing on the hit-replay width.  Listed explicitly per
     * feedback_metal_hash_words_width_helper.md rather than relying on
     * the default arm. */
    case JOB_MD5SHA256:
    case JOB_MD5SALT:
    case JOB_MD5PASSSALT:
    case JOB_MD5SALTPASS:
    case JOB_BCRYPT:      /* Phase 2d.9b: BCRYPT (op=450) emits 6 LE uint32
                           * words = 24 bytes (first 4 LE words = 16 bytes
                           * probe the compact-table fingerprint; all 6
                           * words travel to host hit-replay for the
                           * 31-char bf_encode_23 reconstruction). FIRST
                           * 6-word Metal family. CRITICAL: per feedback_-
                           * metal_hash_words_width_helper.md the default
                           * arm returns 4 -- omitting this case would
                           * leave curin.i[4..5] uninitialized and silently
                           * fail bf_encode_23 reconstruction (TRAP 3 of
                           * Phase 2d.9b architect brief). */
    case JOB_TIGERMD5PASS: /* Sub-phase 5b.2b Tier 2: e171 = 24 bytes = 6
                            * uint32 (family codegen; Tiger full digest
                            * width). First 4 LE words = 16 bytes probe;
                            * remaining 2 words (8 bytes) recomputed on
                            * hit via _proto_hexlen = 48 path in gpujob_-
                            * opencl.c sibling switch. */
    case JOB_HAV192_3MD5PASS: /* Sub-phase 5b.3a Tier 3: e139 = 24 bytes = 6 uint32 */
    case JOB_HAV192_4MD5PASS: /* Sub-phase 5b.3b Tier 3: e141 = 24 bytes = 6 uint32 */
    case JOB_HAV192_5MD5PASS: /* Sub-phase 5b.3c Tier 3: e143 = 24 bytes = 6 uint32 */
        return 6;
    case JOB_DESCRYPT:    /* Phase 2d.9a: DESCRYPT (op=500) carries pre-FP
                           * (l, r) in h[0..1] + h[2..3] zero-pad = 16 bytes
                           * = 4 uint32. Explicit case per feedback_metal_-
                           * hash_words_width_helper.md discipline (even
                           * though MD5 width is the default arm). */
    case JOB_SNE128MD5PASS: /* Sub-phase 5b.4a Tier 4: e175 = 16 bytes = 4
                             * uint32 (Snefru-128). Explicit case per
                             * feedback_metal_hash_words_width_helper.md
                             * discipline (even though 4 is the default
                             * arm) -- omitting it works by fall-through
                             * but risks a future default-arm change
                             * silently breaking SNE128 hit-replay. */
    case JOB_NTLMH:            /* e786: MD4(UTF-16LE) = 16 bytes = 4 uint32 */
    case JOB_MD5UCSALT:        /* e350: md5salt carrier, algo_mode=1 */
    case JOB_HMAC_MD5_KPASS:        /* e792 KPASS = 4 uint32 */
    case JOB_HMAC_MD5:            /* e214 KSALT = 4 uint32 */
    case JOB_MD5revMD5SALT:    /* e541: md5salt carrier, algo_mode=2 */
    case JOB_MD5sub8_24SALT:   /* e542: md5salt carrier, algo_mode=3 */
    case JOB_MD5MD5SALT:       /* e347: md5salt carrier, algo_mode=7 */
    case JOB_MD5_MD5SALTMD5PASS:/* e367: md5salt carrier, algo_mode=4 */
    case JOB_MYSQL3:           /* e456: HASH_WORDS=4, matching the OpenCL
                                * carrier's defines_str. Listed explicitly per
                                * the width-helper discipline even though 4 is
                                * the default arm -- relying on fall-through is
                                * exactly how a future default change breaks a
                                * type silently. */
        return 4;
    default:
        /* The generic hx walker: its stored form's words. */
        if (gpu_hx_generic(op)) return gpu_hx_generic_words(op);
        return 4;
    }
}

/* Phase 2c row 18: salt-snapshot externs. mdxfind.c owns Typesalt[]
 * (the per-op salt Judy index keyed by salt string -> PV count).
 * build_salt_snapshot walks Typesalt[op]'s Judy into a flat
 * saltentry[] array; gpu_pack_salts_op packs the snapshot into the
 * contiguous wire format the GPU expects. We mirror gpu/gpujob_opencl.c
 * externs at lines 47-51. */
struct saltentry;
extern void **Typesalt;
extern void **Typeuser;
extern Pvoid_t UseridJudy;
extern char  Typedone[];
extern int   build_salt_snapshot(void *snap, char *pool, void *judy,
                                 char *keybuf, int printall);
extern Pvoid_t *Typehashsalt;
extern int   build_hashsalt_snapshot(struct saltentry *, char *,
                                     Pvoid_t, char *, int);
extern unsigned char i64hex[];  /* base64url decode table from mdxfind.c */

/* Type-data extents for sizing the per-worker salt-snapshot scratch.
 * Mirrors gpujob_opencl.c statics at lines 440-441 + the init loop at
 * 2534-2543 (computed from Typesaltcnt[]/Typesaltbytes[] in mdxfind.c).
 * Declared file-local; populated in gpujob_init below. */
static int _max_salt_count = 0;
static int _max_salt_bytes = 0;
extern int *Typesaltcnt;
extern long long *Typesaltbytes;
extern int Maxsaltkeylen;
/* Longest key the snapshot walk writes into tsalt: Typesalt keys from
 * Maxsaltkeylen, user keys from gpu_user_snapshot_bounds. */
static int _max_key_len = 0;

/* Dohash is the Judy1 set of hash ops selected for this run (mdxfind.c:3905);
 * gpu_rules_engine_active is the single global the chokepoint at
 * mdxfind.c:13193 consults before packing a word (mdxfind.c:4519).  Both are
 * read -- and gpu_rules_engine_active is cleared -- by
 * metal_rules_engine_preflight() below. */
extern Pvoid_t Dohash;
extern int     gpu_rules_engine_active;

/* PV_DEC macro mirrors gpu/gpujob_opencl.c line 265-268. PV is the
 * Judy-keyed pending-count; we decrement on a confirmed hit so the
 * matching salt drops out of subsequent dispatches. */
/* Phase 2g 2026-05-18: extended to return retirement (1->0 transition)
 * detection via GCC/clang statement-expression. Returns 1 iff this CAS
 * was the one that took PV from 1 to 0 (this salt just retired);
 * 0 otherwise (PV already 0, or still >0 after DEC). Race-correct:
 * only the winning CAS sees _old == 1 in the success branch. */
#define MTL_PV_DEC(pv) ({ int _retired = 0; if (!Contfound) { unsigned long _old = *(pv); \
  while (_old > 0) { \
    if (__sync_bool_compare_and_swap((pv), _old, _old - 1)) { \
      _retired = (_old == 1); break; } \
    _old = *(pv); } } _retired; })
/* match_flags hold the op that last printed a hash: true iff THIS thread
 * replaced a different op with its own, so two finders cannot both print.
 * Same macro as mdxfind.c. */
#define MF_TAKE(mf, op) ({ unsigned short _mo = *(volatile unsigned short *)(mf), \
  _mn = (unsigned short)(op); int _mw = 0; while (_mo != _mn) { \
    if (__sync_bool_compare_and_swap((mf), _mo, _mn)) { _mw = 1; break; } \
    _mo = *(volatile unsigned short *)(mf); } _mw; })

/* struct saltentry mirror. The original lives in mdxfind.c at line 2763;
 * gpu/gpujob_opencl.c carries a redeclaration at line 270 (same layout
 * minus the unused fields). We mirror the OpenCL twin's redeclaration
 * exactly so a future struct-layout drift is caught by build_salt_snapshot
 * touching the wrong fields. */
struct saltentry {
    char *salt;
    unsigned long *PV;
    int saltlen;
    char *hashsalt;
    int hashlen;
    uint32_t iter;  /* internal iteration count; see mdxfind.c:struct saltentry */
};

/* gpu_salt_judy(op): resolve the per-op salt Judy index.
 *
 * Phase 2d.7d HMAC siblings (5 ops): per
 * feedback_hmac_salt_judy_typeopt.md, the Metal port currently admits
 * ONLY HMAC families whose ALL ops have TYPEOPT_NEEDSALT:
 *   - JOB_HMAC_BLAKE2S (op=828): Typesalt
 *   - JOB_HMAC_STREEBOG256_KSALT (op=838): Typesalt
 *   - JOB_HMAC_STREEBOG256_KPASS (op=837): Typesalt  -- distinct from
 *     Families A-H KPASS which use Typesalt anyway; here KSALT also uses
 *     Typesalt because both have TYPEOPT_NEEDSALT (NOT NEEDUSER).
 *   - JOB_HMAC_STREEBOG512_KSALT (op=840): Typesalt
 *   - JOB_HMAC_STREEBOG512_KPASS (op=839): Typesalt
 *
 * All 5 ops route via the default Typesalt arm -- mirrors OpenCL twin
 * gpu/gpujob_opencl.c gpu_salt_judy() at line 215-229 where the same
 * five ops fall through to the default Typesalt arm (no explicit case).
 *
 * Future Phase 2d HMAC families whose KSALT/KPASS have TYPEOPT_NEEDUSER
 * (JOB_HMAC_MD5, JOB_HMAC_SHA1/224/256/384/512, JOB_HMAC_RMD160/320 KSALT
 * variants) will need an explicit Typeuser[op] case here -- but those
 * are NOT in Phase 2d.7d scope. Adding them later is mechanical: copy
 * the OpenCL twin's case list. */
static void *gpu_salt_judy(int op) {
    switch (op) {
        /* The eight user-keyed HMAC KSALT ops carry TYPEOPT_NEEDUSER: their
         * HMAC key lives in Typeuser[op], not Typesalt[op]. The OpenCL twin
         * has had these arms since the families shipped; Metal had none and
         * fell through to the Typesalt default, which is empty for them, so
         * the salt snapshot came back 0 and the op was never dispatched.
         * Reachable only now that mdxfind.c's admission guard lets them
         * through -- before that, this returned the right judy to a caller
         * the op never reached. */
        case JOB_HMAC_MD5:          /* e214 */
        case JOB_HMAC_SHA1:         /* e215 */
        case JOB_HMAC_SHA224:       /* e216 */
        case JOB_HMAC_SHA256:       /* e217 */
        case JOB_HMAC_SHA384:       /* e543 */
        case JOB_HMAC_SHA512:       /* e218 */
        case JOB_HMAC_RMD160:       /* e211 */
        case JOB_HMAC_RMD320:       /* e213 */
            return Typeuser ? Typeuser[op] : NULL;
        /* e1063 reads its users as its CPU arm does: TYPEUSER, else the -u
         * pool in UseridJudy, which -u fills without binding Typeuser. */
        case JOB_SHA1PASSUSERPASSUSER:
            return (Typeuser && Typeuser[op]) ? Typeuser[op] : (void *)UseridJudy;
    /* Future HMAC families with TYPEOPT_NEEDUSER (JOB_HMAC_MD5,
     * JOB_HMAC_SHA1, JOB_HMAC_SHA224, JOB_HMAC_SHA256, JOB_HMAC_SHA384,
     * JOB_HMAC_SHA512, JOB_HMAC_RMD160, JOB_HMAC_RMD320) will add
     * `case JOB_HMAC_<X>: return Typeuser ? Typeuser[op] : NULL;`
     * arms here when Metal ports admit them. Phase 2d.7d ships only
     * the Typesalt-routed HMAC siblings (BLAKE2S, STREEBOG-256, -512). */
    default:
        /* A generic hx walker type with a user channel takes its users as
         * the CPU's user arms do: TYPEUSER, else the -u pool. */
        if (gpu_hx_generic_channel(op) == 2)
            return (Typeuser && Typeuser[op]) ? Typeuser[op] : (void *)UseridJudy;
        return Typesalt ? Typesalt[op] : NULL;
    }
}

/* A walker op with a pepper packs one entry per salt and pepper, each 2
 * bytes longer (gpu_pack_pepper): size the pack arrays for it. */
static void gpu_pepper_bounds(int *cnt, int *bytes)
{
    Word_t op = 0;
    int rc;
    J1F(rc, Dohash, op);
    while (rc) {
        int pm = (op < JOB_DONE && gpu_hx_generic((int)op)) ? type_pepper_mode((int)op) : 0;
        if (pm) {
            long long n = 1, pb = 0, c, b;
            if (pm == 1) {
                const char *pp = type_pepper_list((int)op);
                n = 0;
                while ((unsigned char)*pp != 0xff) {
                    int pl = (signed char)*pp++;
                    if (pl <= 0) continue;
                    n++; pb += pl; pp += pl;
                }
            }
            c = (long long)Typesaltcnt[op] * n;
            b = (long long)Typesaltbytes[op] * n + (long long)Typesaltcnt[op] * (2 * n + pb);
            if (c > 0x7fffffffLL || b > 0x7fffffffLL) {
                fprintf(stderr, "FATAL %s:%d: %lld salt and pepper pairs (%lld bytes) for e%d "
                        "exceed the GPU snapshot\n", __FILE__, __LINE__, c, b, (int)op);
                exit(1);
            }
            if (c > *cnt) *cnt = (int)c;
            if (b > *bytes) *bytes = (int)b;
        }
        J1N(rc, Dohash, op);
    }
}

/* A user-keyed op snapshots its user Judy (gpu_salt_judy), and -u fills that
 * without counting into Typesaltcnt / Typesaltbytes: size the worker's salt
 * snapshot for every selected op's actual key set. Before this, more than
 * 1024 users overran saltsnap and the worker crashed (measured: e1063 on
 * dev3 with 2,911 users, 1.682 as well). */
static void gpu_user_snapshot_bounds(int *cnt, int *bytes)
{
    Word_t op = 0;
    int rc;
    char *k = (char *)malloc(MAXLINE + 1);
    if (!k) { fprintf(stderr, "FATAL %s:%d: out of memory\n", __FILE__, __LINE__); exit(1); }
    J1F(rc, Dohash, op);
    while (rc) {
        void *j = (op < JOB_DONE) ? gpu_salt_judy((int)op) : NULL;
        if (j && j != (Typesalt ? Typesalt[op] : NULL)) {
            Word_t *pv;
            int n = 0, b = 0;
            k[0] = 0;
            JSLF(pv, (Pvoid_t)j, (unsigned char *)k);
            while (pv) {
                n++;
                int kl = (int)strlen(k);
                b += kl + 1;    /* a decoded key is never longer */
                if (kl > _max_key_len) _max_key_len = kl;
                JSLN(pv, (Pvoid_t)j, (unsigned char *)k);
            }
            if (n > *cnt) *cnt = n;
            if (b > *bytes) *bytes = b;
        }
        J1N(rc, Dohash, op);
    }
    free(k);
}

/* Hash-salt snapshot selection -- Metal twin of gpujob_opencl.c's `use_hs`
 * (:917 and :929).  A few ops do not want the raw salt on the GPU: e367
 * MD5_MD5SALTMD5PASS's algo_mode 4 consumes hex32(md5(salt)), which the host
 * precomputes into Typehashsalt.  Metal hardcoded `use_hashsalt = 0` at all
 * three gpu_pack_salts_op sites and always called build_salt_snapshot, so the
 * kernel got raw salts and matched nothing -- GPU 0 / CPU 1, silently.
 *
 * For every other op metal_use_hashsalt() returns 0 and both helpers behave
 * exactly as the previous code did, so this is a no-op outside these four. */
static inline int metal_use_hashsalt(int op)
{
    /* A generic hx walker core hashes md5(salt) itself, from the raw salt. */
    return (op == JOB_MD5_MD5SALTMD5PASS ||
            op == JOB_SHA1_MD5_MD5SALTMD5PASS ||
            op == JOB_SHA1_MD5_MD5SALTMD5PASS_SALT ||
            op == JOB_SHA1_MD5PEPPER_MD5SALTMD5PASS) && !gpu_hx_generic(op);
}

/* GPU self-test (gpujob.h): set while the worker's test batch stands in for
 * a real one.  Its snapshot is the one salt or user the expectations were
 * computed with, counted by the worker's own nonzero PV: the real salt's may
 * already be 0, and gpu_pack_salts_op skips a found salt. */
static const struct selftest_op *mtl_st_cur;
static unsigned long mtl_st_pv = 1;

static inline int metal_build_snapshot(void *snap, char *pool, int op,
                                       char *tsalt)
{
    if (mtl_st_cur) {
        struct saltentry *e = (struct saltentry *)snap;
        if (!mtl_st_cur->keykind) return 0;
        e[0].salt = mtl_st_cur->key;
        e[0].saltlen = mtl_st_cur->keylen;
        e[0].PV = &mtl_st_pv;
        e[0].hashsalt = mtl_st_cur->hashsalt;
        e[0].hashlen = mtl_st_cur->hashlen;
        e[0].iter = 0;
        return 1;
    }
    if (metal_use_hashsalt(op) && Typehashsalt && Typehashsalt[op])
        return build_hashsalt_snapshot((struct saltentry *)snap, pool,
                                       Typehashsalt[op], tsalt, Printall);
    return build_salt_snapshot(snap, pool, gpu_salt_judy(op), tsalt, Printall);
}


/* gpu_compute_iter_sum: Metal twin of the same function in
 * gpu/gpujob_opencl.c. Computes the total internal iterations across
 * all packed salts for GPU Tothash accounting. See the OpenCL version
 * for full documentation. */
static uint64_t gpu_compute_iter_sum(int op, struct saltentry *saltsnap,
                                     int *pack_map, int nsalts_packed) {
    if (nsalts_packed <= 0) return 1;
    if (op == JOB_DESCRYPT)     return 25ULL * (uint64_t)nsalts_packed;
    if (op == JOB_MD5CRYPT)     return 1000ULL * (uint64_t)nsalts_packed;
    if (op == JOB_SHA1DRU)      return 1000000ULL * (uint64_t)nsalts_packed;
    uint64_t sum = 0;
    for (int i = 0; i < nsalts_packed; i++) {
        int si = pack_map[i];
        const char *s = saltsnap[si].salt;
        int sl = saltsnap[si].saltlen;
        uint32_t iter = 1;
        if (op == JOB_BCRYPT) {
            if (sl >= 6 && s[0] == '$' && s[2] == '$' && s[3] == '$') {
                int cost = (s[4] - '0') * 10 + (s[5] - '0');
                if (cost >= 4 && cost <= 31)
                    iter = 1u << cost;
            }
        } else if (op == JOB_PHPBB3) {
            if (sl >= 4) {
                int idx = i64hex[(unsigned char)s[3]];
                if (idx >= 7 && idx <= 30)
                    iter = 1u << idx;
            }
        } else if (op == JOB_SHA256CRYPT || op == JOB_SHA512CRYPT ||
                   op == JOB_SHA512CRYPTMD5) {
            iter = 5000;
            const char *p = s + 3;
            if (sl > 10 && strncmp(p, "rounds=", 7) == 0) {
                int n = atoi(p + 7);
                if (n >= 1000 && n <= 999999999)
                    iter = (uint32_t)n;
            }
        } else {
            iter = 1;
        }
        sum += (uint64_t)iter;
    }
    return sum;
}

/* A walker op with a pepper (type_pepper_mode): one packed entry per salt
 * and pepper, salt . pepper . pepper length (2 bytes LE), which the
 * generated core splits. pack_map still names the snapshot salt, so a hit
 * replays with the raw salt and the CPU arm confirms it over its own peppers. */
static int gpu_pack_one(char *salts_packed, uint32_t *soff, uint16_t *slen,
                        int *pack_map, int packed, uint32_t *gsp, int i,
                        const char *s, int sl, const char *p, int pl)
{
    int tl = sl + pl + 2;
    if ((uint64_t)*gsp + (uint64_t)tl > (uint64_t)GPU_SALT_PACK_MAX || tl > 65535) {
        fprintf(stderr, "FATAL: %s:%d gpu_pack_one: packed salt and pepper of %d bytes "
                "at offset %u exceed GPU_SALT_PACK_MAX (%u) or the 16-bit length\n",
                __FILE__, __LINE__, tl, (unsigned)*gsp, (unsigned)GPU_SALT_PACK_MAX);
        exit(1);
    }
    soff[packed] = *gsp;
    slen[packed] = (uint16_t)tl;
    pack_map[packed] = i;
    memcpy(salts_packed + *gsp, s, sl);
    memcpy(salts_packed + *gsp + sl, p, pl);
    salts_packed[*gsp + sl + pl] = (char)(pl & 255);
    salts_packed[*gsp + sl + pl + 1] = (char)(pl >> 8);
    *gsp += tl;
    return packed + 1;
}

static int gpu_pack_pepper(struct saltentry *saltsnap, int nsalts,
                           char *salts_packed, uint32_t *soff, uint16_t *slen,
                           int *pack_map, int op, int pm)
{
    int packed = 0;
    uint32_t gsp = 0;
    const char *list = pm == 1 ? type_pepper_list(op) : NULL;
    for (int i = 0; i < nsalts; i++) {
        const char *s = saltsnap[i].salt;
        int sl = saltsnap[i].saltlen;
        if (!Printall && *saltsnap[i].PV == 0) continue;
        if (pm == 1) {
            /* the CPU arms' walk: a 0 length is skipped, 0xff ends it */
            const char *pp = list;
            while ((unsigned char)*pp != 0xff) {
                int pl = (signed char)*pp++;
                if (pl <= 0) continue;
                packed = gpu_pack_one(salts_packed, soff, slen, pack_map, packed, &gsp,
                                      i, s, sl, pp, pl);
                pp += pl;
            }
        } else {
            /* the pepper is the salt after its first space (2) or colon (3);
             * the colon form needs one, as its CPU arm does */
            const char *sep = memchr(s, pm == 2 ? ' ' : ':', sl);
            int kl = sep ? (int)(sep - s) : sl;
            if (!sep && pm == 3) continue;
            packed = gpu_pack_one(salts_packed, soff, slen, pack_map, packed, &gsp,
                                  i, s, kl, sep ? sep + 1 : s + sl, sep ? sl - kl - 1 : 0);
        }
    }
    return packed;
}

/* gpu_pack_salts_op: Metal twin of the static helper in
 * gpu/gpujob_opencl.c at line 541. Packs a salt-snapshot into the
 * contiguous wire format (concatenated bytes + uint32 offsets + uint16
 * lengths + per-pack-slot back-map). Phase 2c drops the DESCRYPT
 * filter and the hashsalt branch — neither is reachable for JOB_MD5SALT
 * (the only op gated on by use_salt in 2c). Future Phase 2d siblings
 * needing those filters extend this fn alongside gpu_op_category. */
static int gpu_pack_salts_op(struct saltentry *saltsnap, int nsalts,
                             char *salts_packed, uint32_t *soff,
                             uint16_t *slen, int *pack_map,
                             int use_hashsalt, int op) {
    int packed = 0;
    int pm = (op > 0 && gpu_hx_generic(op)) ? type_pepper_mode(op) : 0;
    if (pm)
        return gpu_pack_pepper(saltsnap, nsalts, salts_packed, soff, slen, pack_map, op, pm);
    uint32_t gsp = 0;
    for (int i = 0; i < nsalts; i++) {
        if (!Printall && *saltsnap[i].PV == 0) continue;
        char *s = (use_hashsalt && saltsnap[i].hashsalt) ?
                  saltsnap[i].hashsalt : saltsnap[i].salt;
        int sl = (use_hashsalt && saltsnap[i].hashsalt) ?
                  32 : saltsnap[i].saltlen;
        if ((uint64_t)gsp + (uint64_t)sl > (uint64_t)GPU_SALT_PACK_MAX) {
            fprintf(stderr,
                "FATAL: %s:%d gpu_pack_salts_op: packed salt bytes would exceed "
                "GPU_SALT_PACK_MAX (%u). Salt %d of %d needs %d bytes at offset "
                "%u. The offset array is uint32 and the same counter is the "
                "memcpy destination, so continuing would overwrite already-packed "
                "salts and index the wrong salt data -- silently, exit 0, every "
                "affected digest wrong. packed=%d\n",
                __FILE__, __LINE__, (unsigned)GPU_SALT_PACK_MAX,
                i, nsalts, sl, (unsigned)gsp, packed);
            exit(1);
        }
        soff[packed]     = gsp;
        slen[packed]     = sl;
        pack_map[packed] = i;
        memcpy(salts_packed + gsp, s, sl);
        gsp += sl;
        packed++;
    }
    return packed;
}

/* Pre-existing overflow-preload flag; declared int in gpujob_opencl.c.
 * Phase 2a doesn't separately load overflow (the OpenCL twin's
 * load_overflow() pumps a JudyL of unmatched hashes into
 * gpu_opencl_set_overflow; the Metal analog isn't exercised in Phase 2a
 * because the 2a smoke uses a 1k-hash compact with no overflow chain).
 * We keep the flag for compile-symmetry with mdxfind.c's overflow gate. */
int gpu_overflow_preloaded = 0;

/* ---- Trace-channel placeholders (memo §4 reshape) ----
 *
 * The OpenCL twin has MDXFIND_DISPATCH_TRACE / MDXFIND_PIPE_TRACE env
 * hooks for per-dispatch CSV logging. Phase 2a defers these. A
 * MDXFIND_METAL_TRACE env hook (memo §5) may be added in Phase 2c if
 * useful — for now the worker doesn't emit per-dispatch lines.
 */

/* ---- Time helper ---- */
static uint64_t gpu_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)(ts.tv_nsec / 1000);
}

/* ---- GPU work queue + free pools ----
 *
 * Layout mirrors gpujob_opencl.c lines 279-285 exactly; single device
 * collapses _gpujob_count to 1 + n_workers to 1, but the two-pool
 * (legacy + rules) structure is preserved so the slot_kind discriminator
 * still routes returns correctly. */
struct jobg *GPUWorkHead;
struct jobg **GPUWorkTail;
lock *GPUWorkWaiting;

struct jobg *GPULegacyFreeHead;
struct jobg **GPULegacyFreeTail;
lock *GPULegacyFreeWaiting;

struct jobg *GPURulesFreeHead;
struct jobg **GPURulesFreeTail;
lock *GPURulesFreeWaiting;

static int _gpujob_ready    = 0;
static int _num_legacy_jobg = 0;
static int _num_rules_jobg  = 0;
static int _gpu_batch_max   = GPUBATCH_RULE_MAX;
static thread *_worker      = NULL;

/* Per-device counters (single device — index 0 only). */
static uint64_t _gpu_words         = 0;
static uint64_t _gpu_rules_hashes  = 0;
static uint64_t _gpu_hits          = 0;
static uint64_t _gpu_batches       = 0;
static uint64_t _gpu_busy_us       = 0;
static uint64_t _gpu_first_us      = 0;
static uint64_t _gpu_last_us       = 0;

/* ---- gpujob_overflow_preload_all ----
 *
 * Phase 2a-final: walk JudyL OverflowHash + upload to GPU via
 * gpu_metal_set_overflow. Port of gpujob_opencl.c:582-637 (load_overflow).
 * Single-device on Metal so the per-device loop collapses to one call. */
extern void *OverflowHash;

void gpujob_overflow_preload_all(void) {
    if (gpu_overflow_preloaded) return;
    gpu_overflow_preloaded = 1;
    if (!OverflowHash) return;

    /* First pass: count entries + total padded bytes. Sub-128-bit entries
     * are zero-padded to 16 bytes so the GPU 4xuint32 probe doesn't spill
     * into the next entry — same fix as gpujob_opencl.c:592-606. */
    int ocnt = 0;
    size_t obytes = 0;
    Word_t okey = 0;
    Word_t *OPV = (Word_t *)JudyLFirst(OverflowHash, &okey, NULL);
    while (OPV) {
        struct Hashchain *chain = (struct Hashchain *)(*OPV);
        while (chain) {
            int pad_len = chain->len < 16 ? 16 : chain->len;
            ocnt++;
            obytes += pad_len;
            chain = chain->next;
        }
        OPV = (Word_t *)JudyLNext(OverflowHash, &okey, NULL);
    }
    if (ocnt == 0) return;

    uint64_t      *okeys    = (uint64_t *)malloc(ocnt * sizeof(uint64_t));
    unsigned char *ohashes  = (unsigned char *)malloc(obytes + 16);
    uint32_t      *ooffsets = (uint32_t *)malloc(ocnt * sizeof(uint32_t));
    uint16_t      *olengths = (uint16_t *)malloc(ocnt * sizeof(uint16_t));
    if (!okeys || !ohashes || !ooffsets || !olengths) {
        free(okeys); free(ohashes); free(ooffsets); free(olengths);
        fprintf(stderr, "Metal: overflow preload malloc failed (ocnt=%d)\n", ocnt);
        return;
    }
    memset(ohashes, 0, obytes + 16);

    /* Second pass: pack. */
    int oi = 0;
    uint32_t opos = 0;
    okey = 0;
    OPV = (Word_t *)JudyLFirst(OverflowHash, &okey, NULL);
    while (OPV) {
        struct Hashchain *chain = (struct Hashchain *)(*OPV);
        while (chain) {
            int pad_len = chain->len < 16 ? 16 : chain->len;
            okeys[oi]    = okey;
            ooffsets[oi] = opos;
            olengths[oi] = chain->len;
            memcpy(ohashes + opos, &okey, 8);
            if (chain->len > 8)
                memcpy(ohashes + opos + 8, chain->hash, chain->len - 8);
            opos += pad_len;
            oi++;
            chain = chain->next;
        }
        OPV = (Word_t *)JudyLNext(OverflowHash, &okey, NULL);
    }

    gpu_metal_set_overflow(0, okeys, ohashes, ooffsets, olengths, ocnt);
    GPU_DEBUG_FPRINTF(stderr, "Metal: overflow preload (%d entries, %zu bytes) uploaded\n",
            ocnt, obytes);
    free(okeys); free(ohashes); free(ooffsets); free(olengths);
}

/* ---- Free-pool helpers ---- */

static struct jobg *_gpujob_get_free_kind(char *filename, unsigned long long startline,
                                          enum jobg_kind kind) {
    (void)filename;
    (void)startline;

    if (MDXpause) {
        __sync_fetch_and_add(&MDXpaused_count, 1);
        while (MDXpause) sleep(2);
        __sync_fetch_and_sub(&MDXpaused_count, 1);
    }
    {
        lock *waiter           = (kind == JOBG_KIND_RULES) ? GPURulesFreeWaiting  : GPULegacyFreeWaiting;
        struct jobg **headp    = (kind == JOBG_KIND_RULES) ? &GPURulesFreeHead    : &GPULegacyFreeHead;
        struct jobg ***tailpp  = (kind == JOBG_KIND_RULES) ? &GPURulesFreeTail    : &GPULegacyFreeTail;
        possess(waiter);
        __sync_fetch_and_add(&MDXpaused_count, 1);
        wait_for(waiter, NOT_TO_BE, 0);
        __sync_fetch_and_sub(&MDXpaused_count, 1);
        struct jobg *g = *headp;
        *headp = g->next;
        g->next = NULL;
        if (*headp == NULL)
            *tailpp = headp;
        twist(waiter, BY, -1);
        g->count = 0;
        g->passbuf_pos = 0;
        g->t_acquired = gpu_now_us();
        return g;
    }
}

struct jobg *gpujob_get_free(char *filename, unsigned long long startline) {
    return _gpujob_get_free_kind(filename, startline, JOBG_KIND_LEGACY);
}

struct jobg *gpujob_get_free_rules(char *filename, unsigned long long startline) {
    if (_num_rules_jobg == 0) return NULL;
    return _gpujob_get_free_kind(filename, startline, JOBG_KIND_RULES);
}

struct jobg *gpujob_try_get_free(void) {
    if (!_gpujob_ready) return NULL;
    possess(GPULegacyFreeWaiting);
    if (peek_lock(GPULegacyFreeWaiting) == 0) {
        release(GPULegacyFreeWaiting);
        return NULL;
    }
    struct jobg *g = GPULegacyFreeHead;
    GPULegacyFreeHead = g->next;
    g->next = NULL;
    if (GPULegacyFreeHead == NULL)
        GPULegacyFreeTail = &GPULegacyFreeHead;
    twist(GPULegacyFreeWaiting, BY, -1);
    g->count = 0;
    g->passbuf_pos = 0;
    return g;
}

void gpujob_submit(struct jobg *g) {
    g->t_added = gpu_now_us();
    g->next = NULL;
    possess(GPUWorkWaiting);
    *GPUWorkTail = g;
    GPUWorkTail = &(g->next);
    twist(GPUWorkWaiting, BY, +1);
}

void gpujob_return_free(struct jobg *g) {
    g->next = NULL;
    g->count = 0;
    g->passbuf_pos = 0;
    g->packed = 0;
    g->packed_count = 0;
    g->packed_pos = 0;
    g->rules_engine = 0;
    g->bf_chunk = 0;
    g->bf_mask_start = 0;
    g->bf_offset_per_word = 0;
    g->bf_num_masks = 0;
    g->bf_inner_iter = 0;
    g->bf_fast_eligible = 0;
    if (g->slot_kind == JOBG_KIND_RULES) {
        possess(GPURulesFreeWaiting);
        if (GPURulesFreeTail) {
            *GPURulesFreeTail = g;
            GPURulesFreeTail = &(g->next);
        } else {
            GPURulesFreeHead = g;
            GPURulesFreeTail = &(g->next);
        }
        twist(GPURulesFreeWaiting, BY, +1);
    } else {
        possess(GPULegacyFreeWaiting);
        if (GPULegacyFreeTail) {
            *GPULegacyFreeTail = g;
            GPULegacyFreeTail = &(g->next);
        } else {
            GPULegacyFreeHead = g;
            GPULegacyFreeTail = &(g->next);
        }
        twist(GPULegacyFreeWaiting, BY, +1);
    }
}

/* Heartbeat + async BF entry points (gpu_metal.m). */
extern int gpu_metal_bf_fast_submit(int dev_idx, int op, uint32_t num_words,
    uint64_t mask_start, uint32_t mask_offset_per_word, uint32_t bf_num_masks,
    uint32_t inner_iter);
extern uint32_t *gpu_metal_bf_fast_collect(int slot, int *nhits_out);
extern uint64_t gpu_metal_bf_fast_last_us(void);

/* ---- Dedicated hit replay for the ASYNC brute-force fast path ----
 *
 * The async BF pipeline (gpu_metal.m) collects a chunk DIFFERENT from the one
 * the worker-loop body just packed, so it cannot reuse the in-body canonical
 * replay: that block reads packing-phase locals and is nested past local
 * initializers a jump would skip.  This is a FAITHFUL SUBSET of that canonical
 * replay for exactly the shape gpu_metal_bf_fast_submit admits -- UNSALTED, one
 * synthetic no-rule pass (gpu_rule_count == 1, ridx == 0, empty word, no
 * applyrule), no mask PREPEND, no `-a` dot axis -- so the candidate is the
 * APPEND-mask string alone.  Every surviving line mirrors the canonical decode
 * (combined_ridx divmod, mask_idx_abs = bf_mask_start + widx*offset + local,
 * append-char decode via gpu_mask_charsets_host, checkhash at the op's hexlen,
 * the same Tothash accounting).  Equivalence is VALIDATED by diffing async-on
 * vs async-off (synchronous path) recovered sets on the same workload; a future
 * parity-correct form would extract the canonical replay into one function both
 * paths call.  Preconditions are GUARANTEED by submit's eligibility test and
 * re-checked here: a violation is a wiring bug, fatal rather than a silent wrong
 * answer. */
static void metal_bf_replay(struct jobg *g, uint32_t *hits, int nhits,
                            struct job *sjob, union HashU *curin,
                            uint64_t *p_hashcnt, uint64_t *p_found)
{
    if (gpu_mask_n_prepend != 0 || gpu_dispatch_dot_base[0] != 0ull
        || gpu_rule_count != 1 || gpu_mask_n_append < 1) {
        char _hn[256];
        if (gethostname(_hn, sizeof(_hn)) != 0) _hn[0] = 0;
        _hn[sizeof(_hn) - 1] = 0;
        fprintf(stderr,
            "FATAL %s:%d metal_bf_replay: preconditions violated "
            "(n_prepend=%d dot_base=%llu rule_count=%d n_append=%d op=%d) on %s "
            "-- the async BF path was handed a shape it cannot replay\n",
            __FILE__, __LINE__, gpu_mask_n_prepend,
            (unsigned long long)gpu_dispatch_dot_base[0], gpu_rule_count,
            gpu_mask_n_append, g->op, _hn[0] ? _hn : "(unknown)");
        exit(1);
    }

    /* The synchronous body sets these per batch; the async path never runs
     * it, so without this checkhash labels the hit with whatever op the last
     * synchronous batch (e.g. another type's self-test) left behind. */
    sjob->op        = g->op;
    sjob->flags     = g->flags;
    sjob->filename  = g->filename;
    sjob->doneprint = g->doneprint;
    sjob->found     = (unsigned int *)p_found;

    if (hits && nhits > 0) {
        int stored = nhits;   /* every hit the collect returned */
        int hexlen = metal_gpu_hash_words(g->op) * 8;
        uint64_t mask_size = (gpu_dispatch_mask_size[0] > 0)
                           ? gpu_dispatch_mask_size[0] : 1ull;
        int napp = gpu_mask_n_append;
        if (napp > 32) napp = 32;
        /* npre == 0, so mask_idx_abs decodes entirely into the append axis. */
        uint64_t append_combos = 1ull;
        for (int j = 0; j < napp; j++) {
            int sz = MASK_WIRE_SZ(gpu_mask_sizes[j]);
            if (sz <= 0) sz = 1;
            append_combos *= (uint64_t)sz;
        }
        if (append_combos == 0ull) append_combos = 1ull;

        for (int h = 0; h < stored; h++) {
            uint32_t *entry        = hits + h * GPU_HIT_STRIDE;
            uint32_t widx          = entry[0];
            uint32_t combined_ridx = entry[1];
            int      iter_num      = (int)entry[2];

            uint32_t mask_idx = (uint32_t)((uint64_t)combined_ridx % mask_size);
            uint32_t ridx     = (uint32_t)((uint64_t)combined_ridx / mask_size);
            if (widx >= g->packed_count) continue;
            if (ridx != 0u) continue;     /* BF: only the synthetic no-rule pass */

            int hw = metal_gpu_hash_words(g->op);
            if (hw > 16) hw = 16;
            for (int w = 0; w < hw; w++) curin->i[w] = entry[3 + w];

            uint64_t mask_idx_abs = (uint64_t)g->bf_mask_start
                + (uint64_t)widx * (uint64_t)g->bf_offset_per_word
                + (uint64_t)mask_idx;
            uint64_t append_idx = mask_idx_abs % append_combos;

            char append_chars[32];
            {
                uint64_t remaining = append_idx;
                for (int k = 0; k < napp; k++) {
                    int i   = napp - 1 - k;
                    int sz  = MASK_WIRE_SZ(gpu_mask_sizes[i]);
                    if (sz <= 0) sz = 1;
                    int pidx = (int)(remaining % (uint64_t)sz);
                    remaining /= (uint64_t)sz;
                    append_chars[i] = (char)gpu_mask_charsets_host[i][pidx];
                }
            }
            /* Empty word (BF synthetic pass): candidate is the append chars. */
            for (int i = 0; i < napp; i++) sjob->line[i] = append_chars[i];
            sjob->line[napp] = 0;
            sjob->clen       = napp;
            sjob->pass       = sjob->line;
            sjob->Ruleindex  = 0;

            checkhash(curin, hexlen, iter_num, sjob);
        }

        if (sjob->outlen > 0) {
            fwrite(sjob->outbuf, sjob->outlen, 1, stdout);
            fflush(stdout);
            sjob->outlen = 0;
        }
    }

    /* Hash accounting for this chunk's slice (mirror of the in-body tail:
     * packed_count * rule_count * mask_size * iter(1) * Maxiter). */
    uint64_t mask_acct = (gpu_dispatch_mask_size[0] > 0)
        ? gpu_dispatch_mask_size[0]
        : ((g->bf_num_masks > 0u) ? (uint64_t)g->bf_num_masks : 1ull);
    uint64_t per = (uint64_t)g->packed_count *
                   (uint64_t)(gpu_rule_count > 0 ? gpu_rule_count : 1) *
                   mask_acct * 1ull * (uint64_t)Maxiter;
    *p_hashcnt += per;
    /* GPU[0] summary telemetry: the async path does not run through the
     * synchronous dispatch that normally fills these, so update them here. */
    _gpu_rules_hashes += per;
    _gpu_busy_us      += gpu_metal_bf_fast_last_us();
    if (_gpu_first_us == 0) _gpu_first_us = gpu_now_us();
    _gpu_last_us = gpu_now_us();
    if (*p_hashcnt > 10000000 || *p_found > 0) {
        atomic_fetch_add(&Tothash, *p_hashcnt);
        atomic_fetch_add(&Totfound, *p_found);
        *p_hashcnt = 0;
        *p_found = 0;
    }
}

/* Reset a jobg's per-batch fields and return it to its origin free list.
 * Identical to the body of the `return_jobg:` label (minus the self-test
 * restore, which never applies to an async BF chunk), so the async BF path
 * can return a chunk DIFFERENT from the one the loop body popped. */
static void metal_bf_return_jobg(struct jobg *g)
{
    g->next = NULL;
    g->count = 0;
    g->passbuf_pos = 0;
    g->word_stride = 0;
    g->packed = 0;
    g->packed_count = 0;
    g->packed_pos = 0;
    g->rules_engine = 0;
    g->bf_chunk = 0;
    g->bf_mask_start = 0;
    g->bf_offset_per_word = 0;
    g->bf_num_masks = 0;
    g->bf_inner_iter = 0;
    g->bf_fast_eligible = 0;
    if (g->slot_kind == JOBG_KIND_RULES) {
        possess(GPURulesFreeWaiting);
        if (GPURulesFreeTail) {
            *GPURulesFreeTail = g;
            GPURulesFreeTail = &(g->next);
        } else {
            GPURulesFreeHead = g;
            GPURulesFreeTail = &(g->next);
        }
        twist(GPURulesFreeWaiting, BY, +1);
    } else {
        possess(GPULegacyFreeWaiting);
        if (GPULegacyFreeTail) {
            *GPULegacyFreeTail = g;
            GPULegacyFreeTail = &(g->next);
        } else {
            GPULegacyFreeHead = g;
            GPULegacyFreeTail = &(g->next);
        }
        twist(GPULegacyFreeWaiting, BY, +1);
    }
}

/* ---- Worker thread ----
 *
 * Single worker (Metal is single-device Phase 2a). The slot's
 * gpu_metal_dispatch_md5_rules call blocks via
 * `[commandBuffer waitUntilCompleted]` inside the gpu_metal.m
 * implementation (memo §4 OpenCL clFinish analog), so we don't need
 * any extra synchronization at this layer.
 *
 * `slot` argument is unused (single device — mirrors OpenCL twin's
 * my_slot=int parameter passed via launch but kept here for signature
 * compatibility with launch's payload contract). */
static void gpujob_metal_worker(void *arg) {
    (void)arg;
    union HashU curin;
    struct job synthetic_job;
    char *outbuf = (char *)malloc_lock(OUTBUFSIZE + 1024, "gpujob_metal");
    uint64_t hashcnt = 0, found = 0;

    memset(&synthetic_job, 0, sizeof(synthetic_job));
    synthetic_job.outbuf = outbuf;

    /* Phase 2c row 18: per-worker salt-snapshot scratch buffers. Mirrors
     * gpu/gpujob_opencl.c lines 682-694 exactly. Sized to the maximums
     * computed at gpujob_init time (_max_salt_count / _max_salt_bytes).
     * Phase 2c has one worker; multi-worker phases will replicate this
     * block per thread. */
    struct saltentry *saltsnap =
        (struct saltentry *)malloc_lock(
            (size_t)_max_salt_count * sizeof(struct saltentry), "saltentry");
    char *saltpool =
        (char *)malloc_lock(_max_salt_bytes + 16, "saltpool");
    size_t sp_size = _max_salt_bytes + 4096;
    if ((size_t)_max_salt_count * 32 + 4096 > sp_size)
        sp_size = (size_t)_max_salt_count * 32 + 4096;
    char *salts_packed = (char *)malloc_lock(sp_size, "salts_packed");
    uint32_t *soff =
        (uint32_t *)malloc_lock(_max_salt_count * sizeof(uint32_t), "gpujob_metal");
    uint16_t *slen =
        (uint16_t *)malloc_lock(_max_salt_count * sizeof(uint16_t), "gpujob_metal");
    int *pack_map =
        (int *)malloc_lock(_max_salt_count * sizeof(int), "gpujob_metal");
    int nsalts = 0;
    int nsalts_packed = 0;
    int current_op = -1;
    int batch_count = 0;
    /* Phase 2g 2026-05-18: hybrid salt-refresh trigger counters. Refresh
     * fires on (batch_count >= 10) OR (>=5% of salts retired since the
     * last refresh). Counter is bumped by MTL_PV_DEC's 1->0 transition
     * return value at each hit-replay site. Resets to 0 at each refresh
     * along with batch_count. Per-worker scope (single-thread Metal). */
    int _salts_at_last_refresh    = 0;
    int _salts_retired_since_refresh = 0;
    /* JSLF/JSLN write each whole key into tsalt, so it is sized from the
     * longest key measured, never a fixed stack array: a longer salt
     * overran the old one and corrupted the worker. */
    size_t tsalt_sz = (size_t)(_max_key_len > 4096 ? _max_key_len : 4096) + 16;
    char *tsalt = (char *)malloc_lock(tsalt_sz, "tsalt");
    tsalt[0] = 0;
    /* GPU self-test: st_slot stands in for the real batch st_real. */
    struct jobg *st_slot = (struct jobg *)calloc(1, sizeof(struct jobg));
    struct jobg *st_real = NULL;
    int st_dispatched = 0;
    uint64_t st_tel[7];
    if (!st_slot) {
        fprintf(stderr, "FATAL %s:%d: out of memory for the GPU self-test slot\n",
                __FILE__, __LINE__);
        exit(1);
    }

    /* Async brute-force in-flight FIFO (see gpu_metal.m's async BF ring).  A
     * BF-fast chunk is submitted without waiting and parked here with its
     * jobg; the oldest is collected + replayed + returned once BF_INFLIGHT
     * chunks are outstanding, so >=2 command buffers stay queued on the GPU
     * and the discrete-AMD clock governor never sees it idle.  Capacity is
     * one past the ring depth so a full ring always has a free FIFO cell. */
#define BF_INFLIGHT 3            /* == METAL_BF_RING in gpu_metal.m */
#define BF_FIFO_CAP (BF_INFLIGHT + 1)
    int           bf_fifo_slot[BF_FIFO_CAP];
    struct jobg  *bf_fifo_g[BF_FIFO_CAP];
    int           bf_fifo_head = 0, bf_fifo_count = 0;

    while (1) {
        possess(GPUWorkWaiting);
        /* If no new work is queued but BF chunks are still in flight, DRAIN the
         * oldest (collect + replay + return) rather than block.  Without this a
         * run that produced fewer than BF_INFLIGHT chunks -- the common 1-2
         * chunk case -- would park those chunks in the ring forever (the
         * steady-state collect only fires at count==BF_INFLIGHT), and the
         * producer would wait on bf_chunks_done that never advances: a
         * deadlock.  peek_lock needs the lock possessed, which it is. */
        if (bf_fifo_count > 0 && peek_lock(GPUWorkWaiting) == 0) {
            twist(GPUWorkWaiting, BY, 0);   /* release possession, count unchanged */
            int          cslot = bf_fifo_slot[bf_fifo_head];
            struct jobg *cg    = bf_fifo_g[bf_fifo_head];
            bf_fifo_head = (bf_fifo_head + 1) % BF_FIFO_CAP;
            bf_fifo_count--;
            int cn = 0;
            uint32_t *ch = gpu_metal_bf_fast_collect(cslot, &cn);
            _gpu_words += cg->packed_count;
            if (cn > 0) _gpu_hits += (uint64_t)cn;
            _gpu_batches++;
            metal_bf_replay(cg, ch, cn, &synthetic_job, &curin, &hashcnt, &found);
            metal_bf_return_jobg(cg);
            continue;
        }
        wait_for(GPUWorkWaiting, NOT_TO_BE, 0);
        struct jobg *g = GPUWorkHead;
        GPUWorkHead = g->next;
        if (GPUWorkHead == NULL)
            GPUWorkTail = &GPUWorkHead;
        twist(GPUWorkWaiting, BY, -1);

        g->t_dispatched = gpu_now_us();

        /* --- Sentinel handling --- */
        if (g->op == 2000) {
            /* Drain every outstanding async BF chunk (collect + replay +
             * return) before shutting the worker down. */
            while (bf_fifo_count > 0) {
                int          cslot = bf_fifo_slot[bf_fifo_head];
                struct jobg *cg    = bf_fifo_g[bf_fifo_head];
                bf_fifo_head = (bf_fifo_head + 1) % BF_FIFO_CAP;
                bf_fifo_count--;
                int cn = 0;
                uint32_t *ch = gpu_metal_bf_fast_collect(cslot, &cn);
                _gpu_words += cg->packed_count;
                if (cn > 0) _gpu_hits += (uint64_t)cn;
                _gpu_batches++;
                metal_bf_replay(cg, ch, cn, &synthetic_job, &curin,
                                &hashcnt, &found);
                metal_bf_return_jobg(cg);
            }
            g->next = NULL;
            if (g->slot_kind == JOBG_KIND_RULES) {
                possess(GPURulesFreeWaiting);
                if (GPURulesFreeTail) {
                    *GPURulesFreeTail = g;
                    GPURulesFreeTail = &(g->next);
                } else {
                    GPURulesFreeHead = g;
                    GPURulesFreeTail = &(g->next);
                }
                twist(GPURulesFreeWaiting, BY, +1);
            } else {
                possess(GPULegacyFreeWaiting);
                if (GPULegacyFreeTail) {
                    *GPULegacyFreeTail = g;
                    GPULegacyFreeTail = &(g->next);
                } else {
                    GPULegacyFreeHead = g;
                    GPULegacyFreeTail = &(g->next);
                }
                twist(GPULegacyFreeWaiting, BY, +1);
            }
            break;
        }

        /* First batch of this type: run the self-test through this same
         * body first.  The real batch waits in st_real; return_jobg puts it
         * back and comes here again. */
st_resume:
        if (!mtl_st_cur) {
            const struct selftest_op *st = selftest_due(0, g->op, g);
            if (st) {
                mtl_st_cur = st;
                st_real = g;
                st_dispatched = 0;
                selftest_jobg(st, st_slot, g);
                g = st_slot;
                gpu_metal_selftest_begin(0, st->cfp, st->cidx,
                    SELFTEST_SLOTS, SELFTEST_SLOTS - 1,
                    st->hbuf, st->hbuf_used, st->hoff, (size_t)st->nexp, st->hlen);
                current_op = -1;        /* upload the test's salt */
                nsalts_packed = 0;
                st_tel[0] = _gpu_words;   st_tel[1] = _gpu_rules_hashes;
                st_tel[2] = _gpu_hits;    st_tel[3] = _gpu_batches;
                st_tel[4] = _gpu_busy_us; st_tel[5] = _gpu_first_us;
                st_tel[6] = _gpu_last_us;
            }
        }

        int nhits = 0;
        uint32_t *hits = NULL;

        if (g->count == 0 && !g->packed) goto return_jobg;

        /* ---- Async brute-force fast-path routing ----
         * Submit an eligible unsalted BF chunk WITHOUT waiting and park it in
         * the in-flight FIFO; collect + replay + return the oldest once
         * BF_INFLIGHT are outstanding, so >=2 command buffers stay queued and
         * the discrete-AMD clock governor never parks the card.  A chunk the
         * fast path cannot serve (-1) falls through to the synchronous body
         * below unchanged.  Not during the self-test (it runs synchronously). */
        if (!mtl_st_cur && g->bf_chunk) {
            int bslot = gpu_metal_bf_fast_submit(0, g->op, g->packed_count,
                            g->bf_mask_start, g->bf_offset_per_word,
                            g->bf_num_masks, g->bf_inner_iter);
            if (bslot == -2) {
                /* Ring full (defensive -- the target-depth collect below
                 * normally frees a slot first): drain the oldest, then retry. */
                int          cslot = bf_fifo_slot[bf_fifo_head];
                struct jobg *cg    = bf_fifo_g[bf_fifo_head];
                bf_fifo_head = (bf_fifo_head + 1) % BF_FIFO_CAP;
                bf_fifo_count--;
                int cn = 0;
                uint32_t *ch = gpu_metal_bf_fast_collect(cslot, &cn);
                _gpu_words += cg->packed_count;
                if (cn > 0) _gpu_hits += (uint64_t)cn;
                _gpu_batches++;
                metal_bf_replay(cg, ch, cn, &synthetic_job, &curin,
                                &hashcnt, &found);
                metal_bf_return_jobg(cg);
                bslot = gpu_metal_bf_fast_submit(0, g->op, g->packed_count,
                            g->bf_mask_start, g->bf_offset_per_word,
                            g->bf_num_masks, g->bf_inner_iter);
            }
            if (bslot >= 0) {
                int tail = (bf_fifo_head + bf_fifo_count) % BF_FIFO_CAP;
                bf_fifo_slot[tail] = bslot;
                bf_fifo_g[tail]    = g;
                bf_fifo_count++;
                if (bf_fifo_count < BF_INFLIGHT)
                    continue;   /* keep filling the pipe before collecting */
                /* At target depth: collect the oldest, replay it, return it. */
                int          cslot = bf_fifo_slot[bf_fifo_head];
                struct jobg *cg    = bf_fifo_g[bf_fifo_head];
                bf_fifo_head = (bf_fifo_head + 1) % BF_FIFO_CAP;
                bf_fifo_count--;
                int cn = 0;
                uint32_t *ch = gpu_metal_bf_fast_collect(cslot, &cn);
                _gpu_words += cg->packed_count;
                if (cn > 0) _gpu_hits += (uint64_t)cn;
                _gpu_batches++;
                metal_bf_replay(cg, ch, cn, &synthetic_job, &curin,
                                &hashcnt, &found);
                metal_bf_return_jobg(cg);
                continue;
            }
            /* bslot == -1: not bf_fast-eligible; fall through to the
             * synchronous dispatch body below. */
        }

        synthetic_job.op = g->op;
        synthetic_job.flags = g->flags;
        synthetic_job.filename = g->filename;
        synthetic_job.doneprint = g->doneprint;
        synthetic_job.found = (unsigned int *)&found;
        synthetic_job.outlen = 0;

        /* Phase 2c row 19: salt-snapshot + pack + upload. Mirrors
         * gpu/gpujob_opencl.c lines 757-847 (with the multi-axis salt-
         * judy / hashsalt / KSALT switch collapsed for Phase 2c -- only
         * JOB_MD5SALT routes through here, default Typesalt arm). The
         * trigger fires when op_cat == GPU_CAT_MASK AND
         * gpu_salt_judy(op) != NULL (mirrors gpujob_opencl.c:768).
         *
         * Refresh policy: rebuild on op change OR after 10 batches
         * (matches OpenCL twin behaviour). For Phase 2c with -i 1
         * (Maxiter=1, no iteration loop) salt_refresh is never set, so
         * the refresh-after-N-batches branch is the active recycler.
         */
        int op_cat = gpu_op_category(g->op);
        int needs_salt_snapshot =
            (op_cat == GPU_CAT_MASK && gpu_salt_judy(g->op) != NULL);

        if (needs_salt_snapshot) {
            batch_count++;
            /* Phase 2g hybrid refresh trigger: fire on op change, every 10
             * batches (existing cadence), OR when >= 5% of the last-uploaded
             * snapshot has retired (MTL_PV_DEC 1->0 transitions counted at
             * hit-replay sites). The retirement test uses int*20 >= total to
             * avoid float; 5% catches late-game salt churn where the 10-batch
             * cadence would compute against 10-20% dead snapshots. */
            int retirement_trigger = (_salts_at_last_refresh > 0 &&
                _salts_retired_since_refresh * 20 >= _salts_at_last_refresh);
            if (g->op != current_op ||
                ((batch_count >= 10 || retirement_trigger) && nsalts_packed > 0)) {
                if (g->op != current_op) {
                    current_op = g->op;
                    gpu_metal_set_op(0, g->op);
                }
                batch_count = 0;
                tsalt[0] = 0;
                nsalts = metal_build_snapshot(saltsnap, saltpool, g->op, tsalt);
                if (nsalts > 0) {
                    nsalts_packed = gpu_pack_salts_op(saltsnap, nsalts,
                                                      salts_packed, soff, slen,
                                                      pack_map,
                                                      metal_use_hashsalt(g->op),
                                                      g->op);
                } else {
                    nsalts_packed = 0;
                }
                if (nsalts_packed > 0)
                    gpu_metal_set_salt(salts_packed, soff, slen, nsalts_packed);
                else if (!mtl_st_cur)
                    Typedone[g->op] = 1;
                /* Reset retirement counter at refresh boundary; bookmark
                 * the just-uploaded snapshot size for next cycle's 5% test. */
                _salts_at_last_refresh    = nsalts_packed;
                _salts_retired_since_refresh = 0;
            }
        } else if (g->op != current_op) {
            current_op = g->op;
            gpu_metal_set_op(0, g->op);
        }

        /* Stale-rebuild fallback (mirrors gpujob_opencl.c:829-847):
         * if needs_salt_snapshot but nsalts_packed dropped to 0
         * (e.g., concurrent Typedone), force one more snapshot before
         * giving up. */
        if (needs_salt_snapshot && nsalts_packed == 0) {
            nsalts = metal_build_snapshot(saltsnap, saltpool, g->op, tsalt);
            if (nsalts > 0) {
                nsalts_packed = gpu_pack_salts_op(saltsnap, nsalts,
                                                  salts_packed, soff, slen,
                                                  pack_map,
                                                  metal_use_hashsalt(g->op),
                                                  g->op);
                if (nsalts_packed > 0)
                    gpu_metal_set_salt(salts_packed, soff, slen, nsalts_packed);
            }
            if (nsalts_packed == 0) {
                goto return_jobg;
            }
            /* Phase 2g: stale-rebuild also resets retirement counters. */
            _salts_at_last_refresh    = nsalts_packed;
            _salts_retired_since_refresh = 0;
        }

        /* --- Packed dispatch (rules-engine only Phase 2a) ---
         *
         * The OpenCL twin asserts `g->packed && !g->rules_engine` is
         * structurally unreachable (post-B7.9). Same invariant here.
         * For Phase 2a non-rules workloads (`-r best64.rule` is the
         * 2a-1 gate workload) the chokepoint pack at mdxfind.c sets
         * g->rules_engine=1.
         *
         * Non-packed slots (g->packed=0): legacy slab path was retired
         * in OpenCL Tranche B; same here. We just return-free. */
        if (g->packed && g->packed_count > 0 && g->rules_engine) {
            _gpu_batches++;
            uint64_t _disp_t0 = gpu_now_us();
            if (_gpu_first_us == 0) _gpu_first_us = _disp_t0;

            /* _proto_fired: a kernel-A/B route served this batch, so the
             * standard dispatch is skipped. */
            int _proto_fired = 0;

            /* The kernel-A harness arms (A1 alone, A2 masks, A3 rules+masks,
             * A4 brute force) were removed 2026-11-14 (checklists 59, 72):
             * their gates had been constant 0 since 2026-09-16. */
            /* Phase 4 sub-phase 4a.2b (2026-05-22): Metal kernel-B
             * production dispatcher. Routes default JOB_MD5MD5SALT
             * traffic through gpu_metal_kernelb_dispatch_proto which
             * internally runs (a) kernel A1 cand_rules_phase0 to
             * produce packed candidates from the (word, rule) cross
             * product and (b) the codegen-emitted kernelb_hx_e347_phase0
             * to consume those candidates and emit hits. Mirrors the
             * OpenCL twin's gpujob_opencl.c JOB_MD5MD5SALT route which
             * calls gpu_opencl_kernelb_dispatch_proto unconditionally.
             *
             * No env-flag gate: the codegen path IS production for
             * e347 on Metal post-4a.2b. MDXFIND_HX_CODEGEN=0 opt-out
             * is NOT supported on Metal (no legacy hand-written kernel
             * B path exists); the dispatcher FATAL-exits if invoked
             * with the opt-out env var set. */
            /* Auto-dispatcher route gate (2026-05-31, replaces env-flag
             * opt-in shipped 2026-05-29). Metal twin of OpenCL
             * gpu/gpujob_opencl.c route gate. The user-visible
             * MDXFIND_EXPERIMENT_RULES_CODEGEN_MD5=1 opt-in is RETIRED;
             * the dispatcher consults gpu/codegen_auto_dispatch.c per
             * (op, iter, rules, mask, bf, backend_kind). Per spec
             * project_codegen_auto_dispatch_spec_2026-05-31.md.
             *
             * Since 2026-11-13 no cell routes these ops here on Metal:
             * metal_template.metal iterates, and this route truncated
             * candidates over 255 bytes and dropped the empty one, so
             * codegen_auto_dispatch.c Cells 5 and 9b pick LEGACY for iter>1
             * as well as iter==1.  The gate stays so a CODEGEN pick would
             * still be served.  There is no override: the
             * MDXFIND_GPU_BACKEND variable it once described is gone. */
            int _exp_md5_route = 0;
            if (!_proto_fired
                && gpu_rule_count > 0
                && MaskTotal == 0
                && (g->op == JOB_MD5
                    || g->op == JOB_MD4
                    || g->op == JOB_SHA1
                    || g->op == JOB_SHA256
                    || g->op == JOB_SHA1RAW
                    || g->op == JOB_SHA256RAW)) {
                gpu_backend_pick_t _pick = codegen_auto_dispatch_pick(
                    g->op, Maxiter, gpu_rule_count,
                    (unsigned long long)MaskTotal,
                    0u /* Metal: no bf_chunk semantic in this branch */,
                    GPU_BACKEND_KIND_METAL);
                if (_pick == GPU_BACKEND_CODEGEN) {
                    _exp_md5_route = 1;
                } else if (_pick == GPU_BACKEND_FATAL) {
                    fprintf(stderr,
                        "FATAL: %s:%d Metal: codegen auto-dispatcher "
                        "FATAL for op=%d iter=%d rules=%d -- neither "
                        "legacy nor codegen can serve this cell. "
                        "Split the rule file into smaller chunks, or "
                        "run this type on the CPU with -G none.\n",
                        __FILE__, __LINE__, g->op, Maxiter, gpu_rule_count);
                    exit(1);
                }
                /* else GPU_BACKEND_LEGACY -- fall through to the legacy
                 * Metal template path below (no flag set). */
            }
            if (!_proto_fired
                /* e347 left this route 2026-11-13: md5salt template, algo_mode 7. */
                && (gpu_codegen_kernelb_family_md5pass_eligible(g->op)
                    || _exp_md5_route)) {
                /* Phase 4 sub-phase 4a.2b (2026-05-22) salt snapshot:
                 * JOB_MD5MD5SALT has op_cat == GPU_CAT_NONE on Metal
                 * (no family registered), so the needs_salt_snapshot
                 * path above never fires for this op. Build + upload
                 * the salt snapshot here once per op-change or first
                 * dispatch -- the production dispatcher REQUIRES salts
                 * (the codegen kernel B indexes salt_offsets[salt_start
                 * + salt_local] every thread). Mirrors OpenCL twin
                 * gpujob_opencl.c lines 1157-1175.
                 *
                 * Sub-phase 5a.5 (2026-05-22): the seven 5a-eligible
                 * MAKE_MD5PASS family JOB enums route through this same
                 * branch. The family is unsalted; a 1-byte zero
                 * placeholder salt is uploaded so the 16-arg kernel
                 * signature binds cleanly (the family body ignores salt
                 * contents). Mirrors gpujob_opencl.c family-arm and the
                 * 5a.3 validate harness pattern at mdxfind.c:38406.
                 *
                 * Iter v1 (2026-05-31): _exp_md5_route is also unsalted
                 * and shares the same 1-byte placeholder pattern. */
                int _is_family =
                    gpu_codegen_kernelb_family_md5pass_eligible(g->op);
                int _unsalted_placeholder = _is_family || _exp_md5_route;
                if (_unsalted_placeholder) {
                    if (g->op != current_op || nsalts_packed == 0) {
                        current_op = g->op;
                        gpu_metal_set_op(0, g->op);
                        char _zsalt[1] = { 0 };
                        uint32_t _zoff = 0;
                        uint16_t _zlen = 1;
                        gpu_metal_set_salt(_zsalt, &_zoff, &_zlen, 1);
                        nsalts_packed = 1;
                    }
                } else if (g->op != current_op || nsalts_packed == 0) {
                    current_op = g->op;
                    gpu_metal_set_op(0, g->op);
                    tsalt[0] = 0;
                    int _pnsalts = metal_build_snapshot(saltsnap, saltpool, g->op, tsalt);
                    if (_pnsalts > 0) {
                        nsalts_packed = gpu_pack_salts_op(saltsnap, _pnsalts,
                                            salts_packed, soff, slen, pack_map,
                                            metal_use_hashsalt(g->op), g->op);
                        if (nsalts_packed > 0)
                            gpu_metal_set_salt(salts_packed, soff, slen,
                                               nsalts_packed);
                    }
                }
                if (nsalts_packed > 0) {
                    int _kbn = 0;
                    uint32_t *_kbres = gpu_metal_kernelb_dispatch_proto(
                        0 /* dev_idx */,
                        g->packed_buf, g->packed_pos,
                        g->word_offset, g->packed_count,
                        g->op, g->bf_mask_start, g->bf_num_masks, &_kbn);
                    if (_kbres != NULL) {
                        _proto_fired = 1;
                        nhits = _kbn;
                        hits  = _kbres;
                    } else if (g->packed_count > 0) {
                        /* The standard path below cannot serve this op and
                         * the backstop exempts it: falling through would
                         * drop the batch silently. */
                        char _hn[256];
                        if (gethostname(_hn, sizeof(_hn)) != 0) _hn[0] = 0;
                        _hn[sizeof(_hn) - 1] = 0;
                        GPU_FATAL("Metal: kernel B proto returned NULL for "
                                  "op=%d (%u words withheld from the CPU walk) "
                                  "host=%s operation=gpu_metal_kernelb_dispatch_proto "
                                  "rules=%d. Re-run this type with -G none.",
                                  g->op, (unsigned)g->packed_count,
                                  _hn[0] ? _hn : "(unknown)", gpu_rule_count);
                    }
                }
                /* If nsalts_packed == 0: no salts available; skip proto
                 * and fall through to the standard rules-engine path
                 * (which will also no-op due to the salt guard upstream
                 * in procjob). */
            }
            if (!_proto_fired) {
            /* --- Silent-zero backstop (2026-09-15) -------------------
             * A batch only reaches here because the mdxfind.c chokepoint
             * (mdxfind.c:13193, the `gpu_rules_engine_active && (op == ...)`
             * OR-chain) ADMITTED this op and packed its words.  That admit
             * list is backend-AGNOSTIC: it enumerates the ops the OpenCL
             * template path can serve, and nothing in it consults
             * gpu_op_category()/gpu_metal_lookup_family().  Every word it
             * packs is marked word_packed_by_rules_engine, which makes
             * procjob `goto gpu_packed_done` (mdxfind.c:14763-14768) and
             * skip the CPU hash switch for that word.
             *
             * So if no Metal family is registered for g->op,
             * gpu_metal_dispatch_md5_rules() bails at its own
             * `fam == NULL` gate (gpu_metal.m:8014-8015) and returns NULL
             * with *nhits_out == 0 -- and those words are gone.  The run
             * then exits 0 with "None found, sorry!" and there is nothing
             * in the output that distinguishes it from an honest negative.
             * Measured on dev1 (Apple M1) 2026-09-15: e5 WRL, e259 SQL5,
             * e786 NTLMH, e456 MYSQL3, e29 MD6256, e350 MD5UCSALT,
             * e367 MD5-MD5SALTMD5PASS and e792..e799 (the eight HMAC
             * *_KPASS ops) each reported "1 batches | 1 words | 2 hashes |
             * 0 hits" against a known-answer fixture the CPU cracks.
             * This is the exact failure mode already documented for
             * JOB_MD5UC at gpu_metal.m:2905-2913.
             *
             * gpujob_init() below refuses to arm the Metal rules engine
             * when the run contains such an op, so in a correctly-built
             * binary this is unreachable.  It stays as the default-deny
             * half of that pair: any op added to the mdxfind.c admit list
             * in the future without a Metal family lands HERE, loudly,
             * instead of quietly computing nothing.  Per
             * feedback_external_failures_are_fatal.md a dispatch that
             * cannot be served is a runtime failure, not a capability
             * question -- the capability question was already answered
             * (and acted on) at init.
             *
             * Route-gate ops are exempt: the
             * MAKE_MD5PASS family is served on Metal by the codegen
             * kernel-B proto path above, not by a registered family, and
             * they legitimately fall through here when nsalts_packed == 0
             * (see the comment immediately above). */
            if (gpu_metal_lookup_family(g->op) == NULL
                && !gpu_codegen_kernelb_family_md5pass_eligible(g->op)
                && !_exp_md5_route) {
                char _hn[256];
                if (gethostname(_hn, sizeof(_hn)) != 0) _hn[0] = 0;
                _hn[sizeof(_hn) - 1] = 0;
                GPU_FATAL("Metal: no registered family can serve op=%d "
                          "(%u words already withheld from the CPU walk by "
                          "the mdxfind.c chokepoint) -- dispatching would "
                          "compute nothing and report zero hits. "
                          "host=%s operation=gpu_metal_dispatch_md5_rules "
                          "error=gpu_metal_lookup_family(%d)==NULL. "
                          "Re-run this type with -G none, or register a "
                          "Metal family for it.",
                          g->op, (unsigned)g->packed_count,
                          _hn[0] ? _hn : "(unknown)", g->op);
            }
            /* Only this dispatch may publish a hit-salt array (gpujob.h). */
            gpu_dispatch_hit_salt_n[0] = 0;
            hits = gpu_metal_dispatch_md5_rules(
                0 /* dev_idx */,
                g->packed_buf, g->packed_pos,
                g->word_offset, g->packed_count,
                g->op, &nhits,
                /* The range travels for ANY chunked job, not only a BF one.
                 * A -n/-N run split across threads sets these; passing 0
                 * made the kernel run the whole mask per sub-job.  They are
                 * 0 when unused, so an unchunked run is unchanged.  Mirrors
                 * gpu/gpujob_opencl.c, which stopped gating these on
                 * bf_chunk in mdxfind 1.597. */
                g->bf_mask_start,
                g->bf_offset_per_word,
                g->bf_num_masks,
                g->bf_inner_iter,
                0 /* bf_fast_eligible */);
            }

            uint64_t _disp_t1 = gpu_now_us();
            atomic_fetch_add_explicit(&gpu_dispatch_seq, 1, memory_order_relaxed);
            gpu_metal_perf_sample();
            _gpu_words      += g->packed_count;
            if (nhits > 0) _gpu_hits += (uint64_t)nhits;
            _gpu_busy_us    += (_disp_t1 - _disp_t0);
            _gpu_last_us     = _disp_t1;

            /* BF chunk-as-job servo feedback, Metal arm.  Mirrors
             * gpu/gpujob_opencl.c:1437-1465 exactly, including the
             * first-dispatch suppression and the inner_iter factor.
             *
             * This is the SYNCHRONOUS BF arm, reached by BF chunks the async
             * fast path declines (salted BF, or any shape bf_fast cannot
             * serve).  The producer WAS widened off OPENCL_GPU (mdxfind.c log
             * "Brute force on Metal: widen the chunk-as-job producer"), so
             * g->bf_chunk is live on Metal -- unsalted bf_fast chunks are
             * handled earlier by the async ring (which writes the same servo
             * atomics from gpu_metal_bf_fast_collect), and whatever reaches
             * here is a sync BF chunk whose wall this block feeds back.  The
             * earlier "INERT UNTIL THE PRODUCER IS WIDENED / g->bf_chunk is 0
             * on every Metal job" note was stale and is removed.
             *
             * Metal is single-device in this backend -- every dispatch
             * goes to dev_idx 0 and gpujob_metal runs ONE worker thread --
             * so slot 0 is the whole of it.  That is also why no
             * gpu_metal_active_device_count() is needed to read these back:
             * num_live is 1 by construction. */
            if (g->bf_chunk)
                atomic_fetch_add_explicit(&bf_chunks_done, 1,
                                          memory_order_relaxed);
            if (g->bf_chunk) {
                const int _bf_slot = 0;   /* single Metal device/worker */
                if (!atomic_load_explicit(&bf_dev_first_dispatch_done[_bf_slot],
                                          memory_order_relaxed)) {
                    /* First dispatch on this slot carries the per-family
                     * PSO JIT; storing its wall would poison the rate-EMA
                     * bootstrap the same way clBuildProgram did. */
                    atomic_store_explicit(&bf_dev_first_dispatch_done[_bf_slot], 1,
                                          memory_order_relaxed);
                } else {
                    uint32_t _ii = (g->bf_inner_iter == 0u) ? 1u : g->bf_inner_iter;
                    uint64_t _bf_chunk_cands =
                        (uint64_t)g->packed_count *
                        (uint64_t)g->bf_num_masks *
                        (uint64_t)_ii;
                    atomic_store_explicit(&bf_dev_chunk_total[_bf_slot],
                                          _bf_chunk_cands,
                                          memory_order_relaxed);
                    atomic_store_explicit(&bf_dev_wall_us[_bf_slot],
                                          (uint64_t)(_disp_t1 - _disp_t0),
                                          memory_order_relaxed);
                }
            }

            /* Simulated candidate count (Totrules_gpu): packed_count *
             * (gpu_rule_count - 1) — minus 1 for the synthetic `:`
             * no-rule pass that mdxfind.c prepends.  No mask or dot factor:
             * like the CPU's rulecnt this counts rule outputs, not hashes
             * (Tothash carries those).  The OpenCL twin uses the same
             * expression since 2026-11-13. */
            atomic_fetch_add(&Totrules_gpu,
                (unsigned long long)g->packed_count *
                (unsigned long long)(gpu_rule_count > 1 ? gpu_rule_count - 1 : 0));

            /* The self-test reads the raw hits and never replays them. */
            if (mtl_st_cur) {
                st_dispatched = 1;
                selftest_check(mtl_st_cur, hits, nhits, nhits,
                               "Metal", 0, NULL);
                goto return_jobg;
            }

            /* --- Hit-replay (Phase 2a: unsalted MD5 only) ---
             *
             * The OpenCL twin (gpu/gpujob_opencl.c lines 1080-2358) has
             * a 3-axis decompose for (salt_idx_global, mask_idx, ridx).
             * Phase 2a collapses to a single axis: mask_size=1,
             * nsalts=1, so combined_ridx == ridx == rule_idx.
             *
             * Thread-local applyrule scratch space + rule-pointer
             * cache mirror the OpenCL twin's pattern (line 1003).
             */
            if (hits && nhits > 0) {
                /* --- Dedicated proto-fired hit-replay block (Metal hit-merge
                 * fix 2026-05-30; spec project_metal_hit_merge_debug_spec_-
                 * 2026-05-30.md §6b). Mirror of OpenCL twin's
                 * `if (_proto_fired) { ... goto _proto_hits_done; }` block at
                 * gpu/gpujob_opencl.c:1488-1647 (rev 1.201). When the proto
                 * path fired (kernel B PROTO produced the hits via
                 * gpu_metal_kernelb_dispatch_proto), entry[0] is a slot
                 * index into the kernel-A SCRATCH packed buffer (= a post-
                 * rule candidate plaintext), NOT a host-side widx. The
                 * standard rules-engine replay loop below interprets
                 * entry[0] as widx -> g->word_offset[widx] -> g->packed_buf,
                 * which silently drops hits for slot_idx >= g->packed_count
                 * and mislabels plaintexts for surviving slots. Resolve
                 * plaintext via the new gpu_metal_kernelb_proto_plaintext()
                 * accessor (Metal twin of OpenCL's
                 * gpu_opencl_kernelb_proto_plaintext) and route through
                 * checkhashsalt() for e347 / checkhash() for the seven
                 * Phase-5a MAKE_MD5PASS family ops, then bypass the
                 * standard replay via `goto return_jobg`. */
                if (_proto_fired) {
                    int _proto_stored = nhits;   /* all of them: no cap */
                    int _is_family =
                        gpu_codegen_kernelb_family_md5pass_eligible(g->op);
                    /* Auto-dispatcher (2026-05-31): the proto-fired
                     * hit-decode arm fires when the proto path produced
                     * hits AND the op is in the unsalted-single
                     * eligible set. Pre-auto-dispatch this also checked
                     * the env flag MDXFIND_EXPERIMENT_RULES_CODEGEN_MD5;
                     * with the env retirement, the upstream route gate
                     * (above) is the sole admission control point. If
                     * the route gate did not set _exp_md5_route, the
                     * proto path didn't run for these ops, so _proto_-
                     * fired would be 0 and this block wouldn't execute.
                     * Naming kept `_is_exp_md5` for diff hygiene;
                     * semantic role is "unsalted-single codegen hit-
                     * decode arm". Mirrors OpenCL twin. */
                    /* Iter v1.2 (2026-05-31, #379 v1.1 widen option a):
                     * admit JOB_SHA1 (e8) + JOB_SHA256 (e10) -- hex-feedback
                     * siblings of SHA1RAW/SHA256RAW. Kernel B output shape
                     * is byte-identical; iter>1 hex-feedback matches CPU
                     * oracle (mdxfind.c:28666/29088). Mirrors OpenCL twin
                     * at gpu/gpujob_opencl.c. */
                    int _is_exp_md5 = (g->op == JOB_MD5 || g->op == JOB_MD4
                                       || g->op == JOB_SHA1
                                       || g->op == JOB_SHA256
                                       || g->op == JOB_SHA1RAW
                                       || g->op == JOB_SHA256RAW);
                    /* Per-family digest width lookup matches OpenCL twin
                     * (gpujob_opencl.c:1532-1548). The hit record carries
                     * only the first 16 bytes (h0..h3); for digest widths
                     * > 16 bytes (rmd160/sha1/sha224/sha256/sha384/sha512
                     * family outers) the verifier (checkhash) needs the
                     * FULL digest -- recompute via oracle_compute_md5pass_-
                     * family below. */
                    int _proto_hexlen;
                    if (_is_family) {
                        const enum hx_primitive_id _pid =
                            hx_primitive_for_job(g->op);
                        int _db = hx_primitive_digest_bytes(_pid);
                        if (_db <= 0) _db = 16;
                        _proto_hexlen = _db * 2;
                    } else if (_is_exp_md5) {
                        /* Iter v1.1 (2026-05-31): unsalted single-hash
                         * primitive — digest width varies per primitive
                         * (MD5/MD4=16B/32hex, SHA1=20B/40hex,
                         * SHA256=32B/64hex). Lookup via the unsalted_-
                         * job_table single source of truth. */
                        const enum hx_primitive_id _pid =
                            hx_primitive_for_unsalted_job(g->op);
                        int _db = hx_primitive_digest_bytes(_pid);
                        if (_db <= 0) _db = 16;
                        _proto_hexlen = _db * 2;
                    } else {
                        /* e347 MD5MD5SALT: 4 words / 16 bytes / 32 hex. */
                        _proto_hexlen = 32;
                    }
                    for (int _ph = 0; _ph < _proto_stored; _ph++) {
                        uint32_t *_pe = hits + _ph * GPU_HIT_STRIDE;
                        uint32_t _slot_idx = _pe[0];
                        uint32_t _salt_idx = _pe[1]; /* salt_idx from kernel */
                        /* Recover plaintext from kernel-A packed buffer.
                         * dev_idx=0 (Phase 1 Metal is single-device). */
                        int _plen = 0;
                        const char *_ptext =
                            gpu_metal_kernelb_proto_plaintext(
                                0 /* dev_idx */, _slot_idx, &_plen);
                        /* _plen == 0 is the empty candidate (rule `]` on a 1-char word):
                         * a real password, so it is replayed like any other.
                         * A hit whose plaintext cannot be recovered used to be
                         * skipped with nothing printed -- a lost recovery, since
                         * the CPU skipped that candidate.  Fatal (2026-11-13). */
                        if (!_ptext || _plen < 0 || _plen > MAXLINE) {
                            char _hn[256];
                            if (gethostname(_hn, sizeof(_hn)) != 0) _hn[0] = 0;
                            _hn[sizeof(_hn) - 1] = 0;
                            fprintf(stderr,
                                "FATAL: %s:%d Metal proto hit replay: no "
                                "plaintext for kernel-A slot %u (plen=%d, "
                                "op=%d, hit %d of %d) on %s\n",
                                __FILE__, __LINE__, _slot_idx, _plen, g->op,
                                _ph, _proto_stored, _hn);
                            exit(1);
                        }
                        memcpy(synthetic_job.line, _ptext, (size_t)_plen);
                        synthetic_job.line[_plen] = 0;
                        synthetic_job.clen = _plen;
                        synthetic_job.pass = synthetic_job.line;
                        synthetic_job.Ruleindex = 0;
                        if (_is_family) {
                            /* MAKE_MD5PASS family (checklist 24, 43, 44): the
                             * kernel put the mask index in [1] (low) and [7]
                             * (high) and the round in [2].  Rebuild the
                             * candidate the way the kernel built it, then
                             * recompute the digest of THAT round on the CPU
                             * and require the kernel's first 16 bytes to
                             * match -- a mismatch means device and host
                             * disagree about the candidate or the hash, and
                             * printing either would be a wrong line. */
                            int _clen = _plen;
                            int _round = (int)_pe[2];
                            if (gpu_metal_proto_mask_on) {
                                int npre = gpu_mask_n_prepend;
                                int napp = gpu_mask_n_append;
                                if (npre > 32) npre = 32;
                                if (napp > 32) napp = 32;
                                uint64_t _mi = (uint64_t)_pe[1]
                                             | ((uint64_t)_pe[7] << 32);
                                uint64_t append_combos = 1u;
                                for (int j = 0; j < napp; j++) {
                                    int sz = MASK_WIRE_SZ(gpu_mask_sizes[npre + j]);
                                    if (sz <= 0) sz = 1;
                                    append_combos *= (uint64_t)sz;
                                }
                                uint64_t rem = _mi / append_combos;
                                char pc[32], ac[32];
                                for (int k = 0; k < npre; k++) {
                                    int i = npre - 1 - k;
                                    int sz = MASK_WIRE_SZ(gpu_mask_sizes[i]);
                                    if (sz <= 0) sz = 1;
                                    pc[i] = (char)gpu_mask_charsets_host[i][rem % (uint64_t)sz];
                                    rem /= (uint64_t)sz;
                                }
                                rem = _mi % append_combos;
                                for (int k = 0; k < napp; k++) {
                                    int i = napp - 1 - k;
                                    int sz = MASK_WIRE_SZ(gpu_mask_sizes[npre + i]);
                                    if (sz <= 0) sz = 1;
                                    ac[i] = (char)gpu_mask_charsets_host[npre + i][rem % (uint64_t)sz];
                                    rem /= (uint64_t)sz;
                                }
                                if (_plen + npre + napp > MAXLINE) {
                                    fprintf(stderr,
                                        "FATAL: %s:%d Metal proto hit replay: "
                                        "masked candidate %d bytes exceeds "
                                        "MAXLINE (op=%d)\n",
                                        __FILE__, __LINE__, _plen + npre + napp,
                                        g->op);
                                    exit(1);
                                }
                                memmove(synthetic_job.line + npre,
                                        synthetic_job.line, (size_t)_plen);
                                memcpy(synthetic_job.line, pc, (size_t)npre);
                                memcpy(synthetic_job.line + npre + _plen, ac,
                                       (size_t)napp);
                                _clen = _plen + npre + napp;
                                synthetic_job.line[_clen] = 0;
                                synthetic_job.clen = _clen;
                            }
                            unsigned char _fulldigest[64];
                            int _fdlen = oracle_compute_md5pass_family_iter(
                                g->op, synthetic_job.line, _clen,
                                _round < 1 ? 1 : _round, _fulldigest);
                            if (_round < 1 || _fdlen < 16 || _fdlen > 64
                                || memcmp(_fulldigest, &_pe[3], 16) != 0) {
                                char _hn[256];
                                if (gethostname(_hn, sizeof(_hn)) != 0) _hn[0] = 0;
                                _hn[sizeof(_hn) - 1] = 0;
                                fprintf(stderr,
                                    "FATAL: %s:%d Metal proto hit replay: "
                                    "op=%d round %d candidate of %d bytes: "
                                    "the CPU digest (%d bytes) does not match "
                                    "the kernel's %08x%08x%08x%08x on %s\n",
                                    __FILE__, __LINE__, g->op, _round, _clen,
                                    _fdlen, _pe[3], _pe[4], _pe[5], _pe[6], _hn);
                                exit(1);
                            }
                            memcpy(curin.h, _fulldigest, (size_t)_fdlen);
                            checkhash(&curin, _proto_hexlen, _round,
                                      &synthetic_job);
                            continue;
                        }
                        /* Decode first 4 hash words from hit entry; the
                         * EMIT_HIT_4 family carries exactly h0..h3. */
                        curin.i[0] = _pe[3];
                        curin.i[1] = _pe[4];
                        curin.i[2] = _pe[5];
                        curin.i[3] = _pe[6];
                        if (_is_family || _is_exp_md5) {
                            /* Unsalted family / JOB_MD5: route to checkhash.
                             * For digest widths > 16 bytes the FULL digest is
                             * required by checkhash's hybrid_check
                             * (memcmp against HashDataBuf for hlen bytes);
                             * recompute via the CPU oracle. False
                             * positives from the 16-byte probe are
                             * filtered by the full-width memcmp inside
                             * hybrid_check.
                             *
                             * Iter v1 (2026-05-31): JOB_MD5 digest is 16
                             * bytes (hexlen=32), so the oracle-recompute
                             * branch never fires. The 4 LE probe uints in
                             * _pe[3..6] ARE the full digest. */
                            if (_is_family && _proto_hexlen > 32) {
                                unsigned char _fulldigest[64];
                                int _fdlen = oracle_compute_md5pass_family(
                                    g->op, _ptext, _plen, _fulldigest);
                                if (_fdlen > 0 && _fdlen <= 64) {
                                    memcpy(curin.h, _fulldigest,
                                           (size_t)_fdlen);
                                }
                            }
                            /* Iter v1.1 (2026-05-31): unsalted single-hash
                             * primitives with digest width > 16 bytes
                             * (SHA1RAW=20B/40hex, SHA256RAW=32B/64hex)
                             * also need full-digest recompute. The 16-byte
                             * compact_fp probe inside checkhash already
                             * filtered down to plausible matches; the
                             * full-width memcmp inside hybrid_check sieves
                             * false positives. MD4 (16B) fits in the hit
                             * record and never enters this branch. Mirrors
                             * OpenCL twin at gpujob_opencl.c. */
                            if (_is_exp_md5 && _proto_hexlen > 32) {
                                unsigned char _fulldigest[64];
                                char *_p = (char *)_ptext;
                                /* iter_num the kernel saw the hit at
                                 * (stored as _pe[2]). For SHA1/SHA256 hex-
                                 * feedback ops the recompute walks the iter
                                 * chain to match what the kernel produced.
                                 * Mirrors OpenCL twin recompute pattern. */
                                int _iter_n = (int)_pe[2];
                                if (_iter_n < 1) _iter_n = 1;
                                if (g->op == JOB_SHA1RAW) {
                                    mysha1(_p, _plen, _fulldigest);
                                    memcpy(curin.h, _fulldigest, 20);
                                } else if (g->op == JOB_SHA1) {
                                    /* Iter v1.2 (2026-05-31): SHA1 hex-
                                     * feedback iter chain. Mirror CPU at
                                     * mdxfind.c:28666-28679 -- prmd5
                                     * lower-case hex of prior digest fed
                                     * back as next iter's input. */
                                    char _hexbuf[64];
                                    unsigned char *_in =
                                        (unsigned char *)_p;
                                    int _inlen = _plen;
                                    for (int _it = 1; _it <= _iter_n; _it++) {
                                        mysha1(_in, _inlen, _fulldigest);
                                        if (_it < _iter_n) {
                                            prmd5(_fulldigest, _hexbuf, 40);
                                            _in = (unsigned char *)_hexbuf;
                                            _inlen = 40;
                                        }
                                    }
                                    memcpy(curin.h, _fulldigest, 20);
                                } else if (g->op == JOB_SHA256RAW) {
                                    mysha256(_p, _plen, _fulldigest);
                                    memcpy(curin.h, _fulldigest, 32);
                                } else if (g->op == JOB_SHA256) {
                                    /* Iter v1.2 (2026-05-31): SHA256 hex-
                                     * feedback iter chain. Mirror CPU at
                                     * mdxfind.c:29088-29097. */
                                    char _hexbuf[128];
                                    unsigned char *_in =
                                        (unsigned char *)_p;
                                    int _inlen = _plen;
                                    for (int _it = 1; _it <= _iter_n; _it++) {
                                        mysha256(_in, _inlen, _fulldigest);
                                        if (_it < _iter_n) {
                                            prmd5(_fulldigest, _hexbuf, 64);
                                            _in = (unsigned char *)_hexbuf;
                                            _inlen = 64;
                                        }
                                    }
                                    memcpy(curin.h, _fulldigest, 32);
                                } else if (g->op == JOB_MD4) {
                                    MD4(_p, _plen, _fulldigest);
                                    memcpy(curin.h, _fulldigest, 16);
                                }
                            }
                            checkhash(&curin, _proto_hexlen,
                                      (int)_pe[2],  /* iter_num */
                                      &synthetic_job);
                        } else {
                            /* JOB_MD5MD5SALT (e347): resolve salt bytes via
                             * pack_map[_salt_idx] -> saltsnap[snap_idx];
                             * the salt-snapshot was uploaded above
                             * (gpujob_metal.m:1277-1290) so pack_map +
                             * saltsnap are populated for this op. Guard
                             * against out-of-range (proto may use a
                             * single salt). */
                            char *_proto_salt_bytes = NULL;
                            int   _proto_salt_len   = 0;
                            if (nsalts_packed > 0 &&
                                (int)_salt_idx < nsalts_packed &&
                                pack_map[(int)_salt_idx] >= 0) {
                                struct saltentry *_pse =
                                    &saltsnap[pack_map[(int)_salt_idx]];
                                _proto_salt_bytes = _pse->salt;
                                _proto_salt_len   = _pse->saltlen;
                            }
                            /* An unresolvable salt was a silent drop;
                             * fatal now (checklist 45, 2026-11-13). */
                            if (!_proto_salt_bytes) {
                                char _hn[256];
                                if (gethostname(_hn, sizeof(_hn)) != 0) _hn[0] = 0;
                                _hn[sizeof(_hn) - 1] = 0;
                                fprintf(stderr,
                                    "FATAL: %s:%d Metal proto hit replay: salt "
                                    "index %u does not resolve (nsalts_packed=%d, "
                                    "op=%d) on %s\n",
                                    __FILE__, __LINE__, _salt_idx, nsalts_packed,
                                    g->op, _hn);
                                exit(1);
                            }
                            checkhashsalt(&curin, _proto_hexlen,
                                          _proto_salt_bytes,
                                          _proto_salt_len,
                                          (int)_pe[2],  /* iter_num */
                                          &synthetic_job);
                        }
                    }
                    /* Flush proto hit output buffer before bypassing the
                     * standard-replay flush site. Mirrors OpenCL twin
                     * (gpu/gpujob_opencl.c:1641-1645). */
                    if (synthetic_job.outlen > 0) {
                        fwrite(outbuf, synthetic_job.outlen, 1, stdout);
                        fflush(stdout);
                        synthetic_job.outlen = 0;
                    }
                    /* Skip standard rules-engine replay entirely; mirror
                     * OpenCL twin's `goto _proto_hits_done`. The label
                     * return_jobg is the existing post-dispatch cleanup
                     * site at gpujob_metal.m:return_jobg.  Go through the
                     * hash accounting first: skipping it left the GPU work
                     * out of Tothash and the summary line said "0 hashes". */
                    goto _rules_hash_acct;
                }
                /* Standard rules-engine hit-replay continues below. */
                static __thread char  **_rule_ptr_cache  = NULL;
                static __thread int     _rule_ptr_nrules = 0;
                if (_rule_ptr_cache == NULL || _rule_ptr_nrules != (int)Numrules) {
                    free(_rule_ptr_cache);
                    _rule_ptr_cache = (char **)malloc((size_t)Numrules * sizeof(char *));
                    if (_rule_ptr_cache) {
                        char *rp = Rules;
                        for (int ri = 0; ri < (int)Numrules; ri++) {
                            uint16_t rlen;
                            memcpy(&rlen, rp, sizeof(uint16_t));
                            rp += sizeof(uint16_t);
                            _rule_ptr_cache[ri] = rp;
                            rp += rlen;
                        }
                    }
                    _rule_ptr_nrules = (int)Numrules;
                }

                static __thread struct rule_workspace _ws;
                static __thread char _tpass[MAXLINE + 64];

                int stored = nhits;   /* every hit the dispatch returned */
                /* hexlen = ASCII hex length of the digest =
                 * metal_gpu_hash_words(op) * 8 (each uint32 = 8 hex chars).
                 * MD5 (4 words) -> 32, SHA-1 (5 words) -> 40, SHA-224 (7) -> 56,
                 * SHA-256 / BLAKE2S / Keccak-256 / Streebog-256 / HMAC-{BLAKE2S,
                 * STREEBOG256} (8) -> 64, SHA-384/Keccak-384 (12) -> 96, SHA-512/
                 * BLAKE2B / Keccak-512 / Streebog-512 / HMAC-STREEBOG512 (16) ->
                 * 128. Mirrors OpenCL twin gpu/gpujob_opencl.c:1027
                 * (`int hexlen = gpu_hash_words(g->op) * 8;`). Was previously
                 * hardcoded to 32 (MD5-only) -- worked for SHA-2 families because
                 * checkhashsalt/checkhashkey use len only for output formatting
                 * + saltbuf composition (the digest probe via curin.h is byte-
                 * exact regardless of len), but the output format used the wrong
                 * width. Phase 2d.7d HMAC siblings need this corrected so
                 * HMAC-STREEBOG-512 output formats at 128 hex chars, not 32. */
                int hexlen = metal_gpu_hash_words(g->op) * 8;

                /* Phase 2b row 5: mask-active gate. When a mask was uploaded
                 * via gpu_metal_set_mask AND it has more than one combo, the
                 * kernel packed combined_ridx = rule_idx * mask_size +
                 * mask_idx_local. Host divmod recovers both axes; then the
                 * mask bytes are prepended/appended to synthetic_job.line
                 * BEFORE checkhash. Mirrors gpu/gpujob_opencl.c lines
                 * 1066-1610.  The BF terms ARE carried here now: see the
                 * mask_idx_abs computation below, which adds g->bf_mask_start
                 * and widx * g->bf_offset_per_word.  They read zero on an
                 * unchunked run, which is why that case is unaffected -- an
                 * earlier version of this comment said Metal has no BF terms
                 * at all, which stopped being true with the post-1.602
                 * mask-range fix. */
                int b71_mask_active =
                    (gpu_mask_n_prepend >= 0 && gpu_mask_n_prepend <= 32
                     && gpu_mask_n_append >= 0 && gpu_mask_n_append <= 32
                     && (gpu_mask_n_prepend + gpu_mask_n_append) >= 1
                     && gpu_mask_total > 0);
                /* The divmod base is PUBLISHED BY THE DISPATCH (gpujob.h),
                 * not derived a second time here.  The old expression was
                 * gated on b71_mask_active, i.e. on the mask POSITION count,
                 * so a `-a` run with no `-n` decoded every hit at mask_idx 0
                 * and the dot replay below inserted nothing -- printing the
                 * undotted seed beside the digest of the dotted string.  It
                 * also already carried the chunk slice, which the published
                 * value carries too, so non-`-a` runs are unchanged.  Metal is
                 * single-device, hence slot 0. */
                uint64_t b71_mask_size =
                    (gpu_dispatch_mask_size[0] > 0)
                    ? gpu_dispatch_mask_size[0] : 1u;

                /* Phase 2c: salt-axis decompose. is_salted_op gates the
                 * 3-axis divmod (salt_local, mask_idx, ridx) per
                 * gpu/gpujob_opencl.c:1114-1426. Phase 2c admitted
                 * JOB_MD5SALT only; Phase 2d.2.4 widened to JOB_MD5PASSSALT;
                 * Phase 2d.2.5 widened to JOB_MD5SALTPASS (LAST md5-family
                 * fan-out entry — MD5(salt || pass) PREPEND, mirror of
                 * md5passsalt's APPEND). Phase 2d.3.4 widens to
                 * JOB_SHA1PASSSALT; Phase 2d.3.5 widens to JOB_SHA1SALTPASS
                 * (FIRST SHA-family salted ports on the cl2metal codegen
                 * path). Future 2d siblings extend this list one op at a
                 * time per feedback_metal_is_salted_op_widening.md.
                 *
                 * nsalts_for_decode is nsalts_packed (the full salt count
                 * because num_salts_per_page=nsalts_packed -- one dispatch
                 * covers all salts). For unsalted ops nsalts_for_decode
                 * is 1 and the salt-axis divmod reduces to no-op. */
                int is_salted_op = (g->op == JOB_MD5SALT ||
                    g->op == JOB_MD5UCSALT            || /* e350 */
                    g->op == JOB_MD5revMD5SALT        || /* e541 */
                    g->op == JOB_MD5sub8_24SALT       || /* e542 */
                    g->op == JOB_MD5MD5SALT           || /* e347 */
                    g->op == JOB_MD5_MD5SALTMD5PASS   || /* e367 */
                                    g->op == JOB_MD5PASSSALT ||
                                    g->op == JOB_MD5SALTPASS ||
                                    g->op == JOB_SHA1PASSSALT ||
                                    g->op == JOB_SHA1PASSUSERPASSUSER || /* e1063 */
                                    g->op == JOB_SHA1SALTPASS ||
                                    /* Forward-stage 2d.4.x SHA-2/224+256 salted family. */
                                    g->op == JOB_SHA224SALTPASS ||
                                    g->op == JOB_SHA256SALTPASS ||
                                    g->op == JOB_SHA256PASSSALT ||
                                    /* Phase 2d.5.5 SHA-2/512 salted family. */
                                    g->op == JOB_SHA512PASSSALT ||
                                    /* Phase 2d.5.6 SHA-2/512 salted PREPEND. */
                                    g->op == JOB_SHA512SALTPASS ||
                                    /* Phase 2d.5.7 SHA-2/384 salted PREPEND (LAST 2d.5). */
                                    g->op == JOB_SHA384SALTPASS ||
                                    /* Phase 2d.7d HMAC siblings (5 ops, 3 carrier
                                     * kernels). All carriers consume the standard
                                     * salt_buf/salt_off/salt_lens trio via the
                                     * salted-template wiring; hit-replay routes
                                     * through checkhashsalt (iter=0 for all
                                     * HMAC ops per CPU semantics). Per
                                     * feedback_metal_is_salted_op_widening.md
                                     * this OR-list gate is structural for the
                                     * Metal salt-snapshot upload + hit-replay
                                     * routing path. */
                                    g->op == JOB_HMAC_BLAKE2S ||
                                    g->op == JOB_HMAC_STREEBOG256_KSALT ||
                                    g->op == JOB_HMAC_STREEBOG256_KPASS ||
                                    g->op == JOB_HMAC_STREEBOG512_KSALT ||
                                    g->op == JOB_HMAC_STREEBOG512_KPASS ||
                                    g->op == JOB_HMAC_MD5_KPASS         ||  /* e792 */
                                    g->op == JOB_HMAC_SHA1_KPASS        ||  /* e793 */
                                    g->op == JOB_HMAC_SHA224_KPASS      ||  /* e794 */
                                    g->op == JOB_HMAC_SHA256_KPASS      ||  /* e795 */
                                    g->op == JOB_HMAC_SHA384_KPASS      ||  /* e796 */
                                    g->op == JOB_HMAC_SHA512_KPASS      ||  /* e797 */
                                    g->op == JOB_HMAC_RMD160_KPASS      ||  /* e798 */
                                    g->op == JOB_HMAC_RMD320_KPASS      ||  /* e799 */
                                    g->op == JOB_HMAC_MD5             ||  /* e214 */
                                    g->op == JOB_HMAC_SHA1            ||  /* e215 */
                                    g->op == JOB_HMAC_SHA224          ||  /* e216 */
                                    g->op == JOB_HMAC_SHA256          ||  /* e217 */
                                    g->op == JOB_HMAC_SHA384          ||  /* e543 */
                                    g->op == JOB_HMAC_SHA512          ||  /* e218 */
                                    g->op == JOB_HMAC_RMD160          ||  /* e211 */
                                    g->op == JOB_HMAC_RMD320          ||  /* e213 */
                                    /* Phase 2d.8a: PHPBB3 + MD5CRYPT both
                                     * salted-only iterated-MD5 ops. Hit-
                                     * replay arms route differently from
                                     * the standard checkhashsalt/key path
                                     * (PHPBB3 -> checkhashbb; MD5CRYPT ->
                                     * hybrid_check + md5crypt_b64encode +
                                     * prfound). is_salted_op MUST admit
                                     * both so the salt-snapshot upload +
                                     * salt-entry resolve fire correctly.
                                     * Per feedback_metal_is_salted_op_-
                                     * widening.md. */
                                    g->op == JOB_PHPBB3 ||
                                    g->op == JOB_MD5CRYPT ||
                                    /* Phase 2d.8b SHACRYPT triple: SHA256-
                                     * CRYPT (op=512), SHA512CRYPT (op=
                                     * 513), and SHA512CRYPTMD5 (op=538).
                                     * All salted-only ops with Typesalt
                                     * carrying the full "$5$..." / "$6$
                                     * ..." line. Hit-replay arms below
                                     * route via hybrid_check + sha-
                                     * {256,512}crypt_b64encode + prfound
                                     * (mirrors gpujob_opencl.c salt-
                                     * snapshot routing). Per feedback_-
                                     * metal_is_salted_op_widening.md
                                     * Phase 2d.8b. */
                                    g->op == JOB_SHA256CRYPT ||
                                    g->op == JOB_SHA512CRYPT ||
                                    g->op == JOB_SHA512CRYPTMD5 ||
                                    /* Phase 2d.9a DESCRYPT (op=500):
                                     * salted-only single-mode (7) DES.
                                     * Salt buffer carries the 2-char
                                     * phpitoa64 salt. Hit-replay arm
                                     * below routes via metal_des_-
                                     * reconstruct + JudyJ[JOB_DESCRYPT]
                                     * + prfound (NOT through checkhash-
                                     * bb/salt/key). Per feedback_metal_-
                                     * is_salted_op_widening.md the is_-
                                     * salted_op gate MUST admit the new
                                     * op or the salt-snapshot upload +
                                     * hit-replay salt-entry resolve will
                                     * not fire. Phase 5 of Unix-crypt
                                     * ladder on Metal -- LAST Unix-crypt
                                     * op to migrate. */
                                    g->op == JOB_DESCRYPT ||
                                    /* Phase 2d.9b BCRYPT (op=450):
                                     * salted-only single-mode (8)
                                     * Eksblowfish. Salt buffer carries
                                     * the full 60-char $2[abxy]$NN$
                                     * crypt(3) line; kernel decodes cost
                                     * + raw 16-byte salt inside
                                     * template_finalize. Hit-replay arm
                                     * below routes via bf_encode_23 +
                                     * JudyJ[JOB_BCRYPT] + prfound (NOT
                                     * through checkhashbb/salt/key).
                                     * FINAL Phase 2d sub-phase. */
                                    g->op == JOB_BCRYPT ||
                                    /* a generic hx walker type with a salt or user */
                                    gpu_hx_generic_channel(g->op) != 0);
                uint32_t nsalts_for_decode =
                    is_salted_op ? (uint32_t)nsalts_packed : 1u;
                if (nsalts_for_decode == 0u) nsalts_for_decode = 1u;
                /* Salt index carried out of band by the dispatch, when it
                 * published one for every stored hit (gpujob.h). */
                const uint32_t *hit_salt =
                    (is_salted_op && gpu_dispatch_hit_salt[0]
                     && gpu_dispatch_hit_salt_n[0] >= (uint32_t)stored)
                    ? gpu_dispatch_hit_salt[0] : NULL;

                /* The text that used to sit here said BF chunk-as-job is
                 * "OUT OF SCOPE on Metal", that the OpenCL twin's
                 * `b71_mask_size = g->bf_num_masks` branch "does NOT apply
                 * here", and that a bf_chunk=1 slot would fall back to a
                 * mask_size=1 decode.  ALL THREE WERE STALE, and it printed
                 * a warning asserting a defect that does not exist.
                 *
                 * The chunk-range decode landed with the mask-range fix
                 * after mdxfind.c 1.602 and is live right here: b71_mask_size
                 * above takes g->bf_num_masks when it is set, and the
                 * mask_idx_abs computation below re-adds g->bf_mask_start and
                 * widx * g->bf_offset_per_word unconditionally.  Both terms
                 * are 0 on an unchunked run, so that case is unchanged.
                 *
                 * The PRODUCER is now present on Metal too (mdxfind.c log
                 * "Brute force on Metal: widen the chunk-as-job producer"),
                 * so g->bf_chunk is live here.  Unsalted bf_fast chunks are
                 * served by the async ring and its dedicated metal_bf_replay
                 * and never reach this loop; a SALTED or otherwise bf_fast-
                 * ineligible BF chunk does, and decodes correctly here.  The
                 * earlier note that the producer "is still missing on Metal
                 * / g->bf_chunk is 0 on every Metal job" was stale. */

                for (int h = 0; h < stored; h++) {
                    uint32_t *entry = hits + h * GPU_HIT_STRIDE;
                    uint32_t widx          = entry[0];
                    uint32_t combined_ridx = entry[1];
                    int      iter_num      = (int)entry[2];

                    /* Phase 2c three-axis decompose. Kernel packed:
                     *   combined_ridx = ((rule_idx * mask_size +
                     *                     mask_idx_local) *
                     *                    num_salts_per_page) + salt_local
                     * where num_salts_per_page = nsalts_packed in Phase 2c
                     * (one dispatch covers the whole list). Recover
                     * salt_local first (mod nsalts_for_decode), then
                     * mask_idx (mod mask_size), then ridx (remainder).
                     * For unsalted ops nsalts_for_decode==1 so the
                     * salt mod is always 0 and ridx/mask collapse to
                     * Phase 2b layout bit-identical. */
                    uint32_t salt_idx_global, tmp;
                    if (hit_salt) {
                        salt_idx_global = hit_salt[h];
                        tmp             = combined_ridx;
                    } else {
                        salt_idx_global =
                            (uint32_t)((uint64_t)combined_ridx % nsalts_for_decode);
                        tmp =
                            (uint32_t)((uint64_t)combined_ridx / nsalts_for_decode);
                    }
                    uint32_t mask_idx = (uint32_t)((uint64_t)tmp % b71_mask_size);
                    uint32_t ridx     = (uint32_t)((uint64_t)tmp / b71_mask_size);
                    /* -a: split the dot digit off exactly as the kernel does
                     * -- axis = dot * C + position, C published by the dispatch
                     * (gpujob.h gpu_dispatch_dot_base, checklist 74).  0 = no
                     * dot radix: dot_idx 0, mask_idx as is. */
                    uint32_t dot_idx = 0u;
                    if (gpu_dispatch_dot_base[0] > 0u) {
                        dot_idx  = (uint32_t)((uint64_t)mask_idx
                                              / gpu_dispatch_dot_base[0]);
                        mask_idx = (uint32_t)((uint64_t)mask_idx
                                              % gpu_dispatch_dot_base[0]);
                    }

                    if (widx >= g->packed_count) continue;
                    if ((int)ridx >= gpu_rule_count) continue;

                    /* MD5UC iteration-1 suppression (2026-08-30).
                     *
                     * The CPU JOB_MD5UC arm (mdxfind.c case JOB_MD5UC)
                     * computes the iter-1 digest md5(pass) but does NOT
                     * call checkhash on it -- it falls into MDstart with
                     * x = 2, because the iter-1 digest is byte-identical
                     * to MD5x01 and is reported by the MD5 op instead.
                     *
                     * The shared MD5 template kernel has no such notion:
                     * it probes the compact table at EVERY iteration
                     * including the first (the algo_mode=1 uppercase-hex
                     * branch only fires between iterations). Dropping the
                     * iter-1 hit here is what keeps Metal MD5UC output
                     * byte-identical to the CPU. Doing it host-side rather
                     * than in the kernel is deliberate: params.algo_mode
                     * == 1u means different things to other families
                     * (MD5UCSALT, SHA512CRYPTMD5), so a kernel-side skip
                     * in the shared metal_template.metal would misfire. */
                    if (g->op == JOB_MD5UC && iter_num == 1) continue;
                    if (b71_mask_active && (uint64_t)mask_idx >= b71_mask_size) continue;
                    if (is_salted_op &&
                        (int)salt_idx_global >= nsalts_packed) continue;

                    /* Phase 2c salt-entry resolve. pack_map[salt_idx_global]
                     * -> snap_idx -> saltsnap[snap_idx] yields the salt
                     * bytes for checkhashsalt. Mirrors gpu/gpujob_opencl.c
                     * lines 1465-1475. */
                    char *salt_bytes = NULL;
                    int   salt_len_b = 0;
                    struct saltentry *salt_snap_entry = NULL;
                    if (is_salted_op) {
                        int snap_idx = pack_map[salt_idx_global];
                        if (snap_idx < 0) continue;
                        salt_snap_entry = &saltsnap[snap_idx];
                        salt_bytes      = salt_snap_entry->salt;
                        salt_len_b      = salt_snap_entry->saltlen;
                    }

                    /* Decode the candidate hash from the hit entry. Width
                     * depends on op: MD5/MD4 family = 4 words; SHA-1 = 5
                     * words; future SHA families up to 16 (SHA-512). Per
                     * metal_gpu_hash_words() above; mirrors the OpenCL
                     * twin gpu/gpujob_opencl.c:1478-1481. The kernel
                     * EMIT_HIT_N variant emits exactly N digest words at
                     * hits[_base+3..+3+N-1]; reading the wrong width
                     * leaves curin.i[N..16] uninitialized and
                     * hybrid_check's full-digest memcmp fails — that was
                     * the Phase 2d.3.1 SHA-1 canary bug. */
                    {
                        int hw = metal_gpu_hash_words(g->op);
                        if (hw > 16) hw = 16;  /* defensive: curin.i has 16 uint32 */
                        for (int w = 0; w < hw; w++) curin.i[w] = entry[3 + w];
                    }

                    /* Recover original word from packed_buf. */
                    /* The slot's word_offset array is NO LONGER guaranteed
                     * untagged.  The -k pack site writes head_len into bits
                     * 22-29 of the entry it emits (plan row 6), because a key
                     * suffix has no marker byte for the replay to scan for the
                     * way '@' serves -E.  So mask here, exactly as every device
                     * reader does.  Masking is a no-op on an untagged entry, so
                     * every existing path is unchanged. */
                    uint32_t raw_woff = g->word_offset[widx];
                    uint32_t pos = raw_woff & WOFF_H_OFF_MASK;
                    if (pos >= g->packed_pos) continue;
                    /* 2-byte little-endian length header; see the pack site in
                     * mdxfind.c.  plen must be wider than uint8_t now. */
                    uint32_t plen = (uint32_t)(uint8_t)g->packed_buf[pos]
                                 | ((uint32_t)(uint8_t)g->packed_buf[pos + 1] << 8);
                    if (pos + 2 + plen > g->packed_pos) continue;
                    char *pword = g->packed_buf + pos + 2;

                    /* -E / -a: split at the first '@', exactly as the host
                     * tagger and the kernel do.  Recomputed rather than read
                     * back from word_offset BY DESIGN: this reads the JOBG
                     * SLOT's array, which is deliberately left untagged -- only
                     * the payload copy carries head_len -- and all three agree
                     * by construction, scanning the same bytes for the same
                     * byte.  OpenCL twin gpujob_opencl.c. */
                    /* Prefer the head_len TAG the -k pack site wrote (plan
                     * row 6); fall back to the '@' scan when there is none,
                     * which is every -E/-a run.  With -E AND -k the tag is
                     * deliberately absent and the scan is right: head is the
                     * local part, tail is domain+key.  OpenCL twin is
                     * identical. */
                    int el_h = (int)plen, el_t = 0;
                    uint32_t head_raw = (raw_woff >> WOFF_H_HEAD_SHIFT)
                                        & WOFF_H_HEAD_MASK;
                    if (head_raw) {
                        el_h = (int)head_raw - 1;        /* stored biased by 1 */
                        if (el_h > (int)plen) el_h = (int)plen;
                        el_t = (int)plen - el_h;
                    } else if (EmailLocal || Email) {
                        for (uint32_t _i = 0; _i < plen; _i++) {
                            if (pword[_i] == '@') { el_h = (int)_i; break; }
                        }
                        el_t = (int)plen - el_h;
                    }
                    /* A placeholder entry: [len16][word][key][domain]
                     * [head16][key16].  OpenCL twin gpujob_opencl.c. */
                    int seg_kl = 0;
                    if (gpu_seg_run) {
                        if (pos + 6 + plen > g->packed_pos) continue;
                        el_h = (int)(uint8_t)pword[plen]
                             | ((int)(uint8_t)pword[plen + 1] << 8);
                        seg_kl = (int)(uint8_t)pword[plen + 2]
                               | ((int)(uint8_t)pword[plen + 3] << 8);
                        if (el_h + seg_kl > (int)plen) continue;
                        el_t = (int)plen - el_h;
                    }

                    /* Map GPU rule index -> original Rules[] index.
                     * slot 0 = synthetic `:` no-rule pass: skip the applyrule
                     * replay and use the word directly.  0 is already the correct
                     * RuleCnt[] "No rule" bucket. */
                    int rslot = gpu_rule_slot[ridx];   /* 1-BASED RuleCnt[] index; 0 = no-rule pass */
                    int out_len;
                    if (rslot == 0) {
                        /* -E: the LOCAL PART here; the domain is appended after
                         * the mask block so the order matches the kernel. */
                        memcpy(synthetic_job.line, pword, (size_t)el_h);
                        synthetic_job.line[el_h] = 0;
                        out_len = el_h;
                        synthetic_job.Ruleindex = 0;
                    } else {
                        if (rslot < 1 || rslot > (int)Numrules) continue;

                        memcpy(synthetic_job.line, pword, (size_t)el_h);
                        synthetic_job.line[el_h] = 0;

                        char *rule_bc = (_rule_ptr_cache && _rule_ptr_nrules == (int)Numrules)
                                        ? _rule_ptr_cache[rslot - 1]
                                        : NULL;
                        if (!rule_bc) continue;

                        /* UTF-32 path: ask the module which engine the DEVICE
                         * used, using the device's OWN capability bits and its
                         * own packed stream -- there is deliberately no second
                         * opinion here.  GPU_U32_REPLAY_BYTE means "byte arm",
                         * and then the call below is the unchanged one.  The
                         * returned contract is applyrule's, so the -1/-2
                         * handling that follows is unchanged too.
                         *
                         * Byte-for-byte the OpenCL twin at gpujob_opencl.c
                         * 2361-2437; the two replays must agree because the
                         * acceptance gate compares each backend against the
                         * same CPU answer. */
                        int new_len = GPU_U32_REPLAY_BYTE;
                        if (gpu_u32_active())
                            new_len = gpu_u32_replay_apply(synthetic_job.line,
                                                           el_h      , ridx,
                                                           _tpass, MAXLINE);
                        if (new_len == GPU_U32_REPLAY_BYTE)
                            new_len = applyrule(synthetic_job.line, _tpass, el_h,
                                                rule_bc, &_ws);
                        /* ---- THE NO-OP RE-ATTRIBUTION, BOTH ARMS ----------
                         *
                         * `new_len == -2` means the rule's output EQUALS its
                         * input.  Dropping it loses a recovery, measured TWICE
                         * -- once per engine arm -- and the full account with
                         * the numbers is in gpu/gpujob_opencl.c at this same
                         * site.  In short:
                         *   UTF-32 arm, 27 rules:  control.md5 gave 28,443 of
                         *     28,444; missing $HEX[e88ab1e59bad] (花园), whose
                         *     own md5 was the target, because a no-op `u` on
                         *     CJK won the on-GPU dedup bit and the replay then
                         *     discarded it.
                         *   BYTE arm, 100k rules:  the fix was first scoped to
                         *     the UTF-32 arm, which held at 27 rules and failed
                         *     at 100,000 -- byte path 24,147 of 24,148, and
                         *     under -8 the loss MOVED to $HEX[acbc], a class-I
                         *     word that takes the byte arm.
                         *
                         * If the output equals the input then the candidate IS
                         * the original word and its digest matched a loaded
                         * target, so it is a genuine recovery -- exactly what
                         * the no-rule pass would have emitted.  Re-attribute to
                         * Ruleindex 0 ("No rule"), where the CPU credits it.
                         * The argument never mentions the engine, which is why
                         * the original scoping was wrong.
                         *
                         * Metal returned 24,276 on the fixture where OpenCL
                         * returned 24,275, because it sub-batches the rule axis
                         * and a different lane won the bit.  A defect whose
                         * visibility depends on chunk size is one to fix, not
                         * to characterise. */
                        if (new_len == -2) {
                            /* -E: the LOCAL part -- the mask block and the domain
                             * rejoin both still run below, so the full address here
                             * would mask around the domain and then append it a
                             * second time.  OpenCL twin gpujob_opencl.c. */
                            memcpy(synthetic_job.line, pword, (size_t)el_h);
                            synthetic_job.line[el_h] = 0;
                            out_len = el_h;
                            synthetic_job.Ruleindex = 0;   /* No rule */
                            goto u32_noop_reattributed;
                        }
                        if (new_len < 0) {
                            /* Only -1 (the rule FAILED) reaches here now; -2 is
                             * re-attributed above.  The historical reason for
                             * dropping -2 -- double emission and -Z inflation --
                             * is preserved by crediting rule 0 rather than this
                             * rule. */
                            continue;
                        } else {
                            memcpy(synthetic_job.line, _tpass, new_len);
                            synthetic_job.line[new_len] = 0;
                            out_len = new_len;
                        }
                        synthetic_job.Ruleindex = rslot;
                    }
                    u32_noop_reattributed: ;

                    /* -a dot axis: reproduce the DEVICE's dot insertion,
                     * between the rule and the mask, exactly as the kernel
                     * orders it.  The dot bitmask is the OUTERMOST digit of
                     * mask_idx, split off above (dot_idx) by the divide the
                     * kernel does against the same published C, so there is no
                     * second opinion about which dotting ran.  Metal twin of
                     * gpu/gpujob_opencl.c.
                     *
                     * Getting this wrong does not lose a hit: it emits a
                     * CORRECT digest with a plaintext that does not hash to it.
                     *
                     * Gated on Email, NOT on b71_mask_active: the dot axis has
                     * no mask positions of its own, which is the whole reason
                     * the position test was the wrong gate here. */
                    if (Email && out_len > 0) {
                        uint64_t _dot = (uint64_t)dot_idx;
                        if (_dot != 0ULL) {
                            int _dw = out_len;
                            int _nd = 0, i, j;
                            if (_dw > 24) _dw = 24;   /* EMAIL_DOT_WIDTH_MAX */
                            for (i = 0; i < _dw; i++)
                                if (_dot & (1ULL << i)) _nd++;
                            if (_nd > 0 && out_len + _nd < MAXLINE) {
                                j = out_len + _nd - 1;
                                for (i = out_len - 1; i >= 0; i--) {
                                    if (i < _dw && (_dot & (1ULL << i)))
                                        synthetic_job.line[j--] = '.';
                                    synthetic_job.line[j--] = synthetic_job.line[i];
                                }
                                out_len += _nd;
                                synthetic_job.line[out_len] = 0;
                            }
                        }
                    }

                    /* Phase 2b row 5: prepend+append the mask characters to
                     * the candidate plaintext. Mirrors gpu/gpujob_opencl.c
                     * lines 1555-1663 (WITHOUT the BF mask_idx_abs re-add —
                     * Phase 2b has no BF on Metal so mask_idx_abs ==
                     * mask_idx_local). */
                    if (gpu_seg_run) {
                        uint64_t _mi = (uint64_t)g->bf_mask_start
                            + (uint64_t)widx * (uint64_t)g->bf_offset_per_word
                            + (uint64_t)mask_idx;
                        out_len = gpu_seg_replay(_mi, synthetic_job.line,
                                      out_len, pword + el_h, seg_kl,
                                      pword + el_h + seg_kl, el_t - seg_kl,
                                      (int)sizeof(synthetic_job.line) - 1);
                        if (out_len < 0) continue;
                        synthetic_job.line[out_len] = 0;
                        el_t = 0;           /* key and domain are placed */
                    } else
                    if (b71_mask_active) {
                        int npre = gpu_mask_n_prepend;
                        int napp = gpu_mask_n_append;
                        if (npre > 32) npre = 32;
                        if (napp > 32) napp = 32;
                        /* append_combos = product(sizes[npre..npre+napp)). */
                        uint64_t append_combos = 1u;
                        for (int j = 0; j < napp; j++) {
                            int sz = MASK_WIRE_SZ(gpu_mask_sizes[npre + j]);
                            if (sz <= 0) sz = 1;
                            append_combos *= (uint64_t)sz;
                        }
                        if (append_combos == 0u) append_combos = 1u;
                        /* Re-add the chunk base unconditionally.  The kernel
                         * emits an index LOCAL to the range it was given and
                         * builds the absolute one the same way
                         * (metal_template.metal ~602).  Both terms are 0 on an
                         * unchunked run, so that case is unchanged; on a
                         * chunked one, leaving them off decoded the hit at the
                         * wrong mask position and printed a plaintext that does
                         * not produce the hash. */
                        uint64_t mask_idx_abs = (uint64_t)g->bf_mask_start
                            + (uint64_t)widx * (uint64_t)g->bf_offset_per_word
                            + (uint64_t)mask_idx;
                        uint64_t prepend_idx  = mask_idx_abs / append_combos;
                        uint64_t append_idx   = mask_idx_abs % append_combos;

                        char prepend_chars[32];
                        char append_chars[32];
                        /* Decode prepend chars (positions [0..npre) in
                         * mask_charsets layout). Last position innermost. */
                        {
                            uint64_t remaining = prepend_idx;
                            for (int k = 0; k < npre; k++) {
                                int i = npre - 1 - k;
                                int sz = MASK_WIRE_SZ(gpu_mask_sizes[i]);
                                if (sz <= 0) sz = 1;
                                int pidx = (int)(remaining % (uint64_t)sz);
                                remaining /= (uint64_t)sz;
                                prepend_chars[i] = (char)gpu_mask_charsets_host[i][pidx];
                            }
                        }
                        /* Decode append chars (positions [npre..npre+napp)). */
                        {
                            uint64_t remaining = append_idx;
                            for (int k = 0; k < napp; k++) {
                                int i = napp - 1 - k;
                                int row = npre + i;
                                int sz = MASK_WIRE_SZ(gpu_mask_sizes[row]);
                                if (sz <= 0) sz = 1;
                                int pidx = (int)(remaining % (uint64_t)sz);
                                remaining /= (uint64_t)sz;
                                append_chars[i] = (char)gpu_mask_charsets_host[row][pidx];
                            }
                        }
                        /* Assemble [prepend][rule_output][append] in
                         * synthetic_job.line. Shift rule output right by
                         * npre via memmove (handles overlap), then write
                         * prepend at the front and append at the end. */
                        if (out_len + npre + napp <= (int)(MAXLINE + 60)) {
                            if (npre > 0) {
                                memmove(synthetic_job.line + npre,
                                        synthetic_job.line,
                                        (size_t)out_len);
                                for (int i = 0; i < npre; i++) {
                                    synthetic_job.line[i] = prepend_chars[i];
                                }
                            }
                            for (int i = 0; i < napp; i++) {
                                synthetic_job.line[npre + out_len + i] =
                                    append_chars[i];
                            }
                            out_len += npre + napp;
                            synthetic_job.line[out_len] = 0;
                        }
                    }

                    /* -E / -a: rejoin the domain -- LAST, after the mask block,
                     * mirroring the kernel and the CPU path.  el_t is 0 for every
                     * run that is not -E, so this is one path.  OpenCL twin. */
                    if (el_t > 0 && out_len + el_t < MAXLINE) {
                        memcpy(synthetic_job.line + out_len, pword + el_h, (size_t)el_t);
                        out_len += el_t;
                        synthetic_job.line[out_len] = 0;
                    }
                    synthetic_job.clen = out_len;
                    synthetic_job.pass = synthetic_job.line;

                    /* Phase 2c: salted dispatch routing. Mirrors
                     * gpu/gpujob_opencl.c:1700-2358 with the iter-aware
                     * switch collapsed.
                     *   JOB_MD5SALT iter==1 -> checkhashkey (no iter
                     *     suffix in label; matches CPU MD5SALT path at
                     *     mdxfind.c:22198).
                     *   JOB_MD5SALT iter > 1 -> checkhashsalt (xNN
                     *     suffix; matches CPU MD5SALT path at
                     *     mdxfind.c:22207).
                     *   JOB_MD5PASSSALT (Phase 2d.2.4) -> always
                     *     checkhashsalt — no iter==1 special case (mirrors
                     *     gpujob_opencl.c:1114-1700 routing; CPU path at
                     *     mdxfind.c:16655 always emits MD5PASSSALTxNN).
                     *   JOB_MD5SALTPASS (Phase 2d.2.5) -> always
                     *     checkhashsalt — same routing as MD5PASSSALT
                     *     (CPU path at mdxfind.c:16884-16914 always emits
                     *     MD5SALTPASSxNN via checkhashsalt, no iter==1
                     *     special case).
                     * On successful match, MTL_PV_DEC the salt's pending
                     * counter so subsequent dispatches skip it. */
                    if (is_salted_op) {
                        int hit = 0;
                        if ((g->op == JOB_MD5SALT ||
                             g->op == JOB_MD5UCSALT ||
                             g->op == JOB_MD5revMD5SALT ||
                             g->op == JOB_MD5sub8_24SALT ||
                             /* e347 too: same MD5SALTstart block on the CPU. */
                             g->op == JOB_MD5MD5SALT) && iter_num == 1) {
                            /* 2026-10-14: mirrors gpujob_opencl.c 1.172.
                             * e350 / e541 / e542 were missing from this test
                             * although they share both the kernel (algo_mode
                             * 1/2/3) and the CPU round-1 convention -- their
                             * CPU arm is the same shared MD5SALTstart block,
                             * reporting x==1 through checkhashkeylen. Falling
                             * through to the generic arm reported them via
                             * checkhashsalt with iter_num==1, so Metal emitted
                             * "MD5UCSALTx01" where the CPU emitted
                             * "MD5UCSALT". Bare is the correct form, and the
                             * designator is what mdsplit routes on. Measured
                             * on dev3 (M2 Max) before the fix: hash and
                             * plaintext already identical, label alone split.
                             * Left alone deliberately: e347 JOB_MD5MD5SALT,
                             * whose CPU arm really does emit the xNN form. */
                            hit = checkhashkeylen(&curin, hexlen,
                                               salt_bytes, salt_len_b,
                                               &synthetic_job);
                        } else if (g->op == JOB_HMAC_BLAKE2S ||
                                   g->op == JOB_HMAC_STREEBOG256_KSALT ||
                                   g->op == JOB_HMAC_STREEBOG256_KPASS ||
                                   g->op == JOB_HMAC_STREEBOG512_KSALT ||
                                   g->op == JOB_HMAC_STREEBOG512_KPASS ||
                                   g->op == JOB_HMAC_MD5_KPASS         ||  /* e792 */
                                   g->op == JOB_HMAC_SHA1_KPASS        ||  /* e793 */
                                   g->op == JOB_HMAC_SHA224_KPASS      ||  /* e794 */
                                   g->op == JOB_HMAC_SHA256_KPASS      ||  /* e795 */
                                   g->op == JOB_HMAC_SHA384_KPASS      ||  /* e796 */
                                   g->op == JOB_HMAC_SHA512_KPASS      ||  /* e797 */
                                   g->op == JOB_HMAC_RMD160_KPASS      ||  /* e798 */
                                   g->op == JOB_HMAC_RMD320_KPASS      ||  /* e799 */
                                   g->op == JOB_HMAC_MD5             ||  /* e214 */
                                   g->op == JOB_HMAC_SHA1            ||  /* e215 */
                                   g->op == JOB_HMAC_SHA224          ||  /* e216 */
                                   g->op == JOB_HMAC_SHA256          ||  /* e217 */
                                   g->op == JOB_HMAC_SHA384          ||  /* e543 */
                                   g->op == JOB_HMAC_SHA512          ||  /* e218 */
                                   g->op == JOB_HMAC_RMD160          ||  /* e211 */
                                   g->op == JOB_HMAC_RMD320) { /* e213 */
                            /* Phase 2d.7d: HMAC ops route via checkhashsalt
                             * with iter=0 (NOT iter_num). max_iter is forced
                             * to 1 host-side; the HMAC body runs inside
                             * template_finalize, kernel emits iter_num=1, but
                             * the CPU output convention is iter=0 (no `xNN`
                             * suffix). Mirrors gpu/gpujob_opencl.c:1903-1947
                             * routing for the 5 HMAC ops. */
                            hit = checkhashsalt(&curin, hexlen,
                                                salt_bytes, salt_len_b,
                                                0,
                                                &synthetic_job);
                        } else if (g->op == JOB_PHPBB3) {
                            /* Phase 2d.8a.1: PHPBB3 routing. CPU semantics
                             * at mdxfind.c:13620 calls checkhashbb(curin,
                             * 32, s1, job) where s1 is the full 12-byte
                             * "$H$<cost><8>" salt prefix from
                             * saltsnap[si].salt. The hit-replay arm
                             * mirrors gpu/gpujob_opencl.c:1964-1967 byte-
                             * for-byte (the slab-path arm at line 1682
                             * also used checkhashbb). hexlen=32 = 32 hex
                             * chars / 16 bytes (4 LE uint32 = HASH_WORDS=4
                             * = MD5 width, which is the metal_gpu_hash_-
                             * words default arm return value). max_iter
                             * is forced to 1 host-side; the algorithm's
                             * internal iter count is decoded from
                             * salt_bytes[3] inside template_finalize. NOT
                             * routed through checkhashkey/checkhashsalt
                             * because PHPBB3 has its own bb-specific
                             * output format (phpitoa64-encoded 22-char
                             * hash + the salt prefix), distinct from the
                             * HMAC families' hex-encoded outputs. */
                            hit = checkhashbb(&curin, hexlen,
                                              salt_bytes,
                                              &synthetic_job);
                        } else if (g->op == JOB_MD5CRYPT) {
                            /* Phase 2d.8a.2: MD5CRYPT routing. CPU
                             * semantics at mdxfind.c:13071 calls
                             * hybrid_check(curin.h, 16, &match_len,
                             * &match_flags) on the 16-byte binary MD5
                             * digest, then reconstructs "$1$<salt>$
                             * <22-char-phpitoa64>" via the
                             * md5crypt_b64encode helper. We mirror the
                             * OpenCL twin arm at gpujob_opencl.c:1986-
                             * 2008 byte-for-byte (probe + reconstruct +
                             * prfound). NOT routed through checkhashbb /
                             * checkhashkey / checkhashsalt because
                             * MD5CRYPT has its own bespoke output format
                             * (phpitoa64-encoded 22-char hash with custom
                             * byte permutation distinct from PHPBB3's).
                             * hit stays 0: this arm does its own
                             * MTL_PV_DEC + prfound inline (mirroring the
                             * OpenCL twin's slab arm); the outer salt-
                             * snap MTL_PV_DEC at "if (hit &&
                             * salt_snap_entry)" is gated by hit==0, so
                             * leaving hit=0 keeps PV accounting
                             * single-path. */
                            hit = 0;
                            if (salt_snap_entry) {
                                int match_len;
                                unsigned short *match_flags;
                                int hf = hybrid_check((const unsigned char *)curin.h,
                                                      16,
                                                      &match_len, &match_flags);
                                if (hf && (Contfound || MF_TAKE(match_flags, g->op))) {
                                    *match_flags = g->op;
                                    if (MTL_PV_DEC(salt_snap_entry->PV)) _salts_retired_since_refresh++;
                                    char *sp = salt_snap_entry->salt;
                                    int splen = salt_snap_entry->saltlen;
                                    char mdbuf[128];
                                    memcpy(mdbuf, sp, splen);
                                    md5crypt_b64encode((const unsigned char *)curin.h,
                                                       mdbuf + splen);
                                    prfound(&synthetic_job, mdbuf);
                                }
                            }
                        } else if (g->op == JOB_SHA256CRYPT) {
                            /* Phase 2d.8b: SHA256CRYPT routing. CPU
                             * semantics at mdxfind.c:12290 (cryptlen=32
                             * branch) computes 32-byte SHA-256 digest
                             * in curin.h, then reconstructs "$5$[rounds
                             * =N$]<salt>$<43-base64>" via the cryptlen
                             * =32 b64 byte-permutation table at mdxfind
                             * .c:12753-12980 (wrapped in sha256crypt_-
                             * b64encode helper above). Mirrors gpujob_-
                             * opencl.c:2031-2073 byte-for-byte. NOT
                             * routed through checkhashbb / checkhashkey
                             * / checkhashsalt because SHA256CRYPT has
                             * its own bespoke output format (43-char
                             * base64 with the 32-byte permutation
                             * distinct from MD5CRYPT's 22-char or
                             * PHPBB3's 22-char encodings). hit stays 0:
                             * this arm does its own MTL_PV_DEC + prfound
                             * inline; outer salt-snap MTL_PV_DEC gate is
                             * `hit && salt_snap_entry`, leaving hit=0
                             * keeps PV accounting single-path. The last-
                             * `$` prefix-len scan handles "$5$[rounds=N
                             * $]<salt>$<43-b64>" -- phpitoa64 alphabet
                             * (./0-9A-Za-z) excludes '$', so the final
                             * '$' reliably terminates the salt prefix.
                             * Output buffer: salt prefix (up to ~30
                             * bytes incl rounds=N$) + 43-char b64 + NUL
                             * -- mdbuf[128] is comfortably oversized.
                             * Phase 2 of Unix-crypt ladder on Metal. */
                            /* Typesalt now holds the SETTING, not the
                             * line: see the gpujob_opencl.c twin and
                             * shacrypt_claim (mdxfind.c). */
                            hit = 0;
                            if (salt_snap_entry && salt_snap_entry->saltlen + 44 <= 256) {
                                char mdbuf[256];
                                int c;
                                memcpy(mdbuf, salt_snap_entry->salt, salt_snap_entry->saltlen);
                                sha256crypt_b64encode((const unsigned char *)curin.h,
                                                      mdbuf + salt_snap_entry->saltlen);
                                c = shacrypt_claim(g->op, mdbuf);
                                if (c) {
                                    if (c == 2) _salts_retired_since_refresh++;
                                    prfound(&synthetic_job, mdbuf);
                                }
                            }
                        } else if (g->op == JOB_SHA512CRYPT ||
                                   g->op == JOB_SHA512CRYPTMD5) {
                            /* Phase 2d.8b: SHA512CRYPT + SHA512CRYPTMD5
                             * routing. CPU semantics at mdxfind.c:12290
                             * (cryptlen=64 branch) computes 64-byte SHA-
                             * 512 digest in curin.h, then reconstructs
                             * "$6$[rounds=N$]<salt>$<86-base64>" via the
                             * cryptlen=64 b64 byte-permutation table at
                             * mdxfind.c:12361-12780 (wrapped in
                             * sha512crypt_b64encode helper above).
                             * SHA512CRYPTMD5 shares this arm verbatim
                             * because BOTH ops produce the same $6$
                             * output format and Typesalt entries
                             * (mdxfind.c:47049-47087 inserts the SAME
                             * line into BOTH Judy arrays). The kernel-
                             * side MD5-preprocess (algo_mode=1u) is
                             * upstream of the SHA-crypt chain and does
                             * NOT change the output format. Mirrors
                             * gpujob_opencl.c:2127-2159 byte-for-byte.
                             * NOT routed through checkhashbb /
                             * checkhashkey / checkhashsalt because
                             * SHA512CRYPT has its own bespoke output
                             * format (86-char base64 with the 64-byte
                             * permutation distinct from SHA256CRYPT's
                             * 43-char or MD5CRYPT's 22-char encodings).
                             * hit stays 0: this arm does its own
                             * MTL_PV_DEC + prfound inline; outer salt-
                             * snap MTL_PV_DEC gate is `hit && salt_-
                             * snap_entry`, leaving hit=0 keeps PV
                             * accounting single-path. *match_flags =
                             * g->op preserves per-op deduplication (a
                             * $6$ line matched as JOB_SHA512CRYPT is
                             * not re-emitted as JOB_SHA512CRYPTMD5
                             * within the same hit record, and vice
                             * versa). Output buffer: salt prefix (up to
                             * ~30 bytes incl rounds=N$) + 86-char b64 +
                             * NUL = up to 117 bytes -- mdbuf[128] is
                             * comfortably oversized. Phases 3 + 4 of
                             * Unix-crypt ladder on Metal (FINAL
                             * phase). */
                            /* Typesalt now holds the SETTING, not the
                             * line: see the gpujob_opencl.c twin and
                             * shacrypt_claim (mdxfind.c), which looks the
                             * built line up in the shared JudyJ, claims it
                             * and retires it from both $6$ types. */
                            hit = 0;
                            if (salt_snap_entry && salt_snap_entry->saltlen + 87 <= 256) {
                                char mdbuf[256];
                                int c;
                                memcpy(mdbuf, salt_snap_entry->salt, salt_snap_entry->saltlen);
                                sha512crypt_b64encode((const unsigned char *)curin.h,
                                                      mdbuf + salt_snap_entry->saltlen);
                                c = shacrypt_claim(g->op, mdbuf);
                                if (c) {
                                    if (c == 2) _salts_retired_since_refresh++;
                                    prfound(&synthetic_job, mdbuf);
                                }
                            }
                        } else if (g->op == JOB_BCRYPT) {
                            /* Phase 2d.9b: BCRYPT routing. The GPU
                             * emits 6 LE uint32 words = 24 bytes in
                             * curin.i[0..5] (raw byte stream after the
                             * kernel's BE->LE swap at metal_bcrypt_core
                             * step 8). Hit-replay reconstructs the
                             * 60-char "$2[abxy]$NN$<22-b64-salt>
                             * <31-b64-hash>" crypt(3) hash via metal_-
                             * bf_encode_23 (NEW helper above; duplicated
                             * with citation from gpu/gpujob_opencl.c
                             * bf_encode_23 per project_hx_algo_dedup.md
                             * discipline since the OpenCL helper is
                             * static and TU-local). Probes JudyJ[JOB_-
                             * BCRYPT] for the full 60-char string and
                             * uses CAS dedup (atomic compare-and-swap
                             * 0 -> 1 on the Judy value), mirroring the
                             * OpenCL twin's JOB_BCRYPT arm at gpu/
                             * gpujob_opencl.c:2284-2347 byte-for-byte.
                             * NOT routed through checkhashbb / check-
                             * hashkey / checkhashsalt because BCRYPT
                             * has its own bespoke output format (60-
                             * char crypt(3) hash, distinct from
                             * MD5CRYPT's $1$/PHPBB3's $H$ shapes).
                             * hit stays 0 (this arm does its own MTL_-
                             * PV_DEC + prfound inline; outer salt-snap
                             * MTL_PV_DEC gate is `hit && salt_snap_-
                             * entry`, leaving hit=0 keeps PV accounting
                             * single-path). Uses salt_snap_entry +
                             * salt_bytes + salt_len_b per feedback_-
                             * rules_engine_hit_replay_vars.md (rules-
                             * engine context, NOT slab `sidx`).
                             *
                             * Display password: FULL post-rule plaintext
                             * (NO clamp). CPU does NOT clamp display
                             * for BCRYPT -- the 72-byte truncation is
                             * INSIDE BF_set_key, not at display. Q1
                             * user decision 2026-05-08 (DIFFERENT from
                             * DESCRYPT's 8-byte clamp). The post-rule
                             * plaintext at synthetic_job.line is
                             * already at length out_len (populated
                             * above by either the synthetic-`:` arm or
                             * the applyrule replay arm + optional mask
                             * prepend/append); we re-emit it AS-IS
                             * with synthetic_job.clen = out_len. FINAL
                             * Phase 2d sub-phase -- 52nd Metal family. */
                            hit = 0;
                            if (salt_snap_entry) {
                                /* GPU emits 6 LE uint32 = 24 bytes in
                                 * curin.i[0..5]; cast to uchar for
                                 * byte-stream encoding. metal_bf_-
                                 * encode_23 reads first 23 bytes (24th
                                 * is zero pad from BE->LE swap tail
                                 * that BF_encode discards). */
                                unsigned char *raw = (unsigned char *)&curin.i[0];
                                char hashb64[32];
                                metal_bf_encode_23(raw, hashb64);
                                /* Build full 60-char hash: salt prefix
                                 * (28 or 29 chars) + 31-char b64 hash.
                                 * fullhash[80] is comfortably oversized
                                 * for the 60-char standard / 59-char
                                 * $2k variant. */
                                char fullhash[80];
                                int splen = salt_len_b;
                                /* salt_bytes in Typesalt[JOB_BCRYPT]
                                 * is the full 60-char hash line per
                                 * mdxfind.c BCRYPT loader; for
                                 * reconstruction we keep only the
                                 * first 28 (or 29 for $2k$) chars --
                                 * the part BEFORE the 31-char b64
                                 * hash. Mirrors gpu/gpujob_opencl.c
                                 * lines 2320-2325 byte-for-byte. */
                                int prefix_len = (splen > 31) ? splen - 31 : splen;
                                if (prefix_len < 0) prefix_len = 0;
                                if (prefix_len > 64) prefix_len = 64;
                                memcpy(fullhash, salt_bytes, prefix_len);
                                memcpy(fullhash + prefix_len, hashb64, 31);
                                fullhash[prefix_len + 31] = 0;
                                Word_t *HPV;
                                JSLG(HPV, JudyJ[JOB_BCRYPT],
                                     (unsigned char *)fullhash);
                                if (HPV && __sync_bool_compare_and_swap(HPV, 0, 1)) {
                                    if (MTL_PV_DEC(salt_snap_entry->PV)) _salts_retired_since_refresh++;
                                    /* Clamp the display password to the
                                     * 72 bytes BF_set_key read, for CPU
                                     * parity (mdxfind.c BC_Start emit)
                                     * and matching the OpenCL twin at
                                     * gpu/gpujob_opencl.c. Reverses the
                                     * 2026-05-08 Q1 no-clamp decision;
                                     * 2026-10-21. */
                                    int cplen = (out_len > 72) ? 72 : out_len;
                                    synthetic_job.line[cplen] = 0;
                                    synthetic_job.clen = cplen;
                                    prfound(&synthetic_job, fullhash);
                                }
                            }
                        } else if (g->op == JOB_DESCRYPT) {
                            /* Phase 2d.9a: DESCRYPT routing. The GPU
                             * emits pre-FP (l, r) in curin.i[0..1]
                             * (h[2..3] are zero-padded by the kernel to
                             * match the host compact-table layout 4 il +
                             * 4 ir + 8 zero pad). Hit-replay reconstructs
                             * the 13-char crypt(3) hash via metal_des_-
                             * reconstruct (NEW helper above; ports
                             * gpu/gpujob_opencl.c des_reconstruct byte-
                             * for-byte via project_hx_algo_dedup.md
                             * citation since the OpenCL helper is static).
                             * Probes JudyJ[JOB_DESCRYPT] for the 13-char
                             * string and uses CAS dedup (atomic compare-
                             * and-swap 0 -> 1 on the Judy value),
                             * mirroring gpu/gpujob_opencl.c JOB_DESCRYPT
                             * arm at line 2204-2232 byte-for-byte. NOT
                             * routed through checkhashbb / checkhashkey
                             * / checkhashsalt because DESCRYPT has its
                             * own bespoke output format (13-char salt+
                             * 11-base64 crypt(3) hash, distinct from
                             * MD5CRYPT's 22-char b64 or PHPBB3's 22-char
                             * b64). hit stays 0 (this arm does its own
                             * MTL_PV_DEC + prfound inline; outer salt-
                             * snap MTL_PV_DEC gate is `hit && salt_snap_-
                             * entry`, leaving hit=0 keeps PV accounting
                             * single-path). Uses salt_snap_entry +
                             * salt_bytes per feedback_rules_engine_hit_-
                             * replay_vars.md (rules-engine context, NOT
                             * slab `sidx`). Display password CLAMPED TO
                             * 8 BYTES per CPU parity (mirrors mdxfind.c
                             * :23676-23677 `i = min(len, 8)` for non-
                             * extended salts; Q1 user decision 2026-05-
                             * 08). The post-rule plaintext lives in
                             * synthetic_job.line (already populated above
                             * by the synthetic-`:` arm or the applyrule
                             * replay arm + optional mask prepend/append);
                             * we re-clamp the LENGTH for display while
                             * preserving the underlying buffer (the
                             * kernel hashed only the first 8 bytes of the
                             * post-rule candidate: its own `if (plen > 8)
                             * plen = 8;` in template_finalize; the pack
                             * site no longer cuts the word before the
                             * rule). Phase 5 of Unix-crypt
                             * ladder on Metal -- LAST Unix-crypt op. */
                            hit = 0;
                            if (salt_snap_entry) {
                                char desbuf[64];
                                metal_des_reconstruct(curin.i[0], curin.i[1],
                                                      salt_bytes, desbuf);
                                Word_t *HPV;
                                JSLG(HPV, JudyJ[JOB_DESCRYPT],
                                     (unsigned char *)desbuf);
                                if (HPV && __sync_bool_compare_and_swap(HPV, 0, 1)) {
                                    if (MTL_PV_DEC(salt_snap_entry->PV)) _salts_retired_since_refresh++;
                                    /* Q1 (2026-05-08): clamp display
                                     * password to 8 bytes for CPU parity.
                                     * out_len is the post-rule + post-
                                     * mask length already set above; we
                                     * truncate via synthetic_job.clen so
                                     * prfound + downstream printers honor
                                     * the 8-byte cap. The line buffer
                                     * itself stays intact (no mutation
                                     * of bytes 9+). */
                                    int cplen = (out_len > 8) ? 8 : out_len;
                                    synthetic_job.line[cplen] = 0;
                                    synthetic_job.clen = cplen;
                                    prfound(&synthetic_job, desbuf);
                                }
                            }
                        } else if (gpu_hx_generic(g->op)) {
                            /* The generic hx walker: the type's own CPU
                             * code confirms this candidate for this one
                             * salt or user (spec D2). hit stays 0 so the
                             * salt is not decremented twice. Twin of
                             * gpujob_opencl.c. */
                            hit = 0;
                            if (salt_snap_entry)
                                cpu_confirm_enqueue(g->op, synthetic_job.line, out_len,
                                                    synthetic_job.Ruleindex,
                                                    (const unsigned char *)salt_bytes, salt_len_b,
                                                    gpu_hx_generic_channel(g->op),
                                                    (const unsigned char *)&curin.i[0],
                                                    hexlen / 2, (int)iter_num);
                        } else {
                            hit = checkhashsalt(&curin, hexlen,
                                                salt_bytes, salt_len_b,
                                                iter_num,
                                                &synthetic_job);
                        }
                        if (hit && salt_snap_entry) {
                            if (MTL_PV_DEC(salt_snap_entry->PV)) _salts_retired_since_refresh++;
                        }
                    } else {
                        /* Phase 2a/2b: unsalted MD5 -> checkhash.
                         *
                         * Sub-phase 5a.5 (2026-05-22): family hit-replay
                         * recompute. The codegen family kernel emits only
                         * 4 uint32 hash words to the hit record (probe
                         * width). For family digests > 16 bytes (sha1+
                         * rmd160+sha224+sha256+sha384+sha512 outers)
                         * checkhash's hybrid_check needs the FULL digest
                         * to verify against HashDataBuf via the hlen
                         * memcmp. Recompute the full digest from the
                         * matched plaintext via the CPU oracle in
                         * mdxfind.c. The 4-uint probe + full-width
                         * memcmp combination filters false positives
                         * structurally. */
                        if (gpu_hx_generic(g->op)) {
                            /* The generic hx walker: the device only
                             * filters. The type's own CPU code confirms
                             * the candidate and prints it (spec D2); a hit
                             * it cannot confirm is FATAL there. Twin of
                             * gpujob_opencl.c. */
                            cpu_confirm_enqueue(g->op, synthetic_job.line, out_len,
                                                synthetic_job.Ruleindex, NULL, 0, 0,
                                                (const unsigned char *)&curin.i[0],
                                                hexlen / 2, (int)iter_num);
                        } else {
                        if (gpu_codegen_kernelb_family_md5pass_eligible(g->op)
                            && hexlen > 32) {
                            unsigned char _fulldigest[64];
                            int _fdlen = oracle_compute_md5pass_family(
                                g->op, synthetic_job.line,
                                (int)synthetic_job.clen, _fulldigest);
                            if (_fdlen > 0 && _fdlen <= 64) {
                                memcpy(curin.h, _fulldigest, (size_t)_fdlen);
                            }
                        }
                        checkhash(&curin, hexlen, iter_num, &synthetic_job);
                        }
                    }
                }
            }

            /* Flush output buffer */
            if (synthetic_job.outlen > 0) {
                fwrite(outbuf, synthetic_job.outlen, 1, stdout);
                fflush(stdout);
                synthetic_job.outlen = 0;
            }

_rules_hash_acct: ;  /* the proto replay joins here */
            /* Hash accounting: packed_count * gpu_rule_count * mask_size
             * * iter_sum * Maxiter. Phase 2c adds the nsalts fan-out.
             * 2026-05-19: replace bare _nsalt_acct with _iter_sum_acct
             * (gpu_compute_iter_sum) so iterated GPU types (BCRYPT/
             * PHPBB3/DESCRYPT/MD5CRYPT/SHACRYPT/SHA1DRU) multiply by
             * actual rounds rather than salt count alone. For non-iterated
             * types the function returns nsalts_packed*1, bit-identical
             * to the prior accounting. */
            /* A chunked job covers its own slice, so count that, not the
             * whole keyspace once per chunk -- doing the latter multiplied
             * Tothash, and therefore the reported rate and ETA, by the chunk
             * count. Mirrors b71_mask_size_acct in the OpenCL twin. */
            /* Read the size the dispatch ACTUALLY iterated from where it
             * published it (gpujob.h), not rebuilt from gpu_mask_total, which
             * is 1 for a `-a` run with no `-n` and so omitted the dot radix --
             * the 2^N candidates per word that are the whole run.  Same defect
             * the OpenCL twin had; see the note at b71_mask_size_acct there.
             *
             * NOTE the shapes still differ by one candidate per word: this
             * counts packed_count * gpu_rule_count * mask, while OpenCL counts
             * what the dispatch did BEYOND the one-per-line Totallines already
             * holds.  Left alone deliberately -- correcting it would move every
             * existing Metal rate by 1/(rules*mask), which is not the reported
             * bug and would make two numbers move for one fix. */
            uint64_t _mask_size_acct =
                (gpu_dispatch_mask_size[0] > 0)
                ? gpu_dispatch_mask_size[0]
                : ((g->bf_num_masks > 0u)
                   ? (uint64_t)g->bf_num_masks
                   : ((gpu_mask_total > 1) ? gpu_mask_total : 1ull));
            uint64_t _iter_sum_acct =
                (nsalts_packed > 0)
                ? gpu_compute_iter_sum(g->op, saltsnap, pack_map,
                                       nsalts_packed)
                : 1ULL;
            uint64_t _per_dispatch_hashes =
                (uint64_t)g->packed_count *
                (uint64_t)(gpu_rule_count > 0 ? gpu_rule_count : 1) *
                _mask_size_acct *
                _iter_sum_acct *
                (uint64_t)Maxiter;
            hashcnt += _per_dispatch_hashes;
            _gpu_rules_hashes += _per_dispatch_hashes;

            if (hashcnt > 10000000 || found > 0) {
                atomic_fetch_add(&Tothash, hashcnt);
                atomic_fetch_add(&Totfound, found);
                hashcnt = 0;
                found = 0;
            }
            goto return_jobg;
        }

        /* Defensive: any packed slot without rules_engine is a caller
         * bug (mirrors OpenCL twin B7.9 invariant). Phase 2a non-packed
         * slots fall through to return_jobg (no slab path). */
        if (g->packed && g->packed_count > 0 && !g->rules_engine) {
            fprintf(stderr,
                "BUG: gpujob_metal_worker received packed slot with "
                "rules_engine=0 (op=%d packed_count=%u) — packed path "
                "requires rules_engine=1 in Phase 2a. Returning slot.\n",
                g->op, g->packed_count);
        }

return_jobg:
        if (mtl_st_cur) {
            if (!st_dispatched)
                selftest_skip(g->op, 0, "Metal", "the test batch was not dispatched");
            gpu_metal_selftest_end(0);
            if (st_dispatched)
                atomic_fetch_sub(&Totrules_gpu,
                    (unsigned long long)st_slot->packed_count *
                    (unsigned long long)(gpu_rule_count > 1 ? gpu_rule_count - 1 : 0));
            _gpu_words = st_tel[0];   _gpu_rules_hashes = st_tel[1];
            _gpu_hits = st_tel[2];    _gpu_batches = st_tel[3];
            _gpu_busy_us = st_tel[4]; _gpu_first_us = st_tel[5];
            _gpu_last_us = st_tel[6];
            g = st_real;
            st_real = NULL;
            mtl_st_cur = NULL;
            current_op = -1;        /* re-upload the real salts */
            nsalts_packed = 0;
            goto st_resume;
        }
        g->next = NULL;
        g->count = 0;
        g->passbuf_pos = 0;
        g->word_stride = 0;
        g->packed = 0;
        g->packed_count = 0;
        g->packed_pos = 0;
        g->rules_engine = 0;
        g->bf_chunk = 0;
        g->bf_mask_start = 0;
        g->bf_offset_per_word = 0;
        g->bf_num_masks = 0;
        g->bf_inner_iter = 0;
        g->bf_fast_eligible = 0;
        if (g->slot_kind == JOBG_KIND_RULES) {
            possess(GPURulesFreeWaiting);
            if (GPURulesFreeTail) {
                *GPURulesFreeTail = g;
                GPURulesFreeTail = &(g->next);
            } else {
                GPURulesFreeHead = g;
                GPURulesFreeTail = &(g->next);
            }
            twist(GPURulesFreeWaiting, BY, +1);
        } else {
            possess(GPULegacyFreeWaiting);
            if (GPULegacyFreeTail) {
                *GPULegacyFreeTail = g;
                GPULegacyFreeTail = &(g->next);
            } else {
                GPULegacyFreeHead = g;
                GPULegacyFreeTail = &(g->next);
            }
            twist(GPULegacyFreeWaiting, BY, +1);
        }
    }

    if (hashcnt || found) {
        atomic_fetch_add(&Tothash, hashcnt);
        atomic_fetch_add(&Totfound, found);
    }

    free(outbuf);
}

/* ---- Init / shutdown ---- */

/* ======================================================================
 * Metal capability pre-flight (2026-09-15)
 *
 * THE DEFECT THIS EXISTS FOR.  The chokepoint that decides whether a word
 * goes to the GPU rules engine lives at mdxfind.c:13193 and is
 * backend-AGNOSTIC: a 79-op OR-chain of `job->op == JOB_*` literals,
 * enumerating what the OpenCL template path can serve.  It never consults
 * gpu_op_category() or gpu_metal_lookup_family().  Metal registers 53
 * families (gpu_metal.m:2871-3697), so 26 of those 79 ops are admitted to
 * a Metal path that has no kernel for them.  The consequences, in order:
 *
 *   1. the word is packed and marked word_packed_by_rules_engine
 *      (mdxfind.c:14214),
 *   2. procjob therefore takes `goto gpu_packed_done` (mdxfind.c:14763)
 *      and does NOT compute that word on the CPU,
 *   3. gpu_metal_dispatch_md5_rules() returns NULL at its `fam == NULL`
 *      gate (gpu_metal.m:8014),
 *   4. the caller sees hits == NULL / nhits == 0, treats it as "no hits",
 *      and the batch is gone.
 *
 * The run exits 0 with "None found, sorry!" and NOTHING in the output
 * distinguishes it from an honest negative.  Same shape as the JOB_MD5UC
 * incident written up at gpu_metal.m:2905-2913.
 *
 * WHY THE FIX IS A WHOLE-RUN VETO AND NOT A PER-OP ONE.  There is no
 * per-op veto reachable from the Metal side.  The chokepoint's only
 * backend-owned inputs are `gpu_rules_engine_active` (a single global int,
 * mdxfind.c:4519) and functions that take no op: gpujob_available(),
 * gpujob_get_free_rules(filename, startline).  gpu_op_category(op) IS
 * Metal-owned and already answers GPU_CAT_NONE for every one of these ops
 * -- the chokepoint simply does not ask it.  By the time an op IS visible
 * to Metal code (gpujob_submit / the dispatcher) the words have already
 * been withheld from the CPU walk, so a veto there loses a batch.  So the
 * veto has to be taken before any procjob thread starts, and the only
 * lever available then is the global.  The one-line change that would make
 * this per-op is in mdxfind.c and belongs to the operator:
 *
 *     if (gpu_rules_engine_active &&
 *         gpu_op_category(job->op) != GPU_CAT_NONE &&      <-- add
 *         (job->op == JOB_MD5 || ...
 *
 * WHAT IT COSTS.  A run that mixes one of these ops with a Metal-served op
 * loses GPU acceleration for the whole run rather than for the one op.
 * That is pessimistic, and it is correct: it recovers exactly what the CPU
 * recovers.  The alternative on offer was a zero that looks like a
 * negative.
 *
 * THE TABLE.  Regenerate with:
 *
 *   sed -n '13193,14048p' mdxfind.c \
 *     | grep -oE 'job->op == JOB_[A-Za-z0-9_]+' | sed 's/.*== //' \
 *     | sort -u > /tmp/choke
 *   grep -oE '\.op  *= JOB_[A-Za-z0-9_]+' gpu_metal.m | sed 's/.*= //' \
 *     | sort -u > /tmp/fams
 *   comm -23 /tmp/choke /tmp/fams
 *
 * (Until 2026-11-13 e347 was a false positive of that recipe, served by the
 * codegen kernel-B proto path.  It is now a registered md5salt-carrier
 * family, algo_mode 7, and has a row below like e541/e542.)  A
 * codegen-routed op (the MAKE_MD5PASS family) is not seen by the `.op =`
 * grep -- do NOT add those, that would veto ops Metal computes.
 *
 * needs_salt mirrors the chokepoint's second conjunct: the salted ops are
 * in the `job->op != JOB_*` negation list at mdxfind.c:13815-14047 and are
 * admitted only when nsalts_job > 0, so an op with no salts loaded never
 * reaches the dispatcher and must not trigger the veto.  Typesaltcnt[op]
 * is the load-time salt count and is the init-time equivalent of that
 * test -- measured on dev1 2026-09-15, the eight user-keyed HMAC KSALT ops
 * (e211 e213 e214 e215 e216 e217 e218 e543) load "0 salts, 1 users" and
 * produce no GPU batch at all, while their eight *_KPASS siblings load
 * 1 salt, are admitted, and report "1 batches | 1 words | 0 hits".
 *
 * The MAKE_MD5PASS family ops are deliberately ABSENT: which are
 * admitted by predicate rather than by an `==` literal and are likewise
 * codegen-served.
 * ====================================================================== */
struct metal_unserved_op {
    int         op;          /* JOB_* == the -m eNNN number */
    int         needs_salt;  /* 1 = in the nsalts_job > 0 negation list */
    const char *name;
};

static const struct metal_unserved_op metal_unserved_ops[] = {
    /* THIS TABLE IS A CANDIDATE LIST, NOT A VERDICT.  The loop consults
     * gpu_metal_lookup_family() per row, so a row whose op now HAS a
     * registered Metal family is skipped -- see the header note above.
     * Rows therefore STAY here after an op is served: that keeps the check
     * armed, so if a family ever stops being registered (a dropped
     * register call, or a METAL_FAMILY_CAP overflow, which prints
     * "family registry full -- dropping op=") the veto fires again
     * instead of the batches being withheld from the CPU walk and
     * computed by nobody.  Deleting a served row would trade a loud
     * failure for a silent zero.
     *
     * As of 2026-09-16 every row below is served: the five unsalted ops by
     * translated Metal twins, the rest by carrier cores shared with their
     * OpenCL siblings and specialised by params.algo_mode.
     *
     * unsalted -- always admitted by the chokepoint */
    { JOB_WRL,                   0, "WRL"               },  /* e5   */
    { JOB_MD6256,                0, "MD6256"            },  /* e29  */
    { JOB_SQL5,                  0, "SQL5"              },  /* e259 */
    { JOB_MYSQL3,                0, "MYSQL3"            },  /* e456 */
    { JOB_NTLMH,                 0, "NTLMH"             },  /* e786 -- SERVED
        * since 2026-09-16; this row stays armed per the note above.
        *
        * HISTORY, because the text that used to sit here sent two later
        * sessions down the wrong road.  It said the translated
        * metal_ntlmh_core.metal "computes the wrong digest", most likely in
        * the UTF-8 -> UTF-16LE conversion.  THAT DIAGNOSIS WAS WRONG.  The
        * Metal core computed BOTH digests correctly from its first
        * revision; what was missing was the SECOND PROBE.  The core
        * declares GPU_TEMPLATE_HAS_ALT_DIGEST and parks the UTF-8 reading
        * in st.ha, but metal_template.metal contained no reference to that
        * macro at all -- the OpenCL twin had the hook and the Metal
        * template did not -- so only st.h (the zero-extend reading) was
        * ever compared.  A non-ASCII candidate whose target is the UTF-8
        * reading could not match in byte mode or under -8, and because the
        * GPU claimed the batch the CPU never redid the work: 0 hits where
        * the CPU found 1, which is what the 2026-09-16 bigsweep.sh run saw.
        * Not a wrong digest -- a digest that was computed and never looked
        * at.
        *
        * Both halves of the fix landed on 2026-09-16: metal_template.metal
        * grew the #ifdef GPU_TEMPLATE_HAS_ALT_DIGEST probe/emit block, and
        * gpu_metal.m registers metal_family_ntlmh with core_str +
        * base_macros.  Only this comment was left stale.
        *
        * REVALIDATED 2026-10-05 against EXTERNAL vectors (RFC 1320 MD4 plus
        * published NTLM digests), CPU reference mdxfind.c 1.616 /
        * ruleproc32.c 1.18:
        *   - 3,615-digest differential over 2,948 candidates (random bytes,
        *     overlongs, lone surrogates, >U+10FFFF, truncated sequences,
        *     astral, UTF-16 block-boundary lengths): Metal on M1, Metal on
        *     M2 Max, OpenCL on GTX 960 and CPU all emit the SAME 3,615
        *     lines, byte for byte, hash AND plaintext.
        *   - 2,135 retired-semantics digests (the pre-1.616 iconv //IGNORE
        *     readings, e.g. 79312f7ee81e59d4e76a15021e74b597 from
        *     $HEX[618162]) were loaded as negative controls and NONE was
        *     emitted by any arm.
        *   - all-ASCII candidates emit ONE digest, not two (CPU hash
        *     counter: 300,008 for 300,006 lines of which 3 were non-ASCII).
        *   - astral U+1F600 gives 4b58a10cc20a4e7d808d218e1f80aabc, which
        *     only a correct D83D/DE00 surrogate pair produces.
        * The acceptance-bar fixture ($HEX[c384c396c39c53545241535345],
        * i.e. A-O-U-umlaut + STRASSE, with rule `l`) also passes on
        * both Macs and on OpenCL, in byte mode and under -8. */
    /* salted -- admitted only when the type has salts loaded */
    { JOB_HMAC_RMD160,           1, "HMAC-RMD160"       },  /* e211 */
    { JOB_HMAC_RMD320,           1, "HMAC-RMD320"       },  /* e213 */
    { JOB_HMAC_MD5,              1, "HMAC-MD5"          },  /* e214 */
    { JOB_HMAC_SHA1,             1, "HMAC-SHA1"         },  /* e215 */
    { JOB_HMAC_SHA224,           1, "HMAC-SHA224"       },  /* e216 */
    { JOB_HMAC_SHA256,           1, "HMAC-SHA256"       },  /* e217 */
    { JOB_HMAC_SHA512,           1, "HMAC-SHA512"       },  /* e218 */
    { JOB_MD5UCSALT,             1, "MD5UCSALT"         },  /* e350 */
    { JOB_MD5_MD5SALTMD5PASS,    1, "MD5-MD5SALTMD5PASS"}, /* e367 */
    { JOB_HMAC_SHA384,           1, "HMAC-SHA384"       },  /* e543 */
    { JOB_MD5revMD5SALT,         1, "MD5revMD5SALT"     },  /* e541 */
    { JOB_MD5sub8_24SALT,        1, "MD5sub8_24SALT"    },  /* e542 */
    { JOB_MD5MD5SALT,            1, "MD5MD5SALT"        },  /* e347, algo_mode 7 */
    { JOB_HMAC_MD5_KPASS,        1, "HMAC-MD5-KPASS"    },  /* e792 */
    { JOB_HMAC_SHA1_KPASS,       1, "HMAC-SHA1-KPASS"   },  /* e793 */
    { JOB_HMAC_SHA224_KPASS,     1, "HMAC-SHA224-KPASS" },  /* e794 */
    { JOB_HMAC_SHA256_KPASS,     1, "HMAC-SHA256-KPASS" },  /* e795 */
    { JOB_HMAC_SHA384_KPASS,     1, "HMAC-SHA384-KPASS" },  /* e796 */
    { JOB_HMAC_SHA512_KPASS,     1, "HMAC-SHA512-KPASS" },  /* e797 */
    { JOB_HMAC_RMD160_KPASS,     1, "HMAC-RMD160-KPASS" },  /* e798 */
    { JOB_HMAC_RMD320_KPASS,     1, "HMAC-RMD320-KPASS" },  /* e799 */
};

/* Disarm the Metal rules engine when the run contains an op the
 * chokepoint admits but no registered Metal family can compute.
 *
 * Called from gpujob_init(), which mdxfind.c reaches at :57097 -- after
 * the hash list is loaded (so Dohash and Typesaltcnt[] are populated),
 * after the rule classify/pack block sets gpu_rules_engine_active
 * (:53625), and before any procjob thread exists.  That window is the
 * only place the decision can still be taken without losing words.
 *
 * gpu_metal_lookup_family() is consulted rather than the table alone, so
 * that adding a Metal family for one of these ops removes it from the
 * veto with no edit here. */
static void metal_rules_engine_preflight(void)
{
    if (!gpu_rules_engine_active) return;   /* engine not armed */
    if (!Dohash) return;                    /* no types selected */

    const int nent = (int)(sizeof(metal_unserved_ops) /
                           sizeof(metal_unserved_ops[0]));
    int nblock = 0;

    for (int i = 0; i < nent; i++) {
        const struct metal_unserved_op *e = &metal_unserved_ops[i];
        int RC;
        J1T(RC, Dohash, (Word_t)e->op);
        if (!RC) continue;                              /* not requested */
        if (gpu_metal_lookup_family(e->op) != NULL) continue; /* now served */
        if (e->needs_salt &&
            !(Typesaltcnt && Typesaltcnt[e->op] > 0)) continue;
        if (nblock == 0) {
            fprintf(stderr,
                "STDERR: GPU admission: the Metal rules engine is DISABLED "
                "for this run.\n");
        }
        nblock++;
        fprintf(stderr,
            "STDERR: GPU admission:   e%d %s -- admitted by the mdxfind.c "
            "chokepoint, no Metal family registered\n",
            e->op, e->name);
    }

    if (nblock > 0) {
        fprintf(stderr,
            "STDERR: GPU admission: %d such type(s).  Those batches would "
            "have been withheld from the CPU walk and then computed by "
            "nobody -- a zero indistinguishable from an honest negative.  "
            "The whole run now runs on the CPU, which recovers what the CPU "
            "recovers.  Run the Metal-served types separately to get the "
            "GPU back for them.\n", nblock);
        gpu_rules_engine_active = 0;
    }
}

int gpujob_init(int num_jobg) {
    if (!gpu_metal_available()) return -1;

    /* Correctness gate BEFORE anything else in init: see the block comment
     * above.  Must run before the first procjob thread packs a word. */
    metal_rules_engine_preflight();

    /* Phase 2c: compute _max_salt_count / _max_salt_bytes from
     * Typesaltcnt[] / Typesaltbytes[] (populated by mdxfind.c load
     * loop). Mirrors gpujob_opencl.c lines 2534-2543 exactly. The
     * worker thread allocates per-thread salt-snapshot scratch sized
     * to these constants. */
    _max_salt_count = 0;
    _max_salt_bytes = 0;
    _max_key_len = Maxsaltkeylen;
    for (int sti = 0; sti < 2000; sti++) {
        if (Typesaltcnt && Typesaltcnt[sti] > _max_salt_count)
            _max_salt_count = Typesaltcnt[sti];
        if (Typesaltbytes && Typesaltbytes[sti] > _max_salt_bytes)
            _max_salt_bytes = Typesaltbytes[sti];
    }
    gpu_user_snapshot_bounds(&_max_salt_count, &_max_salt_bytes);
    gpu_pepper_bounds(&_max_salt_count, &_max_salt_bytes);
    if (_max_salt_count < 1024) _max_salt_count = 1024;
    if (_max_salt_bytes < 8192) _max_salt_bytes = 8192;

    gpu_metal_set_max_iter(0, Maxiter);

    _gpu_batch_max = GPU_RULES_MAX_WORDS_PER_BATCH;

    int n_legacy = num_jobg;
    int n_rules  = (gpu_rule_count > 0) ? num_jobg : 0;
    _num_legacy_jobg = n_legacy;
    _num_rules_jobg  = n_rules;

    GPUWorkWaiting       = new_lock(0);
    GPULegacyFreeWaiting = new_lock(n_legacy);
    GPURulesFreeWaiting  = new_lock(n_rules);
    GPUWorkTail          = &GPUWorkHead;

    for (int i = 0; i < n_legacy; i++) {
        struct jobg *g = (struct jobg *)malloc_lock(sizeof(struct jobg), "jobg");
        g->packed_buf = NULL;
        g->word_offset = NULL;
        g->packed = 0;
        g->packed_count = 0;
        g->packed_pos = 0;
        g->rules_engine = 0;
        g->bf_chunk = 0;
        g->bf_mask_start = 0;
        g->bf_offset_per_word = 0;
        g->bf_num_masks = 0;
        g->bf_inner_iter = 0;
        g->bf_fast_eligible = 0;
        g->slot_kind = JOBG_KIND_LEGACY;
        g->packed_buf_size = (size_t)GPUBATCH_PACKED_SIZE;
        g->word_offset_entries = (uint32_t)(GPUBATCH_PACKED_SIZE / 2);
        if (GPULegacyFreeTail) {
            *GPULegacyFreeTail = g;
            GPULegacyFreeTail = &(g->next);
        } else {
            GPULegacyFreeHead = g;
            GPULegacyFreeTail = &(g->next);
        }
    }

    for (int i = 0; i < n_rules; i++) {
        struct jobg *g = (struct jobg *)malloc_lock(sizeof(struct jobg), "jobg");
        g->packed_buf = NULL;
        g->word_offset = NULL;
        g->packed = 0;
        g->packed_count = 0;
        g->packed_pos = 0;
        g->rules_engine = 0;
        g->bf_chunk = 0;
        g->bf_mask_start = 0;
        g->bf_offset_per_word = 0;
        g->bf_num_masks = 0;
        g->bf_inner_iter = 0;
        g->bf_fast_eligible = 0;
        g->slot_kind = JOBG_KIND_RULES;
        g->packed_buf_size = (size_t)GPUBATCH_RULES_PACKED_SIZE;
        g->word_offset_entries = (uint32_t)GPU_RULES_MAX_WORDS_PER_BATCH;
        if (GPURulesFreeTail) {
            *GPURulesFreeTail = g;
            GPURulesFreeTail = &(g->next);
        } else {
            GPURulesFreeHead = g;
            GPURulesFreeTail = &(g->next);
        }
    }

    /* Spawn the single worker. */
    _worker = launch(gpujob_metal_worker, NULL);
    _gpujob_ready = 1;

    if (n_rules > 0)
        GPU_DEBUG_FPRINTF(stderr,
                "Metal GPU: 1 gpujob thread started (%d legacy + %d rules batch buffers)\n",
                n_legacy, n_rules);
    else
        GPU_DEBUG_FPRINTF(stderr,
                "Metal GPU: 1 gpujob thread started (%d batch buffers)\n",
                n_legacy);
    return 0;
}

void gpujob_shutdown(void) {
    if (!_gpujob_ready) return;

    /* Wait for queues to drain. */
    possess(GPULegacyFreeWaiting);
    wait_for(GPULegacyFreeWaiting, TO_BE, _num_legacy_jobg);
    release(GPULegacyFreeWaiting);
    if (_num_rules_jobg > 0) {
        possess(GPURulesFreeWaiting);
        wait_for(GPURulesFreeWaiting, TO_BE, _num_rules_jobg);
        release(GPURulesFreeWaiting);
    }

    /* Send one sentinel (Phase 2a: 1 worker). */
    struct jobg *sentinel = gpujob_get_free(NULL, 0);
    sentinel->op = 2000;
    sentinel->count = 0;
    gpujob_submit(sentinel);

    /* Join the worker so its hashcnt/found flush completes before
     * we tear down. */
    if (_worker) {
        join(_worker);
        _worker = NULL;
    }

    _gpujob_ready = 0;

    /* End-of-run summary (single device). */
    uint64_t units = _gpu_words;
    if (_gpu_batches > 0 || units > 0) {
        uint64_t wall_us = (_gpu_last_us && _gpu_first_us &&
                            _gpu_last_us >= _gpu_first_us)
                          ? (_gpu_last_us - _gpu_first_us) : 0;
        uint64_t busy_us = _gpu_busy_us;
        uint64_t idle_us = (wall_us > busy_us) ? (wall_us - busy_us) : 0;
        double idle_pct = wall_us > 0 ? (100.0 * (double)idle_us / (double)wall_us) : 0.0;
        uint64_t hashes = _gpu_rules_hashes;
        double word_mhps = busy_us > 0 ? ((double)units / (double)busy_us) : 0.0;
        double hash_ghps = busy_us > 0 ? ((double)hashes / (double)busy_us / 1e3) : 0.0;
        fprintf(stderr,
                "Metal GPU[0]: %llu batches | %llu words | %llu hashes | %llu hits\n"
                "              wall=%.2fs busy=%.2fs idle=%.2fs (%.0f%%) | hash_Gh/s=%.3f  unit_Mh/s=%.2f\n",
                (unsigned long long)_gpu_batches,
                (unsigned long long)_gpu_words,
                (unsigned long long)hashes,
                (unsigned long long)_gpu_hits,
                wall_us / 1e6, busy_us / 1e6, idle_us / 1e6, idle_pct,
                hash_ghps, word_mhps);
        gpu_metal_perf_report(stderr);
    }
}

int gpujob_available(void) {
    return _gpujob_ready;
}

int gpujob_batch_max(void) {
    return _gpu_batch_max;
}

int gpujob_queue_depth(void) {
    if (!_gpujob_ready) return 0;
    return (int)peek_lock(GPUWorkWaiting);
}

int gpujob_free_count(void) {
    if (!_gpujob_ready) return 0;
    return (int)peek_lock(GPULegacyFreeWaiting)
         + (int)peek_lock(GPURulesFreeWaiting);
}

/* Slots in both pools; every slot is free exactly when no GPU work is in
 * flight and every hit has been replayed (used to drain between masks). */
int gpujob_pool_size(void) {
    if (!_gpujob_ready) return 0;
    return _num_legacy_jobg + _num_rules_jobg;
}

void gpujob_print_share_line(FILE *fp) {
    if (!fp) return;
    /* Single-device: no share to print (>1 active devices is the
     * minimum threshold; matches OpenCL twin behavior at line 2849). */
}

int gpu_op_category(int op) {
    /* Phase 2d.2.1a: op_category is now sourced from the registered
     * family in gpu_metal.m. Each family advertises its op_category at
     * registration time; the load-bearing chokepoint gate at
     * mdxfind.c (per feedback_architect_host_wiring_reflex.md) sees the
     * correct category for every registered family without further
     * editing here.
     *
     * Phase 2c precedent: JOB_MD5 -> GPU_CAT_UNSALTED, JOB_MD5SALT ->
     * GPU_CAT_MASK (mirrors gpu/gpujob_opencl.c:3411 post-B6.6
     * placement; MD5SALT is template-routed, not slab-routed). Future
     * families register their op_category directly; no edit needed
     * here when adding md4, md5raw, etc.
     *
     * Unregistered ops fall through to GPU_CAT_NONE so the chokepoint
     * admit gate rejects them and they route through the CPU path. */
    struct gpu_metal_family *fam = gpu_metal_lookup_family(op);
    if (fam == NULL) return GPU_CAT_NONE;
    return fam->op_category;
}

#endif /* METAL_GPU */
