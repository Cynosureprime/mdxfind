/*
 * $Revision: 1.3 $
 * $Log: metal_template.metal,v $
 * Revision 1.3  2026/05/13 03:39:11  dlr
 * Phase 2b row 1: add GPU_TEMPLATE_HAS_MASK axis to template_phase0. New gated buffer args mask_charsets (buffer 12) and mask_sizes (buffer 13). Under the macro the kernel gains a third gid axis (mask innermost: mask_idx_local = gid % mask_size; word_idx and rule_idx unchanged in lex order), then decomposes mask_idx into per-position prepend+append indices via divmod (mirror of gpu_template.cl lines 405-531) and modifies thread uchar buf[] in place AFTER the rules walker but BEFORE template_finalize. Mirrors slab convention: rows [0..n_prepend) are prepend rows, rows [n_prepend..n_prepend+n_append) are append. RULE_BUF_LIMIT bound enforced; append_combos widened to ulong (matches OpenCL Phase 1.5 widening for >4G keyspaces). Combined_ridx packing extends: HAS_MASK alone -> mask_idx_local; HAS_RULES alone -> rule_idx; both -> rule_idx*mask_size+mask_idx_local; neither -> 0. Coexists with HAS_RULES: M-alone signature has buffers 0..9,12,13 (gap at 10,11); RM dense 0..13. Apple Metal driver-verified to accept gap-numbered buffer indices via xcrun metal standalone compile + AIR inspection on iMac before this commit. axis_mask_size and axis_n_rules locals factor the gid divmod into a single shape so the four (none/R/M/RM) variants share the same arithmetic. Phase 2b non-goals: salt axis, iter loop, pre-salt hoist, BCRYPT local buffer, BF chunk-as-job (params.mask_start and params.mask_offset_per_word read 0 in 2b). Offline xcrun metal compile clean for all 4 variants on iMac AMD Radeon Pro 580X (no new warnings beyond pre-existing template_transform/template_iterate/apply_rule unused-function noise). Per Phase 2b memo rows 1+8.
 *
 * Revision 1.2  2026/05/12 17:14:30  dlr
 * Phase 2a row 4: add GPU_TEMPLATE_HAS_RULES axis to template_phase0. Under the macro the kernel gains two new buffer args (rule_program at 10, rule_offset at 11), decomposes gid into (word_idx, rule_idx) with rule innermost, invokes apply_rule from metal_md5_rules.metal (same family TU + same JIT concat), and packs combined_ridx = rule_idx for hit emit. Synthetic-no-rule discriminator + post-rule no-op skip preserve feedback_no_rule_pass.md semantics. Without the macro the kernel compiles to Phase 1 behavior byte-identical: gid -> word_idx direct, no walker. n_rules sourced from params.num_masks (mirrors OpenCL twin gpu_template.cl line 215). Offline xcrun metal compile clean for both variants on iMac (no-rules AIR 12.9KB, rules AIR 23.5KB). Per memo §3 rows 4-7 + Phase 0.5 patterns 1-6.
 *
 * Revision 1.2  2026/05/12 18:00:00  dlr
 * Phase 2a row 4: add GPU_TEMPLATE_HAS_RULES axis to template_phase0. New gated buffer args rule_program (buffer 10) and rule_offset (buffer 11); under the macro the kernel decomposes gid into (word_idx, rule_idx) with rule innermost, then invokes apply_rule from metal_md5_rules.metal (same family TU) — same shape as gpu/gpu_template.cl lines 374-403. Synthetic-no-rule discriminator (first byte NUL -> is_no_rule=1) and post-rule no-op skip preserve feedback_no_rule_pass.md byte semantics. Hit emit packs combined_ridx = rule_idx (mask_size==1 in 2a; mask axis lands in 2b). Without the macro the kernel compiles to Phase 1 behavior byte-identical: gid -> word_idx direct, no walker. n_rules sourced from params.num_masks (same overload as OpenCL twin). Per memo §3 rows 4-7 + Phase 0.5 patterns 1-6 enforced (every new arg device-qualified; no threadgroup decls added).
 *
 * Revision 1.1  2026/05/12 13:35:19  dlr
 * Initial check-in: Phase 1 Metal template kernel. Subset of gpu/gpu_template.cl: raw MD5 unsalted only, gid -> word_idx direct (no rules, no mask, no salt), single iter cycle (max_iter==1). Payload wire format byte-identical to OpenCL: MetalParams at offset 0-127, hit_count at 128, word_offset at 132, packed words after. Buffer indices 0..9 sequential. Pattern 1: every kernel arg device-or-thread-qualified. Pattern 5: no threadgroup decls (rule pre-stated for Phase 2).
 *
 */
/* metal_template.metal — generic dispatch-template kernel for Metal.
 * Mirrors a SUBSET of gpu/gpu_template.cl.
 *
 * Compile-time axes (Phase 2a row 4 + Phase 2b row 1):
 *   GPU_TEMPLATE_HAS_RULES   undef -> Phase 1 no-rules path (gid -> word).
 *                            defined -> apply_rule walker invoked per lane;
 *                            kernel signature gains rule_program (buffer 10)
 *                            and rule_offset (buffer 11).
 *   GPU_TEMPLATE_HAS_MASK    undef -> no mask axis (mask_size==1).
 *                            defined -> per-lane mask_idx decompose + in-place
 *                            buf prepend/append; kernel signature gains
 *                            mask_charsets (buffer 12) and mask_sizes
 *                            (buffer 13). Independent of HAS_RULES — the
 *                            four (none/R/M/RM) variants compile from the
 *                            same source. Buffer indices are gap-tolerant:
 *                            M-alone uses 12/13 even though 10/11 are absent.
 *                            Mirrors gpu/gpu_template.cl lines 181-188,
 *                            216-275, 405-531 (less BF and salt — not in 2b).
 *
 * Phase 1 scope (memo §5 mapping table; memo §1 non-goals — applies when
 * GPU_TEMPLATE_HAS_RULES is undefined):
 *   - Raw MD5 unsalted, NO rules, NO mask, NO salt, NO iter, NO BF,
 *     NO HMAC, NO BCRYPT, NO PRE_SALT, NO threadgroup LOCAL_BUFFER.
 *   - One word per lane (gid -> word_idx directly).
 *   - max_iter is read but only the iter==1 case is exercised (no
 *     iter loop body).
 *   - Cursor protocol disabled (input_cursor_start/rule_cursor_start
 *     populated to 0 by the host; kernel reads but takes no action).
 *
 * Phase 2a row 4: GPU_TEMPLATE_HAS_RULES axis adds the rules-engine walker
 * invocation. Mirrors gpu_template.cl lines 374-403.
 * Phase 2b row 1 (this revision): GPU_TEMPLATE_HAS_MASK axis adds in-place
 * prepend/append into the per-lane buf, mirroring gpu_template.cl lines
 * 181-188 (arg decls), 216-275 (geometry + mask_idx decompose), 405-531
 * (modification). Coexists with HAS_RULES — RM variant binds buffers
 * 10, 11, 12, 13; M-alone binds 12, 13 (gap-OK; verified by xcrun metal
 * standalone compile on iMac before this commit).
 * Phase 2c+ re-adds: salt axis, iter loop, pre-salt hoist, BCRYPT local
 * buffer, BF chunk-as-job (Metal currently lacks BF; 2b's
 * mask_offset_per_word + mask_start kernel args read 0 from params).
 *
 * Phase 2e (pre-salt hoist + SIMD lane batching):
 *   GPU_TEMPLATE_HAS_PRE_SALT  undef -> per-salt template_finalize (Phase
 *                              2c shape; the inner-MD5+hex32 is recomputed
 *                              for every salt).
 *                              defined -> template_pre_salt() runs ONCE
 *                              per (word, rule, mask); inner salt loop
 *                              iterates SALT_BATCH salts at a time via
 *                              template_finalize_post(). REQUIRES
 *                              GPU_TEMPLATE_HAS_SALT.
 *   SALT_BATCH                 compile-time macro (default 16). Tile size
 *                              for the inner salt loop under HAS_PRE_SALT.
 *                              On Metal one-thread-per-word the tile is
 *                              an unroll hint for the compiler -- the
 *                              kernel still iterates the FULL salt list,
 *                              just in stride-SALT_BATCH chunks. Per-tier
 *                              selection lives in gpu_metal.m
 *                              metal_select_salt_batch().
 *   Mirrors gpu_template.cl HAS_PRE_SALT block (lines 534-585), adapted
 *   to Metal's one-thread-per-word grid (the OpenCL twin folds salt_chunk
 *   into the outer NDRange axis; Metal keeps it as an inner-loop tile).
 *
 * --- Pattern enforcement (from memo §12 + Phase 0.5) ---
 *
 *   Pattern 1: every kernel-arg buffer is `device` or `constant`;
 *              every lane-local pointer is `thread`.
 *   Pattern 2: kernel name is `template_phase0` (matches OpenCL).
 *   Pattern 5: NO threadgroup declarations in Phase 1 (rule pre-stated
 *              for Phase 2: threadgroup decl MUST be initialized before
 *              first read; pair with threadgroup_barrier(mem_threadgroup)).
 *
 * --- Payload wire format (matches gpujob_opencl.c layout) ---
 *
 *   offset 0..127     MetalParams params (mirrors OCLParams; 128 B)
 *   offset 128..131   uint hit_count (atomic, written by kernel)
 *   offset 132..132+4*n_words-1  uint word_offset[n_words]
 *                                   per-word byte offsets into packed
 *                                   words buffer (word_offset[i] points
 *                                   at the length-prefixed word i)
 *   offset 132+4*n_words..     packed words (length byte + bytes)
 *
 *   ovr_set lives at offset 100  (inside params: overflow_first_set)
 *   ovr_gid lives at offset 104  (inside params: overflow_first_word)
 *
 * The layout is byte-identical to the OpenCL kernel's payload reads.
 * Reuses gpujob_opencl.c's existing packer.
 *
 * --- Kernel signature mapping (memo §5) ---
 *
 *   OpenCL                                 Metal
 *   __global uchar *payload                device uchar *payload [[buffer(0)]]
 *   __global const T *                     device const T *      [[buffer(N)]]
 *   __global volatile uint *hashes_shown   device atomic_uint *hashes_shown [[buffer(N)]]
 *   __global uint *hits                    device uint *hits     [[buffer(N)]]
 *   get_global_id(0)                       uint gid [[thread_position_in_grid]]
 *
 * Phase 1 args (10 buffers; subset of OpenCL's 14-arg template_phase0):
 *   payload, compact_fp, compact_idx, hash_data_buf, hash_data_off,
 *   hits, overflow_keys, overflow_hashes, overflow_offsets, hashes_shown.
 *
 * Phase 2a HAS_RULES extension: 12 buffers (adds rule_program at 10,
 * rule_offset at 11). The host (gpu_metal.m) MUST bind in the same order
 * and MUST always bind buffers 10/11 when the rules variant PSO is in
 * use. The two PSO variants live in two distinct MTLLibrary objects
 * (no-rules from embedded metallib; rules JIT-compiled with the macro
 * defined).
 *
 * Phase 2b HAS_MASK extension: 12 buffers total in the M-alone variant
 * (0..9 + 12, 13 — buffers 10 and 11 are absent in the kernel signature
 * because the rules-block is preprocessor-stripped). 14 buffers total in
 * the RM variant (0..13 dense). Apple Metal's argument-buffer validator
 * accepts gap-numbered indices (10/11 absent in M-alone is fine — the
 * other lanes of the signature still bind dense 0..9, 12, 13).
 *
 * Buffer indices:
 *   - Phase 1 (none):     0..9 dense                 + 14 (buf_scratch_pool)
 *   - Phase 2a (R only):  0..11 dense                + 14
 *   - Phase 2b (M only):  0..9, 12, 13 (gap at 10..11) + 14
 *   - Phase 2b (RM):      0..13 dense                + 14
 *
 * Task #250 buffer 14 (buf_scratch_pool) is always bound for every
 * variant — the 40 KB per-lane scratch lives in device memory rather
 * than thread-local registers to fit M2 Max's register budget. Host
 * sizes it to num_words * RULE_BUF_MAX (640 MB at 16K-word peak),
 * allocated lazily on first dispatch. See gpu_metal.m
 * metal_ensure_buf_scratch_pool() / buf_scratch_pool static.
 */

/* Phase 2e SALT_BATCH default. Tile size for the inner salt loop under
 * GPU_TEMPLATE_HAS_PRE_SALT. The host passes -DSALT_BATCH=N (per-tier
 * selection via metal_select_salt_batch in gpu_metal.m: 8 for M1, 16
 * for M2/M2 Max, 32 for M3+).  The device tier is the only input --
 * MDXFIND_METAL_SALT_BATCH used to override it and was removed 2026-09-16.
 * Default 16 (M2 Max sweet spot) when the macro is not set. */
#ifndef SALT_BATCH
#define SALT_BATCH 16
#endif

/* Phase 0a DESCRYPT (2026-09-18): GPU_TEMPLATE_HAS_SHARED_LOCAL.
 * Lockstep twin of the block of the same name in gpu_template.cl.
 *
 * A SECOND threadgroup hook, distinct from GPU_TEMPLATE_HAS_LOCAL_BUFFER:
 *   HAS_LOCAL_BUFFER (BCRYPT)    per-lane PARTITION of a writable slab,
 *                                tg pinned to 8 by .dispatch_tg_size,
 *                                no barrier (no lane reads another's).
 *   HAS_SHARED_LOCAL (DESCRYPT)  ONE threadgroup copy of a READ-ONLY
 *                                table block, sized absolutely, tg
 *                                unpinned, and it DOES need a barrier.
 *
 * The barrier is why the init sits above the `gid >= n_words` early
 * return: a threadgroup_barrier below that return is not reached by the
 * tail lanes of the last threadgroup.  hashcat's SYNC_THREADS() sits in
 * exactly the same place (OpenCL/m01500_a0-pure.cl:56-68).
 *
 * The core must define GPU_TEMPLATE_SHARED_LOCAL_UINTS and
 * template_shared_local_init(threadgroup uint*, uint lid, uint lsz), and
 * take a trailing `threadgroup const uint *` on template_finalize (and on
 * template_pre_salt / template_finalize_post under HAS_PRE_SALT).  Both
 * macros are set BY THE CORE, whose source string precedes this one in
 * the per-family JIT concat (gpu_metal.m metal_load_library_family). */
#if defined(GPU_TEMPLATE_HAS_SHARED_LOCAL) && defined(GPU_TEMPLATE_HAS_LOCAL_BUFFER)
#error "GPU_TEMPLATE_HAS_SHARED_LOCAL and GPU_TEMPLATE_HAS_LOCAL_BUFFER are mutually exclusive"
#endif

/* ?w ?W ?q placeholder runs: OpenCL twin gpu_template.cl.  The lane buffer
 * is in device memory here (task #250), so both address spaces are device. */
#if defined(GPU_TEMPLATE_HAS_SEGS) && !defined(GPU_TEMPLATE_HAS_MASK)
#undef GPU_TEMPLATE_HAS_SEGS    /* the host binds a mask variant for these runs */
#endif
#ifdef GPU_TEMPLATE_HAS_SEGS
#define SEG_THR device
#define SEG_DEV device
#include "gpu_mask_seg.inc"
#endif

kernel void template_phase0(
    device uchar          *payload          [[buffer(0)]],
    device const uint     *compact_fp       [[buffer(1)]],
    device const uint     *compact_idx      [[buffer(2)]],
    device const uchar    *hash_data_buf    [[buffer(3)]],
    device const ulong    *hash_data_off    [[buffer(4)]],
    device uint           *hits             [[buffer(5)]],
    device const ulong    *overflow_keys    [[buffer(6)]],
    device const uchar    *overflow_hashes  [[buffer(7)]],
    device const uint     *overflow_offsets [[buffer(8)]],
    device atomic_uint    *hashes_shown     [[buffer(9)]],
#ifdef GPU_TEMPLATE_HAS_RULES
    device const uchar    *rule_program     [[buffer(10)]],
    device const uint     *rule_offset      [[buffer(11)]],
#endif
#ifdef GPU_TEMPLATE_HAS_RULES32
    /* UTF-32 rule path.  Buffer 18 and 19 -- 0-9 are dense, 10/11 rules,
     * 12/13 mask, 14 the byte scratch pool, 15/16/17 salt.
     *
     *   u32_case_tab  the two 1:1 case tables CONCATENATED: up at
     *                 [0 .. U32_CASE_N-1], lo above it.  `device`, not
     *                 `constant`, and that is not a preference: on NVIDIA the
     *                 same 26,048 bytes in the constant bank put the OpenCL
     *                 rules program 13 KB past a hard 64 KB limit and ptxas
     *                 refused the build outright.  Generated from
     *                 ../latin_case.h so it cannot drift from the CPU engine.
     *
     *   u32_scratch_pool  per-word working memory for the UTF-32 walker,
     *                 U32_SLOT_BYTES per word.  In `device` space for the
     *                 same reason buf_scratch_pool is (task #250): the
     *                 walker's two uint buffers are ~16 KB per lane, Apple
     *                 Metal does NOT spill, and an M2 Max PSO-create rejects
     *                 a `thread` array that size with "Compute function
     *                 exceeds available temporary registers". */
    device const uint     *u32_case_tab     [[buffer(18)]],
    device uchar          *u32_scratch_pool [[buffer(19)]],
#endif
#ifdef GPU_TEMPLATE_HAS_MASK
    /* Phase 2b row 1: mask charset table + per-position sizes. Layout mirrors
     * gpu/gpu_opencl.c b_template_mask_charsets / b_template_mask_sizes
     * exactly:
     *   mask_charsets[i*256..i*256+256)   = 256-byte charset row for position i;
     *                                       only the first mask_sizes[i] bytes
     *                                       are valid.
     *   mask_sizes[i]                     = uint32 modulus for position i.
     * Positions [0..n_prepend) are prepend rows; positions [n_prepend..
     * n_prepend+n_append) are append rows. MASK_POS_CAP = 16 per side
     * (32 rows total = 8 KB charset buffer). The host (gpu_metal_set_mask
     * in gpu_metal.m) allocates the full 32-row buffer and writes only the
     * active rows; unused rows are zero-filled + mask_sizes[unused] = 1
     * sentinel so any stray divmod terminates safely. */
    device const uchar    *mask_charsets    [[buffer(12)]],
    device const uint     *mask_sizes       [[buffer(13)]],
#endif
#ifdef GPU_TEMPLATE_HAS_SEGS
    /* Placeholder candidates the host's bound said would fit and did not;
     * read after every dispatch, nonzero is fatal.  OpenCL twin seg_ovf. */
    device atomic_uint    *seg_ovf          [[buffer(21)]],
#endif
#ifdef GPU_TEMPLATE_HAS_SALT
    /* Phase 2c salt axis. Mirrors gpu/gpu_template.cl lines 203-207:
     *   salt_buf  -- concatenated salt bytes for the whole salt list (not
     *                paged); salt N starts at salt_off[N], length is
     *                salt_lens[N]. Host uploads the full list once via
     *                gpu_metal_set_salt (mirrors gpu_opencl_set_salts).
     *   salt_off  -- per-salt byte offset into salt_buf (uint32 array).
     *   salt_lens -- per-salt length (uint16 array).
     * Buffer indices 15/16/17 -- gap-tolerant; 14 is buf_scratch_pool,
     * 12/13 mask, 10/11 rules. Apple Metal driver-validated to accept the
     * gap layout when MS variant binds 12/13 + 15/16/17 without 10/11. */
    device const uchar    *salt_buf         [[buffer(15)]],
    device const uint     *salt_off         [[buffer(16)]],
    device const ushort   *salt_lens        [[buffer(17)]],
#endif
    /* Task #250 scratch-pool migration. The per-lane 40 KB `buf` was previously
     * `thread uchar buf[RULE_BUF_MAX]` — a lane-private register array. On
     * M1 / Apple Silicon Phase 2a the compiler accepted this; on M2 Max
     * (T6020, larger SIMD width / different register-allocator headroom)
     * the PSO-create gate rejects it: "Compute function exceeds available
     * temporary registers". RULE_BUF_MAX cannot be truncated without
     * losing rule-output coverage (per memo §1; user load-bearing).
     *
     * Solution: move buf to device storage. Host allocates one MTLBuffer
     * sized num_words * RULE_BUF_MAX (640 MB at the 16K-word peak — fits
     * comfortably in M1 16 GB / M2 Max 96+ GB unified memory). Each lane
     * owns the slice `buf_scratch_pool + word_idx * RULE_BUF_MAX`. The
     * kernel restructure (this revision) makes the outer grid one-thread-
     * per-word and folds the rule × mask axes into an inner double-loop
     * — same shape as hashcat's canonical per-word inner-loop model.
     *
     * Always bound (all four PSO variants). The OpenCL twin keeps `buf`
     * in __private because OpenCL drivers spill to global transparently;
     * Apple Metal does NOT spill, so the move is required, not optional. */
    device uchar          *buf_scratch_pool [[buffer(14)]],
    uint                   gid              [[thread_position_in_grid]]
#ifdef GPU_TEMPLATE_HAS_LOCAL_BUFFER
    ,
    /* Phase 2d.9b BCRYPT: per-lane index within the workgroup. Used to
     * partition the threadgroup-shared sbox_pool into per-lane 1024-uint
     * slots (sbox_pool + lid * 1024). Only added under HAS_LOCAL_BUFFER
     * so non-BCRYPT instantiations keep their exact pre-2d.9b signature
     * (byte-identity gate per TRAP 1 of the Phase 2d.9b brief). */
    uint                   lid              [[thread_position_in_threadgroup]]
#endif
#ifdef GPU_TEMPLATE_HAS_SHARED_LOCAL
    ,
    /* Phase 0a DESCRYPT: lane index and threadgroup width, for the
     * strided cooperative fill of the shared table block.  Added only
     * under HAS_SHARED_LOCAL so every other family keeps its exact
     * pre-Phase-0a signature. */
    uint                   tg_lid           [[thread_position_in_threadgroup]],
    uint                   tg_size          [[threads_per_threadgroup]]
#endif
    )
{
    /* Decode payload header. Copy params to thread (lane-private) memory
     * so subsequent field accesses stay in registers — same optimization
     * as the OpenCL twin (`OCLParams params = *params_buf;`). */
    device const MetalParams *params_buf =
        (device const MetalParams *)payload;
    MetalParams params = *params_buf;

#ifdef GPU_TEMPLATE_HAS_SHARED_LOCAL
    /* Phase 0a (2026-09-18): ONE threadgroup copy of the core's read-only
     * table block, filled cooperatively and then fenced.  MUST stay above
     * the `gid >= n_words` early return below -- see the macro's block
     * comment near SALT_BATCH. */
    threadgroup uint tpl_shared[GPU_TEMPLATE_SHARED_LOCAL_UINTS];
    template_shared_local_init(tpl_shared, tg_lid, tg_size);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

    uint n_words = params.num_words;
#ifdef GPU_TEMPLATE_HAS_RULES
    /* params.num_masks carries the per-dispatch rule COUNT (which may
     * be smaller than the total rule program when host-side rule-axis
     * sub-batching is in effect — task #250). The synthetic no-rule
     * pass uploads n_rules==1 with a 1-byte program containing NUL.
     *
     * params.salt_start carries the per-dispatch rule BASE (offset into
     * the rule_offset[] table). The kernel loops over rule_idx in
     * [rule_base, rule_base + rule_count). combined_ridx packs the
     * absolute rule_idx so hit-replay decoding sees a stable index
     * across all sub-batches.
     *
     * Sub-batching exists to keep per-dispatch kernel runtime below
     * Apple's `kIOGPUCommandBufferCallbackErrorImpactingInteractivity`
     * watchdog (~2 second hard wall). On 100K-rule programs an unsplit
     * dispatch would inner-loop 100K rules per word lane; chunked
     * dispatches inner-loop a few hundred rules each. salt_start is
     * unused in the non-salt MD5 path so we overload it cleanly. */
    uint rule_count = params.num_masks;
    if (rule_count == 0u) rule_count = 1u;
    /* Phase 2c: read rule_base from params.rule_cursor_start (its real
     * meaning -- offset into rule_offset[] for sub-batching). Previously
     * (Phase 2b) we overloaded params.salt_start because HAS_SALT was undef
     * and params.salt_start carried no other meaning. With the salt axis
     * arriving in Phase 2c, params.salt_start returns to its OpenCL
     * semantics (salt-page start). The OCLParams field rule_cursor_start
     * at offset 92 has been claimed for real use (see
     * feedback_rename_reserved_slots.md); gpu_metal.m writes it under the
     * same name in lockstep. */
    uint rule_base  = params.rule_cursor_start;
#else
    uint rule_count = 1u;
    uint rule_base  = 0u;
#endif

#ifdef GPU_TEMPLATE_HAS_SALT
    /* Phase 2c salt-axis geometry. num_salts is overloaded as
     *   num_salts = mask_size * num_salts_per_page
     * so mask_size below is derived via division (mirrors
     * gpu_template.cl:251-256). For Phase 2c num_salts_per_page is 1
     * (single dispatch per salt batch), so the math collapses to
     * mask_size == num_salts and the unsalted Phase 2b layout is
     * preserved bit-identically. */
    uint num_salts_per_page = (uint)params.num_salts_per_page;
    if (num_salts_per_page == 0u) num_salts_per_page = 1u;
#endif

#ifdef GPU_TEMPLATE_HAS_MASK
    /* Phase 2b row 1 mask geometry. Mirrors gpu_template.cl lines 216-275.
     * mask_size derivation depends on whether the salt axis is also active:
     *   - HAS_SALT undef (2b): mask_size = num_salts.
     *   - HAS_SALT defined (2c): mask_size = num_salts / num_salts_per_page
     *     (mirrors gpu_template.cl:251-256 overload).
     *
     * mask_active is derived from the mask axis SIZE, not from the presence
     * of prepend/append positions.  The -a dot axis multiplies 2^N into the
     * same axis (plan section 15) and has no positions of its own, so a
     * positions-only test would collapse mask_size to 1 and the dot sweep
     * would never iterate.  Deriving it from the size is self-consistent --
     * the axis is active exactly when it has more than one coordinate -- and
     * is neutral for every existing run, because the host sets the mask size
     * to 1 when no mask is configured.  Byte-identical reasoning to
     * gpu_template.cl; the two must not drift. */
    uint mask_active = 1u;   /* refined below, once mask_size is known */
#ifdef GPU_TEMPLATE_HAS_SALT
    uint mask_size = params.num_salts / num_salts_per_page;
#else
    uint mask_size = params.num_salts;
#endif
    if (mask_size == 0u) mask_size = 1u;
    mask_active = (mask_size > 1u) ? 1u : 0u;
#else
    uint mask_size = 1u;
#endif

    /* Task #250: kernel restructure — one thread per word; rule × mask
     * axes fold into an inner double-loop. The OpenCL twin keeps all
     * three axes on the outer grid (OpenCL drivers spill thread-private
     * arrays transparently to global so the per-lane buf cost is paid
     * once per-PE not once per-lane). Apple Metal does NOT spill, so the
     * buffer has to be one device-buf slice per lane, and the cheapest
     * "slice per lane" indexing is to make each lane own ONE word for its
     * entire run. The inner double-loop mirrors hashcat's canonical
     * per-word inner-loop model.
     *
     * The NUMBERS this was decided on have since changed, and the comment
     * is kept accurate rather than rewritten because the structure below
     * still matches it. When Task #250 landed (2026-05-13) the walker
     * buffer was 40,960 elements, which at METAL_U32_SLOT_BYTES (12 bytes
     * per element) is 480 KB per lane -- at that price one lane per word
     * was the only affordable shape. On 2026-09-12 the input-word gate
     * became 1024 bytes with the walker buffer at twice that, so a lane
     * now costs 2048 x 12 = 24 KB. That is a 20x cut, and it means the
     * one-lane-per-word shape is no longer FORCED by the buffer budget --
     * roughly 40,000 lanes now fit in a gigabyte of scratch. Whether to
     * spend that on putting the rule or mask axis back on the grid is an
     * open question and not a defect; the cost of NOT doing it is that a
     * deep mask over few words runs at a handful of lanes. Measured on an
     * M1: 400,000 words x ?l is 32 MH/s, 1 word x ?l^5 is 20 KH/s, for
     * the same candidate count.
     *
     * Implications:
     *   - Outer grid = n_words x mask lanes (was n_words * n_rules *
     *     mask_size; then n_words alone until checklist 76 put a block of
     *     the mask axis on each of up to L lanes per word -- see below).
     *   - Per-lane buf pool slot = buf_scratch_pool[gid * RULE_BUF_MAX].
     *     Reused across the inner double-loop iterations; the original
     *     word must be re-staged from `words[]` at the top of each rule
     *     iteration since the previous rule mutated buf in place.
     *   - combined_ridx packing is unchanged (rule_idx, mask_idx_local).
     *   - Hit dedup / overflow semantics unchanged. Hit order may differ
     *     from the prior grid layout (per-word clustering instead of
     *     interleaved), but gpujob_metal.m's hit-replay does not depend
     *     on order; CPU-side sort + dedup absorbs any reshuffling. */
    /* Mask lanes per word (checklist 76, gpujob.h gpu_mask_lanes): lane
     * `mlane` of word `word_idx` walks the contiguous block [mlo, mhi) of the
     * local mask axis, so a short batch over a deep mask fills the device
     * instead of walking the whole mask in one lane per word (178k e1
     * candidates/s on an M2 Max).  L = params.mask_base1, 0 = 1 = the old
     * shape.  The scratch slots are per LANE; the host sizes both pools at
     * n_words x L.  Every hit still carries word_idx and the LOCAL mask
     * index, so the replay and combined_ridx are unchanged. */
    /* Word x rule lanes: the block is taken over the COMBINED (rule, mask)
     * axis of this dispatch, rule_count x mask_size, index
     * (rule_idx - rule_base) x mask_size + mask_idx_local.  With no mask it
     * is the rule axis alone, so a short batch with many rules spreads its
     * rules over L lanes per word instead of walking them all in one lane.
     * The host chooses L from the batch's TOTAL rules x masks; a rule chunk
     * smaller than that leaves the surplus lanes an empty block, and they
     * return.  Each rule's slice of the block is [mlo, mhi) on the mask axis,
     * set in the rule loop, so the odometer restart below is unchanged. */
    uint mlanes = (uint)params.mask_base1;
    if (mlanes == 0u) mlanes = 1u;
    if ((ulong)gid >= (ulong)n_words * (ulong)mlanes) return;
    uint word_idx = gid / mlanes;
    uint mlane = gid - word_idx * mlanes;
    ulong c_lo, c_hi;
    {
        ulong total = (ulong)rule_count * (ulong)mask_size;
        ulong per = (total + (ulong)mlanes - 1ul) / (ulong)mlanes;
        c_lo = (ulong)mlane * per;
        c_hi = c_lo + per;
        if (c_hi > total) c_hi = total;
        if (c_lo >= c_hi) return;
    }

    /* B3 cursor protocol read-only in Phase 1/2a. The kernel reads the
     * fields so the wire format stays the same; never advances past
     * gid==word_idx 0..n_words-1. Phase 2b+ wires the mask half. */
    /* (no-op: input_cursor_start / rule_cursor_start are populated 0). */

    /* --- Payload sub-buffer pointers (wire format invariant) --- */
    device atomic_uint *hit_count =
        (device atomic_uint *)(payload + 128);
    device const uint  *word_offset =
        (device const uint *)(payload + 132);
    uint pkt_off = 132u + (n_words * 4u);
    device const uchar *words = payload + pkt_off;

    /* Overflow channel pointers (offsets 100, 104 — inside params).
     * Typed as atomic_uint per Pattern 1 + Metal atomics. */
    device atomic_uint *ovr_set =
        (device atomic_uint *)(payload + 100);
    device atomic_uint *ovr_gid =
        (device atomic_uint *)(payload + 104);

    /* Per-lane work buffer slice. Lives in device memory now (task #250
     * — see signature comment for buf_scratch_pool). Each lane owns
     * RULE_BUF_MAX contiguous bytes starting at slot[word_idx]. */
    device uchar *buf =
        buf_scratch_pool + (ulong)gid * (ulong)RULE_BUF_MAX;

#ifdef GPU_TEMPLATE_HAS_RULES32
    /* The UTF-32 lane's three working regions, carved out of one slot so the
     * host binds one buffer:
     *
     *   [0                        .. U32_BUF_ELEMS*4)   u32buf  (codepoints)
     *   [U32_BUF_ELEMS*4          .. 2*U32_BUF_ELEMS*4) u32mem  (memory verbs)
     *   [2*U32_BUF_ELEMS*4        .. + U32_OUT_BYTES)   the CANDIDATE bytes
     *
     * All three are 4-aligned by construction (U32_SLOT_BYTES is a multiple of
     * 16 and an MTLBuffer base is at least 16-aligned), which the uint casts
     * require -- MSL vector and scalar loads are undefined when misaligned.
     *
     * `buf` is REPOINTED at the candidate region, and that is deliberate
     * rather than tidy: it is U32_OUT_BYTES (8192) where buf_scratch_pool's
     * slot is RULE_BUF_MAX (2048), and the UTF-32 encode can produce up to 4
     * bytes per codepoint.  Encoding into the 2048-byte slot would truncate
     * where the OpenCL kernel does not, and the two backends would disagree
     * on exactly the long-candidate cases hardest to notice.  The BYTE arm is
     * unaffected: apply_rule bounds itself at RULE_BUF_LIMIT regardless. */
    device uchar *u32slot =
        u32_scratch_pool + (ulong)gid * (ulong)U32_SLOT_BYTES;
    device uint  *u32buf  = (device uint *)(u32slot);
    device uint  *u32mem  = (device uint *)(u32slot + (ulong)U32_BUF_ELEMS * 4u);
    buf = u32slot + (ulong)U32_BUF_ELEMS * 8u;
#endif

    /* Phase 2d.9b BCRYPT (2026-05-16): workgroup-shared threadgroup buffer
     * for the Eksblowfish S-boxes (4 x 256 uint = 4 KB per lane x
     * BCRYPT_WG_SIZE lanes = 32 KB per workgroup). Declared at kernel-
     * function scope (Metal requires threadgroup decls at function scope);
     * passed by pointer to template_finalize via the 8-arg signature
     * variant below (gated on GPU_TEMPLATE_HAS_LOCAL_BUFFER). When the
     * macro is UNDEFINED (every algo other than BCRYPT), the preprocessor
     * strips this block entirely -- non-BCRYPT instantiations are byte-
     * identical to pre-Phase-2d.9b. Mirrors gpu_template.cl lines 370-372
     * (the OpenCL twin's __local sbox_pool) byte-for-byte.
     *
     * Apple Silicon maxThreadgroupMemoryLength = 32 KB exactly matches
     * BCRYPT_WG_SIZE=8 lanes x 1024 uint x 4 bytes/uint = 32 KB. The
     * dispatch site in gpu_metal.m forces threadsPerThreadgroup = 8 for
     * JOB_BCRYPT specifically (per TRAP 2 of the Phase 2d.9b brief); any
     * larger workgroup would overflow Apple's per-workgroup threadgroup
     * memory cap. */
#ifdef GPU_TEMPLATE_HAS_LOCAL_BUFFER
    threadgroup uint sbox_pool[BCRYPT_WG_SIZE * GPU_TEMPLATE_LOCAL_BUFFER_PER_LANE];
#endif

    /* Cache word origin (wpos, wlen) once outside the inner loop.
     * Each rule iteration re-stages buf[0..wlen) from words[]. */
    uint raw_woff = word_offset[word_idx];
#ifdef GPU_TEMPLATE_HAS_RULES32
    /* Bits 30-31 carry the per-word CLASS (0 = A ascii, 1 = W utf8-wide,
     * 2 = I undecodable), written by the host at submit.  MASK THEM OFF before
     * using the offset -- the byte-only variants do not, which is why the tag
     * and the kernel that reads it must be decided by one predicate.  Failing
     * to mask cost a `md5_rules ovr-state read err=-5` on OpenCL. */
    uint wcls = raw_woff >> U32_TAG_SHIFT;
    uint wpos = raw_woff & U32_OFF_MASK;
#else
    /* The byte-mode arm masks too, as of the head_len packing.  It read raw
     * because the only tag was the class, written only under -8, where the
     * arm above is what compiles -- the two never met.  head_len is written
     * under -E, which is independent of -8, so this arm can now meet a tagged
     * entry and an unmasked read indexes wild global memory. */
    uint wpos = WOFF_OFF(raw_woff);
#endif
    int wlen_orig = (int)words[wpos] | ((int)words[wpos + 1] << 8);
    wpos += 2;   /* 2-byte little-endian length: see gpujob.h */
    if (wlen_orig > RULE_BUF_LIMIT) wlen_orig = RULE_BUF_LIMIT;
    /* -E / -a: OpenCL twin gpu_template.cl.  The mangled part is the LOCAL
     * PART and the domain is appended unchanged after the mask block.  head_len
     * rides word_offset bits 22-29 biased by one, so WOFF_HEAD returns the full
     * length when the entry is untagged and any run that is not -E behaves
     * exactly as before.  Derived AFTER the RULE_BUF_LIMIT clamp, which can cut
     * below head_len.  The domain needs no buffer of its own -- it is still in
     * `words` at wpos + hlen_orig. */
    int hlen_orig = WOFF_HEAD(raw_woff, wlen_orig);
    if (hlen_orig > wlen_orig) hlen_orig = wlen_orig;
    int tlen_orig = wlen_orig - hlen_orig;
#ifdef GPU_TEMPLATE_HAS_SEGS
    /* Placeholder entry: [len16][word][key][domain][head16][key16].  OpenCL
     * twin. */
    hlen_orig = (int)words[wpos + wlen_orig] | ((int)words[wpos + wlen_orig + 1] << 8);
    int seg_kl = (int)words[wpos + wlen_orig + 2] | ((int)words[wpos + wlen_orig + 3] << 8);
    tlen_orig = wlen_orig - hlen_orig;
    int seg_dl = tlen_orig - seg_kl;
#endif
#ifdef GPU_TEMPLATE_HAS_RULES
    /* GPU_RULE_CPU_LIMIT, once per word: see WORD_ALL_GPU. */
    int word_all_gpu = WORD_ALL_GPU(rule_program, hlen_orig, tlen_orig);
#endif

#ifdef GPU_TEMPLATE_HAS_MASK
    /* Loop-invariant mask geometry, hoisted out of the rule x mask double
     * loop.  These depend only on params and mask_sizes, neither of which
     * changes for the life of the dispatch, yet the position clamps and an
     * napp-long multiply chain for append_combos were recomputed for EVERY
     * candidate.  mdig[] holds the per-position digits for the odometer in
     * the mask block below; ushort because a class may have 256 members
     * (?b), so a digit reaches 255 and the carry test needs 256 to be
     * representable. */
    uint  mask_npre_h = params.n_prepend;
    uint  mask_napp_h = params.n_append;
    if (mask_npre_h > 32u) mask_npre_h = 32u;
    if (mask_napp_h > 32u) mask_napp_h = 32u;
    ulong mask_append_combos_h = 1u;
    for (uint j = 0u; j < mask_napp_h; j++) {
        uint sz = mask_sizes[mask_npre_h + j];
        if (sz == 0u) sz = 1u;
        mask_append_combos_h *= (ulong)sz;
    }
    if (mask_append_combos_h == 0u) mask_append_combos_h = 1u;
    ushort mdig[32];
    for (uint i = 0u; i < 32u; i++) mdig[i] = 0u;
#endif

    /* Inner double-loop: rule_idx (outer) × mask_idx_local (inner). The
     * structure is identical for all four PSO variants — collapsing axes
     * (mask_size==1 or rule_count==1) just makes the loop body run once
     * on that axis. The runtime gate macros isolate the per-axis side
     * effects (rule walker, mask expansion, combined_ridx packing).
     *
     * rule_idx iterates [rule_base, rule_base + rule_count) — when host-
     * side sub-batching is active, rule_base is non-zero and rule_count
     * is smaller than the total program. The synthetic no-rule pass is
     * processed inside the same range (host populates the program at
     * absolute rule_idx==0; sub-batches that include rule_base==0 also
     * include the synthetic pass). */
    uint r_first = rule_base + (uint)(c_lo / (ulong)mask_size);
    uint r_last  = rule_base + (uint)((c_hi - 1ul) / (ulong)mask_size);
    uint m_first = (uint)(c_lo % (ulong)mask_size);
    uint m_stop  = (uint)((c_hi - 1ul) % (ulong)mask_size) + 1u;
    for (uint rule_idx = r_first; rule_idx <= r_last; rule_idx++) {
        (void)rule_idx;  /* silence -Wunused when neither axis defined */
        uint mlo = (rule_idx == r_first) ? m_first : 0u;
        uint mhi = (rule_idx == r_last)  ? m_stop  : mask_size;

        for (uint mask_idx_local = mlo; mask_idx_local < mhi; mask_idx_local++) {
            (void)mask_idx_local;

            /* Re-stage the input word into buf[0..wlen). Previous inner-
             * loop iteration may have mutated buf via rules walker
             * and/or mask expansion. Cost = wlen bytes per (rule, mask)
             * tuple — typically 6-20 bytes (rockyou word length); the
             * rule walker + MD5 finalize dwarf this. */
            /* -E: stage the LOCAL PART only; the rule, the no-op test and the
             * mask block all act on it, and the domain is appended below. */
            int wlen = hlen_orig;
            for (int i = 0; i < wlen; i++) buf[i] = words[wpos + i];

#ifdef GPU_TEMPLATE_HAS_RULES
            /* Rules-engine walker (OpenCL twin gpu_template.cl lines 379-403).
             * apply_rule() is declared in metal_md5_rules.metal — concatenated
             * into the same family TU by build_metallib.sh, AND prepended to
             * the JIT source by gpu_metal.m's rules-variant compile path.
             * Note: apply_rule's `buf` is `device uchar *` post task #250. */
            uint rpos = rule_offset[rule_idx];

            /* Synthetic no-rule discriminator (preserves feedback_no_rule_pass.md
             * semantics; mirrors gpu_md5_rules.cl rev 1.28). The first byte
             * being NUL means k==0 at apply_rule entry == the synthetic no-
             * rule pass. */
            int is_no_rule = (rule_program[rpos] == 0);
            /* GPU_RULE_CPU_LIMIT: a pair that could outgrow 2000 bytes is the CPU's.
             * See RULE_TO_CPU in metal_common.metal. */
#ifdef GPU_TEMPLATE_HAS_SEGS
            if (!is_no_rule &&
                SEG_RULE_TO_CPU(rule_program, rule_idx,
                                mask_charsets + SEG_ROW * 256u,
                                hlen_orig, seg_kl, seg_dl))
                continue;
#else
            if (!is_no_rule && !word_all_gpu &&
                RULE_TO_CPU(rule_program, rule_idx, hlen_orig, tlen_orig))
                continue;
#endif
#ifdef GPU_TEMPLATE_HAS_RULES32
            /* ---- PER-LANE ENGINE CHOICE ----------------------------------
             *
             * The Metal twin of md5_rules_mixed_phase0.  u32_run_pair() is the
             * SHARED body out of gpu_u32_walker.inc -- the same function the
             * OpenCL kernel calls, not a second copy -- because its signature
             * was already expressible in the address-space macros the walker
             * uses.  It reproduces pick_engine() exactly: class W or a
             * u32-only rule goes to UTF-32, class I with no byte form is
             * skipped, everything else takes the byte walker.
             *
             * The candidate lands in `buf`, which points at the slot's
             * candidate region here, so everything downstream -- mask
             * expansion, the no-op test, template_finalize -- is unchanged.
             *
             * `engine` is written but not read: the arm taken is already
             * implied by the bytes, and the host replay re-derives it from the
             * DEVICE's own capability bits rather than trusting a flag that
             * would have to survive the hit buffer. */
            /* The second half of rule_offset is indexed by the TOTAL device
             * rule count, and on Metal that is NOT rule_count: this backend
             * sub-batches the rule axis to stay under Apple's ~2 s command
             * buffer watchdog, so params.num_masks carries the SUB-BATCH size.
             * OpenCL does not sub-batch here and uses num_masks as the total,
             * so the two backends genuinely read the total from different
             * fields -- stated rather than left to be inferred.  gpu_metal.m
             * writes params.num_rules (offset 108, documented as "source rule
             * count") with the total in lockstep. */
            uint u32_total_rules = params.num_rules;
            if (u32_total_rules == 0u) u32_total_rules = rule_count;
            int engine = 0;
            int new_len = u32_run_pair(words, wpos, wlen, rule_program,
                                       rpos, rule_offset[u32_total_rules + rule_idx],
                                       wcls, buf, u32buf, u32mem,
                                       buf, U32_OUT_BYTES,
                                       u32_case_tab, &engine);
#else
            int new_len = apply_rule(rule_program + rpos, buf, wlen);
#endif

            /* Rejection sentinel: apply_rule fired a `_ < > ! / ( )` op. */
            if (new_len < 0) continue;

            /* No-op detection: if at least one op was processed AND the
             * post-rule buffer is bit-identical to the input, the synthetic
             * no-rule pass already covered this candidate -- skip hash +
             * probe. Per feedback_no_rule_pass.md. */
            if (!is_no_rule && new_len == wlen) {
                int changed = 0;
                for (int i = 0; i < wlen; i++) {
                    if (buf[i] != words[wpos + i]) { changed = 1; break; }
                }
                if (!changed) continue;
            }
#else
            int new_len = wlen;
#endif


            /* -a dot axis (plan sections 5 and 15), the Metal twin of the
             * block in gpu_template.cl.  The dot sweep is the OUTERMOST digit
             * of the mask axis: the local index divided by the job's mask
             * count C IS the dot bitmask, and the odometer below restarts from
             * mask_start at the head of every dot block.
             *
             * SELF-GATING: with no dot radix multiplied in, the host sends
             * C = 0, dot_idx stays 0 and nothing is inserted, so a run without
             * -a is bit-identical.
             *
             * Bit x inserts a dot AFTER character x, matching the CPU
             * (mdxfind.c) and the OpenCL kernel.  Inserted in place walking
             * backwards -- reads from low indices, writes to higher ones -- so
             * no scratch buffer is needed.
             *
             * new_len here is the LOCAL PART: the rule has run and the domain
             * is appended only after this block, so the dots land inside the
             * local exactly as the -E split requires. */
            /* The local axis is dot * C + position, C = the job's mask count
             * (params.mask_base0, 0 when no dot radix was applied).  Dividing
             * by the FULL position product instead (checklist 74) was right
             * only when the job was the whole mask: a chunk of 1/k swept
             * 2^N/k dottings and its odometer wrapped over the whole mask.
             * The LOCAL coordinate, never the absolute index: that carries
             * mask_start, which belongs to the POSITION digits. */
            uint dot_base = (uint)params.mask_base0;
            uint dot_idx = 0u;
            uint mask_pos_local = mask_idx_local;
            if (dot_base != 0u) {
                dot_idx        = mask_idx_local / dot_base;
                mask_pos_local = mask_idx_local - dot_idx * dot_base;
            }
            (void)mask_pos_local;
            {
                ulong _dot = (ulong)dot_idx;
                if (_dot != 0u && new_len > 0) {
                    /* Bounded by WOFF_DOT_WIDTH_MAX: new_len reaches 40960 and
                     * a 1-shift past 63 is undefined.  The cap equals the
                     * CPU's EMAIL_DOT_WIDTH_MAX, so the device sweeps the same
                     * positions the CPU does, which is the whole content of
                     * GPU == CPU here. */
                    int _dw = new_len;
                    if (_dw > (int)WOFF_DOT_WIDTH_MAX)
                        _dw = (int)WOFF_DOT_WIDTH_MAX;
                    int _nd = 0;
                    for (int i = 0; i < _dw; i++)
                        if (_dot & (1ul << (uint)i)) _nd++;
                    if (_nd > 0 && (uint)(new_len + _nd) <= RULE_BUF_LIMIT) {
                        int j = new_len + _nd - 1;
                        for (int i = new_len - 1; i >= 0; i--) {
                            if (i < _dw && (_dot & (1ul << (uint)i)))
                                buf[j--] = '.';
                            buf[j--] = buf[i];
                        }
                        new_len += _nd;
                    }
                }
            }

#ifdef GPU_TEMPLATE_HAS_MASK
            /* Phase 2b row 1 mask: decompose mask_idx into prepend+append
             * per-position indices and modify buf in-place. Mirrors
             * gpu_template.cl lines 405-531. Steps 1-4 identical to
             * pre-task-#250 layout — only address space of `buf` changes. */

            uint npre = mask_npre_h;
            uint napp = mask_napp_h;

            if (npre >= 1u || napp >= 1u) {
                /* Mixed-radix odometer (2026-09-24).  This ran a 64-bit divmod
                 * per mask POSITION for every candidate, plus recomputing
                 * append_combos.  Measured on an M2 Max at 4096 words: 1.15 ns
                 * per position from 2 to 4 positions, 3.09 ns from 4 to 6 --
                 * about a third of kernel time at six positions, against a
                 * Phase 1.5 estimate of 5 percent that assumed MD5 dominates.
                 * Consecutive candidates differ by one, so decompose once when
                 * the mask loop starts and carry thereafter.  Significance
                 * order, least first, is the last append position through the
                 * first and then the last prepend through the first -- i.e.
                 * descending row order, which is exactly what the two
                 * decompose loops here already produce. */
                /* Decompose at the start of every dot block, not only at
                 * index 0: each block re-walks the job's positions from
                 * mask_start (checklist 74).  And at the first index of this
                 * lane's block, which need not be a block start (checklist
                 * 76): the position there is mask_start + mask_pos_local. */
                if (mask_pos_local == 0u || mask_idx_local == mlo) {
                    ulong mask_idx_abs = (ulong)params.mask_start
                                       + (ulong)word_idx
                                         * (ulong)params.mask_offset_per_word
                                       + (ulong)mask_pos_local;
                    ulong prepend_idx = mask_idx_abs / mask_append_combos_h;
                    ulong append_idx  = mask_idx_abs % mask_append_combos_h;
                    ulong rem = append_idx;
                    for (uint k = 0u; k < napp; k++) {
                        uint row = npre + (napp - 1u - k);
                        uint psz = mask_sizes[row];
                        if (psz == 0u) psz = 1u;
                        mdig[row] = (ushort)(rem % (ulong)psz);
                        rem /= (ulong)psz;
                    }
                    rem = prepend_idx;
                    for (uint k = 0u; k < npre; k++) {
                        uint row = npre - 1u - k;
                        uint psz = mask_sizes[row];
                        if (psz == 0u) psz = 1u;
                        mdig[row] = (ushort)(rem % (ulong)psz);
                        rem /= (ulong)psz;
                    }
                } else {
                    for (int r = (int)(npre + napp) - 1; r >= 0; r--) {
                        uint psz = mask_sizes[r];
                        if (psz == 0u) psz = 1u;
                        if ((uint)(++mdig[r]) < psz) break;
                        mdig[r] = 0u;
                    }
                }

#ifndef GPU_TEMPLATE_HAS_SEGS
                /* Step 1: shift buf right by npre bytes, high to low to
                 * avoid clobber. */
                if (npre > 0u) {
                    uint shift_dst_end = (uint)new_len + npre;
                    if (shift_dst_end > RULE_BUF_LIMIT) {
                        if ((uint)new_len + npre > RULE_BUF_LIMIT) {
                            if (new_len > (int)(RULE_BUF_LIMIT - npre))
                                new_len = (int)(RULE_BUF_LIMIT - npre);
                        }
                    }
                    for (int i = new_len - 1; i >= 0; i--) {
                        buf[i + (int)npre] = buf[i];
                    }
                }

                /* Step 2: write prepend chars at buf[0..npre). */
                if (npre > 0u) {
                    for (uint i = 0u; i < npre; i++) {
                        if (i < RULE_BUF_LIMIT) {
                            buf[i] = mask_charsets[i * 256u + (uint)mdig[i]];
                        }
                    }
                }

                /* Step 3: write append chars. */
                if (napp > 0u) {
                    uint append_base = (uint)new_len + npre;
                    for (uint i = 0u; i < napp; i++) {
                        uint row = npre + i;
                        uint dst = append_base + i;
                        if (dst < RULE_BUF_LIMIT) {
                            buf[dst] = mask_charsets[row * 256u + (uint)mdig[row]];
                        }
                    }
                }

                /* Step 4: advance new_len. Truncate at RULE_BUF_LIMIT. */
                uint new_total = (uint)new_len + npre + napp;
                if (new_total <= RULE_BUF_LIMIT) {
                    new_len = (int)new_total;
                } else {
                    new_len = RULE_BUF_LIMIT;
                }
#endif /* !GPU_TEMPLATE_HAS_SEGS */
            }
#endif

#ifdef GPU_TEMPLATE_HAS_SEGS
            /* Placeholder run: the fixed bytes from the odometer's digits
             * (rows 0..F-1, napp == F), then the segments in place. */
            {
                device const uchar *sp = mask_charsets + SEG_ROW * 256u;
                ulong c0 = 0ul, c1 = 0ul;
                for (uint row = 0u; row < (uint)sp[1]; row++) {
                    ulong b = (ulong)mask_charsets[row * 256u + (uint)mdig[row]];
                    if (row < 8u) c0 |= b << (8u * row);
                    else          c1 |= b << (8u * (row - 8u));
                }
                int seg_len = seg_assemble(buf, new_len, sp, c0, c1,
                                           words + wpos + hlen_orig,
                                           seg_kl, seg_dl);
                if (seg_len < 0) {
                    atomic_fetch_add_explicit(seg_ovf, 1u, memory_order_relaxed);
                    continue;
                }
                new_len = seg_len;
            }
#else

            /* -E / -a: rejoin the domain, the LAST step before the hash, for
             * the same reason the CPU path rejoins at the key-axis seam -- the
             * rule, the no-op test and the mask block have all acted on the
             * local part alone.  Bytes come straight out of `words`, which
             * still holds the whole address; only the staging above was
             * narrowed.  tlen_orig is 0 for every untagged word, so this is one
             * path and not two.  OpenCL twin gpu_template.cl. */
            if (tlen_orig > 0) {
                uint tail_end = (uint)new_len + (uint)tlen_orig;
                if (tail_end <= RULE_BUF_LIMIT) {
                    for (int i = 0; i < tlen_orig; i++)
                        buf[new_len + i] = words[wpos + hlen_orig + i];
                    new_len = (int)tail_end;
                }
            }
#endif /* GPU_TEMPLATE_HAS_SEGS */

            /* Phase 2c salt-inner loop. With HAS_SALT undef this loop
             * collapses to a single iteration (salt_count==1, salt_local
             * always 0) -- bit-identical to the Phase 2b layout. With
             * HAS_SALT defined the loop iterates num_salts_per_page
             * salts, each with its own template_finalize(salt) call;
             * the digest_compare + emit body runs once per (rule, mask,
             * salt) triple.
             *
             * Salt-inner (not salt-outer) keeps the post-task-#250 one-
             * lane-per-word invariant unbroken -- the 40 KB scratch buf
             * belongs to one word, and rebinding salt outside the lane
             * would waste the scratch slot. For Phase 2c with
             * num_salts_per_page=1 the loop runs once per lane (no perf
             * cost vs salt-outer); Phase 2d/2e can refactor to salt-outer
             * when num_salts_per_page > 1 becomes real. Mirrors
             * gpu_template.cl:243-256 + 562-585 + 639-644.
             *
             * Phase 2e GPU_TEMPLATE_HAS_PRE_SALT: hoist the inner
             * MD5(password) + hex32 encoding ONCE per (word, rule, mask)
             * via template_pre_salt(), then iterate the salt list calling
             * template_finalize_post() which consumes the carrier.
             * SALT_BATCH controls the inner tile size -- when the salt
             * loop body is small enough, the Metal compiler unrolls the
             * SALT_BATCH-stride inner cycle, amortising rule/mask
             * overhead across SALT_BATCH outer-MD5 evaluations. The
             * iteration still covers the full num_salts_per_page;
             * SALT_BATCH is an unroll knob, not a per-dispatch chunk
             * boundary (host outer chunking via METAL_SALT_CHUNK_SIZE
             * is orthogonal). Mirrors gpu_template.cl:534-585. */
#ifdef GPU_TEMPLATE_HAS_SALT
            uint salt_count = num_salts_per_page;
#else
            uint salt_count = 1u;
#endif
#if defined(GPU_TEMPLATE_HAS_PRE_SALT) && defined(GPU_TEMPLATE_HAS_SALT)
            /* Pre-salt hoist: compute password-only inner-MD5 + hex32
             * once per (word, rule, mask). All SALT_BATCH-tiled salt
             * iterations below reuse pre_state. */
            template_pre_salt_state pre_state;
#ifdef GPU_TEMPLATE_HAS_SHARED_LOCAL
            template_pre_salt(buf, new_len, params.algo_mode, pre_state,
                              tpl_shared);
#else
            template_pre_salt(buf, new_len, params.algo_mode, pre_state);
#endif
#endif
            for (uint salt_base = 0u; salt_base < salt_count; salt_base += (uint)SALT_BATCH) {
                uint tile_end = salt_base + (uint)SALT_BATCH;
                if (tile_end > salt_count) tile_end = salt_count;
                for (uint salt_local = salt_base; salt_local < tile_end; salt_local++) {
                (void)salt_local;

                /* MD5(buf[0..new_len-1]) or MD5SALT(buf, salt). buf is
                 * `device const uchar *` (post task #250); the
                 * template_finalize variant is selected at TU build time:
                 *   - HAS_SALT undef: 3-arg form in metal_md5_core.metal.
                 *   - HAS_SALT defined: 6-arg form in metal_md5salt_core.metal.
                 * The two TUs are mutually exclusive within one MTLLibrary
                 * (only one of metal_md5_core.metal / metal_md5salt_core.metal
                 * is concatenated into each PSO variant's JIT source).
                 *
                 * Phase 2e HAS_PRE_SALT: template_finalize_post consumes
                 * pre_state (the hoisted inner-MD5 + hex32) and computes
                 * only the outer MD5(hex32 || salt). For algo_mode != 0
                 * the carrier is sentinel and the function falls through
                 * to the legacy 6-arg template_finalize. */
                template_state st;
                template_init(st);
#ifdef GPU_TEMPLATE_HAS_SALT
                /* salt_idx_global = salt_start + salt_local; salt_start
                 * is the per-dispatch page base (0 in Phase 2c since
                 * num_salts_per_page=1 and we cover the whole salt list
                 * in one dispatch). */
                uint salt_idx_global = (uint)params.salt_start + salt_local;
                uint  s_off = salt_off[salt_idx_global];
                uint  s_len = (uint)salt_lens[salt_idx_global];
#ifdef GPU_TEMPLATE_HAS_PRE_SALT
#ifdef GPU_TEMPLATE_HAS_SHARED_LOCAL
                template_finalize_post(st, pre_state,
                                       buf, new_len,
                                       salt_buf + s_off, s_len,
                                       params.algo_mode, tpl_shared);
#else
                template_finalize_post(st, pre_state,
                                       buf, new_len,
                                       salt_buf + s_off, s_len,
                                       params.algo_mode);
#endif
#else
#ifdef GPU_TEMPLATE_HAS_LOCAL_BUFFER
                /* Phase 2d.9b BCRYPT (2026-05-16): 8-arg signature variant.
                 * Mirrors gpu_template.cl line 577-578 byte-for-byte. The
                 * threadgroup-shared sbox_pool + lid are passed so the
                 * core's template_finalize claims its 1024-uint per-lane
                 * partition (sbox_pool + lid * 1024). Gated on
                 * GPU_TEMPLATE_HAS_LOCAL_BUFFER; only the BCRYPT carrier
                 * compile sets this define via preprocessorMacros in the
                 * Metal library loader. */
                template_finalize(st, buf, new_len,
                                  salt_buf + s_off, s_len,
                                  params.algo_mode,
                                  sbox_pool, lid);
#elif defined(GPU_TEMPLATE_HAS_SHARED_LOCAL)
                /* Phase 0a DESCRYPT: trailing threadgroup table-block
                 * pointer. */
                template_finalize(st, buf, new_len,
                                  salt_buf + s_off, s_len,
                                  params.algo_mode, tpl_shared);
#else
                template_finalize(st, buf, new_len,
                                  salt_buf + s_off, s_len,
                                  params.algo_mode);
#endif
#endif
#else
#ifdef GPU_TEMPLATE_HAS_SHARED_LOCAL
                template_finalize(st, buf, new_len, tpl_shared);
#else
                template_finalize(st, buf, new_len);
#endif
#endif

                /* --- Iterated probe loop — Phase 1 fires it exactly once. --- */
                uint max_iter = params.max_iter;
                if (max_iter < 1u) max_iter = 1u;
#ifdef HX_NO_ITERATE
                /* A generic-walker core for a type whose CPU code reports
                 * round 1 only, whatever -i says: compare round 1 and stop.
                 * Twin of gpu_template.cl. */
                max_iter = 1u;
#endif
                for (uint iter = 1u; iter <= max_iter; iter++) {
                    uint matched_idx = 0u;
#ifdef HX_X01_SILENT
                    /* A generic-walker core for a type that reports nothing
                     * at x01 (MD5UC, MD5CAP: round 1 is plain MD5's digest,
                     * which mdxfind leaves to MD5): compare from round 2
                     * only.  Twin of gpu_template.cl. */
                    if (iter >= 2u)
#endif
                    if (template_digest_compare(st,
                                                compact_fp, compact_idx,
                                                params.compact_mask, params.max_probe,
                                                params.hash_data_count,
                                                hash_data_buf, hash_data_off,
                                                overflow_keys, overflow_hashes,
                                                overflow_offsets, params.overflow_count,
                                                &matched_idx))
                    {
                        /* combined_ridx packing -- extends Phase 2b with salt:
                         *   HAS_SALT:  combined_ridx = ((rule * mask_size +
                         *               mask_local) * num_salts_per_page) +
                         *               salt_local
                         *   no SALT:   Phase 2b packing (rule * mask_size +
                         *               mask_local) etc.
                         * Mirrors gpu_template.cl:639-651. Hit-replay
                         * divmods by num_salts_per_page (salt-axis), then
                         * mask_size (mask-axis), to recover all three
                         * indices. Host post-processes the salt_local
                         * field to salt_idx_global by adding params.salt_start
                         * (no-op for num_salts_per_page=1 / salt_start=0). */
#if defined(GPU_TEMPLATE_HAS_RULES) && defined(GPU_TEMPLATE_HAS_MASK) && defined(GPU_TEMPLATE_HAS_SALT)
                        uint combined_ridx =
                            (rule_idx * mask_size + mask_idx_local) * num_salts_per_page +
                            salt_local;
#elif defined(GPU_TEMPLATE_HAS_RULES) && defined(GPU_TEMPLATE_HAS_SALT)
                        uint combined_ridx =
                            rule_idx * num_salts_per_page + salt_local;
#elif defined(GPU_TEMPLATE_HAS_MASK) && defined(GPU_TEMPLATE_HAS_SALT)
                        uint combined_ridx =
                            mask_idx_local * num_salts_per_page + salt_local;
#elif defined(GPU_TEMPLATE_HAS_SALT)
                        uint combined_ridx = salt_local;
#elif defined(GPU_TEMPLATE_HAS_RULES) && defined(GPU_TEMPLATE_HAS_MASK)
                        uint combined_ridx = rule_idx * mask_size + mask_idx_local;
#elif defined(GPU_TEMPLATE_HAS_RULES)
                        uint combined_ridx = rule_idx;
#elif defined(GPU_TEMPLATE_HAS_MASK)
                        uint combined_ridx = mask_idx_local;
#else
                        uint combined_ridx = 0u;
#endif
                        uint mask = 1u << (iter & 31u);
                        template_emit_hit_or_overflow(hits, hit_count, params.max_hits,
                                                      st, word_idx, combined_ridx, iter,
                                                      hashes_shown, matched_idx, mask,
                                                      ovr_set, ovr_gid, gid);
                    }
#ifdef GPU_TEMPLATE_HAS_ALT_DIGEST
                    /* SECOND DIGEST VARIANT -- Metal twin of the block in
                     * gpu_template.cl (added there 2026-09-15, ported here
                     * 2026-09-16).  Its absence was one of the two real
                     * OpenCL->Metal port gaps: gpu_template.cl had this hook
                     * and metal_template.metal had no reference to it at all.
                     *
                     * Some CPU algorithms compute more than one digest per
                     * candidate and count a match on ANY of them.  JOB_NTLMH
                     * is the one that needs it: mdxfind.c hashes the candidate
                     * BOTH through iconv to UTF-16LE and through a byte
                     * zero-extend, and checkhash()es each.  A single-probe
                     * kernel covers only one, and the arm it does not cover is
                     * UNREACHABLE rather than merely slow, because the GPU
                     * claims the batch and the CPU never redoes the work -- so
                     * the run exits 0 saying "None found, sorry!".  On Metal
                     * that is exactly what happened: the core computed both
                     * digests and only the zero-extend one was ever compared,
                     * so a non-ASCII password (whose correct answer is the
                     * UTF-16LE digest) missed in byte mode as well as -8.
                     *
                     * Only a core defining GPU_TEMPLATE_HAS_ALT_DIGEST
                     * compiles this; today that is metal_ntlmh_core.metal
                     * alone, so every other program's text is unchanged.
                     *
                     * Mutually exclusive with the salt axis, same as the
                     * OpenCL twin: a salted alt-digest carrier would need the
                     * three-axis combined_ridx encoding and has no caller. */
#ifdef GPU_TEMPLATE_HAS_SALT
#error "GPU_TEMPLATE_HAS_ALT_DIGEST is unsalted-only; no salted carrier exists"
#endif
                    {
                        uint matched_idx_alt = 0u;
                        if (template_digest_compare_alt(st,
                                        compact_fp, compact_idx,
                                        params.compact_mask, params.max_probe,
                                        params.hash_data_count,
                                        hash_data_buf, hash_data_off,
                                        overflow_keys, overflow_hashes,
                                        overflow_offsets, params.overflow_count,
                                        &matched_idx_alt))
                        {
                            uint combined_ridx_alt =
                                rule_idx * mask_size + mask_idx_local;
                            uint mask_alt = 1u << (iter & 31u);
                            template_emit_hit_alt_or_overflow(hits, hit_count,
                                              params.max_hits,
                                              st, word_idx, combined_ridx_alt, iter,
                                              hashes_shown, matched_idx_alt, mask_alt,
                                              ovr_set, ovr_gid, gid);
                        }
                    }
#endif /* GPU_TEMPLATE_HAS_ALT_DIGEST */
                    /* Advance to the next -i iteration. Mirrors
                     * gpu_template.cl lines 666-677 exactly: the step is
                     * taken only BETWEEN probes, never after the last one.
                     *
                     * This call was stubbed out in Phase 1 (max_iter==1
                     * only) and the "Phase 2 re-adds it" note was never
                     * acted on, so every family served by this legacy
                     * carrier probed the SAME digest max_iter times and
                     * could only ever report x01. Codegen-eligible ops
                     * hid the defect because gpu/codegen_auto_dispatch.c
                     * routes (Metal, iter>1, rules>0) away from here.
                     *
                     * B7.7a algo_mode threading: only metal_md5_core.metal
                     * defines GPU_TEMPLATE_ITERATE_HAS_ALGO_MODE (uppercase
                     * hex for JOB_MD5UC); every other core keeps the legacy
                     * one-argument shape. */
                    if (iter < max_iter) {
#ifdef GPU_TEMPLATE_ITERATE_HAS_ALGO_MODE
                        template_iterate(st, params.algo_mode);
#else
                        template_iterate(st);
#endif
                    }
                }
                } /* salt_local (inner tile) */
            } /* salt_base (SALT_BATCH-stride outer) */
        } /* mask_idx_local */
    } /* rule_idx */
}

/* ---- template_bf_fast: single-block brute force -----------------------------
 *
 * A pure brute-force chunk (no words, no rules, no salt, x01, no -a dot) whose
 * candidate fits one hash block.  The general kernel above stages every
 * candidate byte by byte in a scratch slot and hashes it as an arbitrary-length
 * message; here the candidate lives in the message words themselves.  The
 * candidate length arrives as a Metal function constant, so the host builds one
 * pipeline per length and every M[] index below is a compile-time constant --
 * which is what keeps M in registers.  Per candidate: one compression, the
 * family's own digest compare, and an odometer step that rewrites one byte
 * (more only on a carry).
 *
 * It is compiled into the mask-only and the rules+mask libraries: a brute-force
 * chunk runs the latter with only the synthetic no-rule pass, and this kernel
 * never reads the rule buffers.
 *
 * Contract with template_phase0, so the host and the hit replay need no change:
 * same buffer bindings as the mask-only variant, same (word, lane, [c_lo, c_hi))
 * split of the grid, same absolute index (mask_start + word_idx *
 * mask_offset_per_word + m), the last mask position least significant, and the
 * same hit record (word_idx, mask_idx_local = m, iter 1).
 *
 * The family core opts in by defining TEMPLATE_BF_FAST (1 = big-endian message
 * words, 2 = little-endian), TEMPLATE_BF_LENGTH(M, len) to store the bit length,
 * template_bf_block(st, M) to run one compression on an initialised state, and
 * TEMPLATE_BF_PROBE_Z(st), the third word exactly as its digest compare hands
 * it to probe_compact_idx (hz).  Buffer 20 is the prefilter bitmap. */
#if defined(TEMPLATE_BF_FAST) && defined(GPU_TEMPLATE_HAS_MASK) \
    && !defined(GPU_TEMPLATE_HAS_RULES32) \
    && !defined(GPU_TEMPLATE_HAS_SALT) && !defined(GPU_TEMPLATE_HAS_ALT_DIGEST)

#define TPL_BF_MAXLEN 55u
constant uint tpl_bf_len [[function_constant(0)]];

#if TEMPLATE_BF_FAST == 1
#define TPL_BF_SH(p) (24u - 8u * ((p) & 3u))
#else
#define TPL_BF_SH(p) (8u * ((p) & 3u))
#endif

kernel void template_bf_fast(
    device uchar          *payload          [[buffer(0)]],
    device const uint     *compact_fp       [[buffer(1)]],
    device const uint     *compact_idx      [[buffer(2)]],
    device const uchar    *hash_data_buf    [[buffer(3)]],
    device const ulong    *hash_data_off    [[buffer(4)]],
    device uint           *hits             [[buffer(5)]],
    device const ulong    *overflow_keys    [[buffer(6)]],
    device const uchar    *overflow_hashes  [[buffer(7)]],
    device const uint     *overflow_offsets [[buffer(8)]],
    device atomic_uint    *hashes_shown     [[buffer(9)]],
    device const uchar    *mask_charsets    [[buffer(12)]],
    device const uint     *mask_sizes       [[buffer(13)]],
    device const uint     *bf_bitmap        [[buffer(20)]],
    uint                   gid              [[thread_position_in_grid]])
{
    MetalParams params = *(device const MetalParams *)payload;
    const uint L = tpl_bf_len;
    const uint bm_mask = bf_bitmap[0];

    uint n_words = params.num_words;
    uint mask_size = params.num_salts;
    if (mask_size == 0u) mask_size = 1u;
    uint mlanes = (uint)params.mask_base1;
    if (mlanes == 0u) mlanes = 1u;
    if ((ulong)gid >= (ulong)n_words * (ulong)mlanes) return;
    uint word_idx = gid / mlanes;
    uint mlane = gid - word_idx * mlanes;
    ulong per = ((ulong)mask_size + (ulong)mlanes - 1ul) / (ulong)mlanes;
    ulong c_lo = (ulong)mlane * per;
    ulong c_hi = c_lo + per;
    if (c_hi > (ulong)mask_size) c_hi = (ulong)mask_size;
    if (c_lo >= c_hi) return;

    device atomic_uint *hit_count = (device atomic_uint *)(payload + 128);
    device atomic_uint *ovr_set   = (device atomic_uint *)(payload + 100);
    device atomic_uint *ovr_gid   = (device atomic_uint *)(payload + 104);

    /* Decode this lane's first candidate, last position least significant. */
    uint sz[TPL_BF_MAXLEN];
    uint dg[TPL_BF_MAXLEN];
    ulong idx = params.mask_start
              + (ulong)word_idx * (ulong)params.mask_offset_per_word + c_lo;
    for (int p = (int)L - 1; p >= 0; p--) {
        uint s = mask_sizes[p];
        if (s == 0u) s = 1u;
        sz[p] = s;
        dg[p] = (uint)(idx % (ulong)s);
        idx /= (ulong)s;
    }

    uint M[16];
    for (uint j = 0u; j < 16u; j++) M[j] = 0u;
    for (uint p = 0u; p < L; p++)
        M[p >> 2] |= (uint)mask_charsets[p * 256u + dg[p]] << TPL_BF_SH(p);
    M[L >> 2] |= 0x80u << TPL_BF_SH(L);
    TEMPLATE_BF_LENGTH(M, L);

    for (ulong m = c_lo; m < c_hi; m++) {
        template_state st;
        template_init(st);
        template_bf_block(st, M);
        /* Prefilter (gpu_metal.m, struct metal_bfbm): a clear bit for the
         * digest's third word means no loaded digest can match. bm_mask == 0
         * means the host disabled the filter (did not fit cache/memory, or
         * build failed) -- probe every candidate, never drop a hit. */
        uint zb = TEMPLATE_BF_PROBE_Z(st) & bm_mask;
        uint pf_pass = (bm_mask == 0u)
                     ? 1u : ((bf_bitmap[1u + (zb >> 5)] >> (zb & 31u)) & 1u);
        uint matched_idx = 0u;
        if (pf_pass != 0u &&
            template_digest_compare(st,
                                    compact_fp, compact_idx,
                                    params.compact_mask, params.max_probe,
                                    params.hash_data_count,
                                    hash_data_buf, hash_data_off,
                                    overflow_keys, overflow_hashes,
                                    overflow_offsets, params.overflow_count,
                                    &matched_idx)) {
            uint combined_ridx = (uint)m;
            uint iter = 1u;
            uint dmask = 1u << (iter & 31u);
            template_emit_hit_or_overflow(hits, hit_count, params.max_hits,
                                          st, word_idx, combined_ridx, iter,
                                          hashes_shown, matched_idx, dmask,
                                          ovr_set, ovr_gid, gid);
        }
        /* Odometer: bump the last position; carry leftward only on a wrap. */
        for (int p = (int)L - 1; p >= 0; p--) {
            uint d = dg[p] + 1u;
            bool wrap = (d >= sz[p]);
            if (wrap) d = 0u;
            dg[p] = d;
            uint sh = TPL_BF_SH((uint)p);
            M[(uint)p >> 2] = (M[(uint)p >> 2] & ~(0xFFu << sh))
                            | ((uint)mask_charsets[(uint)p * 256u + d] << sh);
            if (!wrap) break;
        }
    }
}
#undef TPL_BF_SH
#endif /* TEMPLATE_BF_FAST */
