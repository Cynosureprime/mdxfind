/*
 * $Revision: 1.25 $
 * $Log: gpu_template.cl,v $
 * Revision 1.25  2026/09/28 11:36:45  dlr
 * Work around four AMD fglrx 1573.4 compiler defects so the GPU program builds with optimisation enabled on Tahiti. Defects A and B crashed clLinkProgram inside libamdocl64 on the 76-arm apply_rule opcode switch, 120,814 frames into a recursion cycle for one variant and a null dereference at 21 frames for the other. Both are avoided by dispatching through an opcode range tree rather than one flat switch, byte-exact on a 262,144-lane control of which 159,355 lanes exercise rejection paths. Defects C and D are one bug, one crashing and one diagnosing it as LLVM ERROR Cannot select for a one-byte load whose address derives from a 64-bit value. The real trigger is a 64-bit divide by a runtime divisor, not the truncation: masking the index and limb-dividing inside the loop each still crash. Replaced by a mixed-radix limb peel that drops the prepend and append split as redundant, keeping the full 2^64 mask keyspace instead of capping at 2^32, which would have reintroduced the fan-out ceiling fixed in 1.600 through 1.603. Differential over eight cases including just below 2^32, exactly 2^32, 2^40 and 2^48 agrees with an odometer that never divides and with a 128-bit reference; the negative control dropping the inter-limb carry diverges on all three copies on both hosts. On a non-mask algorithm on Pascal, SHA-256 with mask_total 0, throughput rises 0.626 to 0.655 Gh/s, so removing the divide is a gain rather than a tax. apply_rule is mirrored by hand in three files; all three verified identical after the change apart from the deliberate PROFILE_VARIANT 3 stub in gpu_kernel_a_rules.cl. Not yet exercised by a production run on gp1, where the legacy kernel is still selected.
 *
 * Revision 1.24  2026/09/18 20:45:02  dlr
 * Phase 0a DESCRYPT e500 GPU speedup, both backends. Three increments to the existing scalar carrier, no new kernel and no new family: one, the SP tables staged into local and threadgroup memory via a new sibling hook GPU_TEMPLATE_HAS_SHARED_LOCAL, one shared 2 KB workgroup copy rather than the per-lane writable slab of HAS_LOCAL_BUFFER, which pins the workgroup to 8 and does not compose with HAS_PRE_SALT; two, a nibble-table key setup built on device from the same DESCRYPT_pc2 walk the bit loop used; three, GPU_TEMPLATE_HAS_PRE_SALT on the scalar kernel, hoisting the key schedule out of the salt loop where it had been recomputed for every one of 4,096 salts. The two backends ship at different levels because the measurements disagree about which increment pays, and the reason is structural. OpenCL ships level 1: increment 1 alone takes a GTX 1080 from 13.5 to 146.1 M crypt per second at 3,471 salts, 10.79 times, and 1.40 times ahead of hashcat -a 0 measured on the same non-cracking fixture the same hour at 104.6. Increment 2 is neutral there at minus 0.04 percent and increment 3 costs 75.9 percent at 16 salts because it divides the NDRange by SALT_BATCH. Metal ships level 3 with the key tables off: increment 1 gives only 10 to 11 percent because Apple has no constant-cache broadcast penalty to relieve, increment 2 is a loss of 9.5 to 11.2 percent, and increment 3 is the whole win at plus 32.8 percent on an M1 and plus 44.2 percent on an M2 Max, because the Metal generic-family grid is num_words alone with rule and mask and salt as inner loops, so the hoist removes work without removing a grid axis. Net shipped gain over pre-0a at 3,471 salts: 10.79 times on the 1080, 35.8 percent on M1, 42.3 percent on M2 Max. Both Apple GPUs independently agree level 3 is fastest at every salt count, so no per-GPU selection is warranted. DESCRYPT_SALT_BATCH is its own constant at 16 and deliberately not dynsize_compile_time_N, whose single shared 64 belongs to the MD5SALT servo and would make two algorithms re-JIT each other. All knobs are compile-time ifndef; no environment variable is read. Byte identity of the shared templates proven rather than assumed: 111 OpenCL program variants and 162 Metal variants preprocessed against the prior revision with zero lines differing, the template additions being pure insertions inside the new ifdef. Correctness validated against glibc and Darwin crypt 3, an implementation by different authors rather than mdxfind own crypt-des.c, over 8 passwords by all 4,096 salts, 32,768 of 32,768 recovered with zero differences on both backends and zero CPU versus GPU divergence, plus CPU equals GPU on the real 47,366-hash list, the five adjacent DES-family types unchanged, the 1.591 salt-compaction bounds fix not regressed, and -z mode unchanged. Two brief assumptions were measured wrong and are recorded here: the key schedule does not become 25 to 35 percent of the kernel once the tables move, and increment 1 returns no constant-bank headroom because the constant table is the source the local copy initialises from, with dot-const totalling 21,324 bytes before and after.
 *
 * Revision 1.23  2026/09/17 16:56:05  dlr
 * Publish-safety scrub: the embedded og text carried a real name, which mdxfind-release copies verbatim into the public repo. Replaced with Waffle throughout. Comment text only; no kernel change, and the generated _str.h were regenerated to match.
 *
 * Revision 1.22  2026/09/17 04:24:53  dlr
 * Correct the header note to match the code: this kernel is no longer side-by-side with md5_rules_phase0 behind an env selector. B5 made the template the production path for every wired algorithm and the MDXFIND_GPU_TEMPLATE selector was removed on 2026-09-16; md5_rules_phase0 survives only as an MD5 fallback for a failed template compile. Comment only, no kernel change.
 *
 * Revision 1.21  2026/09/17 03:37:43  dlr
 * Add the GPU_TEMPLATE_HAS_ALT_DIGEST second-digest hook, the OpenCL twin of the metal_template.metal 1.11 change. A candidate may need two digests compared per pass; the template now carries an optional alt slot and the dispatch compares both.
 *
 * Revision 1.20  2026/09/15 21:32:33  dlr
 * UTF-32 rule path on the shared template: 57 programs, 75 hash types, one source.
 *
 * GPU_U32_WALKER_PRESENT is defined by gpu_u32_walker.cl, which the host appends to a program's source list only when -8 is active, so this one file serves both engines and a byte-mode run compiles text that is byte-identical to the pre-UTF-32 program. Proven rather than asserted: cc -E -P of this file against its 1.19 copy, with the marker undefined, differs by ZERO lines, so the kernel cache key, the private-memory footprint and the PTX are all unchanged. A -DGPU_U32_RULES build option would have done the same job but would have had to be threaded through 57 per-algorithm compile helpers and could drift out of step with the source list it describes; the marker cannot, because it IS the source list.
 *
 * word_offset is masked with U32_OFF_MASK and the word class read from bits 30-31. Unmasked was the prior failure: the tag went in while the byte kernel ran, every offset carried bit 30, and the result was wild global reads and md5_rules ovr-state read err=-5. The UTF-32 half of rule_offset is based at params.num_masks, which this kernel already overloads as its rule count. buf is passed as BOTH bytebuf and out to u32_run_pair, which is safe by inspection because the byte arm's closing copy degenerates to self-assignment and the UTF-32 arm never touches bytebuf; one buffer means the mask block, the no-op test and the hash are the same code for both engines instead of a fork of every line after the walker. The buffer widens to TPL_BUF_BYTES equal to U32_OUT_BYTES under the gate, because the UTF-32 arm encodes up to U32_BUF_LIMIT codepoints at 4 bytes each, and TPL_BUF_LIMIT replaces RULE_BUF_LIMIT in the MASK block ONLY: the input-length clamp stays on RULE_BUF_LIMIT because that is the input gate, not a property of the output buffer, and the MD5 mixed kernel clamps the same way.
 *
 * template_phase0_test is deliberately untouched. It is the byte-exact differ against md5_rules_phase0_test, driven from a fixture that writes untagged word offsets, so the tag it would have to mask is never present.
 *
 * Validated with one known-answer crack per hash type per backend: class-W base word A-umlaut O-umlaut U-umlaut STRASSE under rule l, whose correct result the byte engine cannot produce because it lowercases only the ASCII tail, so a hit is positive proof the UTF-32 arm ran and produced the right codepoints. 73 of 75 types pass on a GTX 1080 and 59 of 75 on an Apple M1; every miss on both backends was confirmed pre-existing by re-running the same fixture in byte mode with no rules, and a sample re-confirmed against a pre-change binary. CPU and GPU byte-identical at volume: MD5 800 of 800, and SHA1, SHA256, SHA512, SHA3-512, MD4, RMD160, KECCAK224 and MD5RAW 300 to 400 each, over about 2 million word-rule pairs per type.
 *
 * Revision 1.19  2026/09/11 19:46:35  dlr
 * Rule-engine parity block, character classes on GPU, 2-byte packed-word length, and two dispatch guards.
 *
 * Byte engine brought to parity with the documented john and hashcat feature sets. Character classes in both syntaxes: inline ?C uses the john table with complement-by-case-toggle, a ~ prefix selects the hashcat table. Nine verbs take a class, opcodes 0x80 to 0x89. ~e?C needs its own opcode 0x89 because hashcat class title-case is a different algorithm from the john form, not the same one with a class test substituted. The ?s class is hashcat class_sym in BOTH tables and john user classes ?0 to ?9 are not implemented, both per operator ruling. ?? is the literal-? escape, so purging a literal ? is now written @?? and 8 lines across the shipped rule files stop loading, every one of them a rule john also rejects.
 *
 * Other parity fixes in the same block: c C E and e act on position 0, not on the first alphabetic character, which john and hashcat agree on and mdxfind did not; x and X follow hashcat when out of range, superseding an earlier ruling for john; a candidate a rule empties is kept, following hashcat; T is bounds-checked as john does; X honours the memory offset N, which was read and then ignored so every offset gave the same answer; B is added from hashcat master. ruleproc32 refuses a class loudly rather than silently reinterpreting it, and accepts the ?? escape identically, closing a byte-versus-utf32 divergence where the same rule text produced different candidates in each engine with no diagnostic.
 *
 * All ten class opcodes plus =NX and %NX promoted from CPU-only to GPU-eligible and implemented in all six rules kernels, sharing one 480-byte constant-address-space membership table in gpu_common.cl and metal_common.metal so the six cannot drift. Three real rule files now have zero CPU-only rules.
 *
 * Packed-word length widened from one byte to two, little-endian, written and read byte by byte so it depends on neither host alignment nor host endianness. The admission gate allows GPU_RULES_MAX_INPUT_LEN 40959 while the wire field held 255, so any word of 256 to 40959 bytes was hashed as its first len mod 256 bytes: 285 as its first 29, 300 as its first 44. The emitted plaintext matched the emitted digest so nothing downstream could detect it. 11 kernel read sites across 7 files, 3 host writers, 2 host hit decoders and the buffer-full check move together.
 *
 * Two dispatch guards. C2.3 now tests the per-word word_packed_by_rules_engine rather than the thread-persistent my_jobg_rules, which differ whenever a word is walked but not packed. FastRule is disabled when this iteration is not the no-rule pass, making entered-at-the-rule-stream-origin a precondition rather than an assumption: the SIMD walker was re-draining the remaining rules from the first CPU-only rule output, so exactly one CPU-partition candidate survived per word.
 *
 * Validation: john class sweep 66 of 75 with all 9 differences the ruled empty-word policy, hashcat class sweep 21 of 21, X 22 of 22, x 16 of 16, c C E e 50 of 50 against john, rules32 conformance 165 of 165, zero silent byte-versus-utf32 divergences, wire round trip proven for all 40960 admitted lengths. Five GPU fixtures CPU equals GPU on a GTX 1080 and an M2 Max, including 113 of 113 on the fixture that measured 84 of 113 before the FastRule guard, and 126 of 126 on words from 1 to 4096 bytes. Regression on shipped rule files: Hash-IT_Crazy_Rules 6828885 rules, all_gj 208010 and T0XlC byte-identical.
 *
 * Also included in mdxfind.c and authored by Waffle, not by me: the AIX cmiyc challenge-3 algorithm validation comment block, recording the ppcemu emulated-oracle confirmation and the 504-hash corpus confirmation at the live parameters.
 *
 * Revision 1.18  2026/05/18 14:38:29  dlr
 * Fix nested comment that broke OpenCL JIT compile. Inner '+'*' inside doc comment terminated the outer block, exposing prose as code (Pascal err -11). Symptom: e31 GPU dispatch fell back to CPU. Replace inline note with a second line outside the offending position.
 *
 * Revision 1.17  2026/05/18 14:31:02  dlr
 * Phase 2h-A doc sync - template_pre_salt_state struct shape updated to match gpu_md5salt_core.cl rev 1.7. Doc-only edit; no code path changes here.
 *
 * Revision 1.16  2026/05/11 14:16:27  dlr
 * Phase 1.8 kernel-side REVERT (gpu_template.cl): remove the runtime-bounded `for (uint iter_idx = 0u; iter_idx < inner_iter; iter_idx++)` wrap at line ~439 (and matching close at ~701). Caused 2.19× Pascal kernel regression (NVCC register pressure spike on inner_iter=1 codegen path; whole-kernel register allocator forced worst-case allocation). Confirmed via task #239 mdx-debug spike on JOB_MD5 BF (Phase 1.5 1.18 GH/s → Phase 1.8 0.54 GH/s on fpga 1080). User observed e31 regression which traced to same root cause — every algo using gpu_template.cl (incl JOB_MD5SALT) inherited the wrap. Phase 1.8c body-duplication attempt (Phase 0 defer) confirmed whole-kernel reg-alloc scoping was the issue. Also removed iter_idx variable, `if (iter_idx > 0u) { ... }` save/restore block, and Phase 1.8 mask_idx_abs += iter_idx*mask_size shift (now mask_idx_abs = mask_idx_abs_base directly). Combined_ridx unsalted encoding reverted to Phase 1.7 form `rule_idx * mask_size + mask_idx_local`. Phase 1.5 ulong widening of mask_idx_abs PRESERVED (correctness for >4G keyspaces). LOC delta -35 (769 → 734). Salted combined_ridx unchanged (host servo guards salted with inner_iter=1). Validated on fpga 1080: V1 raw MD5 BF 1.021 GH/s (restored Phase 1.7 baseline); V2 e31 MD5SALT 4-digit 3/3 cracks 0.03s; V3 non-BF wordlist 3/3; V4 10-digit BF (>4G keyspace) 3/3 cracks at 1.897 GH/s — Phase 1.5 widening preserved.
 *
 * Revision 1.15  2026/05/11 05:22:02  dlr
 * Backfill $Revision/$Log RCS keyword stanzas per feedback_rcs_keyword_stanzas.md. Passive 4-line comment block at top of file; no behavioral change. Hand-authored .cl file was missing required stanzas (per memory: all hand-authored .c/.h/.cl/.frag/.tmpl/.py/.sh files MUST contain $Revision/$Log keyword stanzas). Build green on .205 against the post-add files; OpenCL compile strips comments so no kernel behavior change.
 *
 */
/* gpu_template.cl — generic dispatch-template kernel skeleton (Memo B
 * Phase B2).
 *
 * STATUS: B2 — STRUCTURAL PREREQUISITE, default OFF, MD5-only.
 *
 * The template body provides the SHARED infrastructure that every
 * algorithm template-instantiated under Memo B Phase B4-B7 will use:
 *
 *   - payload decode (B1 coalesced wire format from
 *     project_memo_b_dispatch_template.md §1)
 *   - geometry (gid -> (word_idx, rule_idx))
 *   - rule walker (apply_rule from gpu_md5_rules.cl, shared verbatim)
 *   - rejection + no-op detection (preserves feedback_no_rule_pass.md)
 *   - iterated probe loop (drives template_digest_compare in a
 *     loop with template_iterate steps)
 *   - cursor skeleton (read but unused in B2; B3 wires real restart
 *     logic per Memo B §2)
 *   - overflow back-pressure (today's "warn at 90%, drop" semantics
 *     only -- full grow/split/drain is B3)
 *
 * The template invokes per-algorithm extension functions defined in
 * gpu_<algo>_core.cl (this build: gpu_md5_core.cl):
 *
 *   template_state              -- algorithm-defined state struct
 *   template_init               -- algorithm-defined IV install
 *   template_transform          -- per-block compress
 *   template_finalize           -- pad + finalize
 *   template_iterate            -- -i loop step (hex_lc + rehash)
 *   template_digest_compare     -- probe wrapper
 *   template_emit_hit           -- HASH_WORDS-aware EMIT_HIT_N wrapper
 *   HASH_BLOCK_BYTES, HASH_WORDS -- compile-time geometry
 *
 * Build sources passed to clCreateProgramWithSource (in this order):
 *
 *   gpu_common_str        -- md5_block, EMIT_HIT_*, OCLParams,
 *                            probe_compact_idx, hex helpers
 *   gpu_md5_rules_str     -- apply_rule (shared rules walker)
 *   gpu_md5_core_str      -- algorithm geometry + 4 extension fns
 *   gpu_template_str      -- this file (template_phase0 kernel)
 *
 * Cache key (R3 mitigation): gpu_kernel_cache_build_program is now
 * passed defines_str = "HASH_WORDS=4,HASH_BLOCK_BYTES=64" so distinct
 * algorithm tuples receive distinct cache keys even though the
 * gpu_template.cl source text is identical.
 *
 * B2 shipped this kernel side-by-side with gpu_md5_rules.cl's
 * md5_rules_phase0, behind an MDXFIND_GPU_TEMPLATE env selector, so that
 * R2 (register pressure on AMD gfx1201) could not block the merge. B5
 * then made the template the production path for every wired algorithm
 * and the selector became dead weight; it was removed on 2026-09-16.
 * md5_rules_phase0 survives only as an MD5 fallback for a failed
 * template compile.
 *
 * R1 mitigation (AMD ROCm comgr addrspace fragility): the template
 * keeps the single-private-buffer pattern from gpu_md5_rules.cl r28.
 * No __private uchar* helper functions; no addrspace-cast ternary
 * pointers. Inline modifications only.
 *
 * Kernel signature MUST MATCH md5_rules_phase0 (gpu_md5_rules.cl) so
 * gpu_opencl_dispatch_md5_rules can swap kernels by changing only the
 * cl_kernel handle. 14 args, payload first.
 */

/* Phase 6 BCRYPT (2026-05-08): the BCRYPT carrier needs a workgroup-shared
 * __local buffer (Eksblowfish S-boxes, 4 KB per lane × BCRYPT_WG_SIZE=8
 * lanes = 32 KB per WG) — slab gpu_bcrypt.cl precedent. OpenCL 1.2 §6.5.3
 * forbids `__local` declarations inside non-kernel functions, so we
 * declare it INSIDE template_phase0 (kernel-function scope) and pass it
 * as a __local pointer + per-lane lid into template_finalize. The 8-arg
 * salted template_finalize signature is gated on
 * GPU_TEMPLATE_HAS_LOCAL_BUFFER (set only by gpu_opencl_template_compile_-
 * bcrypt's build_opts -D list). All other algorithms (60+) compile
 * with the macro UNDEFINED — the preprocessor strips the ifdef block
 * entirely so their build output is byte-identical to pre-Phase 6.
 *
 * The reqd_work_group_size attribute pins WG=BCRYPT_WG_SIZE (8) at
 * kernel-decl time — required because the __local buffer is sized
 * relative to the WG, and the dispatch-side `local = BCRYPT_WG_SIZE`
 * override (gpu_opencl.c) must match. Mirror of slab gpu_bcrypt.cl
 * line 427. */

/* B1+lane-batch MD5SALT pre-salt hoist scaffold (2026-05-09 experiment):
 * introduces an optional dispatch shape gated behind GPU_TEMPLATE_HAS_PRE_SALT.
 * Purpose: lift the password-only portion of a salted hash (e.g. the
 * inner MD5(password) of MD5SALT's MD5(MD5(password) || salt)) OUT of the
 * per-(word,rule,mask,salt) inner loop and into a per-(word,rule,mask,
 * salt_chunk) pre-pass, where salt_chunk groups SALT_BATCH consecutive
 * salts. The salt axis is replaced with a salt_chunk axis of size
 * ceil(num_salts_per_page / SALT_BATCH); each lane processes SALT_BATCH
 * salts serially after computing inner+hex once. Tunable via
 * SALT_BATCH compile-time macro (default 16; pass via -DSALT_BATCH=N).
 *
 * Mutual exclusion: GPU_TEMPLATE_HAS_PRE_SALT is mutually exclusive with
 * GPU_TEMPLATE_HAS_LOCAL_BUFFER. It REQUIRES GPU_TEMPLATE_HAS_SALT.
 *
 * Hook signatures (defined by the algorithm core, e.g. gpu_md5salt_core.cl):
 *
 *   typedef struct { uint M[8]; uint a8,b8,c8,d8; uint inner_len; } template_pre_salt_state;
 *                              -- shape changed in Phase 2h-A from M[16]+inner_len.
 *
 *   void template_pre_salt(uchar *buf, int new_len, uint algo_mode,
 *                          template_pre_salt_state *pre_state);
 *       For algo_modes that benefit from inner-MD5+hex hoisting (mode 0),
 *       computes the password-only digest and stores hex-encoded result in
 *       pre_state->M with pre_state->inner_len == 32 (or whatever inner
 *       layout the algorithm uses). For algo_modes that don't benefit
 *       (modes 1-6), sets pre_state->inner_len = 0xFFFFFFFFu (sentinel)
 *       so template_finalize_post falls through to the legacy path.
 *
 *   void template_finalize_post(template_state *st,
 *                               const template_pre_salt_state *pre_state,
 *                               const uchar *buf, int new_len,
 *                               __global const uchar *salt, uint slen,
 *                               uint algo_mode);
 *       For non-sentinel pre_state: completes outer-MD5(hex32 || salt).
 *       For sentinel pre_state: calls into legacy template_finalize().
 *
 * Per-dispatch wall-clock target 250-500 ms with num_salts_per_page +
 * SALT_BATCH sized so the inner serial loop dominates without any single
 * kernel exceeding 500 ms. The host (gpu_opencl.c) computes
 * chunks_per_page = (num_salts_per_page + SALT_BATCH - 1) / SALT_BATCH
 * for the NDRange salt axis; the kernel performs the same calc to bound
 * the inner loop.
 *
 * Scaffold-only: when GPU_TEMPLATE_HAS_PRE_SALT is undefined (every
 * algo today), the preprocessor strips every HAS_PRE_SALT-gated block —
 * non-opt-in algorithms compile and execute byte-identically to pre-B1. */
#ifndef SALT_BATCH
#define SALT_BATCH 16
#endif

/* Phase 0a DESCRYPT (2026-09-18): GPU_TEMPLATE_HAS_SHARED_LOCAL.
 *
 * A SECOND, different __local hook, and the difference from
 * GPU_TEMPLATE_HAS_LOCAL_BUFFER above is the whole point of it being
 * separate:
 *
 *   HAS_LOCAL_BUFFER (BCRYPT)     per-lane PARTITION of a writable slab,
 *                                 1024 uints x BCRYPT_WG_SIZE lanes, WG
 *                                 pinned to 8 by reqd_work_group_size,
 *                                 no barrier because no lane reads
 *                                 another lane's slot.
 *   HAS_SHARED_LOCAL (DESCRYPT)   ONE workgroup copy of a READ-ONLY
 *                                 table block, sized absolutely (not per
 *                                 lane), WG unpinned, and it DOES need a
 *                                 barrier because every lane reads every
 *                                 slot.
 *
 * The barrier is why the init sits at the very top of the kernel, ahead
 * of the `gid >= total` early return: a barrier below that return is not
 * reached by the tail lanes of the last workgroup (global is rounded up
 * to a multiple of local), which is undefined behaviour and deadlocks on
 * some drivers.  hashcat puts its SYNC_THREADS() in the same place, ahead
 * of `if (gid >= GID_CNT) return;` -- OpenCL/m01500_a0-pure.cl:56-68.
 *
 * Hooks the algorithm core must define when it sets the macro:
 *
 *   GPU_TEMPLATE_SHARED_LOCAL_UINTS     size of the block, in uints
 *   void template_shared_local_init(__local uint *tbl, uint lid, uint lsz)
 *
 * and the extra trailing `__local const uint *` argument on
 * template_finalize (and on template_pre_salt / template_finalize_post
 * when HAS_PRE_SALT is also set).  Both macros are defined BY THE CORE,
 * not by host build_opts, because the core source string precedes this
 * one in gpu_template_sources() (gpu/gpu_opencl.c) -- same mechanism
 * GPU_TEMPLATE_HAS_ALT_DIGEST uses.
 *
 * Unlike HAS_LOCAL_BUFFER this one composes with HAS_PRE_SALT; DESCRYPT
 * needs both (shared SP table AND a key schedule hoisted out of the salt
 * loop).  Pairing it with HAS_LOCAL_BUFFER has no caller and two
 * conflicting notions of what the __local block is for, so refuse it. */
#if defined(GPU_TEMPLATE_HAS_SHARED_LOCAL) && defined(GPU_TEMPLATE_HAS_LOCAL_BUFFER)
#error "GPU_TEMPLATE_HAS_SHARED_LOCAL and GPU_TEMPLATE_HAS_LOCAL_BUFFER are mutually exclusive"
#endif

/* ----------------------------------------------------------------------
 * Working-buffer geometry.
 *
 * GPU_U32_WALKER_PRESENT is defined by gpu_u32_walker.cl, which the host
 * appends to this program's source list ONLY when `-8` is active
 * (gpu_template_sources(), gpu_opencl.c).  It is the whole switch: one
 * template source serves both engines, and a byte-mode run compiles a
 * program that is byte-identical to the pre-UTF-32 one -- same text, same
 * cache key, same private-memory footprint.
 *
 * The UTF-32 arm needs a wider output buffer than the byte arm: a 1024-byte
 * input word is at most 1024 codepoints, a duplicating verb can take that to
 * U32_BUF_LIMIT, and encoding those back to UTF-8 costs up to 4 bytes each.
 * U32_OUT_BYTES (8192) is that bound and is the same constant the MD5 mixed
 * kernel sizes its `cand` with, so the two kernels cannot disagree about what
 * the walker may emit.  Under `-8` the per-lane private cost is
 * 8192 + 2 * U32_BUF_ELEMS * 4 = 24,576 bytes, against 2,048 for byte mode.
 * That is the occupancy price of the mode and it is paid only when asked for.
 *
 * TPL_BUF_LIMIT replaces RULE_BUF_LIMIT in the MASK block below -- and only
 * there.  The input-length clamp stays on RULE_BUF_LIMIT because that is the
 * INPUT gate (GPU_RULES_MAX_INPUT_LEN's companion), not a property of the
 * output buffer, and the mixed kernel clamps the same way.
 * ---------------------------------------------------------------------- */
#ifdef GPU_U32_WALKER_PRESENT
#define TPL_BUF_BYTES  U32_OUT_BYTES
#define TPL_BUF_LIMIT  (U32_OUT_BYTES - 15)
#else
#define TPL_BUF_BYTES  RULE_BUF_MAX
#define TPL_BUF_LIMIT  RULE_BUF_LIMIT
#endif

/* ?w ?W ?q placeholder runs (mdxfind.c mask_ph_pairs): the host defines
 * GPU_TEMPLATE_HAS_SEGS for the whole run, and the mask block below becomes
 * the segment assembly.  See gpu_mask_seg.inc. */
#ifdef GPU_TEMPLATE_HAS_SEGS
#include "gpu_mask_seg.inc"
#endif

#ifdef GPU_TEMPLATE_HAS_LOCAL_BUFFER
__kernel __attribute__((reqd_work_group_size(BCRYPT_WG_SIZE, 1, 1)))
#else
__kernel
#endif
void template_phase0(
    __global uchar        *payload,         /* coalesced: params + hit_count + word_offset + packed */
    __global const uchar  *rule_program,
    __global const uint   *rule_offset,
    __global const uint   *compact_fp,
    __global const uint   *compact_idx,
    __global const uchar  *hash_data_buf,
    __global const ulong  *hash_data_off,
    __global const ushort *unused_hash_data_len,
    __global uint         *hits,
    __global const ulong  *overflow_keys,
    __global const uchar  *overflow_hashes,
    __global const uint   *overflow_offsets,
    __global const ushort *unused_overflow_lengths,
    __global volatile uint *hashes_shown,
    /* B7.1-B7.5: multi-position prepend+append mask charsets. Layout is
     * row-major by position index, using the SLAB-PATH CONVENTION (see
     * gpu_kernels.cl md5_mask_batch / gpu_mask_desc): positions
     * [0..n_prepend) are prepend rows, positions [n_prepend..n_prepend+
     * n_append) are append rows. Row i at offset i*256 holds the 256-byte
     * charset table for that position; only the first mask_sizes[i] bytes
     * of each row are valid. Total capacity is MASK_POS_CAP=32 rows
     * (16 prepend + 16 append max), so the buffer is 32*256=8192 bytes.
     *
     * B7.1 was single-position append (only row 0 read). B7.2 extended to
     * multi-position append (rows [0..n_append) for the n_prepend==0 case).
     * B7.3 adds single-position prepend (row 0 holds the prepend charset
     * when n_prepend==1; n_append==0). B7.4 extends to multi-position
     * prepend (rows [0..n_prepend) for the n_append==0 case). B7.5 mixes
     * both: rows [0..n_prepend) prepend, rows [n_prepend..n_prepend+
     * n_append) append (matches slab convention exactly).
     *
     * For B7.2 backward-compat (n_prepend==0): row 0 still holds append
     * position 0's charset — the layout reduces to the B7.2 packing.
     * Byte-exact backward-compatible. */
    __global const uchar  *mask_charsets,
    /* B7.1-B7.5: per-position charset sizes. mask_sizes[i] gives the count
     * of valid bytes in mask_charsets[i*256..i*256+256). Only the first
     * (n_prepend + n_append) entries are read; the rest is sentinel of 1
     * (so any stray divmod terminates safely). The kernel uses mask_sizes[]
     * to decompose mask_idx into per-position indices via successive
     * divmod (last position innermost in each section). */
    __global const uint   *mask_sizes
    /* B6 salt-axis (2026-05-06): three appended args, gated behind
     * #ifdef GPU_TEMPLATE_HAS_SALT. Layout mirrors gpu_md5salt.cl slab path:
     *   salt_buf  -- concatenated salt bytes for the WHOLE salt list (not
     *                paged); salt N starts at salt_offsets[N], length is
     *                salt_lens[N]. The host uploads the full list once via
     *                gpu_opencl_set_salts() per batch.
     *   salt_off  -- per-salt byte offset into salt_buf, uint32 array.
     *   salt_len  -- per-salt byte length, uint16 (ushort) array
     *                (matches gpu_md5salt.cl:3 + host uint16_t at
     *                gpu_opencl.c:2580-2591 — see §13.3).
     *
     * The unsalted instantiation elides these args entirely; the kernel
     * signature stays at 16 args for the 32 already-validated cores.
     * Salted variant signature is 19 args. */
#ifdef GPU_TEMPLATE_HAS_SALT
    , __global const uchar  *salt_buf
    , __global const uint   *salt_off
    , __global const ushort *salt_lens
#endif
    /* UTF-32 path: the two 1:1 case tables, CONCATENATED (up at
     * [0 .. U32_CASE_N-1], lo above it).  Appended LAST -- after the salt
     * args -- so every existing argument index is unchanged and the host's
     * single SETARG ladder needs one extra bind at the end rather than a
     * renumbering.  __global rather than __constant because 26,048 bytes of
     * constant data put the program past NVIDIA's 64 KB bank and ptxas
     * refused the build; see gpu_u32_walker.inc.  Present only when `-8` is
     * active, because that is the only time the host appends the walker
     * source -- see gpu_template_sources() in gpu_opencl.c. */
#ifdef GPU_U32_WALKER_PRESENT
    , __global const uint   *case_tab
#endif
    /* Placeholder runs: candidates the host's bound said would fit and did
     * not.  Read after every dispatch; nonzero is fatal.  Last, after
     * case_tab, for the same reason case_tab is. */
#ifdef GPU_TEMPLATE_HAS_SEGS
    , __global uint *seg_ovf
#endif
    )
{
    /* Decode payload header. params struct sits at offset 0; copy to
     * private memory so subsequent field accesses stay in registers. */
    __global const OCLParams *params_buf = (__global const OCLParams *)payload;
    OCLParams params = *params_buf;
#ifdef GPU_TEMPLATE_HAS_SHARED_LOCAL
    /* Phase 0a (2026-09-18): ONE workgroup copy of the core's read-only
     * table block, filled cooperatively and then fenced.  MUST stay above
     * the `gid >= total` early return below -- see the macro's block
     * comment near SALT_BATCH for why. */
    __local uint tpl_shared[GPU_TEMPLATE_SHARED_LOCAL_UINTS];
    template_shared_local_init(tpl_shared,
                               (uint)get_local_id(0),
                               (uint)get_local_size(0));
    barrier(CLK_LOCAL_MEM_FENCE);
#endif
    uint n_words = params.num_words;
    uint n_rules = params.num_masks;
    /* B7.1-B7.5 mask geometry: third axis is mask_idx in [0, mask_size).
     * When no mask is active mask_size == 1 and the kernel collapses to
     * the pre-B7 (word, rule) behavior — one-iteration mask loop, no
     * append, no prepend.
     *
     * mask_size is threaded through OCLParams.num_salts. The salts field
     * is unused in the rules-engine / template dispatch path (the slab
     * path's salted kernels have their own kern_packed_fam[] entries),
     * so we repurpose it as mask_size — same convention as num_masks
     * being repurposed as n_rules in this dispatch path. The host sets
     * num_salts = product(mask_sizes[0..n_prepend+n_append)) when MaskCount
     * is active and the (n_prepend, n_append) configuration is in scope
     * (B7.5 scope: n_prepend in [0, MASK_POS_CAP], n_append in [0,
     * MASK_POS_CAP], n_prepend + n_append >= 1, both bounded by
     * MASK_POS_CAP=16); otherwise num_salts = 1.
     *
     * B7.1: n_append==1 only.
     * B7.2: n_prepend==0, n_append in [1, MASK_POS_CAP].
     * B7.3: n_prepend==1, n_append==0.
     * B7.4: n_prepend in [1, MASK_POS_CAP], n_append==0.
     * B7.5: n_prepend in [0, MASK_POS_CAP], n_append in [0, MASK_POS_CAP],
     *       n_prepend + n_append >= 1.
     * B7.6: same as B7.5; user-defined classes are charset-byte changes
     *       in the upload, no kernel change.
     * B7.8: cap lifted from 8 to 16 per side (32 total rows). Same
     *       divmod loop, just larger bound. */
    /* mask_active is derived from the mask axis SIZE, not from the presence of
     * prepend/append positions.  The -a dot axis multiplies 2^N into the same
     * axis (plan section 15) and has no positions of its own, so a
     * positions-only test would collapse mask_size to 1 and the dot sweep would
     * never iterate.  Deriving it from the size is self-consistent -- the axis
     * is active exactly when it has more than one coordinate -- and is neutral
     * for every existing run, because the host sets b71_mask_size to 1 when no
     * mask is configured (gpu_opencl.c:15191). */
    uint mask_active = 1u;   /* refined below, once mask_size is known */
#ifdef GPU_TEMPLATE_HAS_SALT
    /* B6 salt-axis (2026-05-06): num_salts is overloaded as
     *   num_salts = mask_size * num_salts_per_page
     * so the host can carry both axes in a single uint32 field without
     * touching the OCLParams wire format. params.num_salts_per_page is
     * the new uint64 slot at offset 112 (was reserved64[0]). When
     * num_salts_per_page == 1 (no salt paging) and num_salts == mask_size
     * the math collapses to the pre-B6 layout. */
    uint num_salts_per_page = (uint)params.num_salts_per_page;
    if (num_salts_per_page == 0u) num_salts_per_page = 1u;
    uint mask_size = params.num_salts / num_salts_per_page;
    if (mask_size == 0u) mask_size = 1u;
    mask_active = (mask_size > 1u) ? 1u : 0u;
#ifdef GPU_TEMPLATE_HAS_PRE_SALT
    /* Lane-level salt batching (2026-05-09 experiment): salt axis is
     * replaced by salt_chunk axis of size ceil(num_salts_per_page /
     * SALT_BATCH). Each lane processes SALT_BATCH salts serially after
     * a single template_pre_salt() call, amortising the inner-MD5+hex
     * work across SALT_BATCH outer-MD5 evaluations. */
    uint chunks_per_page = (num_salts_per_page + (uint)SALT_BATCH - 1u)
                         / (uint)SALT_BATCH;
    if (chunks_per_page == 0u) chunks_per_page = 1u;
    uint total = n_words * n_rules * mask_size * chunks_per_page;
#else
    /* gid layout (innermost -> outermost): mask -> word -> rule -> salt.
     * total = n_words * n_rules * mask_size * num_salts_per_page. */
    uint total = n_words * n_rules * mask_size * num_salts_per_page;
#endif
#else
    uint mask_size = params.num_salts;   /* unsalted: num_salts IS mask_size */
    if (mask_size == 0u) mask_size = 1u;
    mask_active = (mask_size > 1u) ? 1u : 0u;
    uint total = n_words * n_rules * mask_size;
#endif

    uint gid = get_global_id(0);
    if (gid >= total) return;

    /* gid -> (mask_idx, word_idx, rule_idx[, salt_local]) with mask
     * innermost so the existing (word, rule) lex-ordering is preserved
     * at mask_size==1. mask innermost also keeps the cursor protocol's
     * lex order (rule_idx, word_idx) monotonic across overflow re-issues. */
    uint mask_idx_local = gid % mask_size;
    uint gid_wr         = gid / mask_size;
    uint word_idx       = gid_wr % n_words;
    /* BF chunk-as-job (2026-05-10 Phase 1.5): kernel emits LOCAL mask_idx
     * (within-chunk, fits uint32 since mspw < 4G) for hit emit; uses
     * ABSOLUTE mask_idx (ulong) for hash compute. Host re-adds at hit-replay.
     * Reverses Tranche 2's "kernel emits absolute" + Tranche 3's "host
     * doesn't re-add" — those interlocked to truncate above 2^32 and the
     * <=4G gate disabled mask decode entirely for >4G keyspaces.
     *
     * For non-BF (mask_start == 0, mask_offset_per_word == 0), abs == local.
     * Cost: small ulong divmod overhead in charset decompose; MD5 compute
     * remains the dominant kernel cost. Per project_bf_chunk_as_job.md Q1.
     *
     * BF Phase 1.8 inner_iter wrap REVERTED (2026-05-10): the runtime-bounded
     * for-loop introduced a 2.19× Pascal regression measured in task #239
     * (raw MD5 BF) and a parallel JOB_MD5SALT (e31) regression. Kernel is
     * back to Phase 1.7's single-pass shape. Host-side machinery
     * (params.inner_iter, adaptive_bf_chunk_size servo, jobg bf_inner_iter)
     * is left as dead-but-harmless; cleanup can happen separately. */
    /* -a: the local axis is dot * C + position, C = the job's mask count
     * (params.mask_base0, 0 when no dot radix was applied).  Dividing by the
     * FULL position product instead (checklist 74) was right only when the
     * job was the whole mask: a chunk of 1/k swept 2^N/k dottings and wrapped
     * its positions over the whole mask. */
    uint dot_base = (uint)params.mask_base0;
    uint dot_idx  = 0u;
    uint mask_pos_local = mask_idx_local;
    if (dot_base != 0u) {
        dot_idx        = mask_idx_local / dot_base;
        mask_pos_local = mask_idx_local - dot_idx * dot_base;
    }
    ulong mask_idx_abs_base = params.mask_start
                       + (ulong)word_idx * (ulong)params.mask_offset_per_word
                       + (ulong)mask_pos_local;
    uint gid_wrr  = gid_wr / n_words;
    uint rule_idx = gid_wrr % n_rules;
#ifdef GPU_TEMPLATE_HAS_SALT
#ifdef GPU_TEMPLATE_HAS_PRE_SALT
    /* Pre-salt path: the salt axis is folded into a salt_chunk axis where
     * each chunk covers SALT_BATCH consecutive salts. The actual salt_local
     * (and salt_idx_global) are computed inside the per-salt loop below. */
    uint salt_chunk = gid_wrr / n_rules;
    uint salt_base  = salt_chunk * (uint)SALT_BATCH;
#else
    /* Salt is the outermost axis. salt_local indexes into the current
     * dispatch's page; salt_idx_global = params.salt_start + salt_local
     * indexes into the host's salt list (gpu_pack_salts → b_salt_data /
     * b_salt_off / b_salt_lens). */
    uint salt_local      = gid_wrr / n_rules;
    uint salt_idx_global = (uint)params.salt_start + salt_local;
#endif
#endif

    /* B3 cursor check (Memo B §2). On a re-issue dispatch following hit
     * buffer overflow, lanes whose (rule, word, mask) lex-precedes the
     * cursor early-return. cursor=0 == identical to pre-B3 behavior.
     * B7.1: cursor compares only on (rule, word); within a (rule, word)
     * pair, mask_idx is processed entirely before advance. The kernel's
     * EMIT macro CAS-min's on lane gid, so on overflow the host sees the
     * lex-first lane gid and re-derives (mask, word, rule) the same way. */
    if (params.input_cursor_start > 0u || params.rule_cursor_start > 0u) {
        if (rule_idx < params.rule_cursor_start) return;
        if (rule_idx == params.rule_cursor_start &&
            word_idx < params.input_cursor_start) return;
    }

    /* Deterministic sub-buffer pointers (B1 wire format). */
    __global volatile uint *hit_count = (__global volatile uint *)(payload + 128);
    __global const uint   *word_offset = (__global const uint *)(payload + 132);
    uint pkt_off = 132u + (n_words * 4u);
    __global const uchar  *words = payload + pkt_off;

    /* B3 overflow channel pointers. See gpu_common.cl §B3 protocol. */
    __global volatile uint *ovr_set =
        (__global volatile uint *)(payload + 100);
    __global volatile uint *ovr_gid =
        (__global volatile uint *)(payload + 104);

    /* Single private buffer.  TPL_BUF_BYTES is RULE_BUF_MAX (2048) for the
     * byte engine and U32_OUT_BYTES (8192) when the UTF-32 walker is in the
     * compile unit, because the UTF-32 arm of u32_run_pair() encodes up to
     * U32_BUF_LIMIT codepoints at 4 bytes each.  Both macros are defined in
     * other sources of the same shared compile unit (gpu_md5_rules.cl,
     * gpu_u32_walker.cl); see the TPL_BUF_BYTES block above the kernel.
     * 16-byte aligned for any vectorized fast paths. */
    __attribute__((aligned(16))) uchar buf[TPL_BUF_BYTES];

    /* Phase 6 BCRYPT (2026-05-08): workgroup-shared __local buffer for the
     * Eksblowfish S-boxes (4 × 256 uint = 4 KB per lane × BCRYPT_WG_SIZE
     * lanes = 32 KB per WG). Declared at kernel-function scope per
     * OpenCL 1.2 §6.5.3 (which forbids __local in non-kernel functions);
     * passed by pointer to template_finalize via the 8-arg signature
     * below (gated on GPU_TEMPLATE_HAS_LOCAL_BUFFER). When the macro is
     * UNDEFINED (every algo other than BCRYPT), the preprocessor strips
     * this block entirely — non-BCRYPT instantiations are byte-identical
     * to pre-Phase 6. Mirrors slab gpu_bcrypt.cl line 511. The §6.5.3
     * spec compliance note: __local declarations after divergent control
     * flow (the gid >= total early return at line 186) is empirically
     * accepted by Pascal NVCC + AMD ROCm + Mali Rusticl per the slab's
     * ship history; Phase 4 4-cell smoke validates each vendor. */
#ifdef GPU_TEMPLATE_HAS_LOCAL_BUFFER
    __local uint sbox_pool[BCRYPT_WG_SIZE * GPU_TEMPLATE_LOCAL_BUFFER_PER_LANE];
#endif

#ifdef GPU_U32_WALKER_PRESENT
    /* ---- UTF-32 path (`-8`) -------------------------------------------
     * word_offset carries the word CLASS in bits 30-31 under `-8`
     * (gpu_u32_tag_word_offsets), so the offset MUST be masked.  The byte
     * kernel md5_rules_phase0 masks NOTHING, and when the tag was first
     * written while that kernel ran every word offset carried bit 30: wild
     * global reads and `md5_rules ovr-state read err=-5`.  That is the
     * reason the legacy kernel is fatal under `-8` in gpu_opencl.c.
     *
     * `buf` is passed as BOTH bytebuf and out.  That aliasing is safe by
     * inspection of u32_run_pair: its byte arm's final `out[i] = bytebuf[i]`
     * copy degenerates to self-assignment, and its UTF-32 arm never touches
     * bytebuf.  One buffer means the mask block, the no-op test and the hash
     * below are the SAME code for both engines -- the alternative, hashing
     * from a separate `cand`, would have forked every line after this one. */
    uint raw  = word_offset[word_idx];
    uint wpos = raw & U32_OFF_MASK;
    uint wcls = raw >> U32_TAG_SHIFT;
    int wlen = (int)words[wpos] | ((int)words[wpos + 1] << 8);
    wpos += 2;   /* 2-byte little-endian length: see gpujob.h */
    if (wlen > RULE_BUF_LIMIT) wlen = RULE_BUF_LIMIT;
    /* -E / -a: the mangled part is the LOCAL PART and the domain is appended
     * unchanged after the mask block.  head_len rides word_offset bits 22-29
     * biased by one, so WOFF_HEAD returns wlen when the entry is untagged and
     * every run that is not -E behaves exactly as before.  Derived AFTER the
     * RULE_BUF_LIMIT clamp, because that clamp can cut below head_len and a
     * head longer than the staged word would read past it.  The domain needs
     * no buffer of its own: it is still in `words` at wpos + hlen, which is
     * where the append after the mask block reads it from. */
    int hlen = WOFF_HEAD(raw, wlen);
    if (hlen > wlen) hlen = wlen;
    int tlen = wlen - hlen;
#ifdef GPU_TEMPLATE_HAS_SEGS
    /* Placeholder entry: [len16][word][key][domain][head16][key16]; head16
     * is the word's length (the local part under -E/-a), key16 the key's,
     * the -E/-a domain the rest.  No head tag in word_offset (8 bits caps it
     * at 254). */
    hlen = (int)words[wpos + wlen] | ((int)words[wpos + wlen + 1] << 8);
    int seg_kl = (int)words[wpos + wlen + 2] | ((int)words[wpos + wlen + 3] << 8);
    tlen = wlen - hlen;
    int seg_dl = tlen - seg_kl;
#endif

    /* rule_offset is TWO halves under `-8`: [rule_idx] is the byte stream,
     * untagged and unchanged; [n_rules + rule_idx] carries the UTF-32 stream
     * offset plus the two capability bits.  See gpu_md5_rules32.cl. */
    uint rpos      = rule_offset[rule_idx];
    uint u32_rpos  = rule_offset[n_rules + rule_idx];

    /* Synthetic no-rule discriminator (preserves feedback_no_rule_pass.md
     * semantics).  Detected on the BYTE stream because the synthetic entry
     * has no UTF-32 form by construction. */
    int is_no_rule = (rule_program[rpos] == 0);
    /* GPU_RULE_CPU_LIMIT: a pair that could outgrow 2000 bytes is the CPU's.
     * See RULE_TO_CPU in gpu_common.cl. */
#ifdef GPU_TEMPLATE_HAS_SEGS
    if (!is_no_rule &&
        SEG_RULE_TO_CPU(rule_program, rule_idx, mask_charsets + SEG_ROW * 256u,
                        hlen, seg_kl, seg_dl)) return;
#else
    if (!is_no_rule && !WORD_ALL_GPU(rule_program, hlen, tlen) &&
        RULE_TO_CPU(rule_program, rule_idx, hlen, tlen)) return;
#endif

    __attribute__((aligned(16))) uint u32buf[U32_BUF_ELEMS];
    __attribute__((aligned(16))) uint u32mem[U32_BUF_ELEMS];

    int engine = 0;
    int new_len = u32_run_pair(words, wpos, hlen, rule_program,
                              rpos, u32_rpos, wcls,
                              buf, u32buf, u32mem,
                              buf, TPL_BUF_BYTES, case_tab, &engine);

    /* Rejection sentinel, a strict-decode failure, or a no-room return: the
     * pair emits nothing, exactly as the CPU bridge does for a negative. */
    if (new_len < 0) return;
#else
    uint raw = word_offset[word_idx];
    uint wpos = WOFF_OFF(raw);
    int wlen = (int)words[wpos] | ((int)words[wpos + 1] << 8);
    wpos += 2;   /* 2-byte little-endian length: see gpujob.h */
    if (wlen > RULE_BUF_LIMIT) wlen = RULE_BUF_LIMIT;
    /* -E / -a: the mangled part is the LOCAL PART and the domain is appended
     * unchanged after the mask block.  head_len rides word_offset bits 22-29
     * biased by one, so WOFF_HEAD returns wlen when the entry is untagged and
     * every run that is not -E behaves exactly as before.  Derived AFTER the
     * RULE_BUF_LIMIT clamp, because that clamp can cut below head_len and a
     * head longer than the staged word would read past it.  The domain needs
     * no buffer of its own: it is still in `words` at wpos + hlen, which is
     * where the append after the mask block reads it from. */
    int hlen = WOFF_HEAD(raw, wlen);
    if (hlen > wlen) hlen = wlen;
    int tlen = wlen - hlen;
#ifdef GPU_TEMPLATE_HAS_SEGS
    /* Placeholder entry: [len16][word][key][domain][head16][key16]; head16
     * is the word's length (the local part under -E/-a), key16 the key's,
     * the -E/-a domain the rest.  No head tag in word_offset (8 bits caps it
     * at 254). */
    hlen = (int)words[wpos + wlen] | ((int)words[wpos + wlen + 1] << 8);
    int seg_kl = (int)words[wpos + wlen + 2] | ((int)words[wpos + wlen + 3] << 8);
    tlen = wlen - hlen;
    int seg_dl = tlen - seg_kl;
#endif
    for (int i = 0; i < hlen; i++) buf[i] = words[wpos + i];

    uint rpos = rule_offset[rule_idx];

    /* Synthetic no-rule discriminator (preserves feedback_no_rule_pass.md
     * semantics; mirrors gpu_md5_rules.cl rev 1.28). The first byte being
     * NUL means k==0 at apply_rule entry == the synthetic ":" pass. */
    int is_no_rule = (rule_program[rpos] == 0);
    /* GPU_RULE_CPU_LIMIT: a pair that could outgrow 2000 bytes is the CPU's.
     * See RULE_TO_CPU in gpu_common.cl. */
#ifdef GPU_TEMPLATE_HAS_SEGS
    if (!is_no_rule &&
        SEG_RULE_TO_CPU(rule_program, rule_idx, mask_charsets + SEG_ROW * 256u,
                        hlen, seg_kl, seg_dl)) return;
#else
    if (!is_no_rule && !WORD_ALL_GPU(rule_program, hlen, tlen) &&
        RULE_TO_CPU(rule_program, rule_idx, hlen, tlen)) return;
#endif
    int new_len = apply_rule(rule_program + rpos, buf, hlen);

    /* Rejection sentinel: apply_rule fired a `_ < > ! / ( )` op. */
    if (new_len < 0) return;
#endif

    /* No-op detection: if at least one op was processed AND the post-
     * rule buffer is bit-identical to the input, the synthetic ":" pass
     * already covered this candidate -- skip hash + probe. Per
     * feedback_no_rule_pass.md: with masks active, BOTH the no-rule pass
     * AND each rule iterate every mask, so the same (word, mask_idx)
     * coordinate is already covered by the synthetic ":" pass at this
     * mask_idx — the skip remains correct. */
    /* -E: hlen, not wlen -- the question is whether the rule changed the part
     * it was GIVEN.  Comparing against the whole word length would make this
     * test false for every tagged word, so the no-op skip would never fire. */
    if (!is_no_rule && new_len == hlen) {
        int changed = 0;
        for (int i = 0; i < hlen; i++) {
            if (buf[i] != words[wpos + i]) { changed = 1; break; }
        }
        if (!changed) return;
    }

    /* -a dot axis (plan sections 5 and 15).  The dot sweep is the OUTERMOST
     * digit of the mask axis: the LOCAL mask index divided by the job's mask
     * count C (params.mask_base0) IS the dot bitmask, and the remainder is the
     * position index the peel below decodes (dot_idx / mask_pos_local, split
     * where the index is derived).
     *
     * SELF-GATING.  When the host has not multiplied a dot radix in, it sends
     * C = 0, dot_idx stays 0 and the loop below inserts nothing -- so a run
     * without -a is bit-identical.
     *
     * Bit x inserts a dot AFTER character x, matching the CPU (mdxfind.c).
     * Inserted IN PLACE, walking backwards: reads come from low indices and
     * writes go to higher ones, so no scratch buffer is needed -- which matters
     * because the byte-mode arm has none to spare.
     *
     * new_len here is the LOCAL PART: the rule has run, the domain is appended
     * only after the mask block, so the dots land inside the local exactly as
     * the -E split requires. */
    {
        /* The dot digit, split off the LOCAL coordinate above (dot_idx);
         * nothing here touches the absolute index, which carries mask_start
         * and so belongs to the POSITION digits.  0 on every run without a
         * dot radix, so the block is inert there. */
        ulong _dot = (ulong)dot_idx;
        if (_dot != 0UL && new_len > 0) {
            /* Bit scan bounded by WOFF_DOT_WIDTH_MAX: new_len reaches 40960 and
             * a 1UL shift past 63 is undefined.  The cap equals the CPU's
             * EMAIL_DOT_WIDTH_MAX, so the device sweeps the same positions the
             * CPU does -- which is the whole content of GPU == CPU here. */
            int _dw = new_len;
            if (_dw > (int)WOFF_DOT_WIDTH_MAX) _dw = (int)WOFF_DOT_WIDTH_MAX;
            int _nd = 0;
            for (int i = 0; i < _dw; i++)
                if (_dot & (1UL << (uint)i)) _nd++;
            if (_nd > 0 && (uint)(new_len + _nd) <= TPL_BUF_LIMIT) {
                int j = new_len + _nd - 1;
                for (int i = new_len - 1; i >= 0; i--) {
                    if (i < _dw && (_dot & (1UL << (uint)i))) buf[j--] = '.';
                    buf[j--] = buf[i];
                }
                new_len += _nd;
            }
        }
    }

#ifdef GPU_TEMPLATE_HAS_SEGS
    /* Placeholder run: the fixed positions' bytes from the mask index, last
     * position fastest (the 32-bit limb peel of the block below), then the
     * segments assembled in place.  Replaces the mask block and the tail. */
    {
        __global const uchar *sp = mask_charsets + SEG_ROW * 256u;
        ulong mask_idx_abs = mask_idx_abs_base;
        uint gb_hi = (uint)(mask_idx_abs >> 32);
        uint gb_lo = (uint)(mask_idx_abs);
        ulong c0 = 0UL, c1 = 0UL;
        for (uint gb_k = 0u; gb_k < (uint)sp[1]; gb_k++) {
            uint row = (uint)sp[1] - 1u - gb_k;
            uint psize = mask_sizes[row];
            if (psize == 0u) psize = 1u;
            uint gb_qhi = gb_hi / psize;
            uint gb_r   = gb_hi % psize;
            uint gb_t1  = (gb_r << 16) | (gb_lo >> 16);
            uint gb_q1  = gb_t1 / psize;
            uint gb_t0;
            uint gb_q0;
            gb_r  = gb_t1 % psize;
            gb_t0 = (gb_r << 16) | (gb_lo & 0xFFFFu);
            gb_q0 = gb_t0 / psize;
            gb_r  = gb_t0 % psize;
            gb_hi = gb_qhi;
            gb_lo = (gb_q1 << 16) | gb_q0;
            ulong b = (ulong)mask_charsets[row * 256u + gb_r];
            if (row < 8u) c0 |= b << (8u * row);
            else          c1 |= b << (8u * (row - 8u));
        }
        int seg_len = seg_assemble(buf, new_len, sp, c0, c1,
                                   words + wpos + hlen, seg_kl, seg_dl);
        if (seg_len < 0) { atomic_inc(seg_ovf); return; }
        new_len = seg_len;
    }
#else
    /* B7.1-B7.5 mask: decompose mask_idx into prepend+append per-position
     * indices and modify buf in-place. Slab convention (matches
     * gpu_kernels.cl md5_mask_batch and gpu_mask_desc layout):
     *
     *   mask_idx = prepend_idx * append_combos + append_idx
     *   append_combos = product(mask_sizes[n_prepend..n_prepend+n_append))
     *
     * Within each section the LAST position (highest index) is innermost
     * / cycles fastest, matching the slab path's per-position decomposition
     * (`for i = n-1; i >= 0; i--` style).
     *
     * mask_charsets is row-major with the slab convention: rows
     * [0..n_prepend) hold prepend charsets, rows [n_prepend..n_prepend+
     * n_append) hold append charsets. Total kernel cap is MASK_POS_CAP=16
     * per section so positions stay below 32 rows.
     *
     * Modification order:
     *   1. (Optional) shift buf right by n_prepend bytes to make room.
     *   2. Write prepend chars into buf[0..n_prepend).
     *   3. Write append chars into buf[new_len..new_len+n_append).
     *   4. new_len += n_prepend + n_append.
     *
     * Backward-compat with B7.1+B7.2 (n_prepend==0): step 1 is a no-op
     * and step 2 is skipped; rows [0..n_append) are append rows — exact
     * same kernel-side behavior as B7.2. mask_charsets[0*256+...] reads
     * the same byte. Byte-exact backward-compatible.
     *
     * Bounds-checked against TPL_BUF_LIMIT for safety. */
    uint npre = params.n_prepend;
    uint napp = params.n_append;
    if (npre > 32u) npre = 32u;
    if (napp > 32u) napp = 32u;

    /* BF Phase 1.8 inner_iter wrap REVERTED (2026-05-10): mask_idx_abs is
     * the base value computed above; no per-iter shift. */
    ulong mask_idx_abs = mask_idx_abs_base;

    if (npre >= 1u || napp >= 1u) {
        /* Single mixed-radix peel of the absolute mask index, no private array.
         *
         * Replaces  append_combos = product(mask_sizes[npre..npre+napp))
         *           prepend_idx   = mask_idx_abs / append_combos
         *           append_idx    = mask_idx_abs % append_combos
         * plus two separate digit peels.  Dividing by every append size in
         * turn divides by their product, so the split is redundant: one peel
         * over the positions -- append section first because it is the
         * LOW-ORDER section, then prepend -- yields the SAME digits.
         *
         * Why: that removes the 64-bit divide by a RUNTIME divisor, and with
         * the 32-bit limb arithmetic below no i64 value feeds the address of
         * the one-byte charset load.  AMD fglrx 1573.4 (Tahiti) cannot select
         * that construct and dies inside clLinkProgram.  The FULL 2^64
         * keyspace is preserved -- this is not a 32-bit cap.
         *
         * Each digit is written the moment it is produced, so there is no
         * digit buffer and no added private-memory footprint for the ~57
         * algorithms that share this file.
         *
         * ORDER: the shift below must precede the append peel -- the append
         * write offsets use the new_len that the shift may have truncated. */

        /* Step A (was Step 1): shift buf right by npre bytes to make room at
         * the front (only when npre > 0).  High to low to avoid clobber. */
        if (npre > 0u) {
            uint shift_dst_end = (uint)new_len + npre;
            if (shift_dst_end > TPL_BUF_LIMIT) {
                if ((uint)new_len + npre > TPL_BUF_LIMIT) {
                    if (new_len > (int)(TPL_BUF_LIMIT - npre))
                        new_len = (int)(TPL_BUF_LIMIT - npre);
                }
            }
            for (int i = new_len - 1; i >= 0; i--) {
                buf[i + (int)npre] = buf[i];
            }
        }

        /* The running index, carried as two 32-bit limbs. */
        uint gb_hi = (uint)(mask_idx_abs >> 32);
        uint gb_lo = (uint)(mask_idx_abs);

        /* Step B: append section -- the low-order digits, peeled first and
         * written immediately. */
        if (napp > 0u) {
            uint append_base = (uint)new_len + npre;
            for (uint gb_k = 0u; gb_k < napp; gb_k++) {
                uint i = napp - 1u - gb_k;
                uint row = npre + i;
                uint dst = append_base + i;
                uint psize = mask_sizes[row];
                if (psize == 0u) psize = 1u;
#ifdef GB_MK_W32
                /* Narrow variant: the host has established that the mask
                 * product fits in 32 bits for this launch, so one 32-bit
                 * div/mod replaces the limb sequence -- and replaces today's
                 * 64-bit div/mod too.  It is NOT valid for wider products;
                 * the differential is expected to diverge above 2^32, which is
                 * what proves the host-side guard is load-bearing. */
                uint gb_r = gb_lo % psize;
                gb_lo /= psize;
#else
                uint gb_qhi = gb_hi / psize;
                uint gb_r   = gb_hi % psize;
                uint gb_t1  = (gb_r << 16) | (gb_lo >> 16);
                uint gb_q1  = gb_t1 / psize;
                uint gb_t0;
                uint gb_q0;
                gb_r  = gb_t1 % psize;
                gb_t0 = (gb_r << 16) | (gb_lo & 0xFFFFu);
                gb_q0 = gb_t0 / psize;
                gb_r  = gb_t0 % psize;
                gb_hi = gb_qhi;
                gb_lo = (gb_q1 << 16) | gb_q0;
#endif
                if (dst < TPL_BUF_LIMIT) {
                    buf[dst] = mask_charsets[row * 256u + gb_r];
                }
            }
        }

        /* Step C: prepend section, written immediately. */
        if (npre > 0u) {
            for (uint gb_k = 0u; gb_k < npre; gb_k++) {
                uint i = npre - 1u - gb_k;
                uint psize = mask_sizes[i];
                if (psize == 0u) psize = 1u;
#ifdef GB_MK_W32
                /* Narrow variant: the host has established that the mask
                 * product fits in 32 bits for this launch, so one 32-bit
                 * div/mod replaces the limb sequence -- and replaces today's
                 * 64-bit div/mod too.  It is NOT valid for wider products;
                 * the differential is expected to diverge above 2^32, which is
                 * what proves the host-side guard is load-bearing. */
                uint gb_r = gb_lo % psize;
                gb_lo /= psize;
#else
                uint gb_qhi = gb_hi / psize;
                uint gb_r   = gb_hi % psize;
                uint gb_t1  = (gb_r << 16) | (gb_lo >> 16);
                uint gb_q1  = gb_t1 / psize;
                uint gb_t0;
                uint gb_q0;
                gb_r  = gb_t1 % psize;
                gb_t0 = (gb_r << 16) | (gb_lo & 0xFFFFu);
                gb_q0 = gb_t0 / psize;
                gb_r  = gb_t0 % psize;
                gb_hi = gb_qhi;
                gb_lo = (gb_q1 << 16) | gb_q0;
#endif
                if (i < TPL_BUF_LIMIT) {
                    buf[i] = mask_charsets[i * 256u + gb_r];
                }
            }
        }

        /* Step D (was Step 4): advance new_len, truncating at TPL_BUF_LIMIT. */
        {
            uint new_total = (uint)new_len + npre + napp;
            if (new_total <= TPL_BUF_LIMIT) {
                new_len = (int)new_total;
            } else {
                new_len = TPL_BUF_LIMIT;
            }
        }
    }

    /* -E / -a: rejoin the domain.  This is the LAST step before the hash, and
     * it has to be: the rule, the no-op test and the mask block have all acted
     * on the local part alone, exactly as the CPU path does between its split
     * and its rejoin at the key-axis seam.
     *
     * The bytes come straight out of `words` -- the packed word still holds the
     * whole address, and only the staging above was narrowed to hlen -- so the
     * domain never needed a params field, a second buffer or a kernel argument.
     *
     * tlen is 0 for every untagged word, which is every run that is not -E, so
     * this is one code path and not two.  Bounds-checked against TPL_BUF_LIMIT
     * like the mask block above: a truncated candidate is wrong, but a write
     * past the buffer is worse, and the host reserves for this in the rule
     * engine's outmax so the clamp is not expected to fire. */
    if (tlen > 0) {
        uint tail_end = (uint)new_len + (uint)tlen;
        if (tail_end <= TPL_BUF_LIMIT) {
            for (int i = 0; i < tlen; i++)
                buf[new_len + i] = words[wpos + hlen + i];
            new_len = (int)tail_end;
        }
    }
#endif /* GPU_TEMPLATE_HAS_SEGS */

    /* --- Algorithm-specific hash via template extension functions. --- */
#ifdef GPU_TEMPLATE_HAS_PRE_SALT
    /* Lane-level salt batching (2026-05-09 experiment): compute the
     * password-only portion of the salted hash ONCE per (word, rule, mask,
     * salt_chunk), then loop over up to SALT_BATCH salts serially. Each
     * iteration reuses pre_state but re-initialises template_state for
     * the per-salt outer-MD5. The algorithm core (gpu_md5salt_core.cl)
     * defines template_pre_salt to populate pre_state from buf and
     * template_finalize_post to consume pre_state + salt and produce the
     * final per-salt digest in st. */
    template_pre_salt_state pre_state;
#ifdef GPU_TEMPLATE_HAS_SHARED_LOCAL
    template_pre_salt(buf, new_len, params.algo_mode, &pre_state, tpl_shared);
#else
    template_pre_salt(buf, new_len, params.algo_mode, &pre_state);
#endif

    for (uint i = 0u; i < (uint)SALT_BATCH; i++) {
        uint salt_local = salt_base + i;
        if (salt_local >= num_salts_per_page) break;
        uint salt_idx_global = (uint)params.salt_start + salt_local;
        uint  s_off = salt_off[salt_idx_global];
        uint  s_len = (uint)salt_lens[salt_idx_global];

        template_state st;
        template_init(&st);
#ifdef GPU_TEMPLATE_HAS_SHARED_LOCAL
        template_finalize_post(&st, &pre_state,
                               buf, new_len,
                               salt_buf + s_off, s_len,
                               params.algo_mode, tpl_shared);
#else
        template_finalize_post(&st, &pre_state,
                               buf, new_len,
                               salt_buf + s_off, s_len,
                               params.algo_mode);
#endif
#else
    template_state st;
    template_init(&st);
#ifdef GPU_TEMPLATE_HAS_SALT
    /* B6 salt-axis: pass salt bytes + length to the core. The core
     * computes its algorithm's salted hash inline (see gpu_md5salt_core.cl
     * for the JOB_MD5SALT double-MD5 chain, gpu_md5saltpass_core.cl for
     * the JOB_MD5SALTPASS prepend, etc.). salt_idx_global is the index
     * into the host's full salt list (b_salt_data / b_salt_off /
     * b_salt_lens uploaded once via gpu_opencl_set_salts). */
    uint  s_off = salt_off[salt_idx_global];
    uint  s_len = (uint)salt_lens[salt_idx_global];
#ifdef GPU_TEMPLATE_HAS_LOCAL_BUFFER
    /* Phase 6 BCRYPT (2026-05-08): 8-arg signature variant — passes the
     * workgroup-shared __local sbox_pool + per-lane lid so the core's
     * template_finalize can claim its 1024-uint partition (lid * 1024).
     * Gated on GPU_TEMPLATE_HAS_LOCAL_BUFFER; only the BCRYPT carrier
     * sets this define. */
    template_finalize(&st, buf, new_len, salt_buf + s_off, s_len,
                      params.algo_mode, sbox_pool, (uint)get_local_id(0));
#elif defined(GPU_TEMPLATE_HAS_SHARED_LOCAL)
    /* Phase 0a DESCRYPT: trailing __local table-block pointer. */
    template_finalize(&st, buf, new_len, salt_buf + s_off, s_len,
                      params.algo_mode, tpl_shared);
#else
    template_finalize(&st, buf, new_len, salt_buf + s_off, s_len, params.algo_mode);
#endif
#else
#ifdef GPU_TEMPLATE_HAS_SHARED_LOCAL
    template_finalize(&st, buf, new_len, tpl_shared);
#else
    template_finalize(&st, buf, new_len);
#endif
#endif
#endif /* GPU_TEMPLATE_HAS_PRE_SALT */

    /* --- Iterated probe (algorithm-agnostic loop; per-iter step is
     *      template_iterate, which is algorithm-specific). --- */
    uint max_iter = params.max_iter;
    if (max_iter < 1) max_iter = 1;
#ifdef HX_NO_ITERATE
    /* A generic-walker core for a type whose CPU code reports round 1
     * only, whatever -i says: compare round 1 and stop. */
    max_iter = 1u;
#endif
    for (uint iter = 1; iter <= max_iter; iter++) {
        uint matched_idx = 0u;
#ifdef HX_X01_SILENT
        /* A generic-walker core for a type that reports nothing at x01
         * (MD5UC, MD5CAP: round 1 is plain MD5's digest, which mdxfind
         * leaves to MD5): compare from round 2 only. */
        if (iter >= 2u)
#endif
        if (template_digest_compare(&st,
                                    compact_fp, compact_idx,
                                    params.compact_mask, params.max_probe,
                                    params.hash_data_count,
                                    hash_data_buf, hash_data_off,
                                    overflow_keys, overflow_hashes,
                                    overflow_offsets, params.overflow_count,
                                    &matched_idx))
        {
            /* B3 dedup+overflow-aware emit (Memo B §2). The macro itself
             * does the hashes_shown atomic_or; on overflow, it rolls back
             * the dedup bit so re-issue lanes can re-emit. Without the
             * rollback, dedup bits stay set across dispatches and silently
             * drop cracks. See gpu_common.cl §B3 protocol.
             *
             * B7.1: pack mask_idx into the rule_idx slot of the hit entry.
             * combined_ridx = rule_idx * mask_size + mask_idx so the host
             * can decode rule_idx = combined / mask_size and mask_idx =
             * combined % mask_size. Hit-stride is unchanged (slot[1] is
             * the second word; was just rule_idx pre-B7). When mask_size
             * == 1 (no mask), combined_ridx == rule_idx and the host
             * decodes a 0 mask_idx — bit-identical to pre-B7 behavior.
             *
             * B6 (2026-05-06): for salted variants the kernel packs
             *   combined_ridx = ((rule_idx * mask_size) + mask_idx)
             *                   * num_salts_per_page + salt_local
             * so host hit-replay can recover (salt_local, mask_idx,
             * rule_idx) via three div/mod steps. The kernel ALSO emits
             * salt_idx_global = params.salt_start + salt_local in slot[1]
             * of the hit entry would require widening EMIT_HIT_N (rejected
             * per §10 Q2 / Decision C.3). Instead the host dispatcher
             * post-processes each page's hits after readback to convert
             * salt_local -> salt_idx_global by adding salt_start. By the
             * time hits reach gpujob_opencl.c hit-replay, slot[1] always
             * encodes ((rule_idx * mask_size) + mask_idx) *
             * num_salts_per_page + SALT_IDX_GLOBAL — i.e., a uniform
             * format across all salt pages. When num_salts_per_page == 1
             * (unsalted dispatch / salt-axis disabled) the layout
             * collapses to the existing rule_idx*mask_size + mask_idx —
             * bit-identical to pre-B6. */
            /* Phase 1.5 (2026-05-10): hit emit uses LOCAL mask_idx (within-
             * chunk; bounded by mask_size which equals bf_num_masks for BF
             * chunks or gpu_mask_total for non-BF). Encoding fits uint32
             * because rule_idx * mask_size * num_salts_per_page < 2^32 in
             * all valid configurations. Host re-adds bf_mask_start +
             * widx*offset at hit-replay to recover the absolute index. */
#ifdef GPU_TEMPLATE_HAS_SALT
            /* Salted path encoding: pack rule, mask-local and salt-local into
             * a single uint per the B6 layout. */
            uint combined_ridx =
                (rule_idx * mask_size + mask_idx_local) * num_salts_per_page +
                salt_local;
#else
            /* Unsalted path (Phase 1.7 form, restored after Phase 1.8 revert):
             * combined_ridx = rule_idx * mask_size + mask_idx_local. The
             * Phase 1.8 inner-iter packing caused a 2.19× Pascal regression
             * (task #239) and a parallel JOB_MD5SALT regression; reverted. */
            uint combined_ridx =
                rule_idx * mask_size + mask_idx_local;
#endif
            uint mask = 1u << (iter & 31);
            template_emit_hit_or_overflow(hits, hit_count, params.max_hits,
                              &st, word_idx, combined_ridx, iter,
                              hashes_shown, matched_idx, mask,
                              ovr_set, ovr_gid, gid);
        }
#ifdef GPU_TEMPLATE_HAS_ALT_DIGEST
        /* SECOND DIGEST VARIANT (2026-09-15).
         *
         * Some CPU algorithms compute more than one digest per candidate and
         * count a match on ANY of them.  JOB_NTLMH is the one that needs it:
         * mdxfind.c:19254-19277 hashes the candidate BOTH through
         * iconv("UTF-16LE//IGNORE","UTF-8") and through a byte zero-extend,
         * and checkhash()es each.  A single-probe kernel can only ever cover
         * one of the two, and the arm it does not cover is not merely slower
         * on the GPU -- it is UNREACHABLE, because the GPU claims the batch
         * and the CPU never redoes the work.  The run then exits 0 saying
         * "None found, sorry!".
         *
         * Only a core that defines GPU_TEMPLATE_HAS_ALT_DIGEST compiles this
         * block; today that is gpu_ntlmh_core.cl alone.  Every other template
         * program's preprocessed text is unchanged -- verified with
         * `cc -E -P` against the 1.20 copy of this file, zero lines differ,
         * the same proof rev 1.20 used for the GPU_U32_WALKER_PRESENT gate.
         * So the kernel cache key, the private-memory footprint and the PTX
         * of the other 56 programs are untouched.
         *
         * The second probe is a full emit, not a fallback, so a hash file
         * holding BOTH variants of the same password recovers both -- the
         * on-device dedup bit is per matched_idx, and the two variants of a
         * non-ASCII candidate are different digests at different indices.
         * The core is expected to make template_digest_compare_alt cheap
         * (return 0 with no memory traffic) when the two variants coincide,
         * which for NTLMH is every all-ASCII candidate.
         *
         * Mutually exclusive with the salt axis: a salted alt-digest carrier
         * would need the three-axis combined_ridx encoding below and has no
         * caller, so refuse it at compile time rather than emit a hit the
         * host would decode against the wrong salt. */
#ifdef GPU_TEMPLATE_HAS_SALT
#error "GPU_TEMPLATE_HAS_ALT_DIGEST is unsalted-only; no salted carrier exists"
#endif
        {
            uint matched_idx_alt = 0u;
            if (template_digest_compare_alt(&st,
                                        compact_fp, compact_idx,
                                        params.compact_mask, params.max_probe,
                                        params.hash_data_count,
                                        hash_data_buf, hash_data_off,
                                        overflow_keys, overflow_hashes,
                                        overflow_offsets, params.overflow_count,
                                        &matched_idx_alt))
            {
                uint combined_ridx_alt = rule_idx * mask_size + mask_idx_local;
                uint mask_alt = 1u << (iter & 31);
                template_emit_hit_alt_or_overflow(hits, hit_count,
                                  params.max_hits,
                                  &st, word_idx, combined_ridx_alt, iter,
                                  hashes_shown, matched_idx_alt, mask_alt,
                                  ovr_set, ovr_gid, gid);
            }
        }
#endif /* GPU_TEMPLATE_HAS_ALT_DIGEST */
        if (iter < max_iter) {
            /* B7.7a (2026-05-07): MD5UC algo_mode threading. Only
             * gpu_md5_core.cl defines GPU_TEMPLATE_ITERATE_HAS_ALGO_MODE
             * (its template_iterate accepts an algo_mode arg to switch
             * lowercase/uppercase hex). All other cores keep the
             * legacy `(st)` signature. Mirrors the existing
             * GPU_TEMPLATE_HAS_SALT pattern at template_finalize. */
#ifdef GPU_TEMPLATE_ITERATE_HAS_ALGO_MODE
            template_iterate(&st, params.algo_mode);
#else
            template_iterate(&st);
#endif
        }
    }
#ifdef GPU_TEMPLATE_HAS_PRE_SALT
    /* Close the SALT_BATCH inner salt loop opened above the iter loop. */
    }
#endif
}

/* template_phase0_test: byte-exact harness twin of template_phase0.
 * Mirrors md5_rules_phase0_test in gpu_md5_rules.cl: same
 * (word, rule) geometry, but emits the digest into digests_out[]
 * unconditionally instead of probing the compact table.
 *
 * Used by gpu_rules_test.c with --engine=template to validate that
 * the template path produces byte-identical digests to the legacy
 * path. Signature mirrors md5_rules_phase0_test exactly so the
 * harness can swap kernel name + recompile sources without touching
 * the dispatch wiring.
 *
 * B6 (2026-05-06): the harness only compiles for unsalted instantiations
 * — salted variants don't have a no-salt template_finalize signature,
 * and the test harness itself doesn't carry salt args. Salted byte-exact
 * validation goes through the real template_phase0 + a dedicated
 * fixture in gpu_rules_test.c (post-ship). */
#ifndef GPU_TEMPLATE_HAS_SALT
__kernel
void template_phase0_test(
    __global const uchar     *words,
    __global const uint      *word_offset,
    __global const uchar     *rule_program,
    __global const uint      *rule_offset,
    __global const OCLParams *params_buf,
    __global uint            *digests_out)
{
    OCLParams params = *params_buf;
    uint n_words = params.num_words;
    uint n_rules = params.num_masks;
    uint total = n_words * n_rules;
    uint gid = get_global_id(0);
    if (gid >= total) return;

    uint word_idx = gid % n_words;
    uint rule_idx = gid / n_words;

    __attribute__((aligned(16))) uchar buf[RULE_BUF_MAX];
    uint wpos = WOFF_OFF(word_offset[word_idx]);
    int wlen = (int)words[wpos] | ((int)words[wpos + 1] << 8);
    wpos += 2;   /* 2-byte little-endian length: see gpujob.h */
    if (wlen > RULE_BUF_LIMIT) wlen = RULE_BUF_LIMIT;
    for (int i = 0; i < wlen; i++) buf[i] = words[wpos + i];

    uint rpos = rule_offset[rule_idx];
    int new_len = apply_rule(rule_program + rpos, buf, wlen);

    /* Rejection sentinel: emit zero digest. Same convention as
     * md5_rules_phase0_test for diff-the-harness compatibility. */
    if (new_len < 0) {
        for (int i = 0; i < HASH_WORDS; i++) digests_out[gid * HASH_WORDS + i] = 0u;
        return;
    }

    template_state st;
    template_init(&st);
    template_finalize(&st, buf, new_len);

    for (int i = 0; i < HASH_WORDS; i++) digests_out[gid * HASH_WORDS + i] = st.h[i];
}
#endif /* !GPU_TEMPLATE_HAS_SALT */

