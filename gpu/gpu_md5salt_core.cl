/* gpu_md5salt_core.cl — MD5SALT (JOB_MD5SALT, hashcat -m 10): MD5(hex32(MD5(pass)) || salt) — DOUBLE-MD5 chain
 * algorithm extension functions for the generic dispatch template
 * (Memo B Phase B6).
 *
 * Generated once by gpu/codegen/codegen.py from specs.py and the template
 * gpu/codegen/templates/md_style_salted.cl.tmpl; MAINTAINED BY HAND since rev
 * 1.7.  The per-word hoist (template_pre_salt, modes 0, 4 and 7), the scalar
 * fast paths and modes 4-7 exist only here, not in the template: regenerating
 * would silently remove them.  Keep metal_md5salt_core.metal in step.
 *
 * CPU reference: mdxfind.c JOB_MD5SALT at lines 21943-21974.
 *
 * SALT_POSITION token in defines_str: APPEND_TO_HEX32. Distinct from
 * other salt shapes — keeps the kernel-cache key disambiguated (Memo B
 * salt-axis §4 R3).
 *
 * Iter loop (HEX_FEEDBACK): for x > 1, mdxfind iter feedback for JOB_MD5SALT is the lowercase hex of the prior 32-char digest re-hashed (mdxfind.c default `prmd5` at line 9706). The default HEX_FEEDBACK template_iterate matches this exactly. We REUSE the unsalted MD5 template_iterate — no per-iter salt re-application (matches CPU JOB_MD5SALT iter convention).
 *
 * Reuses primitives from gpu_common.cl: md5_block, md5_to_hex_lc,
 * probe_compact_idx. The kernel proper lives in gpu_template.cl with
 * GPU_TEMPLATE_HAS_SALT defined; the source order at compile time is:
 *
 *   [ gpu_common_str, gpu_md5_rules_str, gpu_md5salt_core_str, gpu_template_str ]
 *
 * Bytecast invariants:
 *   - apply_rule + buf in/out is identical to gpu_md5_core.cl.
 *   - template_finalize: see body comment.
 *
 * R1 mitigation (AMD ROCm comgr addrspace fragility): the template
 * passes a `__private uchar *buf` and `__global const uchar *salt_buf`.
 * No addrspace-cast ternary pointers; salt fetch is INLINE inside
 * template_finalize (no helper takes `__global const uchar *salt_buf`).
 * Pattern matches the safe single-private-buffer model from
 * gpu_md5_rules.cl r28.
 */

/* Per-algorithm geometry. */
#ifndef HASH_WORDS
#define HASH_WORDS 4
#endif
#ifndef HASH_BLOCK_BYTES
#define HASH_BLOCK_BYTES 64
#endif

typedef struct {
    uint h[HASH_WORDS];
} template_state;

/* template_init: install algorithm IV into state. */
static inline void template_init(template_state *st) {
    st->h[0] = 0x67452301u;
    st->h[1] = 0xEFCDAB89u;
    st->h[2] = 0x98BADCFEu;
    st->h[3] = 0x10325476u;
}

/* template_transform: kept for API completeness — never called on the
 * hot path (template_finalize builds M[16] inline as in gpu_md5_core.cl). */
static inline void template_transform(template_state *st,
                                      const uchar *block)
{
    uint M[16];
    for (int j = 0; j < 16; j++) {
        int b = j * 4;
        M[j] = (uint)block[b]
             | ((uint)block[b + 1] << 8)
             | ((uint)block[b + 2] << 16)
             | ((uint)block[b + 3] << 24);
    }
    md5_block(&st->h[0], &st->h[1], &st->h[2], &st->h[3], M);
}

/* Lane-level salt batching scaffold typedef (2026-05-09 experiment).
 *
 * template_pre_salt_state carries the password-only intermediate that's
 * shared across all SALT_BATCH salts processed by one lane. For algo_mode
 * 0 (e31 MD5SALT, lowercase forward hex32) the carrier holds the
 * lowercase-hex-encoded inner MD5 in M[0..7] (32 bytes). inner_len = 32.
 *
 * Sentinel: inner_len = 0xFFFFFFFFu means "no hoist, fall back to legacy
 * template_finalize per salt." Modes 1-6 currently use the sentinel —
 * they retain full per-salt computation; this experiment focuses on
 * mode 0 only.
 *
 * Layout (Phase 2h-A, 2026-05-18): 52 bytes per lane (8+4+1 uints).
 * Down from 68 bytes (M[16]+1). M[8..15] dropped because those slots
 * are always-zero in pre_salt; template_finalize_post writes them
 * locally from scratch.
 *
 * Phase 2h-A pre-roll: a8/b8/c8/d8 hold the outer MD5 state AFTER 8 FF
 * rounds (rounds 1-8 of the outer chain). These 8 rounds depend ONLY on
 * M[0..7] (the hex32) and are completely salt-independent — so we run
 * them ONCE per (word, rule, mask) here and skip them in
 * template_finalize_post (via md5_block_from8 in gpu_common.cl).
 * Saves 8/64 = 12.5% of outer MD5 work per (word, salt). Mirrors
 * gpu/metal_md5salt_core.metal rev 1.3 Phase 2h-A.
 *
 * The function bodies (template_pre_salt + template_finalize_post) are
 * defined AFTER template_finalize below so the sentinel-fallback path
 * can call template_finalize directly without a forward declaration. */
typedef struct {
    uint M[8];          /* hex32 of inner MD5 (lowercase) */
    uint a8, b8, c8, d8; /* Phase 2h-A: outer MD5 state after FF rounds 1-8 */
    uint inner_len;     /* 32 (mode 0) or TEMPLATE_PRE_SALT_SENTINEL */
} template_pre_salt_state;

#define TEMPLATE_PRE_SALT_SENTINEL 0xFFFFFFFFu

/* template_finalize: three-step double-MD5 chain with runtime variant.
 *
 *   1. Inner MD5: compute MD5(buf[0..len)) into a local digest1 (4 uints).
 *   2. Hex-encode digest1 into M[] using params.algo_mode to select variant:
 *      - 0 (MD5SALT, e31):       lowercase hex, forward order, 32 chars
 *      - 1 (MD5UCSALT, e350):    UPPERCASE hex, forward order, 32 chars
 *      - 2 (MD5revMD5SALT, e541): lowercase hex, REVERSED character order, 32 chars
 *      - 3 (MD5sub8_24SALT, e542): lowercase hex, slice [8:24], 16 chars
 *      - 4 (MD5_MD5SALTMD5PASS, e367): pass-hex (lowercase, 32 chars) at M[8..15]
 *           PLUS pre-computed salt-hex (32 bytes from salt_buf) at M[0..7].
 *           inner_len=64; salt-append loop is overridden to slen=0 (the
 *           salt is part of the 64-byte intermediate, not an outer salt).
 *      - 5 (HMAC_MD5_KSALT, e214): HMAC-MD5 with key=salt, message=password.
 *           Computes HMAC(K, M) = MD5((K^opad) || MD5((K^ipad) || M)).
 *           Branches at TOP of template_finalize and writes result to
 *           st->h[0..3] then returns; bypasses the modes-0-4 double-MD5
 *           code path entirely.
 *      - 6 (HMAC_MD5_KPASS, e792): HMAC-MD5 with key=password, message=salt.
 *           Same HMAC math as mode 5 but key/msg swapped. CPU semantics:
 *           mdxfind.c:29250 (KSALT via mhash_hmac with key=salt) and
 *           mdxfind.c:29423 (KPASS via mhash_hmac with key=pass).
 *           Slab oracle: gpu_md5salt.cl hmac_md5_ksalt_batch (line 33) +
 *           hmac_md5_kpass_batch (line 154).
 *      - 7 (MD5MD5SALT, e347): one extra MD5 over hex32(digest1) first, then
 *           exactly mode 0 (also hoisted by template_pre_salt).
 *   3. Append salt bytes at byte offset inner_len in M[], add 0x80 padding,
 *      set M[14] = (inner_len+slen)*8 length bits, run a fresh-IV md5_block
 *      to produce the outer digest in st->h[0..3].
 *
 * Salt is fetched INLINE from `__global const uchar *salt_buf` (no helper).
 * For slen > (56 - inner_len) we extend into a second outer block.
 *
 * SHARED-KERNEL NOTE (B6.6, 2026-05-06): JOB_MD5SALT, JOB_MD5UCSALT,
 * JOB_MD5revMD5SALT, JOB_MD5sub8_24SALT all dispatch to the SAME GPU kernel
 * via GPU_TEMPLATE_MD5SALT (=33). Host sets params.algo_mode based on op.
 * No new GPU_TEMPLATE_* enum values; no new specs.py entries; the kernel
 * variant logic is local to this fragment. CPU reference: mdxfind.c:22055-
 * 22072 (the same 4-way switch on job->op around prmd5/prmd5UC/prmd5REV).
 *
 * SHARED-KERNEL NOTE (B6.8, 2026-05-06): JOB_MD5_MD5SALTMD5PASS (e367) joins
 * the SAME GPU kernel via algo_mode=4. Host packs the pre-computed salt-hex
 * (saltsnap[si].hashsalt, 32 chars) into salt_buf instead of raw salt bytes
 * (gpujob_opencl.c gpu_pack_salts already does this when use_hashsalt=1 for
 * JOB_MD5_MD5SALTMD5PASS). CPU reference: mdxfind.c:17027-17075 — outer
 * MD5 over (salt_hex_32 || pass_hex_32) = 64-byte intermediate.
 *
 * SHARED-KERNEL NOTE (Family A, 2026-05-07): JOB_HMAC_MD5 (e214) and
 * JOB_HMAC_MD5_KPASS (e792) join the SAME GPU kernel via algo_mode 5/6.
 * The HMAC body is at the TOP of template_finalize and returns early to
 * bypass the double-MD5 chain entirely (HMAC has no double-hash structure
 * like e31/e367). Slab kernels hmac_md5_ksalt_batch + hmac_md5_kpass_batch
 * are LEFT IN PLACE this commit as the probe_max_dispatch capacity-probe
 * anchor (gpu_opencl.c:1672); they become structurally unreachable for
 * these ops post-category-move (GPU_CAT_SALTPASS -> GPU_CAT_MASK) but the
 * slab dispatcher's gpu_op_category gate prevents any actual entry.
 *
 * Note: params.algo_mode is read DURING template_finalize. Variants other
 * than mode==0 (the legacy default) require GPU_TEMPLATE_HAS_SALT to be
 * defined in defines_str AND the kernel to be a salted variant — modes 1-6
 * are only meaningful for the MD5SALT-family + HMAC-MD5 JOB_*. Other
 * algorithms can reuse the algo_mode slot for their own per-variant flags. */

/* Pack `n` salt bytes from __global source into __private M[] starting at
 * uint offset write_off. Replaces a byte-by-byte mbytes[] loop (each byte-
 * store on Pascal becomes a load-modify-store of the containing uint, ~4×
 * cycle cost) with ceil(n/4) clean uint stores. write_off MUST be aligned
 * (caller passes inner_len/4 where inner_len ∈ {16,32,64}). M[write_off..]
 * must be zero on entry above the written range (caller guarantees via the
 * 8..15 zero loop at the top of the body or the line-624 pre-zero).
 *
 * use_eom=1 folds the MD5 0x80 end-of-message marker into the tail uint
 * (single-block IF-branch case where mbytes[total_len] = 0x80 used to be
 * a separate byte store). use_eom=0 just packs salt bytes (else-branch
 * first-chunk case where 0x80 lives in the second block).
 *
 * 2026-05-09 micro-opt: replaces n+1 byte-RMW stores with ceil(n/4)+(use_eom?1:0)
 * uint stores. Per-call savings 3-4× when n>=4; same count for n<=3. */
static inline void salt_pack_uint(uint *M, uint write_off,
                                  __global const uchar *s, uint n,
                                  uint use_eom)
{
    uint i = 0;
    for (; i + 4u <= n; i += 4u) {
        M[write_off + (i >> 2)] =
              (uint)s[i]
            | ((uint)s[i + 1] << 8)
            | ((uint)s[i + 2] << 16)
            | ((uint)s[i + 3] << 24);
    }
    if (use_eom || i < n) {
        uint tail_word = write_off + (i >> 2);
        uint tail = 0u;
        for (; i < n; i++) {
            tail |= (uint)s[i] << ((i & 3) * 8);
        }
        if (use_eom) {
            tail |= 0x80u << ((n & 3) * 8);
        }
        M[tail_word] = tail;
    }
}

static inline void template_finalize(template_state *st,
                                     const uchar *data, int len,
                                     __global const uchar *salt_buf,
                                     uint slen,
                                     uint algo_mode)
{
    uint M[16];
    int pos = 0;
    uint h0 = 0x67452301u, h1 = 0xEFCDAB89u,
         h2 = 0x98BADCFEu, h3 = 0x10325476u;

    /* Family A (Family A, 2026-05-07): HMAC-MD5 branch. Modes 5 (KSALT) and
     * 6 (KPASS) compute HMAC-MD5 and return early — no double-MD5 chain
     * applies. Mirrors gpu_md5salt.cl hmac_md5_ksalt_batch / hmac_md5_kpass_-
     * batch (slab oracle).
     *
     *   Mode 5 (HMAC_MD5_KSALT, e214): key = salt_buf[0..slen),
     *                                  msg = data[0..len).
     *   Mode 6 (HMAC_MD5_KPASS, e792): key = data[0..len),
     *                                  msg = salt_buf[0..slen).
     *
     * HMAC(K, M) = MD5((K^opad) || MD5((K^ipad) || M)). Block size = 64
     * bytes; ipad = 0x36, opad = 0x5c. MD5 is little-endian — no bswap
     * needed for key/ipad/opad blocks. */
    if (algo_mode == 5u || algo_mode == 6u) {   /* HMAC only; 7 = e347 */
        /* Resolve key and message per mode, then build a 64-byte key_block
         * (uint LE words) for the ipad/opad XOR. The earlier draft used
         * uchar-pointer cast `(uchar *)key_block` to write key bytes; on
         * NVIDIA this produced a positional bug where only word_idx == 0
         * computed the correct HMAC. Switching to canonical M[i>>2] |= v
         * << ((i & 3) * 8) byte-pack pattern (same as mode 0's inner-MD5
         * streaming loop) avoids the cross-addrspace alignment risk and
         * matches mode 0's known-correct semantics on all GPUs. */
        uint key_block[16];
        for (int i = 0; i < 16; i++) key_block[i] = 0;

        int klen;
        int mlen;
        /* Step 1: KSALT (mode 5) keys with the salt and hashes the password;
         * KPASS (mode 6) keys with the password and hashes the salt. A key
         * longer than the 64-byte block is replaced by H(key) (RFC 2104).
         * Both the key hash and the message (Step 2) stream any number of
         * blocks, so no key or candidate length is capped on the device. */
        klen = (algo_mode == 5u) ? (int)slen : len;
        mlen = (algo_mode == 5u) ? len : (int)slen;
        if (klen > 64) {
            uint kx = 0x67452301u, ky = 0xEFCDAB89u,
                 kz = 0x98BADCFEu, kw = 0x10325476u;
            uint kM[16];
            int nb = (klen + 72) >> 6;
            for (int b = 0; b < nb; b++) {
                for (int i = 0; i < 16; i++) kM[i] = 0u;
                for (int j = 0; j < 64; j++) {
                    int i = (b << 6) + j;
                    uint v = (i < klen) ? (uint)((algo_mode == 5u) ? salt_buf[i] : data[i])
                                 : ((i == klen) ? (uint)0x80u : 0u);
                    kM[j >> 2] |= v << ((j & 3) * 8);
                }
                if (b == nb - 1) { kM[14] = (uint)(klen) * 8u; kM[15] = 0u; }
                md5_block(&kx, &ky, &kz, &kw, kM);
            }
            key_block[0] = kx; key_block[1] = ky;
            key_block[2] = kz; key_block[3] = kw;
            klen = 16;
        } else {
            for (int i = 0; i < klen; i++) {
                uint v = (uint)((algo_mode == 5u) ? salt_buf[i] : data[i]);
                key_block[i >> 2] |= v << ((i & 3) * 8);
            }
        }

        /* Step 2: inner = MD5((key ^ ipad) || message). The ipad block
         * uses key_block (uint LE words) XOR 0x36363636u directly — uniform
         * uint arithmetic, no byte-cast aliasing. The message block reads
         * bytes from `data` (mode 5) or `salt_buf` (mode 6) and packs them
         * into M[i>>2] |= v << ((i & 3) * 8) — same canonical LE byte-pack
         * pattern as mode 0's inner-MD5 streaming loop above (which is
         * known byte-exact correct on all GPUs). The earlier uchar-pointer
         * cast version produced positional bugs on NVIDIA where only
         * word_idx == 0 hashed correctly; uniform uint accumulation avoids
         * the cross-addrspace alignment risk. */
        uint hm[16];
        for (int i = 0; i < 16; i++)
            hm[i] = key_block[i] ^ 0x36363636u;
        uint ihx = 0x67452301u, ihy = 0xEFCDAB89u,
             ihz = 0x98BADCFEu, ihw = 0x10325476u;
        md5_block(&ihx, &ihy, &ihz, &ihw, hm);

        /* Continue with the message, any length: bytes, 0x80, and the
         * bit length of (64 + mlen) in the last block. */
        {
            int nb = (mlen + 72) >> 6;
            for (int b = 0; b < nb; b++) {
                for (int i = 0; i < 16; i++) hm[i] = 0u;
                for (int j = 0; j < 64; j++) {
                    int i = (b << 6) + j;
                    uint v = (i < mlen) ? (uint)((algo_mode == 5u) ? data[i] : salt_buf[i])
                                 : ((i == mlen) ? (uint)0x80u : 0u);
                    hm[j >> 2] |= v << ((j & 3) * 8);
                }
                if (b == nb - 1) { hm[14] = (uint)(64 + mlen) * 8u; hm[15] = 0u; }
                md5_block(&ihx, &ihy, &ihz, &ihw, hm);
            }
        }

        /* Step 3: outer = MD5((key ^ opad) || inner_hash). The inner_hash
         * is 16 bytes (4 uints) at hm[0..3] semantics; we use a fresh hop[]
         * to avoid byte-cast aliasing (same rationale as Step 2). */
        uint hop[16];
        for (int i = 0; i < 16; i++)
            hop[i] = key_block[i] ^ 0x5c5c5c5cu;
        uint ohx = 0x67452301u, ohy = 0xEFCDAB89u,
             ohz = 0x98BADCFEu, ohw = 0x10325476u;
        md5_block(&ohx, &ohy, &ohz, &ohw, hop);

        for (int i = 0; i < 16; i++) hop[i] = 0;
        hop[0] = ihx; hop[1] = ihy; hop[2] = ihz; hop[3] = ihw;
        hop[4] = 0x80u;          /* 0x80 at byte 16 = LE byte 0 of word 4 */
        hop[14] = (64u + 16u) * 8u; /* 640 bits */
        md5_block(&ohx, &ohy, &ohz, &ohw, hop);

        st->h[0] = ohx;
        st->h[1] = ohy;
        st->h[2] = ohz;
        st->h[3] = ohw;
        return;
    }

    while (len - pos >= HASH_BLOCK_BYTES) {
        for (int j = 0; j < 16; j++) {
            int b = pos + j * 4;
            M[j] = (uint)data[b]
                 | ((uint)data[b + 1] << 8)
                 | ((uint)data[b + 2] << 16)
                 | ((uint)data[b + 3] << 24);
        }
        md5_block(&h0, &h1, &h2, &h3, M);
        pos += HASH_BLOCK_BYTES;
    }

    int rem = len - pos;
    for (int j = 0; j < 16; j++) M[j] = 0;
    for (int i = 0; i < rem; i++) {
        uint v = (uint)data[pos + i];
        M[i >> 2] |= v << ((i & 3) * 8);
    }
    M[rem >> 2] |= (uint)0x80 << ((rem & 3) * 8);

    if (rem < 56) {
        M[14] = (uint)(len * 8);
        M[15] = 0;
        md5_block(&h0, &h1, &h2, &h3, M);
    } else {
        md5_block(&h0, &h1, &h2, &h3, M);
        for (int j = 0; j < 16; j++) M[j] = 0;
        M[14] = (uint)(len * 8);
        M[15] = 0;
        md5_block(&h0, &h1, &h2, &h3, M);
    }

    /* Mode 7 (e347 MD5MD5SALT): one more MD5, over hex32 of the first,
     * so the rest is mode 0 on md5(hex32(md5(pass))).  CPU: JOB_MD5MD5SALT
     * hashes and hex-encodes once, then falls into MD5SALTstart. */
    if (algo_mode == 7u) {
        md5_to_hex_lc(h0, h1, h2, h3, M);
        M[8] = 0x80u;
        for (int j = 9; j < 14; j++) M[j] = 0u;
        M[14] = 32u * 8u;
        M[15] = 0u;
        h0 = 0x67452301u; h1 = 0xEFCDAB89u;
        h2 = 0x98BADCFEu; h3 = 0x10325476u;
        md5_block(&h0, &h1, &h2, &h3, M);
    }

    /* Step 2: hex-encode digest1 into M[] per params.algo_mode. Reuses the
     * canonical md5_to_hex_{lc,uc} helpers from gpu_common.cl —
     * those are byte-exact-validated by the existing e31 path. Modes 2/3
     * post-process the bytes after the canonical encode, so they inherit
     * the same byte-order convention.
     * Result length (`inner_len`) is 32 chars for modes 0/1/2; 16 chars
     * for mode 3; 64 chars for mode 4 (the full 64-byte intermediate is
     * built here from salt-hex + pass-hex).
     * Note: M[0..7] is unconditionally overwritten by every mode body
     * (modes 0/1/2/3 via md5_to_hex_*; mode 4 via the byte-wise salt copy
     * `mb[0..31] = salt_buf[0..31]`). Only M[8..15] needs zeroing for the
     * downstream salt-append + 0x80 + padding path. Saves 8 stores per
     * call vs the prior `for (j = 0; j < 16)` loop. */
    for (int j = 8; j < 16; j++) M[j] = 0;
    uint inner_len;
    if (algo_mode == 1u) {
        /* e350 MD5UCSALT: uppercase hex, forward order. */
        md5_to_hex_uc(h0, h1, h2, h3, M);
        inner_len = 32u;
    } else if (algo_mode == 2u) {
        /* e541 MD5revMD5SALT: lowercase hex, REVERSED character order across the
         * full 32-char string. CPU prmd5REV at mdxfind.c:4160-4170 reverses
         * the entire 32-char output relative to forward prmd5. Strategy:
         * canonical encode then bytewise reverse M[0..31]. */
        md5_to_hex_lc(h0, h1, h2, h3, M);
        uchar *mb = (uchar *)M;
        for (int i = 0; i < 16; i++) {
            uchar t = mb[i];
            mb[i] = mb[31 - i];
            mb[31 - i] = t;
        }
        inner_len = 32u;
    } else if (algo_mode == 3u) {
        /* e542 MD5sub8_24SALT: lowercase hex, slice [8:24] = middle 16 chars.
         * CPU at mdxfind.c:22055-22059: prmd5(...,32) then memcpy(mdbuf, mdbuf+8, 16).
         * Strategy: canonical encode → copy bytes [8:24] down to [0:16] →
         * zero bytes [16:32] (the post-encode tail) so the subsequent salt
         * append + 0x80 marker land in clean memory. Without the zero-fill,
         * mb[16..31] retains original hex chars 16..31 from the canonical
         * encode and contaminates the outer MD5 input past the salt+0x80. */
        md5_to_hex_lc(h0, h1, h2, h3, M);
        uchar *mb = (uchar *)M;
        for (int i = 0; i < 16; i++) mb[i] = mb[8 + i];
        M[4] = 0u; M[5] = 0u; M[6] = 0u; M[7] = 0u;
        inner_len = 16u;
    } else if (algo_mode == 4u) {
        /* e367 MD5_MD5SALTMD5PASS: outer MD5 over the 64-byte intermediate
         * (hex32(MD5(salt)) || hex32(MD5(pass))). The CPU path at
         * mdxfind.c:17027-17075 builds linebuf[0..63] with salt-hex at
         * [0..31] and pass-hex at [32..63], then mymd5(linebuf, 64).
         *
         * Strategy:
         *   1. Pass-hex: lowercase canonical encode of digest1 into M[8..15]
         *      (bytes [32..63] of the message buffer).
         *   2. Salt-hex: pre-computed by host as saltsnap[si].hashsalt and
         *      packed into salt_buf by gpujob_opencl.c gpu_pack_salts when
         *      use_hashsalt=1 (already wired for JOB_MD5_MD5SALTMD5PASS).
         *      Copy the 32 bytes from salt_buf[0..31] into M[0..7]
         *      (bytes [0..31] of the message buffer).
         *   3. inner_len = 64; the host packed salt slot has the hashsalt
         *      at offset 0 (slen field will be set to 32 by gpu_pack_salts
         *      because hashlen=32), but the salt has ALREADY been consumed
         *      into M[0..7] above — the step-3 outer block must NOT append
         *      the salt a second time. We override slen=0 below; this
         *      forces total_len=64 (>= 56) into the else branch, where
         *      first_chunk=64-64=0 and the salt-append loop is a no-op. */
        md5_to_hex_lc(h0, h1, h2, h3, &M[8]);
        uchar *mb = (uchar *)M;
        for (int i = 0; i < 32; i++) mb[i] = salt_buf[i];
        inner_len = 64u;
    } else {
        /* mode 0 (default): e31 MD5SALT, lowercase hex, forward order. */
        md5_to_hex_lc(h0, h1, h2, h3, M);
        inner_len = 32u;
    }

    /* Step 3: outer MD5 over (hex_inner || salt). */
    /* B6.8 (2026-05-06): mode 4 (e367) consumed the salt-hex into M[0..7]
     * during step 2 — the message buffer is the COMPLETE 64-byte input,
     * no outer salt append. Override slen=0 to short-circuit the
     * salt-append loop in the else branch below: total_len=64+0=64
     * (>=56) routes to the else branch; first_chunk = 64-64 = 0; both
     * salt-append loops become no-ops; the first md5_block hashes M[]
     * exactly as packed; the second block writes 0x80 at M[0] + length
     * 512 bits at M[14]. Modes 0/1/2/3 are unaffected (slen unchanged). */
    if (algo_mode == 4u) slen = 0u;
    uint total_len = inner_len + slen;
    if (total_len < 56u) {
        /* Salt + 0x80 packed via salt_pack_uint. */
        salt_pack_uint(M, inner_len >> 2, salt_buf, slen, /*use_eom=*/1u);
        M[14] = total_len * 8u;
        M[15] = 0u;
        st->h[0] = 0x67452301u;
        st->h[1] = 0xEFCDAB89u;
        st->h[2] = 0x98BADCFEu;
        st->h[3] = 0x10325476u;
        md5_block(&st->h[0], &st->h[1], &st->h[2], &st->h[3], M);
    } else {
        uint first_chunk = 64u - inner_len;
        if (first_chunk > slen) first_chunk = slen;
        /* Salt-only pack for the first md5_block; 0x80 lives in the second
         * block (added via OR-update at rem_salt path below) UNLESS the
         * salt fully fits in the first block AND total_len < 64. See
         * eom_in_first comment below for the salt-length-30 padding-bug
         * fix (2026-06-03). */
        salt_pack_uint(M, inner_len >> 2, salt_buf, first_chunk, /*use_eom=*/0u);
        /* MD5 padding correctness (2026-06-03 fix): when the salt fully
         * fits in the first block (first_chunk == slen) AND the total
         * message length is in [56..63], the 0x80 end-of-message marker
         * MUST go into byte `total_len` of BLOCK 1, not into byte 0 of
         * BLOCK 2. The original logic skipped block-1 EOM unconditionally
         * and only wrote 0x80 at M[0] of block 2 — that produces a wrong
         * digest for any total_len in [56..63] (i.e. slen ∈ [24..31] for
         * inner_len=32 mode-0 e31 MD5SALT, which is precisely the range
         * the user-reported bug fixture (30-char salts) lands in). For
         * total_len == 64 the original logic was correct (0x80 belongs
         * at M[0] of block 2). For total_len > 64 rem_salt > 0 carries
         * salt bytes into block 2 ahead of the 0x80, also unaffected.
         * We compute eom_in_first once, write 0x80 into block 1 when
         * appropriate, and OR-in 0x80 in block 2 only when eom_in_first
         * is false. */
        uint rem_salt = slen - first_chunk;
        uint eom_in_first = (rem_salt == 0u && total_len < 64u) ? 1u : 0u;
        if (eom_in_first) {
            uint eom_pos = inner_len + first_chunk;  /* total_len, in [56..63] */
            M[eom_pos >> 2] |= ((uint)0x80u) << ((eom_pos & 3) * 8);
        }
        st->h[0] = 0x67452301u;
        st->h[1] = 0xEFCDAB89u;
        st->h[2] = 0x98BADCFEu;
        st->h[3] = 0x10325476u;
        md5_block(&st->h[0], &st->h[1], &st->h[2], &st->h[3], M);

        for (int j = 0; j < 16; j++) M[j] = 0;
        for (uint i = 0; i < rem_salt; i++) {
            uchar c = salt_buf[first_chunk + i];
            M[i >> 2] |= ((uint)c) << ((i & 3) * 8);
        }
        if (!eom_in_first) {
            M[rem_salt >> 2] |= ((uint)0x80u) << ((rem_salt & 3) * 8);
        }
        if (rem_salt < 56u) {
            M[14] = total_len * 8u;
            M[15] = 0u;
            md5_block(&st->h[0], &st->h[1], &st->h[2], &st->h[3], M);
        } else {
            md5_block(&st->h[0], &st->h[1], &st->h[2], &st->h[3], M);
            for (int j = 0; j < 16; j++) M[j] = 0;
            M[14] = total_len * 8u;
            M[15] = 0u;
            md5_block(&st->h[0], &st->h[1], &st->h[2], &st->h[3], M);
        }
    }
}

/* template_pre_salt: compute the password-only portion ONCE per
 * (word, rule, mask, salt_chunk). For algo_mode 0 (e31) this is the
 * lowercase 32-char hex encoding of MD5(password). All other modes set
 * the sentinel for fallback handling in template_finalize_post.
 *
 * 2026-05-09 lane-batch experiment: only mode 0 is hoisted; modes 1-6
 * remain on the legacy template_finalize per-salt computation. */
static inline void template_pre_salt(const uchar *data, int len,
                                     uint algo_mode,
                                     template_pre_salt_state *pre)
{
    if (algo_mode != 0u && algo_mode != 7u && algo_mode != 4u) {
        pre->inner_len = TEMPLATE_PRE_SALT_SENTINEL;
        return;
    }

    /* Mode 0 path: streaming MD5 of `data` followed by lowercase hex32
     * encoding into pre->M[0..7]. Mirrors the inner-MD5+hex steps of
     * the legacy template_finalize mode-0 branch (lines 378-479 in this
     * core). */
    uint Mi[16];
    int pos = 0;
    uint h0 = 0x67452301u, h1 = 0xEFCDAB89u,
         h2 = 0x98BADCFEu, h3 = 0x10325476u;

    while (len - pos >= HASH_BLOCK_BYTES) {
        for (int j = 0; j < 16; j++) {
            int b = pos + j * 4;
            Mi[j] = (uint)data[b]
                  | ((uint)data[b + 1] << 8)
                  | ((uint)data[b + 2] << 16)
                  | ((uint)data[b + 3] << 24);
        }
        md5_block(&h0, &h1, &h2, &h3, Mi);
        pos += HASH_BLOCK_BYTES;
    }

    int rem = len - pos;
    for (int j = 0; j < 16; j++) Mi[j] = 0;
    for (int i = 0; i < rem; i++) {
        uint v = (uint)data[pos + i];
        Mi[i >> 2] |= v << ((i & 3) * 8);
    }
    Mi[rem >> 2] |= (uint)0x80 << ((rem & 3) * 8);

    if (rem < 56) {
        Mi[14] = (uint)(len * 8);
        Mi[15] = 0;
        md5_block(&h0, &h1, &h2, &h3, Mi);
    } else {
        md5_block(&h0, &h1, &h2, &h3, Mi);
        for (int j = 0; j < 16; j++) Mi[j] = 0;
        Mi[14] = (uint)(len * 8);
        Mi[15] = 0;
        md5_block(&h0, &h1, &h2, &h3, Mi);
    }

    /* Hex-encode digest1 into pre->M[0..7] (Phase 2h-A: M[8..15] dropped
     * from the carrier; template_finalize_post writes them from scratch). */
    if (algo_mode == 7u) {   /* e347: md5(hex32(md5(pass))), see template_finalize */
        md5_to_hex_lc(h0, h1, h2, h3, Mi);
        Mi[8] = 0x80u;
        for (int j = 9; j < 14; j++) Mi[j] = 0u;
        Mi[14] = 32u * 8u;
        Mi[15] = 0u;
        h0 = 0x67452301u; h1 = 0xEFCDAB89u;
        h2 = 0x98BADCFEu; h3 = 0x10325476u;
        md5_block(&h0, &h1, &h2, &h3, Mi);
    }
    md5_to_hex_lc(h0, h1, h2, h3, pre->M);
    if (algo_mode == 4u) {  /* e367: pass-hex is the SECOND half of the outer
                              * block; its first 8 words are the salt, so there
                              * is no salt-independent pre-roll. */
        pre->inner_len = 64u;
        return;
    }

    /* Phase 2h-A pre-roll: run outer MD5's first 8 FF rounds (rounds
     * 1-8). These ONLY depend on M[0..7] (the hex32) — salt-independent
     * — so amortise once per (word, rule, mask) instead of per-salt.
     * Saves 8/64 = 12.5% of outer MD5 work in template_finalize_post.
     * Mirrors gpu/metal_md5salt_core.metal rev 1.3 pre-roll. */
    {
        uint a = 0x67452301u, b = 0xEFCDAB89u,
             c = 0x98BADCFEu, d = 0x10325476u;
        FF(a,b,c,d,pre->M[0],(uint)7,0xd76aa478u);
        FF(d,a,b,c,pre->M[1],(uint)12,0xe8c7b756u);
        FF(c,d,a,b,pre->M[2],(uint)17,0x242070dbu);
        FF(b,c,d,a,pre->M[3],(uint)22,0xc1bdceeeu);
        FF(a,b,c,d,pre->M[4],(uint)7,0xf57c0fafu);
        FF(d,a,b,c,pre->M[5],(uint)12,0x4787c62au);
        FF(c,d,a,b,pre->M[6],(uint)17,0xa8304613u);
        FF(b,c,d,a,pre->M[7],(uint)22,0xfd469501u);
        pre->a8 = a;
        pre->b8 = b;
        pre->c8 = c;
        pre->d8 = d;
    }
    pre->inner_len = 32u;
}

/* template_finalize_post: runs ONCE per salt under the lane-batch
 * experiment. For algo_mode 0 (the only hoisted mode) it consumes
 * pre->M (the 32-char hex of MD5(password)) and computes the outer
 * MD5(hex32 || salt). For sentinel pre_state (any algo_mode != 0) it
 * dispatches to the legacy template_finalize, which handles the full
 * inner+outer per-salt computation. */
static inline void template_finalize_post(template_state *st,
                                          const template_pre_salt_state *pre,
                                          const uchar *data, int len,
                                          __global const uchar *salt_buf,
                                          uint slen,
                                          uint algo_mode)
{
    if (pre->inner_len == TEMPLATE_PRE_SALT_SENTINEL) {
        /* Fallback: legacy template_finalize handles modes 1-6 + the full
         * inner computation. Pass through buf+len unchanged. */
        template_finalize(st, data, len, salt_buf, slen, algo_mode);
        return;
    }

    if (pre->inner_len == 64u) {
        /* e367 MD5_MD5SALTMD5PASS (algo_mode 4), hoisted 2026-12-01.
         * Outer MD5 over hex32(MD5(salt)) || hex32(MD5(pass)): 64 bytes, so two
         * blocks.  pre->M[0..7] is the pass-hex, computed ONCE per word by
         * template_pre_salt; salt_buf[0..31] is the salt-hex the host packs
         * (use_hashsalt).  Block 1 = salt-hex in words 0-7, pass-hex in 8-15;
         * block 2 = constant padding.  Before this the sentinel path re-ran
         * MD5(pass) for every salt: 3 compressions per pair instead of 2.
         * Rounds 1-8 read only words 0-7, the salt, so they run here and the
         * rest of block 1 goes through md5_block_from8_s with all 16 words as
         * scalars -- no private M[16], whose address would force it into
         * local memory (see the small-salt path below). */
#define E367_SW(i) ((uint)salt_buf[4*(i)] | ((uint)salt_buf[4*(i)+1] << 8) | \
                    ((uint)salt_buf[4*(i)+2] << 16) | ((uint)salt_buf[4*(i)+3] << 24))
        uint s0 = E367_SW(0), s1 = E367_SW(1), s2 = E367_SW(2), s3 = E367_SW(3);
        uint s4 = E367_SW(4), s5 = E367_SW(5), s6 = E367_SW(6), s7 = E367_SW(7);
#undef E367_SW
        uint a = 0x67452301u, b = 0xEFCDAB89u, c = 0x98BADCFEu, d = 0x10325476u;
        FF(a,b,c,d,s0,(uint)7,0xd76aa478u);  FF(d,a,b,c,s1,(uint)12,0xe8c7b756u);
        FF(c,d,a,b,s2,(uint)17,0x242070dbu); FF(b,c,d,a,s3,(uint)22,0xc1bdceeeu);
        FF(a,b,c,d,s4,(uint)7,0xf57c0fafu);  FF(d,a,b,c,s5,(uint)12,0x4787c62au);
        FF(c,d,a,b,s6,(uint)17,0xa8304613u); FF(b,c,d,a,s7,(uint)22,0xfd469501u);
        st->h[0] = 0x67452301u; st->h[1] = 0xEFCDAB89u;
        st->h[2] = 0x98BADCFEu; st->h[3] = 0x10325476u;
        md5_block_from8_s(&st->h[0], &st->h[1], &st->h[2], &st->h[3], a, b, c, d,
                          s0, s1, s2, s3, s4, s5, s6, s7,
                          pre->M[0], pre->M[1], pre->M[2], pre->M[3],
                          pre->M[4], pre->M[5], pre->M[6], pre->M[7]);
        md5_block_pad64(&st->h[0], &st->h[1], &st->h[2], &st->h[3]);
        return;
    }

    /* Mode 0 hoisted path: pre->M[0..7] holds the 32-char lowercase hex
     * of the inner MD5; pre->{a8,b8,c8,d8} hold outer MD5 state after
     * FF rounds 1-8 (Phase 2h-A pre-roll). Compute outer MD5(hex32 || salt)
     * into st->h, skipping rounds 1-8 via md5_block_from8.
     *
     * Phase 2h-B: M[8..15] written from scratch with explicit literal
     * zeros so the OpenCL compiler sees compile-time-known zeros at
     * M[9..13],M[15] when md5_block_from8 is inlined (it's noinline by
     * default for Pascal register safety — see gpu_common.cl — so 2h-B
     * folding bonus only fires when the JIT chooses to inline). */
    uint inner_len_s = pre->inner_len;  /* always 32 in mode 0 */

    /* Small-salt scalar fast path (2026-10-14, e31 parity).  The array M[16]
     * below is handed to md5_block_from8 as a POINTER, and that callee is
     * deliberately noinline (Pascal register budget -- see gpu_common.cl).
     * A private array whose address escapes into a noinline call cannot live
     * in registers, so M[16] sits in local memory and every salt in the
     * SALT_BATCH loop pays 64 bytes of stores plus the compression function's
     * 16 loads back out of it.  That is the hot loop: one inner MD5 per
     * candidate against SALT_BATCH outer MD5s.
     *
     * With inner_len == 32 and slen <= 7 the whole message is known to fit a
     * single block (total_len <= 39 < 56) and the salt touches only message
     * words 8 and 9, so the pack is two shifts-and-ors with compile-time
     * word indices and the block can be called with 16 scalar arguments.
     * Nothing is indexed dynamically, so the message words stay in registers
     * across the call.
     *
     * The bound is tested at RUNTIME rather than asserted from a host-side
     * salt-length class: a longer salt simply falls through to the array path
     * below, so a wrong guess about salt widths costs speed, never a hash.
     * e31 corpora are overwhelmingly in this class (sm-saltfull.txt is
     * 400,000 salts of exactly 3 bytes). */
    if (slen <= 7u && inner_len_s == 32u) {
        uint s0 = 0u, s1 = 0u;
        for (uint i = 0u; i < 7u; i++) {   /* literal trip count: unrolls */
            uint b = (i < slen) ? (uint)salt_buf[i] : 0u;
            if (i < 4u) s0 |= b << (i * 8u);
            else        s1 |= b << ((i - 4u) * 8u);
        }
        /* MD5 end-of-message marker at byte offset slen within the salt. */
        if (slen < 4u) s0 |= 0x80u << ((slen & 3u) * 8u);
        else           s1 |= 0x80u << ((slen & 3u) * 8u);
        st->h[0] = 0x67452301u;
        st->h[1] = 0xEFCDAB89u;
        st->h[2] = 0x98BADCFEu;
        st->h[3] = 0x10325476u;
        md5_block_from8_s(&st->h[0], &st->h[1], &st->h[2], &st->h[3],
                          pre->a8, pre->b8, pre->c8, pre->d8,
                          pre->M[0], pre->M[1], pre->M[2], pre->M[3],
                          pre->M[4], pre->M[5], pre->M[6], pre->M[7],
                          s0, s1, 0u, 0u, 0u, 0u,
                          (inner_len_s + slen) * 8u, 0u);
        return;
    }

    uint M[16];
    M[0] = pre->M[0]; M[1] = pre->M[1]; M[2] = pre->M[2]; M[3] = pre->M[3];
    M[4] = pre->M[4]; M[5] = pre->M[5]; M[6] = pre->M[6]; M[7] = pre->M[7];
    M[8] = 0u; M[9]  = 0u; M[10] = 0u; M[11] = 0u;
    M[12] = 0u; M[13] = 0u; M[14] = 0u; M[15] = 0u;
    uint inner_len = pre->inner_len;  /* always 32 in mode 0 */

    uint total_len = inner_len + slen;
    if (total_len < 56u) {
        /* Single-block fast path. Salt + 0x80 packed via salt_pack_uint.
         * Phase 2h-A: md5_block_from8 picks up at round 9 using the
         * pre-rolled state. h0..h3 inputs = original IV; epilogue adds
         * IV to round-64 output. */
        salt_pack_uint(M, inner_len >> 2, salt_buf, slen, /*use_eom=*/1u);
        M[14] = total_len * 8u;
        /* M[15] already 0u (literal init above) */
        st->h[0] = 0x67452301u;
        st->h[1] = 0xEFCDAB89u;
        st->h[2] = 0x98BADCFEu;
        st->h[3] = 0x10325476u;
        md5_block_from8(&st->h[0], &st->h[1], &st->h[2], &st->h[3],
                        pre->a8, pre->b8, pre->c8, pre->d8, M);
    } else {
        /* Two-block slow path (salt > 23 bytes for inner_len=32). The
         * FIRST block has the same M[0..7] = hex32 prefix → still
         * eligible for round-1-8 skip via md5_block_from8. The SECOND
         * block has no shared prefix, uses plain md5_block. */
        uint first_chunk = 64u - inner_len;
        if (first_chunk > slen) first_chunk = slen;
        /* Salt-only pack; 0x80 lives in the second md5_block UNLESS the
         * salt fully fits in block 1 AND total_len < 64 (see eom_in_first
         * note in template_finalize for the salt-length-30 padding-bug
         * fix, 2026-06-03). */
        salt_pack_uint(M, inner_len >> 2, salt_buf, first_chunk, /*use_eom=*/0u);
        uint rem_salt = slen - first_chunk;
        uint eom_in_first = (rem_salt == 0u && total_len < 64u) ? 1u : 0u;
        if (eom_in_first) {
            uint eom_pos = inner_len + first_chunk;  /* total_len, in [56..63] */
            M[eom_pos >> 2] |= ((uint)0x80u) << ((eom_pos & 3) * 8);
        }
        st->h[0] = 0x67452301u;
        st->h[1] = 0xEFCDAB89u;
        st->h[2] = 0x98BADCFEu;
        st->h[3] = 0x10325476u;
        md5_block_from8(&st->h[0], &st->h[1], &st->h[2], &st->h[3],
                        pre->a8, pre->b8, pre->c8, pre->d8, M);

        for (int j = 0; j < 16; j++) M[j] = 0;
        for (uint i = 0; i < rem_salt; i++) {
            uchar c = salt_buf[first_chunk + i];
            M[i >> 2] |= ((uint)c) << ((i & 3) * 8);
        }
        if (!eom_in_first) {
            M[rem_salt >> 2] |= ((uint)0x80u) << ((rem_salt & 3) * 8);
        }
        if (rem_salt < 56u) {
            M[14] = total_len * 8u;
            M[15] = 0u;
            md5_block(&st->h[0], &st->h[1], &st->h[2], &st->h[3], M);
        } else {
            md5_block(&st->h[0], &st->h[1], &st->h[2], &st->h[3], M);
            for (int j = 0; j < 16; j++) M[j] = 0;
            M[14] = total_len * 8u;
            M[15] = 0u;
            md5_block(&st->h[0], &st->h[1], &st->h[2], &st->h[3], M);
        }
    }
}

/* template_iterate: -i loop step. for x > 1, mdxfind iter feedback for JOB_MD5SALT is the lowercase hex of the prior 32-char digest re-hashed (mdxfind.c default `prmd5` at line 9706). The default HEX_FEEDBACK template_iterate matches this exactly. We REUSE the unsalted MD5 template_iterate — no per-iter salt re-application (matches CPU JOB_MD5SALT iter convention). */
static inline void template_iterate(template_state *st)
{
    uint M[16];
    md5_to_hex_lc(st->h[0], st->h[1], st->h[2], st->h[3], M);
    M[8] = 0x80u;
    for (int j = 9; j < 14; j++) M[j] = 0u;
    M[14] = 32u * 8u;
    M[15] = 0u;
    st->h[0] = 0x67452301u;
    st->h[1] = 0xEFCDAB89u;
    st->h[2] = 0x98BADCFEu;
    st->h[3] = 0x10325476u;
    md5_block(&st->h[0], &st->h[1], &st->h[2], &st->h[3], M);
}

/* template_digest_compare: probe the compact table with the final digest. */
static inline int template_digest_compare(
    const template_state *st,
    __global const uint *compact_fp, __global const uint *compact_idx,
    ulong compact_mask, uint max_probe, uint hash_data_count,
    __global const uchar *hash_data_buf, __global const ulong *hash_data_off,
    __global const ulong *overflow_keys, __global const uchar *overflow_hashes,
    __global const uint *overflow_offsets, uint overflow_count,
    uint *out_idx)
{
    return probe_compact_idx(
        st->h[0], st->h[1], st->h[2], st->h[3],
        compact_fp, compact_idx,
        compact_mask, max_probe, hash_data_count,
        hash_data_buf, hash_data_off,
        overflow_keys, overflow_hashes, overflow_offsets, overflow_count,
        out_idx);
}

#define template_emit_hit(hits, hit_count, max_hits, st, widx, sidx, iter) \
    EMIT_HIT_4((hits), (hit_count), (max_hits), \
               (widx), (sidx), (iter), \
               (st)->h[0], (st)->h[1], (st)->h[2], (st)->h[3])

#define template_emit_hit_or_overflow(hits, hit_count, max_hits, st, widx, sidx, iter, \
                                      hashes_shown, matched_idx, dedup_mask, \
                                      ovr_set, ovr_gid, lane_gid) \
    EMIT_HIT_4_DEDUP_OR_OVERFLOW((hits), (hit_count), (max_hits), \
               (widx), (sidx), (iter), \
               (st)->h[0], (st)->h[1], (st)->h[2], (st)->h[3], \
               (hashes_shown), (matched_idx), (dedup_mask), \
               (ovr_set), (ovr_gid), (lane_gid))
