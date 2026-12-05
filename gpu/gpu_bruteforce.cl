/* gpu_bruteforce.cl -- standalone lean brute-force driver.
 *
 * $Revision$
 * $Log$
 *
 * A side-by-side replacement for gpu_template.cl's template_phase0, built ONLY
 * for the hot unsalted brute-force case: one synthetic empty word, no rules, no
 * salt, no UTF-32 walker, no -E/-a, no family dispatch. Those are what make
 * template_phase0 a ~25,000-instruction kernel that spills ~3,000 times per
 * candidate (PTX measured on fpga GTX 1080, 2026-12-04) and hold a plain MD5
 * brute force to 0.614 GH/s at 100% busy -- the ALUs stall on local-memory
 * spills, not on MD5. This driver keeps only the candidate build + hash + probe
 * + emit, so NVCC has the registers to reach high occupancy. See
 * /tmp design note mdxfind-md5-bf-kernel-design.md.
 *
 * Algorithm-agnostic: it calls the SAME per-algorithm template hooks the cores
 * already implement (template_init / template_finalize / template_digest_compare
 * / template_emit_hit_or_overflow / template_iterate), so gpu_md5_bf.cl,
 * gpu_sha1_core.cl and gpu_sha256_core.cl compose into it unchanged. One lean
 * program is built per algorithm.
 *
 * Source-order at compile time (gpu_opencl_bruteforce_compile):
 *   [ "#define GPU_COMMON_LEAN 1\n", gpu_common_str, <algo>_core_str,
 *     gpu_bruteforce_str ]
 *
 * ARG-COMPATIBLE with the unsalted template_phase0: identical 16-argument
 * signature and identical payload layout (OCLParams at payload[0..127],
 * hit_count at +128, word_offset at +132, words after; overflow channel at
 * +100/+104). So the host swap is kernel-handle-only -- the BF chunk producer,
 * buffer binding, and the gpujob hit-replay are UNCHANGED. The hit record is
 * encoded exactly as template_phase0's unsalted path:
 *   hits[base+0] = word_idx
 *   hits[base+1] = combined_ridx = rule_idx*mask_size + mask_idx_local
 *                  (rule_idx is 0 here, so == mask_idx_local)
 *   hits[base+2] = iter
 *   hits[base+3..] = digest words (width from the core's EMIT_HIT_N)
 * so gpujob_opencl.c re-adds bf_mask_start + word_idx*bf_offset_per_word at
 * replay with no change.
 *
 * Candidate construction (the mixed-radix limb peel below) is copied VERBATIM
 * from gpu_template.cl's B7 mask block, not reinvented: it must be byte-exact
 * with the CPU and the template, and it is the division-free form that AMD
 * fglrx 1573.4 (Tahiti) can compile -- a 64-bit divide by a runtime divisor
 * dies in clLinkProgram there.
 */

/* Candidate buffer. BF candidates are the mask positions (<= 32) plus the
 * synthetic word (empty for a BF chunk); 256 bytes is ample. 16-byte aligned. */
#ifndef BF_BUF_BYTES
#define BF_BUF_BYTES 256
#endif
#define BF_BUF_LIMIT (BF_BUF_BYTES - 1)

/* Prefilter must key on the SAME four words the core passes to the probe, so
 * host f(stored ref) and device f(digest) agree for a true match regardless of
 * algorithm endianness. MD5 passes raw st.h[0..3] (little-endian); SHA1/SHA256
 * byteswap st.h[0..3] to LE before probe_compact_idx, and set this to 1. The
 * host always builds the bitmap from the native-loaded stored bytes (== the
 * probe's ref[0..3]), so matching that transform here keeps the two consistent. */
#ifndef TEMPLATE_PF_BSWAP
#define TEMPLATE_PF_BSWAP 0
#endif

__kernel void bruteforce_phase0(
    __global uchar         *payload,       /* OCLParams + hit_count + word_offset + words */
    __global const uchar   *rule_program,  /* unused (BF: no rules) -- kept for arg-compat */
    __global const uint    *rule_offset,   /* unused */
    __global const uint    *compact_fp,
    __global const uint    *compact_idx,
    __global const uchar   *hash_data_buf,
    __global const ulong   *hash_data_off,
    __global const ushort  *unused_hash_data_len,
    __global uint          *hits,
    __global const ulong   *overflow_keys,
    __global const uchar   *overflow_hashes,
    __global const uint    *overflow_offsets,
    __global const ushort  *unused_overflow_lengths,
    __global volatile uint *hashes_shown,
    __global const uchar   *mask_charsets,
    __global const uint    *mask_sizes,
    /* P1 prefilter (2026-12-04): a cache-resident bitmap keyed on the first
     * 128 digest bits. Every TARGET hash's bit is set host-side; a candidate
     * whose bit is 0 CANNOT match (no false negatives), so the big-table probe
     * is skipped. bf_pf_mask == 0 disables it (probe every candidate), so a
     * dummy bind is safe. */
    __global const uint    *bf_prefilter,
    uint                    bf_pf_mask)
{
    __global const OCLParams *params_buf = (__global const OCLParams *)payload;
    OCLParams params = *params_buf;

    /* Wire format, mirrored from template_phase0: n_rules rides num_masks,
     * mask_size rides num_salts. For a BF chunk the host sets n_rules == 1. */
    uint n_words   = params.num_words;
    uint n_rules   = params.num_masks;
    uint mask_size = params.num_salts;
    if (mask_size == 0u) mask_size = 1u;
    uint total = n_words * n_rules * mask_size;

    uint gid = get_global_id(0);
    if (gid >= total) return;

    /* gid -> (mask_idx_local, word_idx, rule_idx), mask innermost. */
    uint mask_idx_local = gid % mask_size;
    uint gid_wr         = gid / mask_size;
    uint word_idx       = gid_wr % n_words;
    uint rule_idx       = (gid_wr / n_words) % n_rules;

    /* Absolute mask index across the whole keyspace (host re-adds the same at
     * hit-replay). BF excludes -a, so there is no dot axis here. */
    ulong mask_idx_abs = params.mask_start
                       + (ulong)word_idx * (ulong)params.mask_offset_per_word
                       + (ulong)mask_idx_local;

    /* Payload sub-buffers (B1 wire format), identical offsets to template. */
    __global volatile uint *hit_count   = (__global volatile uint *)(payload + 128);
    __global const uint    *word_offset = (__global const uint   *)(payload + 132);
    uint pkt_off = 132u + (n_words * 4u);
    __global const uchar   *words = payload + pkt_off;
    __global volatile uint *ovr_set = (__global volatile uint *)(payload + 100);
    __global volatile uint *ovr_gid = (__global volatile uint *)(payload + 104);

    /* B3 cursor: lanes lex-before the overflow re-issue cursor early-return. */
    if (params.input_cursor_start > 0u || params.rule_cursor_start > 0u) {
        if (rule_idx < params.rule_cursor_start) return;
        if (rule_idx == params.rule_cursor_start &&
            word_idx < params.input_cursor_start) return;
    }

    __attribute__((aligned(16))) uchar buf[BF_BUF_BYTES];

    /* Stage the synthetic word (empty for a BF chunk, so new_len starts 0). */
    uint wpos = word_offset[word_idx];
    int  new_len = (int)words[wpos] | ((int)words[wpos + 1] << 8);
    wpos += 2;                      /* 2-byte little-endian length prefix */
    if (new_len > BF_BUF_LIMIT) new_len = BF_BUF_LIMIT;
    for (int i = 0; i < new_len; i++) buf[i] = words[wpos + i];

    /* ---- Mask block: VERBATIM mixed-radix limb peel from gpu_template.cl.
     * Append section is the low-order digits (peeled first), then prepend.
     * Literals are degenerate one-character charset rows, so a fixed suffix
     * like "@gmail.com" needs no special case. ---- */
    uint npre = params.n_prepend;
    uint napp = params.n_append;
    if (npre > 32u) npre = 32u;
    if (napp > 32u) napp = 32u;

    if (npre >= 1u || napp >= 1u) {
        /* Step A: shift buf right by npre to make room at the front. */
        if (npre > 0u) {
            if ((uint)new_len + npre > BF_BUF_LIMIT) {
                if (new_len > (int)(BF_BUF_LIMIT - npre))
                    new_len = (int)(BF_BUF_LIMIT - npre);
            }
            for (int i = new_len - 1; i >= 0; i--)
                buf[i + (int)npre] = buf[i];
        }

        uint gb_hi = (uint)(mask_idx_abs >> 32);
        uint gb_lo = (uint)(mask_idx_abs);

        /* Step B: append section (low-order digits). */
        if (napp > 0u) {
            uint append_base = (uint)new_len + npre;
            for (uint gb_k = 0u; gb_k < napp; gb_k++) {
                uint i    = napp - 1u - gb_k;
                uint row  = npre + i;
                uint dst  = append_base + i;
                uint psize = mask_sizes[row];
                if (psize == 0u) psize = 1u;
                uint gb_qhi = gb_hi / psize;
                uint gb_r   = gb_hi % psize;
                uint gb_t1  = (gb_r << 16) | (gb_lo >> 16);
                uint gb_q1  = gb_t1 / psize;
                uint gb_t0, gb_q0;
                gb_r  = gb_t1 % psize;
                gb_t0 = (gb_r << 16) | (gb_lo & 0xFFFFu);
                gb_q0 = gb_t0 / psize;
                gb_r  = gb_t0 % psize;
                gb_hi = gb_qhi;
                gb_lo = (gb_q1 << 16) | gb_q0;
                if (dst < BF_BUF_LIMIT)
                    buf[dst] = mask_charsets[row * 256u + gb_r];
            }
        }

        /* Step C: prepend section (high-order digits). */
        if (npre > 0u) {
            for (uint gb_k = 0u; gb_k < npre; gb_k++) {
                uint i     = npre - 1u - gb_k;
                uint psize = mask_sizes[i];
                if (psize == 0u) psize = 1u;
                uint gb_qhi = gb_hi / psize;
                uint gb_r   = gb_hi % psize;
                uint gb_t1  = (gb_r << 16) | (gb_lo >> 16);
                uint gb_q1  = gb_t1 / psize;
                uint gb_t0, gb_q0;
                gb_r  = gb_t1 % psize;
                gb_t0 = (gb_r << 16) | (gb_lo & 0xFFFFu);
                gb_q0 = gb_t0 / psize;
                gb_r  = gb_t0 % psize;
                gb_hi = gb_qhi;
                gb_lo = (gb_q1 << 16) | gb_q0;
                if (i < BF_BUF_LIMIT)
                    buf[i] = mask_charsets[i * 256u + gb_r];
            }
        }

        /* Step D: advance new_len. */
        {
            uint new_total = (uint)new_len + npre + napp;
            new_len = (new_total <= BF_BUF_LIMIT) ? (int)new_total : BF_BUF_LIMIT;
        }
    }

    /* ---- Hash, probe, emit. Iterated-probe loop, algorithm-agnostic. ---- */
    uint max_iter = params.max_iter;
    if (max_iter < 1u) max_iter = 1u;

    template_state st;
    template_init(&st);
    template_finalize(&st, buf, new_len);

    for (uint iter = 1u; iter <= max_iter; iter++) {
        uint matched_idx = 0u;
        /* P1 prefilter gate: probe only when this digest's bit is set. Keyed on
         * the first four 32-bit digest words (st.h[0..3]) -- the SAME values
         * the probe compares against ref[0..3], so the host builds the bitmap
         * from exactly those bits. A bitmap filter never false-negatives, so a
         * set bit (or bf_pf_mask == 0, filter disabled) still runs the full
         * compare: hits are never lost, only provable non-matches are skipped. */
        uint pf_pass = 1u;
        if (bf_pf_mask != 0u) {
#if TEMPLATE_PF_BSWAP
            uint _w0 = bswap32(st.h[0]), _w1 = bswap32(st.h[1]);
            uint _w2 = bswap32(st.h[2]), _w3 = bswap32(st.h[3]);
#else
            uint _w0 = st.h[0], _w1 = st.h[1], _w2 = st.h[2], _w3 = st.h[3];
#endif
            uint _pf = (_w0 ^ _w1 ^ _w2 ^ _w3) & bf_pf_mask;
            pf_pass = (bf_prefilter[_pf >> 5] >> (_pf & 31u)) & 1u;
        }
        if (pf_pass && template_digest_compare(&st,
                                    compact_fp, compact_idx,
                                    params.compact_mask, params.max_probe,
                                    params.hash_data_count,
                                    hash_data_buf, hash_data_off,
                                    overflow_keys, overflow_hashes,
                                    overflow_offsets, params.overflow_count,
                                    &matched_idx))
        {
            uint combined_ridx = rule_idx * mask_size + mask_idx_local;
            uint mask = 1u << (iter & 31u);
            template_emit_hit_or_overflow(hits, hit_count, params.max_hits,
                              &st, word_idx, combined_ridx, iter,
                              hashes_shown, matched_idx, mask,
                              ovr_set, ovr_gid, gid);
        }
        if (iter < max_iter) {
#ifdef GPU_TEMPLATE_ITERATE_HAS_ALGO_MODE
            template_iterate(&st, params.algo_mode);
#else
            template_iterate(&st);
#endif
        }
    }
}
