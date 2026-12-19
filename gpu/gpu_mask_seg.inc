/* gpu_mask_seg.inc -- placeholder (?w ?W ?q) candidate assembly, shared by
 * gpu_template.cl, metal_template.metal and gpu_mask_seg_hosttest.c.
 *
 * $Revision$
 * $Log$
 *
 * Not compiled on its own: cl2str.py and metal2str.py inline it where the
 * kernel source says #include "gpu_mask_seg.inc", and the host test includes
 * it as C.  The includer defines SEG_THR (the lane buffer's address space)
 * and SEG_DEV (device memory) first; OpenCL takes the defaults below.
 *
 * The SEG PROGRAM is row SEG_ROW of the mask charset buffer, written by the
 * host's mask upload (mdxmain.c mask_gpu_reupload) for the current pair:
 *   [0] number of segments   [1] F, fixed positions (classes and literals)
 *   [2] k = ?w + ?W count    [3] key copies, ?q count (1 for -k with no ?q)
 *   [4] -a: the most dots the device inserts into the word (24), else 0
 *   [8 + i] segment i: 0..15 the row of fixed position i, SEG_W ?w,
 *           SEG_WT ?W, SEG_Q the key, SEG_D the -E/-a domain.
 * An entry is [len16][word][key][domain][head16][key16]: head16 the word's
 * length, key16 the key's, the domain the rest (empty without -E/-a).
 * Under -E/-a the word is the local part and SEG_D follows the pattern,
 * before the trailing key of a -k run with no ?q (the CPU's order).
 * Rows 0..F-1 are the fixed positions' charsets in pattern order, so the
 * mask index decodes over them exactly as mask_expand_into does over the
 * whole pattern (a placeholder is a radix-1 position).
 *
 * The candidate is F + k * wl + nq * kl + dl bytes, the formula
 * mask_ph_render uses plus the domain.  The host packs a (word, key) only when its no-rule candidate fits
 * GPU_SEG_CAND_CAP, and the kernel skips a rule whose bound (SEG_RULE_TO_CPU,
 * the rule table of GPU_RULE_CPU_LIMIT) could exceed it; procjob makes the
 * same two tests, so every candidate is built exactly once. */
#ifndef SEG_THR
#define SEG_THR
#endif
#ifndef SEG_DEV
#define SEG_DEV __global
#endif
#ifndef GPU_SEG_CAND_CAP
#define GPU_SEG_CAND_CAP 1024
#endif
#ifndef GPU_SEG_RULE_LIMIT
#define GPU_SEG_RULE_LIMIT 2000
#endif
#define SEG_ROW 63u
#define SEG_W   0xFDu
#define SEG_WT  0xFEu
#define SEG_Q   0xFFu
#define SEG_D   0xFCu

/* The rule's longest output for a head of wl bytes: G * wl + A, the table
 * holding budget = GPU_SEG_RULE_LIMIT - A (no extra term in a placeholder
 * run), plus the -a dots (sp[4]). 1 when the pair belongs to the CPU. */
#define SEG_RULE_TO_CPU(prog, ridx, sp, wl, kl, dl)                           \
    ((prog)[4u + 4u * (ridx)] == 0 ||                                         \
     (int)(sp)[2] * ((int)(prog)[4u + 4u * (ridx)] * (wl) + GPU_SEG_RULE_LIMIT \
       - ((int)(prog)[5u + 4u * (ridx)] | ((int)(prog)[6u + 4u * (ridx)] << 8)) \
       + (int)(sp)[4])                                                         \
     + (int)(sp)[1] + (int)(sp)[3] * (kl) + (dl) > GPU_SEG_CAND_CAP)

/* Assemble in place.  buf[0..wl) holds the rule's output; fixed byte r is
 * byte r & 7 of c0 (r < 8) or c1.  Right to left: every segment right of the
 * leftmost word copy lands at or past wl, so the word stays intact until the
 * leftmost copy, which moves it high to low.  Returns the length, or -1 when
 * it would exceed GPU_SEG_CAND_CAP (the host's bound says it cannot; the
 * caller counts it as a defect). */
static inline int seg_assemble(SEG_THR uchar *buf, int wl,
                               SEG_DEV const uchar *sp, ulong c0, ulong c1,
                               SEG_DEV const uchar *key, int kl, int dl)
{
    int L = (int)sp[1] + (int)sp[2] * wl + (int)sp[3] * kl + dl;
    int p = L;
    if (L > GPU_SEG_CAND_CAP) return -1;
    for (int i = (int)sp[0] - 1; i >= 0; i--) {
        uint c = sp[8 + i];
        if (c == SEG_Q) {
            p -= kl;
            for (int j = kl - 1; j >= 0; j--) buf[p + j] = key[j];
        } else if (c == SEG_D) {
            p -= dl;                /* the domain follows the key */
            for (int j = dl - 1; j >= 0; j--) buf[p + j] = key[kl + j];
        } else if (c == SEG_W || c == SEG_WT) {
            p -= wl;
            /* ?w already in place (the pattern's first byte): nothing to
             * copy.  The usual case, and the copy is per candidate. */
            if (c == SEG_W && p == 0) continue;
            for (int j = wl - 1; j >= 0; j--) {
                uchar ch = buf[j];
                if (c == SEG_WT && (uint)((ch | 0x20) - 'a') < 26u)
                    ch ^= (uchar)0x20;
                buf[p + j] = ch;
            }
        } else {
            ulong v = (c < 8u) ? c0 : c1;
            buf[--p] = (uchar)(v >> (8u * (c & 7u)));
        }
    }
    return L;
}
