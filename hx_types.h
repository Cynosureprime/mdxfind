/*
 * hx_types.h -- the hash functions an hx expression can name.
 *
 * hx_func.c implements the core functions against OpenSSL.  Everything else
 * an expression may call is here, once, and hashpipe, mdxfind and mdindex
 * each include this file in exactly one source file and call
 * hx_types_register() before compiling any expression.  A user-defined type
 * therefore means the same thing, or is refused, in all three.  Add a
 * function HERE, never in one program: a private table is how the programs
 * came to disagree about what userdef.txt may say.
 *
 * A function has the bridge signature (pass, passlen, salt, saltlen, dest);
 * hx_bridge_hash() wraps it and supplies the _bin, _hex, _b64 and _uc forms.
 * Each one is reentrant and uses nothing of the including program: no
 * workspace, no globals.
 *
 * hashpipe also registers its composite type names (md5sha1 and the like)
 * for -X and -F.  It does that AFTER userdef.txt is loaded, so a stanza
 * cannot use a name that only hashpipe knows.
 *
 * $Revision: 1.1 $
 * $Log: hx_types.h,v $
 * Revision 1.1  2027/01/01 21:31:13  dlr
 * The hash functions that hashpipe, mdxfind and mdindex register with hx, in one table. hx_types_register() is the only registration beyond the hx core, so an expression means the same in all three.
 *
 */
#ifndef HX_TYPES_H
#define HX_TYPES_H

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>

#include <mhash.h>
#include <rhash.h>
#include <openssl/des.h>

#include <sph_blake.h>
#include <sph_bmw.h>
#include <sph_cubehash.h>
#include <sph_echo.h>
#include <sph_fugue.h>
#include <sph_groestl.h>
#include <sph_hamsi.h>
#include <sph_haval.h>
#include <sph_jh.h>
#include <sph_keccak.h>
#include <sph_luffa.h>
#include <sph_md2.h>
#include <sph_md4.h>
#include <sph_md5.h>
#include <sph_panama.h>
#include <sph_radiogatun.h>
#include <sph_ripemd.h>
#include <sph_sha0.h>
#include <sph_sha2.h>
#include <sph_shabal.h>
#include <sph_shavite.h>
#include <sph_simd.h>
#include <sph_skein.h>
#include <sph_tiger.h>
#include <sph_whirlpool.h>

#include "md6.h"
#include "hx_vm.h"

/* ---- MurmurHash64A ---- */

static uint64_t murmur64a(const void *key, int len, uint64_t seed) {
    const uint64_t m = 0xc6a4a7935bd1e995ULL;
    const int r = 47;
    uint64_t h = seed ^ ((uint64_t)len * m);
    const uint64_t *data = (const uint64_t *)key;
    const uint64_t *end = data + (len / 8);
    while (data != end) {
        uint64_t k;
        memcpy(&k, data++, 8);
        k *= m; k ^= k >> r; k *= m;
        h ^= k; h *= m;
    }
    { const uint8_t *data2 = (const uint8_t *)data;
      switch (len & 7) {
        case 7: h ^= (uint64_t)data2[6] << 48; /* fall through */
        case 6: h ^= (uint64_t)data2[5] << 40; /* fall through */
        case 5: h ^= (uint64_t)data2[4] << 32; /* fall through */
        case 4: h ^= (uint64_t)data2[3] << 24; /* fall through */
        case 3: h ^= (uint64_t)data2[2] << 16; /* fall through */
        case 2: h ^= (uint64_t)data2[1] << 8;  /* fall through */
        case 1: h ^= (uint64_t)data2[0]; h *= m;
      }
    }
    h ^= h >> r; h *= m; h ^= h >> r;
    return h;
}

/* ---- BLAKE2S-256 (RFC 7693) ---- */

static const uint32_t blake2s_IV[8] = {
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19
};
static const uint8_t blake2s_sigma[10][16] = {
    { 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 },
    { 14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3 },
    { 11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4 },
    { 7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8 },
    { 9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13 },
    { 2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9 },
    { 12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11 },
    { 13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10 },
    { 6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5 },
    { 10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0 }
};
#define B2S_G(a,b,c,d,x,y) do { \
    v[a]+=v[b]+(x); v[d]=((v[d]^v[a])>>16)|((v[d]^v[a])<<16); \
    v[c]+=v[d]; v[b]=((v[b]^v[c])>>12)|((v[b]^v[c])<<20); \
    v[a]+=v[b]+(y); v[d]=((v[d]^v[a])>>8)|((v[d]^v[a])<<24); \
    v[c]+=v[d]; v[b]=((v[b]^v[c])>>7)|((v[b]^v[c])<<25); \
} while(0)

static void blake2s_compress(uint32_t h[8], const uint8_t block[64], uint64_t counter, int last) {
    uint32_t v[16], m[16];
    int i;
    for (i = 0; i < 8; i++) { v[i] = h[i]; v[i+8] = blake2s_IV[i]; }
    v[12] ^= (uint32_t)counter;
    v[13] ^= (uint32_t)(counter >> 32);
    if (last) v[14] = ~v[14];
    for (i = 0; i < 16; i++) memcpy(&m[i], block + i*4, 4);
    for (i = 0; i < 10; i++) {
        const uint8_t *s = blake2s_sigma[i];
        B2S_G(0,4, 8,12,m[s[ 0]],m[s[ 1]]); B2S_G(1,5, 9,13,m[s[ 2]],m[s[ 3]]);
        B2S_G(2,6,10,14,m[s[ 4]],m[s[ 5]]); B2S_G(3,7,11,15,m[s[ 6]],m[s[ 7]]);
        B2S_G(0,5,10,15,m[s[ 8]],m[s[ 9]]); B2S_G(1,6,11,12,m[s[10]],m[s[11]]);
        B2S_G(2,7, 8,13,m[s[12]],m[s[13]]); B2S_G(3,4, 9,14,m[s[14]],m[s[15]]);
    }
    for (i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i+8];
}

static void blake2s(void *out, int outlen, const void *in, int inlen, const void *key, int keylen) {
    uint32_t h[8];
    uint8_t buf[64];
    uint64_t counter = 0;
    int pos = 0, i;
    for (i = 0; i < 8; i++) h[i] = blake2s_IV[i];
    h[0] ^= 0x01010000 ^ (keylen << 8) ^ outlen;
    if (keylen > 0) {
        memset(buf, 0, 64);
        memcpy(buf, key, keylen);
        counter += 64;
        if (inlen == 0) { blake2s_compress(h, buf, counter, 1); goto b2s_done; }
        blake2s_compress(h, buf, counter, 0);
    }
    { const uint8_t *p = (const uint8_t *)in;
      while (inlen > 0) {
        if (pos == 64) { counter += 64; blake2s_compress(h, buf, counter, 0); pos = 0; }
        { int take = 64 - pos; if (take > inlen) take = inlen;
          memcpy(buf + pos, p, take); pos += take; p += take; inlen -= take;
        }
      }
    }
    counter += pos;
    memset(buf + pos, 0, 64 - pos);
    blake2s_compress(h, buf, counter, 1);
b2s_done:
    memcpy(out, h, outlen);
}

/* ---- BLAKE2b (RFC 7693) ---- */

static const uint64_t blake2b_IV[8] = {
    0x6A09E667F3BCC908ULL, 0xBB67AE8584CAA73BULL,
    0x3C6EF372FE94F82BULL, 0xA54FF53A5F1D36F1ULL,
    0x510E527FADE682D1ULL, 0x9B05688C2B3E6C1FULL,
    0x1F83D9ABFB41BD6BULL, 0x5BE0CD19137E2179ULL
};
static const uint8_t b2b_sigma[12][16] = {
    {  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15 },
    { 14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3 },
    { 11,  8, 12,  0,  5,  2, 15, 13, 10, 14,  3,  6,  7,  1,  9,  4 },
    {  7,  9,  3,  1, 13, 12, 11, 14,  2,  6,  5, 10,  4,  0, 15,  8 },
    {  9,  0,  5,  7,  2,  4, 10, 15, 14,  1, 11, 12,  6,  8,  3, 13 },
    {  2, 12,  6, 10,  0, 11,  8,  3,  4, 13,  7,  5, 15, 14,  1,  9 },
    { 12,  5,  1, 15, 14, 13,  4, 10,  0,  7,  6,  3,  9,  2,  8, 11 },
    { 13, 11,  7, 14, 12,  1,  3,  9,  5,  0, 15,  4,  8,  6,  2, 10 },
    {  6, 15, 14,  9, 11,  3,  0,  8, 12,  2, 13,  7,  1,  4, 10,  5 },
    { 10,  2,  8,  4,  7,  6,  1,  5, 15, 11,  9, 14,  3, 12, 13,  0 },
    {  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15 },
    { 14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3 }
};

#define B2B_G(r, i, a, b, c, d) do { \
    a += b + m[b2b_sigma[r][2*i+0]]; d = ((d^a)>>32)|((d^a)<<32); \
    c += d; b = ((b^c)>>24)|((b^c)<<40); \
    a += b + m[b2b_sigma[r][2*i+1]]; d = ((d^a)>>16)|((d^a)<<48); \
    c += d; b = ((b^c)>>63)|((b^c)<<1); \
} while(0)

static void blake2b_compress(uint64_t h[8], const uint8_t *block,
                             uint64_t t0, uint64_t t1, int last) {
    uint64_t m[16], v[16];
    int i;
    for (i = 0; i < 16; i++) memcpy(&m[i], block + i * 8, 8);
    for (i = 0; i < 8; i++) v[i] = h[i];
    v[ 8] = blake2b_IV[0]; v[ 9] = blake2b_IV[1];
    v[10] = blake2b_IV[2]; v[11] = blake2b_IV[3];
    v[12] = blake2b_IV[4] ^ t0; v[13] = blake2b_IV[5] ^ t1;
    v[14] = last ? ~blake2b_IV[6] : blake2b_IV[6]; v[15] = blake2b_IV[7];
    for (i = 0; i < 12; i++) {
        B2B_G(i, 0, v[0], v[4], v[ 8], v[12]);
        B2B_G(i, 1, v[1], v[5], v[ 9], v[13]);
        B2B_G(i, 2, v[2], v[6], v[10], v[14]);
        B2B_G(i, 3, v[3], v[7], v[11], v[15]);
        B2B_G(i, 4, v[0], v[5], v[10], v[15]);
        B2B_G(i, 5, v[1], v[6], v[11], v[12]);
        B2B_G(i, 6, v[2], v[7], v[ 8], v[13]);
        B2B_G(i, 7, v[3], v[4], v[ 9], v[14]);
    }
    for (i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i + 8];
}

static void blake2b_hash(unsigned char *out, size_t outlen,
                         const void *in, size_t inlen) {
    uint64_t h[8], counter = 0;
    uint8_t buf[128];
    size_t pos = 0;
    const uint8_t *pin = (const uint8_t *)in;
    int i;
    for (i = 0; i < 8; i++) h[i] = blake2b_IV[i];
    h[0] ^= 0x01010000 ^ (uint64_t)outlen;
    while (inlen > 0) {
        size_t take = 128 - pos;
        if (take > inlen) take = inlen;
        memcpy(buf + pos, pin, take);
        pos += take; pin += take; inlen -= take;
        if (pos == 128 && inlen > 0) {
            counter += 128;
            blake2b_compress(h, buf, counter, 0, 0);
            pos = 0;
        }
    }
    counter += pos;
    memset(buf + pos, 0, 128 - pos);
    blake2b_compress(h, buf, counter, 0, 1);
    memcpy(out, h, outlen);
}

/* SM3 hash implementation for sm3crypt */
typedef struct { uint32_t h[8]; uint8_t buf[64]; uint64_t total; } hp_sm3_ctx;

static const uint32_t hp_sm3_T[64] = {
    0x79CC4519, 0xF3988A32, 0xE7311465, 0xCE6228CB,
    0x9CC45197, 0x3988A32F, 0x7311465E, 0xE6228CBC,
    0xCC451979, 0x988A32F3, 0x311465E7, 0x6228CBCE,
    0xC451979C, 0x88A32F39, 0x11465E73, 0x228CBCE6,
    0x9D8A7A87, 0x3B14F50F, 0x7629EA1E, 0xEC53D43C,
    0xD8A7A879, 0xB14F50F3, 0x629EA1E7, 0xC53D43CE,
    0x8A7A879D, 0x14F50F3B, 0x29EA1E76, 0x53D43CEC,
    0xA7A879D8, 0x4F50F3B1, 0x9EA1E762, 0x3D43CEC5,
    0x7A879D8A, 0xF50F3B14, 0xEA1E7629, 0xD43CEC53,
    0xA879D8A7, 0x50F3B14F, 0xA1E7629E, 0x43CEC53D,
    0x879D8A7A, 0x0F3B14F5, 0x1E7629EA, 0x3CEC53D4,
    0x79D8A7A8, 0xF3B14F50, 0xE7629EA1, 0xCEC53D43,
    0x9D8A7A87, 0x3B14F50F, 0x7629EA1E, 0xEC53D43C,
    0xD8A7A879, 0xB14F50F3, 0x629EA1E7, 0xC53D43CE,
    0x8A7A879D, 0x14F50F3B, 0x29EA1E76, 0x53D43CEC,
    0xA7A879D8, 0x4F50F3B1, 0x9EA1E762, 0x3D43CEC5
};

static inline uint32_t hp_sm3_rotl(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

static inline uint32_t hp_sm3_FF(uint32_t x, uint32_t y, uint32_t z, int j)
{
    return (j < 16) ? (x ^ y ^ z) : ((x & y) | (x & z) | (y & z));
}

static inline uint32_t hp_sm3_GG(uint32_t x, uint32_t y, uint32_t z, int j)
{
    return (j < 16) ? (x ^ y ^ z) : ((x & y) | (~x & z));
}

static inline uint32_t hp_sm3_P0(uint32_t x) { return x ^ hp_sm3_rotl(x, 9) ^ hp_sm3_rotl(x, 17); }
static inline uint32_t hp_sm3_P1(uint32_t x) { return x ^ hp_sm3_rotl(x, 15) ^ hp_sm3_rotl(x, 23); }

static void hp_sm3_transform(hp_sm3_ctx *ctx, const uint8_t *data)
{
    uint32_t W[68], W1[64];
    uint32_t A, B, C, D, E, F, G, H, SS1, SS2, TT1, TT2;
    int j;

    for (j = 0; j < 16; j++)
        W[j] = ((uint32_t)data[j*4] << 24) | ((uint32_t)data[j*4+1] << 16) |
               ((uint32_t)data[j*4+2] << 8) | data[j*4+3];
    for (j = 16; j < 68; j++)
        W[j] = hp_sm3_P1(W[j-16] ^ W[j-9] ^ hp_sm3_rotl(W[j-3], 15)) ^
               hp_sm3_rotl(W[j-13], 7) ^ W[j-6];
    for (j = 0; j < 64; j++)
        W1[j] = W[j] ^ W[j+4];

    A = ctx->h[0]; B = ctx->h[1]; C = ctx->h[2]; D = ctx->h[3];
    E = ctx->h[4]; F = ctx->h[5]; G = ctx->h[6]; H = ctx->h[7];

    for (j = 0; j < 64; j++) {
        SS1 = hp_sm3_rotl(hp_sm3_rotl(A, 12) + E + hp_sm3_T[j], 7);
        SS2 = SS1 ^ hp_sm3_rotl(A, 12);
        TT1 = hp_sm3_FF(A, B, C, j) + D + SS2 + W1[j];
        TT2 = hp_sm3_GG(E, F, G, j) + H + SS1 + W[j];
        D = C; C = hp_sm3_rotl(B, 9); B = A; A = TT1;
        H = G; G = hp_sm3_rotl(F, 19); F = E; E = hp_sm3_P0(TT2);
    }

    ctx->h[0] ^= A; ctx->h[1] ^= B; ctx->h[2] ^= C; ctx->h[3] ^= D;
    ctx->h[4] ^= E; ctx->h[5] ^= F; ctx->h[6] ^= G; ctx->h[7] ^= H;
}

void hp_sm3_init(hp_sm3_ctx *ctx)
{
    ctx->h[0] = 0x7380166f; ctx->h[1] = 0x4914b2b9;
    ctx->h[2] = 0x172442d7; ctx->h[3] = 0xda8a0600;
    ctx->h[4] = 0xa96f30bc; ctx->h[5] = 0x163138aa;
    ctx->h[6] = 0xe38dee4d; ctx->h[7] = 0xb0fb0e4e;
    ctx->total = 0;
    memset(ctx->buf, 0, 64);
}

void hp_sm3_update(hp_sm3_ctx *ctx, const uint8_t *data, size_t len)
{
    size_t off = ctx->total % 64;
    ctx->total += len;
    if (off) {
        size_t fill = 64 - off;
        if (len < fill) { memcpy(ctx->buf + off, data, len); return; }
        memcpy(ctx->buf + off, data, fill);
        hp_sm3_transform(ctx, ctx->buf);
        data += fill; len -= fill;
    }
    while (len >= 64) { hp_sm3_transform(ctx, data); data += 64; len -= 64; }
    if (len) memcpy(ctx->buf, data, len);
}

void hp_sm3_final(hp_sm3_ctx *ctx, uint8_t *out)
{
    uint64_t bits = ctx->total * 8;
    size_t off = ctx->total % 64;
    ctx->buf[off++] = 0x80;
    if (off > 56) {
        memset(ctx->buf + off, 0, 64 - off);
        hp_sm3_transform(ctx, ctx->buf);
        off = 0;
    }
    memset(ctx->buf + off, 0, 56 - off);
    for (int i = 0; i < 8; i++)
        ctx->buf[56 + i] = (uint8_t)(bits >> (56 - 8*i));
    hp_sm3_transform(ctx, ctx->buf);
    for (int i = 0; i < 8; i++) {
        out[i*4]   = (uint8_t)(ctx->h[i] >> 24);
        out[i*4+1] = (uint8_t)(ctx->h[i] >> 16);
        out[i*4+2] = (uint8_t)(ctx->h[i] >> 8);
        out[i*4+3] = (uint8_t)(ctx->h[i]);
    }
}


/* ================================================================
 * POMELO v2 (PHC submission by Hongjun Wu)
 * Portable implementation: SSE2, NEON, Altivec/VSX, scalar fallback.
 * Extracted from pom.c (Waffle, 2026).
 * ================================================================ */

#if defined(__SSE2__) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64)))
  #define POM_SSE2 1
  #include <emmintrin.h>
  typedef __m128i pom128_t;
  #define POM_ADD(x, y)       _mm_add_epi64((x), (y))
  #define POM_XOR(x, y)       _mm_xor_si128((x), (y))
  #define POM_OR(x, y)        _mm_or_si128((x), (y))
  #define POM_SHL64(x, n)     _mm_slli_epi64((x), (n))
  #define POM_SHR64(x, n)     _mm_srli_epi64((x), (n))
  #define POM_BYTEL8(x)       _mm_slli_si128((x), 8)
  #define POM_BYTER8(x)       _mm_srli_si128((x), 8)
  #define POM_ZERO()          _mm_setzero_si128()
  static inline unsigned long long pom_getlo64(__m128i x) {
#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
    /* 64-bit-only intrinsic */
    return (unsigned long long)_mm_cvtsi128_si64(x);
#else
    /* i686 / 32-bit Intel: _mm_cvtsi128_si64 is unavailable. _mm_storel_epi64
     * writes the low 8 bytes to memory and is SSE2-portable on every x86. */
    unsigned long long out;
    _mm_storel_epi64((__m128i *)&out, x);
    return out;
#endif
  }
  #define POM_GETLO64(x)      pom_getlo64(x)
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
  #define POM_NEON 1
  #include <arm_neon.h>
  typedef uint64x2_t pom128_t;
  #define POM_ADD(x, y)       vaddq_u64((x), (y))
  #define POM_XOR(x, y)       veorq_u64((x), (y))
  #define POM_OR(x, y)        vorrq_u64((x), (y))
  #define POM_SHL64(x, n)     vshlq_n_u64((x), (n))
  #define POM_SHR64(x, n)     vshrq_n_u64((x), (n))
  static inline pom128_t pom_bytel8(pom128_t x) {
    return vextq_u64(vdupq_n_u64(0), x, 1);
  }
  static inline pom128_t pom_byter8(pom128_t x) {
    return vextq_u64(x, vdupq_n_u64(0), 1);
  }
  #define POM_BYTEL8(x)       pom_bytel8(x)
  #define POM_BYTER8(x)       pom_byter8(x)
  #define POM_ZERO()          vdupq_n_u64(0)
  static inline unsigned long long pom_getlo64(pom128_t x) {
    return vgetq_lane_u64(x, 0);
  }
  #define POM_GETLO64(x)      pom_getlo64(x)
#elif defined(__ALTIVEC__) || defined(__VSX__)
  #define POM_ALTIVEC 1
  #include <altivec.h>
  typedef __vector unsigned long long pom128_t;
  #define POM_ADD(x, y)       vec_add((x), (y))
  #define POM_XOR(x, y)       vec_xor((x), (y))
  #define POM_OR(x, y)        vec_or((x), (y))
  static inline pom128_t pom_shl64(pom128_t x, unsigned int n) {
    pom128_t sv = {n, n}; return vec_sl(x, sv);
  }
  static inline pom128_t pom_shr64(pom128_t x, unsigned int n) {
    pom128_t sv = {n, n}; return vec_sr(x, sv);
  }
  #define POM_SHL64(x, n)     pom_shl64((x), (n))
  #define POM_SHR64(x, n)     pom_shr64((x), (n))
  static inline pom128_t pom_bytel8(pom128_t x) {
    pom128_t zero = {0, 0};
  #ifdef __LITTLE_ENDIAN__
    return vec_sld(x, zero, 8);
  #else
    return vec_sld(zero, x, 8);
  #endif
  }
  static inline pom128_t pom_byter8(pom128_t x) {
    pom128_t zero = {0, 0};
  #ifdef __LITTLE_ENDIAN__
    return vec_sld(zero, x, 8);
  #else
    return vec_sld(x, zero, 8);
  #endif
  }
  #define POM_BYTEL8(x)       pom_bytel8(x)
  #define POM_BYTER8(x)       pom_byter8(x)
  #define POM_ZERO()          ((pom128_t){0, 0})
  static inline unsigned long long pom_getlo64(pom128_t x) {
  #ifdef __LITTLE_ENDIAN__
    return x[0];
  #else
    return x[1];
  #endif
  }
  #define POM_GETLO64(x)      pom_getlo64(x)
#else
  #define POM_SCALAR 1
  typedef struct { unsigned long long lo, hi; } pom128_t;
  static inline pom128_t pom_add(pom128_t x, pom128_t y) {
    pom128_t r; r.lo = x.lo + y.lo; r.hi = x.hi + y.hi; return r;
  }
  static inline pom128_t pom_xor(pom128_t x, pom128_t y) {
    pom128_t r; r.lo = x.lo ^ y.lo; r.hi = x.hi ^ y.hi; return r;
  }
  static inline pom128_t pom_or(pom128_t x, pom128_t y) {
    pom128_t r; r.lo = x.lo | y.lo; r.hi = x.hi | y.hi; return r;
  }
  static inline pom128_t pom_shl64(pom128_t x, int n) {
    pom128_t r; r.lo = x.lo << n; r.hi = x.hi << n; return r;
  }
  static inline pom128_t pom_shr64(pom128_t x, int n) {
    pom128_t r; r.lo = x.lo >> n; r.hi = x.hi >> n; return r;
  }
  static inline pom128_t pom_bytel8(pom128_t x) {
    pom128_t r; r.hi = x.lo; r.lo = 0; return r;
  }
  static inline pom128_t pom_byter8(pom128_t x) {
    pom128_t r; r.lo = x.hi; r.hi = 0; return r;
  }
  #define POM_ADD(x, y)       pom_add((x), (y))
  #define POM_XOR(x, y)       pom_xor((x), (y))
  #define POM_OR(x, y)        pom_or((x), (y))
  #define POM_SHL64(x, n)     pom_shl64((x), (n))
  #define POM_SHR64(x, n)     pom_shr64((x), (n))
  #define POM_BYTEL8(x)       pom_bytel8(x)
  #define POM_BYTER8(x)       pom_byter8(x)
  static inline pom128_t pom_zero(void) {
    pom128_t r; r.lo = r.hi = 0; return r;
  }
  #define POM_ZERO()          pom_zero()
  static inline unsigned long long pom_getlo64(pom128_t x) { return x.lo; }
  #define POM_GETLO64(x)      pom_getlo64(x)
#endif

#define POM_ROTL(x, n) POM_XOR(POM_SHL64((x),(n)), POM_SHR64((x),(64-(n))))

#define POM_F0(i)  { \
    i0 = ((i) - 0*2)  & mask1; \
    i1 = ((i) - 2*2)  & mask1; \
    i2 = ((i) - 3*2)  & mask1; \
    i3 = ((i) - 7*2)  & mask1; \
    i4 = ((i) - 13*2) & mask1; \
    S[i0]   = POM_XOR(POM_ADD(POM_XOR(S[i1],   S[i2]),   S[i3]),   S[i4]); \
    S[i0+1] = POM_XOR(POM_ADD(POM_XOR(S[i1+1], S[i2+1]), S[i3+1]), S[i4+1]); \
    temp = S[i0]; \
    S[i0]   = POM_XOR(POM_BYTEL8(S[i0]),   POM_BYTER8(S[i0+1])); \
    S[i0+1] = POM_XOR(POM_BYTEL8(S[i0+1]), POM_BYTER8(temp)); \
    S[i0]   = POM_ROTL(S[i0],  17); \
    S[i0+1] = POM_ROTL(S[i0+1],17); \
}

#define POM_F(i)  { \
    i0 = ((i) - 0*2)  & mask1; \
    i1 = ((i) - 2*2)  & mask1; \
    i2 = ((i) - 3*2)  & mask1; \
    i3 = ((i) - 7*2)  & mask1; \
    i4 = ((i) - 13*2) & mask1; \
    S[i0]   = POM_ADD(S[i0],POM_XOR(POM_ADD(POM_XOR(S[i1],   S[i2]),   S[i3]),   S[i4])); \
    S[i0+1] = POM_ADD(S[i0+1],POM_XOR(POM_ADD(POM_XOR(S[i1+1], S[i2+1]), S[i3+1]), S[i4+1])); \
    temp = S[i0]; \
    S[i0]   = POM_XOR(POM_BYTEL8(S[i0]),   POM_BYTER8(S[i0+1])); \
    S[i0+1] = POM_XOR(POM_BYTEL8(S[i0+1]), POM_BYTER8(temp)); \
    S[i0]   = POM_ROTL(S[i0],  17); \
    S[i0+1] = POM_ROTL(S[i0+1],17); \
}

#define POM_G(i, random_number)  { \
    index_global = ((random_number >> 16) & mask) << 1; \
    for (j = 0; j < 64; j = j+2) { \
        POM_F(i+j); \
        index_global     = (index_global + 2) & mask1; \
        index_local      = (((i + j) >> 1) - 0x1000 + (random_number & 0x1fff)) & mask; \
        index_local      = index_local << 1; \
        S[i0]            = POM_ADD(S[i0],  POM_SHL64(S[index_local],1)); \
        S[i0+1]          = POM_ADD(S[i0+1],POM_SHL64(S[index_local+1],1)); \
        S[index_local]   = POM_ADD(S[index_local],   POM_SHL64(S[i0],2)); \
        S[index_local+1] = POM_ADD(S[index_local+1], POM_SHL64(S[i0+1],2)); \
        S[i0]            = POM_ADD(S[i0],  POM_SHL64(S[index_global],1)); \
        S[i0+1]          = POM_ADD(S[i0+1],POM_SHL64(S[index_global+1],1)); \
        S[index_global]  = POM_ADD(S[index_global],  POM_SHL64(S[i0],3)); \
        S[index_global+1]= POM_ADD(S[index_global+1],POM_SHL64(S[i0+1],3)); \
        random_number   += (random_number << 2); \
        random_number    = (random_number << 19) ^ (random_number >> 45) ^ 3141592653589793238ULL; \
    } \
}

#define POM_H(i, random_number)  { \
    index_global = ((random_number >> 16) & mask) << 1; \
    for (j = 0; j < 64; j = j+2) { \
        POM_F(i+j); \
        index_global     = (index_global + 2) & mask1; \
        index_local      = (((i + j) >> 1) - 0x1000 + (random_number & 0x1fff)) & mask; \
        index_local      = index_local << 1; \
        S[i0]            = POM_ADD(S[i0],  POM_SHL64(S[index_local],1)); \
        S[i0+1]          = POM_ADD(S[i0+1],POM_SHL64(S[index_local+1],1)); \
        S[index_local]   = POM_ADD(S[index_local],   POM_SHL64(S[i0],2)); \
        S[index_local+1] = POM_ADD(S[index_local+1], POM_SHL64(S[i0+1],2)); \
        S[i0]            = POM_ADD(S[i0],  POM_SHL64(S[index_global],1)); \
        S[i0+1]          = POM_ADD(S[i0+1],POM_SHL64(S[index_global+1],1)); \
        S[index_global]  = POM_ADD(S[index_global],  POM_SHL64(S[i0],3)); \
        S[index_global+1]= POM_ADD(S[index_global+1],POM_SHL64(S[i0+1],3)); \
        random_number  = POM_GETLO64(S[i3]); \
    } \
}

int pomelo_hash(void *out, size_t outlen, const void *in, size_t inlen,
        const void *salt, size_t saltlen,
        unsigned int t_cost, unsigned int m_cost)
{
  unsigned long long i, j;
  pom128_t temp;
  unsigned long long i0, i1, i2, i3, i4;
  pom128_t S[4096];
  unsigned long long random_number, index_global, index_local;
  unsigned long long state_size, mask, mask1;

  if (inlen > 256 || saltlen > 64 || outlen > 256 ||
      inlen < 0 || saltlen < 0 || outlen < 0) return 1;

  state_size = 1ULL << (13 + m_cost);
  mask  = (1ULL << (8 + m_cost)) - 1;
  mask1 = (1ULL << (9 + m_cost)) - 1;

  for (i = 0; i < inlen; i++)
    ((unsigned char *) S)[i] = ((unsigned char *) in)[i];
  for (i = 0; i < saltlen; i++)
    ((unsigned char *) S)[inlen + i] = ((unsigned char *) salt)[i];
  for (i = inlen + saltlen; i < 384; i++)
    ((unsigned char *) S)[i] = 0;
  ((unsigned char *) S)[384] = inlen & 0xff;
  ((unsigned char *) S)[385] = (inlen >> 8) & 0xff;
  ((unsigned char *) S)[386] = saltlen;
  ((unsigned char *) S)[387] = outlen & 0xff;
  ((unsigned char *) S)[388] = (outlen >> 8) & 0xff;
  ((unsigned char *) S)[389] = 0;
  ((unsigned char *) S)[390] = 0;
  ((unsigned char *) S)[391] = 0;
  ((unsigned char *) S)[392] = 1;
  ((unsigned char *) S)[393] = 1;
  for (i = 394; i < 416; i++)
    ((unsigned char *) S)[i] = ((unsigned char *) S)[i - 1] + ((unsigned char *) S)[i - 2];

  for (i = 13 * 2; i < (1ULL << (9 + m_cost)); i = i + 2)
    POM_F0(i);

  random_number = 123456789ULL;
  for (i = 0; i < (1ULL << (8 + m_cost + t_cost)); i = i + 64)
    POM_G(i, random_number);

  for (i = 1ULL << (8 + m_cost + t_cost);
       i < (1ULL << (9 + m_cost + t_cost)); i = i + 64)
    POM_H(i, random_number);

  for (i = 0; i < (1ULL << (9 + m_cost)); i = i + 2)
    POM_F(i);

  memcpy(out, ((unsigned char *) S) + state_size - outlen, outlen);
  return 0;
}

static void mdc2_body_blk(unsigned char h[8], unsigned char hh[8],
			   const unsigned char blk[8])
{
	DES_key_schedule ks;
	unsigned char out1[8], out2[8];
	int j;
	h[0] = (h[0] & 0x9f) | 0x40;
	hh[0] = (hh[0] & 0x9f) | 0x20;
	DES_set_odd_parity((DES_cblock *)h);
	DES_set_key_unchecked((DES_cblock *)h, &ks);
	DES_ecb_encrypt((const_DES_cblock *)blk, (DES_cblock *)out1, &ks, DES_ENCRYPT);
	DES_set_odd_parity((DES_cblock *)hh);
	DES_set_key_unchecked((DES_cblock *)hh, &ks);
	DES_ecb_encrypt((const_DES_cblock *)blk, (DES_cblock *)out2, &ks, DES_ENCRYPT);
	for (j = 0; j < 8; j++) { out1[j] ^= blk[j]; out2[j] ^= blk[j]; }
	memcpy(h, out1, 4); memcpy(h + 4, out2 + 4, 4);
	memcpy(hh, out2, 4); memcpy(hh + 4, out1 + 4, 4);
}
static unsigned char *hxp_mdc2_raw(const unsigned char *d, size_t n, unsigned char *md)
{
	unsigned char h[8], hh[8], block[8];
	size_t i;
	unsigned int num;
	memset(h, 0x52, 8);
	memset(hh, 0x25, 8);
	for (i = 0; i + 8 <= n; i += 8)
		mdc2_body_blk(h, hh, d + i);
	num = n - i;
	/* Final (pad_type=1): process partial block zero-padded */
	if (num > 0) {
		memset(block, 0, 8);
		memcpy(block, d + i, num);
		mdc2_body_blk(h, hh, block);
	}
	memcpy(md, h, 8);
	memcpy(md + 8, hh, 8);
	return md;
}

/* ---- libsph: one uniform init/update/close triple per primitive ---- */

#define SPH(HX, SPHN)                                                        \
static void hxp_##HX(const unsigned char *p, int n,                           \
                    const unsigned char *s, int sl, unsigned char *d)        \
{                                                                            \
    sph_##SPHN##_context c;                                                  \
    (void)s; (void)sl;                                                       \
    sph_##SPHN##_init(&c);                                                   \
    sph_##SPHN(&c, p, (size_t)n);                                            \
    sph_##SPHN##_close(&c, d);                                               \
}

SPH(blake224, blake224)   SPH(blake256, blake256)
SPH(blake384, blake384)   SPH(blake512, blake512)
SPH(bmw224, bmw224)       SPH(bmw256, bmw256)
SPH(bmw384, bmw384)       SPH(bmw512, bmw512)
SPH(cube224, cubehash224) SPH(cube256, cubehash256)
SPH(cube384, cubehash384) SPH(cube512, cubehash512)
SPH(echo224, echo224)     SPH(echo256, echo256)
SPH(echo384, echo384)     SPH(echo512, echo512)
SPH(fugue224, fugue224)   SPH(fugue256, fugue256)
SPH(fugue384, fugue384)   SPH(fugue512, fugue512)
SPH(groestl224, groestl224) SPH(groestl256, groestl256)
SPH(groestl384, groestl384) SPH(groestl512, groestl512)
SPH(hamsi224, hamsi224)   SPH(hamsi256, hamsi256)
SPH(hamsi384, hamsi384)   SPH(hamsi512, hamsi512)
SPH(jh224, jh224)         SPH(jh256, jh256)
SPH(jh384, jh384)         SPH(jh512, jh512)
SPH(keccak224, keccak224) SPH(keccak256, keccak256)
SPH(keccak384, keccak384) SPH(keccak512, keccak512)
SPH(luffa224, luffa224)   SPH(luffa256, luffa256)
SPH(luffa384, luffa384)   SPH(luffa512, luffa512)
SPH(shabal224, shabal224) SPH(shabal256, shabal256)
SPH(shabal384, shabal384) SPH(shabal512, shabal512)
SPH(shavite224, shavite224) SPH(shavite256, shavite256)
SPH(shavite384, shavite384) SPH(shavite512, shavite512)
SPH(simd224, simd224)     SPH(simd256, simd256)
SPH(simd384, simd384)     SPH(simd512, simd512)
SPH(skein224, skein224)   SPH(skein256, skein256)
SPH(skein384, skein384)   SPH(skein512, skein512)
SPH(md2, md2)             SPH(panama, panama)
SPH(radiogatun32, radiogatun32) SPH(radiogatun64, radiogatun64)
SPH(ripemd, ripemd)       SPH(rmd128, ripemd128)
SPH(rmd160, ripemd160)     SPH(md4, md4)             SPH(md5, md5)
SPH(sha0, sha0)           SPH(sha224, sha224)
SPH(sha384, sha384)       SPH(sha512, sha512)
SPH(tiger, tiger)         SPH(tiger2, tiger2)
SPH(wrl, whirlpool)       SPH(wrl0, whirlpool0)
SPH(wrl1, whirlpool1)

/* The bare HAVAL names are the 3-pass variants, as mdxfind's own
 * JOB_HAV128HEXSALT arm shows: sph_haval128_3. */
SPH(hav128, haval128_3)   SPH(hav128_4, haval128_4)
SPH(hav128_5, haval128_5)
SPH(hav160_3, haval160_3) SPH(hav160_4, haval160_4)
SPH(hav160_5, haval160_5)
SPH(hav192_3, haval192_3) SPH(hav192_4, haval192_4)
SPH(hav192_5, haval192_5)
SPH(hav224_3, haval224_3) SPH(hav224_4, haval224_4)
SPH(hav224_5, haval224_5)
SPH(hav256, haval256_3)   SPH(hav256_4, haval256_4)
SPH(hav256_5, haval256_5)

/* ---- librhash: one call, selected by algorithm id ---- */

#define RH(HX, ID)                                                           \
static void hxp_##HX(const unsigned char *p, int n,                           \
                    const unsigned char *s, int sl, unsigned char *d)        \
{                                                                            \
    (void)s; (void)sl;                                                       \
    rhash_msg(ID, p, (size_t)n, d);                                          \
}

RH(has160, RHASH_HAS160)     RH(tth, RHASH_TTH)
RH(ed2k, RHASH_ED2K)         RH(aich, RHASH_AICH)
RH(gost, RHASH_GOST)         RH(gost_crypto, RHASH_GOST_CRYPTOPRO)
RH(sne128, RHASH_SNEFRU128)  RH(sne256, RHASH_SNEFRU256)
RH(edon256, RHASH_EDONR256)  RH(edon512, RHASH_EDONR512)
RH(sha3_224, RHASH_SHA3_224) RH(sha3_256, RHASH_SHA3_256)
RH(sha3_384, RHASH_SHA3_384) RH(sha3_512, RHASH_SHA3_512)

/* ---- libmhash: the two RIPEMD widths libsph does not carry ---- */

#define MH(HX, ID)                                                           \
static void hxp_##HX(const unsigned char *p, int n,                           \
                    const unsigned char *s, int sl, unsigned char *d)        \
{                                                                            \
    MHASH td;                                                                \
    (void)s; (void)sl;                                                       \
    td = mhash_init(ID);                                                     \
    if (td == MHASH_FAILED) {                                                \
        fprintf(stderr, "%s:%d: mhash_init(%s) failed\n",\
                __FILE__, __LINE__, #ID);   \
        exit(1);                                                             \
    }                                                                        \
    mhash(td, p, (mutils_word32)n);                                          \
    mhash_deinit(td, d);                                                     \
}

MH(rmd256, MHASH_RIPEMD256)  MH(rmd320, MHASH_RIPEMD320)

/* ---- md6: one function, the digest width is an argument ---- */

#define MD6B(HX, BITS)                                                       \
static void hxp_##HX(const unsigned char *p, int n,                           \
                    const unsigned char *s, int sl, unsigned char *d)        \
{                                                                            \
    (void)s; (void)sl;                                                       \
    md6_hash(BITS, (unsigned char *)p, (uint64_t)n * 8, d);                  \
}

/* JOB_MD6 enters with i = 128, so the bare name is the 128-bit width. */
MD6B(md6, 128)      MD6B(md6128, 128)
MD6B(md6256, 256)   MD6B(md6512, 512)

/* ---- GOST R 34.11-2012 (Streebog) ----
 *
 * gost2012_32 and gost2012_64 are what mdxfind itself calls, and they are
 * already exported from gosthash/gost2012.a.  Calling them rather than
 * driving streebog_init/update/final here settles the byte order by
 * construction: the bundled Saarinen implementation reverses its output,
 * and a reimplementation that got that wrong would produce digests nothing
 * else in the suite emits.  No header declares them, hence the externs. */

extern void gost2012_32(void *data, size_t len, void *hash);
extern void gost2012_64(void *data, size_t len, void *hash);

#define STB(HX, FN)                                                          \
static void hxp_##HX(const unsigned char *p, int n,                           \
                    const unsigned char *s, int sl, unsigned char *d)        \
{                                                                            \
    (void)s; (void)sl;                                                       \
    FN((void *)p, (size_t)n, d);                                             \
}

STB(gost2012_32, gost2012_32)  STB(gost2012_64, gost2012_64)
STB(streebog_32, gost2012_32)  STB(streebog_64, gost2012_64)

/* MySQL pre-4.1 OLD_PASSWORD.  Skips spaces and tabs, and yields two
 * 31-bit halves printed as 16 hex characters -- 8 bytes decoded. */
static void hxp_mysql3(const unsigned char *p, int n,
                      const unsigned char *s, int sl, unsigned char *d)
{
    unsigned int nr = 1345345333u, nr2 = 0x12345671u, add = 7, tmp;
    unsigned char ch;
    char buf[20];
    int  i;

    (void)s; (void)sl;
    for (i = 0; i < n; i++) {
        ch = p[i];
        if (ch == ' ' || ch == '\t') continue;
        tmp = ch;
        nr  ^= (((nr & 63) + add) * tmp) + ((nr << 8) & 0xffffffffu);
        nr2 += ((nr2 << 8) & 0xffffffffu) ^ nr;
        add += tmp;
    }
    snprintf(buf, sizeof(buf), "%08x%08x", nr & 0x7fffffffu, nr2 & 0x7fffffffu);
    for (i = 0; i < 8; i++) {
        unsigned v;
        sscanf(buf + i * 2, "%2x", &v);
        d[i] = (unsigned char)v;
    }
}

/* ---- the code above this line that is not already bridge-shaped ---- */

#define HXP(HX)                                                              \
static void hxp_##HX(const unsigned char *p, int n,                          \
                     const unsigned char *s, int sl, unsigned char *d)

HXP(blake2b512) { (void)s; (void)sl; blake2b_hash(d, 64, p, n); }
HXP(blake2b256) { (void)s; (void)sl; blake2b_hash(d, 32, p, n); }
HXP(blake2s256) { (void)s; (void)sl; blake2s(d, 32, p, n, NULL, 0); }
HXP(mdc2)       { (void)s; (void)sl; hxp_mdc2_raw(p, (size_t)n, d); }
HXP(sm3)
{
    hp_sm3_ctx c;
    (void)s; (void)sl;
    hp_sm3_init(&c); hp_sm3_update(&c, p, (size_t)n); hp_sm3_final(&c, d);
}

/* The salt, when given, is the seed in hex; without one the seed is 0.  The
 * digest is big-endian, as mdxfind and hashpipe print it. */
HXP(murmur64a)
{
    uint64_t seed = 0, h;
    int i;
    for (i = 0; i < sl; i++) {
        unsigned char c = s[i];
        seed <<= 4;
        if (c >= '0' && c <= '9')      seed |= c - '0';
        else if (c >= 'a' && c <= 'f') seed |= c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') seed |= c - 'A' + 10;
    }
    h = murmur64a(p, n, seed);
    for (i = 0; i < 8; i++) d[i] = (unsigned char)(h >> (56 - i * 8));
}

/* LAN Manager: upper-case the ASCII letters, cut to 14 bytes, and use each
 * 7-byte half as a DES key. */
HXP(lm)
{
    static const char magic[] = "KGS!@#$%";
    unsigned char up[14], k[8];
    DES_key_schedule ks;
    int i, h;
    (void)s; (void)sl;
    memset(up, 0, sizeof(up));
    for (i = 0; i < n && i < 14; i++)
        up[i] = (p[i] >= 'a' && p[i] <= 'z') ? p[i] - 32 : p[i];
    for (h = 0; h < 2; h++) {
        const unsigned char *u = up + 7 * h;
        k[0] = u[0];
        for (i = 1; i < 7; i++) k[i] = (unsigned char)((u[i - 1] << (8 - i)) | (u[i] >> i));
        k[7] = (unsigned char)(u[6] << 1);
        DES_set_odd_parity((DES_cblock *)k);
        DES_set_key_unchecked((const_DES_cblock *)k, &ks);
        DES_ecb_encrypt((const_DES_cblock *)magic, (DES_cblock *)(d + 8 * h), &ks, DES_ENCRYPT);
    }
}

/* ---- HMAC ----
 *
 * hmac_x(MESSAGE, KEY): the second operand is the key. */
static void hxp_hmac(hx_bridge_fn h, int blk, int dl,
                     const unsigned char *msg, int ml,
                     const unsigned char *key, int kl, unsigned char *d)
{
    unsigned char *kb = malloc((size_t)2 * blk + dl + ml), *b = kb + blk;
    int i;

    if (kb == NULL) {
        fprintf(stderr, "%s:%d: malloc(%d) for HMAC failed\n", __FILE__, __LINE__,
                2 * blk + dl + ml);
        exit(1);
    }
    memset(kb, 0, (size_t)blk);
    if (kl > blk) h(key, kl, NULL, 0, kb);
    else if (kl > 0) memcpy(kb, key, (size_t)kl);
    for (i = 0; i < blk; i++) b[i] = kb[i] ^ 0x36;
    if (ml > 0) memcpy(b + blk, msg, (size_t)ml);
    h(b, blk + ml, NULL, 0, d);
    for (i = 0; i < blk; i++) b[i] = kb[i] ^ 0x5c;
    memcpy(b + blk, d, (size_t)dl);
    h(b, blk + dl, NULL, 0, d);
    free(kb);
}
#define HM(HX, BLK, DL) \
HXP(hmac_##HX) { hxp_hmac(hxp_##HX, BLK, DL, p, n, s, sl, d); }

HM(md2, 16, 16)      HM(md4, 64, 16)      HM(md5, 64, 16)
HM(sha224, 64, 28)   HM(sha384, 128, 48)  HM(sha512, 128, 64)
HM(rmd128, 64, 16)   HM(rmd160, 64, 20)

/* the HMAC-HAVAL types are the 3-pass forms */
#define hxp_hav160 hxp_hav160_3
#define hxp_hav192 hxp_hav192_3
#define hxp_hav224 hxp_hav224_3
HM(hav128, 128, 16)  HM(hav160, 128, 20)  HM(hav192, 128, 24)
HM(hav224, 128, 28)  HM(hav256, 128, 32)

/* e828 is the one HMAC whose FIRST operand is the key: hx.8 writes it
 * hmac_blake2s(pass, salt) and mdxfind keys it with the password. */
HXP(hmac_blake2s) { hxp_hmac(hxp_blake2s256, 64, 32, s, sl, p, n, d); }

/* gost2012_32 and gost2012_64 return the library's byte order, the reverse
 * of the standard's.  The stored form keeps it, but the key hash and the
 * inner hash must go back in the standard order. */
static void hxp_reverse(unsigned char *d, int n)
{
    int i;
    for (i = 0; i < n / 2; i++) {
        unsigned char t = d[i]; d[i] = d[n - 1 - i]; d[n - 1 - i] = t;
    }
}
HXP(sb256std) { hxp_gost2012_32(p, n, s, sl, d); hxp_reverse(d, 32); }
HXP(sb512std) { hxp_gost2012_64(p, n, s, sl, d); hxp_reverse(d, 64); }
HXP(hmac_streebog256)
{ hxp_hmac(hxp_sb256std, 64, 32, p, n, s, sl, d); hxp_reverse(d, 32); }
HXP(hmac_streebog512)
{ hxp_hmac(hxp_sb512std, 64, 64, p, n, s, sl, d); hxp_reverse(d, 64); }

/* mdxfind makes these with mhash, whose block sizes and byte orders are its
 * own, so they are made with mhash here too. */
#define HMH(HX, ID, DL)                                                      \
HXP(HX)                                                                      \
{                                                                            \
    MHASH td = mhash_hmac_init(ID, (void *)(s ? s : (const unsigned char *)""), \
                               sl, mhash_get_hash_pblock(ID));               \
    unsigned char *o;                                                        \
    if (td == MHASH_FAILED) {                                                \
        fprintf(stderr, "%s:%d: mhash_hmac_init(%s) failed\n",               \
                __FILE__, __LINE__, #ID);                                    \
        exit(1);                                                             \
    }                                                                        \
    mhash(td, p, (mutils_word32)n);                                          \
    o = mhash_hmac_end(td);                                                  \
    if (o == NULL) {                                                         \
        fprintf(stderr, "%s:%d: mhash_hmac_end(%s) failed\n",                \
                __FILE__, __LINE__, #ID);                                    \
        exit(1);                                                             \
    }                                                                        \
    memcpy(d, o, DL);                                                        \
    free(o);                                                                 \
}
HMH(hmac_wrl, MHASH_WHIRLPOOL, 64)
HMH(hmac_rmd256, MHASH_RIPEMD256, 32)   HMH(hmac_rmd320, MHASH_RIPEMD320, 40)
HMH(hmac_tiger128, MHASH_TIGER128, 16)  HMH(hmac_tiger160, MHASH_TIGER160, 20)
HMH(hmac_tiger192, MHASH_TIGER192, 24)  HMH(hmac_gost, MHASH_GOST, 32)
HMH(hmac_sne128, MHASH_SNEFRU128, 16)   HMH(hmac_sne256, MHASH_SNEFRU256, 32)

/* ---- the table ---- */

#define R(HX, LEN) { #HX, hxp_##HX, LEN }

static const struct { const char *name; hx_bridge_fn fn; int dlen; } Hx_types[] = {
    R(blake224,28), R(blake256,32), R(blake384,48), R(blake512,64),
    R(bmw224,28),   R(bmw256,32),   R(bmw384,48),   R(bmw512,64),
    R(cube224,28),  R(cube256,32),  R(cube384,48),  R(cube512,64),
    R(echo224,28),  R(echo256,32),  R(echo384,48),  R(echo512,64),
    R(fugue224,28), R(fugue256,32), R(fugue384,48), R(fugue512,64),
    R(groestl224,28), R(groestl256,32), R(groestl384,48), R(groestl512,64),
    R(hamsi224,28), R(hamsi256,32), R(hamsi384,48), R(hamsi512,64),
    R(jh224,28),    R(jh256,32),    R(jh384,48),    R(jh512,64),
    R(keccak224,28),R(keccak256,32),R(keccak384,48),R(keccak512,64),
    R(luffa224,28), R(luffa256,32), R(luffa384,48), R(luffa512,64),
    R(shabal224,28),R(shabal256,32),R(shabal384,48),R(shabal512,64),
    R(shavite224,28),R(shavite256,32),R(shavite384,48),R(shavite512,64),
    R(simd224,28),  R(simd256,32),  R(simd384,48),  R(simd512,64),
    R(skein224,28), R(skein256,32), R(skein384,48), R(skein512,64),
    R(md2,16),      R(panama,32),
    R(radiogatun32,16), R(radiogatun64,32),
    R(ripemd,16),   R(rmd128,16),   R(rmd160,20),
    R(rmd256,32),   R(rmd320,40),
    R(sha0,20),     R(sha224,28),   R(sha384,48),
    R(tiger,24),    R(tiger2,24),
    R(wrl,64),      R(wrl0,64),     R(wrl1,64),
    R(hav128,16),   R(hav128_4,16), R(hav128_5,16),
    R(hav160_3,20), R(hav160_4,20), R(hav160_5,20),
    R(hav192_3,24), R(hav192_4,24), R(hav192_5,24),
    R(hav224_3,28), R(hav224_4,28), R(hav224_5,28),
    R(hav256,32),   R(hav256_4,32), R(hav256_5,32),
    R(has160,20),   R(tth,24),      R(ed2k,16),     R(aich,20),
    R(gost,32),     R(gost_crypto,32),
    R(sne128,16),   R(sne256,32),
    R(edon256,32),  R(edon512,64),
    R(sha3_224,28), R(sha3_256,32), R(sha3_384,48), R(sha3_512,64),
    R(sm3,32),      R(blake2s256,32), R(mdc2,16),
    R(md6,16),      R(md6128,16),   R(md6256,32),   R(md6512,64),
    R(gost2012_32,32), R(gost2012_64,64),
    R(streebog_32,32), R(streebog_64,64),
    R(lm,16),       R(mysql3,8),    R(murmur64a,8),
    R(blake2b512,64), R(blake2b256,32),
    R(hmac_md2,16),    R(hmac_md4,16),    R(hmac_md5,16),
    R(hmac_sha224,28), R(hmac_sha384,48), R(hmac_sha512,64),
    R(hmac_rmd128,16), R(hmac_rmd160,20), R(hmac_rmd256,32), R(hmac_rmd320,40),
    R(hmac_hav128,16), R(hmac_hav160,20), R(hmac_hav192,24),
    R(hmac_hav224,28), R(hmac_hav256,32),
    R(hmac_tiger128,16), R(hmac_tiger160,20), R(hmac_tiger192,24),
    R(hmac_sne128,16), R(hmac_sne256,32), R(hmac_gost,32), R(hmac_wrl,64),
    R(hmac_blake2s,32), R(hmac_streebog256,32), R(hmac_streebog512,64),
};

/* Call once, before any expression is compiled: hx_compile resolves a name
 * to a table entry at compile time.  A name hx_func.c already carries is
 * left alone. */
void hx_types_register(void)
{
    size_t i;

    rhash_library_init();
    for (i = 0; i < sizeof(Hx_types) / sizeof(Hx_types[0]); i++)
        hx_func_register(Hx_types[i].name, hx_bridge_hash, Hx_types[i].dlen,
                         Hx_types[i].fn, Hx_types[i].dlen,
                         ROLE_CAP_BIN | ROLE_CAP_HEX | ROLE_CAP_B64 |
                         ROLE_CAP_UC, ROLE_HEX);
}

#undef R
#undef HXP
#undef SPH
#undef RH
#undef MH
#undef MD6B
#undef STB
#undef HM
#undef HMH

#endif /* HX_TYPES_H */
