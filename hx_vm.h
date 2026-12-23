/*
 * hx_vm.h - bytecode VM types for the hx hash expression language
 *
 * Execution model: AST is compiled to a flat instruction stream once,
 * then the VM runs it per-password.  Function pointers and variable
 * slot indices are resolved at compile time.
 *
 * Values are byte strings (hash outputs, concatenations, literals)
 * or integers (loop counters).  All string data is bump-allocated
 * from a per-password arena that resets between runs.
 *
 * $Revision: 1.28 $
 *
 * $Log: hx_vm.h,v $
 * Revision 1.28  2026/12/23 20:12:49  dlr
 * HXCV_NCR, the convert() option bit of the "ncr" token.
 *
 * Revision 1.27  2026/12/18 21:43:22  dlr
 * Log text: dated entries.
 *
 * Revision 1.26  2026/12/18 06:24:05  dlr
 * hx convert: euctw, euc_jis_2004 and shift_jis_2004. euctw is CNS 11643 in EUC-TW as glibc and GNU libiconv read it where they agree: planes 1-7 and 15 in four bytes (49,575 codes, 30,713 outside the BMP), plane 1 in four bytes as in two, C2C2 refused. euc_jis_2004 and shift_jis_2004 are JIS X 0213:2004; each of its 25 two-code-point characters decodes to the pair, and the pair encodes to its one code. Producer tables carry the EUC-TW four-byte codes (tw4 dumps, every 8E A1-B0 xx yy) and the JIS X 0213 pair encodes (pair dumps); an EUC-TW table with no tw4 dump, or a JIS X 0213 table with no pair dump, is not carried. A large encode-exception list is stored as its difference from the closest large list stored whole (kind 4: no exception here); cv_pt_enc1 reads both, and edcmp fp_pt merges them back, so no table fingerprint changes. valid() is checked under "null" where a producer table decodes leniently by default with no lenient decode carried, as valid() reads only the strict decode. iconv names EUC-TW, CSEUCTW, EUC-JIS-2004, EUC-JISX0213, SHIFT_JIS-2004, SHIFT_JISX0213. ptcmp and ednames_producers resolve such a table under "null"; iconv_names.py reads the registry from hx -l. 1516 producer tables (from 1459), 122 editions; encode exceptions 275,755; hx_conv_tables.h 41.1 MB (from 30.6), hx 22.5 MB (17.8), hashpipe 28.1 MB (23.4), mdxfind 32.9 MB (28.2). Verified: check.sh full --all, every step passes but proof-diff (the known e874, e914, e995 and u4737 baseline); ptcmp 1960 tables and 1998 full-space dumps (106 EUC-TW four-byte, 77 pair), 0 differences; ednames_producers 160,874 and ednames 9,686, 0 failures; tablecmp PASS; hashpipe -T 1069 passed; edcmp -f fingerprints of all 1968 tables identical with the lists stored whole and as differences; hx and hashpipe -X byte-identical over every table; iconv_names.py 0 failures.
 *
 * Revision 1.25  2026/12/16 10:17:42  dlr
 * hx convert: producer editions carry their measured lenient decode and best fit (2026-12-15). With no token a producer edition does what the producer does by default: Java, ICU, Oracle, PHP and MySQL decode leniently, Oracle, PHP and MySQL substitute on encode, all others are strict; null and fail are always strict; keep gives the measured lenient decode and bestfit the measured best fit, a compile error where none was measured, also where the edition uses hx own table. A field the builds of one edition disagree on is null. encodes() and roundtrip() follow the producer default, valid() stays strict. New token ignore drops what cannot be converted (iconv -c), on hx own tables and the Windows editions; a compile error on a producer edition. New uord(x), the scalar value of the first character. charsets() loops clear a producer refusal at each iteration (OP_ITER), so hx -L labels every table also when emit() is inside an if. Verified: check.sh full, every step passes but proof-diff, which holds only the expected e874, e914, e995 and u4737 changes; ptcmp 1658 tables and 1266 full-space dumps, every strict, lenient and best-fit field, 0 differences; hashpipe -T 1069 passed.
 *
 * Revision 1.24  2026/12/14 15:42:39  dlr
 * hx: valid(), encodes() and roundtrip() resolve their encoding names once per VM (a per-arena memo of id/variant and built instructions, keyed by copies of the names; no lock: one VM, one thread), not on every call -- each call walked the whole registry, folding case. An encode-comparison loop over 63,488 characters x 10 tables: 3.04 s to 0.17 s, output identical. cv_arg_str removed (unused). Verified: check.sh full PASS (hashpipe -T 1069 passed; proof identical to baseline).
 *
 * Revision 1.23  2026/12/14 15:24:07  dlr
 * hx: encodes(x, a, b), the encode counterpart of valid(): true when convert(x, a, b) is not null (a substitute counts; a producer table that writes nothing counts), false only on a refusal. chr(n, w, "be") big-endian ("le" the default). A producer refusal silences the next emit() in a charsets() loop only when it comes from the program's own convert() (OP_CONVERT), never from valid()/roundtrip()/encodes()'s test conversion (pt_null), so an else branch can name the refusing tables. hx_func_count is counted from the table, never by hand: the hand count lagged chr/uchr and left lm_cp866 and lm_cp869 unreachable. Verified: check.sh full PASS twice (ptcmp 677 tables + 342 full-space dumps re-proved, 0 differences; tablecmp PASS; hashpipe -T 1069 passed; proof identical to baseline).
 *
 * Revision 1.22  2026/12/14 07:12:11  dlr
 * hx convert: a producer edition's refusal is a null result, never a substitute the producer did not write (2026-12-13): an unmappable character with no producer default character is null (was hx's ?), a refused decode is null under any token (was keep/latin1/fffd; only "null" now applies to a producer source). A charsets() loop emits nothing for an iteration a producer refused. Every charsets() loop, groups included, emits each distinct value once (was patterns only). charsets() patterns name a table for Windows' editions first, so a value Windows writes carries Windows' label. hx -L: each distinct value once, after every table label that wrote it. Verified: check.sh full PASS (ptcmp 677 tables + 342 full-space dumps re-proved, 0 differences; tablecmp PASS; ednames 9,686, ednames_producers 55,709, 0 failures; h8rt, edcmp 0 wrong; hashpipe -T 1069 passed; proof identical to baseline).
 *
 * Revision 1.21  2026/12/14 06:00:47  dlr
 * hx: charsets() loops leave out tables that cannot do the loop's conversions, with one compile-time note (count and first reason; hx -b lists every table left out); a loop with none left is a compile error; explicit name lists and single names keep their compile error. The filter reuses the compiler's own convert()/valid()/roundtrip() checks, so every program that compiled before compiles to the same bytecode. Verification: check.sh quick|full [--all]; proved.tsv records each table proved (fingerprints of the table's generated bytes, its dump and the conversion code), so unchanged tables are not compared again and each skip is counted; name checks and hx -b run in-process (edcmp -b); build.sh reuses make's binaries. quick 49 s, full 78 s on an unchanged tree. Verified: check.sh full --all PASS (ptcmp 677 tables + 342 full-space dumps, 0 differences; tablecmp PASS; ednames 9,686 and ednames_producers 55,709, 0 failures; h8rt, edcmp 0 wrong; hashpipe -T 1069 passed; proof identical to baseline).
 *
 * Revision 1.20  2026/12/14 01:14:57  dlr
 * hx convert: producer editions and hx -l. The measured tables of GNU libiconv (1.7-1.19.1), glibc (2.19-2.35), Java (8-26, and 21+ with jdk.charset.GB18030=2000 as java/21-gb2000), Python (3.4-3.14), ICU (74-78, macOS icucore), musl (1.1.24-1.2.6), BSD Citrus (macOS 14, 26, FreeBSD 13.2) and the WHATWG Encoding Standard are editions: family@producer/edition, by name, alias or version range, 40 editions, 507 tables after de-duplication by strict fingerprint. Strict decode and encode only; a producer encode substitute (musl *, FreeBSD ?) is that edition's default character; crash and non-UTF-8 fields are refused. hx -l [pattern|name|family#fp] lists every encoding: name, fingerprint, groups, editions with the same table, and every accepted spelling. Verified: ptcmp 676 tables, every dump line, 0 differences; ednames_producers 55,709 spellings x directions, 0 failures; Windows ednames and tablecmp pass; the full proof identical to the pre-edition baseline; hashpipe -T 1069 passed.
 *
 * Revision 1.19  2026/12/13 17:25:48  dlr
 * hx convert: charset editions. Names take a producer and edition (cp1252@windows/xp, cp1252@windows/10.0.19045) or a table fingerprint (cp1252#fp); without a producer a name is hx's own table, the Windows 10 one. Editions resolve by name, alias or version range (10.0 and 10.0.19045 and later are the 10 edition); a producer whose editions differ on the page is an error listing them. Encoding names fold ASCII case, hyphen, underscore and space; every iconv alias is accepted. charsets() takes family@*, *@producer[/edition], *@std, *@* and producers. Windows 95, 98, XP, 7, 8.1, 10, 11 and 11 IoT measured with wincpdump (kernel32 MultiByteToWideChar/WideCharToMultiByte); 10 = 11 = 11 IoT = the base tables, both directions, strict and best-fit; 95 has no strict encode. OP_CONVERT carries fvar/tvar, 0 for the base table, so every stable id is unchanged. Verified: ednames 8750 spellings x directions, 0 failures; h8rt 0 wrong; the full proof identical to the pre-change baseline; hashpipe -T 1069 passed.
 *
 * Revision 1.18  2026/12/03 00:06:05  dlr
 * Compact the arena at loop back-edges, and shrink it after a run. A loop that grows a value, such as d = d . f(x), leaves every earlier copy of d dead in the arena, and nothing was reclaimed until the password finished, so memory grew with the square of the iteration count. A user-defined type looping once per character of the candidate, as STATICCRYPT does, needed 198 MB for a 1,000-byte line and 782 MB for 2,000; a run over a length-sorted wordlist reached its longest lines on every thread at once and stopped with "hx: arena alloc failed (268435456 bytes)". On a taken backward jump, once the arena has overflowed in this run, hx_vm_compact copies the live values, the variables, the stack below sp and the captured emits, into one fresh block of four times their size and frees the rest. Values that point outside the arena are copied too, which is harmless. Loops that never overflow the first 256 KB block are untouched. hx_arena_reset now drops a block over HX_ARENA_KEEP, 16 MB, back to 256 KB, so one long line no longer pins a large block on its thread for the rest of the run. Measured on STATICCRYPT: the largest arena block is 2.2 MB at 2,000 bytes, 8.8 MB at 8,000 and 22 MB at 20,000. Results are unchanged: all 6,244 known STATICCRYPT pairs verify, byte-identical to the previous build; five loop expressions that compact hundreds of times each (aliases, nested loops, emit) give identical output; mdxfind finds the same 6,244 hashes with 1,500 to 20,000-byte lines in the wordlist, and -z output of an emit() loop type is byte-identical. Also adds the Revision and Log keywords.
 *
 */

#ifndef HX_VM_H
#define HX_VM_H

#include <stdint.h>
#include <stdio.h>
#include "hx_ast.h"

/* ---- arena: bump allocator, reset per password ----
 * Every pointer it returns stays valid until the next reset: when the current
 * block is full a new, larger block is started and the full one is kept on
 * `old` (never realloc()ed, which moved every value already handed out).
 * Reset frees the old blocks and keeps the newest, largest one, unless it is
 * over HX_ARENA_KEEP, when it goes back to HX_ARENA_SIZE.  Inside a run the
 * VM compacts live values into a fresh block at loop back-edges once the
 * arena has overflowed (hx_vm.c), so a growing loop is not quadratic. */

#define HX_ARENA_SIZE  (256 * 1024)   /* 256 KB default */
#define HX_ARENA_KEEP  (16 * 1024 * 1024) /* reset shrinks a bigger block back */

typedef struct hx_arena_blk hx_arena_blk;

typedef struct hx_emits hx_emits;

typedef struct {
	char *buf;
	int   used;
	int   cap;
	hx_arena_blk *old;   /* full blocks still holding live values */
	hx_emits *emits;     /* non-NULL: emit() collects here instead of writing
	                      * stdout (hx_vm.capture); set by hx_vm_run */
	struct hx_seen *seen;/* non-NULL: emit() drops a value it already emitted
	                      * in this run (hx_program.emit_dedup) */
	int   refused;       /* a producer table refused the last convert(): the
	                      * next emit() in a charsets() loop writes nothing */
	struct hx_cv_memo *cvm; /* valid()/encodes()/roundtrip(): their encoding
	                      * names resolved once per VM, not per call */
	int   ncvm, capcvm;
	int   pt_null;       /* a producer table refused, in any caller of the
	                      * conversion; only the program's own convert()
	                      * (OP_CONVERT) turns it into refused, so valid()
	                      * and roundtrip() never silence an emit() */
} hx_arena;

/* the values emit() has written in one run, as malloc'd copies */
typedef struct hx_seen {
	char **v;
	int   *len;
	char **lab;          /* hx -L: every label that emitted v[i], comma-joined */
	int    n, cap;
} hx_seen;

extern int hx_emit_all_labels;   /* hx -L */
void hx_emit_flush(hx_seen *s);

void  hx_arena_init(hx_arena *a, int cap);
char *hx_arena_alloc(hx_arena *a, int size);
void  hx_arena_reset(hx_arena *a);
void  hx_arena_free(hx_arena *a);
void  hx_cv_memo_free(hx_arena *a);

/* ---- values ---- */

typedef struct {
	char   *data;       /* points into arena, string table, or input */
	int     len;
	int64_t ival;       /* valid when is_int=1 */
	uint8_t is_int;
} hx_val;

/*
 * ---- output-role enum ----
 *
 * Each call site selects one of five output roles via the function-name
 * suffix (`_bin`, `_hex`, `_b64`, `_mcf`, `_uc`).  The bare name (no suffix)
 * resolves to the function's `default_role` — typically ROLE_HEX for
 * digests/HMAC/KDF, ROLE_MCF for crypt-family built-ins (bcrypt, yescrypt).
 *
 * Per spec hx.1 §2.4 rev 1.5:
 *   ROLE_BIN — raw key material (bytes the algorithm derives)
 *   ROLE_HEX — lowercase hex of ROLE_BIN
 *   ROLE_B64 — RFC 4648 base64 (with `=` padding) of ROLE_BIN
 *   ROLE_MCF — full Modular Crypt Format string (crypt families only)
 *
 * Functions advertise which roles they support via `supported_roles`
 * (bitmask of ROLE_CAP_*).  Applying an unsupported suffix is a
 * compile-time error.  ROLE_DEFAULT is always allowed and dispatches
 * to the function's default_role internally.
 */
enum hx_role {
	ROLE_DEFAULT = 0,   /* no suffix — use entry->default_role */
	ROLE_BIN     = 1,
	ROLE_HEX     = 2,
	ROLE_B64     = 3,
	ROLE_MCF     = 4,
	ROLE_UC      = 5,   /* uppercase hex */
};

#define ROLE_CAP_BIN  (1u << ROLE_BIN)
#define ROLE_CAP_HEX  (1u << ROLE_HEX)
#define ROLE_CAP_B64  (1u << ROLE_B64)
#define ROLE_CAP_MCF  (1u << ROLE_MCF)
#define ROLE_CAP_UC   (1u << ROLE_UC)

/* ---- hash function registry ---- */

typedef struct hx_func_entry hx_func_entry;

/*
 * Hash function signature.
 * self:        pointer to this entry (for bridge functions to access ctx)
 * args/nargs:  input arguments (popped from stack)
 * result:      output value (caller provides; data from arena)
 * arena:       arena for allocating result data
 * role:        one of enum hx_role.  ROLE_DEFAULT means "use the
 *              function's default form"; ROLE_BIN/HEX/B64/MCF are the
 *              explicit forms requested via the `_bin/_hex/_b64/_mcf`
 *              suffix.  Each fn maps ROLE_DEFAULT to its canonical role
 *              (for digests/HMAC/KDF that's ROLE_HEX; for bcrypt/yescrypt
 *              it's ROLE_MCF).
 */
typedef void (*hx_hashfn)(hx_func_entry *self, hx_val *args, int nargs,
                          hx_val *result, hx_arena *arena, uint8_t role);

/*
 * Bridge function type: hashpipe's compute_* signature.
 * (pass, passlen, salt, saltlen, dest)
 */
typedef void (*hx_bridge_fn)(const unsigned char *pass, int passlen,
                             const unsigned char *salt, int saltlen,
                             unsigned char *dest);

struct hx_func_entry {
	const char  *name;       /* canonical name, e.g. "md5" */
	hx_hashfn    fn;
	int           max_out;   /* max output bytes (binary form) */
	/* bridge fields — used by hx_bridge_hash() for hashpipe integration */
	hx_bridge_fn  bridge;    /* hashpipe compute_* function, or NULL */
	int           bridge_bytes; /* digest size in bytes */
	/* role-capability metadata (see enum hx_role) */
	uint8_t       supported_roles; /* bitmask: ROLE_CAP_BIN|HEX|B64|MCF|UC */
	uint8_t       default_role;    /* ROLE_HEX, ROLE_MCF, or ROLE_DEFAULT */
};

/* Dynamic registry */
#define HX_MAX_FUNCS 1200
extern hx_func_entry hx_func_table[];
extern int           hx_func_count;

void hx_func_register(const char *name, hx_hashfn fn, int max_out,
                       hx_bridge_fn bridge, int bridge_bytes,
                       uint8_t supported_roles, uint8_t default_role);

/* Bridge wrapper: hashpipe compute_* → hx function */
void hx_bridge_hash(hx_func_entry *self, hx_val *args, int nargs,
                    hx_val *result, hx_arena *arena, uint8_t role);

hx_func_entry *hx_func_lookup(const char *name);
/* Argument count a call to fe must have: lo..hi, hi -1 = no upper bound. */
void hx_func_arity(const hx_func_entry *fe, int *lo, int *hi);

/* ---- opcodes ---- */

enum {
	OP_PUSH_VAR,    /* operand: slot index           → push var[slot]     */
	OP_PUSH_STR,    /* operand: string table index    → push constant     */
	OP_PUSH_INT,    /* operand: int64_t               → push integer      */
	OP_STORE,       /* operand: slot index     top →  store in var[slot]  */
	OP_CALL,        /* operand: func_entry*, nargs, binary                */
	OP_CONCAT,      /*                     a, b →  a.b                   */
	OP_HALT,        /* result = stack top                                 */
	OP_JUMP,        /* operand: addr                                      */
	OP_INC,         /* operand: slot index     var[slot]++               */
	OP_JUMP_LE,     /* operand: addr     a, b → jump if a <= b          */
	OP_JUMP_LT,     /* operand: addr     a, b → jump if a <  b          */
	OP_JUMP_GT,     /* operand: addr     a, b → jump if a >  b          */
	OP_JUMP_GE,     /* operand: addr     a, b → jump if a >= b          */
	OP_JUMP_EQ,     /* operand: addr     a, b → jump if a == b (string) */
	OP_JUMP_NE,     /* operand: addr     a, b → jump if a != b (string) */
	OP_DUP,         /* duplicate stack top                                */
	OP_POP,         /* discard stack top                                  */
	OP_CONVERT,     /* operand: conv {from,to,policy,premap}  x → x'     */
	OP_ITER,        /* no operand, no stack effect: one iteration of an   */
	                /* unrolled charsets() loop begins (clears a refusal) */
	                /* appended last: the numbering of the opcodes above  */
	                /* is serialized into codegen/hx_specs_data.c         */
};

/*
 * ---- OP_CONVERT: one instruction for every conversion ----
 *
 * hx-functions.md section 18.  Decode the input from `from`, apply `premap`,
 * encode into `to`.  `from` and `to` index one registry of charsets (text:
 * bytes <-> code points) and transfer encodings (bytes <-> ASCII text).  The
 * legacy conversion functions (utf16le, zext16, from_cp1252, hex, base64, ...)
 * are compiler aliases that emit this instruction; convert() exposes it.
 *
 * The registry numbers are serialized into the generated catalog, which is
 * regenerated on every build, but append new entries anyway.
 */
enum hx_conv_id {
	HXE_NONE = 0,
	/* charsets */
	HXE_UTF8, HXE_UTF16LE, HXE_UTF16BE, HXE_UTF7, HXE_LATIN1,
	HXE_CP1252, HXE_CP1251, HXE_CP37,
	/* transfer encodings */
	HXE_RAW, HXE_HEX, HXE_BASE64, HXE_BASE64URL, HXE_BASE32,
	HXE_CRYPT64, HXE_CRYPT64BE, HXE_BCRYPT64,
	/* phase 2: KOI8 and the remaining Windows code pages (section 18.3) */
	HXE_KOI8R, HXE_KOI8U,
	HXE_CP874, HXE_CP932, HXE_CP936, HXE_CP949, HXE_CP950,
	HXE_CP1250, HXE_CP1253, HXE_CP1254, HXE_CP1255, HXE_CP1256,
	HXE_CP1257, HXE_CP1258, HXE_CP1361,
	HXE_CP437, HXE_CP737, HXE_CP775, HXE_CP850, HXE_CP852, HXE_CP855,
	HXE_CP857, HXE_CP858, HXE_CP860, HXE_CP861, HXE_CP862, HXE_CP863,
	HXE_CP864, HXE_CP865, HXE_CP866, HXE_CP869,
	HXE_CP20866, HXE_CP21866, HXE_CP28591,
	HXE_CP1047, HXE_CP1140, HXE_CP1148, HXE_CP10000,
	/* phase 3 */
	HXE_LOWBYTE16,     /* encode only: the low byte of each UTF-16 unit */
	/* phase 4b: the remaining Windows pages (cpdump2) */
	HXE_CP500, HXE_CP708, HXE_CP720, HXE_CP875, HXE_CP1026, HXE_CP1141,
	HXE_CP1142, HXE_CP1143, HXE_CP1144, HXE_CP1145, HXE_CP1146, HXE_CP1147,
	HXE_CP1149, HXE_CP10001, HXE_CP10002, HXE_CP10003, HXE_CP10004,
	HXE_CP10005, HXE_CP10006, HXE_CP10007, HXE_CP10008, HXE_CP10010,
	HXE_CP10017, HXE_CP10021, HXE_CP10029, HXE_CP10079, HXE_CP10081,
	HXE_CP10082, HXE_CP20127, HXE_CP28592, HXE_CP28593, HXE_CP28594,
	HXE_CP28595, HXE_CP28596, HXE_CP28597, HXE_CP28598, HXE_CP28599,
	HXE_CP28603, HXE_CP28605,
	/* phase 4b: standard single-byte charsets, in hx_conv_tables.h SB order */
	HXE_SB_ISO8859_2, HXE_SB_ISO8859_3, HXE_SB_ISO8859_4, HXE_SB_ISO8859_5,
	HXE_SB_ISO8859_6, HXE_SB_ISO8859_7, HXE_SB_ISO8859_8, HXE_SB_ISO8859_9,
	HXE_SB_ISO8859_10, HXE_SB_ISO8859_11, HXE_SB_ISO8859_13,
	HXE_SB_ISO8859_14, HXE_SB_ISO8859_15, HXE_SB_ISO8859_16,
	HXE_SB_MAC_ROMAN, HXE_SB_MAC_CYRILLIC, HXE_SB_MAC_GREEK,
	HXE_SB_MAC_TURKISH, HXE_SB_MAC_CENTEURO, HXE_SB_MAC_ICELANDIC,
	HXE_SB_MAC_CROATIAN, HXE_SB_MAC_ROMANIAN, HXE_SB_MAC_ARABIC,
	HXE_SB_MAC_HEBREW, HXE_SB_MAC_THAI, HXE_SB_ADOBE_SYMBOL,
	HXE_SB_ADOBE_STANDARD, HXE_SB_JIS_X0201, HXE_SB_KZ1048, HXE_SB_VISCII,
	HXE_SB_HP_ROMAN8, HXE_SB_DEC_MCS, HXE_SB_ATASCII, HXE_SB_PETSCII,
	HXE_SB_PETSCII_SHIFTED, HXE_SB_ASCII, HXE_SB_CP864_IBMGRAPH,
	/* phase 4b: multi-byte charsets, in hx_conv_tables.h MB order */
	HXE_MB_SHIFT_JIS, HXE_MB_EUC_JP, HXE_MB_EUC_KR, HXE_MB_GB2312, HXE_MB_GB18030,
	HXE_MB_SHIFT_JIS_WEB, HXE_MB_EUC_JP_WEB, HXE_MB_EUC_KR_WEB, HXE_MB_BIG5_WEB,
	HXE_MB_GB18030_WEB, HXE_MB_GBK_WEB, HXE_MB_GSM0338, HXE_MB_T61,
	HXE_MB_EUC_JP_C1, HXE_MB_EUC_KR_C1,
	HXE_ISO2022JP, HXE_ISO2022JP_WEB,   /* stateful; the euc_jp tables */
	/* phase 4b: the remaining Unicode forms */
	HXE_UTF32LE, HXE_UTF32BE, HXE_UTF32, HXE_UTF16, HXE_CESU8,
	/* multi-byte charsets added after the rest: hxt_mb_* index
	 * HXE_MB_EUC_KR_C1 - HXE_MB_FIRST + 1 on, in hx_conv_tables.h MB order */
	HXE_MB_EUCTW, HXE_MB_EUC_JIS_2004, HXE_MB_SHIFT_JIS_2004,
	HXE_COUNT
};

#define HXE_KIND_CHARSET  1
#define HXE_KIND_TRANSFER 2
#define HXE_SB_FIRST HXE_SB_ISO8859_2   /* hx_conv_tables.h hxt_sb_* index 0 */
#define HXE_MB_FIRST HXE_MB_SHIFT_JIS   /* hx_conv_tables.h hxt_mb_* index 0 */
/* the hxt_mb_* index of a multi-byte charset (hxe_reg mb, not ISO-2022-JP) */
#define HXE_MBIX(id) ((id) >= HXE_MB_EUCTW ? (id) - HXE_MB_EUCTW + HXE_MB_EUC_KR_C1 - HXE_MB_FIRST + 1 \
                                           : (id) - HXE_MB_FIRST)

/* policy bits (section 18.4, plus the transfer-encoding format tokens).
 * Every group's default is 0, so naming a default token compiles to the same
 * instruction as naming none. */
#define HXCV_ILL_MASK    0x0003  /* ill-formed utf8 source: */
#define HXCV_ILL_KEEP    0x0000  /*   keep (default)        */
#define HXCV_ILL_NULL    0x0001  /*   null                  */
#define HXCV_ILL_LATIN1  0x0002  /*   latin1                */
#define HXCV_ILL_FFFD    0x0003  /*   fffd                  */
#define HXCV_SUR_MASK    0x000c  /* lone surrogate, utf16 source: */
#define HXCV_SUR_FFFD    0x0000  /*   fffd (default)              */
#define HXCV_SUR_Q       0x0004  /*   q                           */
#define HXCV_SUR_CESU    0x0008  /*   cesu                        */
#define HXCV_BESTFIT     0x0010  /* encode: strict (default) / bestfit */
#define HXCV_FAIL        0x0020  /* unmappable: default (default) / fail */
#define HXCV_UC          0x0040  /* hex target: uppercase */
#define HXCV_NOPAD       0x0080  /* base64/base64url/base32: no '=' padding */
#define HXCV_LENIENT     0x0100  /* hex/base64 source: fromhex()/frombase64()'s
                                  * decoding, never null (hx-support/phase2) */
#define HXCV_GLYPHS      0x0200  /* OEM cpNNN source: 0x00-0x1F and 0x7F decode
                                  * to their glyphs (MB_USEGLYPHCHARS) */
#define HXCV_IGNORE      0x0400  /* drop what cannot be converted: an ill-formed
                                  * or undefined source unit, a lone surrogate,
                                  * an unmappable character (iconv -c) */
#define HXCV_NCR         0x0800  /* unmappable: "&#N;", N decimal: the UTF-16 unit
                                  * in hx's and Windows' cpNNN, else the code point */

/* premap tokens (sections 18.5, 18.5a): 0 = none.  On transfer encodings
 * (bytes) only LOWER, UPPER, REV and ROT13 apply. */
#define HXPM_NONE      0
#define HXPM_LOWER     1   /* bytes: ASCII; characters: Unicode 18.0.0 simple */
#define HXPM_UPPER     2
#define HXPM_REV       3   /* bytes, or characters by the section 3 model */
#define HXPM_ROT13     4   /* ASCII letters only, in either domain */
#define HXPM_LOWER_WIN 5   /* Windows CharLowerW, BMP */
#define HXPM_UPPER_WIN 6   /* Windows CharUpperW, BMP */
#define HXPM_UPPER_OEM 7   /* Windows RtlUpcaseUnicodeToOemN, OEM cpNNN targets */
#define HXPM_LOWER_FULL 8  /* Unicode 18.0.0 full mapping (SpecialCasing), */
#define HXPM_UPPER_FULL 9  /*   with Final_Sigma, no language conditions   */
#define HXPM_NFC       10  /* UAX #15, Unicode 18.0.0 */
#define HXPM_NFD       11
#define HXPM_NFKC      12
#define HXPM_NFKD      13
#define HXPM_NFD_HFS   14  /* HFS+ decomposition (TN1150), as a real volume does */


/* ---- instruction ---- */

typedef struct {
	uint8_t op;
	union {
		int          slot;      /* PUSH_VAR, STORE, INC */
		int          stridx;    /* PUSH_STR */
		int64_t      ival;      /* PUSH_INT */
		int          addr;      /* JUMP, JUMP_LE/LT/GT/GE, JUMP_EQ, JUMP_NE */
		struct {
			hx_func_entry *entry;
			int            nargs;
			uint8_t        role;   /* enum hx_role */
		} call;
		struct {
			uint8_t        from;   /* enum hx_conv_id */
			uint8_t        to;     /* enum hx_conv_id */
			uint8_t        premap; /* HXPM_* */
			uint16_t       policy; /* HXCV_* bits */
			/* the table variant of from and to: 0 is hx's own table
			 * (every program before editions), v > 0 a producer
			 * edition's table (hx_conv_tables.h hxt_var[v]), named
			 * family@producer/edition (hx-functions.md, charset
			 * naming); nothing hashes or compares a 0 differently */
			uint16_t       fvar, tvar;
		} conv;                 /* CONVERT */
	} u;
} hx_inst;

/* ---- compiled program ---- */

typedef struct {
	hx_inst *code;
	int      ncode;

	/* string constant table */
	char   **strings;
	int     *strlens;
	int      nstrings;

	/* variable slots: 0=pass, 1=salt, 2=salt2, 3=pepper, 4+=user */
	char   **varnames;
	int      nvars;

	int      max_stack;     /* estimated max stack depth */
	int      has_emit;      /* 1 if program contains emit() calls */
	int      text_loop;     /* 1 if a for ... in loop over encodings was
	                         * unrolled (hx-functions.md 19.1): CPU only */
	int      uses_groups;   /* 1 if a loop iterates a charsets() group,
	                         * whose members grow (hx-functions.md 19.4b) */
	int      emit_dedup;    /* 1 if a loop iterates producer editions
	                         * (charsets("cp932@*")): each run emits each
	                         * distinct value once */
} hx_program;

/* ---- built-in variable slots ---- */

#define HX_SLOT_PASS    0
#define HX_SLOT_SALT    1
#define HX_SLOT_SALT2   2
#define HX_SLOT_PEPPER  3
#define HX_SLOT_USERID  4
#define HX_SLOT_USERVARS 5  /* first user-defined variable slot */

/* ---- compiler (AST → bytecode) ---- */

hx_program *hx_compile(hx_node *ast);
void        hx_program_free(hx_program *prog);
void        hx_program_dump(hx_program *prog);  /* debug */

/* ---- VM ---- */

/*
 * Run the compiled program with the given inputs.
 * Returns the result string (allocated from arena).
 * The caller must use/copy the result before the next hx_vm_run
 * call, as the arena is reset.
 */
typedef struct {
	hx_program *prog;
	hx_arena    arena;
	hx_val     *stack;
	int         stack_cap;
	hx_val     *vars;       /* variable slots */
	hx_inst    *code;       /* what runs: prog->code, or its fused copy */
	hx_inst    *owncode;    /* the fused copy (hx_vm_free frees it), or NULL */
	/* capture = 1 (set after hx_vm_init): emit() does not write stdout; each
	 * run collects what it emits in emits.v[0 .. emits.n-1], valid until the
	 * next run.  A value is collected in the text one-argument emit() would
	 * print: as is when every byte is 0x20-0x7e, else lowercase hex.  This
	 * is how mdxfind and hashpipe run a user type (hx-functions.md 19,
	 * decision 2: each emitted value is one candidate digest). */
	int         capture;
	struct hx_emits {
		hx_val *v;
		int     n, cap;
	} emits;
	hx_seen     seen;       /* emit_dedup: what this run has emitted */
} hx_vm;

/* 1 (default): hx_vm_init fuses adjacent conversions (hx_convert_fuse) in
 * its own copy of the code.  The tests set 0 to run the unfused program. */
extern int hx_vm_fuse;

void    hx_vm_init(hx_vm *vm, hx_program *prog);
hx_val  hx_vm_run(hx_vm *vm, const char *pass, int passlen,
                   const char *salt, int saltlen,
                   const char *salt2, int salt2len,
                   const char *pepper, int pepperlen,
                   const char *user, int userlen);
void    hx_vm_free(hx_vm *vm);

/* ---- OP_CONVERT support (hx_func.c) ---- */

/* Registry lookups: id from name (0 if unknown), name and kind from id.
 * A name is family[@producer[/edition]] or family#fingerprint; lookup gives
 * the family's id, resolve the id and the table variant too (0 with the
 * reason from hx_conv_unknown when the name does not resolve), and canon
 * the spelling a program stores: hx's family name, or family#<16 hex of the
 * table's fingerprint> for a producer edition's table. */
int         hx_conv_lookup(const char *name);
int         hx_conv_resolve(const char *name, int *var);
void        hx_conv_canon(const char *name, char *buf, int cap);
void        hx_conv_unknown(const char *name, char *buf, int cap);
const char *hx_conv_name(int id);
int         hx_conv_kind(int id);

/*
 * Build a CONVERT instruction from convert()'s string arguments: from, to and
 * any tokens.  Returns 0 and fills *ip, or -1 with a message in err naming
 * the offending token.
 */
int hx_convert_build(const char *from, const char *to,
                     const char *const *tokens, int ntokens,
                     hx_inst *ip, char *err, int errcap);

/* Compiler aliases: a named function that compiles to OP_CONVERT.  Returns 1
 * and fills *ip when name is one. */
int hx_convert_alias_inst(const char *name, hx_inst *ip);

/*
 * The legacy function a CONVERT instruction is identical to (utf16le, zext16,
 * from_cp1252, hex, ...), or NULL when it has none.  The stable shared id
 * hashes such an instruction exactly as that function's OP_CALL (nargs 1,
 * role 0), so no existing id moves.
 */
const char *hx_convert_legacy_name(const hx_inst *ip);

/*
 * Fusion (hx-functions.md 18.7): replace each pair of adjacent CONVERTs whose
 * composition is exactly one CONVERT by that one, in place, and return the
 * new instruction count.  names (may be NULL) is the parallel call-name
 * array, shifted with the code.  Jump targets are renumbered; an instruction
 * that is a jump target is never fused into the one before it.  Used by the
 * VM (hx_vm_init) and the dedup comparator, never by the compiler: the
 * stable shared id hashes the program before fusion.
 */
int hx_convert_fuse(hx_inst *code, const char **names, int n);

/* "cp1252->utf8 [bestfit,fail] premap=none"; an edition's table is named
 * family#<fingerprint prefix>, so the stable id hashes the table itself */
void hx_convert_describe(const hx_inst *ip, char *buf, int cap);

/* "cp1252@windows/95|98 -> utf8": every producer edition whose table each
 * side is.  Returns 0 (and writes nothing) when neither side has one. */
int hx_convert_qualified(const hx_inst *ip, char *buf, int cap);

/* Execute: *out = convert(*in).  A null result is an empty string. */
void hx_convert_run(const hx_inst *ip, const hx_val *in, hx_val *out,
                    hx_arena *arena);

/* charsets(group), hx-functions.md 19.1: the members of a named group in
 * order, NULL-terminated, or NULL for an unknown group (hx_func.c). */
const char *const *hx_charsets(const char *group);

/* charsets("family@producer/edition") with '*' for the family, the producer
 * or the edition, or "producers" for the producer group: one name per
 * distinct table, malloc'd and NULL-terminated (free each name and the
 * array), or NULL with the reason in err. */
char **hx_charsets_match(const char *pat, char *err, int errcap);

/* hx -l [arg]: the tables, one tab-separated line each (canonical name,
 * fingerprint, charsets() groups, other editions, spellings); all of them,
 * or those of a charsets() group or pattern, family#fp, or one name.
 * Returns the exit status: 1, with convert()'s compile error on stderr, for
 * an argument that does not resolve (hx_func.c). */
int hx_list(const char *arg, FILE *f);

/* "Unicode 18.0.0 ..." and the table sources, for hx -V (hx_func.c). */
const char *hx_build_facts(void);

/* ---- high-level entry point (from hx.c) ---- */

hx_program *hx_compile_expr(const char *expr, const char *script_file);

/* hx_compile_expr_trapped: compile an expression as hx_compile_expr does, but
 * a parse or compile error returns NULL, after its diagnostic, instead of
 * ending the process.  The userdef loader uses it so that one broken stanza
 * is reported with its name and file, the rest of the file is still read,
 * and every broken stanza appears in one pass.  hx_compile_die() is how
 * every compile and parse error ends: it returns to the trapped caller when
 * there is one, and exits 1 otherwise. */
hx_program *hx_compile_expr_trapped(const char *expr);

/* Set by hx -b: a charsets() loop names, on stderr, each table it leaves out
 * because the table cannot do the loop's conversions (hx_compile.c lv_keep). */
extern int  hx_compile_list_left_out;
void        hx_compile_die(void);

/* Diagnostics emitted by the lexer/parser; see hx.c. Reset to 0 before a
 * compile and test after it to detect an expression that lexed with errors
 * yet still produced a program. */
extern int hx_diag_count;

#endif /* HX_VM_H */
