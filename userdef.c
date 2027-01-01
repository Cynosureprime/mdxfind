/*
 * userdef.c - user-defined hash type loader for mdxfind (Milestone 1)
 *
 * $Revision: 1.19 $
 * $Log: userdef.c,v $
 * Revision 1.19  2027/01/01 21:31:13  dlr
 * The trial that measures the digest of a user type retries with a setting string when an empty salt gives nothing, so yescrypt(pass, salt), gost_yescrypt, bsdicrypt and cmiyc can be used in a user type.
 *
 * Revision 1.18  2026/12/16 10:17:42  dlr
 * userdef: a stanza whose compile raised a diagnostic is reported even though the compile returned NULL. Verified: check.sh full, every step passes but proof-diff, which holds only the expected e874, e914, e995 and u4737 changes; ptcmp 1658 tables and 1266 full-space dumps, every strict, lenient and best-fit field, 0 differences; hashpipe -T 1069 passed.
 *
 * Revision 1.17  2026/11/26 20:57:20  dlr
 * Refuse charsets() in a user type, naming the stanza, file and line. A charsets() group gains members as encodings are added, so a user type built on one would change meaning; a user type names its encodings in an explicit list, which still works. Verified: a stanza using charsets("windows") is reported and the run refused, the same loop over an explicit list loads; 25 stable ids identical; hashpipe -T 1064 passed, 0 failed; userdef round trip PASS.
 *
 * Revision 1.16  2026/11/26 19:50:22  dlr
 * A compile or parse error no longer ends the process from inside the compiler when the caller can handle it. Every one of the compiler error exits now goes through hx_compile_die(), which returns to a trapped caller and exits 1 otherwise; hx_compile_expr_trapped() compiles with that trap set, and the lexer brace depth is reset at every compile so a parse that failed inside braces cannot affect the next one. The userdef loader compiles with the trap, so a broken stanza reaches its existing report naming the stanza, file and line, the rest of the file is still read, and every broken stanza is reported in one pass before the run is refused, as that design states; before, the first unknown function or syntax error exited at once with a bare hx:1 message and hid the rest. The standalone hx and every catalog compile behave exactly as before. Verified: a file with two broken stanzas reports both by name in mdxfind and hashpipe; hx error output unchanged; hashpipe -T 1064 passed, 0 failed; 25 stable ids identical; 4,295,447 phase-4a conformance checks pass, including 28 compile-error rows; mdindex selftest passes.
 *
 * Revision 1.15  2026/11/26 19:41:27  dlr
 * hx text programs (phase 4a). for v in ("cp1252", ...) { } and for v in charsets("group") { } are unrolled at compile time over registry names; inside the body the variable may only be a convert() source or target, an encoding of valid() or roundtrip(), or an emit() label, so every conversion keeps static operands and identity, fusion, dedup and the stable id are unchanged. charsets() groups come from one table (all, windows, oem, iso8859, mac, ebcdic, cjk, unicode). if t is true when t is not empty, compiling exactly as t != "". valid(x, cs) and roundtrip(x, a, b) return "1" or "". emit(x, label, ...) writes the labels and the value separated by tabs, each field as $HEX[...] unless it is printable ASCII and does not begin with $HEX[; one-argument emit(x) is unchanged. The VM gains a capture mode in which emit() collects its values; in mdxfind and hashpipe user types every emitted value is one candidate digest for the password, compared at x01. Text programs are CPU-only, with the planner naming why. Verified: golden corpus, 25 stable ids, dedup verdicts, GPU eligibility (705 of 969), the 565 cores and the C mirror unchanged; hashpipe -T 1064 passed, 0 failed; 4,295,447 conformance checks pass; five test user types with emit() crack 53 of 53 in mdxfind and verify 53 of 53 in hashpipe.
 *
 * Revision 1.14  2026/11/26 16:17:57  dlr
 * hx convert phase 1: add OP_CONVERT (from, to, policy, premap) and the convert() function, with a registry of charsets (utf8, utf16le, utf16be, utf7, latin1, cp1252, cp1251) and transfer encodings (raw, hex, base64, base64url, base32, crypt64, crypt64be, bcrypt64), string-literal arguments only, and compile errors for unknown names, repeated token groups, inapplicable tokens and charset/transfer mixing. utf16le, utf16be, utf7, zext16, from_cp1252, from_cp1251, hex, base64, phpass_encode and cisco4_encode now compile to OP_CONVERT; new aliases cp1252_to_utf8, cp1251_to_utf8, latin1_to_utf8, utf8_to_latin1. ebcdic, fromhex and frombase64 stay ordinary calls: their outputs differ from every convert parameter choice. Verified: a 69,932-input golden corpus through 26 legacy expressions is byte-identical before and after; all 25 userdef stable shared ids unchanged; dedup verdicts identical over 1,015 expressions; GPU plan eligibility unchanged (705 of 969 catalog rows) and the 565 generated cores byte-identical; hashpipe -T 1064 passed, 0 failed.
 *
 * Revision 1.13  2026/11/20 05:22:13  dlr
 * Generic hx walker stage 1c: user-defined types run on the GPU through the generated walker. A user type is served when it takes no salt or user, declares no stored form, and its result is the hex of its final digest; rounds past x01 re-run the whole program on the previous round's hex text, keeping its case, as the userdef CPU arm does. The selected user type's status line says whether it runs on the GPU, or why not, in place of the former not-yet-enabled line. Verified: the C mirror agrees for 529 of 529 cores, including 10 user cores whose later rounds are checked against the hx VM re-running the program, and a planted case defect is caught in exactly the 8 case-sensitive ones; the 519 catalog cores are byte-identical; on dev3 (M2 Max, Metal) and gp1 (Tahiti, OpenCL) 10 user types match -G none at x01 and x02 and deeper with rules, a -n mask and a mixed run with a catalog type, except one type whose kernel the Tahiti compiler crashes on, which is FATAL there as for any such kernel.
 *
 * Revision 1.12  2026/10/20 12:12:01  dlr
 * Split an explicit-path entry point out of userdef_load. userdef_load_file takes the path outright and userdef_load keeps its MDXFIND_CACHE derivation by calling it, so mdxfind and hashpipe are unchanged. mdindex -C needs this: a search path for a file that decides what an index means is the wrong shape, and a second parser in mdindex would be a second behaviour over the same file format. The named argument distinguishes a file the operator asked for, where failing to open it returns -1 and the caller can refuse, from the derived path, where absence still means no user types and is not an error. Verified: mdxfind -z -m u47 and hashpipe both still load and compute from MDXFIND_CACHE userdef.txt after the split.
 *
 * Revision 1.11  2026/08/31 02:54:53  dlr
 * An unknown key in userdef.txt is now a WARNING, not an error. It was counted in userdef_errors, which gates the refusal to run, so the moment a newer key appeared in a shared userdef.txt an older binary printed unknown key ignored (forward-compat) and then refused to run and exited 1, processing NOTHING at all rather than skipping the affected type. The two halves of that message contradict each other. The practical effect is that every future key addition becomes a fleet-wide outage that arrives with CONFIG propagation rather than with the deploy, which is exactly backwards: the config is the easy thing to distribute. Found by the contest session when the new form key reached a host still running 1.116, and confirmed here against mdxfind 1.549 and hashpipe 1.116, both of which refuse every input whenever MDXFIND_CACHE points at a file carrying the key. Unknown keys are now tallied separately and reported at the end of the load so they stay visible without being fatal. This does not repair binaries built before it; those must still be updated ahead of any config that uses a new key.
 *
 * Revision 1.10  2026/08/31 02:07:28  dlr
 * Add an optional stored-form declaration to userdef.txt, and the split and build routines that consume it. A user-defined type's hx expression says how the digest is COMPUTED and nothing about how it is STORED, and the two differ often enough to matter: KoreLogic's bwtdt stores an 8-hex salt immediately followed by its 32-hex digest in one 40-character field, so the salt never reached the salt slot and the type could not verify its own hashes however it was selected. The new form key reuses hx's concatenation notation so the two read alike, for example salt(8) . digest(32), and supports quoted literals for leading characters, trailing characters and separators, plus optional widths so a field may be variable. At most one variable-width field is allowed per form, because with two the boundary is not determined by the text; the loader refuses rather than guessing. A malformed form is a hard skip rather than a silent ignore, since the type would otherwise load and then fail to read its own hashes, which is the quiet failure this declaration exists to remove. The parsed form is printed in the load report, because a form that parsed but was never mentioned is indistinguishable from one that was dropped. userdef_form_build is the inverse of the split and exists because a form governs OUTPUT as well as input: a found line must come back in the shape it was read, or the emitting tool's output is not accepted by the consuming one. Expect the grammar to grow.
 *
 * Revision 1.9  2026/08/22 12:38:43  dlr
 * Make a userdef parse error fatal, after the complete read. Previously a bad stanza was reported only under -Y verbose and then skipped, so a normal run silently continued with fewer types than the file declares, and the run looked healthy. Every rejection path now reports unconditionally via a new UD_ERR macro, increments a counter, and the load exits 1 once the WHOLE file has been read - so a single pass shows every broken stanza instead of making the user fix and re-run one typo at a time. Also closes a worse hole: the hx lexer catch-all PRINTS an unknown character and then drops it, so md5(md5($p)) lexed as md5(md5(p)), compiled, and registered a hash type that was silently not what was written - the only signal was a diagnostic scrolling past. New global hx_diag_count, defined in hx.c and declared in hx_vm.h, is incremented by the lexer catch-all and by yyerror; the userdef loader resets it before hx_compile_expr and rejects any stanza whose expression produced a diagnostic even when a program came back. hx_compile_expr itself is deliberately unchanged, so catalog and hx tool behaviour are untouched and only user-defined types get the strict treatment. hx.lex.c and hx.tab.c regenerated with flex and bison; the round trip is byte-identical apart from line directives. userdef.c is shared with hashpipe, so hashpipe now refuses the same broken file with the same report.
 *
 * Revision 1.8  2026/08/09 20:13:37  dlr
 * Phase A: runtime synthetic-op base. Userdef_base_val defaults to JOB_USERDEF_BASE and is overridden by userdef_set_base before any op is assigned; userdef_is_userop and the registration site now read it. userdef_set_base is a no-op once ops have been handed out. hashpipe never sets it and keeps the default - it walks userdef_get_by_index and does not use op numbers at all.
 *
 * Revision 1.7  2026/06/10 15:41:40  dlr
 * v1.527: program_slot_mask() replaces program_uses_salt(); finalize_stanza accepts SALT + USER, rejects SALT2 + PEPPER only (v2 load grammar still needed). slot_mask propagates through struct + load report.
 *
 * Revision 1.6  2026/05/29 02:13:28  dlr
 * Comment fix: the load-report opt-in is the -Y validate-and-exit option (in hashpipe and mdxfind), not the briefly-used -U.
 *
 * Revision 1.5  2026/05/29 02:11:12  dlr
 * User-defined hash types silent-by-default loader: route all load-time messages through a new UD_MSG macro gated on userdef_verbose (default 0). The loader now emits nothing on stdout or stderr during a normal run, so it never corrupts a downstream consumer of hashpipe/mdxfind output. The report is turned on only by the -Y validate-and-exit option.
 *
 * Revision 1.4  2026/05/28 22:08:29  dlr
 * Milestone 3 hashpipe parity: add userdef_get_by_index registry iterator returning the loaded user type at a sequence index, for the hashpipe per-line worker to walk all loaded user types. Shared core (no codegen guard) so it links into both mdxfind and hashpipe.
 *
 * Revision 1.3  2026/05/28 21:27:42  dlr
 * *** empty log message ***
 *
 * Revision 1.2  2026/05/28 21:08:52  dlr
 * Milestone 2 sub-phase C+D user-defined hash types: add load-time dedup advisory comparing each compiled user program against the built-in catalog via the shared programs_equal comparator (tools hx_program_cmp.h) over hx_specs_data, emitting a non-fatal nudge toward the equivalent catalog eN for its hand-tuned GPU path; add content-hash identity suggestion (in-tree FNV-1a over canonical bytecode) printed when the user id differs from the stable hash; complete reject-salted slot-inference message wording; record skipped-entry reasons so a selected-but-failed -m u id is fatal with the specific diagnostic; add userdef_gpu_status running hx_detect_pattern on the compiled program for an honest invoke-time GPU-eligibility line. No new link cost: codegen objects already on the mdxfind link line. No new command-line flag per the no-long-options constraint.
 *
 * Revision 1.1  2026/05/28 20:44:34  dlr
 * Milestone 1 user-defined hash types loader for mdxfind: parse INI stanza config from MDXFIND_CACHE userdef.txt (header name, id, hx verbatim to EOL), compile each hx expression to an hx_program, register under synthetic op JOB_USERDEF_BASE plus sequence. Exact-string id lookup, display name USER_name, minimal slot-inference reject-salted guard for the unsalted M1 proof. Built with HX_STANDALONE so the hx registry has OpenSSL md5 sha1 etc directly.
 *
 *
 * Loads custom hash-algorithm definitions from a stanza config file
 * ($MDXFIND_CACHE/userdef.txt), compiles each hx expression to an
 * hx_program via the existing hx compiler, and registers each under a
 * synthetic op in the range [JOB_USERDEF_BASE, JOB_USERDEF_BASE+USERDEF_MAX).
 *
 * Stanza format (INI-style, forward-compatible with the v2 load grammar):
 *
 *   [Cust1]                       # header => USER_Cust1
 *   id = 47                       # freeform id; invoked as -m u47
 *   hx = sha1(md5(pass)."register")   # expression, VERBATIM to EOL
 *
 *   # '#' comments and blank lines are ignored.
 *
 * The hx = value is read VERBATIM to end-of-line: hx expressions contain
 * . ( ) " ' : ^ etc., so the stanza reader must NOT tokenize it -- the
 * whole remainder of the line is handed to the hx compiler, which owns its
 * own quoting.
 *
 * Milestone 1 is unsalted/CPU-only.  This module is built for mdxfind with
 * -DHX_STANDALONE so the hx function registry includes the OpenSSL-backed
 * md5/sha1/sha256/... primitives directly (mdxfind, unlike hashpipe, does
 * not register hash functions dynamically from a Hashtypes[] table).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <ctype.h>
#include "userdef.h"
#include "hx_vm.h"

/*
 * Load-time message verbosity.  Default 0 = SILENT: the loader emits NOTHING
 * on stdout or stderr during a normal run, so it never corrupts the output of
 * a downstream consumer of hashpipe (or mdxfind).  Set to 1 (e.g. by the
 * -Y "validate userdef.txt and exit" option in hashpipe or mdxfind) to print
 * the full load report
 * (each type loaded, content-hash suggestions, dedup advisories, skipped
 * entries with reasons, and the count).  Declared extern in userdef.h.
 * NOTE: a selected-but-failed type (mdxfind -m u<id>) is still fatal with its
 * reason via userdef_skip_reason() in the caller -- that is an error, not
 * load chatter, and is NOT gated by this flag.
 */
int userdef_verbose = 0;
#define UD_MSG(...) do { if (userdef_verbose) fprintf(stderr, __VA_ARGS__); } while (0)
/* Errors are ALWAYS reported, never gated on verbose: a stanza that does not
 * load is now fatal, so the reason has to be visible in a normal run. */
#define UD_ERR(...) do { fprintf(stderr, __VA_ARGS__); } while (0)
/* Stanzas rejected during this load. userdef_load() reports every bad stanza
 * and only then exits, so one run surfaces ALL the breakage in the file rather
 * than making the user fix and re-run once per typo. */
static int userdef_errors = 0;
/*
 * Unknown keys are a WARNING, not an error. They must not feed userdef_errors,
 * which gates the refusal to run: an unknown key made an older binary exit(1)
 * and process NOTHING -- not just skip the affected type -- the moment a newer
 * key appeared in a shared userdef.txt. The handler said "ignored
 * (forward-compat)" and then refused to run, which is a contradiction, and it
 * turns every future key addition into a fleet-wide outage that arrives with
 * config propagation rather than with the deploy.
 */
static int userdef_warnings = 0;

/*
 * USERDEF_HAVE_CODEGEN gates the two Milestone 2 "nicety" features that
 * depend on the codegen catalog + GPU-shape detector: the load-time dedup
 * advisory (dedup_advisory) and the invoke-time GPU-eligibility status
 * (userdef_gpu_status).  mdxfind links $(CODEGEN_OBJS) so its userdef.o is
 * compiled WITH -DUSERDEF_HAVE_CODEGEN; hashpipe links only $(HX_OBJS)
 * (NOT the codegen catalog -- and has no GPU path, so GPU-eligibility is
 * meaningless there and the dedup nudge is unneeded), so its userdef.o is
 * compiled WITHOUT the macro.  The CORE of this module -- parse, compile-
 * via-hx, register, reject-salted, skip-registry, content-hash -- needs
 * only $(HX_OBJS) and compiles into BOTH binaries.
 *
 * When the macro IS set, Milestone 2 reuses three already-linked-into-
 * mdxfind facilities (no new link cost -- $(CODEGEN_OBJS) is on the mdxfind
 * link line, providing the catalog table hx_specs_data[] and the pattern
 * detector hx_detect_pattern):
 *
 *   tools/hx_program_cmp.h   -- the shared programs_equal() comparator the
 *                               standalone tools/hx_dedup_check uses (Tier
 *                               1 bytecode + role-canon + Tier 2 commutative
 *                               operand canonicalization).  Header-only
 *                               static inline -> zero new .o.
 *   codegen/hx_spec_entry.h  -- the hx_specs_data[]/hx_specs_count catalog
 *                               of compiled built-in algorithms (already an
 *                               .o on the mdxfind link line).
 *   codegen/hx_patterns.h    -- hx_detect_pattern() GPU-shape detector
 *                               (already an .o on the mdxfind link line).
 *
 * All three are quote-includes that resolve their own "../hx_vm.h" relative
 * to their directory, so no -I change is needed in the userdef.o rule.
 */
#ifdef USERDEF_HAVE_CODEGEN
#include "tools/hx_program_cmp.h"
#include "codegen/hx_spec_entry.h"
#include "codegen/hx_patterns.h"
#endif

static struct userdef_type Userdefs[USERDEF_MAX];
static int Userdef_count = 0;

/*
 * Milestone 2, sub-phase C2: skipped-entry registry for fatal-if-selected.
 * A bounded ring is plenty -- the file is human-authored and the cap is
 * advisory.  Each entry records the id string and a short reason.
 */
#define USERDEF_SKIP_MAX 256
static struct {
	char idstr[128];
	char reason[160];
} Userdef_skips[USERDEF_SKIP_MAX];
static int Userdef_skip_count = 0;

static void record_skip(const char *idstr, const char *reason)
{
	int i;
	if (!idstr || !*idstr) return;          /* no id -> not selectable */
	/* dedup: keep the FIRST reason recorded for an id */
	for (i = 0; i < Userdef_skip_count; i++)
		if (strcmp(Userdef_skips[i].idstr, idstr) == 0)
			return;
	if (Userdef_skip_count >= USERDEF_SKIP_MAX) return;
	strncpy(Userdef_skips[Userdef_skip_count].idstr, idstr,
	        sizeof(Userdef_skips[0].idstr) - 1);
	Userdef_skips[Userdef_skip_count].idstr[sizeof(Userdef_skips[0].idstr) - 1] = '\0';
	strncpy(Userdef_skips[Userdef_skip_count].reason, reason,
	        sizeof(Userdef_skips[0].reason) - 1);
	Userdef_skips[Userdef_skip_count].reason[sizeof(Userdef_skips[0].reason) - 1] = '\0';
	Userdef_skip_count++;
}

const char *userdef_skip_reason(const char *idstr)
{
	int i;
	if (!idstr) return NULL;
	for (i = 0; i < Userdef_skip_count; i++)
		if (strcmp(Userdef_skips[i].idstr, idstr) == 0)
			return Userdef_skips[i].reason;
	return NULL;
}

int userdef_count(void) { return Userdef_count; }

struct userdef_type *userdef_get_by_index(int idx)
{
	if (idx < 0 || idx >= Userdef_count) return NULL;
	return &Userdefs[idx];
}

/* Runtime base for synthetic user-defined ops.
 *
 * Phase A of the built-in / user-defined address separation: the base is no
 * longer a hand-maintained constant that a new built-in type can silently
 * grow into. mdxfind derives it from the actual Types[] length at startup and
 * calls userdef_set_base() BEFORE userdef_load(), so the two ranges cannot
 * collide no matter how many built-in types are added.
 *
 * JOB_USERDEF_BASE remains only as the compile-time default, used by callers
 * that never set a base (hashpipe walks userdef_get_by_index() and does not
 * care about op numbers at all). */
static unsigned Userdef_base_val = JOB_USERDEF_BASE;

void userdef_set_base(unsigned base)
{
	/* Must be called before userdef_load(); ops are assigned at load. */
	if (Userdef_count) return;          /* too late: ops already handed out */
	if (base < 1) return;
	Userdef_base_val = base;
}

unsigned userdef_base(void)
{
	return Userdef_base_val;
}

int userdef_is_userop(int op)
{
	return op >= (int)Userdef_base_val &&
	       op <  (int)Userdef_base_val + USERDEF_MAX;
}

struct userdef_type *userdef_get(int op)
{
	int i;
	if (!userdef_is_userop(op)) return NULL;
	for (i = 0; i < Userdef_count; i++)
		if (Userdefs[i].op == op)
			return &Userdefs[i];
	return NULL;
}

const char *userdef_name(int op)
{
	struct userdef_type *u = userdef_get(op);
	return u ? u->dispname : NULL;
}

int userdef_lookup_by_id(const char *idstr)
{
	int i;
	if (!idstr) return -1;
	for (i = 0; i < Userdef_count; i++)
		if (strcmp(Userdefs[i].idstr, idstr) == 0)
			return Userdefs[i].op;
	return -1;
}

/*
 * Derive the directory that holds userdef.txt from MDXFIND_CACHE.
 * MDXFIND_CACHE is conventionally a file path (the sqlite db); the GPU
 * kernel cache uses its DIRECTORY COMPONENT.  We mirror that: take the
 * directory part of MDXFIND_CACHE and join "userdef.txt".  If there is no
 * directory component, look in the current directory.
 *
 * Returns 0 and fills path[] on success; -1 if MDXFIND_CACHE is unset.
 */
static int derive_userdef_path(const char *cache_env, char *path, size_t pathlen)
{
	size_t dlen;
	const char *p;

	if (!cache_env || !*cache_env) return -1;

	/* find last '/' (or '\\' for portability) */
	dlen = 0;
	for (p = cache_env; *p; p++)
		if (*p == '/' || *p == '\\')
			dlen = (size_t)(p - cache_env) + 1; /* include the sep */

	if (dlen == 0) {
		/* no directory component -- current directory */
		if (snprintf(path, pathlen, "userdef.txt") >= (int)pathlen)
			return -1;
	} else {
		if (snprintf(path, pathlen, "%.*suserdef.txt",
		             (int)dlen, cache_env) >= (int)pathlen)
			return -1;
	}
	return 0;
}

/* trim leading/trailing ASCII whitespace, in place; returns start ptr */
static char *trim(char *s)
{
	char *end;
	while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
	if (!*s) return s;
	end = s + strlen(s) - 1;
	while (end > s && (*end == ' ' || *end == '\t' ||
	                   *end == '\r' || *end == '\n'))
		*end-- = '\0';
	return s;
}

/* case-insensitive key match for the part before '=' (already trimmed) */
static int keyis(const char *k, const char *want)
{
	while (*k && *want) {
		if (tolower((unsigned char)*k) != tolower((unsigned char)*want))
			return 0;
		k++; want++;
	}
	return *k == '\0' && *want == '\0';
}

/*
 * Slot-inference: which hx VM slots does the compiled program reference?
 * Returns a USERDEF_SLOT_* bitmask.  v1.527 accepts SALT + USER (both have
 * existing loader + dispatch infrastructure: Typesalt[] from -s file or the
 * per-line :salt: split; Typeuser[] from -u file or the per-line :user:
 * split).  SALT2 + PEPPER are still rejected — they need the v2 load
 * grammar (load=, fields=, sep=, per-field .enc=) before the per-hash binding can be
 * parsed out of the input file.
 */
static int program_slot_mask(hx_program *prog)
{
	int i, mask = 0;
	if (!prog || !prog->code) return 0;
	for (i = 0; i < prog->ncode; i++) {
		if (prog->code[i].op == OP_PUSH_VAR) {
			switch (prog->code[i].u.slot) {
			case HX_SLOT_SALT:   mask |= USERDEF_SLOT_SALT;   break;
			case HX_SLOT_SALT2:  mask |= USERDEF_SLOT_SALT2;  break;
			case HX_SLOT_PEPPER: mask |= USERDEF_SLOT_PEPPER; break;
			case HX_SLOT_USERID: mask |= USERDEF_SLOT_USER;   break;
			default: break;
			}
		}
	}
	return mask;
}

/*
 * Compute the digest hex length (number of hex chars) the program emits for
 * a known short password.  The default hx role for digests is ROLE_HEX, so
 * the VM returns a hex string; its length / mirrors checkhash's len arg.
 */
static int probe_diglen_salt(hx_program *prog, const char *salt)
{
	hx_vm vm;
	hx_val r;
	int n;
	static const char probe[] = "abc";

	hx_vm_init(&vm, prog);
	vm.capture = 1;   /* emit() collects candidates; it never writes stdout */
	r = hx_vm_run(&vm, probe, (int)sizeof(probe) - 1,
	              salt, (int)strlen(salt), "", 0, "", 0, "", 0);
	/* hx-functions.md 19, decision 2: each emitted value is one candidate
	 * digest for the password, so a program with emit() has the width of
	 * its first emitted value */
	if (prog->has_emit) {
		memset(&r, 0, sizeof r);
		if (vm.emits.n > 0) r = vm.emits.v[0];
	}
	n = (r.data && r.len > 0) ? r.len : 0;
	hx_vm_free(&vm);
	return n;
}

/* A function whose salt is a setting string gives nothing without one, so
 * when no salt gives no digest, try one setting of each kind. */
static int probe_diglen_hex(hx_program *prog)
{
	static const char *const salts[] = {
		"", "_J9..rasm", "$y$j75$abcd", "$gy$j75$abcd",
		"$cmiyc$2026$1$10$AAAAAAAAAAAAAAAAAAAAAA"
	};
	size_t i;
	int n = 0;
	for (i = 0; n == 0 && i < sizeof salts / sizeof salts[0]; i++)
		n = probe_diglen_salt(prog, salts[i]);
	return n;
}

/*
 * Milestone 2, sub-phase D5: content-hash identity suggestion.
 *
 * Compute a STABLE hash of the compiled bytecode so a shared userdef.txt
 * can use a self-describing content-hash id (per spec 2.6: an id that
 * identifies the algorithm independent of the local stanza name).  We use
 * an in-tree 64-bit FNV-1a over a canonical serialization of the opcode
 * stream -- no OpenSSL header dependency in this TU, fully deterministic.
 *
 * The serialization is canonical (same shape => same hash regardless of
 * string-table ordering / temporary spelling): for each instruction we mix
 * the opcode, then an operand discriminator:
 *   PUSH_VAR/STORE/INC : the slot index
 *   PUSH_INT           : the integer value
 *   PUSH_STR           : the string CONTENT + length (not the table index)
 *   CALL               : nargs, role, and the callee NAME bytes
 *   JUMP*              : the absolute addr
 * This mirrors the fields programs_equal() compares (minus the Layer-2
 * commutative canonicalization, which is not needed for an id nudge).
 */
static void fnv1a_mix(uint64_t *h, const void *p, size_t n)
{
	const unsigned char *b = (const unsigned char *)p;
	size_t i;
	for (i = 0; i < n; i++) {
		*h ^= (uint64_t)b[i];
		*h *= 1099511628211ULL;
	}
}

static void content_hash_hex(hx_program *prog, char *out, size_t outlen)
{
	uint64_t h = 1469598103934665603ULL;   /* FNV offset basis */
	int i;

	out[0] = '\0';
	if (!prog || !prog->code) return;

	for (i = 0; i < prog->ncode; i++) {
		const hx_inst *ip = &prog->code[i];
		uint8_t op = ip->op;
		if (op == OP_CONVERT) {
			/* An OP_CONVERT that IS a legacy function (utf16le, zext16,
			 * from_cp1252, hex, ...) hashes exactly as that function's
			 * OP_CALL did -- nargs 1, role 0, its name -- so no stable id
			 * moves (hx-functions.md 18.7).  Any other hashes as its
			 * canonical spelling, names rather than registry numbers. */
			const char *legacy = hx_convert_legacy_name(ip);
			if (legacy) {
				uint8_t cop = OP_CALL, role = 0;
				int32_t na = 1;
				fnv1a_mix(&h, &cop, 1);
				fnv1a_mix(&h, &na, sizeof(na));
				fnv1a_mix(&h, &role, 1);
				fnv1a_mix(&h, legacy, strlen(legacy));
			} else {
				char d[128];
				hx_convert_describe(ip, d, sizeof d);
				fnv1a_mix(&h, &op, 1);
				fnv1a_mix(&h, d, strlen(d));
			}
			continue;
		}
		fnv1a_mix(&h, &op, 1);
		switch (op) {
		case OP_PUSH_VAR:
		case OP_STORE:
		case OP_INC: {
			int32_t s = (int32_t)ip->u.slot;
			fnv1a_mix(&h, &s, sizeof(s));
			break;
		}
		case OP_PUSH_INT: {
			int64_t v = ip->u.ival;
			fnv1a_mix(&h, &v, sizeof(v));
			break;
		}
		case OP_PUSH_STR: {
			int idx = ip->u.stridx;
			if (idx >= 0 && idx < prog->nstrings) {
				int32_t sl = (int32_t)prog->strlens[idx];
				fnv1a_mix(&h, &sl, sizeof(sl));
				if (sl > 0 && prog->strings[idx])
					fnv1a_mix(&h, prog->strings[idx], (size_t)sl);
			}
			break;
		}
		case OP_CALL: {
			int32_t na = (int32_t)ip->u.call.nargs;
			uint8_t role = ip->u.call.role;
			const char *nm = (ip->u.call.entry && ip->u.call.entry->name)
			                 ? ip->u.call.entry->name : "?";
			fnv1a_mix(&h, &na, sizeof(na));
			fnv1a_mix(&h, &role, 1);
			fnv1a_mix(&h, nm, strlen(nm));
			break;
		}
		case OP_JUMP:    case OP_JUMP_LE: case OP_JUMP_LT:
		case OP_JUMP_GT: case OP_JUMP_GE: case OP_JUMP_EQ:
		case OP_JUMP_NE: {
			int32_t a = (int32_t)ip->u.addr;
			fnv1a_mix(&h, &a, sizeof(a));
			break;
		}
		default:
			break;   /* CONCAT/HALT/DUP/POP: opcode alone is enough */
		}
	}

	snprintf(out, outlen, "%016llx", (unsigned long long)h);
}

#ifdef USERDEF_HAVE_CODEGEN
/*
 * Build a call_names sidecar so programs_equal() can compare a freshly-
 * compiled user program against catalog entries.  Mirrors the helper in
 * tools/hx_dedup_check.c: snapshot each OP_CALL's entry->name.  Caller
 * frees with free().
 */
static const char **build_call_names_sidecar(const hx_program *prog)
{
	const char **names;
	int i;
	if (!prog || prog->ncode <= 0) return NULL;
	names = (const char **)calloc((size_t)prog->ncode, sizeof(*names));
	if (!names) return NULL;
	for (i = 0; i < prog->ncode; i++)
		if (prog->code[i].op == OP_CALL && prog->code[i].u.call.entry)
			names[i] = prog->code[i].u.call.entry->name;
	return names;
}

/*
 * Milestone 2, sub-phase C3: load-time dedup advisory.
 *
 * Compare the user program's compiled bytecode against every live catalog
 * entry via the SHARED programs_equal() comparator (the same one
 * tools/hx_dedup_check uses).  On a match, emit a NON-FATAL advisory
 * nudging the user toward the catalog type -- which has a hand-tuned GPU
 * path.  Never blocks: it is the user's namespace.  Best-effort: outlier /
 * compile-failed catalog entries (NULL .program) are simply skipped.
 *
 * Catalog cost is ZERO new link surface: hx_specs_data[] + the comparator
 * are already linked into mdxfind via $(CODEGEN_OBJS) + the header-only
 * comparator.
 */
static void dedup_advisory(const struct userdef_type *u)
{
	const char **ucn;
	int i;

	if (!u || !u->prog) return;
	ucn = build_call_names_sidecar(u->prog);

	for (i = 0; i < hx_specs_count; i++) {
		const struct hx_spec_entry *e = &hx_specs_data[i];
		if (!e->program) continue;             /* outlier / compile-fail */
		if (programs_equal(u->prog, ucn, e->program, e->call_names)) {
			UD_MSG(
			        "userdef: %s (-m u%s) is equivalent to catalog e%d "
			        "%s -- consider -m e%d for GPU acceleration.\n",
			        u->dispname, u->idstr, e->job_enum,
			        e->name ? e->name : "?", e->job_enum);
			break;     /* one advisory is enough; first match wins */
		}
	}

	free(ucn);
}

#endif /* USERDEF_HAVE_CODEGEN */

/* finalize one accumulated stanza into the registry */
/*
 * Parse a "form =" value into a struct userdef_form.
 *
 * Grammar, deliberately the same concatenation notation hx uses so the two
 * read alike:
 *
 *     form = salt(8) . digest(32)
 *     form = "$IPB2$" . salt(10) . "$" . digest(32)
 *     form = salt . "$" . digest(128)
 *
 * Returns 0 on success, -1 on a malformed declaration (message already
 * emitted). A form is optional; absence is not an error.
 */
static int parse_form(const char *val, struct userdef_form *out,
                      const char *path, const char *name, int lineno)
{
	const char *p = val;
	int nvar = 0;

	memset(out, 0, sizeof(*out));

	while (*p) {
		struct userdef_piece *pc;
		while (*p == ' ' || *p == '\t' || *p == '.') p++;
		if (!*p || *p == '\n' || *p == '\r') break;

		if (out->npieces >= USERDEF_FORM_MAX) {
			UD_ERR("userdef: %s: [%s] near line %d: form has more "
			       "than %d pieces\n", path, name, lineno,
			       USERDEF_FORM_MAX);
			return -1;
		}
		pc = &out->piece[out->npieces];

		if (*p == '"') {                      /* literal */
			int n = 0;
			p++;
			while (*p && *p != '"') {
				if (n >= USERDEF_LIT_MAX - 1) {
					UD_ERR("userdef: %s: [%s] near line %d: "
					       "form literal longer than %d\n",
					       path, name, lineno,
					       USERDEF_LIT_MAX - 1);
					return -1;
				}
				pc->lit[n++] = *p++;
			}
			if (*p != '"') {
				UD_ERR("userdef: %s: [%s] near line %d: form "
				       "literal is not closed\n",
				       path, name, lineno);
				return -1;
			}
			p++;
			pc->lit[n] = '\0';
			pc->kind = UDF_LITERAL;
			pc->len  = n;
		} else {                              /* field name */
			char nm[16];
			int n = 0;
			while (*p && (isalpha((unsigned char)*p))) {
				if (n < (int)sizeof(nm) - 1) nm[n++] = *p;
				p++;
			}
			nm[n] = '\0';
			if      (!strcmp(nm, "digest")) pc->kind = UDF_DIGEST;
			else if (!strcmp(nm, "salt"))   pc->kind = UDF_SALT;
			else if (!strcmp(nm, "user"))   pc->kind = UDF_USER;
			else {
				UD_ERR("userdef: %s: [%s] near line %d: form "
				       "field '%s' is not one of digest, salt, "
				       "user\n", path, name, lineno, nm);
				return -1;
			}
			while (*p == ' ' || *p == '\t') p++;
			if (*p == '(') {
				p++;
				pc->len = 0;
				while (isdigit((unsigned char)*p))
					pc->len = pc->len * 10 + (*p++ - '0');
				while (*p == ' ' || *p == '\t') p++;
				if (*p != ')') {
					UD_ERR("userdef: %s: [%s] near line %d: "
					       "form width is not closed\n",
					       path, name, lineno);
					return -1;
				}
				p++;
				if (pc->len <= 0) {
					UD_ERR("userdef: %s: [%s] near line %d: "
					       "form width must be positive\n",
					       path, name, lineno);
					return -1;
				}
			} else {
				pc->len = 0;          /* variable width */
				nvar++;
			}
		}
		out->npieces++;
	}

	if (nvar > 1) {
		/* Two unbounded fields leave the boundary undetermined by the
		 * text itself; refuse rather than guess a split. */
		UD_ERR("userdef: %s: [%s] near line %d: form has %d "
		       "variable-width fields, at most 1 is allowed\n",
		       path, name, lineno, nvar);
		return -1;
	}
	return 0;
}

/*
 * Split a stored field per a declared form.  See userdef.h.
 *
 * A variable-width field takes whatever the fixed pieces do not claim, so the
 * total fixed width is measured first and the remainder assigned to it.
 */
int userdef_form_split(const struct userdef_form *f,
                       const char *field, int fieldlen,
                       const char **digest, int *digestlen,
                       const char **salt,   int *saltlen,
                       const char **user,   int *userlen)
{
	int i, fixed = 0, varlen;
	const char *p = field;
	const char *end = field + fieldlen;

	if (!f || f->npieces == 0) return 0;

	for (i = 0; i < f->npieces; i++)
		fixed += f->piece[i].len;
	varlen = fieldlen - fixed;
	if (varlen < 0) return 0;             /* field too short for the form */

	for (i = 0; i < f->npieces; i++) {
		const struct userdef_piece *pc = &f->piece[i];
		int take = pc->len ? pc->len : varlen;

		if (p + take > end) return 0;
		switch (pc->kind) {
		case UDF_LITERAL:
			if (memcmp(p, pc->lit, (size_t)pc->len) != 0) return 0;
			break;
		case UDF_DIGEST:
			if (digest)    *digest    = p;
			if (digestlen) *digestlen = take;
			break;
		case UDF_SALT:
			if (salt)    *salt    = p;
			if (saltlen) *saltlen = take;
			break;
		case UDF_USER:
			if (user)    *user    = p;
			if (userlen) *userlen = take;
			break;
		}
		p += take;
	}
	return (p == end);                    /* must consume the field exactly */
}

int userdef_form_build(const struct userdef_form *f,
                       const char *digest, int digestlen,
                       const char *salt,   int saltlen,
                       const char *user,   int userlen,
                       char *out, int outsz)
{
	int i, n = 0;

	if (!f || f->npieces == 0) return -1;

	for (i = 0; i < f->npieces; i++) {
		const struct userdef_piece *pc = &f->piece[i];
		const char *src = NULL;
		int len = 0;

		switch (pc->kind) {
		case UDF_LITERAL: src = pc->lit;  len = pc->len;    break;
		case UDF_DIGEST:  src = digest;   len = digestlen;  break;
		case UDF_SALT:    src = salt;     len = saltlen;    break;
		case UDF_USER:    src = user;     len = userlen;    break;
		}
		if (!src) return -1;
		/* A declared width is authoritative: emitting a different number of
		 * characters than the form promises would produce a line that the
		 * split side then rejects. */
		if (pc->len && pc->kind != UDF_LITERAL && len != pc->len) return -1;
		if (n + len >= outsz) return -1;
		memcpy(out + n, src, (size_t)len);
		n += len;
	}
	out[n] = '\0';
	return n;
}

static void finalize_stanza(const char *name, const char *idstr,
                            const char *hx, const char *form,
                            const char *path, int lineno)
{
	struct userdef_type *u;
	hx_program *prog;
	int i, diglen;
	int slot_mask = 0;

	if (!name[0]) return;             /* no header seen yet */

	if (!idstr[0]) {
		userdef_errors++;
		UD_ERR( "userdef: %s: stanza [%s] (near line %d) has no "
		        "'id =' key; rejected\n", path, name, lineno);
		return;
	}
	if (!hx[0]) {
		userdef_errors++;
		UD_ERR( "userdef: %s: stanza [%s] (near line %d) has no "
		        "'hx =' expression; rejected\n", path, name, lineno);
		return;
	}

	/* duplicate-id guard within this load */
	for (i = 0; i < Userdef_count; i++) {
		if (strcmp(Userdefs[i].idstr, idstr) == 0) {
			userdef_errors++;
			UD_ERR( "userdef: %s: stanza [%s] (near line %d) "
			        "reuses id '%s' (already used by [%s]); rejected\n",
			        path, name, lineno, idstr, Userdefs[i].name);
			/* NB: the FIRST loaded type owns this id; the duplicate
			 * is the skipped one.  -m u<id> still resolves to the
			 * loaded one, so we do NOT record a skip reason here
			 * (that would wrongly fatalize a valid selection). */
			return;
		}
	}

	if (Userdef_count >= USERDEF_MAX) {
		userdef_errors++;
		UD_ERR( "userdef: too many user types (max %d); "
		        "rejected [%s]\n", USERDEF_MAX, name);
		record_skip(idstr, "too many user types (registry full)");
		return;
	}

	/* An hx lexer diagnostic does NOT stop the parse: the catch-all rule
	 * prints the offending character and drops it, so md5(md5($p)) lexes as
	 * md5(md5(p)) and compiles into a program that is silently not what was
	 * written. Reset the counter, compile, and treat any diagnostic as a
	 * failed stanza -- otherwise a typo becomes a wrong hash type rather
	 * than an error. */
	hx_diag_count = 0;
	prog = hx_compile_expr_trapped(hx);
	if (hx_diag_count > 0) {                /* the compile returned NULL */
		userdef_errors++;
		UD_ERR( "userdef: %s: stanza [%s] (near line %d): hx "
		        "expression has %d syntax error(s): %s\n",
		        path, name, lineno, hx_diag_count, hx);
		record_skip(idstr, "hx expression has syntax errors");
		return;
	}
	if (!prog) {
		userdef_errors++;
		UD_ERR( "userdef: %s: stanza [%s] (near line %d): hx "
		        "expression failed to compile: %s\n",
		        path, name, lineno, hx);
		record_skip(idstr, "hx expression failed to compile (parse error)");
		return;
	}
	/* A hash definition must not change meaning, and a charsets() group
	 * gains members as encodings are added (hx-functions.md 19.4b): a user
	 * type names its encodings in an explicit list. */
	if (prog->uses_groups) {
		userdef_errors++;
		UD_ERR( "userdef: %s: stanza [%s] (near line %d): charsets() "
		        "groups grow as encodings are added, so a user type names "
		        "its encodings in an explicit list: %s\n",
		        path, name, lineno, hx);
		record_skip(idstr, "charsets() in a user type");
		hx_program_free(prog);
		return;
	}

	/*
	 * Slot-inference (v1.527+): accept SALT and USER (per-line loader and
	 * dispatch already in place); still reject SALT2 and PEPPER until the
	 * v2 load grammar lands (no way to parse them out of the hash file
	 * yet).  Repurposing USER as a second salt slot is the documented
	 * workaround for two-salt formats.
	 */
	slot_mask = program_slot_mask(prog);
	if (slot_mask & (USERDEF_SLOT_SALT2 | USERDEF_SLOT_PEPPER)) {
		userdef_errors++;
		UD_ERR( "userdef: %s (u%s): salt2 / pepper slots "
		        "are not yet supported (v2 load grammar "
		        "needed); rejected\n",
		        name, idstr);
		record_skip(idstr, "salt2/pepper slots not yet "
		            "supported (v2 load grammar needed)");
		hx_program_free(prog);
		return;
	}

	diglen = probe_diglen_hex(prog);
	if (diglen <= 0 || (diglen & 1)) {
		userdef_errors++;
		UD_ERR( "userdef: %s: stanza [%s] (id %s): expression "
		        "produced an unusable digest (len %d); rejected\n",
		        path, name, idstr, diglen);
		record_skip(idstr, "expression produced an unusable digest");
		hx_program_free(prog);
		return;
	}

	u = &Userdefs[Userdef_count];
	memset(u, 0, sizeof(*u));
	strncpy(u->name, name, sizeof(u->name) - 1);
	strncpy(u->idstr, idstr, sizeof(u->idstr) - 1);
	strncpy(u->hx, hx, sizeof(u->hx) - 1);
	snprintf(u->dispname, sizeof(u->dispname), "USER_%s", name);
	u->prog       = prog;
	u->op         = (int)Userdef_base_val + Userdef_count;
	u->diglen_hex = diglen;
	u->slot_mask  = slot_mask;
	/*
	 * Stored-form layout, if the stanza declared one. A malformed form is
	 * a hard skip rather than a silent ignore: the type would otherwise
	 * load and then fail to read its own hashes, which is exactly the
	 * quiet failure this declaration exists to remove.
	 */
	memset(&u->form, 0, sizeof(u->form));
	if (form && form[0]) {
		if (parse_form(form, &u->form, path, name, lineno) != 0) {
			userdef_errors++;
			memset(&u->form, 0, sizeof(u->form));
			record_skip(idstr, "malformed form declaration");
			return;
		}
	}
	u->uses_salt  = (slot_mask != 0);   /* legacy field — nonzero iff any salt-class slot referenced */
	Userdef_count++;

	UD_MSG( "userdef: loaded %s (-m u%s, op %d, %d-char digest%s%s): "
	        "%s\n", u->dispname, u->idstr, u->op, u->diglen_hex,
	        (slot_mask & USERDEF_SLOT_SALT)  ? ", uses salt"  : "",
	        (slot_mask & USERDEF_SLOT_USER)  ? ", uses user"  : "",
	        u->hx);

	/*
	 * Report the stored form when one is declared. A form that parsed but
	 * was never mentioned would be indistinguishable from one that was
	 * ignored, and the whole point of the declaration is that the operator
	 * can see how the field will be cut.
	 */
	if (u->form.npieces) {
		char fb[256];
		int i, n = 0;
		for (i = 0; i < u->form.npieces && n < (int)sizeof(fb) - 24; i++) {
			const struct userdef_piece *pc = &u->form.piece[i];
			if (i) n += snprintf(fb + n, sizeof(fb) - n, " . ");
			switch (pc->kind) {
			case UDF_LITERAL:
				n += snprintf(fb + n, sizeof(fb) - n, "\"%s\"", pc->lit);
				break;
			case UDF_DIGEST: case UDF_SALT: case UDF_USER: {
				const char *nm = pc->kind == UDF_DIGEST ? "digest" :
				                 pc->kind == UDF_SALT   ? "salt"   : "user";
				if (pc->len)
					n += snprintf(fb + n, sizeof(fb) - n, "%s(%d)", nm, pc->len);
				else
					n += snprintf(fb + n, sizeof(fb) - n, "%s", nm);
				break; }
			}
		}
		fb[sizeof(fb) - 1] = '\0';
		UD_MSG("userdef: %s (-m u%s): stored form %s\n",
		       u->dispname, u->idstr, fb);
	}

	/*
	 * Sub-phase D5: content-hash identity suggestion.  Compute a stable
	 * bytecode hash and, when the user's id is NOT already that hash,
	 * suggest it as a self-describing shared id.  Soft-encourage only --
	 * never enforce, never rewrite the file.
	 */
	{
		char chash[24];
		content_hash_hex(u->prog, chash, sizeof(chash));
		if (chash[0] && strcmp(u->idstr, chash) != 0)
			UD_MSG( "userdef: %s (-m u%s): suggested stable "
			        "shared id = %s.\n", u->dispname, u->idstr, chash);
	}

#ifdef USERDEF_HAVE_CODEGEN
	/*
	 * Sub-phase C3: non-fatal dedup advisory against the built-in catalog.
	 * mdxfind-only: it depends on the codegen catalog hx_specs_data[] +
	 * the programs_equal() comparator, which are NOT linked into hashpipe
	 * (hashpipe links $(HX_OBJS) but not $(CODEGEN_OBJS)).  Guarded by
	 * USERDEF_HAVE_CODEGEN so the shared loader stays linkable into both.
	 */
	dedup_advisory(u);
#endif
}

/*
 * Load an explicitly named stanza file.  mdindex(1) reaches the loader
 * this way: its -C names the file outright rather than deriving one, so
 * no search path decides what a database means.
 *
 * named != 0 reports a missing file as -1 instead of "no user types".
 * A file the operator named and that is not there is a typo, and
 * silently indexing nothing under a type the caller asked for is the
 * failure this distinction exists to prevent.
 */
int userdef_load_file(const char *path, int named)
{
	FILE *fp;
	char line[2200];
	char name[128] = {0}, idstr[128] = {0}, hx[2048] = {0};
	char form[512] = {0};
	int lineno = 0, stanza_line = 0;

	fp = fopen(path, "r");
	if (!fp)
		return named ? -1 : 0;  /* unnamed: no file is fine */

	while (fgets(line, sizeof(line), fp)) {
		char *s, *eq;
		lineno++;

		/*
		 * Strip a trailing newline first.  Comment handling below is
		 * line-level: a '#' starting a (trimmed) line is a comment.
		 * We deliberately do NOT strip inline '#': the hx value is
		 * verbatim and may legitimately contain characters we must
		 * not interpret.  Full-line comments are the documented form.
		 */
		s = line;
		while (*s == ' ' || *s == '\t') s++;

		if (*s == '#' || *s == '\0' || *s == '\n' || *s == '\r')
			continue;   /* comment or blank */

		if (*s == '[') {
			/* new stanza header => finalize the previous one */
			char *close;
			finalize_stanza(name, idstr, hx, form, path, stanza_line);
			name[0] = idstr[0] = hx[0] = form[0] = '\0';
			stanza_line = lineno;

			s++;
			close = strchr(s, ']');
			if (!close) {
				userdef_errors++;
				UD_ERR( "userdef: %s line %d: malformed "
				        "stanza header (no ']'); rejected\n",
				        path, lineno);
				continue;
			}
			*close = '\0';
			{
				char *hn = trim(s);
				strncpy(name, hn, sizeof(name) - 1);
				name[sizeof(name) - 1] = '\0';
			}
			continue;
		}

		/* key = value line */
		eq = strchr(s, '=');
		if (!eq) {
			userdef_errors++;
			UD_ERR( "userdef: %s line %d: not a "
			        "'key = value' line; ignoring\n", path, lineno);
			continue;
		}

		{
			char keybuf[64];
			char *key;
			int klen = (int)(eq - s);
			if (klen >= (int)sizeof(keybuf)) klen = sizeof(keybuf) - 1;
			memcpy(keybuf, s, klen);
			keybuf[klen] = '\0';
			key = trim(keybuf);

			if (keyis(key, "hx")) {
				/*
				 * VERBATIM value to end of line.  Take
				 * everything after '=' , strip exactly one
				 * leading space (the conventional "hx = ")
				 * and the trailing newline; do NOT tokenize.
				 */
				char *val = eq + 1;
				size_t vlen;
				if (*val == ' ') val++;
				vlen = strlen(val);
				while (vlen > 0 && (val[vlen-1] == '\n' ||
				                    val[vlen-1] == '\r'))
					val[--vlen] = '\0';
				strncpy(hx, val, sizeof(hx) - 1);
				hx[sizeof(hx) - 1] = '\0';
			} else if (keyis(key, "form")) {
				/*
				 * Stored-form layout. Verbatim to end of line
				 * like hx, since it contains quoted literals
				 * and spaces that must not be tokenised here.
				 */
				char *val = eq + 1;
				size_t vlen;
				if (*val == ' ') val++;
				vlen = strlen(val);
				while (vlen > 0 && (val[vlen-1] == '\n' ||
				                    val[vlen-1] == '\r'))
					val[--vlen] = '\0';
				strncpy(form, val, sizeof(form) - 1);
				form[sizeof(form) - 1] = '\0';
			} else if (keyis(key, "id")) {
				char *val = trim(eq + 1);
				strncpy(idstr, val, sizeof(idstr) - 1);
				idstr[sizeof(idstr) - 1] = '\0';
			} else {
				/* forward-compat: unknown key warn-and-ignore. Counted as a WARNING;
				 * incrementing userdef_errors here would refuse to run the whole file. */
				userdef_warnings++;
				UD_ERR( "userdef: %s line %d: unknown "
				        "key '%s' ignored (forward-compat)\n",
				        path, lineno, key);
			}
		}
	}

	/* finalize the last stanza */
	finalize_stanza(name, idstr, hx, form, path, stanza_line);

	fclose(fp);

	if (Userdef_count > 0)
		if (userdef_errors) {
		fprintf(stderr,
		        "userdef: %d bad stanza(s) in %s; refusing to run.\n"
		        "userdef: all errors above are reported before exiting, so "
		        "one pass shows the whole file.\n",
		        userdef_errors, path);
		exit(1);
	}
	if (userdef_warnings)
		UD_ERR( "userdef: %d unknown key(s) ignored in %s; a newer tool "
		        "may understand them\n", userdef_warnings, path);
	UD_MSG( "userdef: %d user-defined hash type(s) loaded "
		        "from %s\n", Userdef_count, path);

	return Userdef_count;
}

int userdef_load(const char *cache_env)
{
	char path[1200];

	if (derive_userdef_path(cache_env, path, sizeof(path)) != 0)
		return 0;   /* MDXFIND_CACHE unset; user types optional */
	return userdef_load_file(path, 0);
}
