<p align="center">
  <img src="logo.png" alt="mdxfind" width="128">
</p>

# mdxfind

> **Coming soon: [*Advanced Hash Cracking Techniques*](https://books2read.com/u/9xpwMJ)** -- worked examples of identifying and recovering real-world hashes with mdxfind, hashpipe and procrule.
>
> **Wydanie polskie:** [*Zaawansowane techniki łamania skrótów*](https://books2read.com/b/N1rv5x)

Multi-threaded, multi-algorithm hash search engine. Searches wordlists against large hash collections across 1001 hash types simultaneously, using Judy arrays for memory-efficient hash storage and SIMD acceleration on supported platforms. Includes **mdsplit**, a companion tool that separates solved hashes by type into organized output files.

See [HASH_TYPES.md](HASH_TYPES.md) for the complete list of supported hash types with hashcat mode mappings. See [docs/HOWTO.md](docs/HOWTO.md) for a practical guide to hash recovery workflows. See [docs/EXAMPLES.md](docs/EXAMPLES.md) for detailed examples of iterations, rotations, salts, and advanced features. See [docs/RULES.md](docs/RULES.md) for the complete rule reference. See [docs/BRUTE_FORCE.md](docs/BRUTE_FORCE.md) for mask-based brute-force mode and multi-GPU dispatch. See [docs/PROGRESS.md](docs/PROGRESS.md) for the progress-line format reference. See [docs/COMPRESSED.md](docs/COMPRESSED.md) for compressed wordlists and hash files: which formats work, where, and why a compressed pipe is refused. See [docs/BENCHMARK.md](docs/BENCHMARK.md) for performance comparisons. See [docs/SEVENZIP.md](docs/SEVENZIP.md) for 7-Zip (`-m e1000`) archive recovery, including the silent false negatives that affect other tools. See [docs/EMAIL.md](docs/EMAIL.md) for email-address plaintexts (`-E` local-part rules, `-a` dot sweeps, and why `emailprep` ordering is a correctness precondition rather than a tuning step). See [docs/SALTS_AND_USERS.md](docs/SALTS_AND_USERS.md) for how salts and usernames reach mdxfind (`-F` alongside the hash, `-S`/`-U` per-type lists, `-s`/`-u` global pools) and how their reference counts decide whether a run silently under-reports.

Uses [yarn.c](https://github.com/madler/pigz) for threading, [libJudy](https://judy.sourceforge.net/) for compressed hash lookup, and [hashpipe](https://github.com/Cynosureprime/hashpipe) for hash verification.

### When to use mdxfind

- **Mixed hash types** — you have a pile of hashes and don't know (or don't care) what types they are
- **Large hash collections** — 100M+ hashes, where O(1) Judy array lookups shine
- **Quick triage** — rapidly cull common passwords from a massive hashlist before using other tools
- **Arbitrary iteration** — try thousands of iteration counts in a single run
- **Unknown algorithms** — let mdxfind try 994+ types simultaneously and tell you what matched
- **CPU-intensive algorithms** — bcrypt, PBKDF2, scrypt, with GPU acceleration on supported platforms
- **Salted hashes without known types** — mdxfind can try many salted algorithms with auto-generated salt combinations

### When NOT to use mdxfind

- Distributed cracking clusters — hashcat + hashtopolis is better suited
- Single known hash type with a small hash list and no iteration — hashcat's GPU speed wins here

### GPU acceleration

mdxfind supports GPU acceleration via OpenCL (NVIDIA, AMD) and Metal (Apple Silicon), using multiple GPUs simultaneously. GPU-accelerated operations include:

- **Salted hashes**: MD5SALT, MD5SALTPASS/PASSSALT, SHA1/SHA256/SHA512 salted variants, HMAC types, DES crypt, MD5 crypt, SHA256/SHA512 crypt, PHPBB3
- **Composed salted hashes via hx codegen**: MD5MD5SALT (e347) and family. Kernels are emitted in-process from the hx algorithm spec and JIT-compiled on first dispatch, then cached. Apple M2 Max processes a 1M-pair fixture in 0.25s; Pascal GTX 1080 in 1.05s.
- **Composed unsalted MAKE_MD5PASS family via hx codegen** (`outer(md5_hex(pass) . pass)`): MD4MD5PASS (e122), RMD160MD5PASS (e159), SHA1MD5PASS (e161), SHA224MD5PASS (e163), SHA256MD5PASS (e165), SHA384MD5PASS (e167), SHA512MD5PASS (e169). One family pattern detector with per-primitive emit helpers; each algorithm byte-exact validated on Pascal+ OpenCL and Apple Silicon Metal against the CPU oracle on 1,048,576-pair fixtures.
- **Bcrypt**: Full eksblowfish implementation — 620 h/s on RTX 4070 Ti Super (faster than hashcat)
- **Unsalted iteration** (`-i`): MD5, SHA1, SHA256, MD4/NTLM, SHA512 with GPU hex-iteration loops
- **RAW binary iteration** (`-i`): MD5RAW, SHA1RAW, SHA256RAW, SHA384RAW, SHA512RAW — binary re-hash (not hex) on GPU
- **Mask expansion** (`-n`/`-N`): Combined with iteration on GPU — 4.58 Gh/s on Apple M2 Max (MD5 `-i 100 -n '?d?d'`)
- **Brute-force mode**: Pure mask-based candidate generation on GPU with multi-GPU support — 30.2 GH/s MD5 across 5 GPUs

**Brute-force mode** (no wordlist, mask-only): activated by a single positional argument that does not resolve to a file. Available GPUs share the keyspace via an atomic cursor with per-device autotuning; a 5-GPU MD5 run (RTX 4070 Ti + RTX 3080 + 2x AMD RX 9070 XT + AMD iGPU) reaches 30.2 GH/s on `?l?l?l?l?l?l?l?l?l` (5.4 trillion candidates, 185s). See [docs/BRUTE_FORCE.md](docs/BRUTE_FORCE.md) for activation rules, multi-GPU dispatch, and `-G` device selection.

On a 5-GPU system (2x AMD RDNA4 + RTX 4070 Ti + RTX 3080 + AMD iGPU), mdxfind solved 1,000,000 salted MD5 hashes against the rockyou wordlist in 40 seconds at 69 GH/s. See [docs/BENCHMARK.md](docs/BENCHMARK.md) for detailed GPU performance comparisons.

### Antivirus note

Some antivirus vendors occasionally flag mdxfind as a coin miner due to its hashing features. This is a false positive — mdxfind does not mine cryptocurrency.

## Acknowledgments

Many thanks to [@tychotithonus](https://github.com/tychotithonus) for years of hosting mdxfind at [techsolvency.com](https://www.techsolvency.com/pub/bin/mdxfind/), maintaining the changelog, generating metadata, and writing comprehensive documentation that helped countless users get started with mdxfind. The previous distribution site remains available as an archive.

## History

MDXfind was created as a result of frustration.  I renewed my interest in hashes after being absent for more than a quarter
of a century, and found it quite enjoyable as a pastime, but I quickly grew frustrated with the tools available.
Around 2011 or so, I started working with John, and later hashcat (and a host of other programs), and in 2011, on one
of the forums of the time, I encountered a file of 50 Million "MD5" hashes.  Well, no tools of the day could process that
easily, and worse, I found that though all of the hashes were 32-hex, not all of them were MD5.  Some were MD5x2, and
there were even more at higher counts.  So, I created a quick program to test for "MD5x" iterations of MD5 — thus the
name MDXfind.  And find them, I did: MD5x01 through MD5x99.  And it kept going.  MD5x200.  MD5x1000.  MD5x1000000!
But that was just the start, and there were hundreds of different algorithms, mixed into that "MD5" list.  In 2013,
the first early versions of MDXfind appeared.  They were trivial, but I continued to work on it over the years, adding
more and more algorithms, and improving the speed.  Processing 500M hashes was no longer a problem.  Sometime around
June of 2013, I found that hashcat was dropping or mangling passwords with control characters in them (like 0x0a, or
0x0d), and I wanted to fix that, so I created the `$HEX[]` encoding.  This was memorialized on the Hashcat forum, where I
laid out the reasoning for it, and later, most programs adopted it.

But for various reasons, MDXfind was just a personal project, and could not be released in source form.  Those reasons
have now ceased to exist, so here it is.  It was not created from the ground up to be a perfect, ideal codebase — it was
written in my spare time, and with ideas that occurred to me as I encountered issues.  It has been quite resilient, and
thanks to the efforts of the [CynosurePrime](https://github.com/Cynosureprime) team, and others (in particular [@tychotithonus](https://github.com/tychotithonus)), mdxfind has had a home
and a small group of people giving feedback.  Thank you to each of you.

Likewise mdsplit was born out of absolute frustration, dealing with large lists.  It gives a way to split out "solved"
hashes from an unsolved list, and runs orders of magnitude faster than trying to do this in other applications.  Now,
with [hashpipe](https://github.com/Cynosureprime/hashpipe), mdsplit, [rling](https://github.com/Cynosureprime/rling), and mdxfind — you can finally really deal with vast quantities of hash lists, and
process them effectively.  Enjoy!

## Overview

mdxfind is designed for processing very large hash collections (100+ million hashes) against wordlists, with optional rules, salts, usernames, peppers, and hybrid mask attacks. It can:

- Test every word against every loaded hash across all selected algorithms in a single pass
- Apply password mangling rules in concatenated or dot-product form
- Append or prepend character masks to each candidate
- Handle salts, usernames, peppers, and suffixes from separate files or embedded in the hash file
- Deduplicate wordlists on the fly
- Read compressed wordlists directly (gzip, xz, LZMA, bzip2, Zstandard, ZIP, 7z) — see [docs/COMPRESSED.md](docs/COMPRESSED.md)
- Expand passwords to Unicode, XML-escape special characters, or munge email addresses
- Rotate calculated hashes to match truncated or manipulated input hashes
- Output results in a standardized `TYPE hash[:salt]:password` format consumed by mdsplit

### Typical workflow

```
                 wordlists
                    |
                    v
hash file ---> mdxfind ---> stdout (solved) ---> mdsplit ---> per-type .txt files
                    |
                    v
               stderr (progress/stats)
```

1. Load hashes from stdin or `-f` file
2. Load salts (`-s`), usernames (`-u`), peppers (`-j`), suffixes (`-k`) if needed
3. Process wordlists with optional rules (`-r`, `-R`) and masks (`-n`, `-N`)
4. Pipe solved results through mdsplit to organize by hash type

## Usage

```
mdxfind [options] [wordlist ...] < hashfile
mdxfind -f hashfile [options] [wordlist ...]
```

### Options

**Hash selection:**

| Option | Description |
|--------|-------------|
| `-h REGEX` | Select hash types by regex, comma-separated. Use `!` to negate, `.` for all. Multiple `-h` allowed |
| `-m MODE` | Select by hashcat mode or internal index: `-m 0` (MD5), `-m e1-e10` (range), `-m 0,100,e369` (mixed) |
| `-M TYPE` | Select type for `-F` embedded-salt loading (e.g., `-M e373`) |

**Hash input:**

| Option | Description |
|--------|-------------|
| `-f FILE` | Read hashes from file (instead of stdin). Allows stdin to be used for wordlists |
| `-F FILE` | Read hashes with embedded salts in `hash:salt` format. Requires `-M` to select type |
| `-s FILE` | Read salts from file (one per line) |
| `-u FILE` | Read usernames from file |
| `-j FILE` | Read peppers (prefixes) from file |
| `-k FILE` | Read suffixes from file, one per line, each appended to every candidate, or placed by `?q` in a `-n`/`-N` mask. Keys are cut to 255 bytes. Over email local parts, a file of `@domain` lines makes the domain an axis |
| `-i N` | Iteration count — GPU-accelerated for MD5, SHA1, SHA224, SHA256, SHA384, SHA512, MD4, RMD160, BLAKE2S256, Whirlpool, MD6-256, Keccak/SHA3, Streebog. Composable with `-n`/`-N` masks |

**Password manipulation:**

| Option | Description |
|--------|-------------|
| `-r FILE` | Apply rules (concatenated form) |
| `-R FILE` | Apply rules (dot-product form) |
| `-n SPEC` | Append mask/digits: `-n 2` (2 digits), `-n 3x` (3 hex), `-n 0-3` (none to 3 digits), `-n '?l?d'` (letter+digit), `-n '?d?{1,4}'` (1 to 4 digits), `-n '?[0-9a-f]?[0-9a-f]'`. With `?w`/`?W`/`?q` the mask is the whole candidate: `-n '?d?w?d'` |
| `-N SPEC` | Prepend mask/digits (same syntax as `-n`; digit counts take no `x`/`X`) |
| `-a` | Email addresses: sweep every dotting of the local part (Gmail ignores dots there, so one account has many spellings). Costs 2^L candidates for a local part of L characters |
| `-E` | Email addresses: apply `-r`, `-n` and `-N` to the **local part only**, rejoining the domain onto every candidate. A `-k` key lands after the domain, unless a mask places it with `?q`, which puts it in the local part. A word with no `@` is unaffected |
| `-b` | Expand each word to Unicode (UTF-16LE), best effort |
| `-c` | Replace special chars (`<>&`, etc.) with XML equivalents |
| `-d` | Deduplicate wordlists, best effort |

**Search behavior:**

| Option | Description |
|--------|-------------|
| `-e` | Extended search for truncated hashes |
| `-g` | Rotate calculated hashes to attempt match against input |
| `-q N` | Internal iteration count for composed types (SHA1MD5x, etc.) |
| `-v` | Do not mark salts as found (continue searching all salts) |
| `-w N` | Skip N lines from first wordlist |
| `-y` | Enable directory recursion for wordlists |

**GPU acceleration:**

| Option | Description |
|--------|-------------|
| `-G list` | List available GPU devices and exit |
| `-G 0,2,4` | Use only the specified GPU devices (comma-separated indices or ranges like `0-2,5`) |
| `-G none` | Disable GPU acceleration entirely |

GPU is auto-detected: OpenCL on Linux/FreeBSD/Windows (NVIDIA, AMD), Metal on macOS (Apple Silicon, Intel).

**ETA and progress:**

| Option | Description |
|--------|-------------|
| `-W auto` | Background line count with SQLite cache (default if `MDXFIND_CACHE` is set) |
| `-W auto:/path/db` | Background line count, override cache location |
| `-W <count>` | Set estimated total lines manually (supports `K`, `M`, `G` suffixes) |
| `-W none` | Disable ETA display (overrides `MDXFIND_CACHE` auto-enable) |

When `-W` is active, the progress line shows completion percentage and estimated time remaining:

```
Working on words.txt, w=62, 3.3M/10.0M (33.0%), Found=12, 307.90Mh/s, 61.59Kc/s, ETA 2m05s
```

The SQLite cache (`mdxfind.db` in the current directory by default) stores line counts keyed on file path, size, and modification time. Subsequent runs skip decompression entirely for cached files. The cache handles gzip, xz, bzip2, zstd, zip and 7z-compressed wordlists.

Set `MDXFIND_CACHE` to enable automatic ETA for all runs without specifying `-W auto` each time:

```bash
export MDXFIND_CACHE=/home/user/mdxfind.db    # enables -W auto, stores cache here
mdxfind -m e1 -f hashes.txt wordlist.txt       # ETA shown automatically

MDXFIND_CACHE=/shared/mdxfind.db mdxfind ...   # multiple instances share the cache
mdxfind -W none -m e1 -f hashes.txt words.txt  # disable for this run
```

On Windows, see [Setting MDXFIND_CACHE](docs/WINDOWS.md#setting-mdxfind_cache) for the `set`, `setx` and PowerShell forms.

**Output and control:**

| Option | Description |
|--------|-------------|
| `-t N` | Number of threads (default: number of CPUs) |
| `-p` | Print source filename of found plaintexts |
| `-l` | Append CR/LF/CRLF and print in hex |
| `-z` | Debug mode: print all computed hash results |
| `-Z` | Histogram of rule hits |
| `-V` | Display version and exit |

### Hash Type Selection

The `-h` option accepts Perl-compatible regular expressions to filter hash types by name:

```bash
# All MD5 variants
mdxfind -h MD5 -f hashes.txt wordlist.txt

# SHA1 and SHA256 only
mdxfind -h 'SHA1$,SHA256$' -f hashes.txt wordlist.txt

# Everything except NTLM
mdxfind -h '!NTLM' -f hashes.txt wordlist.txt

# All types
mdxfind -h '.' -f hashes.txt wordlist.txt
```

The `-m` option accepts hashcat mode numbers, internal `eN` indices, or ranges:

```bash
# Hashcat mode 0 = MD5
mdxfind -m 0 -f hashes.txt wordlist.txt

# Multiple hashcat modes
mdxfind -m 0,100,1000 -f hashes.txt wordlist.txt

# Internal index range
mdxfind -m e1-e12 -f hashes.txt wordlist.txt

# Mixed
mdxfind -m 0,e369,3200 -f hashes.txt wordlist.txt
```

#### Dual-channel hashcat modes

hashcat has a single trailing operand, calls it `$salt`, and has no userid
concept at all. mdxfind has both a salt channel (`-s`/`-S`) and a userid
channel (`-u`/`-U`), and for four constructions the catalog carries the same
expression twice — once reading that operand from each channel. The digest is
identical either way; only the channel you feed differs.

A hashcat mode can name only one member of each pair, so `-m` resolves these
four modes from the channel you actually supplied:

| hashcat mode | `-u`/`-U` member | `-s`/`-S` member |
|---|---|---|
| 3610 | e356 MD5MD5MD5USER | e347 MD5MD5SALT |
| 4510 | e310 SHA1SHA1USER | e579 SHA1SHA1PASSSALT |
| 4711 | e308 SHA1MD5USER | e471 SHA1MD5PASS-SALT |
| 32420 | e510 SHA512SHA512RAWUSER | *(none)* |

```bash
# salt channel -> e579
mdxfind -m 4510 -s salts.txt -f hashes.txt wordlist.txt
  -m 4510: -s/-S supplied, selecting e579 SHA1SHA1PASSSALT

# userid channel -> e310
mdxfind -m 4510 -u users.txt -f hashes.txt wordlist.txt
  -m 4510: -u/-U supplied, selecting e310 SHA1SHA1USER

# both channels -> both members
mdxfind -m 4510 -s salts.txt -u users.txt -f hashes.txt wordlist.txt
```

Supply neither channel and the userid member is selected. Mode 32420 appends its operand to the *raw* SHA-512
digest rather than the hex one, so e387 SHA512SHA512SALT is not an equivalent
and there is no salt-channel member; `-s` with that mode says so rather than
failing quietly.

The channel flags may appear anywhere on the command line — they are located
before option parsing begins, so `-s salts -m 4510` and `-m 4510 -s salts`
behave identically.

`-M` is deliberately **not** routed through this table. `-M` goes with `-F`,
whose structured loader lifts the trailing field off the hash line into
whichever channel the selected type owns, so the input and output lines are
identical for either member of a pair and there is nothing to disambiguate.
`-M 4510 -F` reads hashcat's own `hash:salt` format directly.

### Input Format

Hash files contain one hash per line:

```
5f4dcc3b5aa765d61d8327deb882cf99
e10adc3949ba59abbe56e057f20f883e
```

For salted types with `-s`, salts are in a separate file. For `-F` embedded salts, the format is `hash:salt`:

```
d06be999220ca97b73b14db78492be76:Kp
8e1856406c4f9f18ae1717b6f88fde35:a
```

### Compressed Wordlists

mdxfind reads compressed wordlists directly — no need to decompress before processing. The format is detected from the file's first bytes (magic number), not its extension. See [docs/COMPRESSED.md](docs/COMPRESSED.md) for the full reference, including why a compressed pipe is refused.

| Format | Extension | Library | Named wordlist | Pipe / `stdin` |
|--------|-----------|---------|:---:|:---:|
| gzip | `.gz` | zlib | yes | yes |
| xz | `.xz` | liblzma | yes | FATAL |
| LZMA | `.lzma` | liblzma | yes | FATAL |
| bzip2 | `.bz2` | libbz2 | yes | FATAL |
| Zstandard | `.zst` | libzstd | yes | FATAL |
| ZIP (first entry) | `.zip` | zlib, libbz2, liblzma, libzstd | yes | FATAL |
| 7z (one file, LZMA2) | `.7z` | liblzma | yes | FATAL |

```bash
# Use compressed wordlists directly
mdxfind -m e1 -f hashes.txt rockyou.txt.gz

# Mix compressed and uncompressed
mdxfind -m e1 -f hashes.txt dict1.txt.zst dict2.txt.bz2 big.found.7z plain.txt

# On a pipe, decompress first and read stdin
xz -dc wordlist.xz | mdxfind -m e1 -f hashes.txt stdin
```

**Only gzip is decompressed from a pipe or stdin.** Every other decoder reopens the file by name, and a pipe has none; a 7z also needs its directory, which is at the end of the file. Without a decoder, the compressed bytes would be hashed as candidate passwords and the run would complete with nothing found, so mdxfind stops with a FATAL error that names the format and the command to use instead. Hash files follow the same rule: gzip is read directly, anything else must be decompressed first.

ZIP archives are read as single-entry archives (the first entry). 7z archives are read when they hold one file compressed with LZMA2 alone, which is how large wordlists such as the hashmob.net found lists are distributed; the decoded size and CRC are checked, and any other 7z (several files, a BCJ or Delta filter, another method, encryption) stops with an error naming the reason. `.lzma` files, which carry no magic number, are recognised from their header fields.

### Brute-Force Mode

When a single positional argument is supplied and is not a file, mdxfind treats it as a mask and enumerates the full keyspace with no wordlist. GPU dispatch is autotuned per device and all available GPUs share the keyspace via an atomic cursor.

```bash
# 9-character lowercase brute force
mdxfind -m e1 -f hashes.txt '?l?l?l?l?l?l?l?l?l'

# Digit-only PINs
mdxfind -m e1 -f hashes.txt '?d?d?d?d?d?d'

# Mixed literal and mask characters
mdxfind -m e1 -f hashes.txt 'pass?d?d?d?d'

# Every length from 1 to 8 lowercase letters, shortest first
mdxfind -m e1 -f hashes.txt '?l?{1,8}'
```

A quantifier `?{m,n}` repeats the position before it, so one mask can cover several lengths. The plain masks it expands to run one after another, cheapest first, and the progress line names the mask in progress; see [Hybrid Mask Attacks](#hybrid-mask-attacks).

See [docs/BRUTE_FORCE.md](docs/BRUTE_FORCE.md) for the full activation rules, mask syntax, multi-GPU dispatch, scaling benchmarks, and the `-G` device-selection flag.

### Email addresses

Three options target address-shaped plaintexts. `-E` restricts rules and masks to
the local part and puts the domain back afterwards, so `^A` on
`fred@gmail.com` gives `Afred@gmail.com` and not `Afred@gmail.comA`. `-a`
sweeps the dots instead: Gmail and googlemail ignore `.` in the local part, so
`f.r.ed@gmail.com` and `fred@gmail.com` are one account, and `-a` generates
every dotting of the dotless seed.

`-k` covers the third case, a list of local parts with no domains at all,
whether ordinary words or the stripped left hand side of an address list.
Give it a file of domains each written with its leading `@` and every local
part is tried against every domain, which is how to explore a set of new or
previously unused domains. Rules and masks still land on the local part,
because the key is appended after they run, so `-E` is not needed. The GPU
serves key lists of 1 to 16; a longer list is correct but runs on the CPU.

**Prepare the list with `emailprep` first.** This
is not an optimisation. `-a` batches work by the **dotless** local-part length,
so a list ordered any other way (including sorted by whole-line length, which
looks right) changes that key every few words and dispatches a new GPU batch
each time. Measured on a GTX 1080, 4 million words of the same two widths:
ordered, 246 batches and 2.3 s; interleaved, 2,000,719 batches and 130 s. Same
work, **44x** apart. `emailprep` strips the dots, deduplicates the collapse that
follows, and sorts on the length that actually keys the batches.

mdxfind says so when it sees it: the first dotted local part reaching the GPU
and the first decrease in local-part length each produce one warning naming
`emailprep`, rather than leaving you to infer it from the rate.

See [docs/EMAIL.md](docs/EMAIL.md) for the cost arithmetic, the 24-position
sweep cap, both uses of `-k`, what `-E` does under `-8` and with masks, and
worked recipes.

### Output Format

Solved hashes go to stdout in the format:

```
TYPExNN hash[:salt]:password
```

Examples:
```
MD5x01 5f4dcc3b5aa765d61d8327deb882cf99:password
MD5PASSSALTx01 d06be999220ca97b73b14db78492be76:Kp:password123
SHA256x01 5e884898da28047151d0e56f8dc6292773603d0d6aabbdd62a11ef721d1542d8:password
BCRYPTx01 $2a$05$LhayLxezLhK1LhWvKxCyLOj0j1u.Kj0jZ0pEmm134uzrQlFvQJLF6:password
```

The `xNN` suffix indicates the iteration count (x01 = single hash, x02 = double, etc.).

Progress and statistics go to stderr.

## Examples

### Basic hash cracking

```bash
# Simple MD5 search
mdxfind -m e1 -f md5hashes.txt wordlist.txt

# MD5 + SHA1 + NTLM
mdxfind -m e1,e8,e369 -f hashes.txt wordlist.txt

# Multiple wordlists
mdxfind -m e1 -f hashes.txt dict1.txt dict2.txt dict3.txt

# Read hashes from stdin
cat hashes.txt | mdxfind -m e1-e12 wordlist.txt
```

### Salted hashes

```bash
# External salt file (MD5SALTPASS)
mdxfind -m e394 -f hashes.txt -s salts.txt wordlist.txt

# Embedded salts with -F (MD5PASSSALT)
mdxfind -M e373 -F hash_salt_file.txt wordlist.txt

# Multiple salted types with salts + usernames
mdxfind -m e394,e385,e412 -f hashes.txt -s salts.txt -u users.txt wordlist.txt
```

### Rules and masks

```bash
# Apply hashcat-style rules
mdxfind -m e1 -f hashes.txt -r rules.txt wordlist.txt

# Append 2 digits
mdxfind -m e1 -f hashes.txt -n 2 wordlist.txt

# Append custom mask (letter + digit)
mdxfind -m e1 -f hashes.txt -n '?l?d' wordlist.txt

# Prepend 4 digits
mdxfind -m e1 -f hashes.txt -N 4 wordlist.txt

# Combine rules with mask
mdxfind -m e1 -f hashes.txt -r rules.txt -n 2 wordlist.txt

# The word, then 1 to 3 digits appended, in one run
mdxfind -m e1 -f hashes.txt -n 0-3 wordlist.txt

# Up to one digit before the word and up to two after: every pair, cheapest first
mdxfind -m e1 -f hashes.txt -N '?d?{0,1}' -n '?d?{0,2}' wordlist.txt
```

### Iterated hashes

```bash
# Up to 5 iterations (MD5)
mdxfind -m e1 -f hashes.txt -i 5 wordlist.txt

# SHA256CRYPT with specific iterations
mdxfind -m 7400 -f hashes.txt -i 5000 wordlist.txt
```

### Full pipeline with mdsplit

```bash
# Crack and sort results by type
cat *.txt | mdxfind -m e1,e8,e10 -i 5 -s salts.txt wordlist.txt | mdsplit *.txt

# Multi-pass until convergence
for pass in 1 2 3; do
  mdxfind -f unsolved.txt -m e1,e8,e10 -i 5 -s salts.txt wordlist.txt | mdsplit unsolved.txt
done
```

### Performance tuning

```bash
# Limit to 8 threads
mdxfind -m e1 -f hashes.txt -t 8 wordlist.txt

# Deduplicate wordlists on the fly
mdxfind -m e1 -f hashes.txt -d wordlist.txt

# Recurse into directory of wordlists
mdxfind -m e1 -f hashes.txt -y /path/to/wordlists/

# Skip first 1M lines of wordlist (resume)
mdxfind -m e1 -f hashes.txt -w 1000000 wordlist.txt
```

## Architecture

### Threading Model

mdxfind uses a producer-consumer architecture with [yarn.c](https://github.com/madler/pigz) (Mark Adler's thread pool abstraction over pthreads):

- **Main thread** reads wordlist lines into fixed-size job buffers and dispatches them to worker threads
- **Worker threads** (one per CPU by default) process each word against all loaded hashes across all selected types
- Job buffers are recycled through a pipeline to minimize allocation overhead

### Hash Storage: Hybrid Compact Table

For hex hashes loaded via `-f` or `-F`, mdxfind uses a hybrid compact hash table with Judy array overflow. This replaced the earlier pure-Judy approach and provides both speed and memory efficiency:

- **Compact table**: An open-addressing hash table using 32-bit fingerprints and indices. The first 8 bytes of each hash are used as the key; a 32-bit fingerprint is extracted and probed with linear probing (up to 16 slots). On a fingerprint match, the full hash bytes are compared from a packed data buffer.
- **Judy overflow**: When the 16-probe limit is exhausted during insertion, the entry spills into a JudyL array keyed by the 8-byte prefix, with sorted hash chains for fast lookup.
- **Per-type salt arrays**: `Typesalt[]` Judy arrays store salt values associated with each hash, enabling per-hash salts via `-F`.

The compact table auto-resizes (doubling) to maintain low load factor, reclaiming overflow entries that fit after resize. In practice, overflow is rare — the table handles 29M+ hashes with zero overflow at default sizing.

### SIMD Acceleration

On x86_64 platforms, mdxfind uses SSE/SSE2 intrinsics for:
- Bulk hash comparison against the compact table
- MD5 computation (custom implementation in `mymd5.c`)
- SHA-1 computation (Intel SHA-NI via `sha1_shani.c`, fallback assembly in `sha1_block.s`)

ARM platforms use NEON equivalents where available. PowerPC uses AltiVec. Non-Intel platforms use portable C fallbacks.

### Rule Processing

mdxfind supports hashcat-compatible password mangling rules in two modes:

- **Concatenated rules** (`-r`): Each rule is a sequence of operations applied in order to each candidate word. One rule per line.
- **Dot-product rules** (`-R`): Multiple rule files whose operations are combined as a cross-product, generating all combinations.

The rule engine (`ruleproc.c`) supports the standard hashcat rule set including case manipulation, character insertion/deletion/replacement, rotation, duplication, truncation, memory operations, and character classes in both the John and hashcat syntaxes.

Rules run on the GPU where one is available. Every verb but Control-B is implemented in the GPU rule kernels; a rule using Control-B routes to the CPU while the rest of the set still runs on the GPU, and the reported hit set is the union. Input words longer than 1024 bytes are handled on the CPU. The GPU rule output limit is 2000 bytes: a word and rule whose candidate could pass 2000 bytes at any step run on the CPU, which builds up to `MAXLINE` (40960). Nothing is truncated, so the GPU and `-G none` produce the same candidates. See [docs/RULES.md](docs/RULES.md#the-gpu-and-cpu-rule-engines).

### Hybrid Mask Attacks

The `-n` and `-N` options append or prepend character patterns to each candidate:

| Spec | Description |
|------|-------------|
| `2` | Two decimal digits (00-99) |
| `3x` | Three hex digits (000-fff) |
| `?l` | One lowercase letter (a-z) |
| `?u` | One uppercase letter (A-Z) |
| `?d` | One digit (0-9) |
| `?s` | One special character |
| `?a` | Any printable character |
| `?[charset]` | Custom character class |
| `??` | A literal `?` |
| `?{n}`, `?{m,n}`, `?{,n}` | Repeat the position before it `n` times, `m` to `n` times, or 0 to `n` times |
| `m-n` | Digit-count range: `-n 0-3` is `?d?{0,3}`; `-n 1-2x` is `?h?{1,2}` |

Masks are composable: `-n '?u?l?d'` appends uppercase+lowercase+digit (e.g., `passwordAb3`).

**Quantifiers.** `?{m,n}` repeats the class or literal before it, so `?d?{1,4}` is one to four digits and `19?d?{0,2}` is `19`, `19` and a digit, or `19` and two digits. A position without a quantifier is always present, so literals stay whole. The upper bound is required, since a keyspace must be finite: `?{m,}` is refused. The tokenizer reads left to right, so `???{1,2}` is a literal `?` once or twice, while `??{1,2}` is a literal `?` followed by the text `{1,2}`.

A quantified mask expands into plain masks, at most 4096, and they run cheapest first: in ascending keyspace, ties in the order of expansion. The expansion is printed before the run. With `-n` and `-N`, either side may expand to nothing, and the run is every pair of one prepend mask and one append mask; the pair with both sides empty is the word itself:

```
$ mdxfind -m e1 -N '?d?{0,1}' -n '?d?{0,2}' -f hashes.txt words.txt
-N/-n: 6 mask pairs, 1221 mask candidates per word in all, run in this order:
    1  -N (none)           -n (none)           1
    2  -N (none)           -n ?d               10
    3  -N ?d               -n (none)           10
    4  -N (none)           -n ?d?d             100
    5  -N ?d               -n ?d               100
    6  -N ?d               -n ?d?d             1000
```

Each buffer of the word list runs through every pair in turn, and a word counts as processed when its last, most expensive pair has run, so progress and ETA cover all of the pairs. The end of the run reports the solves made under each pair, which shows which lengths earn their cost:

```
Solves per mask pair:
    1  -N (none)           -n (none)                      1 candidates/word  1 solved
    2  -N (none)           -n ?d                         10 candidates/word  1 solved
    3  -N ?d               -n (none)                     10 candidates/word  1 solved
    4  -N (none)           -n ?d?d                      100 candidates/word  1 solved
    5  -N ?d               -n ?d                        100 candidates/word  0 solved
    6  -N ?d               -n ?d?d                     1000 candidates/word  1 solved
```

On the GPU the device holds one pair at a time and switches between pairs, and the end of the run reports the switches; the pair with both sides empty runs on the CPU beside the GPU's pairs. The GPU mask limit is 16 positions per side, literals included. A plain `-n`/`-N` mask over it runs on the CPU with one line, `-n/-N mask has 0 prepend and 17 append positions; the GPU limit is 16 per side; running on the CPU`; with quantified pairs, the pairs over 16 run on the CPU and the rest on the GPU. With `-n` and `-N`, each plain mask and each pair may have at most 2^64 - 1 candidates per word, and totals are kept in 128 bits; a brute-force mask over 2^64 - 1 candidates runs in parts (see [docs/BRUTE_FORCE.md](docs/BRUTE_FORCE.md#masks-over-264---1-candidates)). At most eight custom classes may be used in one run. See [docs/EXAMPLES.md](docs/EXAMPLES.md) for more examples and [docs/BRUTE_FORCE.md](docs/BRUTE_FORCE.md) for quantifiers in brute-force mode.

**Word placeholders.** In a `-n` or `-N` mask, `?w`, `?W` and `?q` place whole strings:

| Token | Places |
|-------|--------|
| `?w` | The word, after the rule |
| `?W` | The word with exactly the bytes rule `t` produces, applied after the rule |
| `?q` | The current `-k` (or `-x`) key |

```
$ mdxfind -m e1 -n '?w?s?w' -f hashes.txt words.txt        # fred#fred
$ mdxfind -m e1 -n '?w?s?W' -f hashes.txt words.txt        # fred#FRED
$ mdxfind -m e1 -n '?d?w?q?q' -k keys.txt -f hashes.txt words.txt   # 7fredK1K1
```

- Any number of each, in any order. A repeat is the same value, not a product: `?q?q` is the current key twice. Placeholders add no keyspace.
- A quantifier repeats the position: `?w?{1,3}` is `fred`, `fredfred`, `fredfredfred`. An expansion that places no word (the `?d` of `?w?{0,1}?d`) runs too, with `Note: pattern ?d places no word, so its candidates do not depend on the word; they are made again for every word and rule.`
- With no placeholder in either option, `-N` and `-n` compose around the word as before. With a placeholder in either, the pattern is the `-N` text followed by the `-n` text, with no implicit word: `-N '?w?s' -n '?w'` is `?w?s?w`.
- A `-k` key is appended to the candidate unless the pattern places it with `?q`. Under `-E` or `-a`, `?q` goes in the local part with the rest of the pattern; a key not placed by `?q` lands after the domain.
- Refused: a placeholder in a brute-force mask (`?w, ?W and ?q need a word list; a brute-force mask has none. Give a word list with -n/-N instead.`), and `?q` with no key list (`Mask '?q?w': ?q places a key from the -k list, and no -k was given.`). Keys stay cut to 255 bytes.
- The GPU builds placeholder candidates of up to 1024 bytes, counting the growth the rule can cause; longer ones run on the CPU. An expansion runs on the CPU when it has more than 16 positions besides its placeholders or more than 32 in all, places no word, uses `?W` under `-8`, or meets more than 16 keys; every expansion does under `-E` or `-a`. A pattern that is one ordinary run (one `?w`, no `?W`, no quantifier on a placeholder, at most one `?q`, last, and not under `-E`/`-a`) runs exactly as that `-N`/`-n`/`-k` run.
- The CPU builds candidates up to `MAXLINE` (40960 bytes). A longer one is not built and not truncated; it is counted and reported at the end: `1 candidates over 40960 bytes were not built (longest wanted 42000)`.

### Hash Rotation

The `-g` flag enables hash rotation: after computing a hash, mdxfind rotates the hash value byte-by-byte and checks each rotation against the loaded hashes. This catches truncated or byte-swapped hashes that appear in some databases.

## Supported Hash Types

mdxfind supports 1001 hash types, covering 327 hashcat mode mappings. Run `mdxfind -h` (with no other arguments) to see the complete list.

### Options column key

| Code | Meaning |
|------|---------|
| `f` | Supports `-f` (hex hash file loading) |
| `f,s` | Supports `-f` and `-s` (hex hash + external salt) |
| `J` | JSON/structured format (parsed internally) |
| `J,s` | JSON format with salt support |

### Unsalted types (selected)

| Index | Type | Algorithm | hashcat |
|-------|------|-----------|---------|
| e1 | MD5 | `md5($pass)` | 0 |
| e2 | MD5UC | `md5($pass)` uppercase hex | 4300 |
| e3 | MD4 | `md4($pass)` | 900 |
| e8 | SHA1 | `sha1($pass)` | 100 |
| e10 | SHA256 | `sha256($pass)` | 1400 |
| e12 | SHA512 | `sha512($pass)` | 1700 |
| e13 | GOST | `gost($pass)` | 6900 |
| e17 | RMD160 | `ripemd160($pass)` | -- |
| e18 | TIGER | `tiger($pass)` | -- |
| e84-e87 | KECCAK | Keccak-224/256/384/512 | 17700-18000 |
| e88-e91 | SHA3 | SHA3-224/256/384/512 | 17300-17600 |
| e369 | NTLM | `md4(utf16le($pass))` | 1000 |
| e988 | SM3 | `sm3($pass)` | 31100 |

### Salted types (selected)

| Index | Type | Algorithm | hashcat |
|-------|------|-----------|---------|
| e31 | MD5SALT | `md5(hex(md5($pass)).$salt)` | 2611 |
| e373 | MD5PASSSALT | `md5($pass.$salt)` | -- |
| e394 | MD5SALTPASS | `md5($salt.$pass)` | -- |
| e385 | SHA1SALTPASS | `sha1($salt.$pass)` | -- |
| e405 | SHA1PASSSALT | `sha1($pass.$salt)` | -- |
| e412 | SHA256SALTPASS | `sha256($salt.$pass)` | -- |
| e413 | SHA256PASSSALT | `sha256($pass.$salt)` | -- |
| e386 | SHA512PASSSALT | `sha512($pass.$salt)` | -- |
| e388 | SHA512SALTPASS | `sha512($salt.$pass)` | -- |
| e411 | MD5SALTPASSSALT | `md5($salt.$pass.$salt)` | 3800 |
| e439 | MSCACHE | `md4(md4(utf16le($pass)).$salt)` | 1100 |
| e857 | SKYPE | `md5($pass.\|$salt)` | 23500 |
| e896 | ORACLE7 | Oracle 7 DES | 3100 |
| e897 | NETNTLMV1 | NTLMv1 challenge-response | 5500 |
| e898 | NETNTLMV2 | NTLMv2 challenge-response | 5600 |

### Composed/chained types (selected)

| Index | Type | Algorithm | hashcat |
|-------|------|-----------|---------|
| e123 | MD5MD5PASS | `md5(hex(md5($pass)).$pass)` | 2810 |
| e160 | SHA1MD5 | `sha1(hex(md5($pass)))` | 4400 |
| e178 | MD5SHA1 | `md5(hex(sha1($pass)))` | 4700 |
| e188 | MD5SHA1MD5 | `md5(hex(sha1(hex(md5($pass)))))` | -- |
| e251 | SHA256SHA1 | `sha256(hex(sha1($pass)))` | -- |
| e368 | MD5NTLM | `md5(hex(md4(utf16le($pass))))` | -- |
| e497 | MD4UTF16MD5 | `md4(utf16le(hex(md5($pass))))` | -- |

### Crypt types

| Index | Type | Algorithm | hashcat |
|-------|------|-----------|---------|
| e500 | DESCRYPT | DES `crypt()` | 1500 |
| e511 | MD5CRYPT | `$1$` md5crypt | 500 |
| e512 | SHA256CRYPT | `$5$` sha256crypt | 7400 |
| e513 | SHA512CRYPT | `$6$` sha512crypt | 1800 |
| e450 | BCRYPT | `$2a$`/`$2b$` bcrypt | 3200 |
| e884 | SCRYPT | `$7$` scrypt | 8900 |

### PBKDF2 / KDF types

| Index | Type | Algorithm | hashcat |
|-------|------|-----------|---------|
| e529 | CISCO8 | `$8$` PBKDF2-SHA256 | 9200 |
| e530 | PBKDF2-SHA256 | PBKDF2-HMAC-SHA256 | 10900 |
| e531 | PBKDF2-MD5 | PBKDF2-HMAC-MD5 | -- |
| e532 | PBKDF2-SHA1 | PBKDF2-HMAC-SHA1 | 12001 |
| e533 | PBKDF2-SHA512 | PBKDF2-HMAC-SHA512 | 12100 |
| e899 | LASTPASS | PBKDF2+AES | 6800 |
| e987 | ARGON2 | Argon2id | 34000 |

### LDAP SSHA types

| Index | Type | Algorithm | hashcat |
|-------|------|-----------|---------|
| e833 | SSHA1BASE64 | `{SSHA}base64(sha1($p.$s).$s)` | 111 |
| e835 | SSHA256BASE64 | `{SSHA256}base64(sha256($p.$s).$s)` | 1411 |
| e836 | SSHA512BASE64 | `{SSHA512}base64(sha512($p.$s).$s)` | 1711 |

### Additional algorithm families

mdxfind also supports GOST-CRYPTO, Streebog-256/512, gost12512crypt, RIPEMD-128/320, HAVAL (128/160/192/224/256-bit with 3/4/5 rounds), BLAKE-224/256/384/512, BMW, CubeHash, ECHO, Fugue, Groestl, Hamsi, JH, Luffa, Panama, RadioGatun, Shabal, SHAvite, SIMD, Skein, Whirlpool, MD6 (128/256/512), MDC2, EDON-256/512, Snefru-128/256, HAS-160, BLAKE2B/2S, SM3, and hundreds of composed/chained variants of these algorithms.

Application-specific types include WPA-PMKID/EAPOL, Kerberos 5 Pre-Auth and DB (etype 17/18), TACACS+, JWT, Apple Secure Notes/Keychain/iWork/APFS, Ansible Vault, Bitwarden, MongoDB SCRAM, SolarWinds Orion, VMware VMX, SQLCipher, PostgreSQL SCRAM, AWS Signature v4, QNX shadow, SAP BCODE/PASSCODE, Cisco PIX/ASA/IOS, FortiGate, Drupal 7, PHPBB3, WordPress, and many more.

## mdsplit

**mdsplit** is a companion tool that processes mdxfind output, splitting solved hashes by type into separate files and removing them from unsolved hash files.

### Usage

```
mdsplit [options] [hashfile ...]
```

### Options

| Option | Description |
|--------|-------------|
| `-V` | Display version and exit |
| `-h` or `-?` | Show help |
| `-a` | Process all files, not just `.txt` |
| `-l` | No file locking (for filesystems that don't support it) |
| `-r` | No reverse hash scanning (default: scan for reverse matches) |
| `-f FILE` | Read results from file instead of stdin |
| `-t TYPE` | Default type for untyped results (e.g., `-t MD5x01`) |
| `-b SIZE` | Buffer size: `500K` (default), `1M`, `1G` |
| `-p STR` | Prepend string to solution filename |
| `-i STR` | Insert string after `.` in solution filename |
| `-s STR` | Append string to solution filename |

### Examples

```bash
# Pipe mdxfind output directly
cat *.txt | mdxfind -i 3 /tmp/words | mdsplit *.txt

# Process saved results
mdsplit -f results.txt unsolved_files/

# Add prefix to output filenames
mdsplit -p solved_ -f results.txt *.txt
```

### How it works

1. Reads mdxfind-format results from stdin or `-f`
2. For each result line (`TYPExNN hash:password`), writes to a type-specific output file (e.g., `MD5x01.txt`, `SHA1x01.txt`)
3. Scans the specified hash files for matching hashes and removes them (the hash is now solved)
4. Uses Judy arrays for O(1) hash lookups, handling large files efficiently

## mdxpause

**mdxpause** lists running mdxfind instances and pauses or resumes them interactively.

### Usage

```
mdxpause pause     # list running instances, select one to pause
mdxpause resume    # list running instances, select one to resume
```

On Linux/macOS/FreeBSD, sends SIGUSR1 (pause) / SIGUSR2 (resume). On Windows, uses named events. Useful for temporarily freeing CPU resources without losing progress.

## Memory Efficiency

mdxfind is designed to handle massive hash collections. The hybrid compact table stores hash data in a packed byte buffer with compact fingerprint indices, and only overflows into Judy arrays for the rare collisions that exceed the 16-probe limit. This is far more memory-efficient than conventional hash tables:

| Hashes | mdxfind | Flat table | Savings |
|--------|---------|------------|---------|
| 1M | ~15 MB | ~72 MB | 4.8x |
| 10M | ~150 MB | ~720 MB | 4.8x |
| 100M | ~1.5 GB | ~7.2 GB | 4.8x |

This makes it practical to load hash databases that would exhaust memory with conventional approaches.

## Benchmarks

mdxfind's speed comes from its file-oriented architecture: hashes are loaded into the compact table once, then every candidate word is tested against all loaded hashes in a single pass. This is fundamentally different from tools like hashcat, which iterate over the hash list for each candidate on the GPU. For large hash collections, mdxfind's approach is dramatically faster.

### Standard benchmark: 29 million MD5 hashes

The standard benchmark loads 29,012,259 MD5 hashes from `29m.txt` (913 MB) and processes a 29-million-line wordlist (`29m.pass`, 304 MB). Two tests are run:

- **Solve** (worst case): All 29M hashes are found, so mdxfind must load hashes, compute MD5 for every word, match, and write 29M result lines to stdout.
- **No-solve**: The hash file contains reversed hashes (`29mr.txt`) so no matches occur. This isolates the raw load + hash computation time without output overhead.

All mdxfind runs use `-m e1` (MD5 only) and r1.209.

#### Results

| System | CPU | Cores | Solve | No-solve |
|--------|-----|------:|------:|---------:|
| Apple Mac Mini | Apple M1 | 8 | 7.7s | 3.7s |
| Desktop | AMD Ryzen 7 1800X | 16 | 12.7s | 4.9s |
| iMac | Intel i9-9900K | 16 | 14.2s | 3.0s |
| Server | 2x Xeon E5-2697 v4 | 72 | 20.2s | 5.3s |
| Server | POWER8 | 80 | 61.0s | 5.0s |

Key observations:

- The M1 solves 29M hashes in **7.7 seconds** despite having only 8 cores, thanks to ARM CE SHA acceleration and efficient memory bandwidth.
- **No-solve times are 3-5 seconds** across all platforms: ~2 seconds to load 29M hashes into the compact table, plus ~1-3 seconds to compute 29M MD5 hashes. The solve overhead (writing 29M output lines) dominates on multi-socket systems due to stdout contention.
- The Xeon E5-2697v4 (72 cores) is slower than the 16-core Ryzen on the solve test because stdout serialization becomes the bottleneck with many threads.

#### Comparison with hashcat (CPU mode)

On the same Ryzen 7 1800X (16 cores, no GPU), hashcat v6.2.3 running the identical 29M MD5 task:

| Tool | Solve (29M found) | No-solve (0 found) |
|------|-------------------:|-------------------:|
| mdxfind | 12.7s | 4.9s |
| hashcat | 21m 25s | 57.8s |
| **Ratio** | **~101x** | **~12x** |

hashcat command: `hashcat -a 0 -m 0 -o /dev/null --potfile-disable 29m.txt 29m.pass`

The difference is architectural. hashcat is optimized for GPU throughput: it loads hashes into a lookup structure, then streams candidates through GPU kernels. In CPU-only mode without a GPU, hashcat falls back to OpenCL on the CPU, which is not its intended deployment. mdxfind is designed from the ground up for CPU-based hash searching — its compact table provides O(1) hash lookup, and its threaded pipeline saturates all cores with minimal synchronization overhead.

Even in the no-solve case (pure load + compute, no output), mdxfind is 12x faster. When all 29M hashes are found, the gap widens to 101x because mdxfind's output path (direct `sprintf` into per-thread buffers) is far more efficient than hashcat's at this scale.

Note: hashcat's primary strength is GPU acceleration. With a modern GPU, hashcat's MD5 hash *rate* far exceeds any CPU. But for large hash collections (millions to hundreds of millions of hashes), the bottleneck shifts from hash computation to hash *lookup* — and mdxfind's compact table architecture handles this efficiently regardless of hash count.

#### Scaling to large hash collections

The compact table scales efficiently to very large hash counts. Tested with NTLM hashes from the HIBP dataset:

| Hashes | i9-9900K (16 cores) | Xeon E5-2697v4 (72 cores) | Compact table stats |
|-------:|--------------------:|--------------------------:|---------------------|
| 29M | 2.0s load | 2.9s load | 0 overflow |
| 100M | 10.5s load, 19.3s total | 11.3s load, 13.4s total | 1,291 overflow |
| 2.05B | -- | 270s load, 4m 30s total | 417,321 overflow |

"Total" includes loading hashes + processing a 29M-word wordlist. At 100M hashes, the wordlist processing adds ~9 seconds on the i9 and ~2 seconds on the 72-core Xeon. At 2 billion hashes, the load dominates — the 29M wordlist adds virtually nothing.

The compact table maintains excellent efficiency at scale: only 417K overflow entries out of 2.05 billion (0.02%), at 47.8% load factor with 4.3 billion slots. This is a dataset that would require ~150 GB in a flat hash table; mdxfind handles it on a server with standard memory.

### GPU benchmarks

GPU iteration and mask performance, measured with 14M MD5 hashes from `rockyou.txt`:

| System | GPU | Mode | Hash rate |
|--------|-----|------|----------:|
| Desktop | RTX 4070 Ti Super | bcrypt cost=12, 1000 salts | 620 h/s |
| Desktop | GTX 1080 | bcrypt cost=12, 1000 salts | ~130 h/s |
| Mac Studio | Apple M2 Max | MD5 `-i 80` | 162 Mh/s |
| Mac Studio | Apple M2 Max | MD5 `-i 100 -n '?d?d'` | 4.58 Gh/s |
| Desktop | RTX 4070 Ti Super | MD5 `-i 100 -n '?d?d'` | ~10 Gh/s |

bcrypt on the RTX 4070 Ti Super outperformed hashcat 6.2.3 on the same hardware (620 h/s vs 595 h/s) for 1000 salts at cost=12.

#### Rules engine: VRAM after the walker-buffer resize

Fixture: `rockyou.txt` (14,341,564 lines) × `best64.rule` (103 lines, 77 rules in use), 1,000 MD5 hashes sampled from the same wordlist, `-m e1`. 1,118,641,957 hash calculations, 1000/1000 found on every repeat. Median of 3 on an NVIDIA GTX 1080 (Pascal, 8 GB).

| Build | Hash rate | Peak VRAM |
|-------|----------:|----------:|
| v1.581 | 0.990 Gh/s | 1769 MiB |
| v1.583 | 1.047 Gh/s | 325 MiB |

The GPU rule walker's scratch buffer dropped from 40960 bytes to 2048 in v1.583, which is where the 81% VRAM reduction comes from — the buffer is per work-item, so its size is multiplied by the occupancy the device schedules. The headroom is what made the memory verbs (`M 4 6 Q X`) affordable on the GPU in the same release: a second buffer of the same size now costs less than a tenth of what one buffer cost before. Throughput moved 5.8%, at the edge of useful resolution on this fixture.

The same fixture on a 72-core Xeon E5-2697 v4 with `-G none` completes in 3.14s at 359.94 Mh/s, median of 3.

See [docs/RULES.md](docs/RULES.md#the-gpu-and-cpu-rule-engines) for what the 2048-byte buffer means for output length, and why the two engines can legitimately disagree above it.

GPU iteration works with all mask modes (`-n`, `-N`) and probes the compact table at every iteration depth, finding matches at any `-i` level in a single pass.

## Building

```bash
make deps      # pull and build all dependencies from source
make all       # build mdxfind and mdsplit
```

`make deps` clones each dependency from its authoritative GitHub repository, pins it to a verified commit hash, and builds a static library. This requires git, a C compiler, make, autotools (for libmhash and libJudy), and yasm (for x86_64 SHA-1 assembly).

If you already have the required static libraries (from a previous `make deps` or a manual build), `make all` is sufficient.

To remove downloaded dependency sources:
```bash
make distclean
```

### Docker

Docker can be used to build and run mdxfind without installing dependencies locally:

```bash
docker build . -t csp/mdxfind
```

```bash
# Run mdxfind
docker run -v ${PWD}:/data -it --rm csp/mdxfind -m e1 -f /data/hashes.txt /data/wordlist.txt

# Run mdsplit
docker run -v ${PWD}:/data -it --rm --entrypoint mdsplit csp/mdxfind -f /data/results.txt /data/*.txt
```

The `/data` directory inside the container is used as the working directory.

### Dependencies

mdxfind requires the following static libraries (all built automatically by `make deps`):

| Library | Archive | Purpose |
|---------|---------|---------|
| [OpenSSL](https://github.com/openssl/openssl) 1.1.1w | `libssl.a`, `libcrypto.a` | MD5, SHA, DES, AES, HMAC, EVP, PBKDF2 |
| [sphlib](https://github.com/pornin/sphlib) | `libsph.a` | 50+ hash algorithms (BLAKE, Keccak, Groestl, Skein, etc.) |
| [libmhash](https://github.com/Distrotech/mhash) | `libmhash.a` | Tiger, Haval, Snefru, CRC32 |
| [RHash](https://github.com/rhash/RHash) | `librhash.a` | GOST, EDON-R, HAS-160 |
| [MD6](https://github.com/brandondahler/retter) | `md6.a` | MD6 (Ron Rivest reference implementation) |
| [Streebog](https://github.com/mjosaarinen/brutus) | `gosthash/gost2012/gost2012.a` | GOST R 34.11-2012 (Streebog) |
| [bcrypt](https://github.com/openwall/crypt_blowfish) | `bcrypt-master/bcrypt.a` | bcrypt password hashing |
| [Argon2](https://github.com/P-H-C/phc-winner-argon2) | `argon2/argon2.a` | Argon2id (PHC winner, RFC 9106) |
| [libJudy](https://github.com/netdata/libjudy) | `libJudy.a` | Judy arrays (compressed associative data structure) |
| [yescrypt](https://github.com/openwall/yescrypt) | `yescrypt/*.o` | yescrypt/scrypt KDF |
| [PCRE](https://github.com/luvit/pcre) 8.45 | `libpcre.a` | Perl-compatible regular expressions (for `-h` type selection) |
| LM hash | `lm/lm.a` | LM/NTLM hash support (bundled) |
| [zlib](https://github.com/madler/zlib) | `-lz` | gzip and ZIP decompression for compressed wordlists |
| [liblzma](https://github.com/tukaani-project/xz) | `-llzma` | xz, `.lzma` and 7z (LZMA2) decompression for compressed wordlists |
| [libbz2](https://sourceware.org/bzip2/) | `-lbz2` | bzip2 decompression for compressed wordlists |
| [libzstd](https://github.com/facebook/zstd) | `-lzstd` | Zstandard decompression for compressed wordlists |

### Known Build Issues

**yasm required (x86_64 only)**: The Intel SHA-1 assembly (`sha1_block.s`) requires [yasm](https://yasm.tortall.net/). On macOS: `port install yasm` or `brew install yasm`. On Debian/Ubuntu: `apt install yasm`. On non-x86_64 platforms, this file is not used.

**sphlib BMW strict aliasing bug (GCC 12+)**: sphlib's `bmw.c` contains strict aliasing violations that cause GCC to generate incorrect code for BMW-224 and BMW-256 at `-O2` and above. Apple clang is unaffected. The `make deps` target applies the workaround (`-fno-strict-aliasing`). See [sphlib#3](https://github.com/pornin/sphlib/issues/3).

### Supported Platforms

The Makefile detects the build platform automatically. Tested on:

- macOS x86\_64 and arm64
- Linux x86\_64 (Ubuntu 18.04, 22.04)
- Linux i386 (32-bit)
- Linux ppc64le (PowerPC 8)
- FreeBSD 13.2 x86\_64 (uses gmake)
- Windows x86, x64, and ARM64 (cross-compiled via mingw-w64 / llvm-mingw) — see [docs/WINDOWS.md](docs/WINDOWS.md) for getting it running past Smart App Control and Defender

## Type Indices and Hashcat Modes

mdxfind uses internal type indices (`e1` through `e994`). The `-m` option accepts both internal indices (with `e` prefix) and hashcat mode numbers (bare numbers):

```bash
# Internal indices
mdxfind -m e1,e8,e369 -f hashes.txt wordlist.txt

# Hashcat mode numbers
mdxfind -m 0 -f hashes.txt wordlist.txt          # MD5 (hashcat mode 0)
mdxfind -m 1000 -f hashes.txt wordlist.txt       # NTLM (hashcat mode 1000)
mdxfind -m 3200 -f hashes.txt wordlist.txt       # bcrypt (hashcat mode 3200)

# Mixed: hashcat modes and internal indices together
mdxfind -m 1000,e1,3200 -f hashes.txt wordlist.txt

# Ranges (internal indices only)
mdxfind -m e1-e12 -f hashes.txt wordlist.txt
```

Run `mdxfind -h` (with no other options) to see the full type list with hashcat mode mappings.

## $HEX[] Encoding

mdxfind uses `$HEX[]` encoding for passwords containing non-printable or binary characters. When a password contains bytes outside the printable ASCII range, it is output as `$HEX[hexbytes]`:

```
MD5x01 abc123:$HEX[c3a96e67737472c3b66d]
```

This encoding was invented by Cynosure Prime and is now a de facto standard across hash cracking tools. It enables lossless representation of arbitrary binary passwords in text-based output formats.

In wordlists, `$HEX[]` encoded passwords are processed natively -- mdxfind decodes them before hashing.

## Acknowledgments

mdxfind depends on the following libraries:

- [OpenSSL](https://github.com/openssl/openssl) -- OpenSSL Project
- [yarn.c](https://github.com/madler/pigz) -- Mark Adler (from pigz)
- [libJudy](https://judy.sourceforge.net/) -- Doug Baskins (Hewlett-Packard)
- [sphlib](https://github.com/pornin/sphlib) -- Thomas Pornin (Projet RNRT SAPHIR)
- [RHash](https://github.com/rhash/RHash) -- RHash Project
- [libmhash](https://mhash.sourceforge.net/) -- Nikos Mavroyanopoulos, Sascha Schumann
- [PCRE](https://www.pcre.org/) -- Philip Hazel (University of Cambridge)
- [bcrypt](https://www.openwall.com/crypt/) -- Niels Provos, David Mazieres (via Openwall crypt_blowfish)
- [yescrypt](https://www.openwall.com/yescrypt/) -- Alexander Peslyak (via Openwall)
- [Argon2](https://github.com/P-H-C/phc-winner-argon2) -- Alex Biryukov, Daniel Dinu, Dmitry Khovratovich (University of Luxembourg; PHC winner, RFC 9106)
- [stribob](https://github.com/mjosaarinen/brutus) -- Markku-Juhani O. Saarinen (Streebog/GOST R 34.11-2012 primitives; standalone wrapper from stricat bundled with permission)

## License

MIT
