#!/bin/bash
# Build the double-blind artifact bundle from the current tree: code, configs, ledgers, the
# certification battery and every pre-registration (with its OpenTimestamps proof), scrubbed of
# author, host and institution identifiers, and packed with a sha256 so a reviewer can check it.
#
#   bash scripts/make_anon_artifact.sh            # -> dist/artifact_anon.tar.gz + .sha256
#
# What SHIPS: the files git knows about (tracked, plus untracked-but-not-ignored, so a file that
# was generated and not yet committed is not silently dropped), minus the EXCLUDE list below.
# The list is positive on purpose: the previous build copied the working directory and excluded
# a few names, which shipped whatever happened to be lying there.
# What is REWRITTEN: absolute paths under a personal username, the GPU host name and the private
# repository name. The private corpus has no placeholder: a file that names it does not ship,
# and a surviving mention (also as "indomain" / "in-domain") refuses the build. The rewrite also touches pre-registration files,
# whose OpenTimestamps proofs then no longer match; every such file is listed, with the number
# of substituted tokens, in runs/r1_cert/OTS_SCRUB_MANIFEST.txt inside the bundle.
# What REFUSES the build: an identifier surviving in text, in a path, in a binary (strings), in
# a PDF (pdftotext/pdfinfo) or inside a .gz; a proof that fails for any reason other than the
# scrub; a shipped module importing one that is not shipped.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=dist; rm -rf "$OUT/anon"; mkdir -p "$OUT/anon"
command -v pdftotext >/dev/null || { echo "REFUSING: pdftotext (poppler) is needed to scan the PDFs"; exit 1; }

# --- what does not ship, and why -----------------------------------------------------------------
EXCLUDE=(
  # narrative, people, slides, tooling: none of it is evidence, most of it names someone
  '^docs/' '^paper/' '^paper-proposals/' '^presentation/' '^notes/' '^\.claude/' '^\.github/'
  '^\.gitignore$' '^dist/' '^data/' '^errors\.log$' '(^|/)\.DS_Store$' '(^|/)__pycache__/' '\.pyc$'
  # this script carries the identity list itself; its helper holds the repository's wording,
  # which it replaces in the bundle copy
  '^scripts/make_anon_artifact\.sh$' '^scripts/anon_bundle_text\.py$'
  # a July narrative with numbers from the private corpus, superseded by the README
  '^runs/R1_REPORT\.md$'
  # the fixed-dimensional-encoding side study was cut from the paper. src/bench/mvcomp/fde.py
  # STAYS: latency.py, offline.py and scripts/r1_grid.py import it at module level.
  '^runs/muvera_beir_repro\.json$' '^scripts/muvera_beir_repro\.py$'
  # 26 recipe configs of the private-corpus pilot (their pca/pq paths point at an index that is
  # not part of the study)
  '^configs/models/nemotron-colembed-v2-8b-(best|ncpool|opq[0-9m]+|pca[0-9]+|pcanc[0-9]+|pcapq[0-9m]+|pcaun[0-9]+|pq[0-9]+|rp[0-9]+|srp[0-9]+|white[0-9]+)\.yaml$'
  # generators of tables and figures the paper no longer has. scripts/r1_gen_cert_table.py STAYS:
  # r1_cert_tests, r1_pareto, r1_eval_slides_prediction, r1_eval_resq and two tests import it.
  '^scripts/r1_gen_probe_three_outcome\.py$' '^scripts/r1_paper_assets\.py$'
  # experiments of the earlier text-pipeline project, unused by the paper
  '^scripts/(adaptive_k_bench|adaptive_k_frontier|colembed_hybrid_analysis|colembed_vs_rerank|union_bench|final_report)\.py$'
  '^scripts/(parser_embed_driver|unstructured_full_gpu|unstructured_full_embed)\.sh$'
  # host housekeeping
  '^scripts/cleanup_[^/]*_data\.sh$' '^scripts/_c38_cleanup_when_done\.sh$' '^scripts/_c44_drop_hfcache\.sh$'
  '^scripts/[^/]*_setup\.sh$' '^scripts/sync_to_[^/]*\.sh$'
  # the legacy OCR / generation / reporting harness. src/bench/cli.py imports these lazily,
  # inside the sub-commands that used them, so `import bench.cli` and every paper script still
  # load; the import check further down refuses the build if that ever stops being true.
  '^src/bench/ocr/' '^src/bench/genai/' '^src/bench/report/' '^src/bench/render/text_to_image\.py$'
  '^src/bench/retrieval/(bm25|maxp)\.py$'
)
EXCL_RE=$(IFS='|'; echo "${EXCLUDE[*]}")
git ls-files -c -o --exclude-standard | sort -u | while IFS= read -r f; do [ -f "$f" ] && echo "$f"; done \
  | grep -vE "$EXCL_RE" > "$OUT/filelist.txt"
rsync -a --files-from="$OUT/filelist.txt" ./ "$OUT/anon/"
echo "selected $(wc -l < "$OUT/filelist.txt" | tr -d ' ') files"

# --- the repository's documents describe the repository; the bundle needs its own wording --------
# The bundle ships no history and no docs/, and the scrub below breaks four proofs. The helper
# swaps those sentences in the copies and refuses if a repository sentence has moved.
python3 scripts/anon_bundle_text.py "$OUT/anon"

# --- shipped code must not import what was left behind ---------------------------------------------
# Module-level imports only: an import inside a function is a legacy sub-command's and is
# reported, not refused.
python3 - "$OUT/anon" <<'IMPORTS'
import ast, os, sys
root = sys.argv[1]
def have(mod):
    rel = mod.replace(".", "/")
    return any(os.path.exists(os.path.join(root, base, rel + suf))
               for base in ("src", "scripts", "tests", ".") for suf in (".py", "/__init__.py"))
local_tops = {"bench"} | {f[:-3] for f in os.listdir(os.path.join(root, "scripts")) if f.endswith(".py")}
hard, lazy = [], []
for base in ("src", "scripts", "tests"):
    for d, _, files in os.walk(os.path.join(root, base)):
        for f in files:
            if not f.endswith(".py"):
                continue
            path = os.path.join(d, f)
            tree = ast.parse(open(path, encoding="utf-8").read(), path)
            top = {id(n) for n in tree.body}
            for node in ast.walk(tree):
                missing = []
                if isinstance(node, ast.Import):
                    missing = [a.name for a in node.names if a.name.split(".")[0] in local_tops and not have(a.name)]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module \
                        and node.module.split(".")[0] in local_tops:
                    if not have(node.module):
                        missing = [node.module]
                    else:
                        init = os.path.join(root, "src", node.module.replace(".", "/"), "__init__.py")
                        if os.path.exists(init):        # a package: the name is a submodule or an attribute
                            src = open(init, encoding="utf-8").read()
                            missing = [f"{node.module}.{a.name}" for a in node.names
                                       if not have(f"{node.module}.{a.name}") and a.name not in src]
                for m in missing:
                    (hard if id(node) in top else lazy).append(f"{os.path.relpath(path, root)}:{node.lineno} -> {m}")
for l in sorted(set(lazy)):
    print("  lazy import of an unshipped module (legacy sub-command):", l)
if hard:
    print("REFUSING: module-level import of a module that is not shipped:")
    print("\n".join("  " + h for h in sorted(set(hard))))
    raise SystemExit(1)
IMPORTS

# identity terms -> neutral placeholders (order matters: longer first)
# The private corpus has NO placeholder: nothing that names it or depends on it ships, so a
# surviving mention must refuse the build (below), not be renamed. "in-domain" is rewritten
# because two stamped pre-registrations use it in its ordinary sense (a basis fitted on the
# corpus it is applied to); the refuse step treats the word itself as an identifier.
declare -a FROM=("/data/prusek/SUJBOT_benchmarks" "/data/prusek/compression-bench" "/data/prusek" "/data2/prusek" "/scratch/prusek" "/home/prusek" "michalprusek/Compression" "SUJBOT_benchmarks" "SUJBOT" "sujbot" "In-domain" "in-domain" "in_domain" "kajman" "prusek" "tulen" "Průšek" "Prusek" "Veselý" "Vesely" "Jiří Franc" "Jiri Franc" "veselm73" "centrum.cz" "fjfi.cvut.cz" "cvut.cz" "ÚTIA" "UTIA")
declare -a TO=("/data/USER/compression-bench" "/data/USER/compression-bench" "/data/USER" "/data2/USER" "/scratch/USER" "/home/USER" "ANON/Compression" "compression-bench" "ANON" "anon" "Same-corpus" "same-corpus" "same_corpus" "gpu-host" "USER" "gpu-host-2" "ANON" "ANON" "ANON" "ANON" "ANON" "ANON" "ANON" "example.org" "example.org" "example.org" "ANON-INSTITUTE" "ANON-INSTITUTE")
files=$(grep -rIil -- "prusek\|kajman\|SUJBOT\|Průšek\|Vesel\|Franc\|veselm\|cvut\|fjfi\|UTIA\|ÚTIA\|michalprusek\|tulen\|in-domain\|in_domain" "$OUT/anon" || true)
for f in $files; do
  for i in "${!FROM[@]}"; do
    FROM_S="${FROM[$i]}" TO_S="${TO[$i]}" perl -pi -e 's/\Q$ENV{FROM_S}\E/$ENV{TO_S}/g' "$f"
  done
done
# --- the scrub breaks some OpenTimestamps proofs; say which, instead of letting it look like tampering
# A proof commits to the SHA-256 of the file as it was filed. Where the scrub above replaced a
# host name or a path inside a pre-registration, the shipped bytes no longer hash to the proof's
# digest. That is disclosed here, per file, with the number of substituted tokens and the
# placeholders now standing in for them (never the originals). A proof that fails for any OTHER
# reason -- the unscrubbed file does not match it either -- refuses the build.
python3 - "$OUT/anon" . <<'OTS'
import difflib, glob, hashlib, os, re, sys
bundle, src = sys.argv[1], sys.argv[2]
MAGIC = bytes.fromhex("004f70656e54696d657374616d7073000050726f6f6600bf89e2e884e89294")
PLACEHOLDERS = ["gpu-host-2", "gpu-host", "/data/USER/compression-bench", "/data/USER", "/data2/USER", "/scratch/USER",
                "/home/USER", "compression-bench", "ANON-INSTITUTE", "ANON", "anon", "Same-corpus", "same-corpus", "same_corpus",
                "example.org", "USER"]
def digest(ots):
    b = open(ots, "rb").read()
    if not b.startswith(MAGIC) or b[len(MAGIC)] != 1 or b[len(MAGIC) + 1] != 0x08:
        raise SystemExit(f"REFUSING: {ots} is not a version-1 SHA-256 OpenTimestamps proof")
    return b[len(MAGIC) + 2:len(MAGIC) + 34].hex()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
rows, ok, bad = [], 0, []
proofs = sorted(glob.glob(os.path.join(bundle, "runs/r1_cert/*.ots")))
for ots in proofs:
    rel = os.path.relpath(ots, bundle)[:-4]
    want, target = digest(ots), ots[:-4]
    if not os.path.exists(target):
        bad.append(f"{rel}: proof shipped without its file"); continue
    if sha(target) == want:
        ok += 1; continue
    orig = os.path.join(src, rel)
    if not os.path.exists(orig) or sha(orig) != want:
        bad.append(f"{rel}: the UNSCRUBBED file does not match its proof either"); continue
    tok = lambda p: re.findall(r"\S+", open(p, encoding="utf-8").read())
    a, b = tok(orig), tok(target)
    changed = [b[j1:j2] for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op != "equal"]
    new = [t for grp in changed for t in grp]
    found = {}
    for t in new:
        for ph in PLACEHOLDERS:
            if ph in t:
                found[ph] = found.get(ph, 0) + 1; break
    rows.append((rel, want, sha(target), len(new), ", ".join(f"{k} x{v}" for k, v in sorted(found.items())) or "n/a"))
if bad:
    print("REFUSING: OpenTimestamps proof(s) fail for a reason other than the anonymising scrub:")
    print("\n".join("  " + x for x in bad)); raise SystemExit(1)
unstamped = sorted(os.path.relpath(p, bundle) for p in glob.glob(os.path.join(bundle, "runs/r1_cert/PREREGISTRATION_*.md"))
                   if not os.path.exists(p + ".ots"))
out = ["OpenTimestamps proofs and the anonymising scrub",
       "================================================",
       "",
       "Written by the bundle build, after the scrub. Each .ots proof in this directory commits to the",
       "SHA-256 of a pre-registration file as it was filed. The double-blind bundle replaces author,",
       "host, institution and repository names by neutral placeholders in every text file,",
       "pre-registrations included, and the word for a basis fitted on the corpus it is applied to by",
       "`same-corpus`. A file in which a token was replaced no longer hashes to the",
       "digest in its proof; `ots verify` on it fails by construction, not because the registered",
       "text was edited. The unscrubbed bytes, which do verify, are released on de-anonymisation.",
       "",
       f"proofs shipped: {len(proofs)}",
       f"verify against the shipped (scrubbed) file: {ok}",
       f"do NOT verify because of the scrub: {len(rows)}",
       ""]
for rel, want, got, n, phs in rows:
    out += [rel, f"  digest in the proof (unscrubbed file): {want}", f"  sha256 of the shipped file:           {got}",
            f"  substituted tokens: {n}   placeholders now in their place: {phs}", ""]
if unstamped:
    out += ["pre-registrations shipped without a proof:"] + ["  " + u for u in unstamped] + [""]
open(os.path.join(bundle, "runs/r1_cert/OTS_SCRUB_MANIFEST.txt"), "w", encoding="utf-8").write("\n".join(out))
print(f"OTS: {len(proofs)} proofs, {ok} verify as shipped, {len(rows)} broken by the scrub (listed in OTS_SCRUB_MANIFEST.txt)")
OTS
# refuse to pack if anything identifying survives (word-level, case-insensitive)
left=$(grep -rIil -- "prusek\|kajman\|SUJBOT\|Průšek\|veselm\|cvut\|fjfi\|ÚTIA\|michalprusek\|tulen\|CzReg\|SÚJB\|SUJB\|sujb\|czech\|nymburk\|/Users/\|indomain\|in-domain\|in_domain" "$OUT/anon" || true)
if [ -n "$left" ]; then echo "REFUSING: identifiers survive in:"; echo "$left"; exit 1; fi
# FILE NAMES ARE NOT COVERED EITHER. Every grep above reads file CONTENT; a path is never
# examined. Two scripts shipped as scripts/cleanup_kajman_data.sh and scripts/kajman_setup.sh --
# contents duly rewritten to "gpu-host", names untouched -- which puts the host name in a
# directory listing, the first thing a reviewer reads. Rename before scanning, deepest first so
# a renamed parent cannot invalidate a child's path.
while IFS= read -r path; do
  base=$(basename "$path"); dir=$(dirname "$path"); newbase="$base"
  for i in "${!FROM[@]}"; do
    case "${FROM[$i]}" in */*) continue ;; esac      # path rewrites make no sense in a basename
    newbase=${newbase//"${FROM[$i]}"/"${TO[$i]}"}
  done
  [ "$newbase" != "$base" ] && mv "$path" "$dir/$newbase"
done < <(find "$OUT/anon" -depth -mindepth 1 | grep -iE 'prusek|kajman|sujbot|sujb|czech|czreg|tulen|michalprusek|indomain|in-domain|in_domain' || true)
badnames=$(find "$OUT/anon" -mindepth 1 | grep -iE 'prusek|kajman|sujbot|sujb|czech|czreg|tulen|michalprusek|indomain|in-domain|in_domain' || true)
if [ -n "$badnames" ]; then
  echo "REFUSING: identifiers survive in PATH(s), which no content scan reads:"; echo "$badnames"; exit 1
fi

# BINARY FILES ARE NOT COVERED ABOVE. Every grep here carries -I, which SKIPS binary files, so
# a PDF's metadata, an .ots proof or a stray .DS_Store could ship an identifier the text scan
# certified as absent. The bundle really does contain all three kinds. Scan them through
# `strings`, which is what a curious reviewer would run.
binleft=""
while IFS= read -r f; do
  grep -qI . "$f" 2>/dev/null && continue          # text: already covered above
  if strings "$f" 2>/dev/null | grep -qiE "prusek|kajman|sujbot|sujb|czech|michalprusek|tulen|czreg|fjfi|cvut|utia|/Users/|indomain|in-domain|in_domain"; then
    binleft="$binleft$f"$'\n'
  fi
done < <(find "$OUT/anon" -type f)
if [ -n "$binleft" ]; then
  echo "REFUSING: identifiers survive in BINARY file(s) the text scan cannot read:"; echo "$binleft"; exit 1
fi

# PDFS AND GZIPS ARE NOT COVERED BY `strings` EITHER. A PDF's text sits in deflated streams and a
# .gz is compressed outright, so the scan above reads neither: two frontier plots shipped with the
# private corpus name in their legend, invisible to `strings`, plain in `pdftotext`. Decode both.
IDRE="prusek|kajman|sujbot|sujb|czech|michalprusek|tulen|czreg|fjfi|cvut|utia|nymburk|/Users/|indomain|in-domain|in_domain"
pdfleft=""
while IFS= read -r f; do
  if { pdftotext "$f" - 2>/dev/null; pdfinfo "$f" 2>/dev/null; } | grep -qiE "$IDRE"; then pdfleft="$pdfleft$f"$'\n'; fi
done < <(find "$OUT/anon" -type f -iname '*.pdf')
if [ -n "$pdfleft" ]; then
  echo "REFUSING: identifiers survive in the TEXT of PDF(s):"; echo "$pdfleft"; exit 1
fi
gzleft=""
while IFS= read -r f; do
  if gzip -dc "$f" 2>/dev/null | grep -qaiE "$IDRE"; then gzleft="$gzleft$f"$'\n'; fi
done < <(find "$OUT/anon" -type f -name '*.gz')
if [ -n "$gzleft" ]; then
  echo "REFUSING: identifiers survive inside GZIP file(s):"; echo "$gzleft"; exit 1
fi

# "Franc"/"Vesel" can be substrings of ordinary words; report, do not refuse
grep -rIn -- "Franc\b\|Vesel" "$OUT/anon" | grep -v "France\|Francisco\|Francois" | head -5 || true
# Deterministic: the sha256 below is quoted in the README and to the author, so two builds of
# the same tree must agree. Plain `tar -czf` does not -- gzip stamps the current time into its
# header and tar walks the directory in filesystem order, so three consecutive builds of
# identical content produced three different digests. A first fix used GNU tar flags; bsdtar on
# macOS accepted every flag on its own, failed on the combination, and gzip happily wrote the
# empty stream through -- a 20-byte "archive" whose two builds agreed perfectly. Hence Python,
# where the member order and every metadata field are set explicitly and a failure raises.
python3 - "$OUT" <<'PACK'
import gzip, hashlib, io, os, sys, tarfile
out = sys.argv[1]
paths = []
for root, dirs, files in os.walk(os.path.join(out, "anon")):
    dirs.sort()
    for name in sorted(dirs) + sorted(files):
        paths.append(os.path.join(root, name))
paths.sort()
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tf:
    for full in paths:
        ti = tf.gettarinfo(full, arcname=os.path.relpath(full, out))
        ti.uid = ti.gid = 0
        ti.uname = ti.gname = ""
        ti.mtime = 1767225600          # 2026-01-01, fixed
        ti.mode = 0o755 if ti.isdir() or (ti.mode & 0o100) else 0o644
        if ti.isfile():
            with open(full, "rb") as fh:
                tf.addfile(ti, fh)
        else:
            tf.addfile(ti)
raw = buf.getvalue()
gz = gzip.compress(raw, compresslevel=9, mtime=0)
tgz = os.path.join(out, "artifact_anon.tar.gz")
with open(tgz, "wb") as fh:
    fh.write(gz)
n = sum(1 for p in paths if os.path.isfile(p))
if n < 500:
    raise SystemExit(f"REFUSING: only {n} files packed, expected the full tree")
digest = hashlib.sha256(gz).hexdigest()
with open(tgz + ".sha256", "w") as fh:
    fh.write(f"{digest}  artifact_anon.tar.gz\n")
print(f"packed {n} files, {len(gz)/1048576:.1f} MB")
PACK
echo "packed $(du -sh "$OUT/artifact_anon.tar.gz" | cut -f1): $(cat "$OUT/artifact_anon.tar.gz.sha256")"
