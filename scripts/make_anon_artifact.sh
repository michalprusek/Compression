#!/bin/bash
# Build the double-blind artifact bundle from the current tree: code, configs, ledgers, the
# certification battery and every pre-registration (with its OpenTimestamps proof), scrubbed of
# author, host and institution identifiers, and packed with a sha256 so a reviewer can check it.
#
#   bash scripts/make_anon_artifact.sh            # -> dist/artifact_anon.tar.gz + .sha256
#
# What is EXCLUDED and why: paper/ (author block), docs/ and notes (narrative logs name people),
# data/ and .venv (not shippable), .git (author identities in history), presentation/.
# What is REWRITTEN: absolute paths under a personal username, the GPU host name, the private
# repository name; a final grep over the bundle refuses to pack if any term survives.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=dist; rm -rf "$OUT/anon"; mkdir -p "$OUT/anon"
rsync -a --exclude '.git' --exclude '.venv' --exclude 'data' --exclude 'paper' --exclude 'docs' \
      --exclude 'notes' --exclude 'presentation' --exclude 'dist' --exclude '__pycache__' \
      --exclude '*.egg-info' --exclude '.pytest_cache' --exclude '.remember' --exclude '.superpowers' \
      --exclude '.claude' --exclude '.idea' --exclude 'scripts/make_anon_artifact.sh' \
      --exclude 'scripts/sync_to_kajman.sh' --exclude '.DS_Store' --exclude 'errors.log' \
      --exclude '.github' --exclude '*.pyc' ./ "$OUT/anon/"
# identity terms -> neutral placeholders (order matters: longer first)
declare -a FROM=("/data/prusek/SUJBOT_benchmarks" "/data/prusek/compression-bench" "/data/prusek" "/scratch/prusek" "/home/prusek" "michalprusek/Compression" "SUJBOT_benchmarks" "SUJBOT" "sujbot" "SÚJB Czech legal" "a Czech" "SÚJB" "SUJB" "Sujb" "sujb" "Czech legal" "czech_paraphrase" "Czech" "czech" "kajman" "prusek" "tulen" "Průšek" "Prusek" "Veselý" "Vesely" "Jiří Franc" "Jiri Franc" "veselm73" "centrum.cz" "fjfi.cvut.cz" "cvut.cz" "ÚTIA" "UTIA")
declare -a TO=("/data/USER/compression-bench" "/data/USER/compression-bench" "/data/USER" "/scratch/USER" "/home/USER" "ANON/Compression" "compression-bench" "ANON" "anon" "an in-domain legal" "an in-domain" "INDOMAIN" "INDOMAIN" "Indomain" "indomain" "in-domain legal" "indomain_paraphrase" "In-domain" "indomain" "gpu-host" "USER" "gpu-host-2" "ANON" "ANON" "ANON" "ANON" "ANON" "ANON" "ANON" "example.org" "example.org" "example.org" "ANON-INSTITUTE" "ANON-INSTITUTE")
files=$(grep -rIil -- "prusek\|kajman\|SUJBOT\|Průšek\|Vesel\|Franc\|veselm\|cvut\|fjfi\|UTIA\|ÚTIA\|michalprusek\|tulen\|CzReg\|SÚJB\|SUJB\|sujb\|czech" "$OUT/anon" || true)
for f in $files; do
  for i in "${!FROM[@]}"; do
    FROM_S="${FROM[$i]}" TO_S="${TO[$i]}" perl -pi -e 's/\Q$ENV{FROM_S}\E/$ENV{TO_S}/g' "$f"
  done
done
# refuse to pack if anything identifying survives (word-level, case-insensitive)
left=$(grep -rIil -- "prusek\|kajman\|SUJBOT\|Průšek\|veselm\|cvut\|fjfi\|ÚTIA\|michalprusek\|tulen\|CzReg\|SÚJB\|SUJB\|sujb\|czech" "$OUT/anon" || true)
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
done < <(find "$OUT/anon" -depth -mindepth 1 | grep -iE 'prusek|kajman|sujbot|sujb|czech|czreg|tulen|michalprusek' || true)
badnames=$(find "$OUT/anon" -mindepth 1 | grep -iE 'prusek|kajman|sujbot|sujb|czech|czreg|tulen|michalprusek' || true)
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
  if strings "$f" 2>/dev/null | grep -qiE "prusek|kajman|sujbot|sujb|czech|michalprusek|tulen|czreg|fjfi|cvut|utia|/Users/"; then
    binleft="$binleft$f"$'\n'
  fi
done < <(find "$OUT/anon" -type f)
if [ -n "$binleft" ]; then
  echo "REFUSING: identifiers survive in BINARY file(s) the text scan cannot read:"; echo "$binleft"; exit 1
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
