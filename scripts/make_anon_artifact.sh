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
declare -a FROM=("/data/prusek/SUJBOT_benchmarks" "/data/prusek/compression-bench" "/data/prusek" "/scratch/prusek" "/home/prusek" "michalprusek/Compression" "SUJBOT_benchmarks" "SUJBOT" "sujbot" "kajman" "prusek" "tulen" "Průšek" "Prusek" "Veselý" "Vesely" "Jiří Franc" "Jiri Franc" "veselm73" "centrum.cz" "fjfi.cvut.cz" "cvut.cz" "ÚTIA" "UTIA")
declare -a TO=("/data/USER/compression-bench" "/data/USER/compression-bench" "/data/USER" "/scratch/USER" "/home/USER" "ANON/Compression" "compression-bench" "ANON" "anon" "gpu-host" "USER" "gpu-host-2" "ANON" "ANON" "ANON" "ANON" "ANON" "ANON" "ANON" "example.org" "example.org" "example.org" "ANON-INSTITUTE" "ANON-INSTITUTE")
files=$(grep -rIil -- "prusek\|kajman\|SUJBOT\|Průšek\|Vesel\|Franc\|veselm\|cvut\|fjfi\|UTIA\|ÚTIA\|michalprusek\|tulen\|CzReg" "$OUT/anon" || true)
for f in $files; do
  for i in "${!FROM[@]}"; do
    FROM_S="${FROM[$i]}" TO_S="${TO[$i]}" perl -pi -e 's/\Q$ENV{FROM_S}\E/$ENV{TO_S}/g' "$f"
  done
done
# refuse to pack if anything identifying survives (word-level, case-insensitive)
left=$(grep -rIil -- "prusek\|kajman\|SUJBOT\|Průšek\|veselm\|cvut\|fjfi\|ÚTIA\|michalprusek\|tulen\|CzReg" "$OUT/anon" || true)
if [ -n "$left" ]; then echo "REFUSING: identifiers survive in:"; echo "$left"; exit 1; fi
# BINARY FILES ARE NOT COVERED ABOVE. Every grep here carries -I, which SKIPS binary files, so
# a PDF's metadata, an .ots proof or a stray .DS_Store could ship an identifier the text scan
# certified as absent. The bundle really does contain all three kinds. Scan them through
# `strings`, which is what a curious reviewer would run.
binleft=""
while IFS= read -r f; do
  grep -qI . "$f" 2>/dev/null && continue          # text: already covered above
  if strings "$f" 2>/dev/null | grep -qiE "prusek|kajman|sujbot|michalprusek|tulen|czreg|fjfi|cvut|utia|/Users/"; then
    binleft="$binleft$f"$'\n'
  fi
done < <(find "$OUT/anon" -type f)
if [ -n "$binleft" ]; then
  echo "REFUSING: identifiers survive in BINARY file(s) the text scan cannot read:"; echo "$binleft"; exit 1
fi

# "Franc"/"Vesel" can be substrings of ordinary words; report, do not refuse
grep -rIn -- "Franc\b\|Vesel" "$OUT/anon" | grep -v "France\|Francisco\|Francois" | head -5 || true
( cd "$OUT" && tar -czf artifact_anon.tar.gz anon && shasum -a 256 artifact_anon.tar.gz > artifact_anon.tar.gz.sha256 )
echo "packed $(du -sh "$OUT/artifact_anon.tar.gz" | cut -f1): $(cat "$OUT/artifact_anon.tar.gz.sha256")"
