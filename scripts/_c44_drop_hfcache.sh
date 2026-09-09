#!/bin/bash
# C44: drop the HuggingFace cache. Model weights, datasets and remote code, all re-downloadable
# from the hub, which is the only large thing here that documents nothing. Everything the paper
# rests on -- the run dirs, the fitted bases, the certificate substrate, and above all the
# ColEmbed flash-attention index the paper says cannot be reproduced -- is deliberately untouched
# and stays until the 2026-12-07 notification.
set -u
cd /data/prusek/SUJBOT_benchmarks
echo $$ > data/logs/c44.pid
log(){ echo "$(date "+%m-%d %H:%M:%S") [C44] $*"; }
live=$(pgrep -u "$USER" -c "[p]ython" || true)
if [ "${live:-0}" -gt 0 ]; then log "REFUSING: $live python process(es) running"; exit 2; fi
BEFORE=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9)
log "free before: ${BEFORE}G"
# Keep the auth token: deleting it only costs a re-login and buys nothing.
[ -f data/hf_cache/token ] && cp data/hf_cache/token /tmp/hf_token.keep && log "token preserved"
for d in hub datasets modules xet; do
  [ -d "data/hf_cache/$d" ] || continue
  log "removing data/hf_cache/$d"
  rm -rf "data/hf_cache/$d"
done
[ -f /tmp/hf_token.keep ] && { mkdir -p data/hf_cache; cp /tmp/hf_token.keep data/hf_cache/token; rm -f /tmp/hf_token.keep; log "token restored"; }
AFTER=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9)
log "free after: ${AFTER}G  (freed $((AFTER-BEFORE))G)"
log "NOT touched: the ColEmbed flash-attention index, r1_distractors, runs/, _r1_fits, _anchor, data/logs"
log "C44 DONE"
