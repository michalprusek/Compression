#!/bin/bash
# Sync this paper worktree to the shared Overleaf project, and back.
#
# WHY THIS EXISTS. The Overleaf project and this git repo have UNRELATED histories, so they can
# never be merged; Overleaf is a publishing target with a co-author typing into it. Twice already
# an Overleaf round forked from an old commit and had to be reconciled by hand. This script makes
# the repo the source of truth for the eleven build files, and REFUSES to overwrite anything a
# co-author changed on the Overleaf side instead of silently clobbering it.
#
# OWNERSHIP. You do not need to own the Overleaf project. Git access is gated on the PROJECT
# OWNER having an Overleaf paid plan; tokens are per-USER. So Michal's plan enables it, and you
# authenticate as yourself with your own token (Account Settings -> Git integration, max 10,
# expires after a year). Username is literally "git", password is the token.
#
# USAGE
#   export OVERLEAF_PROJECT_ID=<the 24-hex id from the project URL>
#   ./sync_overleaf.sh pull     # fetch Overleaf, show what the co-author changed, touch nothing
#   ./sync_overleaf.sh push     # gate, then publish the eleven files (refuses if pull is dirty)
#
# RUN 'pull' ONCE INTERACTIVELY BEFORE AUTOMATING ANYTHING. Git will ask for the username (type
# git) and the password (paste the token); the helper then caches it:
#   git config --global credential.helper manager     # Windows; 'store' or 'osxkeychain' elsewhere
# Until that cache exists, a git call against git.overleaf.com can BLOCK rather than fail -- on
# this Windows box even GIT_TERMINAL_PROMPT=0 plus an emptied credential helper did not reliably
# make it exit, and a wrapping `timeout` did not always kill git.exe. So OVERLEAF_NONINTERACTIVE=1
# below is best-effort: never put this in cron or CI until an interactive run has succeeded, and
# give any scheduled invocation its own hard timeout at the scheduler level.
set -euo pipefail
cd "$(dirname "$0")"

MODE=${1:-pull}
case "$MODE" in
  pull|push) ;;
  *) echo "usage: $0 [pull|push]" >&2; exit 2 ;;
esac
: "${OVERLEAF_PROJECT_ID:?set OVERLEAF_PROJECT_ID to the id in https://www.overleaf.com/project/<ID>}"
REMOTE="https://git.overleaf.com/${OVERLEAF_PROJECT_ID}"
MIRROR="${TMPDIR:-/tmp}/overleaf-${OVERLEAF_PROJECT_ID}"

# Fail fast instead of blocking on a hidden credential prompt: the first run is interactive on
# purpose (git asks once, username "git", password = your Overleaf token), every later run must
# come from the credential helper or die with a message rather than hang a script or a CI job.
# GIT_TERMINAL_PROMPT=0 alone is NOT enough on Windows -- it suppresses only the terminal prompt,
# while Git Credential Manager still pops a GUI dialog and blocks forever -- so the helper has to
# be emptied too.
GITOPTS=()
if [ -n "${OVERLEAF_NONINTERACTIVE:-}" ]; then
  export GIT_TERMINAL_PROMPT=0
  GITOPTS=(-c credential.helper= -c core.askPass=)
fi

# The build set, verified by a clean-room compile. Keep in sync with check_pages.sh's gate:
# anything main.tex \inputs or \includegraphics must be listed here or Overleaf will not build.
FILES=(
  main.tex refs.bib llncs.cls splncs04.bst
  tables/numbers.tex tables/storage_macros.tex tables/spectrum.tex
  tables/spectrum_full.tex
  tables/storage.tex tables/probe.tex tables/probe_macros.tex
  figures/fig_frontier.pdf figures/fig_doseresp.pdf
)
# Files that used to be in the project and are no longer \input; they must be REMOVED or a
# reviewer downloading the Overleaf zip gets stale tables next to live ones.
# tables/cert_scale.tex joined them on 2026-09-15, when Table 4 was folded into Sec. 6's prose.
STALE=(tables/cert.tex tables/cert_cross.tex tables/cert_scale.tex figures/fig_deficit.pdf)

if [ ! -d "$MIRROR/.git" ]; then
  echo "cloning $REMOTE"
  # A half-finished clone leaves a directory with no .git, which would make the next run try to
  # clone into a non-empty path and fail confusingly. Clear it on any failure.
  rm -rf "$MIRROR"
  git "${GITOPTS[@]}" clone "$REMOTE" "$MIRROR" || { rm -rf "$MIRROR"; exit 1; }
else
  git "${GITOPTS[@]}" -C "$MIRROR" fetch --quiet origin
  git -C "$MIRROR" reset --quiet --hard origin/master 2>/dev/null \
    || git -C "$MIRROR" reset --quiet --hard origin/main
fi

# What does Overleaf have that we do not? Compare only the files we manage; a co-author adding
# their own file is fine and is left alone.
INCOMING=()
for f in "${FILES[@]}"; do
  if [ -f "$MIRROR/$f" ] && ! diff -q <(tr -d '\r' < "$MIRROR/$f") <(tr -d '\r' < "$f") >/dev/null 2>&1; then
    INCOMING+=("$f")
  fi
done

# Differing files are NOT by themselves a reason to stop: right after a push the repo moves on and
# Overleaf legitimately falls behind. What matters is whether anyone touched OVERLEAF since we
# last published. We record its commit at push time; if its tip is still that commit, the
# difference is only our own newer work and the guard has nothing to protect.
STATE=".overleaf-synced-${OVERLEAF_PROJECT_ID}"
OL_HEAD=$(git -C "$MIRROR" rev-parse HEAD)
OL_UNTOUCHED=0
if [ -f "$STATE" ] && [ "$(cat "$STATE")" = "$OL_HEAD" ]; then
  OL_UNTOUCHED=1
fi

if [ "$MODE" = "pull" ]; then
  if [ ${#INCOMING[@]} -eq 0 ]; then
    echo "Overleaf matches the repo on all ${#FILES[@]} build files. Nothing to merge."
  elif [ "$OL_UNTOUCHED" = "1" ]; then
    echo "Overleaf is BEHIND the repo on ${#INCOMING[@]} file(s), and untouched since our last push:"
    printf '  %s\n' "${INCOMING[@]}"
    echo "Nothing to merge -- '$0 push' will bring it up to date."
  else
    echo "Overleaf DIFFERS from the repo on ${#INCOMING[@]} file(s):"
    printf '  %s\n' "${INCOMING[@]}"
    echo
    echo "Review each before pushing, e.g.:"
    echo "  diff -u $MIRROR/main.tex main.tex | less"
    echo "Merge anything you want to keep INTO the repo, rebuild, then run: $0 push"
  fi
  exit 0
fi

if [ ${#INCOMING[@]} -ne 0 ]; then
  # The check cannot tell a STALE Overleaf copy from an EDITED one -- both just "differ". So it
  # refuses by default and makes you say, in writing, that you looked. OVERLEAF_OVERWRITE=1 means
  # "I have diffed every file listed below and the repo wins"; it is not a retry flag.
  if [ "$OL_UNTOUCHED" = "1" ]; then
    echo "Overleaf untouched since our last push; updating ${#INCOMING[@]} file(s) it is behind on:"
  elif [ "${OVERLEAF_OVERWRITE:-}" = "1" ]; then
    echo "OVERLEAF_OVERWRITE=1: overwriting the Overleaf copy of ${#INCOMING[@]} file(s):"
  else
    echo "REFUSING TO PUSH: Overleaf has changes the repo does not, in:" >&2
    printf '  %s\n' "${INCOMING[@]}" >&2
    echo >&2
    echo "Pushing now would destroy them. Either reconcile:" >&2
    echo "  $0 pull    # then merge what you want INTO the repo and rebuild" >&2
    echo "or, ONLY if you have read the diffs and the Overleaf side is stale:" >&2
    echo "  OVERLEAF_OVERWRITE=1 $0 push" >&2
    exit 1
  fi
  printf '  %s\n' "${INCOMING[@]}"
  # Keep the replaced version recoverable -- Overleaf's own history would also hold it, but a
  # local copy costs nothing and does not depend on anyone's plan.
  BACKUP="${MIRROR}.overwritten-$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$BACKUP"
  for f in "${INCOMING[@]}"; do
    mkdir -p "$BACKUP/$(dirname "$f")"
    cp "$MIRROR/$f" "$BACKUP/$f"
  done
  echo "previous Overleaf content saved to $BACKUP"
fi

# Never publish a build that misses the venue's page limit.
echo "running the 12-page gate..."
latexmk -pdf -interaction=nonstopmode main.tex >/dev/null 2>&1 || true
./check_pages.sh

for f in "${FILES[@]}"; do
  mkdir -p "$MIRROR/$(dirname "$f")"
  cp "$f" "$MIRROR/$f"
done
for f in "${STALE[@]}"; do
  [ -f "$MIRROR/$f" ] && git -C "$MIRROR" rm --quiet "$f"
done

if git -C "$MIRROR" diff --quiet && git -C "$MIRROR" diff --cached --quiet; then
  echo "Overleaf is already up to date."
  exit 0
fi

git -C "$MIRROR" add -A
git -C "$MIRROR" -c user.name="${GIT_AUTHOR_NAME:-$(git config user.name)}" \
                 -c user.email="${GIT_AUTHOR_EMAIL:-$(git config user.email)}" \
                 commit --quiet -m "Sync from the paper repo ($(git rev-parse --short HEAD), 12-page gate green)"
git "${GITOPTS[@]}" -C "$MIRROR" push --quiet origin HEAD
# Remember the tip we just created, so the next run can tell "behind" from "edited".
git -C "$MIRROR" rev-parse HEAD > "$STATE"
echo "pushed to Overleaf. Files published: ${#FILES[@]}; stale files removed: ${#STALE[@]}."
