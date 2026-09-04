#!/bin/bash
# Report the TRUE body-page count for the LNCS 12-page limit.
#
# The obvious check is wrong. Finding which page carries the "References" heading and
# subtracting one reports 12 when the conclusion and the heading share page 13 -- which is 13
# pages of body and an automatic desk reject. What matters is the last page carrying BODY text,
# not where the heading falls.
#
# So: locate the page holding the References heading, then ask whether any body text precedes
# it on that page. If it does, that page counts.
set -u
cd "$(dirname "$0")"
PDF=${1:-main.pdf}
TXT=$(mktemp)
pdftotext "$PDF" "$TXT" 2>/dev/null

REFPAGE=$(awk 'BEGIN{p=1} /^References[[:space:]]*$/{print p; exit} /\f/{p++}' "$TXT")
[ -z "${REFPAGE:-}" ] && { echo "no References heading found"; rm -f "$TXT"; exit 1; }

PAGETXT=$(mktemp)
pdftotext -f "$REFPAGE" -l "$REFPAGE" "$PDF" "$PAGETXT" 2>/dev/null
# strip the running head, the page number and the heading itself; anything left is body text
# (awk, not a sed range: "1,/pat/" never tests the pattern on line 1, so a page whose first
# line after the head IS the heading was counted as a full page of body text.)
BODY_ON_REFPAGE=$(sed -e '1,2d' "$PAGETXT" | awk '/^References[[:space:]]*$/{exit} {print}' \
                  | tr -d '[:space:]' | wc -c)

if [ "$BODY_ON_REFPAGE" -gt 40 ]; then
  BODY=$REFPAGE
  VERDICT="body text shares page $REFPAGE with the References heading"
else
  BODY=$((REFPAGE - 1))
  VERDICT="References start clean at the top of page $REFPAGE"
fi

TOTAL=$(pdfinfo "$PDF" 2>/dev/null | awk '/^Pages:/{print $2}')
echo "body pages : $BODY   (limit 12)"
echo "total pages: $TOTAL"
echo "note       : $VERDICT"
rm -f "$TXT" "$PAGETXT"
# Exit non-zero when over the limit, so this can be used as a gate. Printing a warning and
# returning 0 meant `./check_pages.sh && <submit>` proceeded at 13 pages.
if [ "$BODY" -gt 12 ]; then
  echo "OVER THE LIMIT by $((BODY - 12)) page(s) -- desk reject risk"
  exit 1
fi
