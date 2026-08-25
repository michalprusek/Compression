"""Refuse to replace a committed paper table with a regeneration that drops an encoder.

paper/tables/*.tex are regenerated on kajman, where every encoder's runs live, and this
checkout's evidence can lag it. On 2026-08-24 the paper gained NemoRet in cert.tex and
production.tex while runs/r1_frontier.csv and runs/r1_cert/noninferiority.json here still
end at four encoders; re-running a generator then rewrote a five-encoder table as a
four-encoder one, and nothing failed. A table with a row missing reads as a deliberate one.

So the generators write through write_table(). It names the encoders the committed file
carries, names those in the regeneration, and if any would vanish it leaves the file alone,
says so, and returns False; the caller decides what that does to the exit status. It cannot
stop a table from growing or from changing a number: only from losing an encoder, which is
the one regression the checkout-lags-kajman situation produces. R1_FORCE_TABLES=1 overrides,
for the day dropping an encoder is the intent.
"""
import os
import re
from pathlib import Path

FORCE_ENV = "R1_FORCE_TABLES"

# The names the tables use for encoders, plus the one variant suffix they distinguish
# (ColEmbed-d128 is its own row in cert.tex). Descriptive suffixes such as "-8B" or
# " (4096-d)" are not captured, so a relabelling between kajman's version and this one does
# not register as a drop; a variant row vanishing does.
_ENCODER = re.compile(r"\b(NemoRet|ColEmbed|ColNomic|ColQwen|ColPali|ColBERT)(-d\d+)?")


def encoders_in(text: str) -> set[str]:
    return {m.group(0) for m in _ENCODER.finditer(text)}


def dropped_encoders(committed: str, regenerated: str) -> set[str]:
    return encoders_in(committed) - encoders_in(regenerated)


def write_table(path: Path, text: str) -> bool:
    """Write `text` to `path` unless that would drop an encoder the committed file names.

    Returns True when the file was written, False when it was left as committed."""
    path = Path(path)
    if path.exists() and not os.environ.get(FORCE_ENV):
        dropped = dropped_encoders(path.read_text(encoding="utf-8"), text)
        if dropped:
            print(f"REFUSED {path.name}: regenerating it here would drop "
                  f"{', '.join(sorted(dropped))}, which the committed table reports. The "
                  f"evidence in this checkout lags the one that produced it; left unchanged. "
                  f"Set {FORCE_ENV}=1 to overwrite anyway.")
            return False
    path.write_text(text, encoding="utf-8")
    return True
