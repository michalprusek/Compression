"""Deterministic tie-breaking for rankings handed to ranx.

Byte-identical duplicate pages (the same cover page in a report series, the same guidebook
filed twice) receive bit-identical scores. ranx orders a query's documents with an unstable
sort, and the run itself came out of ``torch.topk``, so the order among tied documents -- and
therefore which of them lands inside the top 10 -- was arbitrary and could differ between the
uncompressed and the compressed run of one pair. That is noise in every paired deficit, and at
the corrected threshold it decided a few labels (audit 2026-09-30, finding F1).

``deterministic_run`` fixes the order once: score descending, then doc_id ascending, and
replaces each score by a strictly decreasing rank value so no downstream sort can reorder the
ties. Rank-only metrics (nDCG, recall, MRR) depend only on that order, so nothing else changes.
"""

from __future__ import annotations


def deterministic_run(run: dict) -> dict:
    """query -> {doc: score} with ties broken by doc_id ascending, scores replaced by ranks."""
    out = {}
    for q, docs in run.items():
        items = sorted(docs.items(), key=lambda kv: (-float(kv[1]), str(kv[0])))
        n = len(items)
        out[q] = {str(d): float(n - i) for i, (d, _) in enumerate(items)}
    return out
