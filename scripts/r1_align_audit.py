"""Audit every run dir whose page index could have been built from MULTIPLE cache dirs for
the cache-ORDER misalignment signature.

CorpusCache concatenates its sources positionally with no doc ids, so a permuted --cache-dir
list retrieves the wrong document for every page whose block moved. That does not raise and it
does not score zero overall -- it scores zero *inside the subsets that moved*, and the subsets
that kept their offset carry a plausible-looking mean (the bug that cost four ColEmbed/ViDoRe
pooling runs: nDCG@10 0.2355 reported against a true 0.6375).

So the detector is per-subset, not global: flag any run where at least one ViDoRe subset has a
near-zero top-100 hit rate while another subset is healthy.

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_align_audit.py
"""
import glob, json, sys
import pandas as pd

pats = ['runs/*nemotron-colembed-v2-8b_vidore_v3*', 'runs/*wide19k*', 'runs/*wide40k*', 'runs/*wide150k*']
dirs = sorted({d for p in pats for d in glob.glob(p)})
print(f'auditing {len(dirs)} run dirs', flush=True)
flagged = []
for i, d in enumerate(dirs):
    try:
        df = pd.read_parquet(f'{d}/run.parquet', columns=['query_uid', 'doc_id'])
        qrels = json.load(open(f'{d}/qrels.json'))
    except Exception as e:
        print('ERR', d, e, flush=True); continue
    rel = {(q, dd) for q, v in qrels.items() for dd in v}
    df['query_uid'] = df.query_uid.astype(str); df['doc_id'] = df.doc_id.astype(str)
    df['hit'] = [(q, dd) in rel for q, dd in zip(df.query_uid, df.doc_id)]
    df['sub'] = df.query_uid.str.split('/').str[0]
    hr = df.groupby(['sub', 'query_uid']).hit.any().groupby('sub').mean()
    if len(hr) > 1 and hr.min() < 0.05 and hr.max() > 0.30:
        flagged.append((d, hr.to_dict()))
        print('!! MISALIGNED', d, {k: round(v, 3) for k, v in hr.items()}, flush=True)
    if i % 50 == 0:
        print(f'  ..{i}/{len(dirs)}', flush=True)
print(f'DONE: {len(flagged)} flagged of {len(dirs)}', flush=True)
