"""SpecTail bake-off: spectral head--tail quantization (+ expanded-binarization
competitor) on cached multi-vector embeddings, reusing the r1_grid harness.

Motivated by the R1 findings: the uncentered spectrum's head carries scoring signal
(composition rule i), which plain sign-binarization destroys --- so spend int8 bits on
the top-``head`` eigendirections and 1 bit each on the isotropic tail. See
docs/superpowers/specs/2026-07-18-spectail-design.md.

Fits (uncentered eigenbasis, random orthogonal expansion) are cached next to the other
r1 fit artifacts and keyed by (dataset, model), matching the checkpoint-intrinsic story
of RQ4. Run dirs are r1_frontier-compatible (methods ss{h}, xb2, pool50-ss{h}).

    # In-domain bake-off, ColNomic, GPU:
    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_spectral.py \
        --model colnomic-multimodal-7b --dataset vidore_v3 --point all --device cuda
    # wide-tier certification run:
    ... --dataset vidore_v3 --point all --point-label wide19k --only ss16
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np


def fit_random_basis(cache, page_indices, d: int, out_path: Path, sample_pages: int = 200) -> None:
    """Control for the spectral claim: a Haar-random orthogonal basis with per-dimension
    variances measured in THAT basis on the same fit sample --- isolates 'multi-bit
    scalar quantization after any decorrelating rotation' from 'quantization aligned
    with the checkpoint's eigenspectrum'. Saves the same npz schema as the eigenbasis."""
    import torch

    rng = np.random.default_rng(1)
    q, _r = np.linalg.qr(rng.standard_normal((d, d)))
    v = torch.from_numpy(q.astype(np.float64))
    take = list(np.random.default_rng(0).choice(page_indices,
                size=min(sample_pages, len(page_indices)), replace=False))
    ssq = torch.zeros(d, dtype=torch.float64)
    n = 0
    for _gi, page in cache.iter_pages(take, device="cpu"):
        p = page.to(torch.float64)
        p = p[p.norm(dim=-1) > 1e-6]
        y = p @ v
        ssq += (y * y).sum(dim=0)
        n += len(p)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, components=q.astype(np.float32),
             eigenvalues=(ssq / max(n, 1)).to(torch.float32).numpy())
    print(f"[fit] random orthogonal basis on {len(take)} pages ({n} tokens) -> {out_path}")


def fit_diagonal_basis(cache, page_indices, d: int, out_path: Path, sample_pages: int = 200) -> None:
    """The UNROTATED control (2026-09-05): identity basis with per-coordinate second moments as
    the scales, on the same deterministic page sample as the eigenbasis. Feeding it to the EigQ
    quantizer gives Lloyd--Max scalar bits per native coordinate with no rotation at all, which is
    the control the Haar-random basis (rq) does not provide: rq shows the EIGENbasis is not the
    active ingredient; this shows whether ANY decorrelating rotation is. Same npz schema."""
    import torch

    rng = np.random.default_rng(0)
    take = list(rng.choice(page_indices, size=min(sample_pages, len(page_indices)), replace=False))
    diag = torch.zeros(d, dtype=torch.float64)
    n = 0
    for _gi, page in cache.iter_pages(take, device="cpu"):
        p = page.to(torch.float64)
        p = p[p.norm(dim=-1) > 1e-6]
        diag += (p * p).sum(dim=0)
        n += len(p)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, components=np.eye(d, dtype=np.float32),
             eigenvalues=(diag / max(n, 1)).to(torch.float32).numpy())
    print(f"[fit] diagonal (unrotated) scales on {len(take)} pages ({n} tokens) -> {out_path}")


def fit_spectral_basis(cache, page_indices, d: int, out_path: Path, sample_pages: int = 200,
                       fit_seed: int = 0) -> None:
    """Uncentered eigenbasis of the token second-moment matrix, descending eigenvalue
    order, fit on a deterministic page sample (RQ4: ~2 pages already saturate the fit;
    200 is comfortable). fit_seed redraws *which* pages are sampled, so repeating a
    1-page fit across seeds measures how much the fit depends on the page you pick.
    Saves npz {components [D, D], eigenvalues [D]}."""
    import torch

    rng = np.random.default_rng(fit_seed)
    take = list(rng.choice(page_indices, size=min(sample_pages, len(page_indices)), replace=False))
    m = torch.zeros(d, d, dtype=torch.float64)
    n = 0
    for _gi, page in cache.iter_pages(take, device="cpu"):
        p = page.to(torch.float64)
        p = p[p.norm(dim=-1) > 1e-6]
        m += p.T @ p
        n += len(p)
    evals, evecs = torch.linalg.eigh(m / max(n, 1))
    order = torch.argsort(evals, descending=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, components=evecs[:, order].to(torch.float32).numpy(),
             eigenvalues=evals[order].to(torch.float32).numpy())
    print(f"[fit] spectral basis on {len(take)} pages ({n} tokens) -> {out_path}")


def fit_expansion(d: int, m: int, out_path: Path) -> None:
    """Random orthogonal-tiled expansion [D, m]: ceil(m/D) stacked Haar-orthogonal
    bases trimmed to m columns; decode = least-squares pseudo-inverse (a scaled
    transpose when m is a multiple of D)."""
    rng = np.random.default_rng(0)
    blocks = []
    while sum(b.shape[1] for b in blocks) < m:
        q, _r = np.linalg.qr(rng.standard_normal((d, d)))
        blocks.append(q)
    e = np.concatenate(blocks, axis=1)[:, :m]
    dec = np.linalg.solve(e @ e.T + 1e-6 * np.eye(d), e)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, expansion=e.astype(np.float32), decode=dec.astype(np.float32))
    print(f"[fit] {m}-bit orthogonal-tiled expansion -> {out_path}")


def fit_expansion_aniso(ss_path: Path, m: int, alpha: float, out_path: Path) -> None:
    """Anisotropy-matched sign directions: e_k = V diag(lambda^alpha) g_k with Gaussian
    g_k, normalized --- hyperplanes distributed like the token spectrum itself
    (alpha=0: uniform LSH; larger alpha: bits concentrate in the head). Decode is the
    least-squares pseudo-inverse (EE^T)^{-1}E, precomputed at fit time."""
    z = np.load(ss_path)
    v, lam = z["components"], np.clip(z["eigenvalues"], 0, None)
    d = v.shape[0]
    rng = np.random.default_rng(0)
    g = rng.standard_normal((d, m))
    e = v @ (np.power(lam, alpha)[:, None] * g)
    e /= np.clip(np.linalg.norm(e, axis=0, keepdims=True), 1e-12, None)
    dec = np.linalg.solve(e @ e.T + 1e-6 * np.eye(d), e)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, expansion=e.astype(np.float32), decode=dec.astype(np.float32))
    print(f"[fit] aniso expansion m={m} alpha={alpha} -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--point", default="all", help="ladder size or 'all' (full corpus)")
    ap.add_argument("--seed", default="s0")
    ap.add_argument("--point-label", default=None,
                    help="run-dir point label override (e.g. wide19k when --point all on vidore)")
    ap.add_argument("--heads", default="8,16,32", help="comma-separated int8 head widths")
    ap.add_argument("--with-xb", action="store_true", help="include the 2D expanded-binary competitor")
    ap.add_argument("--with-baselines", action="store_true",
                    help="also run full precision and 1-bit binarization, so a checkpoint "
                         "with no PCA/PQ fits can still be certified end to end")
    ap.add_argument("--aniso", default=None,
                    help="comma-separated anisotropy-matched configs '<m>a<alpha*10>', e.g. 192a05,256a05")
    ap.add_argument("--xbm", default=None,
                    help="comma-separated orthogonal-tiled expansion widths in bits, e.g. 192,384")
    ap.add_argument("--eq", default=None,
                    help="comma-separated eigen-scaled Lloyd-Max bit widths, e.g. 1,2,3")
    ap.add_argument("--resq", default=None,
                    help="comma-separated residual-quantizer bit widths (needs a codec fitted by "
                         "scripts/r1_fit_resq.py). Named resq<b>, NOT rq<b>: rq is the "
                         "Haar-random-basis control and three scripts filter it out by prefix.")
    ap.add_argument("--resq-k", type=int, default=1024, help="centroid count of the codec to load")
    ap.add_argument("--basis", default="spectral", choices=["spectral", "random", "diagonal"],
                    help="quantization basis: checkpoint eigenbasis (eq*) or Haar-random control (rq*)")
    ap.add_argument("--ss-basis", default=None,
                    help="explicit basis npz (foreign-fit ablation); combine with --tag-suffix")
    ap.add_argument("--fit-tag", default=None,
                    help="value recorded in the ledger's fit_tag column. Defaults to "
                         "'<dataset>-spectail', which names where the run was SCORED. A "
                         "cross-corpus run loads its basis with --ss-basis from another "
                         "corpus, and the default would then record the wrong provenance: "
                         "set this to name where the basis was FITTED.")
    ap.add_argument("--tag-suffix", default="",
                    help="run-dir tag suffix for fit-transfer runs (avoids skip-glob collision)")
    ap.add_argument("--fit-pages", type=int, default=200,
                    help="fit sample size in pages (fit-size ablation)")
    ap.add_argument("--fit-seed", type=int, default=0,
                    help="redraws which pages the fit samples (fit-page-identity ablation)")
    ap.add_argument("--queries-npz", default=None,
                    help="explicit query dump (required once a dataset has more than one "
                         "_queries_*.npz, e.g. the per-language dumps)")
    ap.add_argument("--fit-domain", default=None,
                    help="restrict the fit sample to pages whose doc_id starts with this "
                         "prefix (cross-topic transfer: fit on one domain, score on all)")
    ap.add_argument("--with-pool", action="store_true", help="include pool50->ss{h} compositions")
    ap.add_argument("--only", default=None, help="comma-separated method-name filter")
    ap.add_argument("--cache-dir", action="append",
                    help="explicit cache source(s), in corpus block order; omit to let "
                         "resolve_cache_sources pick pooled-or-subset dirs correctly")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--transform-workers", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=100)
    a = ap.parse_args()

    from bench import paths
    from bench.config import load_model_config
    from bench.mvcomp.cache_index import CorpusCache
    from bench.mvcomp.offline import MethodSpec
    from bench.schema import load_corpus, load_qrels, qrels_to_ranx_dict
    from r1_dump_queries import load_query_npz
    from r1_grid import (_resolve_queries_npz, _resolve_subset, measure_avg_tokens,
                         resolve_cache_sources, run_grid)

    model_name = load_model_config(a.model).name
    corpus = load_corpus(a.dataset)
    # Never assemble the cache list here. ColEmbed on ViDoRe has no mv_pooled_all -- its cache is
    # split into per-subset dirs that CorpusCache concatenates BY POSITION, so any order but the
    # corpus's own block order silently retrieves the wrong document for every page whose block
    # moved. Hard-coding mv_pooled_all made this script skip ColEmbed with a FileNotFoundError,
    # which was at least loud; globbing the subsets instead would have been the silent version.
    cache = CorpusCache(resolve_cache_sources(a.cache_dir, a.dataset, model_name, corpus))
    _, first_page = next(cache.iter_pages([0], device="cpu"))
    d = int(first_page.shape[-1])
    page_indices, doc_ids, manifest_queries = _resolve_subset(a.point, a.seed, a.dataset, corpus)

    fits = paths.INDEX_DIR / a.dataset / model_name / "_r1_fits"
    # The fit sample is drawn from the scored pages by default; --fit-domain narrows it to
    # one topic so the basis can be fitted on domain X and scored on the whole corpus.
    fit_pool = page_indices
    if a.fit_domain:
        fit_pool = [pi for pi, did in zip(page_indices, doc_ids)
                    if str(did).startswith(a.fit_domain)]
        assert fit_pool, f"--fit-domain {a.fit_domain} matched no page in this subset"
        print(f"[fit] restricted to {len(fit_pool)} pages under '{a.fit_domain}'")
    if a.ss_basis:
        ss_path = Path(a.ss_basis)
        assert ss_path.exists(), f"--ss-basis not found: {ss_path}"
    elif a.basis == "random":
        ss_path = fits / "rb_basis.npz"
        if not ss_path.exists():
            fit_random_basis(cache, fit_pool, d, ss_path, sample_pages=a.fit_pages)
    elif a.basis == "diagonal":
        ss_path = fits / "ub_basis.npz"
        if not ss_path.exists():
            fit_diagonal_basis(cache, fit_pool, d, ss_path, sample_pages=a.fit_pages)
    else:
        dom_tag = f"_d{a.fit_domain.strip('/').replace('/', '-')}" if a.fit_domain else ""
        if a.fit_pages == 200 and a.fit_seed == 0 and not dom_tag:
            ss_path = fits / "ss_basis.npz"
        else:
            seed_tag = "" if a.fit_seed == 0 else f"r{a.fit_seed}"
            ss_path = fits / f"ss_basis_fs{a.fit_pages}{seed_tag}{dom_tag}.npz"
        if not ss_path.exists():
            fit_spectral_basis(cache, fit_pool, d, ss_path, sample_pages=a.fit_pages,
                               fit_seed=a.fit_seed)
    xb_path = fits / f"xb_expansion_{2 * d}.npz"

    heads = [int(h) for h in a.heads.split(",") if h.strip()]
    specs = [MethodSpec(name=f"ss{h}", ss_path=str(ss_path), ss_head=h) for h in heads]
    if a.with_baselines:
        specs = [MethodSpec(name="full"), MethodSpec(name="bin", binary=True)] + specs
    eq_prefix = {"random": "rq", "diagonal": "uq"}.get(a.basis, "eq")
    for b in (int(x) for x in a.eq.split(",") if x.strip()) if a.eq else []:
        specs.append(MethodSpec(name=f"{eq_prefix}{b}", ss_path=str(ss_path), eq_bits=b))
    if a.resq:
        # The codec filename carries k and bits and nothing else, so a non-default fit sample
        # would silently reuse (or overwrite) the pre-registered codec and be reported as it.
        # The spectral basis solves this by tagging fit params into its filename; the codec is
        # pre-registered at one sample, so it refuses anything else instead. (This class of bug
        # already destroyed one published PCA basis here -- see PAPER_LOG, "refit smaller".)
        assert a.fit_pages == 200 and a.fit_seed == 0 and not a.fit_domain, (
            "the residual codec is pre-registered at 200 fit pages, seed 0, no fit-domain "
            f"(got pages={a.fit_pages}, seed={a.fit_seed}, domain={a.fit_domain}); "
            "PREREGISTRATION_resq.md fixes the sample")
        # K is not in the spec name, so run_grid's skip-glob cannot tell two K values apart: a
        # second run at another K would find the first run's directory and report ITS numbers,
        # bytes and all. K is pre-registered, so refuse rather than rename.
        assert a.resq_k == 1024, (
            f"K={a.resq_k}: K=1024 is pre-registered (PREREGISTRATION_resq.md), and the spec "
            "name carries only the bit width, so a sweep would collide with the skip-glob")
        # --ss-basis redirects the EigQ/ss basis to a foreign corpus but has no residual-codec
        # equivalent, so a run combining the two would score EigQ cross-corpus and ResQ locally
        # while stamping ONE fit_tag on both rows.
        assert not a.ss_basis, (
            "--resq with --ss-basis would stamp one fit_tag on a cross-fitted EigQ row and a "
            "locally-fitted ResQ row; there is no --resq-codec override")
    for b in (int(x) for x in a.resq.split(",") if x.strip()) if a.resq else []:
        rp = fits / f"resq_k{a.resq_k}_b{b}.npz"
        assert rp.exists(), (f"no residual codec at {rp}; fit it first with "
                             f"scripts/r1_fit_resq.py --model {a.model} --dataset {a.dataset}")
        # The filename carries k and bits; everything else that makes a codec the RIGHT one --
        # which checkpoint, which corpus, which page subset, which width -- is inside the file.
        # Check it here, where the model, dataset, point and d are all known.
        cmeta = json.loads(str(np.load(rp)["meta"]))
        for key, want in (("model", model_name), ("dataset", a.dataset), ("point", a.point),
                          ("d", d), ("k", a.resq_k), ("bits", b), ("fit_pages", 200),
                          ("fit_seed", 0)):
            assert cmeta.get(key) == want, (
                f"{rp} was fitted with {key}={cmeta.get(key)!r}, this run needs {want!r}")
        specs.append(MethodSpec(name=f"resq{b}", resq_path=str(rp), resq_bits=b))
    if a.with_xb:
        if not xb_path.exists():
            fit_expansion(d, 2 * d, xb_path)
        specs.append(MethodSpec(name="xb2", xb_path=str(xb_path)))
    for m in (int(x) for x in a.xbm.split(",") if x.strip()) if a.xbm else []:
        p = fits / f"xb_expansion_{m}.npz"
        if not p.exists():
            fit_expansion(d, m, p)
        specs.append(MethodSpec(name=f"xb{m}", xb_path=str(p)))
    for token in (a.aniso.split(",") if a.aniso else []):
        m_str, al_str = token.split("a")  # e.g. 192a05 -> m=192, alpha=0.5
        m, alpha = int(m_str), float(al_str) / 10
        ap_path = fits / f"aniso_m{m}_a{al_str}.npz"
        if not ap_path.exists():
            fit_expansion_aniso(ss_path, m, alpha, ap_path)
        specs.append(MethodSpec(name=f"sba{m}a{al_str}", xb_path=str(ap_path)))
    if a.with_pool:
        # replace(), not a field-by-field rebuild: the old form listed five fields and so
        # silently dropped `binary`, `eq_bits`, `resq_path` and `resq_bits`, turning
        # pool50-bin into un-binarized pool50 and pool50-eq2 into pool50-ss0 -- a full-precision
        # score under a compressed name, at compressed bytes. No campaign script has ever passed
        # --with-pool (checked against every .sh and against the ledger, whose composed-pool
        # rows all come from the hierarchical ladders), so this fix moves no existing number.
        specs += [replace(s, name=f"pool50-{s.name}", pool_ratios=(0.5,)) for s in list(specs)]
    if a.only:
        want = {s.strip() for s in a.only.split(",")}
        specs = [s for s in specs if s.name in want]
        if not specs:
            raise SystemExit(f"--only matched nothing; have {[s.name for s in specs]}")

    qrels = load_qrels(a.dataset)
    qpath = _resolve_queries_npz(a.queries_npz, paths.INDEX_DIR, a.dataset, model_name)
    dump_uids, dump_embs = load_query_npz(qpath)
    qrels_by_q: dict[str, set] = {}
    for row in qrels.itertuples(index=False):
        qrels_by_q.setdefault(str(row.query_uid), set()).add(str(row.doc_id))
    subset_docs = set(map(str, doc_ids))
    uids, q_embs = [], []
    for u, e in zip(map(str, dump_uids), dump_embs):
        if manifest_queries is not None and u not in manifest_queries:
            continue
        if not (qrels_by_q.get(u, set()) & subset_docs):
            continue
        uids.append(u)
        q_embs.append(e)
    qrels_dict = qrels_to_ranx_dict(qrels[qrels["query_uid"].astype(str).isin(set(uids))])
    avg_tokens = measure_avg_tokens(cache, page_indices, device=a.device)
    point_label = a.point_label or a.point
    print(f"{a.dataset}/{model_name} point={point_label}: {len(page_indices)} pages, "
          f"{len(uids)} queries, d={d}, specs={[s.name for s in specs]}")

    results = run_grid(
        cache=cache, page_indices=page_indices, doc_ids=doc_ids, uids=uids, q_embs=q_embs,
        specs=specs, qrels_dict=qrels_dict, runs_dir=paths.RUNS_DIR,
        model=model_name, dataset=a.dataset, point=point_label, seed=a.seed,
        fit_tag=a.fit_tag or f"{a.dataset}-spectail", d_native=d, avg_tokens=avg_tokens,
        top_k=a.top_k, device=a.device, transform_workers=a.transform_workers,
        tag_suffix=a.tag_suffix,
    )
    for r in results:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
