"""Pick MassSpecGym references for GeMS queries using saved MS2DeepScore embeddings.

MS2DeepScore's cosine similarity estimates the Tanimoto similarity of the two
spectra's molecules. Following MS2DeepScore's training strategy, pairs are spread
across similarity bins so that each bin is about equally common over the whole
pair set, rather than mostly dissimilar pairs as random pairing would give.

Steps
  1. Load query and reference embeddings (from embed_ms2deepscore.py).
     Queries: GeMS spectra BUDDY gave a formula (optionally FDR-filtered).
     References: MassSpecGym spectra in the chosen folds (default: train).
  2. Score every query against every reference in chunks. For each query and
     bin, keep up to --candidates-per-bin random references, at most one
     spectrum per reference molecule (first InChIKey block). The full score
     matrix is never stored.
  3. Choose --pairs-per-query references per query. Bins are filled from the
     scarcest to the most common, each toward an equal share of all pairs;
     scarce high-similarity bins take what exists and the common bins absorb
     the rest. A query never gets the same reference molecule twice, and at
     most --max-per-bin-per-query of its pairs come from any one bin.
  4. Write pairs.tsv (query_id, ref_id, score, bin, ...) for
     run_molhighlighter_inference.py, plus summary.json.

Run inside the ms2deepscore env:
    conda activate ms2deepscore
    python pair_ms2deepscore.py --out-dir data/molhighlighter_preprocessing/pairs_rand50k
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DATA = REPO_ROOT / "data"
sys.path.insert(0, str(HERE))
import buddy_io  # noqa: E402


def get_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--query-emb", default=str(DATA / "ms2deepscore/embeddings_rand50k.h5"))
    p.add_argument("--ref-emb", default=str(DATA / "ms2deepscore/embeddings_massspecgym.h5"))
    p.add_argument("--buddy-dir", default=str(DATA / "molhighlighter_preprocessing/buddy_rand50k"),
                   help="Only queries with a BUDDY formula are paired")
    p.add_argument("--max-fdr", type=float, default=None, help="Optional BUDDY FDR cutoff for queries")
    p.add_argument("--ref-folds", nargs="+", default=["train"], help="MassSpecGym folds allowed as references")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--pairs-per-query", type=int, default=5)
    p.add_argument("--bin-edges", type=float, nargs="+", default=[round(x * 0.1, 1) for x in range(11)],
                   help="Similarity bin edges; scores outside the outer edges are clipped into the end bins")
    p.add_argument("--max-per-bin-per-query", type=int, default=2,
                   help="At most this many of a query's pairs come from one bin, so every query "
                        "gets a mix of similarities")
    p.add_argument("--candidates-per-bin", type=int, default=10,
                   help="Random candidate references kept per query and bin")
    p.add_argument("--chunk-size", type=int, default=512, help="Queries scored at once")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit-queries", type=int, default=None, help="Testing: only the first N queries")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    for k in ["query_emb", "ref_emb", "buddy_dir", "out_dir"]:
        setattr(a, k, str(Path(getattr(a, k)).resolve()))
    return a


def load_embeddings(path, extra=()):
    with h5py.File(path, "r") as f:
        ids = f["ids"].asstr()[:]
        emb = f["embeddings"][:].astype(np.float32)
        cols = {k: (f[k].asstr()[:] if f[k].dtype.kind == "O" else f[k][:]) for k in extra}
        attrs = dict(f.attrs)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-12)
    return ids, emb, cols, attrs


def main():
    a = get_args()
    out_dir = Path(a.out_dir)
    if (out_dir / "pairs.tsv").exists() and not a.overwrite:
        sys.exit(f"{out_dir} already has pairs.tsv; pass --overwrite to replace it")
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    # ---- queries
    q_ids, q_emb, _, q_attrs = load_embeddings(a.query_emb)
    buddy = buddy_io.read_finished(a.buddy_dir, with_formula_only=True)
    if a.max_fdr is not None:
        buddy = buddy[buddy.estimated_fdr <= a.max_fdr]
    keep_q = np.isin(q_ids, buddy.identifier.to_numpy())
    q_ids, q_emb = q_ids[keep_q], q_emb[keep_q]
    if a.limit_queries:
        q_ids, q_emb = q_ids[:a.limit_queries], q_emb[:a.limit_queries]

    # ---- references
    r_ids, r_emb, r_cols, r_attrs = load_embeddings(a.ref_emb, extra=("fold", "inchikey14"))
    keep_r = np.isin(r_cols["fold"], a.ref_folds)
    r_ids, r_emb, r_mol = r_ids[keep_r], r_emb[keep_r], r_cols["inchikey14"][keep_r]
    _, r_mol_idx = np.unique(r_mol, return_inverse=True)
    if q_attrs.get("model_md5") != r_attrs.get("model_md5"):
        sys.exit("Query and reference embeddings came from different MS2DeepScore models")
    print(f"{len(q_ids)} queries (of {keep_q.size}), {len(r_ids)} reference spectra "
          f"({r_mol_idx.max() + 1} molecules) in folds {a.ref_folds}", flush=True)

    edges = np.asarray(a.bin_edges, dtype=np.float64)
    n_bins, K, Q = len(edges) - 1, a.candidates_per_bin, len(q_ids)
    cand_ref = np.full((Q, n_bins, K), -1, dtype=np.int32)
    cand_score = np.full((Q, n_bins, K), np.nan, dtype=np.float32)
    avail = np.zeros((Q, n_bins), dtype=np.int64)        # reference molecules per query and bin
    hist_edges = np.linspace(-1, 1, 201)
    hist = np.zeros(len(hist_edges) - 1, dtype=np.int64)  # all query-reference scores

    # ---- 2. score in chunks, keep a random candidate shortlist per bin
    for start in range(0, Q, a.chunk_size):
        S = q_emb[start:start + a.chunk_size] @ r_emb.T
        hist += np.histogram(S, bins=hist_edges)[0]
        B = np.clip(np.digitize(S, edges[1:-1]), 0, n_bins - 1)
        for i in range(S.shape[0]):
            qi = start + i
            perm = rng.permutation(S.shape[1])          # random order, then first spectrum per molecule
            mol_p = r_mol_idx[perm]
            bin_p = B[i, perm]
            key = mol_p.astype(np.int64) * n_bins + bin_p
            _, first = np.unique(key, return_index=True)  # one spectrum per (molecule, bin)
            first.sort()
            sel = perm[first]
            sel_bins = B[i, sel]
            for b in range(n_bins):
                idx = sel[sel_bins == b]
                avail[qi, b] = len(idx)
                take = idx[:K]
                cand_ref[qi, b, :len(take)] = take
                cand_score[qi, b, :len(take)] = S[i, take]
        print(f"  scored {min(start + a.chunk_size, Q)}/{Q} queries", flush=True)

    # ---- 3. choose pairs, balancing bins across the whole set
    slots = np.full(Q, a.pairs_per_query)
    used_mols = [set() for _ in range(Q)]
    next_c = np.zeros((Q, n_bins), dtype=np.int64)      # next unused candidate per query and bin
    taken = np.zeros((Q, n_bins), dtype=np.int64)       # pairs chosen per query and bin
    chosen = []                                          # (query index, ref index, bin, score)
    order = np.argsort(np.minimum(avail, K).sum(axis=0), kind="stable")   # scarcest bins first
    remaining_bins = n_bins
    for b in order:
        target = int(round(slots.sum() / remaining_bins))
        remaining_bins -= 1
        got = 0
        while got < target:
            eligible = np.flatnonzero((slots > 0) & (taken[:, b] < a.max_per_bin_per_query)
                                      & (next_c[:, b] < np.minimum(avail[:, b], K)))
            if len(eligible) == 0:
                break
            rng.shuffle(eligible)
            progress = False
            for qi in eligible:
                if got >= target:
                    break
                while next_c[qi, b] < min(avail[qi, b], K):
                    ri = cand_ref[qi, b, next_c[qi, b]]
                    next_c[qi, b] += 1
                    if r_mol_idx[ri] not in used_mols[qi]:
                        used_mols[qi].add(r_mol_idx[ri])
                        chosen.append((qi, ri, b, cand_score[qi, b, next_c[qi, b] - 1]))
                        slots[qi] -= 1
                        taken[qi, b] += 1
                        got += 1
                        progress = True
                        break
            if not progress:
                break

    # Top-up: a query can end with free slots when the bins where it still has
    # candidates (and room under the cap) were already full. Fill those slots from
    # its allowed bins, least-used bins first.
    bin_counts = np.bincount([c[2] for c in chosen], minlength=n_bins)
    for qi in np.flatnonzero(slots > 0):
        for b in np.argsort(bin_counts, kind="stable"):
            while (slots[qi] > 0 and taken[qi, b] < a.max_per_bin_per_query
                   and next_c[qi, b] < min(avail[qi, b], K)):
                ri = cand_ref[qi, b, next_c[qi, b]]
                next_c[qi, b] += 1
                if r_mol_idx[ri] not in used_mols[qi]:
                    used_mols[qi].add(r_mol_idx[ri])
                    chosen.append((qi, ri, b, cand_score[qi, b, next_c[qi, b] - 1]))
                    slots[qi] -= 1
                    taken[qi, b] += 1
                    bin_counts[b] += 1

    # ---- 4. write outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = pd.DataFrame({
        "query_id": [q_ids[c[0]] for c in chosen],
        "ref_id": [r_ids[c[1]] for c in chosen],
        "ref_inchikey14": [r_mol[c[1]] for c in chosen],
        "ms2deepscore": [round(float(c[3]), 5) for c in chosen],
        "bin": [int(c[2]) for c in chosen],
        "bin_range": [f"[{edges[c[2]]:.2f},{edges[c[2] + 1]:.2f})" for c in chosen],
    }).sort_values(["query_id", "ms2deepscore"], ascending=[True, False])
    pairs.to_csv(out_dir / "pairs.tsv", sep="\t", index=False)

    per_query = pd.Series(a.pairs_per_query - slots)
    summary = {
        "settings": {k: v for k, v in vars(a).items()},
        "query_model_md5": q_attrs.get("model_md5"), "n_queries": Q,
        "n_reference_spectra": len(r_ids), "n_reference_molecules": int(r_mol_idx.max() + 1),
        "n_pairs": len(pairs),
        "pairs_per_bin": {f"[{edges[b]:.2f},{edges[b + 1]:.2f})": int((pairs.bin == b).sum()) for b in range(n_bins)},
        "queries_with_any_candidate_per_bin": {f"[{edges[b]:.2f},{edges[b + 1]:.2f})": int((avail[:, b] > 0).sum())
                                               for b in range(n_bins)},
        "pairs_per_query_counts": {int(k): int(v) for k, v in per_query.value_counts().sort_index().items()},
        "all_scores_histogram": {"edges": hist_edges.round(3).tolist(), "counts": hist.tolist()},
        "seconds": round(time.time() - t0, 1),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {len(pairs)} pairs for {Q} queries to {out_dir}")
    print("Pairs per bin:", summary["pairs_per_bin"])
    print("Queries with candidates per bin:", summary["queries_with_any_candidate_per_bin"])
    print("Pairs per query:", summary["pairs_per_query_counts"])


if __name__ == "__main__":
    main()
