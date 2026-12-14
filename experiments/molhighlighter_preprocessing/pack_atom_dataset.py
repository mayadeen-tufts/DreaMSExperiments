"""Pack pairs, teacher probabilities and reference atom embeddings into one HDF5.

This is the atom-pair dataset the DreaMS atom-matching objective trains on. One
item = (GeMS query spectrum, reference molecule, teacher per-atom probabilities,
pair weight). Query spectra are not copied: the training code reads them from the
GeMS HDF5 (attrs["gems_hdf5"]) by row. Reference atom embeddings are stored once
per molecule and looked up by ref_mol_id.

Pairs dropped here: those where the query or the reference spectrum had no peak
matching a subformula (teacher summary warning "no labeled peaks"), because the
teacher then saw only the precursor peak.

Layout
  /pairs                          one row per pair, N rows
    query_id         str          e.g. rand50k_123
    query_gems_row   int64        row in the GeMS HDF5
    ref_spec_id      str          MassSpecGym spectrum used for the teacher
    ref_mol_id       int32        row in /molecules
    ms2deepscore     float32      pairing similarity
    bin              int8         pairing similarity bin
    w_pair           float32      pair weight (all 1 for now)
    teacher_pred_k   int16        teacher's predicted number of MCS atoms
    teacher_offsets  int64 [N+1]  pair i's probabilities are
    teacher_probs    float32      teacher_probs[teacher_offsets[i]:teacher_offsets[i+1]]
  /molecules                      one row per reference molecule, M rows
    smiles           str          atoms in RDKit Chem.MolFromSmiles order
    atom_offsets     int64 [M+1]  molecule j's atoms are
    atom_embs        [atoms, 512] atom_embs[atom_offsets[j]:atom_offsets[j+1]]
  attrs                           sources (with MD5s), counts, settings, created

Run inside the ms2deepscore env (it has h5py and pandas):
    conda activate ms2deepscore
    python pack_atom_dataset.py
"""

import argparse
import hashlib
import json
import os
import pickle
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
PRE = DATA / "molhighlighter_preprocessing"
sys.path.insert(0, str(HERE))
import buddy_io  # noqa: E402


def get_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--pairs", default=str(PRE / "pairs_rand50k/pairs.tsv"))
    p.add_argument("--teacher-dir", default=str(PRE / "teacher_rand50k"),
                   help="Holds predictions.pkl and summary.tsv")
    p.add_argument("--atoms", default=str(PRE / "flare_atoms_finetuned.npz"))
    p.add_argument("--buddy-dir", default=str(PRE / "buddy_rand50k"), help="Maps query IDs to GeMS rows")
    p.add_argument("--gems-hdf5", default=str(DATA / "GeMS/GeMS_A/GeMS_A1_DreaMS_rand50k.hdf5"),
                   help="Recorded in attrs; the training code reads query spectra from it")
    p.add_argument("--out", default=None, help="Output HDF5 (default data/molhighlighter_preprocessing/atom_pairs_rand50k.h5)")
    p.add_argument("--atom-emb-dtype", choices=["float32", "float16"], default="float32")
    p.add_argument("--limit-queries", type=int, default=None, help="Testing: only the first N queries")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.out is None:
        suffix = f"_test{a.limit_queries}" if a.limit_queries else ""
        a.out = str(PRE / f"atom_pairs_rand50k{suffix}.h5")
    for k in ["pairs", "teacher_dir", "atoms", "buddy_dir", "gems_hdf5", "out"]:
        setattr(a, k, str(Path(getattr(a, k)).resolve()))
    return a


def md5sum(path, block=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def main():
    a = get_args()
    out = Path(a.out)
    if out.exists() and not a.overwrite:
        sys.exit(f"{out} already exists; pass --overwrite to replace it")
    t0 = time.time()
    teacher_dir = Path(a.teacher_dir)

    # ---- pairs, minus those the teacher flagged
    pairs = pd.read_csv(a.pairs, sep="\t", dtype={"query_id": str, "ref_id": str})
    summary = pd.read_csv(teacher_dir / "summary.tsv", sep="\t", dtype={"query_id": str, "ref_id": str},
                          usecols=["query_id", "ref_id", "skipped", "warnings"])
    summary["drop_reason"] = summary.skipped.fillna("").where(summary.skipped.fillna("") != "",
                                                             summary.warnings.fillna(""))
    pairs = pairs.merge(summary[["query_id", "ref_id", "drop_reason"]], on=["query_id", "ref_id"],
                        how="left", validate="one_to_one")
    if pairs.drop_reason.isna().any():
        sys.exit(f"{pairs.drop_reason.isna().sum()} pairs are missing from the teacher summary")
    if a.limit_queries:
        keep_q = pairs.query_id.drop_duplicates().iloc[:a.limit_queries]
        pairs = pairs[pairs.query_id.isin(keep_q)]
    n_before = len(pairs)
    dropped = pairs[pairs.drop_reason != ""]
    drop_counts = dropped.drop_reason.value_counts().to_dict()
    pairs = pairs[pairs.drop_reason == ""].reset_index(drop=True)
    print(f"{n_before} pairs, dropped {len(dropped)} ({drop_counts}), keeping {len(pairs)} "
          f"for {pairs.query_id.nunique()} queries", flush=True)

    # ---- GeMS rows
    buddy = buddy_io.read_finished(a.buddy_dir)[["identifier", "gems_row"]].set_index("identifier")
    gems_rows = buddy.gems_row.reindex(pairs.query_id).to_numpy()
    if np.isnan(gems_rows.astype(float)).any():
        sys.exit("Some query IDs are not in the BUDDY tables")
    with h5py.File(a.gems_hdf5, "r") as f:
        n_gems = f["precursor_mz"].shape[0]
    if gems_rows.max() >= n_gems:
        sys.exit(f"GeMS row {gems_rows.max()} is beyond {a.gems_hdf5} ({n_gems} rows)")

    # ---- teacher probabilities
    with open(teacher_dir / "predictions.pkl", "rb") as f:
        preds = pickle.load(f)
    entries = [preds[(q, r)] for q, r in zip(pairs.query_id, pairs.ref_id)]
    del preds
    ref_smiles = [e["ref_smiles"] for e in entries]
    n_atoms = np.array([len(e["atom_probs"]) for e in entries], dtype=np.int64)
    teacher_offsets = np.concatenate([[0], np.cumsum(n_atoms)])
    teacher_probs = np.concatenate([np.asarray(e["atom_probs"], dtype=np.float32) for e in entries])
    pred_k = np.array([-1 if e["pred_k"] is None else e["pred_k"] for e in entries], dtype=np.int16)
    del entries

    # ---- reference molecules: keep only those used, renumbered
    atoms = np.load(a.atoms)
    atoms_info = json.loads(str(atoms["info"]))
    all_smiles = atoms["smiles"]
    all_offsets = atoms["atom_offsets"]
    smiles_index = {s: i for i, s in enumerate(all_smiles)}
    missing = sorted(set(ref_smiles) - smiles_index.keys())
    if missing:
        sys.exit(f"{len(missing)} reference SMILES have no atom embeddings, e.g. {missing[0]}")
    used = sorted({smiles_index[s] for s in ref_smiles})
    new_id = {old: new for new, old in enumerate(used)}
    ref_mol_id = np.array([new_id[smiles_index[s]] for s in ref_smiles], dtype=np.int32)
    mol_n_atoms = np.array([all_offsets[i + 1] - all_offsets[i] for i in used], dtype=np.int64)
    mol_offsets = np.concatenate([[0], np.cumsum(mol_n_atoms)])
    all_embs = atoms["atom_embs"]
    mol_embs = np.concatenate([all_embs[all_offsets[i]:all_offsets[i + 1]] for i in used]).astype(a.atom_emb_dtype)
    del all_embs

    # Every pair's teacher probabilities must line up atom by atom with its molecule.
    bad = np.flatnonzero(mol_n_atoms[ref_mol_id] != n_atoms)
    if len(bad):
        sys.exit(f"{len(bad)} pairs have a different atom count than their molecule, e.g. row {bad[0]}")

    # ---- write
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    s_dt = h5py.string_dtype()
    with h5py.File(tmp, "w") as f:
        g = f.create_group("pairs")
        g.create_dataset("query_id", data=pairs.query_id.to_numpy(dtype=object), dtype=s_dt)
        g.create_dataset("query_gems_row", data=gems_rows.astype(np.int64))
        g.create_dataset("ref_spec_id", data=pairs.ref_id.to_numpy(dtype=object), dtype=s_dt)
        g.create_dataset("ref_mol_id", data=ref_mol_id)
        g.create_dataset("ms2deepscore", data=pairs.ms2deepscore.to_numpy(np.float32))
        g.create_dataset("bin", data=pairs["bin"].to_numpy(np.int8))
        g.create_dataset("w_pair", data=np.ones(len(pairs), dtype=np.float32))
        g.create_dataset("teacher_pred_k", data=pred_k)
        g.create_dataset("teacher_offsets", data=teacher_offsets)
        g.create_dataset("teacher_probs", data=teacher_probs)
        m = f.create_group("molecules")
        m.create_dataset("smiles", data=np.array([all_smiles[i] for i in used], dtype=object), dtype=s_dt)
        m.create_dataset("atom_offsets", data=mol_offsets)
        m.create_dataset("atom_embs", data=mol_embs)
        f.attrs.update({
            "gems_hdf5": a.gems_hdf5,
            "pairs_tsv": a.pairs, "pairs_md5": md5sum(a.pairs),
            "teacher_dir": a.teacher_dir, "teacher_predictions_md5": md5sum(teacher_dir / "predictions.pkl"),
            "atoms_npz": a.atoms, "atoms_md5": md5sum(a.atoms),
            "flare_weights": atoms_info["weights"], "flare_checkpoint": atoms_info["checkpoint"],
            "flare_checkpoint_md5": atoms_info["checkpoint_md5"],
            "n_pairs": len(pairs), "n_queries": int(pairs.query_id.nunique()), "n_molecules": len(used),
            "n_pairs_dropped": len(dropped), "dropped_reasons": json.dumps(drop_counts),
            "atom_emb_dim": int(mol_embs.shape[1]), "atom_emb_dtype": a.atom_emb_dtype,
            "limit_queries": a.limit_queries or 0,
            "atom_order": "RDKit Chem.MolFromSmiles(smiles) for both teacher_probs and atom_embs",
            "created": datetime.now().isoformat(timespec="seconds"),
        })
    os.replace(tmp, out)
    size_mb = out.stat().st_size / 2**20
    print(f"Wrote {len(pairs)} pairs, {len(used)} molecules ({mol_offsets[-1]} atoms) to {out} "
          f"({size_mb:.0f} MB, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
