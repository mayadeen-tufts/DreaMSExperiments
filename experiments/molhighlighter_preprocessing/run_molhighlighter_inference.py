"""Run a trained MolHighlighter model on (GeMS query, MassSpecGym reference) pairs.

For each pair, the model sees the query spectrum, the reference spectrum and the
reference molecule, and predicts for every atom of the reference molecule the
probability that it is part of the maximum common substructure (MCS) with the
unknown query molecule. No query SMILES is needed.

Inputs
  --pairs        TSV with columns query_id (e.g. rand50k_123) and ref_id
                 (e.g. MassSpecGymID0000001). Other columns are carried through.
  GeMS side      BUDDY batch tables (formula, precursor m/z) and their subformula
                 labels (one subfolder per batch).
  MassSpecGym    the official MassSpecGym.tsv (SMILES, formula, precursor m/z) and
                 its subformula labels (one JSON per spectrum).
  Model          a MolHighlighter test YAML; paths in it are taken relative to the
                 MolHighlighter repo root.

Outputs (in --out-dir)
  predictions.pkl  {(query_id, ref_id): {"ref_smiles", "atom_probs", "pred_k"}}
                   atom_probs follow RDKit atom order of Chem.MolFromSmiles(ref_smiles).
                   pred_k is the predicted number of MCS atoms.
  summary.tsv      one row per pair: atom count, atoms with probability >= 0.5,
                   predicted MCS size, and any warnings.
  run_info.json    settings, checkpoint, counts.

Spectrum processing copies MolHighlighter's MCSDataset (src/data/dataset.py) so the
model sees inputs prepared the same way as in training.

Run inside the molhighlighter env, on a GPU node for real runs:
    conda activate molhighlighter
    python run_molhighlighter_inference.py --pairs pairs.tsv --out-dir OUT
"""

import argparse
import json
import os
import pickle
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_MH_ROOT = REPO_ROOT.parent / "MolHighlighter-MSGym-retrain"
DATA = REPO_ROOT / "data"

sys.path.insert(0, str(HERE))
import buddy_io  # noqa: E402

PRECURSOR_INTENSITY = 1.1   # MCSDataset default
MAX_PEAKS = 50              # MCSDataset keeps the 50 most intense peaks
GEMS_ID_PREFIX = "rand50k_"


def get_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--pairs", required=True, help="TSV with query_id and ref_id columns")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--mh-root", default=str(DEFAULT_MH_ROOT), help="MolHighlighter repo")
    p.add_argument("--config", default="msgym_retrain/configs/test_comparable_finetune.yaml",
                   help="MolHighlighter test YAML, relative to --mh-root")
    p.add_argument("--checkpoint", default=None, help="Override the YAML's checkpoint_path")
    p.add_argument("--gems-buddy-dir", default=str(DATA / "molhighlighter_preprocessing/buddy_rand50k"))
    p.add_argument("--gems-labels-dir", default=str(DATA / "molhighlighter_preprocessing/subformulae_rand50k_precmz"))
    p.add_argument("--msg-tsv", default=str(DATA / "massspecgym/MassSpecGym.tsv"))
    p.add_argument("--msg-labels-dir", default=str(DATA / "massspecgym/subformulae"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    # The script later changes into the MolHighlighter repo, so fix paths given
    # relative to where it was started. (--config and --checkpoint stay relative
    # to the MolHighlighter repo, like the paths inside its YAML files.)
    for k in ["pairs", "out_dir", "mh_root", "gems_buddy_dir", "gems_labels_dir", "msg_tsv", "msg_labels_dir"]:
        setattr(a, k, str(Path(getattr(a, k)).resolve()))
    return a


# ---------------------------------------------------------------- normalization

def training_norm_stats(mh_root, params):
    """Recompute the normalization MolHighlighter used in training.

    'formula' divides element counts by the largest count of each element among the
    training molecules' formulas, computed from the training table (spec_tsv_path)
    and split (split_path), as MCSDatasetModule.calc_normalization_stats does.
    'flare_formula' comes from norm_config.yaml.
    """
    norm_config = yaml.safe_load(open(mh_root / params["flare_norm_config_path"]))
    elements = list(norm_config["elements"])
    df = pd.read_csv(mh_root / params["spec_tsv_path"], sep="\t", usecols=["smiles", "formula"])
    splits = pickle.load(open(mh_root / params["split_path"], "rb"))
    formula_norms = {e: 1 for e in elements}
    for formula in np.unique(df[df.smiles.isin(splits["train"])].formula):
        for e, ct in re.findall("([A-Z][a-z]*)([0-9]*)", formula):
            if e in formula_norms:
                formula_norms[e] = max(formula_norms[e], 1 if ct == "" else int(ct))
    flare_norms = dict(zip(norm_config["elements"], norm_config["flare_counts"]))
    return elements, {"formula": formula_norms, "flare_formula": flare_norms, "max_mz": 1000}


# --------------------------------------------------------------------- spectra

def load_spectrum(label_path, precursor_mz, formula, max_mz):
    """Peaks, subformulas and intensities, prepared as in MCSDataset.__init__."""
    warning = ""
    try:
        with open(label_path) as f:
            tbl = json.load(f)["output_tbl"]
        mzs = np.array(tbl["mz"])
        formulas = np.array(tbl["formula"])
        intensities = np.array(tbl["ms2_inten"])
    except FileNotFoundError:
        tbl, warning = None, "no label file"
    except TypeError:  # output_tbl is None: no peak matched a subformula
        tbl, warning = None, "no labeled peaks"
    if tbl is None:
        mzs = np.array([precursor_mz])
        intensities = np.array([PRECURSOR_INTENSITY])
        formulas = np.array([formula])
    elif formula not in formulas:
        mzs = np.concatenate([mzs, [precursor_mz]])
        formulas = np.concatenate([formulas, [formula]])
        intensities = np.concatenate([intensities, [PRECURSOR_INTENSITY]])
    else:
        intensities = intensities.copy()
        intensities[np.where(formulas == formula)[0][0]] = PRECURSOR_INTENSITY

    order = intensities.argsort()[::-1][:MAX_PEAKS]
    mzs, intensities, formulas = mzs[order], intensities[order], formulas[order]
    order = mzs.argsort()
    mzs, intensities, formulas = mzs[order], intensities[order], formulas[order]
    keep = np.where(mzs <= max_mz)[0]
    return {"formula_mz": mzs[keep], "formulas": formulas[keep],
            "formula_intensities": intensities[keep]}, warning


def gems_table(buddy_dir):
    df = buddy_io.read_finished(buddy_dir)[["identifier", "precursor_mz", "formula", "status", "estimated_fdr"]]
    return df.set_index("identifier")


def gems_label_path(labels_dir, query_id, batch_size):
    row = int(query_id[len(GEMS_ID_PREFIX):])
    return Path(labels_dir) / buddy_io.batch_name(row // batch_size) / f"{query_id}.json"


# ----------------------------------------------------------------------- model

def build_model(mh_root, params, device):
    from src.utils.model_loader import ModelLoader
    model_loader = ModelLoader(params)
    model = model_loader.get_model(params["model_type"], params["spec_model_type"], params["mol_model_type"])
    model = model.to(device)
    for name in model_loader.model_dict:
        model_loader.model_dict[name] = model_loader.model_dict[name].to(device)
    state = torch.load(params["checkpoint_path"], map_location=device)
    model.load_state_dict(state["model"])
    for name in model.model_dict:
        model.model_dict[name].load_state_dict(state[name])
    model.eval()
    for name in model.model_dict:
        model.model_dict[name].eval()
    return model


def main():
    a = get_args()
    t_start = time.time()
    mh_root = Path(a.mh_root).resolve()
    out_dir = Path(a.out_dir)
    if (out_dir / "predictions.pkl").exists() and not a.overwrite:
        sys.exit(f"{out_dir} already has predictions; pass --overwrite to replace them")

    # MolHighlighter's code uses paths relative to its repo root.
    sys.path.insert(0, str(mh_root))
    os.chdir(mh_root)
    from rdkit import Chem
    from src.data.dataset import MCSDataset
    from src.data.collate import CollateMCS

    params = yaml.safe_load(open(mh_root / a.config))
    params["device"] = a.device
    if a.checkpoint:
        params["checkpoint_path"] = a.checkpoint
    for k in ["checkpoint_path", "flare_ckpt_path", "spec_tsv_path", "split_path", "flare_norm_config_path"]:
        params[k] = str((mh_root / params[k]).resolve())
    print(f"Config {a.config}, checkpoint {params['checkpoint_path']}, device {a.device}", flush=True)

    elements, norm_stats = training_norm_stats(mh_root, params)
    print("Training normalization (formula):", norm_stats["formula"], flush=True)

    # Feature helpers from MCSDataset, without building its training pairs.
    feats = MCSDataset.__new__(MCSDataset)
    feats.element_list = list(elements)
    feats.norm_stats = norm_stats
    feats.spec_data = {}

    pairs = pd.read_csv(a.pairs, sep="\t", dtype={"query_id": str, "ref_id": str})
    gems = gems_table(a.gems_buddy_dir)
    batch_size = json.load(open(buddy_io.done_path(a.gems_buddy_dir, buddy_io.finished_batches(a.gems_buddy_dir)[0])))["batch_size"]
    msg = pd.read_csv(a.msg_tsv, sep="\t", usecols=["identifier", "smiles", "formula", "precursor_mz"]).set_index("identifier")

    summary, items = [], []
    smile_to_graph = {}
    for p in pairs.itertuples(index=False):
        row = p._asdict()
        notes = []
        if p.query_id not in gems.index or not isinstance(gems.at[p.query_id, "formula"], str):
            row["skipped"] = "query has no BUDDY formula"
            summary.append(row)
            continue
        if p.ref_id not in msg.index:
            row["skipped"] = "unknown reference"
            summary.append(row)
            continue
        q, r = gems.loc[p.query_id], msg.loc[p.ref_id]
        if p.query_id not in feats.spec_data:
            feats.spec_data[p.query_id], w = load_spectrum(
                gems_label_path(a.gems_labels_dir, p.query_id, batch_size), q.precursor_mz, q.formula, norm_stats["max_mz"])
            if w:
                notes.append(f"query: {w}")
        if p.ref_id not in feats.spec_data:
            feats.spec_data[p.ref_id], w = load_spectrum(
                Path(a.msg_labels_dir) / f"{p.ref_id}.json", r.precursor_mz, r.formula, norm_stats["max_mz"])
            if w:
                notes.append(f"reference: {w}")
        if r.smiles not in smile_to_graph:
            mol = Chem.MolFromSmiles(r.smiles)
            smile_to_graph[r.smiles] = None if mol is None else feats.get_dgl_features(mol)
        if smile_to_graph[r.smiles] is None:
            row["skipped"] = "reference SMILES did not parse"
            summary.append(row)
            continue
        row["skipped"], row["warnings"] = "", "; ".join(notes)
        row["ref_smiles"] = r.smiles
        summary.append(row)
        items.append((p.query_id, p.ref_id, r.smiles))

    print(f"{len(pairs)} pairs read, {len(items)} to run, {len(pairs) - len(items)} skipped", flush=True)

    def make_entry(query_id, ref_id, smiles):
        g = smile_to_graph[smiles].clone()
        g.ndata["label"] = torch.zeros(g.num_nodes(), 1, dtype=torch.float)
        entry = {"ref_smile": smiles, "ref_mol": g, "query_spec_id": query_id, "ref_spec_id": ref_id}
        for side, sid in [("ref", ref_id), ("query", query_id)]:
            mz, inten, form = feats.get_spec_features(sid)
            _, _, form_flare = feats.get_spec_features(sid, get_flare_norm=True)
            entry.update({f"{side}_spec_mz": mz, f"{side}_spec_intensities": inten,
                          f"{side}_spec_formulas": form, f"{side}_spec_formulas_flare": form_flare})
        return entry

    model = build_model(mh_root, params, a.device)
    collate = CollateMCS()
    preds = {}
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(items), a.batch_size):
            chunk = items[start:start + a.batch_size]
            batch = collate([make_entry(*it) for it in chunk])
            batch.set_device(a.device)
            out = model(batch)
            atom_probs, pred_k = out if isinstance(out, tuple) else (out, None)
            atom_probs = atom_probs.flatten().cpu().numpy()
            n_atoms = batch.ref_mol_batch.dgl_batch.batch_num_nodes().cpu().numpy()
            offsets = np.concatenate([[0], np.cumsum(n_atoms)])
            for i, (qid, rid, smi) in enumerate(chunk):
                preds[(qid, rid)] = {
                    "ref_smiles": smi,
                    "atom_probs": atom_probs[offsets[i]:offsets[i + 1]],
                    # The k head predicts (number of MCS atoms - 1) as a class index.
                    "pred_k": None if pred_k is None else int(pred_k[i].argmax().item()) + 1,
                }
            print(f"  {min(start + a.batch_size, len(items))}/{len(items)} pairs", flush=True)
    infer_s = time.time() - t0

    for row in summary:
        p = preds.get((row["query_id"], row["ref_id"]))
        if p is not None:
            row["n_atoms"] = len(p["atom_probs"])
            row["n_atoms_prob_ge_0.5"] = int((p["atom_probs"] >= 0.5).sum())
            row["pred_k"] = p["pred_k"]

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "predictions.pkl", "wb") as f:
        pickle.dump(preds, f)
    pd.DataFrame(summary).to_csv(out_dir / "summary.tsv", sep="\t", index=False)
    info = {"pairs": str(Path(a.pairs).resolve()), "n_pairs": len(pairs), "n_predicted": len(preds),
            "config": a.config, "checkpoint": params["checkpoint_path"], "device": a.device,
            "gems_buddy_dir": a.gems_buddy_dir, "gems_labels_dir": a.gems_labels_dir,
            "msg_tsv": a.msg_tsv, "msg_labels_dir": a.msg_labels_dir,
            "norm_stats_formula": norm_stats["formula"],
            "inference_seconds": round(infer_s, 1), "total_seconds": round(time.time() - t_start, 1),
            "finished_at": datetime.now().isoformat(timespec="seconds")}
    with open(out_dir / "run_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"Wrote {len(preds)} predictions to {out_dir} (model time {infer_s:.1f} s)")


if __name__ == "__main__":
    main()
