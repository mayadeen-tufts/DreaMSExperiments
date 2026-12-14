"""Encode reference molecules into per-atom embeddings with FLARE's graph network.

The DreaMS atom-matching head compares the student's peak embeddings with one
512-dim vector per reference atom. Those vectors come from FLARE's molecule
encoder (FLARE_GCN: GCN layers of 128, 256 and 512 channels), run once per
molecule in eval mode and saved.

Which weights (--weights)
  finetuned   the copy of FLARE_GCN inside the MolHighlighter teacher checkpoint,
              which MolHighlighter fine-tuned (lr_flare) while training. These are
              the atom embeddings the teacher itself used for its predictions.
  pretrained  the original FLARE checkpoint (flare_ckpt_path), before fine-tuning.

Molecules are taken from the teacher's predictions (ref_smiles), so atoms come in
the same order as the teacher probabilities: RDKit Chem.MolFromSmiles order, with
graph features from MolHighlighter's MCSDataset.get_dgl_features.

Output .npz (NumPy; the molhighlighter env has no h5py, and the packing step
writes the training HDF5)
  smiles        one per molecule
  atom_offsets  int64 [n_mols + 1]; molecule i's atoms are rows
                atom_offsets[i]:atom_offsets[i+1] of atom_embs
  atom_embs     float32 [total_atoms, 512]
  info          JSON string: weights, checkpoint path and MD5, config, created

Run inside the molhighlighter env (a GPU is optional; CPU takes minutes):
    conda activate molhighlighter
    python encode_flare_atoms.py --weights finetuned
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

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_MH_ROOT = REPO_ROOT.parent / "MolHighlighter-MSGym-retrain"
DATA = REPO_ROOT / "data"


def get_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--predictions", default=str(DATA / "molhighlighter_preprocessing/teacher_rand50k/predictions.pkl"),
                   help="Teacher predictions; their ref_smiles are the molecules to encode")
    p.add_argument("--weights", choices=["finetuned", "pretrained"], default="finetuned")
    p.add_argument("--out", default=None,
                   help="Output .npz (default data/molhighlighter_preprocessing/flare_atoms_<weights>.npz)")
    p.add_argument("--mh-root", default=str(DEFAULT_MH_ROOT))
    p.add_argument("--config", default="msgym_retrain/configs/test_comparable_finetune.yaml",
                   help="MolHighlighter test YAML, relative to --mh-root")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=256, help="Molecules per forward pass")
    p.add_argument("--limit", type=int, default=None, help="Testing: only the first N molecules")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.out is None:
        suffix = f"_test{a.limit}" if a.limit else ""
        a.out = str(DATA / f"molhighlighter_preprocessing/flare_atoms_{a.weights}{suffix}.npz")
    for k in ["predictions", "out", "mh_root"]:
        setattr(a, k, str(Path(getattr(a, k)).resolve()))
    return a


def md5sum(path, block=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def load_encoder(params, weights, device):
    from src.model.mol_encoder import FLARE_GCN
    # Built as ModelLoader.get_mol_flare_score_model builds it (78 node features).
    enc = FLARE_GCN(node_dim=78, dropout=params["dropout"])
    if weights == "pretrained":
        ckpt = params["flare_ckpt_path"]
        enc.load_pretrained(device, ckpt)
    else:
        ckpt = params["checkpoint_path"]
        state = torch.load(ckpt, map_location=device)
        enc.load_state_dict(state["flare_gcn"], strict=True)
    return enc.to(device).eval(), ckpt


def main():
    a = get_args()
    out = Path(a.out)
    if out.exists() and not a.overwrite:
        sys.exit(f"{out} already exists; pass --overwrite to replace it")
    mh_root = Path(a.mh_root)

    with open(a.predictions, "rb") as f:
        preds = pickle.load(f)
    n_atoms_teacher = {}
    for v in preds.values():
        n_atoms_teacher.setdefault(v["ref_smiles"], len(v["atom_probs"]))
    smiles = sorted(n_atoms_teacher)
    if a.limit:
        smiles = smiles[:a.limit]
    print(f"{len(preds)} teacher pairs, {len(n_atoms_teacher)} distinct reference SMILES; encoding {len(smiles)}",
          flush=True)

    # MolHighlighter's code uses paths relative to its repo root.
    sys.path.insert(0, str(mh_root))
    os.chdir(mh_root)
    import dgl
    from rdkit import Chem
    from src.data.dataset import MCSDataset

    params = yaml.safe_load(open(mh_root / a.config))
    for k in ["checkpoint_path", "flare_ckpt_path"]:
        params[k] = str((mh_root / params[k]).resolve())
    enc, ckpt = load_encoder(params, a.weights, a.device)
    print(f"FLARE_GCN weights: {a.weights} from {ckpt}, device {a.device}", flush=True)

    feats = MCSDataset.__new__(MCSDataset)   # only for get_dgl_features
    # Its atom-type one-hot uses the element list, set as in the inference script.
    feats.element_list = list(yaml.safe_load(open(mh_root / params["flare_norm_config_path"]))["elements"])
    graphs = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            sys.exit(f"SMILES did not parse (it did during inference): {s}")
        graphs.append(feats.get_dgl_features(mol))

    t0 = time.time()
    parts = []
    with torch.no_grad():
        for start in range(0, len(graphs), a.batch_size):
            g = dgl.batch(graphs[start:start + a.batch_size]).to(a.device)
            parts.append(enc._forward(g, g.ndata["h"]).float().cpu().numpy())
    embs = np.concatenate(parts).astype(np.float32)
    encode_s = time.time() - t0

    n_atoms = np.array([g.num_nodes() for g in graphs], dtype=np.int64)
    mismatch = [s for s, n in zip(smiles, n_atoms) if n != n_atoms_teacher[s]]
    if mismatch:
        sys.exit(f"{len(mismatch)} molecules have a different atom count than in the teacher predictions, "
                 f"e.g. {mismatch[0]}")
    offsets = np.concatenate([[0], np.cumsum(n_atoms)])
    assert embs.shape[0] == offsets[-1]

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    info = {
        "weights": a.weights, "checkpoint": ckpt, "checkpoint_md5": md5sum(ckpt),
        "config": a.config, "predictions": a.predictions, "n_molecules": len(smiles),
        "total_atoms": int(offsets[-1]), "embedding_dim": int(embs.shape[1]),
        "atom_order": "RDKit Chem.MolFromSmiles(smiles), same as the teacher atom_probs",
        "encode_seconds": round(encode_s, 1), "created": datetime.now().isoformat(timespec="seconds"),
    }
    np.savez(tmp, smiles=np.array(smiles), atom_offsets=offsets, atom_embs=embs, info=np.array(json.dumps(info)))
    os.replace(tmp, out)
    print(f"Wrote {len(smiles)} molecules, {offsets[-1]} atoms x {embs.shape[1]} to {out} "
          f"({encode_s:.1f} s encoding); atom counts match the teacher for every molecule")


if __name__ == "__main__":
    main()
