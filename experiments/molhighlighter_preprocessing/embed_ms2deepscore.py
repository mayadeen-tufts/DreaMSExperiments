"""Compute MS2DeepScore embeddings for GeMS or MassSpecGym spectra and save them.

One HDF5 file per source, written once and reused by the pairing step
(pair_ms2deepscore.py), so pairing settings can be changed without re-embedding.

Output file contents
  ids          spectrum IDs (GeMS: <prefix>_<row>; MassSpecGym: its identifier)
  embeddings   float32 [N, 500], as returned by MS2DeepScore (not normalized)
  gems_row     (GeMS only) HDF5 row of each spectrum
  fold, inchikey14   (MassSpecGym only) for choosing the reference pool and
                     keeping one spectrum per molecule
  attrs        source file, model file and its MD5, ms2deepscore version, date

Both sources get the same preparation: padding removed, peaks sorted by m/z,
intensities scaled to a maximum of 1, ionmode "positive", precursor m/z set.

Run inside the ms2deepscore env:
    conda activate ms2deepscore
    python embed_ms2deepscore.py --source gems
    python embed_ms2deepscore.py --source massspecgym
    python embed_ms2deepscore.py --source gems --limit 200      # quick test
"""

import argparse
import hashlib
import os
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "data"
DEFAULTS = {
    "gems": DATA / "GeMS/GeMS_A/GeMS_A1_DreaMS_rand50k.hdf5",
    "massspecgym": DATA / "massspecgym/MassSpecGym.tsv",
}
DEFAULT_MODEL = DATA / "ms2deepscore/ms2deepscore_model.pt"
DEFAULT_OUT_DIR = DATA / "ms2deepscore"


def get_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--source", choices=["gems", "massspecgym"], required=True)
    p.add_argument("--input", default=None, help="GeMS HDF5 or MassSpecGym TSV (default depends on --source)")
    p.add_argument("--id-prefix", default="rand50k", help="GeMS IDs are <prefix>_<row>")
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--out", default=None,
                   help="Output HDF5 (default data/ms2deepscore/embeddings_<gems prefix|massspecgym>.h5)")
    p.add_argument("--chunk-size", type=int, default=10000, help="Spectra embedded per call")
    p.add_argument("--limit", type=int, default=None, help="Testing: only the first N spectra")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    a.input = str(Path(a.input or DEFAULTS[a.source]).resolve())
    if a.out is None:
        name = a.id_prefix if a.source == "gems" else "massspecgym"
        suffix = f"_test{a.limit}" if a.limit else ""
        a.out = str(DEFAULT_OUT_DIR / f"embeddings_{name}{suffix}.h5")
    return a


def md5sum(path, block=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def make_spectrum(mz, inten, precursor_mz):
    from matchms import Spectrum
    mz, inten = np.asarray(mz, float), np.asarray(inten, float)
    order = np.argsort(mz)
    mz, inten = mz[order], inten[order]
    if len(inten) and inten.max() > 0:
        inten = inten / inten.max()
    return Spectrum(mz=mz, intensities=inten,
                    metadata={"precursor_mz": float(precursor_mz), "ionmode": "positive"})


def load_gems(path, prefix, limit):
    with h5py.File(path, "r") as f:
        n = f["precursor_mz"].shape[0] if limit is None else min(limit, f["precursor_mz"].shape[0])
        spectra, prec = f["spectrum"][:n], f["precursor_mz"][:n]
    rows = np.arange(n)
    specs = []
    for i in rows:
        mz, inten = spectra[i]
        keep = inten > 0
        specs.append(make_spectrum(mz[keep], inten[keep], prec[i]))
    return [f"{prefix}_{i}" for i in rows], specs, {"gems_row": rows}


def load_massspecgym(path, limit):
    df = pd.read_csv(path, sep="\t", usecols=["identifier", "mzs", "intensities", "precursor_mz", "fold", "inchikey"],
                     nrows=limit)
    specs = [make_spectrum(np.array(r.mzs.split(","), float), np.array(r.intensities.split(","), float), r.precursor_mz)
             for r in df.itertuples()]
    return list(df.identifier), specs, {"fold": df.fold.astype(str).to_numpy(),
                                        "inchikey14": df.inchikey.astype(str).str[:14].to_numpy()}


def main():
    a = get_args()
    out = Path(a.out)
    if out.exists() and not a.overwrite:
        print(f"{out} already exists; pass --overwrite to replace it.")
        return

    from ms2deepscore import MS2DeepScore, __version__ as ms2ds_version
    from ms2deepscore.models import load_model

    t0 = time.time()
    if a.source == "gems":
        ids, specs, extra = load_gems(a.input, a.id_prefix, a.limit)
    else:
        ids, specs, extra = load_massspecgym(a.input, a.limit)
    print(f"Loaded {len(specs)} spectra from {a.input} in {time.time() - t0:.0f} s", flush=True)

    model = load_model(a.model)
    scorer = MS2DeepScore(model, progress_bar=False)
    t1 = time.time()
    parts = []
    for start in range(0, len(specs), a.chunk_size):
        parts.append(np.asarray(scorer.get_embedding_array(specs[start:start + a.chunk_size]), dtype=np.float32))
        print(f"  embedded {min(start + a.chunk_size, len(specs))}/{len(specs)}", flush=True)
    emb = np.concatenate(parts)
    embed_s = time.time() - t1

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    str_dt = h5py.string_dtype()
    with h5py.File(tmp, "w") as f:
        f.create_dataset("ids", data=np.array(ids, dtype=object), dtype=str_dt)
        f.create_dataset("embeddings", data=emb, dtype="float32")
        for k, v in extra.items():
            if v.dtype.kind in "OU":
                f.create_dataset(k, data=v.astype(object), dtype=str_dt)
            else:
                f.create_dataset(k, data=v)
        f.attrs.update({
            "source": a.source, "input": a.input, "n_spectra": len(ids), "limit": a.limit or 0,
            "model": str(Path(a.model).resolve()), "model_md5": md5sum(a.model),
            "ms2deepscore_version": ms2ds_version, "embedding_seconds": round(embed_s, 1),
            "created": datetime.now().isoformat(timespec="seconds"),
            "preparation": "padding removed, sorted by m/z, intensities / max, ionmode positive",
        })
    os.replace(tmp, out)
    print(f"Wrote {emb.shape} embeddings to {out} ({embed_s:.0f} s embedding, "
          f"{embed_s / len(ids) * 1000:.1f} ms per spectrum)")


if __name__ == "__main__":
    main()
