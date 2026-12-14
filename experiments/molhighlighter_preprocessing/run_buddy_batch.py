"""Run BUDDY (msbuddy) on one batch of GeMS spectra and save the results.

Reads spectra straight from a GeMS HDF5 file, so no MGF files are needed. Batch i
covers GeMS rows [i * batch_size, (i + 1) * batch_size). Every spectrum is given
the adduct [M+H]+. The output is one table per batch (see buddy_io.py), and a
batch that already has a done file is skipped unless --overwrite is given.

Run inside the buddy env. Small test, outside Slurm:
    conda activate buddy
    python run_buddy_batch.py --batch-index 0 --limit 20 --n-cpu 4

In a Slurm array (buddy_array.sbatch), --batch-index and --n-cpu default to
$SLURM_ARRAY_TASK_ID and $SLURM_CPUS_PER_TASK.
"""

import os

# One numeric thread per BUDDY worker process. Set before numpy is imported.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

import msbuddy
from msbuddy import Msbuddy, MsbuddyConfig
from msbuddy.base import MetaFeature, Spectrum

sys.path.insert(0, str(Path(__file__).resolve().parent))
import buddy_io  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HDF5 = REPO_ROOT / "data/GeMS/GeMS_A/GeMS_A1_DreaMS_rand50k.hdf5"
DEFAULT_OUT_DIR = REPO_ROOT / "data/molhighlighter_preprocessing/buddy_rand50k"

ADDUCT = "[M+H]+"
SUMMARY_FIELDS = ["formula_rank_1", "formula_rank_2", "formula_rank_3", "formula_rank_4",
                  "formula_rank_5", "estimated_fdr", "posterior_error_probability"]


def get_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--hdf5", default=str(DEFAULT_HDF5), help="GeMS HDF5 file")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Where batch tables go")
    p.add_argument("--id-prefix", default="rand50k",
                   help="Spectrum IDs are <prefix>_<GeMS row>")
    p.add_argument("--batch-size", type=int, default=2000, help="Spectra per batch")
    p.add_argument("--batch-index", type=int, default=os.environ.get("SLURM_ARRAY_TASK_ID"),
                   help="Which batch to run (default: $SLURM_ARRAY_TASK_ID)")
    p.add_argument("--n-cpu", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)),
                   help="BUDDY worker processes (default: $SLURM_CPUS_PER_TASK, else 1)")
    p.add_argument("--timeout-secs", type=float, default=300,
                   help="BUDDY's per-spectrum time limit (its default is 300)")
    p.add_argument("--limit", type=int, default=None,
                   help="Testing: only the first N spectra of the batch. Results go to "
                        "<out-dir>_test<N> so they never mix with real batches.")
    p.add_argument("--overwrite", action="store_true", help="Redo a batch that is already done")
    a = p.parse_args()
    if a.batch_index is None:
        p.error("give --batch-index, or run inside a Slurm array")
    a.batch_index = int(a.batch_index)
    if a.limit is not None:
        a.out_dir = f"{a.out_dir.rstrip('/')}_test{a.limit}"
    return a


def load_spectra(hdf5_path, start, stop):
    """Read GeMS rows [start, stop): peaks with padding removed, plus metadata."""
    with h5py.File(hdf5_path, "r") as f:
        n_total = f["precursor_mz"].shape[0]
        stop = min(stop, n_total)
        if start >= stop:
            return n_total, []
        spectra = f["spectrum"][start:stop]
        prec = f["precursor_mz"][start:stop]
        charge = f["charge"][start:stop]
    out = []
    for k in range(stop - start):
        mz, inten = spectra[k]
        keep = inten > 0
        order = np.argsort(mz[keep])
        out.append({"gems_row": start + k, "mz": mz[keep][order], "inten": inten[keep][order],
                    "precursor_mz": float(prec[k]), "charge": int(charge[k])})
    return n_total, out


def main():
    a = get_args()
    out_dir = Path(a.out_dir)
    if buddy_io.is_done(out_dir, a.batch_index) and not a.overwrite:
        print(f"Batch {a.batch_index} is already done in {out_dir}; skipping.")
        return

    start = a.batch_index * a.batch_size
    stop = start + (a.limit if a.limit is not None else a.batch_size)
    n_total, spectra = load_spectra(a.hdf5, start, stop)
    if not spectra:
        print(f"Batch {a.batch_index} starts at row {start}, past the last row ({n_total}). Nothing to do.")
        return
    print(f"Batch {a.batch_index}: GeMS rows {spectra[0]['gems_row']}-{spectra[-1]['gems_row']} "
          f"({len(spectra)} spectra) from {a.hdf5}", flush=True)

    # Decide which spectra can go to BUDDY; record why the others can't.
    status, features = {}, []
    for s in spectra:
        sid = f"{a.id_prefix}_{s['gems_row']}"
        if len(s["mz"]) == 0:
            status[sid] = "no_peaks"
        elif not np.isfinite(s["precursor_mz"]) or s["precursor_mz"] <= 0:
            status[sid] = "bad_precursor_mz"
        elif s["charge"] != 1:
            status[sid] = f"charge_{s['charge']}"
        else:
            status[sid] = "sent_to_buddy"
            features.append(MetaFeature(identifier=sid, mz=s["precursor_mz"], charge=1, adduct=ADDUCT,
                                        ms2=Spectrum(s["mz"], s["inten"])))

    config = dict(ms_instr="orbitrap", halogen=True, parallel=a.n_cpu > 1, n_cpu=a.n_cpu,
                  timeout_secs=a.timeout_secs, batch_size=max(len(features), 1))
    print(f"Sending {len(features)} spectra to BUDDY {msbuddy.__version__} with {config}", flush=True)
    t0 = time.time()
    results = {}
    if features:
        engine = Msbuddy(MsbuddyConfig(**config))
        engine.add_data(features)
        engine.annotate_formula()
        results = {str(r["identifier"]): r for r in engine.get_summary()}
    wall = time.time() - t0
    print(f"BUDDY finished in {wall:.1f} s", flush=True)

    rows = []
    for s in spectra:
        sid = f"{a.id_prefix}_{s['gems_row']}"
        r = results.get(sid, {})
        formula = r.get("formula_rank_1") or ""
        st = status[sid]
        if st == "sent_to_buddy":
            st = "formula" if formula else "no_formula"
        rows.append({
            "identifier": sid,
            "mzs": buddy_io.peaks_to_str(s["mz"], ".6f"),
            "intensities": buddy_io.peaks_to_str(s["inten"], ".6g"),
            # Neutral mass for [M+H]+. The labeler only uses this to drop peaks above
            # parent_mass + 1. MassSpecGym's own definition of parent_mass is still
            # unconfirmed; precursor_mz is kept so this can be recomputed.
            "parent_mass": round(s["precursor_mz"] - buddy_io.PROTON_MASS, 6),
            "formula": formula,
            "adduct": ADDUCT,
            "gems_row": s["gems_row"],
            "precursor_mz": s["precursor_mz"],
            "n_peaks": len(s["mz"]),
            "status": st,
            **{k: r.get(k, "") for k in SUMMARY_FIELDS if k != "formula_rank_1"},
        })
    df = pd.DataFrame(rows)

    info = {
        "batch_index": a.batch_index, "batch_size": a.batch_size, "limit": a.limit,
        "gems_rows": [spectra[0]["gems_row"], spectra[-1]["gems_row"]],
        "hdf5": str(a.hdf5), "n_spectra": len(spectra),
        "n_spectra_sent_to_buddy": len(features),
        "n_with_formula": int((df["status"] == "formula").sum()),
        "status_counts": df["status"].value_counts().to_dict(),
        "wall_seconds": round(wall, 1), "n_cpu": a.n_cpu, "adduct": ADDUCT,
        "msbuddy_version": msbuddy.__version__, "msbuddy_config": config,
        "host": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    buddy_io.write_batch(df, out_dir, a.batch_index, info)
    print(f"Wrote {buddy_io.table_path(out_dir, a.batch_index)}: {info['status_counts']}")


if __name__ == "__main__":
    main()
