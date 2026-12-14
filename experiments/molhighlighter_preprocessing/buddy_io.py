"""Save and load per-batch BUDDY results.

Each batch is one tab-separated table with one row per GeMS spectrum. Its first
columns follow the MassSpecGym table layout that MIST's subformula labeler reads
(identifier, mzs, intensities, parent_mass, formula, adduct), so a batch file can
be passed to the labeler as is, after dropping rows without a formula.

A batch counts as finished only once its "done" file exists. The table is written
first, under a temporary name, so a job that dies midway leaves no half-written
table behind.

Check progress from the command line:
    python buddy_io.py /path/to/buddy_output_dir
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Mass of a proton, used to turn an [M+H]+ precursor m/z into a neutral mass.
PROTON_MASS = 1.007276

# Columns the MassSpecGym-style labeler input needs, in this order, then extras.
LABELER_COLUMNS = ["identifier", "mzs", "intensities", "parent_mass", "formula", "adduct"]


def batch_name(batch_index: int) -> str:
    return f"batch_{batch_index:05d}"


def table_path(out_dir, batch_index: int) -> Path:
    return Path(out_dir) / f"{batch_name(batch_index)}.tsv"


def done_path(out_dir, batch_index: int) -> Path:
    return Path(out_dir) / f"{batch_name(batch_index)}.done.json"


def is_done(out_dir, batch_index: int) -> bool:
    return done_path(out_dir, batch_index).exists()


def peaks_to_str(values: np.ndarray, fmt: str) -> str:
    """Join peak values into one comma-separated string, as in MassSpecGym tables."""
    return ",".join(format(float(v), fmt) for v in values)


def write_batch(df: pd.DataFrame, out_dir, batch_index: int, info: dict) -> None:
    """Write one batch table, then its done file with run details."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = table_path(out_dir, batch_index)
    tmp = final.with_name(final.name + ".tmp")
    df.to_csv(tmp, sep="\t", index=False)
    tmp.replace(final)
    with open(done_path(out_dir, batch_index), "w") as f:
        json.dump(info, f, indent=2)


def read_batch(out_dir, batch_index: int) -> pd.DataFrame:
    return pd.read_csv(table_path(out_dir, batch_index), sep="\t",
                       dtype={"identifier": str, "formula": str, "adduct": str})


def finished_batches(out_dir) -> list:
    """Indexes of batches whose done file exists, in order."""
    out = []
    for p in Path(out_dir).glob("batch_*.done.json"):
        out.append(int(p.name[len("batch_"):].split(".")[0]))
    return sorted(out)


def read_finished(out_dir, with_formula_only: bool = False) -> pd.DataFrame:
    """All finished batches as one table.

    with_formula_only=True keeps only spectra BUDDY gave a formula, which is what
    the subformula labeler needs.
    """
    batches = finished_batches(out_dir)
    if not batches:
        return pd.DataFrame()
    df = pd.concat([read_batch(out_dir, i) for i in batches], ignore_index=True)
    if with_formula_only:
        df = df[df["formula"].notna() & (df["formula"] != "")]
    return df


def summarize(out_dir) -> None:
    batches = finished_batches(out_dir)
    print(f"{out_dir}: {len(batches)} finished batches {batches}")
    if not batches:
        return
    infos = [json.load(open(done_path(out_dir, i))) for i in batches]
    df = read_finished(out_dir)
    has_formula = df["formula"].notna() & (df["formula"] != "")
    print(f"spectra: {len(df)}, with a formula: {int(has_formula.sum())}")
    print("status counts:", df["status"].value_counts().to_dict())
    fdr = df.loc[has_formula, "estimated_fdr"]
    if len(fdr):
        qs = fdr.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(3).to_dict()
        print("estimated FDR quantiles:", qs)
        for t in [0.05, 0.1, 0.2, 0.5]:
            print(f"  FDR <= {t}: {int((fdr <= t).sum())}")
    secs = sum(i["wall_seconds"] for i in infos)
    cores = [i["n_cpu"] for i in infos]
    n = sum(i["n_spectra_sent_to_buddy"] for i in infos)
    if n:
        core_s = sum(i["wall_seconds"] * i["n_cpu"] for i in infos)
        print(f"BUDDY time: {secs/3600:.2f} h wall over these batches, cores per batch {sorted(set(cores))}, "
              f"{core_s / n:.2f} core-seconds per spectrum")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python buddy_io.py OUTPUT_DIR")
    summarize(sys.argv[1])
