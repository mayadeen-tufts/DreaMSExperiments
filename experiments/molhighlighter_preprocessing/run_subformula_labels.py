"""Label peak subformulas for finished BUDDY batches with MIST's labeler.

For every BUDDY batch that has finished (see buddy_io.py) and has not been
labeled yet, this runs MolHighlighter's copy of MIST's assign_subformulae.py,
unchanged, on that batch's table. Labels go to one subfolder per batch, with one
JSON file per spectrum, which is the layout MolHighlighter's data loader reads:
    <out-dir>/batch_00000/rand50k_0.json, ...

Only spectra BUDDY gave a formula are labeled. No FDR cutoff is applied here, so
the cutoff can be chosen later without relabeling.

Run inside the molhighlighter env (MIST's code needs RDKit and PyTorch):
    conda activate molhighlighter
    python run_subformula_labels.py --num-workers 4

Because it only labels batches BUDDY has finished, it can be rerun while the BUDDY
array is still going, to label whatever is new.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import buddy_io  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUDDY_DIR = REPO_ROOT / "data/molhighlighter_preprocessing/buddy_rand50k"
DEFAULT_OUT_DIR = REPO_ROOT / "data/molhighlighter_preprocessing/subformulae_rand50k_precmz"
DEFAULT_MH_ROOT = REPO_ROOT.parent / "MolHighlighter-MSGym-retrain"

# Same tolerance MolHighlighter's MassSpecGym labels used (the script's default).
MASS_DIFF_PPM = 20


def get_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--buddy-dir", default=str(DEFAULT_BUDDY_DIR), help="Folder of BUDDY batch tables")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Where label subfolders go")
    p.add_argument("--mh-root", default=str(DEFAULT_MH_ROOT), help="MolHighlighter repo")
    p.add_argument("--num-workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p.add_argument("--batches", type=int, nargs="*", default=None,
                   help="Only these batch indexes (default: every finished BUDDY batch)")
    p.add_argument("--overwrite", action="store_true", help="Relabel batches that are already labeled")
    return p.parse_args()


def label_batch(batch_index, a, labeler, mh_commit):
    out_dir = Path(a.out_dir)
    batch_dir = out_dir / buddy_io.batch_name(batch_index)
    done = out_dir / f"{buddy_io.batch_name(batch_index)}.done.json"
    if done.exists() and not a.overwrite:
        return "skipped"

    df = buddy_io.read_batch(a.buddy_dir, batch_index)
    df = df[df["formula"].notna() & (df["formula"] != "")]
    out_dir.mkdir(parents=True, exist_ok=True)
    # The labeler reads a table file, so save just the rows to label.
    # It drops peaks above parent_mass + 1. MolHighlighter's MassSpecGym labels were
    # made with precursor m/z in that field (which keeps the precursor peak), so give
    # it precursor m/z here too, not the neutral mass stored in the batch table.
    labeler_input = out_dir / f"{buddy_io.batch_name(batch_index)}.labeler_input.tsv"
    df = df.assign(parent_mass=df["precursor_mz"])
    df[buddy_io.LABELER_COLUMNS].to_csv(labeler_input, sep="\t", index=False)

    t0 = time.time()
    if len(df):
        cmd = [sys.executable, "-B", str(labeler), "--spec-files", str(labeler_input),
               "--labels-file", str(labeler_input), "--output-dir", str(batch_dir),
               "--mass-diff-thresh", str(MASS_DIFF_PPM), "--num-workers", str(a.num_workers)]
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(cmd, check=True, cwd=labeler.parent, env=env)
    wall = time.time() - t0

    n_files = len(list(batch_dir.glob("*.json"))) if batch_dir.exists() else 0
    if n_files != len(df):
        raise RuntimeError(f"batch {batch_index}: expected {len(df)} label files, found {n_files}")
    labeler_input.unlink()
    info = {"batch_index": batch_index, "buddy_dir": str(a.buddy_dir), "n_spectra_labeled": len(df),
            "mass_diff_ppm": MASS_DIFF_PPM, "labeler_parent_mass": "precursor_mz", "wall_seconds": round(wall, 1), "num_workers": a.num_workers,
            "labeler": str(labeler), "molhighlighter_commit": mh_commit,
            "finished_at": datetime.now().isoformat(timespec="seconds")}
    with open(done, "w") as f:
        json.dump(info, f, indent=2)
    print(f"batch {batch_index}: labeled {len(df)} spectra in {wall:.1f} s -> {batch_dir}", flush=True)
    return "labeled"


def main():
    a = get_args()
    labeler = Path(a.mh_root) / "flare/subformula_assign/assign_subformulae.py"
    if not labeler.exists():
        sys.exit(f"MIST labeler not found at {labeler}")
    mh_commit = subprocess.run(["git", "-C", a.mh_root, "rev-parse", "HEAD"],
                               capture_output=True, text=True).stdout.strip()

    finished = buddy_io.finished_batches(a.buddy_dir)
    todo = finished if a.batches is None else [b for b in a.batches if b in finished]
    if a.batches is not None and len(todo) < len(a.batches):
        print(f"Not finished in BUDDY yet, skipping: {sorted(set(a.batches) - set(todo))}")
    print(f"{len(finished)} finished BUDDY batches in {a.buddy_dir}; checking {len(todo)}", flush=True)

    counts = {"labeled": 0, "skipped": 0}
    for b in todo:
        counts[label_batch(b, a, labeler, mh_commit)] += 1
    print(f"Done: {counts['labeled']} batches labeled, {counts['skipped']} already labeled")


if __name__ == "__main__":
    main()
