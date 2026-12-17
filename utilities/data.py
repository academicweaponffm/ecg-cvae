"""Read the dataset, write results and keep each experiment separate."""
import csv
import json
from datetime import datetime
from pathlib import Path
from shutil import copyfile

import numpy as np

from utilities.extract_sa import SA_CODE

ROOT = Path(__file__).resolve().parents[1]


def new_run(root):
    if not (root / "prepared" / "lead_ii.npz").is_file():
        raise SystemExit("Training requires local data. Run python prepare.py --download first (2.3 GB).")
    run = root / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    (run / "prepared").mkdir(parents=True)
    copyfile(root / "prepared" / "lead_ii.npz", run / "prepared" / "lead_ii.npz")
    print("New training run:", run / "outputs", flush=True)
    return run


def sa_records(root):
    with (root / "sa_records.csv").open(newline="", encoding="utf-8") as file:
        return [row for row in csv.DictReader(file) if row["codes"] == SA_CODE]

def save_prepared(root, waves, masks, record_ids, exclusions, flagged):
    out = root / "prepared"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "lead_ii.npz", ecg=np.stack(waves), peaks=np.stack(masks),
                        record_ids=np.array(record_ids))
    summary = {"eligible_sa_only": len(waves) + len(exclusions), "usable": len(waves),
               "with_flagged_rr": int(flagged), "exclusions": exclusions}
    (out / "preprocessing.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Prepared {len(waves):,} of {len(waves) + len(exclusions):,} SA-only records. "
          f"{flagged:,} have at least one RR interval flagged by the heuristic.")


def test_records(root):
    out = root / "outputs"
    with np.load(root / "prepared" / "lead_ii.npz") as data:
        if (out / "split.npz").exists():
            with np.load(out / "split.npz") as split:
                test_ids = split["test"]
        else:
            # Recreate the reference split after rebuilding the official dataset.
            from autoencoder import split_records
            test_ids = data["record_ids"][split_records(len(data["record_ids"]))["test"]]
        test = np.isin(data["record_ids"], test_ids)
        masks = data["peaks"][test]
        real = data["ecg"][test]
        ids = data["record_ids"][test]

    return masks, real, ids


def save_trace(path, header, *columns):
    np.savetxt(path, np.column_stack(columns), delimiter=",", comments="", header=header)
