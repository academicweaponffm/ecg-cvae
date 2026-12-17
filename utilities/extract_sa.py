"""Extract records whose PhysioNet WFDB header contains the SA code."""
import argparse
import csv
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from zipfile import ZipFile

SA_CODE = "427393009"
ROOT = Path(__file__).resolve().parents[1]


def download_and_extract(root):
    """Fetch the public PhysioNet release only when explicitly requested."""
    from urllib.request import urlopen
    from zipfile import is_zipfile
    root.mkdir(exist_ok=True, parents=True)
    archive = root / "ecg-arrhythmia-1.0.0.zip"
    if not archive.exists():
        print("Downloading 2.3 GB from PhysioNet...", flush=True)
        url = "https://physionet.org/content/ecg-arrhythmia/get-zip/1.0.0/"
        partial = archive.with_suffix(".zip.part")
        with urlopen(url, timeout=120) as response, partial.open("wb") as file:
            copyfileobj(response, file, length=1024 * 1024)
        if not is_zipfile(partial):
            raise ValueError("Incomplete PhysioNet download. Retry or download the official ZIP manually.")
        partial.replace(archive)
    extract(archive, root)


def diagnosis_codes(header):
    line = next(line for line in header.splitlines() if line.startswith("#Dx:"))
    return {code.strip() for code in line.split(":", 1)[1].split(",") if code.strip()}


def extract(archive_path, destination):
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    scanned = 0

    with ZipFile(archive_path) as archive:
        for entry in archive.infolist():
            parts = PurePosixPath(entry.filename).parts
            if "WFDBRecords" not in parts or not entry.filename.endswith(".hea"):
                continue
            scanned += 1
            header = archive.read(entry)
            codes = diagnosis_codes(header.decode("ascii"))
            if SA_CODE not in codes:
                continue

            relative = Path(*parts[parts.index("WFDBRecords"):])
            if ".." in parts or any("\\" in part or ":" in part for part in parts):
                raise ValueError("Invalid archive entry")
            target = destination / "raw" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            data_entry = entry.filename.removesuffix(".hea") + ".mat"
            with archive.open(data_entry) as source, target.with_suffix(".mat").open("wb") as file:
                copyfileobj(source, file)
            target.write_bytes(header)
            records.append({
                "record": relative.stem,
                "path": (Path("raw") / relative.with_suffix("")).as_posix(),
                "codes": ",".join(sorted(codes)),
            })

    if scanned != 45_152 or not records:
        raise ValueError(f"Expected 45,152 headers and SA matches. Scanned {scanned}.")

    with (destination / "sa_records.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["record", "path", "codes"])
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda row: row["record"]))

    print(f"Scanned {scanned:,} records. Saved {len(records):,} SA matches.")
    print(f"SA as the sole label: {sum(row['codes'] == SA_CODE for row in records):,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original PhysioNet ecg-arrhythmia ZIP")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    extract(args.archive, args.out)
