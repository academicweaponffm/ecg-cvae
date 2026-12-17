"""Build Lead II waveforms and binary timing vectors from SA-only records."""
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
import wfdb
from wfdb.processing import xqrs_detect

from utilities.data import sa_records, save_prepared
from utilities.options import parser

RAW_FS = 500
FS = 125
LENGTH = 10 * FS
RR_CHANGE = 0.10
BANDPASS = butter(3, [0.5, 40], btype="bandpass", fs=RAW_FS, output="sos")


def peak_mask(peaks):
    mask = np.zeros(LENGTH, dtype=np.uint8)
    mask[peaks] = 1
    return mask


def conditions(mask):
    """Turn the R-peak mask into four time-aligned decoder input channels."""
    peaks = np.flatnonzero(mask)
    if len(peaks) < 2:
        raise ValueError("The mask needs at least two R-peaks.")

    # RR is the gap between consecutive heartbeats, measured here in samples.
    rr = np.diff(peaks)
    typical = np.median(rr)
    variable = np.zeros(LENGTH, dtype=np.float32)
    for start, stop, interval in zip(peaks, peaks[1:], rr):
        if abs(interval - typical) >= RR_CHANGE * typical:
            variable[start:stop] = 1

    # Give the decoder a clock on each side of a peak. At a peak both clocks read zero.
    # Clip each distance at about half a second and scale to the range 0 to 1.
    time = np.arange(LENGTH)
    cap = round(0.5 * FS)
    last = np.maximum.accumulate(np.where(mask, time, -cap))
    following = np.where(mask, time, LENGTH + cap)
    next_peak = np.minimum.accumulate(following[::-1])[::-1]
    return np.stack([
        mask,
        variable,
        np.minimum(time - last, cap) / cap,
        np.minimum(next_peak - time, cap) / cap,
    ]).astype(np.float32)


def prepare_one(record_path):
    record = wfdb.rdrecord(str(record_path), channel_names=["II"])
    raw = record.p_signal[:, 0]
    if record.fs != RAW_FS or len(raw) != 10 * RAW_FS or not np.isfinite(raw).all():
        raise ValueError("Unexpected sample rate, length or missing values.")

    # Filter drift and high-frequency noise before detecting beats at 500 Hz.
    clean = sosfiltfilt(BANDPASS, raw)
    peaks = xqrs_detect(clean, fs=RAW_FS, verbose=False)
    # Move the markers onto the 125 Hz grid so they align with the resampled ECG.
    peaks = np.unique(np.clip(np.rint(peaks * FS / RAW_FS).astype(int), 0, LENGTH - 1))
    rr_seconds = np.diff(peaks) / FS
    if len(peaks) < 5 or np.any((rr_seconds < 0.30) | (rr_seconds > 2.0)):
        raise ValueError("Peak count or RR spacing failed the project quality check.")
    return resample_poly(clean, FS, RAW_FS).astype(np.float32), peak_mask(peaks)


def prepare(root):
    # Select recordings whose only diagnosis code is sinus irregularity.
    rows = sa_records(root)
    waves, masks, record_ids, exclusions = [], [], [], []
    for row in rows:
        try:
            wave, mask = prepare_one(root / row["path"])
        except (ValueError, FloatingPointError, IndexError) as error:
            exclusions.append({"record": row["record"], "reason": str(error)})
            continue
        waves.append(wave)
        masks.append(mask)
        record_ids.append(row["record"])

    if len(waves) < 20:
        raise ValueError("At least 20 usable recordings are needed for the three splits.")

    # Save both the voltage trace and its matching binary R-peak markers.
    flagged = sum(conditions(mask)[1].any() for mask in masks)
    save_prepared(root, waves, masks, record_ids, exclusions, flagged)


if __name__ == "__main__":
    options = parser()
    options.add_argument("--download", action="store_true", help="Download and extract PhysioNet v1.0.0 (2.3 GB)")
    args = options.parse_args()
    if args.download:
        from utilities.extract_sa import download_and_extract
        download_and_extract(args.root)
    if not (args.root / "sa_records.csv").exists():
        options.error("Missing raw records. Run with --download or use utilities/extract_sa.py first.")
    prepare(args.root)
