"""Evaluate R-peak timing separately from the waveform generation code."""
import json

import numpy as np
from wfdb.processing import xqrs_detect

from prepare import FS

TOLERANCE_SAMPLES = round(0.080 * FS)


def timing_matches(target, detected):
    """Match peaks in temporal order within the tolerance, once per peak."""
    errors = []
    i = j = 0
    while i < len(target) and j < len(detected):
        delta = int(detected[j] - target[i])
        if abs(delta) <= TOLERANCE_SAMPLES:
            errors.append(abs(delta) * 1000 / FS)
            i += 1
            j += 1
        elif delta < 0:
            j += 1
        else:
            i += 1
    return errors


def measure_timing(waves, masks):
    errors, planned, detected = [], 0, 0
    for wave, mask in zip(waves, masks):
        expected = np.flatnonzero(mask)
        observed = xqrs_detect(wave.astype(float), fs=FS, verbose=False)
        errors.extend(timing_matches(expected, observed))
        planned += len(expected)
        detected += len(observed)
    return {
        "planned_peaks": planned, "detected_peaks": detected,
        "matched_peaks": len(errors), "unmatched_detections": detected - len(errors),
        "matched_pct": round(100 * len(errors) / planned, 2),
        "median_abs_timing_error_ms": float(np.median(errors)) if errors else None,
    }


def example_index(masks):
    # Pick a trace for the figure by the RR pattern alone, before inspecting any model output.
    rr_sequences = [np.diff(np.flatnonzero(mask)) for mask in masks]
    ratios = np.array([np.ptp(rr) / np.median(rr) for rr in rr_sequences])
    index = np.argmin(np.abs(ratios - np.quantile(ratios, 0.75)))
    return index, rr_sequences[index]


def report(out, synthetic, masks, record_id, rr, rr_ms, mask, regular, irregular_wave, regular_wave, alt_wave):
    metrics = measure_timing(synthetic, masks)
    metrics.update(test_records=len(masks), example_record=str(record_id),
                   example_rr_ms=(rr * 1000 // FS).tolist(),
                   regular_control_rr_ms=rr_ms,
                   same_mask_new_style_mae_mv=round(float(np.mean(np.abs(alt_wave - irregular_wave))), 4),
                   example_irregular=measure_timing([irregular_wave], [mask]),
                   example_regular=measure_timing([regular_wave], [regular]))
    (out / "generation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
