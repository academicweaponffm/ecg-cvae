"""Generate a Lead II ECG from a beat schedule and a sampled waveform style."""

import numpy as np
import torch

from autoencoder import ECGAutoencoder, LATENT
from prepare import FS, LENGTH, conditions, peak_mask
from utilities.data import save_trace, test_records
from utilities.options import generation_options
from utilities.evaluate import example_index, report
from utilities.plots import configure_display, plot_demo

SEED = 42
# None compares real, irregular and regular ECGs. For a custom rhythm try
# RR_MS = [810, 750, 680, 720, 810, 920, 975, 890, 780, 700, 760, 850]
RR_MS = None


def load_model(root):
    model = ECGAutoencoder()
    model.load_state_dict(torch.load(root / "outputs" / "model.pt", map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def generate(model, masks, styles):
    # Only the decoder is needed here. No real voltage values enter this step.
    timing = torch.from_numpy(np.stack([conditions(mask) for mask in masks]))
    return model.decode(timing, torch.from_numpy(styles)).numpy()[:, 0, :]


def schedule_mask(rr_ms, first_ms=500):
    if len(rr_ms) < 1 or any(not 300 <= interval <= 2000 for interval in rr_ms):
        raise ValueError("Provide at least one RR interval between 300 and 2000 ms.")
    # Accumulate gaps in milliseconds, then round beat times to the 8 ms grid.
    peaks = np.rint((first_ms + np.r_[0, np.cumsum(rr_ms)]) * FS / 1000).astype(int)
    return peak_mask(peaks[peaks < LENGTH])


def demo(root, seed, rr_ms, show):
    torch.set_num_threads(2)
    model = load_model(root)
    out = root / "outputs"
    time = np.arange(LENGTH) / FS
    rng = np.random.default_rng(seed)
    # The seed makes the eight random style values reproducible.
    style = rng.standard_normal((1, LATENT)).astype(np.float32)
    if rr_ms is not None:
        mask = schedule_mask(rr_ms)
        wave = generate(model, [mask], style)[0]
        save_trace(out / "custom_ecg.csv", "seconds,generated_mv,r_peak,flagged_rr",
                   time, wave, mask, conditions(mask)[1])
        plot_demo(out, [("User-specified timing", None, mask),
                        ("Generated Lead II ECG", wave, mask)], show, "custom_ecg")
        return

    if not (root / "prepared" / "lead_ii.npz").exists():
        # A fresh clone can demonstrate timing control without any patient recordings.
        print("Using example RR intervals. For the real-data comparison run python prepare.py --download.")
        mask = schedule_mask([800, 950, 700, 850, 1000, 750, 650, 900, 800, 950, 700, 850])
        regular = schedule_mask([800] * 12)
        varied, steady = generate(model, [mask, regular], np.repeat(style, 2, axis=0))
        save_trace(out / "synthetic.csv", "seconds,irregular_mv,regular_mv,r_peak,regular_r_peak",
                   time, varied, steady, mask, regular)
        plot_demo(out, [("Requested beat times", None, mask),
                        ("Generated Lead II ECG · irregular timing", varied, mask),
                        ("Generated control · 800 ms intervals", steady, regular)], show, "synthetic")
        return

    masks, real, ids = test_records(root)
    # Evaluate all test rhythms before showing one example.
    test_styles = rng.standard_normal((len(masks), LATENT)).astype(np.float32)
    synthetic = generate(model, masks, test_styles)
    index, rr = example_index(masks)
    # Keep the same first beat and style. Change only the spacing between beats.
    mask = masks[index]
    rr_ms = round(np.median(rr) * 1000 / FS)
    first_ms = round(np.flatnonzero(mask)[0] * 1000 / FS)
    regular = schedule_mask([rr_ms] * 20, first_ms=first_ms)
    irregular_wave, regular_wave = generate(model, [mask, regular], np.repeat(style, 2, axis=0))
    alt_style = rng.standard_normal((1, LATENT)).astype(np.float32)
    alt_wave = generate(model, [mask], alt_style)[0]
    report(out, synthetic, masks, ids[index], rr, rr_ms, mask, regular, irregular_wave, regular_wave, alt_wave)
    save_trace(out / "ecg_demo.csv",
               "seconds,real_mv,generated_irregular_mv,generated_regular_mv,r_peak,flagged_rr,regular_r_peak",
               time, real[index], irregular_wave, regular_wave, mask, conditions(mask)[1], regular)
    plot_demo(out, [("Real Lead II ECG · " + str(ids[index]), real[index], mask),
                    ("Timing vector derived from the real ECG", None, mask),
                    ("Generated ECG · irregular timing", irregular_wave, mask),
                    ("Generated control · regular timing, same latent seed", regular_wave, regular)], show)


if __name__ == "__main__":
    args = generation_options(SEED, RR_MS)
    configure_display(args.show, args.window)
    print("Loading ECG model from", args.root / "outputs" / "model.pt", flush=True)
    demo(args.root, args.seed, args.rr_ms, args.show)
