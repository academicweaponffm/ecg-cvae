"""Draw publication and IntelliJ figures using the same sample grid."""
import csv

import matplotlib.pyplot as plt
import numpy as np

from prepare import FS, LENGTH, conditions


def configure_display(show, window=False):
    """Select the renderer before creating figures. Always keep the saved PNG."""
    if not show:
        plt.switch_backend("Agg")
    elif window:
        try:
            plt.switch_backend("TkAgg")
        except (ImportError, RuntimeError) as error:
            print(f"Standalone window unavailable ({error}). Using the default backend.")
    print("Plot backend:", plt.get_backend(), flush=True)


def plot_loss(out):
    with (out / "training.csv").open(newline="", encoding="utf-8") as file:
        history = list(csv.DictReader(file))
    epochs = [int(row["epoch"]) for row in history]
    validation = [float(row["validation_loss"]) for row in history]
    best = validation.index(min(validation))
    fig, ax = plt.subplots(num="ECG training", figsize=(9, 4), layout="constrained")
    ax.plot(epochs, [float(row["train_loss"]) for row in history], "o-", label="Training")
    ax.plot(epochs, validation, "o-", label="Validation")
    ax.scatter(epochs[best], validation[best], s=120, marker="*", color="black",
               label=f"Best model (epoch {epochs[best]})", zorder=3)
    ax.set(title="ECG autoencoder", xlabel="Epoch", ylabel="Loss")
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.legend()
    fig.savefig(out / "loss.png", dpi=150)
    print("Saved loss plot:", out / "loss.png", flush=True)


def plot_demo(out, rows, show, stem="ecg_demo"):
    time = np.arange(LENGTH) / FS
    fig, axes = plt.subplots(len(rows), 1, sharex=True, figsize=(11, 1.65 * len(rows) + 0.6),
                             layout="constrained", squeeze=False)
    limit = max(0.35, max(float(np.max(np.abs(wave))) for _, wave, _ in rows if wave is not None))
    for axis, (title, wave, mask) in zip(axes[:, 0], rows):
        if wave is None:
            variable = conditions(mask)[1].astype(bool)
            axis.fill_between(time, 0, 0.5, where=variable, step="post",
                              color="#df9e55", alpha=0.28, label="Flagged RR interval")
            axis.vlines(time[mask.astype(bool)], 0, 1, color="#264a66", label="R-peak marker")
            axis.set(ylim=(-0.05, 1.1), yticks=[0, 1])
            axis.legend(loc="upper right", fontsize=8)
        else:
            axis.plot(time, wave, color="#126674", linewidth=1.05)
            axis.set(ylabel="mV", ylim=(-1.05 * limit, 1.05 * limit))
        axis.set_title(title, loc="left", fontsize=11, fontweight="bold")
        axis.grid(axis="x", alpha=0.22)
        axis.axhline(0, color="#748391", alpha=0.25, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set(xlabel="Time (s)", xlim=(0, 10), xticks=np.arange(11))
    fig.savefig(out / f"{stem}.png", dpi=180)
    print("Saved ECG plot:", (out / f"{stem}.png").resolve(), flush=True)
    if show:
        if plt.get_backend().lower() == "agg":
            print("No interactive backend. Open the saved PNG above.")
        else:
            plt.show(block=True)
    plt.close(fig)
    if plt.fignum_exists("ECG training"):
        plt.close("ECG training")
