"""Train a small conditional variational autoencoder on Lead II ECGs."""
import csv

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from prepare import conditions
from utilities.data import new_run
from utilities.options import training_options

# One epoch visits every training record once. Adam updates the weights after each batch.
EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 0.001
LATENT = 8
SEED = 42


class ECGAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Five inputs = one voltage trace plus four timing channels.
        # Sliding filters detect local shapes. Pooling summarizes them over time.
        self.encoder = nn.Sequential(
            nn.Conv1d(5, 16, 9, stride=2, padding=4), nn.SiLU(),
            nn.Conv1d(16, 24, 9, stride=4, padding=4), nn.SiLU(),
            nn.Conv1d(24, 32, 7, stride=4, padding=3), nn.SiLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(32, LATENT * 2),
        )
        # The decoder turns timing and style into one voltage at each of 1,250 times.
        self.decoder = nn.Sequential(
            nn.Conv1d(4 + LATENT, 24, 9, padding=4), nn.SiLU(),
            nn.Conv1d(24, 24, 11, padding=10, dilation=2), nn.SiLU(),
            nn.Conv1d(24, 16, 9, padding=4), nn.SiLU(),
            nn.Conv1d(16, 1, 7, padding=3),
        )

    def decode(self, timing, style):
        # Each recording has one style vector shared across all its beats.
        style_over_time = style.unsqueeze(-1).expand(-1, -1, timing.shape[-1])
        return self.decoder(torch.cat([timing, style_over_time], dim=1))

    def forward(self, ecg, timing):
        # The 16 encoder outputs describe eight means and eight log variances.
        mean, log_variance = self.encoder(torch.cat([ecg, timing], dim=1)).chunk(2, dim=1)
        log_variance = log_variance.clamp(-8, 4)
        # Sample during training. Use the mean for a repeatable validation score.
        style = mean
        if self.training:
            style = mean + torch.exp(0.5 * log_variance) * torch.randn_like(mean)
        return self.decode(timing, style), mean, log_variance


def batch_loss(model, ecg, timing):
    fitted, mean, log_variance = model(ecg, timing)
    # Give larger deflections more weight so flat stretches cannot dominate.
    waveform_loss = ((fitted - ecg).square() * (1 + 4 * ecg.abs().clamp(max=1))).mean()
    # KL divergence encourages styles near the normal distribution used for generation.
    latent_loss = 0.5 * (mean.square() + log_variance.exp() - 1 - log_variance).mean()
    return waveform_loss + 0.002 * latent_loss


def split_records(count):
    # A fixed shuffle gives the same 80/10/10 split on every run.
    order = np.random.default_rng(SEED).permutation(count)
    return dict(train=order[:8 * count // 10], val=order[8 * count // 10:9 * count // 10],
                test=order[9 * count // 10:])


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for ecg, timing in loader:
            loss = batch_loss(model, ecg, timing)
            if training:
                optimizer.zero_grad()  # Clear the previous batch’s gradients.
                loss.backward()        # Find how each weight affects the error.
                optimizer.step()       # Let Adam adjust the weights.
            total += loss.item() * len(ecg)
    return total / len(loader.dataset)


def train(root, epochs, threads):
    torch.manual_seed(SEED)
    torch.set_num_threads(threads)
    with np.load(root / "prepared" / "lead_ii.npz") as data:
        ecg = torch.from_numpy(data["ecg"][:, None, :])
        timing = torch.from_numpy(np.stack([conditions(mask) for mask in data["peaks"]]))
        record_ids = data["record_ids"]

    splits = split_records(len(ecg))
    out = root / "outputs"
    out.mkdir(exist_ok=True)
    np.savez(out / "split.npz", **{name: record_ids[idx] for name, idx in splits.items()})
    loaders = {
        name: DataLoader(TensorDataset(ecg[splits[name]], timing[splits[name]]),
                         batch_size=BATCH_SIZE, shuffle=(name == "train"))
        for name in ("train", "val")
    }

    model = ECGAutoencoder()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best = float("inf")
    with (out / "training.csv").open("w", newline="", encoding="utf-8") as file:
        history = csv.writer(file)
        history.writerow(["epoch", "train_loss", "validation_loss"])
        for epoch in range(1, epochs + 1):
            train_loss = run_epoch(model, loaders["train"], optimizer)
            val_loss = run_epoch(model, loaders["val"])
            history.writerow([epoch, train_loss, val_loss])
            file.flush()
            # Keep the checkpoint that best reconstructs unseen validation records.
            if val_loss < best:
                best = val_loss
                torch.save(model.state_dict(), out / "model.pt")
            print(f"Epoch {epoch:2d}/{epochs} | train {train_loss:.5f} | validation {val_loss:.5f}",
                  flush=True)
    print("Record split:", {name: len(idx) for name, idx in splits.items()})


if __name__ == "__main__":
    from generate import demo
    from utilities.plots import configure_display, plot_loss

    args = training_options(EPOCHS, SEED)
    configure_display(not args.no_show)
    run = new_run(args.root)  # Keep the original checkpoint and each experiment separate.
    train(run, args.epochs, args.threads)
    plot_loss(run / "outputs")
    demo(run, args.seed, None, show=not args.no_show)
