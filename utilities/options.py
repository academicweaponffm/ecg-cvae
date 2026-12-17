"""Keep optional command-line controls out of the model and signal processing."""
import argparse
from pathlib import Path

from utilities.data import ROOT


def parser():
    options = argparse.ArgumentParser()
    options.add_argument("--root", type=Path, default=ROOT)
    return options


def training_options(epochs, seed):
    options = parser()
    options.add_argument("--epochs", type=int, default=epochs)
    options.add_argument("--threads", type=int, default=4)
    options.add_argument("--seed", type=int, default=seed, help="Seed for the generated example")
    options.add_argument("--no-show", action="store_true")
    args = options.parse_args()
    if args.epochs < 1 or args.threads < 1:
        options.error("--epochs and --threads must be positive")
    return args


def generation_options(seed, rr_ms):
    options = parser()
    options.add_argument("--seed", type=int, default=seed)
    options.add_argument("--rr-ms", type=int, nargs="+", default=rr_ms, help="RR intervals in milliseconds")
    display = options.add_mutually_exclusive_group()
    display.add_argument("--show", action=argparse.BooleanOptionalAction, default=True)
    display.add_argument("--window", action="store_true", help="Use a standalone plot window outside the IDE")
    return options.parse_args()
