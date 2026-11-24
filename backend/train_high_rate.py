
"""
VAANI AI - HIGH RATE TRAINING

Train the 6-channel neural speech compression model.

Usage:
python train_high_rate.py --epochs 2 --limit 512
"""
from dataset_loader import SpeechDataset
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from model_high_rate import HighRateAutoencoder


BASE = Path(__file__).resolve().parent

# During cleanup, the dataset loader may still be archived.
# We will use the active loader if available.
try:
    from dataset_loader import SpeechDataset
except ImportError:
    from dataset_loader import SpeechDataset


def make_loader(split, limit):

    dataset = SpeechDataset(split)

    if limit > 0:
        indices = torch.randperm(
            len(dataset)
        )[:min(limit, len(dataset))].tolist()

        dataset = Subset(dataset, indices)

    return DataLoader(
        dataset,
        batch_size=32,
        shuffle=(split == "train"),
        num_workers=0
    )


def run_epoch(model, loader, optimizer=None):

    training = optimizer is not None
    model.train(training)

    total_loss = 0
    total_samples = 0

    with torch.set_grad_enabled(training):

        for mel in loader:

            prediction = model(mel)

            loss = ((mel - prediction) ** 2).mean()

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(mel)
            total_samples += len(mel)

    return total_loss / total_samples


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs", type=int, default=2
    )

    parser.add_argument(
        "--limit", type=int, default=512
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=BASE / "checkpoints/high_rate_smoke"
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.limit < 0:
        parser.error("Invalid epochs or sample limit")

    if args.output.exists():
        parser.error(
            "Output folder already exists. "
            "Choose a new output folder."
        )

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)

    print("=" * 50)
    print("VAANI AI - HIGH RATE TRAINING")
    print("=" * 50)

    train_loader = make_loader("train", args.limit)
    val_loader = make_loader("validation", args.limit)

    model = HighRateAutoencoder()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    args.output.mkdir(parents=True)

    best_loss = float("inf")

    with (args.output / "history.csv").open(
        "w", newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "epoch", "train_mse", "validation_mse"
        ])

        for epoch in range(args.epochs):

            train_loss = run_epoch(
                model, train_loader, optimizer
            )

            val_loss = run_epoch(
                model, val_loader
            )

            print(
                f"Epoch {epoch + 1}/{args.epochs} "
                f"| Train: {train_loss:.6f} "
                f"| Validation: {val_loss:.6f}",
                flush=True
            )

            writer.writerow([
                epoch + 1, train_loss, val_loss
            ])

            file.flush()

            if val_loss < best_loss:

                best_loss = val_loss

                torch.save(
                    model.state_dict(),
                    args.output / "model.pth"
                )

                print("Best checkpoint saved!")

    print("\nTraining completed!")
    print("Best validation MSE:", best_loss)
    print("Checkpoint:", args.output / "model.pth")


if __name__ == "__main__":
    main()
