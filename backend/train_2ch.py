
"""
VAANI AI - TRAINING

Train our CNN with a wider decoder.
Uses normal Mel MSE for a fair comparison.
"""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dataset_loader import SpeechDataset
from model_2ch import SpeechAutoencoder2Ch


BASE = Path(__file__).resolve().parent
CHECKPOINTS = BASE / "checkpoints"


def load_data(split, limit):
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

    total_loss = 0.0
    total_samples = 0

    with torch.set_grad_enabled(training):

        for mel in loader:

            reconstructed = model(mel)

            loss = (
                (mel - reconstructed) ** 2
            ).mean()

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
        "--epochs", type=int, default=10
    )

    parser.add_argument(
        "--limit", type=int, default=0
    )

    parser.add_argument(
        "--output", type=Path, required=True
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.limit < 0:
        parser.error("Invalid epochs or limit")

    if args.output.exists():
        parser.error(
            "Output folder already exists"
        )

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)

    args.output.mkdir(
        parents=True, exist_ok=False
    )

    print("=" * 50)
    print("VAANI AI - WIDER DECODER TRAINING")
    print("=" * 50)

    train_loader = load_data(
        "train", args.limit
    )

    val_loader = load_data(
        "validation", args.limit
    )

    model = SpeechAutoencoder2Ch()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    best_loss = float("inf")

    checkpoint = args.output / "model.pth"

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
                    model.state_dict(), checkpoint
                )

                print("Best 2-channel model saved!")

    print("\nTraining completed")
    print("Best validation MSE:", best_loss)
    print("Checkpoint:", checkpoint)


if __name__ == "__main__":
    main()
