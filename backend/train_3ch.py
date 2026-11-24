
"""
VAANI AI - 3 CHANNEL TRAINING

Train the wider CNN using 3 latent channels.

Input Mel:       (1, 80, 63)
Compressed Mel:  (3, 20, 16)
Output Mel:      (1, 80, 63)

Quantization: 4-bit
Packet size: 480 bytes

Uses normal Mean Squared Error (MSE) loss.

The original 2-channel model model is not modified.
"""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dataset_loader import SpeechDataset
from model_3ch import SpeechAutoencoder3Ch


BASE = Path(__file__).resolve().parent


def load_data(split, limit):
    """Load training or validation dataset."""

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
    """Run one training or validation epoch."""

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_samples = 0

    with torch.set_grad_enabled(training):

        for mel in loader:

            reconstructed = model(mel)

            # Normal Mel reconstruction MSE
            loss = (
                (mel - reconstructed) ** 2
            ).mean()

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            batch_size = len(mel)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / total_samples


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.limit < 0:
        parser.error("Invalid epochs or limit")

    if args.output.exists():
        parser.error(
            "Output folder already exists. "
            "Choose another output folder."
        )

    # Reproducible training
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    # CPU training
    torch.set_num_threads(4)

    print("=" * 50)
    print("VAANI AI - 3 CHANNEL TRAINING")
    print("=" * 50)

    print("Epochs:", args.epochs)
    print("Sample limit:", args.limit)
    print("Latent channels: 3")
    print("Quantization: 4-bit")
    print("Learning rate: 0.001")

    train_loader = load_data(
        "train",
        args.limit
    )

    val_loader = load_data(
        "validation",
        args.limit
    )

    # IMPORTANT: Use the 3-channel model
    model = SpeechAutoencoder3Ch()

    # Verify compressed latent shape
    with torch.no_grad():
        sample = torch.zeros(1, 1, 80, 63)
        latent = model.encode(sample)

    assert latent.shape == (1, 3, 20, 16), (
        "Unexpected latent shape"
    )

    print("Latent shape:", tuple(latent.shape))

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    # Create separate checkpoint folder
    args.output.mkdir(
        parents=True,
        exist_ok=False
    )

    best_loss = float("inf")

    checkpoint = args.output / "model.pth"
    history_file = args.output / "history.csv"

    with history_file.open(
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "epoch",
            "train_mse",
            "validation_mse"
        ])

        for epoch in range(args.epochs):

            train_loss = run_epoch(
                model,
                train_loader,
                optimizer
            )

            val_loss = run_epoch(
                model,
                val_loader
            )

            print(
                f"Epoch {epoch + 1}/{args.epochs} "
                f"| Train: {train_loss:.6f} "
                f"| Validation: {val_loss:.6f}",
                flush=True
            )

            writer.writerow([
                epoch + 1,
                train_loss,
                val_loss
            ])

            file.flush()

            # Save the best model
            if val_loss < best_loss:

                best_loss = val_loss

                torch.save(
                    model.state_dict(),
                    checkpoint
                )

                print("Best 3-channel model saved!")

    print()
    print("=" * 50)
    print("TRAINING COMPLETED")
    print("=" * 50)

    print("Best validation MSE:", best_loss)
    print("Checkpoint:", checkpoint)
    print("History:", history_file)


if __name__ == "__main__":
    main()
