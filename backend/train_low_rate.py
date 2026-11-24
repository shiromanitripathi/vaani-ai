
"""
VAANI AI - LOW BITRATE TRAINING

Fine-tune the existing 2-channel neural network
with 3-bit quantization.

Examples:

Smoke test:
python train_low_rate.py --epochs 2 --limit 512

Full training:
python train_low_rate.py --epochs 10 --limit 0
"""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader, Subset

from dataset_loader import SpeechDataset
from model_low_rate import LowRateAutoencoder


BASE = Path(__file__).resolve().parent

OUTPUT_BASE = BASE / "checkpoints"

# Prefer the renamed checkpoint if available.
ORIGINAL_MODEL = OUTPUT_BASE / "efficient.pth"

if not ORIGINAL_MODEL.is_file():
    ORIGINAL_MODEL = (
        OUTPUT_BASE / "model_2ch_full/model.pth"
    )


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

    total_loss = 0.0
    total_samples = 0

    with torch.set_grad_enabled(training):

        for mel in loader:

            prediction = model(mel)

            loss = torch.mean(
                (prediction - mel) ** 2
            )

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            batch_size = mel.shape[0]

            total_loss += (
                loss.item() * batch_size
            )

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
        default=OUTPUT_BASE / "low_rate_full"
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.limit < 0:
        parser.error("Invalid training arguments")

    if args.output.exists():
        parser.error(
            "Output folder exists. Choose another folder."
        )

    if not ORIGINAL_MODEL.is_file():
        parser.error(
            "Original 2-channel checkpoint not found"
        )

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)

    print("=" * 50)
    print("VAANI AI - LOW RATE TRAINING")
    print("=" * 50)

    train_loader = make_loader(
        "train",
        args.limit
    )

    val_loader = make_loader(
        "validation",
        args.limit
    )

    model = LowRateAutoencoder()

    weights = torch.load(
        ORIGINAL_MODEL,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(weights)

    print("Starting checkpoint:", ORIGINAL_MODEL)

    # Lower learning rate for fine-tuning.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0001
    )

    initial_loss = run_epoch(
        model,
        val_loader
    )

    print(
        "Initial 3-bit validation MSE:",
        round(initial_loss, 6)
    )

    args.output.mkdir(
        parents=True,
        exist_ok=False
    )

    best_loss = float("inf")

    history_path = args.output / "history.csv"

    with history_path.open(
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

            writer.writerow([
                epoch + 1,
                train_loss,
                val_loss
            ])

            file.flush()

            print(
                f"Epoch {epoch + 1}/{args.epochs} "
                f"| Train: {train_loss:.6f} "
                f"| Validation: {val_loss:.6f}",
                flush=True
            )

            if val_loss < best_loss:

                best_loss = val_loss

                torch.save(
                    model.state_dict(),
                    args.output / "model.pth"
                )

                print("Best checkpoint saved!")

    print("\nTraining completed!")
    print("Best validation MSE:", best_loss)
    print(
        "Checkpoint:",
        args.output / "model.pth"
    )


if __name__ == "__main__":
    main()
