
"""
VAANI AI - ULTRA LOW BITRATE MODEL

Designed for the 2 kbps speech compression mode.

Input:  (batch, 1, 80, 63)
Latent: (batch, 1, 20, 16)
Output: (batch, 1, 80, 63)

Uses 3-bit quantization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class UltraLowAutoencoder(nn.Module):

    def __init__(self):
        super().__init__()

        # Compress the Mel spectrogram.
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(16, 8, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(8, 1, kernel_size=1),
            nn.Tanh()
        )

        # Reconstruct the Mel spectrogram.
        self.decoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(
                32, 32, 3,
                stride=2,
                padding=1,
                output_padding=1
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                32, 1, 3,
                stride=2,
                padding=1,
                output_padding=1
            )
        )

    def encode(self, mel):
        return self.encoder(mel)

    def quantize(self, latent):
        """
        Quantize to 7 levels:
        -3, -2, -1, 0, 1, 2, 3

        These are stored using 3 bits.
        """

        quantized = (
            torch.round(latent * 3)
            .clamp(-3, 3) / 3
        )

        # Straight-through estimator for training.
        return latent + (
            quantized - latent
        ).detach()

    def decode(self, latent):
        reconstructed = self.decoder(latent)

        return F.interpolate(
            reconstructed,
            size=(80, 63),
            mode="bilinear",
            align_corners=False
        )

    def forward(self, mel):
        latent = self.encode(mel)
        latent = self.quantize(latent)
        return self.decode(latent)


if __name__ == "__main__":
    torch.manual_seed(42)

    model = UltraLowAutoencoder()
    sample = torch.randn(2, 1, 80, 63)

    with torch.no_grad():
        latent = model.encode(sample)
        output = model(sample)

    print("VAANI AI - ULTRA LOW MODEL TEST")
    print("Input:", tuple(sample.shape))
    print("Latent:", tuple(latent.shape))
    print("Output:", tuple(output.shape))

    values = latent[0].numel()
    bits = 3
    packet_bytes = (values * bits + 7) // 8

    print("Packet size:", packet_bytes, "bytes")

    assert latent.shape == (2, 1, 20, 16)
    assert output.shape == sample.shape
    assert packet_bytes == 120

    print("Architecture test passed!")
