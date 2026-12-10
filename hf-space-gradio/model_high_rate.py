
"""
VAANI AI - HIGH BITRATE NEURAL MODEL

Experimental model for the 16 kbps mode.

Input:  (batch, 1, 80, 63)
Latent: (batch, 6, 20, 16)
Output: (batch, 1, 80, 63)

Uses 4-bit quantization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HighRateAutoencoder(nn.Module):

    def __init__(self):
        super().__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(16, 8, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(8, 6, kernel_size=1),
            nn.Tanh()
        )

        # Wider decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(6, 32, 3, padding=1),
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
        # Quantization levels: -7 to +7
        quantized = torch.round(
            latent * 7
        ).clamp(-7, 7) / 7

        # Straight-through estimator
        return latent + (quantized - latent).detach()

    def decode(self, latent):
        mel = self.decoder(latent)

        return F.interpolate(
            mel,
            size=(80, 63),
            mode="bilinear",
            align_corners=False
        )

    def forward(self, mel):
        latent = self.encode(mel)
        quantized = self.quantize(latent)
        return self.decode(quantized)


if __name__ == "__main__":

    model = HighRateAutoencoder()

    sample = torch.randn(2, 1, 80, 63)

    with torch.no_grad():
        latent = model.encode(sample)
        output = model(sample)

    print("VAANI AI - HIGH RATE MODEL TEST")

    print("Input:", tuple(sample.shape))
    print("Latent:", tuple(latent.shape))
    print("Output:", tuple(output.shape))

    # 6 * 20 * 16 = 1920 values
    # 2 quantized values fit into one byte
    packet_bytes = latent[0].numel() // 2

    print("Packet size:", packet_bytes, "bytes")

    assert latent.shape == (2, 6, 20, 16)
    assert output.shape == sample.shape
    assert packet_bytes == 960

    print("Architecture test passed!")
