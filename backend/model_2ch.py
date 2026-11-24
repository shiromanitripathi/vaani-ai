
"""
Vaani AI - Wider Decoder Experiment

Same compact latent as the earlier model:
2 channels x 20 x 16

Uses a wider decoder to reconstruct more
speech detail from the compressed features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpeechAutoencoder2Ch(nn.Module):

    def __init__(self):
        super().__init__()

        # Encoder: Mel -> compressed latent
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(16, 8, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(8, 2, kernel_size=1),
            nn.Tanh()
        )

        # Wider decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1),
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

    def quantize(self, encoded):
        # Simulated 4-bit quantization
        quantized = torch.round(
            encoded * 7
        ).clamp(-7, 7) / 7

        # Straight-through estimator
        return encoded + (
            quantized - encoded
        ).detach()

    def decode(self, encoded):
        reconstructed = self.decoder(encoded)

        return F.interpolate(
            reconstructed,
            size=(80, 63),
            mode="bilinear",
            align_corners=False
        )

    def forward(self, mel):
        encoded = self.encode(mel)
        quantized = self.quantize(encoded)

        return self.decode(quantized)


if __name__ == "__main__":

    model = SpeechAutoencoder2Ch()

    sample = torch.randn(
        2, 1, 80, 63
    )

    output = model(sample)
    latent = model.encode(sample)

    print("Input:", tuple(sample.shape))
    print("Latent:", tuple(latent.shape))
    print("Output:", tuple(output.shape))

    print(
        "Parameters:",
        sum(
            p.numel()
            for p in model.parameters()
        )
    )

    assert latent.shape == (2, 2, 20, 16)
    assert output.shape == sample.shape

    print("2-channel architecture test passed!")
