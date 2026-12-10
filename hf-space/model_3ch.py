
"""
VAANI AI - 3 CHANNEL EXPERIMENT

Uses a wider CNN decoder with a larger
compressed latent representation.

Input Mel:       (1, 80, 63)
Compressed Mel:  (3, 20, 16)
Output Mel:      (1, 80, 63)

Quantization: 4-bit
Packet size: 480 bytes

This is an experimental model.
The original 2-channel model remains unchanged.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpeechAutoencoder3Ch(nn.Module):

    def __init__(self):
        super().__init__()

        # Encoder: Mel spectrogram -> compressed features
        self.encoder = nn.Sequential(

            nn.Conv2d(
                1, 16, 3,
                stride=2,
                padding=1
            ),
            nn.ReLU(),

            nn.Conv2d(
                16, 8, 3,
                stride=2,
                padding=1
            ),
            nn.ReLU(),

            # Three output channels instead of two
            nn.Conv2d(
                8, 3,
                kernel_size=1
            ),
            nn.Tanh()
        )

        # Wider decoder
        self.decoder = nn.Sequential(

            # Accept three compressed channels
            nn.Conv2d(
                3, 32, 3,
                padding=1
            ),
            nn.ReLU(),

            nn.Conv2d(
                32, 32, 3,
                padding=1
            ),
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
        """
        Convert Mel spectrogram into a
        compact 3-channel latent tensor.
        """
        return self.encoder(mel)

    def quantize(self, encoded):
        """
        Simulate signed 4-bit quantization.

        Values are rounded to one of 15 levels
        from -7 to +7.

        Straight-through estimator allows
        gradients during training.
        """

        quantized = torch.round(
            encoded * 7
        ).clamp(-7, 7) / 7

        return encoded + (
            quantized - encoded
        ).detach()

    def decode(self, encoded):
        """
        Reconstruct the Mel spectrogram
        from compressed features.
        """

        reconstructed = self.decoder(encoded)

        return F.interpolate(
            reconstructed,
            size=(80, 63),
            mode="bilinear",
            align_corners=False
        )

    def forward(self, mel):
        """
        Complete neural compression pipeline.
        """

        encoded = self.encode(mel)

        quantized = self.quantize(encoded)

        return self.decode(quantized)


if __name__ == "__main__":

    # Test with two Mel spectrograms
    model = SpeechAutoencoder3Ch()

    sample = torch.randn(
        2, 1, 80, 63
    )

    with torch.no_grad():
        output = model(sample)
        latent = model.encode(sample)

    print("=" * 50)
    print("VAANI AI - 3 CHANNEL ARCHITECTURE TEST")
    print("=" * 50)

    print("Input:", tuple(sample.shape))
    print("Latent:", tuple(latent.shape))
    print("Output:", tuple(output.shape))

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Parameters:", parameter_count)

    # Check expected tensor dimensions
    assert latent.shape == (2, 3, 20, 16)
    assert output.shape == sample.shape

    # 3 * 20 * 16 = 960 values
    # Two 4-bit values per byte = 480 bytes
    latent_values = latent[0].numel()
    packet_bytes = latent_values // 2

    assert packet_bytes == 480

    print("Latent values:", latent_values)
    print("Compressed packet size:", packet_bytes, "bytes")

    print("\n3-channel architecture test passed!")
