
"""
VAANI AI - LOW BITRATE NEURAL MODEL

2 latent channels with 3-bit quantization.

Input:  (batch, 1, 80, 63)
Latent: (batch, 2, 20, 16)
Output: (batch, 1, 80, 63)
"""

import torch

from model_2ch import SpeechAutoencoder2Ch


class LowRateAutoencoder(SpeechAutoencoder2Ch):
    """
    Reuse the existing 2-channel network.

    Only change how latent values are quantized.
    """

    def quantize(self, latent):
        # 3-bit signed representation.
        # Seven levels: -3, -2, -1, 0, 1, 2, 3.
        quantized = torch.round(
            latent * 3
        ).clamp(-3, 3) / 3

        # Straight-through estimator:
        # allows gradients during training.
        return latent + (
            quantized - latent
        ).detach()


if __name__ == "__main__":

    model = LowRateAutoencoder()

    sample = torch.randn(2, 1, 80, 63)

    with torch.no_grad():
        latent = model.encode(sample)
        output = model(sample)

    print("VAANI AI - LOW RATE MODEL TEST")
    print("Input:", tuple(sample.shape))
    print("Latent:", tuple(latent.shape))
    print("Output:", tuple(output.shape))

    values_per_packet = latent[0].numel()

    # Each value occupies 3 bits.
    packet_bytes = values_per_packet * 3 // 8

    print("Packet size:", packet_bytes, "bytes")

    assert latent.shape == (2, 2, 20, 16)
    assert output.shape == sample.shape
    assert packet_bytes == 240

    print("Architecture test passed!")
