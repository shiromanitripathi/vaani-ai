
"""
VAANI AI - HIGH RATE SPEECH CODEC

Compress speech using the trained 6-channel model.

WAV -> Mel -> Neural Encoder -> 4-bit .vai
.vai -> Neural Decoder -> Mel -> HiFi-GAN -> WAV

Designed for the 16 kbps compression budget.
"""

import argparse
import hashlib
import struct
import zlib
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from speechbrain.inference.vocoders import HIFIGAN
from speechbrain.utils.fetching import LocalStrategy

from audio import (
    get_vocoder,
    SAMPLE_RATE,
    audio_to_vocoder_mel,
    normalize_mel,
    denormalize_mel
)

from model_high_rate import HighRateAutoencoder


# ---------------------------------------
# Paths and codec settings
# ---------------------------------------

PROJECT = Path("E:/VAANI-AI")

CHECKPOINT = (
    Path(__file__).resolve().parent / "checkpoints/high_rate_full/model.pth"
)

OUTPUT = PROJECT / "outputs/high_rate_codec_test"

WINDOW = 63
STEP = 31
MEL_HOP = 256

CHANNELS = 6
PACKET_BYTES = 960

# Internal binary format identifier.
MAGIC = b"VA16"

# 32-byte header:
# magic, sample count, packet count,
# checkpoint fingerprint, CRC32
HEADER_FORMAT = "<4sII16sI"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)


# ---------------------------------------
# Load trained neural network
# ---------------------------------------

def load_model():
    """Load the trained 6-channel model."""

    model = HighRateAutoencoder()

    weights = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(weights)
    model.eval()

    return model


def checkpoint_id():
    """Create a fingerprint of the checkpoint."""

    data = CHECKPOINT.read_bytes()

    return hashlib.sha256(data).digest()[:16]


# ---------------------------------------
# Mel window scheduling
# ---------------------------------------

def get_window_positions(total_frames):
    """Generate overlapping 63-frame windows."""

    if total_frames < 1:
        raise ValueError("Mel spectrogram is empty")

    positions = [0]

    while positions[-1] + WINDOW < total_frames:
        positions.append(
            positions[-1] + STEP
        )

    return positions


# ---------------------------------------
# Pack 4-bit latent values
# ---------------------------------------

def pack_latent(latent):
    """Convert 6-channel latent into 960 bytes."""

    values = (
        latent.detach().cpu() * 7
    ).round().clamp(-7, 7)

    values = (
        values.to(torch.int8)
        .numpy()
        .flatten()
        .astype(np.int16)
    )

    if len(values) != CHANNELS * 20 * 16:
        raise ValueError("Incorrect latent dimensions")

    # Convert signed values to 4-bit representation.
    unsigned = values & 15

    # Store two 4-bit numbers in each byte.
    first = unsigned[0::2]
    second = unsigned[1::2]

    packed = (
        (first << 4) | second
    ).astype(np.uint8)

    result = packed.tobytes()

    if len(result) != PACKET_BYTES:
        raise ValueError("Incorrect packet size")

    return result


def unpack_latent(data):
    """Restore the six-channel latent tensor."""

    if len(data) != PACKET_BYTES:
        raise ValueError("Incorrect packet length")

    packed = np.frombuffer(
        data,
        dtype=np.uint8
    )

    values = np.empty(
        PACKET_BYTES * 2,
        dtype=np.int16
    )

    values[0::2] = packed >> 4
    values[1::2] = packed & 15

    # Restore negative numbers.
    values[values >= 8] -= 16

    restored = values.astype(np.float32) / 7.0

    return torch.from_numpy(
        restored
    ).reshape(1, CHANNELS, 20, 16)


# ---------------------------------------
# Encode WAV to VAI
# ---------------------------------------

def encode_wav(model, input_file, output_file):
    """Compress input audio into a VAI file."""

    input_file = Path(input_file)
    output_file = Path(output_file)

    audio, _ = librosa.load(
        str(input_file),
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("Audio file is empty")

    if len(audio) > 0xFFFFFFFF:
        raise ValueError("Audio exceeds format limit")

    mel = audio_to_vocoder_mel(audio)
    normalized = normalize_mel(mel)

    total_frames = normalized.shape[1]

    positions = get_window_positions(
        total_frames
    )

    packets = []

    with torch.no_grad():

        for start in positions:

            window = normalized[
                :, start:start + WINDOW
            ]

            # Pad the final incomplete window.
            if window.shape[1] < WINDOW:

                padding = WINDOW - window.shape[1]

                window = torch.cat(
                    [
                        window,
                        window[:, -1:].repeat(
                            1, padding
                        )
                    ],
                    dim=1
                )

            x = window.unsqueeze(0).unsqueeze(0)

            latent = model.encode(x)

            packet = pack_latent(latent)

            packets.append(packet)

    payload = b"".join(packets)

    header = struct.pack(
        HEADER_FORMAT,
        MAGIC,
        len(audio),
        len(packets),
        checkpoint_id(),
        zlib.crc32(payload)
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file.write_bytes(
        header + payload
    )

    return len(audio), len(packets)


# ---------------------------------------
# Decode VAI to WAV
# ---------------------------------------

def decode_vai(model, input_file, output_file):
    """Reconstruct audio from a VAI file."""

    input_file = Path(input_file)
    output_file = Path(output_file)

    data = input_file.read_bytes()

    if len(data) < HEADER_SIZE:
        raise ValueError("Incomplete VAI header")

    header = data[:HEADER_SIZE]
    payload = data[HEADER_SIZE:]

    (
        magic,
        sample_count,
        packet_count,
        model_id,
        crc
    ) = struct.unpack(
        HEADER_FORMAT,
        header
    )

    if magic != MAGIC:
        raise ValueError(
            "Unsupported VAI high-rate format"
        )

    if model_id != checkpoint_id():
        raise ValueError(
            "This file requires a different model checkpoint"
        )

    if sample_count == 0:
        raise ValueError("Invalid sample count")

    original_frames = sample_count // MEL_HOP + 1

    positions = get_window_positions(
        original_frames
    )

    if packet_count != len(positions):
        raise ValueError("Invalid packet count")

    if len(payload) != packet_count * PACKET_BYTES:
        raise ValueError("Incorrect compressed data length")

    if zlib.crc32(payload) != crc:
        raise ValueError("Compressed file checksum failed")

    output_frames = positions[-1] + WINDOW

    reconstructed = torch.zeros(
        80, output_frames
    )

    weight_sum = torch.zeros(
        output_frames
    )

    # Overlap weighting reduces window boundaries.
    weights = (
        0.1
        + 0.9 * torch.hann_window(
            WINDOW,
            periodic=False
        )
    )

    with torch.no_grad():

        for index, start in enumerate(positions):

            first_byte = index * PACKET_BYTES
            last_byte = first_byte + PACKET_BYTES

            packet = payload[
                first_byte:last_byte
            ]

            latent = unpack_latent(packet)

            mel_window = model.decode(
                latent
            )[0, 0]

            reconstructed[
                :, start:start + WINDOW
            ] += mel_window * weights.unsqueeze(0)

            weight_sum[
                start:start + WINDOW
            ] += weights

    # Average overlapping windows.
    reconstructed /= weight_sum.unsqueeze(0)

    # Remove padded frames.
    reconstructed = reconstructed[
        :, :original_frames
    ]

    reconstructed = denormalize_mel(
        reconstructed
    )

    vocoder = get_vocoder()   # loaded once, shared by all codecs

    with torch.no_grad():

        waveform = vocoder.decode_batch(
            reconstructed.unsqueeze(0)
        )

    audio = (
        waveform.squeeze()
        .cpu()
        .numpy()
    )

    # Match original length exactly.
    audio = librosa.util.fix_length(
        audio,
        size=sample_count
    )

    if not np.isfinite(audio).all():
        raise ValueError("Invalid reconstructed audio")

    peak = np.max(np.abs(audio))

    if peak > 0.99:
        audio = audio * (0.99 / peak)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    sf.write(
        str(output_file),
        audio,
        SAMPLE_RATE
    )


# ---------------------------------------
# Standalone codec test
# ---------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to a test WAV file"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT
    )

    args = parser.parse_args()

    torch.set_num_threads(4)

    if not args.input.is_file():
        parser.error("Input WAV file not found")

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    compressed_file = (
        args.output / "compressed.vai"
    )

    reconstructed_file = (
        args.output / "reconstructed.wav"
    )

    print("=" * 50)
    print("VAANI AI - HIGH RATE CODEC TEST")
    print("=" * 50)

    model = load_model()

    print("\nEncoding speech...")

    samples, packets = encode_wav(
        model,
        args.input,
        compressed_file
    )

    print("Encoded packets:", packets)

    print("\nReconstructing speech...")

    decode_vai(
        model,
        compressed_file,
        reconstructed_file
    )

    compressed_size = compressed_file.stat().st_size

    duration = samples / SAMPLE_RATE

    bitrate = (
        compressed_size * 8
    ) / (duration * 1000)

    print("\n" + "=" * 50)
    print("COMPRESSION RESULTS")
    print("=" * 50)

    print("Duration:", round(duration, 3), "seconds")
    print("Packets:", packets)
    print("Compressed size:", compressed_size, "bytes")
    print("Actual bitrate:", round(bitrate, 3), "kbps")

    if bitrate <= 16:
        print("16 kbps budget: PASSED")
    else:
        print("16 kbps budget: FAILED")

    print("\nCompressed file:", compressed_file)
    print("Reconstructed WAV:", reconstructed_file)
    print("\nTest completed!")


if __name__ == "__main__":
    main()
