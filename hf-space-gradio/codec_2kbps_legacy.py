
"""
VAANI AI - 2 KBPS SPEECH CODEC

One latent channel, signed 3-bit quantization.
Each compressed packet contains 120 bytes.

WAV -> Mel -> Neural Encoder -> VAI
VAI -> Neural Decoder -> Mel -> HiFi-GAN -> WAV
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

from model_ultra_low import UltraLowAutoencoder


BASE = Path(__file__).resolve().parent
PROJECT = BASE.parent

CHECKPOINT = BASE / "checkpoints/ultra_low_full/model.pth"
OUTPUT = PROJECT / "outputs/ultra_low_codec_test"

WINDOW = 63
STEP = 31
MEL_HOP = 256

CHANNELS = 1
PACKET_BYTES = 120
BITRATE_LIMIT = 2.0

# Internal format identifier, not shown in the UI.
MAGIC = b"VA02"

HEADER_FORMAT = "<4sII16sI"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)


def load_model():
    """Load the trained neural network."""

    model = UltraLowAutoencoder()

    weights = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(weights)
    model.eval()

    return model


def checkpoint_id():
    """Identify the exact trained checkpoint."""

    data = CHECKPOINT.read_bytes()
    return hashlib.sha256(data).digest()[:16]


def get_window_positions(total_frames):
    """Calculate overlapping Mel windows."""

    if total_frames < 1:
        raise ValueError("Empty Mel spectrogram")

    positions = [0]

    while positions[-1] + WINDOW < total_frames:
        positions.append(positions[-1] + STEP)

    return positions


def pack_latent(latent):
    """Pack 320 signed 3-bit values into 120 bytes."""

    values = (
        (latent.detach().cpu() * 3)
        .round()
        .clamp(-3, 3)
        .to(torch.int8)
        .numpy()
        .flatten()
    )

    if len(values) != 320:
        raise ValueError("Incorrect latent dimensions")

    packed = bytearray()
    current_byte = 0
    bit_count = 0

    for value in values:
        unsigned = int(value) & 7

        for shift in (2, 1, 0):
            bit = (unsigned >> shift) & 1

            current_byte = (current_byte << 1) | bit
            bit_count += 1

            if bit_count == 8:
                packed.append(current_byte)
                current_byte = 0
                bit_count = 0

    if bit_count != 0:
        raise ValueError("Unexpected remaining bits")

    if len(packed) != PACKET_BYTES:
        raise ValueError("Incorrect packet size")

    return bytes(packed)


def unpack_latent(data):
    """Recover 320 signed 3-bit latent values."""

    if len(data) != PACKET_BYTES:
        raise ValueError("Incorrect packet length")

    values = []
    current_value = 0
    bits_collected = 0

    for byte in data:
        for shift in range(7, -1, -1):
            bit = (byte >> shift) & 1

            current_value = (current_value << 1) | bit
            bits_collected += 1

            if bits_collected == 3:
                if current_value >= 4:
                    current_value -= 8

                if current_value < -3:
                    raise ValueError("Invalid latent value")

                values.append(current_value)

                current_value = 0
                bits_collected = 0

    if len(values) != 320:
        raise ValueError("Incorrect latent value count")

    restored = np.array(
        values,
        dtype=np.float32
    ) / 3.0

    return torch.from_numpy(restored).reshape(
        1, CHANNELS, 20, 16
    )


def encode_wav(model, input_file, output_file):
    """Compress audio into a VAI file."""

    input_file = Path(input_file)
    output_file = Path(output_file)

    audio, _ = librosa.load(
        str(input_file),
        sr=SAMPLE_RATE,
        mono=True
    )

    sample_count = len(audio)

    if sample_count == 0:
        raise ValueError("Input audio is empty")

    if sample_count > 0xFFFFFFFF:
        raise ValueError("Audio exceeds format limit")

    mel = audio_to_vocoder_mel(audio)
    normalized = normalize_mel(mel)

    positions = get_window_positions(
        normalized.shape[1]
    )

    duration = sample_count / SAMPLE_RATE

    # Include the 32-byte header in bitrate calculations.
    expected_size = (
        HEADER_SIZE + len(positions) * PACKET_BYTES
    )

    expected_bitrate = (
        expected_size * 8 / (duration * 1000)
    )

    print(
        "Expected bitrate:",
        round(expected_bitrate, 3),
        "kbps"
    )

    if expected_bitrate > BITRATE_LIMIT:
        raise ValueError(
            f"Required bitrate {expected_bitrate:.3f} kbps "
            f"exceeds the {BITRATE_LIMIT} kbps limit."
        )

    packets = []

    with torch.no_grad():
        for start in positions:
            window = normalized[
                :, start:start + WINDOW
            ]

            if window.shape[1] < WINDOW:
                padding = WINDOW - window.shape[1]

                window = torch.cat(
                    [
                        window,
                        window[:, -1:].repeat(1, padding)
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
        sample_count,
        len(packets),
        checkpoint_id(),
        zlib.crc32(payload)
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file.write_bytes(header + payload)

    return sample_count, len(packets)


def decode_vai(model, input_file, output_file):
    """Reconstruct a WAV file from VAI data."""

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
    ) = struct.unpack(HEADER_FORMAT, header)

    if magic != MAGIC:
        raise ValueError("Unsupported VAI format")

    if sample_count == 0:
        raise ValueError("Invalid sample count")

    if model_id != checkpoint_id():
        raise ValueError(
            "File requires a different model checkpoint"
        )

    original_frames = sample_count // MEL_HOP + 1

    positions = get_window_positions(
        original_frames
    )

    if packet_count != len(positions):
        raise ValueError("Invalid packet count")

    if len(payload) != packet_count * PACKET_BYTES:
        raise ValueError("Incorrect payload size")

    if zlib.crc32(payload) != crc:
        raise ValueError("Checksum verification failed")

    output_frames = positions[-1] + WINDOW

    reconstructed = torch.zeros(80, output_frames)
    weight_sum = torch.zeros(output_frames)

    weights = (
        0.1
        + 0.9 * torch.hann_window(
            WINDOW,
            periodic=False
        )
    )

    with torch.no_grad():
        for index, start in enumerate(positions):
            offset = index * PACKET_BYTES

            packet = payload[
                offset:offset + PACKET_BYTES
            ]

            latent = unpack_latent(packet)
            mel_window = model.decode(latent)[0, 0]

            reconstructed[
                :, start:start + WINDOW
            ] += mel_window * weights.unsqueeze(0)

            weight_sum[
                start:start + WINDOW
            ] += weights

    reconstructed /= weight_sum.unsqueeze(0)
    reconstructed = reconstructed[:, :original_frames]
    reconstructed = denormalize_mel(reconstructed)

    vocoder = get_vocoder()   # loaded once, shared by all codecs

    with torch.no_grad():
        waveform = vocoder.decode_batch(
            reconstructed.unsqueeze(0)
        )

    audio = waveform.squeeze().cpu().numpy()

    audio = librosa.util.fix_length(
        audio,
        size=sample_count
    )

    if not np.isfinite(audio).all():
        raise ValueError("Invalid reconstructed audio")

    peak = np.max(np.abs(audio))

    if peak > 0.99:
        audio *= 0.99 / peak

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    sf.write(
        str(output_file),
        audio,
        SAMPLE_RATE
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT
    )

    args = parser.parse_args()

    torch.set_num_threads(4)

    if not args.input.is_file():
        parser.error("Input audio file not found")

    model = load_model()

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    compressed = args.output / "compressed.vai"
    reconstructed = args.output / "reconstructed.wav"

    print("=" * 50)
    print("VAANI AI - 2 KBPS CODEC")
    print("=" * 50)

    samples, packets = encode_wav(
        model,
        args.input,
        compressed
    )

    print("Encoded packets:", packets)

    decode_vai(
        model,
        compressed,
        reconstructed
    )

    duration = samples / SAMPLE_RATE
    file_size = compressed.stat().st_size

    bitrate = (
        file_size * 8 / (duration * 1000)
    )

    print("\nCOMPRESSION RESULTS")
    print("-------------------")
    print("Duration:", round(duration, 3), "seconds")
    print("Packets:", packets)
    print("Compressed size:", file_size, "bytes")
    print("Actual bitrate:", round(bitrate, 3), "kbps")

    print(
        "2 kbps budget:",
        "PASSED" if bitrate <= 2 else "FAILED"
    )

    print("Compressed file:", compressed)
    print("Reconstructed WAV:", reconstructed)


if __name__ == "__main__":
    main()
