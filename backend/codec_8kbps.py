
"""
VAANI AI - OPTIMIZED 3-CHANNEL CODEC

WAV -> Mel -> 3-channel -> .vai
.vai -> 3-channel -> Mel -> HiFi-GAN -> WAV

Features:
- 3-channel learned latent
- Signed 4-bit quantization
- 480 bytes per packet
- Optimized Mel-window scheduling
- Model checkpoint verification
- CRC32 checksum
- 32-byte file header

No training required.
"""

from pathlib import Path
import hashlib
import struct
import zlib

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

from model_3ch import SpeechAutoencoder3Ch


# Project root = the folder above backend/, wherever the project is unzipped.
PROJECT = Path(__file__).resolve().parent.parent

CHECKPOINT = (
    Path(__file__).resolve().parent / "checkpoints/model_3ch_full/model.pth"
)

OUTPUT = PROJECT / "outputs/codec_3ch_test"

WINDOW = 63
STEP = 31
MEL_HOP = 256

CHANNELS = 3
PACKET_BYTES = 480

# Separate format identifier for the new codec.
# This prevents old files being decoded incorrectly.
MAGIC = b"VA43"

HEADER_FORMAT = "<4sII16sI"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)


def load_model():
    """Load trained 3-channel 2-channel model."""

    model = SpeechAutoencoder3Ch()

    weights = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(weights)
    model.eval()

    return model


def checkpoint_id():
    """Identify the exact neural model used."""

    checkpoint_bytes = CHECKPOINT.read_bytes()

    return hashlib.sha256(
        checkpoint_bytes
    ).digest()[:16]


def get_window_positions(total_frames):
    """
    Generate just enough windows to cover the
    entire Mel spectrogram.

    Each window has 63 frames.
    Consecutive windows start 31 frames apart.
    """

    if total_frames < 1:
        raise ValueError("Mel spectrogram is empty")

    positions = [0]

    while positions[-1] + WINDOW < total_frames:
        positions.append(
            positions[-1] + STEP
        )

    return positions


def pack_latent(latent):
    """Pack 3-channel latent into 480 bytes."""

    values = (
        latent.detach().cpu() * 7
    ).round().clamp(-7, 7)

    values = (
        values.to(torch.int8)
        .numpy()
        .flatten()
        .astype(np.int16)
    )

    # Convert signed integers to 4-bit values.
    unsigned = values & 15

    # Pack two 4-bit values into one byte.
    first = unsigned[0::2]
    second = unsigned[1::2]

    packed = (
        (first << 4) | second
    ).astype(np.uint8)

    result = packed.tobytes()

    if len(result) != PACKET_BYTES:
        raise ValueError("Unexpected packet size")

    return result


def unpack_latent(data):
    """Restore the 3-channel latent from bytes."""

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

    # Recover signed values.
    values[values >= 8] -= 16

    restored = (
        values.astype(np.float32) / 7.0
    )

    return torch.from_numpy(
        restored
    ).reshape(1, CHANNELS, 20, 16)


def encode_wav(model, input_file, output_file):
    """Compress an audio file to VAI format."""

    audio, _ = librosa.load(
        str(input_file),
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("Input audio is empty")

    if len(audio) > 0xFFFFFFFF:
        raise ValueError("Audio exceeds file format limit")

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

            # Pad final window if necessary.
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


def decode_vai(model, input_file, output_file):
    """Decompress a VAI file into a WAV file."""

    data = input_file.read_bytes()

    if len(data) < HEADER_SIZE:
        raise ValueError("Incomplete VAI header")

    header = data[:HEADER_SIZE]
    payload = data[HEADER_SIZE:]

    magic, sample_count, packet_count, model_id, crc = (
        struct.unpack(HEADER_FORMAT, header)
    )

    if magic != MAGIC:
        raise ValueError(
            "Not an optimized 3-channel file"
        )

    if model_id != checkpoint_id():
        raise ValueError(
            "File was encoded with a different model"
        )

    if sample_count == 0:
        raise ValueError("Invalid audio sample count")

    # Recover the original Mel frame count.
    original_frames = sample_count // MEL_HOP + 1

    positions = get_window_positions(
        original_frames
    )

    if packet_count != len(positions):
        raise ValueError("Invalid packet count")

    if len(payload) != packet_count * PACKET_BYTES:
        raise ValueError("Incorrect compressed data size")

    if zlib.crc32(payload) != crc:
        raise ValueError("Checksum verification failed")

    # Enough space for all reconstructed windows.
    output_frames = positions[-1] + WINDOW

    reconstructed = torch.zeros(
        80, output_frames
    )

    weight_sum = torch.zeros(
        output_frames
    )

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

    # Combine overlapping reconstructed frames.
    reconstructed /= weight_sum.unsqueeze(0)

    # Remove additional padded Mel frames.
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

    # Restore the original sample count.
    audio = librosa.util.fix_length(
        audio,
        size=sample_count
    )

    if not np.isfinite(audio).all():
        raise ValueError("Invalid reconstructed audio")

    peak = np.max(np.abs(audio))

    if peak > 0.99:
        audio = audio * (0.99 / peak)

    sf.write(
        str(output_file),
        audio,
        SAMPLE_RATE
    )


def main():

    torch.set_num_threads(4)

    print("=" * 50)
    print("VAANI AI - OPTIMIZED 3CH CODEC")
    print("=" * 50)

    source_folder = (
        PROJECT / "dataset/test/hindi"
    )

    files = sorted(
        source_folder.glob("*.wav")
    )

    if len(files) < 11:
        raise FileNotFoundError(
            "Not enough Hindi test files"
        )

    input_file = files[10]

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    compressed_file = OUTPUT / "sample_3ch.vai"
    reconstructed_file = OUTPUT / "reconstructed_3ch.wav"
    original_file = OUTPUT / "original.wav"

    model = load_model()

    print("\nInput:", input_file.name)

    original_audio, _ = librosa.load(
        str(input_file),
        sr=SAMPLE_RATE,
        mono=True
    )

    sf.write(
        str(original_file),
        original_audio,
        SAMPLE_RATE
    )

    print("\nEncoding audio...")

    samples, packets = encode_wav(
        model,
        input_file,
        compressed_file
    )

    print("Encoded packets:", packets)

    print("\nDecoding VAI file...")

    decode_vai(
        model,
        compressed_file,
        reconstructed_file
    )

    file_size = compressed_file.stat().st_size

    duration = samples / SAMPLE_RATE

    bitrate = (
        file_size * 8
    ) / duration / 1000

    print("\n" + "=" * 50)
    print("FINAL COMPRESSION RESULTS")
    print("=" * 50)

    print("Duration:", round(duration, 3), "seconds")
    print("Packets:", packets)
    print("Compressed file size:", file_size, "bytes")
    print("Actual bitrate:", round(bitrate, 3), "kbps")

    if bitrate <= 8.0:
        print("8 kbps limit: PASSED")
    else:
        print("8 kbps limit: FAILED")

    print("\nCompressed file:", compressed_file)
    print("Reconstructed audio:", reconstructed_file)

    print("\nTest completed!")


if __name__ == "__main__":
    main()

