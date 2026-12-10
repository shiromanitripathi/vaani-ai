
"""
VAANI AI - REAL FILE COMPRESSION TEST

WAV -> Mel -> 2-channel model -> packed bytes -> .vai
.vai -> unpack -> 2-channel model -> Mel -> HiFi-GAN -> WAV

The format uses:
- A 32-byte header
- 320 bytes per encoded Mel window
- Checkpoint identification
- CRC32 data integrity checking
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
from model_2ch import SpeechAutoencoder2Ch


PROJECT = Path("E:/VAANI-AI")

CHECKPOINT = (
    Path(__file__).resolve().parent / "checkpoints/model_2ch_full/model.pth"
)

OUTPUT = PROJECT / "outputs/codec_2ch_test"

WINDOW = 63
STEP = 31
MEL_HOP = 256
PACKET_BYTES = 320

MAGIC = b"VAI4"
HEADER_FORMAT = "<4sII16sI"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)


def load_model():
    model = SpeechAutoencoder2Ch()

    weights = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(weights)
    model.eval()

    return model


def checkpoint_id():
    data = CHECKPOINT.read_bytes()
    return hashlib.sha256(data).digest()[:16]


def pack_latent(latent):
    values = (
        latent.detach().cpu() * 7
    ).round().clamp(-7, 7)

    values = (
        values.to(torch.int8)
        .numpy()
        .flatten()
        .astype(np.int16)
    )

    unsigned = values & 15

    first = unsigned[0::2]
    second = unsigned[1::2]

    packed = (
        (first << 4) | second
    ).astype(np.uint8)

    return packed.tobytes()


def unpack_latent(data):
    if len(data) != PACKET_BYTES:
        raise ValueError("Incorrect packet length")

    packed = np.frombuffer(
        data, dtype=np.uint8
    )

    values = np.empty(
        PACKET_BYTES * 2,
        dtype=np.int16
    )

    values[0::2] = packed >> 4
    values[1::2] = packed & 15

    values[values >= 8] -= 16

    return torch.from_numpy(
        values.astype(np.float32) / 7.0
    ).reshape(1, 2, 20, 16)


def encode_wav(model, input_file, output_file):
    audio, _ = librosa.load(
        str(input_file),
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("Input audio is empty")

    mel = audio_to_vocoder_mel(audio)
    normalized = normalize_mel(mel)

    total_frames = normalized.shape[1]

    packets = []

    with torch.no_grad():
        for start in range(0, total_frames, STEP):
            window = normalized[:, start:start + WINDOW]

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

            assert len(packet) == PACKET_BYTES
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
        parents=True, exist_ok=True
    )

    output_file.write_bytes(header + payload)

    return len(audio), len(packets)


def decode_vai(model, input_file, output_file):
    data = input_file.read_bytes()

    if len(data) < HEADER_SIZE:
        raise ValueError("Incomplete VAI header")

    header = data[:HEADER_SIZE]
    payload = data[HEADER_SIZE:]

    magic, sample_count, packet_count, model_id, crc = (
        struct.unpack(HEADER_FORMAT, header)
    )

    if magic != MAGIC:
        raise ValueError("Not a 2-channel VAI file")

    if model_id != checkpoint_id():
        raise ValueError("Wrong 2-channel model checkpoint")

    if sample_count == 0 or packet_count == 0:
        raise ValueError("Invalid audio metadata")

    expected_packets = (
        (sample_count // MEL_HOP + STEP) // STEP
    )

    if packet_count != expected_packets:
        raise ValueError("Invalid packet count")

    if len(payload) != packet_count * PACKET_BYTES:
        raise ValueError("Incomplete compressed data")

    if zlib.crc32(payload) != crc:
        raise ValueError("Compressed data checksum failed")

    frames = (packet_count - 1) * STEP + WINDOW

    reconstructed = torch.zeros(80, frames)
    weight_sum = torch.zeros(frames)

    weights = (
        0.1 + 0.9 * torch.hann_window(
            WINDOW, periodic=False
        )
    )

    with torch.no_grad():
        for index in range(packet_count):
            start_byte = index * PACKET_BYTES
            end_byte = start_byte + PACKET_BYTES

            packet = payload[start_byte:end_byte]

            latent = unpack_latent(packet)
            mel_window = model.decode(latent)[0, 0]

            start_frame = index * STEP

            reconstructed[
                :, start_frame:start_frame + WINDOW
            ] += mel_window * weights.unsqueeze(0)

            weight_sum[
                start_frame:start_frame + WINDOW
            ] += weights

    reconstructed /= weight_sum.unsqueeze(0)

    original_frames = sample_count // MEL_HOP + 1

    reconstructed = reconstructed[:, :original_frames]
    reconstructed = denormalize_mel(reconstructed)

    vocoder = get_vocoder()   # loaded once, shared by all codecs

    with torch.no_grad():
        audio = vocoder.decode_batch(
            reconstructed.unsqueeze(0)
        )

    audio = audio.squeeze().cpu().numpy()

    audio = librosa.util.fix_length(
        audio, size=sample_count
    )

    if not np.isfinite(audio).all():
        raise ValueError("Invalid reconstructed waveform")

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
    print("VAANI AI - REAL CODEC TEST")
    print("=" * 50)

    source_folder = PROJECT / "dataset/test/hindi"
    files = sorted(source_folder.glob("*.wav"))

    if len(files) < 11:
        raise FileNotFoundError(
            "Expected at least 11 Hindi test recordings"
        )

    input_file = files[10]

    OUTPUT.mkdir(parents=True, exist_ok=True)

    compressed_file = OUTPUT / "sample.vai"
    reconstructed_file = OUTPUT / "reconstructed.wav"
    original_file = OUTPUT / "original.wav"

    model = load_model()

    print("\nEncoding:", input_file.name)

    audio, _ = librosa.load(
        str(input_file),
        sr=SAMPLE_RATE,
        mono=True
    )

    sf.write(str(original_file), audio, SAMPLE_RATE)

    sample_count, packet_count = encode_wav(
        model, input_file, compressed_file
    )

    print("Audio duration:", round(sample_count / SAMPLE_RATE, 2))
    print("Encoded packets:", packet_count)
    print("VAI file size:", compressed_file.stat().st_size)

    print("\nDecoding compressed VAI file...")

    decode_vai(
        model,
        compressed_file,
        reconstructed_file
    )

    file_size = compressed_file.stat().st_size
    duration = sample_count / SAMPLE_RATE

    bitrate = (file_size * 8) / duration / 1000

    print("\nActual bitrate:", round(bitrate, 3), "kbps")
    print("Decoded WAV:", reconstructed_file)
    print("\n2-channel real codec test completed!")


if __name__ == "__main__":
    main()

