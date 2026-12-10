
"""
VAANI AI - MAIN BACKEND

FastAPI application supporting four compression budgets:
2, 4, 8 and 16 kbps.

Features:
- Upload WAV and other supported audio files
- Compress speech into .vai files
- Reconstruct speech using HiFi-GAN
- Automatically identify compressed file formats
- Measure actual bitrate and compression ratio
- Serve reconstructed audio and downloads
"""

import io
import os
import shutil
import threading

from functools import lru_cache
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import librosa
import numpy as np
import soundfile as sf
import torch

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from audio import audio_to_vocoder_mel

# Our trained neural codecs
import codec_8kbps_fallback as codec
import codec_8kbps as codec_hq
import codec_4kbps as codec_low_rate
import codec_2kbps as codec_ultra_low_alt
import codec_16kbps as codec_high_rate

# Support reading existing one-channel files,
# even though that model isn't our chosen 2 kbps mode.
import codec_2kbps_legacy as codec_ultra_low


# -----------------------------------
# Application configuration
# -----------------------------------

BASE = Path(
    os.environ.get(
        "VAANI_PROJECT",
        Path(__file__).resolve().parent.parent
    )
)

# On Vercel the code folder is read-only; only /tmp can be written.
DEFAULT_OUTPUT = (
    Path("/tmp/vaani-outputs/api")
    if os.environ.get("VERCEL")
    else BASE / "outputs/api"
)

OUTPUT = Path(
    os.environ.get(
        "VAANI_OUTPUT",
        DEFAULT_OUTPUT
    )
)

OUTPUT.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 16000
MAX_BYTES = 20 * 1024 * 1024
MAX_DURATION = 30

SUPPORTED_BITRATES = [2, 4, 8, 16]

# Only one CPU-heavy request at a time.
LOCK = threading.Lock()


app = FastAPI(
    title="Vaani AI",
    description="Neural speech compression for Hindi and Indian English",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)

app.mount(
    "/files",
    StaticFiles(directory=OUTPUT),
    name="files"
)


# -----------------------------------
# Checkpoint availability
# -----------------------------------

def checkpoint_available(module):
    """Check whether a codec's model exists."""
    return module.CHECKPOINT.is_file()


def available_bitrates():
    """Return only modes with their required models."""

    rates = []

    if checkpoint_available(codec_ultra_low_alt):
        rates.append(2)

    if checkpoint_available(codec_low_rate):
        rates.append(4)

    if (
        checkpoint_available(codec_hq)
        or checkpoint_available(codec)
    ):
        rates.append(8)

    if checkpoint_available(codec_high_rate):
        rates.append(16)

    return rates


# -----------------------------------
# Load models once
# -----------------------------------

@lru_cache(maxsize=None)
def get_model(name):
    """
    Load a model when first needed.

    Models stay in memory for later requests.
    """

    torch.set_num_threads(4)

    modules = {
        "ultra": codec_ultra_low_alt,
        "low": codec_low_rate,
        "standard": codec,
        "standard_hq": codec_hq,
        "high": codec_high_rate,
        "legacy_ultra": codec_ultra_low
    }

    if name not in modules:
        raise ValueError("Unknown neural codec")

    module = modules[name]

    if not checkpoint_available(module):
        raise FileNotFoundError(
            f"Required checkpoint missing: {module.CHECKPOINT}"
        )

    return module.load_model()


# -----------------------------------
# Health endpoint
# -----------------------------------

# -----------------------------------
# Analytics for the dashboard tabs
# (reads training histories and counts dataset files)
# -----------------------------------

# Which checkpoint folder belongs to which mode
MODEL_FOLDERS = [
    ("model_2ch_full", "8 kbps fallback (2 ch, 4-bit)"),
    ("low_rate_full", "2 / 4 kbps (2 ch, 3-bit)"),
    ("model_3ch_full", "8 kbps (3 ch, 4-bit)"),
    ("high_rate_full", "16 kbps (6 ch, 4-bit)"),
]


# -----------------------------------
# Measured test-set results
# Copied from a real evaluation run (24 Nov 2026) on the held-out test split.
# 3761 one-second test windows; the "predict the average spectrogram"
# baseline has MSE 0.23451. R2 = 1 - MSE / 0.23451.
# -----------------------------------

EVALUATION = {
    "source": "evaluate.py run, 24 Nov 2026, test split (46 empty wav files skipped)",
    "test_windows": 3761,
    "mean_baseline_mse": 0.23451,
    "raw_kbps": 256.0,
    "window_level": [
        {"folder": "low_rate_full",  "label": "2 / 4 kbps model", "channels": 2, "bits": 3, "values": 640,  "bytes": 240, "ae_mse": 0.00815, "ae_r2": 96.5, "pca_mse": 0.02555, "pca_r2": 89.1},
        {"folder": "model_2ch_full",        "label": "8 kbps fallback",  "channels": 2, "bits": 4, "values": 640,  "bytes": 320, "ae_mse": 0.00659, "ae_r2": 97.2, "pca_mse": 0.00930, "pca_r2": 96.0},
        {"folder": "model_3ch_full",    "label": "8 kbps model",     "channels": 3, "bits": 4, "values": 960,  "bytes": 480, "ae_mse": 0.00480, "ae_r2": 98.0, "pca_mse": 0.00803, "pca_r2": 96.6},
        {"folder": "high_rate_full", "label": "16 kbps model",    "channels": 6, "bits": 4, "values": 1920, "bytes": 960, "ae_mse": 0.00365, "ae_r2": 98.4, "pca_mse": 0.00624, "pca_r2": 97.3},
    ],
    "file_level": [
        {"language": "hindi",   "budget": 2,  "real_kbps": 1.934,  "mse": 0.00881, "files": 2},
        {"language": "hindi",   "budget": 4,  "real_kbps": 3.816,  "mse": 0.00685, "files": 5},
        {"language": "hindi",   "budget": 8,  "real_kbps": 7.619,  "mse": 0.00375, "files": 5},
        {"language": "hindi",   "budget": 16, "real_kbps": 15.223, "mse": 0.00284, "files": 5},
        {"language": "english", "budget": 2,  "real_kbps": 1.946,  "mse": 0.01189, "files": 2},
        {"language": "english", "budget": 4,  "real_kbps": 3.655,  "mse": 0.00911, "files": 5},
        {"language": "english", "budget": 8,  "real_kbps": 7.278,  "mse": 0.00529, "files": 5},
        {"language": "english", "budget": 16, "real_kbps": 14.525, "mse": 0.00403, "files": 5},
    ],
    "notes": [
        "Window-level numbers use the same number of values and bits for the autoencoder and for PCA, so the comparison is fair.",
        "File-level numbers come from real .vai files made and decoded through the whole pipeline (average over test recordings).",
        "6 file/mode combinations came out slightly over their nominal budget; the budget is a target, not a hard cap.",
        "MSE is measured on the log-mel spectrogram. It is not a listening test.",
    ],
}


@app.get("/api/analytics")
def analytics():

    project = BASE   # BASE is the project folder (E:\VAANI-AI)
    models = []

    for folder, label in MODEL_FOLDERS:
        history_file = Path(__file__).resolve().parent / "checkpoints" / folder / "history.csv"
        epochs, train, val = [], [], []

        if history_file.exists():
            lines = history_file.read_text().strip().splitlines()[1:]
            for line in lines:
                e, t, v = line.split(",")
                epochs.append(int(e))
                train.append(float(t))
                val.append(float(v))

        models.append({
            "folder": folder,
            "label": label,
            "epochs": epochs,
            "train_mse": train,
            "validation_mse": val,
        })

    # Count audio files in dataset/<split>/<language>
    dataset = {}

    for split in ["train", "validation", "test"]:
        dataset[split] = {}

        for language in ["hindi", "english"]:
            folder = project / "dataset" / split / language
            files = list(folder.glob("*.wav")) if folder.exists() else []
            megabytes = sum(f.stat().st_size for f in files) / 1e6
            # 16 kHz, 16-bit mono = 32000 bytes per second
            hours = megabytes * 1e6 / 32000 / 3600

            dataset[split][language] = {
                "files": len(files),
                "megabytes": round(megabytes, 1),
                "hours": round(hours, 2),
            }

    return {"models": models, "dataset": dataset, "evaluation": EVALUATION}


@app.get("/api/health")
def health():

    rates = available_bitrates()

    return {
        "status": "ready" if rates else "unavailable",
        "checkpoint_present": bool(rates),
        "bitrates": rates,
        "modes": {
            "2": "Ultra Low",
            "4": "Low",
            "8": "Standard",
            "16": "High Quality"
        },
        "notice": (
            "Choose a compression budget from 2 to 16 kbps. "
            "Actual bitrate depends on the recording duration. "
            "Lower bitrates may produce audible distortion."
        )
    }


# -----------------------------------
# Request size protection
# -----------------------------------

@app.middleware("http")
async def limit_request(request, call_next):

    if request.method == "POST":

        try:
            size = int(
                request.headers.get(
                    "content-length",
                    "-1"
                )
            )
        except ValueError:
            size = -1

        if not 0 <= size <= MAX_BYTES:
            return JSONResponse(
                {
                    "detail":
                    "Upload requires a Content-Length "
                    "of at most 20 MB."
                },
                status_code=413
            )

    return await call_next(request)


# -----------------------------------
# File upload
# -----------------------------------

def read_upload(file):

    try:
        raw = file.file.read(MAX_BYTES + 1)
    finally:
        file.file.close()

    if not raw:
        raise ValueError("Uploaded file is empty")

    if len(raw) > MAX_BYTES:
        raise ValueError("Uploaded file exceeds 20 MB")

    return raw


def read_audio(raw):
    """Convert uploaded audio to 16 kHz mono."""

    with sf.SoundFile(io.BytesIO(raw)) as source:

        sample_rate = source.samplerate

        duration = source.frames / sample_rate

        if not 1 <= duration <= MAX_DURATION:
            raise ValueError(
                "Audio must be between 1 and 30 seconds"
            )

        if source.channels > 2 or sample_rate > 192000:
            raise ValueError(
                "Use mono or stereo audio at up to 192 kHz"
            )

        audio = source.read(
            dtype="float32",
            always_2d=True
        ).mean(axis=1)

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains invalid samples")

    audio = librosa.resample(
        audio,
        orig_sr=sample_rate,
        target_sr=SAMPLE_RATE
    )

    return audio


# -----------------------------------
# Bitrate calculation
# -----------------------------------

def calculate_bitrate(path, samples):

    duration = samples / SAMPLE_RATE

    return (
        path.stat().st_size * 8
        / (duration * 1000)
    )


def verify_bitrate(path, samples, limit):

    bitrate = calculate_bitrate(path, samples)

    if bitrate > limit:
        raise ValueError(
            f"This recording requires {bitrate:.3f} kbps, "
            f"which exceeds the selected {limit} kbps budget."
        )

    return bitrate


# -----------------------------------
# Neural compression
# -----------------------------------

def compress_audio(
    input_file,
    compressed_file,
    target_bitrate
):
    """
    Select the correct codec for the requested budget.

    Returns encoding statistics.
    """

    if target_bitrate == 2:

        module = codec_ultra_low_alt
        model = get_model("ultra")

        samples, packets = module.encode_wav(
            model,
            input_file,
            compressed_file
        )

        name = "Ultra Low"

    elif target_bitrate == 4:

        module = codec_low_rate
        model = get_model("low")

        samples, packets = module.encode_wav(
            model,
            input_file,
            compressed_file
        )

        name = "Low"

    elif target_bitrate == 8:

        # Try the richer three-channel model first.
        # Fall back to the two-channel model when needed.

        candidates = [
            ("standard_hq", codec_hq),
            ("standard", codec)
        ]

        selected = None

        for model_name, module in candidates:

            if not checkpoint_available(module):
                continue

            model = get_model(model_name)

            samples, packets = module.encode_wav(
                model,
                input_file,
                compressed_file
            )

            bitrate = calculate_bitrate(
                compressed_file,
                samples
            )

            if bitrate <= 8:
                selected = (samples, packets)
                break

        if selected is None:
            raise ValueError(
                "Cannot compress this recording "
                "within the 8 kbps budget."
            )

        samples, packets = selected
        name = "Standard"

    elif target_bitrate == 16:

        module = codec_high_rate
        model = get_model("high")

        samples, packets = module.encode_wav(
            model,
            input_file,
            compressed_file
        )

        name = "High Quality"

    else:
        raise ValueError(
            "Select 2, 4, 8, or 16 kbps."
        )

    actual_bitrate = verify_bitrate(
        compressed_file,
        samples,
        target_bitrate
    )

    return {
        "codec": name,
        "samples": samples,
        "packets": packets,
        "bitrate": actual_bitrate
    }


# -----------------------------------
# Automatic VAI decompression
# -----------------------------------

def decompress_audio(
    compressed_file,
    reconstructed_file
):
    """
    Identify the codec using the first four file bytes.

    These internal identifiers allow older files
    to remain compatible.
    """

    with compressed_file.open("rb") as file:
        magic = file.read(4)

    formats = {
        b"VA2B": (
            "ultra",
            codec_ultra_low_alt,
            "Ultra Low"
        ),
        b"VA04": (
            "low",
            codec_low_rate,
            "Low"
        ),
        b"VA43": (
            "standard_hq",
            codec_hq,
            "Standard"
        ),
        b"VAI4": (
            "standard",
            codec,
            "Standard"
        ),
        b"VA16": (
            "high",
            codec_high_rate,
            "High Quality"
        ),
        b"VA02": (
            "legacy_ultra",
            codec_ultra_low,
            "Ultra Low"
        )
    }

    if magic not in formats:
        raise ValueError(
            "Unsupported VAI compressed file format"
        )

    model_name, module, display_name = formats[magic]

    model = get_model(model_name)

    module.decode_vai(
        model,
        compressed_file,
        reconstructed_file
    )

    return display_name


# -----------------------------------
# Result statistics
# -----------------------------------

def save_result(
    job,
    folder,
    original_audio,
    reconstructed,
    compressed_file,
    codec_name,
    seconds
):

    duration = len(reconstructed) / SAMPLE_RATE
    file_size = compressed_file.stat().st_size

    bitrate = (
        file_size * 8 / (duration * 1000)
    )

    result = {
        "job_id": job,
        "codec": codec_name,
        "actual_bitrate_kbps": bitrate,
        "compressed_size_bytes": file_size,
        "duration_seconds": duration,
        "processing_time_seconds": seconds,
        "quality_status": (
            "Reconstructed speech may contain "
            "robotic or grainy artifacts, especially "
            "at lower bitrates."
        ),
        "compressed_file_url": (
            f"/files/{job}/compressed.vai"
        ),
        "reconstructed_audio_url": (
            f"/files/{job}/reconstructed.wav"
        )
    }

    if original_audio is not None:

        result["original_audio_url"] = (
            f"/files/{job}/original.wav"
        )

        original_size = (
            folder / "original.wav"
        ).stat().st_size

        result["compression_ratio"] = (
            original_size / file_size
        )

        if len(original_audio) == len(reconstructed):

            result["waveform_mse"] = float(
                np.mean(
                    (
                        original_audio - reconstructed
                    ) ** 2
                )
            )

            original_mel = audio_to_vocoder_mel(
                original_audio
            )

            reconstructed_mel = audio_to_vocoder_mel(
                reconstructed
            )

            result["log_mel_mse"] = float(
                (
                    original_mel - reconstructed_mel
                ).square().mean()
            )

    return result


# -----------------------------------
# Main processing function
# -----------------------------------

def process(file, bitrate=None):

    if bitrate is not None:

        if bitrate not in SUPPORTED_BITRATES:
            file.file.close()

            raise HTTPException(
                400,
                "Supported bitrates: 2, 4, 8, 16 kbps."
            )

        if bitrate not in available_bitrates():
            file.file.close()

            raise HTTPException(
                503,
                f"The {bitrate} kbps model is unavailable."
            )

    if not LOCK.acquire(blocking=False):
        file.file.close()

        raise HTTPException(
            429,
            "Another recording is processing."
        )

    folder = None

    try:
        raw = read_upload(file)

        start = perf_counter()

        job = uuid4().hex

        folder = OUTPUT / job
        folder.mkdir()

        compressed_file = (
            folder / "compressed.vai"
        )

        reconstructed_file = (
            folder / "reconstructed.wav"
        )

        original_audio = None

        if bitrate is not None:

            # Compression request
            audio = read_audio(raw)

            original_file = folder / "original.wav"

            sf.write(
                str(original_file),
                audio,
                SAMPLE_RATE,
                subtype="PCM_16"
            )

            original_audio, _ = sf.read(
                str(original_file),
                dtype="float32"
            )

            compress_audio(
                original_file,
                compressed_file,
                bitrate
            )

        else:

            # Decompression request
            if len(raw) < 32:
                raise ValueError(
                    "Compressed file is too small"
                )

            supported_formats = (
                b"VA2B",
                b"VA04",
                b"VA43",
                b"VAI4",
                b"VA16",
                b"VA02"
            )

            if raw[:4] not in supported_formats:
                raise ValueError(
                    "Unsupported compressed file"
                )

            compressed_file.write_bytes(raw)

        codec_name = decompress_audio(
            compressed_file,
            reconstructed_file
        )

        reconstructed, sample_rate = sf.read(
            str(reconstructed_file),
            dtype="float32"
        )

        if sample_rate != SAMPLE_RATE:
            raise ValueError(
                "Incorrect reconstructed sample rate"
            )

        duration = len(reconstructed) / SAMPLE_RATE

        if not 1 <= duration <= MAX_DURATION:
            raise ValueError(
                "Decoded audio must be 1 to 30 seconds"
            )

        elapsed = perf_counter() - start

        return save_result(
            job,
            folder,
            original_audio,
            reconstructed,
            compressed_file,
            codec_name,
            elapsed
        )

    except FileNotFoundError as error:

        if folder is not None:
            shutil.rmtree(
                folder,
                ignore_errors=True
            )

        # Do not send the full file path to the browser.
        print("Model file missing:", error)

        raise HTTPException(
            503,
            "A required model file is missing on the server."
        ) from error

    except (
        ValueError,
        RuntimeError,
        OSError,
        sf.LibsndfileError
    ) as error:

        if folder is not None:
            shutil.rmtree(
                folder,
                ignore_errors=True
            )

        raise HTTPException(
            400,
            str(error)
        ) from error

    finally:
        LOCK.release()


# -----------------------------------
# API endpoints
# -----------------------------------

@app.post("/api/process")
def compress(
    file: UploadFile = File(...),
    bitrate: int = Form(8)
):
    return process(file, bitrate)


@app.post("/api/decode")
def decompress(
    file: UploadFile = File(...)
):
    return process(file)


# -----------------------------------
# Start server
# -----------------------------------

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
