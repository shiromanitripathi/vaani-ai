# Vaani AI
### Neural Speech Compression for Hindi and Indian English

Vaani AI is a deep-learning-based speech compression application developed as a B.Tech Computer Science project.

It uses neural autoencoders to compress speech into a compact `.vai` file and reconstructs playable speech using a neural vocoder.

The application supports four compression budgets: **2, 4, 8, and 16 kbps**.

## 1. Project Overview

Traditional audio compression methods aim to reduce file size while retaining useful audio information. Vaani AI explores a neural-network-based alternative specifically for speech.

The system converts audio into a Mel spectrogram, compresses it using a convolutional autoencoder, applies latent quantization, and stores the compressed representation in a custom binary format.

During decompression, the latent representation is reconstructed into a Mel spectrogram and converted back to audio using HiFi-GAN.

### Objectives

- Develop a neural speech compression system.
- Support Hindi and Indian English speech.
- Provide multiple bitrate options.
- Implement a custom `.vai` compressed file format.
- Enable independent compression and decompression.
- Provide a web interface for recording, uploading, playing, and downloading audio.
- Measure actual bitrate, compression ratio, and reconstruction error.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch |
| Audio processing | librosa, NumPy, SoundFile |
| Neural vocoder | SpeechBrain HiFi-GAN |
| Backend | FastAPI |
| Frontend | React, Vite, CSS |
| Data exchange | REST API |
| Hosting | Vercel (website), Hugging Face Spaces (Python backend) |
| Compressed format | Custom `.vai` binary format |

## 3. System Architecture

**Compression:**

Audio input → 16 kHz mono preprocessing → Mel spectrogram → neural encoder → latent quantization → binary packing → `.vai` file

**Decompression:**

`.vai` file → binary unpacking → latent dequantization → neural decoder → reconstructed Mel spectrogram → HiFi-GAN → reconstructed WAV

### Main Components

**Audio preprocessing:** Converts incoming speech to 16 kHz mono and extracts 80-band Mel spectrogram features.

**Neural encoder:** A convolutional neural network that learns a compressed latent representation of speech features.

**Quantization:** Converts continuous latent values into discrete levels suitable for compact binary storage.

**Binary codec:** Packs quantized values into a `.vai` file along with metadata and validation information.

**Neural decoder:** Reconstructs an approximation of the original Mel representation.

**HiFi-GAN vocoder:** Converts the reconstructed Mel representation into an audible waveform.

**FastAPI backend:** Coordinates compression, decompression, model loading, file handling, and statistics.

**React frontend:** Provides an interface for choosing a bitrate, recording audio, uploading files, listening to reconstructed speech, and downloading results.

## 4. Compression Modes

| Mode | Target bitrate | Implementation |
|---|---|---|
| Ultra Low | 2 kbps | Two-channel, 3-bit quantization, reduced window overlap |
| Low | 4 kbps | Two-channel, 3-bit quantization |
| Standard | 8 kbps | Two- or three-channel, 4-bit quantization |
| High Quality | 16 kbps | Six-channel, 4-bit quantization |

The Standard mode attempts the three-channel model first and can use the smaller two-channel model to stay within its bitrate budget.

The Ultra Low mode reuses the trained Low mode model with a different packet schedule.

The selected bitrate represents a maximum permitted file bitrate, not a guaranteed constant output rate.

## 5. Custom VAI Format

Vaani AI uses a custom binary format with the `.vai` extension.

The file contains a 32-byte header followed by compressed neural latent packets.

The header stores:

- Codec format identifier
- Original audio sample count
- Packet count
- Checkpoint fingerprint
- CRC32 payload checksum

The format identifier allows the application to select the appropriate decompression algorithm automatically.

The checkpoint fingerprint helps prevent decoding a file with an incompatible neural model.

## 6. Project Structure

Runtime files (backend):

| File | Purpose |
|---|---|
| `backend/main.py` | FastAPI application |
| `backend/audio.py` | Audio to Mel processing and the shared HiFi-GAN loader |
| `backend/codec_2kbps.py` | Ultra Low mode (2 kbps, 2-channel 3-bit model, no window overlap) |
| `backend/codec_4kbps.py` | Low mode (4 kbps, same model, windows overlap by half) |
| `backend/codec_8kbps.py` | Standard mode, 3-channel 4-bit model (tried first) |
| `backend/codec_8kbps_fallback.py` | Standard mode, 2-channel 4-bit model (used if the file would exceed 8 kbps) |
| `backend/codec_16kbps.py` | High Quality mode (6-channel 4-bit model) |
| `backend/codec_2kbps_legacy.py` | Reads older 1-channel 2 kbps files only |
| `backend/model_low_rate.py`, `model_3ch.py`, `model_2ch.py`, `model_high_rate.py`, `model_ultra_low.py` | Neural network architectures |
| `backend/test_final.py` | Automated integration test (needs the backend running) |
| `frontend/src.jsx`, `frontend/style.css` | React application |
| `vercel.json` | Vercel configuration: builds the website and forwards `/api` and `/files` to the Hugging Face backend |
| `hf-space-gradio/` | Ready-to-upload copy of the backend for Hugging Face Spaces (`app.py`, `requirements.txt`, `packages.txt`, models) |

Training files (backend):

| File | Trains | Saved to |
|---|---|---|
| `backend/dataset_loader.py` | Loads 1-second pieces and converts them to Mel spectrograms | - |
| `backend/train_2ch.py` | 2-channel 4-bit model (8 kbps fallback) | `checkpoints/model_2ch_full` |
| `backend/train_low_rate.py` | Fine-tunes that model to 3-bit (2 and 4 kbps modes) | `checkpoints/low_rate_full` |
| `backend/train_3ch.py` | 3-channel 4-bit model (8 kbps) | `checkpoints/model_3ch_full` |
| `backend/train_high_rate.py` | 6-channel 4-bit model (16 kbps) | `checkpoints/high_rate_full` |

Example: `python train_3ch.py --epochs 10 --output checkpoints/my_run` (add `--limit 512 --epochs 2` for a quick test).
Training is unsupervised: the Mel spectrogram is both the input and the target, so no labels are needed.

Model checkpoints, the pretrained vocoder and the audio dataset are also kept in the project folders (`backend/checkpoints`, `backend/pretrained_models`, `dataset`).

## 7. Installation

### Prerequisites

- Python compatible with the project's installed dependencies
- Node.js and npm
- Required trained neural model checkpoints
- SpeechBrain HiFi-GAN pretrained model files, or access to download them
- Sufficient storage for model weights and audio data

### Backend setup

Open a terminal inside the `backend` directory.

Create and activate a Python virtual environment.

Install the packages listed in `requirements.txt`.

Start the backend using:

`python main.py`

The backend runs at:

`http://127.0.0.1:8000`

API documentation is available at:

`http://127.0.0.1:8000/docs`

### Frontend setup

Open another terminal inside the `frontend` directory.

Install the frontend dependencies:

`npm install`

Start the application:

`npm run dev`

Open the local URL displayed by Vite, normally:

`http://localhost:5173`

**Note:** The documented dependencies reflect the development environment. Installation from scratch on a separate computer has not yet been independently verified.

### Online deployment (Vercel + Hugging Face)

The project can also run online. The website and the Python backend are hosted separately:

| Part | Host | Notes |
|---|---|---|
| Website (`frontend`) | Vercel | Configured by `vercel.json` at the repository root |
| Backend (FastAPI) | Hugging Face Spaces | Uses the files in `hf-space-gradio/` |

The backend is too large for a Vercel function (PyTorch, SpeechBrain and librosa total more than 1 GB, over Vercel's 500 MB Python limit), so Vercel only builds the website. Its `vercel.json` forwards every `/api/...` and `/files/...` request to the Hugging Face Space. The frontend needs no code change because it already calls relative `/api/...` paths.

**Backend on Hugging Face**

1. Create a Space with the **Gradio** SDK (Blank template) and **CPU basic** hardware.
2. Upload everything inside `hf-space-gradio/`, including the `checkpoints` folder.
3. Wait until the Space shows **Running**. The first start is slow because it installs PyTorch and downloads the HiFi-GAN vocoder.
4. Check `https://<username>-<space-name>.hf.space/api/health`.

**Website on Vercel**

1. In `vercel.json`, make sure the two `destination` addresses match your Space address.
2. Push the repository to GitHub and import it in Vercel.

Notes:

- Free Spaces go to sleep after a period without visitors. The first request after that takes a minute or two.
- Compressed and reconstructed files are kept in temporary storage on the server, so download them soon after processing.
- Set the environment variable `VAANI_OUTPUT` to change where the server writes its files.

## 8. Using the Application

1. Start the Python backend and React frontend.
2. Upload a supported audio recording or use the microphone.
3. Select one of the available bitrate modes.
4. Click **Compress and reconstruct**.
5. Listen to the reconstructed audio.
6. Compare it with the original recording.
7. Review the compression statistics.
8. Download the compressed `.vai` file or reconstructed WAV.

To decompress an existing file, upload the `.vai` file and select **Decode VAI file**.

The backend automatically identifies the correct decoder from the file header.

## 9. Experimental Results

The following results were obtained using the same 9.96-second Hindi test recording.

| Target | Measured bitrate | Compression ratio |
|---|---|---|
| 2 kbps | 1.953 kbps | 131.07× |
| 4 kbps | 3.881 kbps | 65.97× |
| 8 kbps | 7.737 kbps | 33.09× |
| 16 kbps | 15.447 kbps | 16.57× |

All four configurations passed the final automated regression test.

### Verified Operations

- Successful neural compression
- Successful compressed-file download
- Independent `.vai` decompression
- Valid reconstructed WAV output
- Correct sample rate
- Preserved recording duration
- Compliance with selected bitrate limits for the tested recording

The frontend also passed eight functional integration checks, including microphone recording, bitrate selection, playback, downloads, and result display.

## 10. Speech Quality

Listening tests showed that reconstructed speech generally retained useful intelligibility, although audio quality varied between modes.

At 2 kbps, Hindi speech was understandable in the tested example. Indian English remained partly understandable, but grainy artifacts made some words difficult to recognize.

The 4 kbps mode produced understandable speech with noticeable distortion.

The 8 and 16 kbps modes produced clearer speech, although robotic characteristics remained audible.

Higher bitrate did not consistently produce a substantial improvement in perceived naturalness in the available listening tests.

These observations are subjective and are not equivalent to formal intelligibility or perceptual-quality scores.

## 11. Limitations

- Speech reconstruction can introduce robotic, metallic, and grainy artifacts.
- The 2 kbps mode can make some spoken words difficult to understand.
- Fixed-size latent packets cause bitrate overhead that depends on recording duration.
- Some recordings are rejected when their actual compressed bitrate exceeds the selected budget.
- Input processing currently supports recordings between 1 and 30 seconds.
- The present implementation focuses on speech rather than general-purpose music compression.
- Model checkpoints and the pretrained neural vocoder are required for reconstruction.
- On the free hosted version, the first request after a period of inactivity is slow while the backend wakes up.
- Quality has not been established using large-scale formal listening evaluations.

## 12. Testing

Start the FastAPI backend, then execute:

`python test_final.py`

The integration test verifies each of the four compression modes, downloads its compressed `.vai` file, independently decompresses it, and validates the reconstructed WAV.

Successful output includes:

`Passed: 4/4`

This test confirms the functional pipeline for the selected reference recording. It does not guarantee equal quality or bitrate compliance across every possible audio input.

## 13. Future Improvements

Potential areas for further research include:

- Improving speech naturalness through better spectral reconstruction.
- Reducing quantization artifacts.
- Developing adaptive packet sizing for low-bitrate audio.
- Improving continuity between reconstructed Mel windows.
- Evaluating intelligibility using objective and subjective speech-quality methods.
- Supporting longer recordings and streaming compression.
- Optimizing CPU inference time.
- Expanding evaluation across speakers, accents, and recording conditions.

## 14. Conclusion

Vaani AI demonstrates an end-to-end neural speech compression system using convolutional autoencoders, latent quantization, a custom compressed file format, and neural waveform reconstruction.

The implemented application supports four selectable compression budgets and provides a complete web-based workflow for recording, compression, playback, file download, and independent decompression.

The final regression test successfully verified all four modes on the reference recording. The system demonstrates practical neural speech compression while highlighting the trade-off between file size, intelligibility, and reconstructed audio naturalness.

---

**Project:** Vaani AI  
**Domain:** Deep Learning, Audio Processing, Neural Compression  
**Project Type:** B.Tech Computer Science