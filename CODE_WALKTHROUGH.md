# Code walkthrough

## New V3 path

| File | Main functions and data flow |
|---|---|
| backend/model_v3.py | `encode(mel)` maps B×1×80×63 to B×1×20×16; `quantize` simulates int8; `decode` restores input dimensions; `forward` combines them. |
| backend/train_v3.py | `main` creates seeded train/validation loaders, explicitly trains with MSE and Adam, records CSV losses, and saves best weights in a new experiment directory. |
| backend/codec_v3.py | `load_model(path)` loads weights and fingerprint; `encode(audio, model)` returns bytes; `decode_mel(raw, model)` validates bytes and overlaps decoded windows; `decode(raw, model, vocoder)` returns a waveform. |
| backend/main_v3.py | `models()` caches CNN and vocoder; `read_audio` validates and resamples; `process` handles encoding/decoding under a lock; `save_result` writes downloads and calculates statistics. Endpoint functions expose this through FastAPI. |
| backend/evaluate_v3.py | Selects held-out recordings deterministically, compares V3 with full-latent V2, writes listening WAVs and measured metrics. No test-set optimization occurs here. |
| backend/test_v3.py | Tests dimensions, gradients, file-size budgets, invalid input, corruption, and wrong checkpoints without needing the vocoder. |
| backend/test_api_v3.py | Uses a real configured model/vocoder for upload, download, standalone decoding, and error-path integration checks. The synthetic tone tests plumbing, not speech quality. |
| frontend/src.jsx | `wavFile` packs PCM WAV; `App` manages uploads, microphone capture, waveform display, API requests, audio players, statistics, and downloads. |
| frontend/vite.config.js | Proxies `/api` and `/files` to the loopback backend during development. |

## Existing Python files preserved

`audio_v2.py` defines the shared V2/V3 STFT, Mel filtering, and reversible
normalization. `dataset_loader_v2.py` enumerates one-second segments in the
existing language/split folders and returns normalized Mel tensors.

`model_v2.py` is the older eight-channel CNN baseline. `train_v2.py` trains it
using a conventional reconstruction loop. `codec_v2.py` contains the known
post-training spatial-pooling codec and remains for reproducing historical
experiments; it is not the new frontend's backend.

`audio.py`, `dataset_loader.py`, `model.py`, and `train.py` form the original V1
feature/training path. `codec.py` and `full_codec.py` implement V1 compression;
`reconstruct_audio.py` handles the original waveform reconstruction experiments.
`main.py` remains the original V1 API. Start `main_v3.py` for the new interface.

`baseline.py` and `evaluate.py` are historical baseline/evaluation scripts.
`split_dataset.py` creates the old dataset split. `download_hindi.py`,
`download_english.py`, `verify_hindi.py`, and `verify_english.py` concern corpus
acquisition/verification; there is no need to rerun downloads for V3 training.

Existing `test_audio.py`, `test_dataset.py`, `test_dataset_v2.py`,
`test_baseline.py`, `test_codec.py`, `check_setup.py`, and `diagnose_codec.py`
are standalone diagnostics. The V2/HiFi-GAN listening experiments are in
`test_hifigan.py`, `test_v2_compatibility.py`, `test_v2_audio.py`,
`test_v2_continuous.py`, and `test_v2_bottleneck.py`. Earlier phase/reconstruction
experiments are in `test_phase_loss.py`, `test_mel_quality.py`, and
`test_griffinlim_improved.py`. Many historical scripts execute fixed-path
experiments, so they are not a general automated regression suite.

## Trace one request

1. React sends a multipart audio file and bitrate 8.
2. FastAPI checks the file and normalizes its samples.
3. The codec makes continuous Mel features and overlapping 63-frame windows.
4. The CNN creates bounded latent values, which are rounded and written as bytes.
5. The decoder parses only those bytes and checks the checkpoint fingerprint.
6. CNN-decoded windows are blended into one Mel spectrogram.
7. HiFi-GAN generates the waveform; the API saves files and returns their URLs.
8. React displays actual sizes and audio controls. A new decode request can use
   the saved `.vai` without the original audio.
