# Vaani AI V3 — Complete Work and Change Report

**Snapshot date:** 23 November 2026, Asia/Calcutta.  
**Scope:** Work performed by this assistant in this chat, including additions, modifications, experiments, tests, deployment status, and unfinished work.  
**Project:** `E:\VAANI-AI`  
**Working area:** `C:\Users\hp\Documents\ChatGPT\unsupervised`

## 1. Current status at a glance

V3 now has a real learned neural bottleneck, a binary `.vai` codec, quantization-aware training, a FastAPI backend, a React/Vite interface, evaluation scripts, and explanatory documents. A working first version has been installed in the project folder. It can upload speech, encode a real VAI3 file, decode that file using the matching model, and return playable/downloadable WAV files and measured statistics.

**The speech-quality objective is not yet achieved.** You rated the first V3 model's speech **“Partly understandable.”** It must not be described as a fully successful intelligible speech codec. Lower validation error in the later models is promising but does not establish their listening quality.

| Area | Verified status |
|---|---|
| Original V1/V2 code, datasets, and trained weights | Preserved |
| First V3: one latent channel, 8-bit quantization | Trained for 10 epochs, installed, evaluated on four held-out recordings |
| Second V3: two latent channels, packed 4-bit quantization | Trained for 10 epochs; saved in the working area; not installed as the default model |
| Third V3: three latent channels, packed 4-bit quantization | Six completed epochs recorded out of ten configured; checkpoint saved; no Python training process running when checked |
| Real compressed files and standalone decoding | Implemented and tested |
| 8 kbps mode | An upper file-size budget, not an exact constant bitrate; experimental |
| 2, 4, and 16 kbps modes | Not trained or implemented in V3; disabled in the interface |
| Frontend and backend | First version installed; newer enhancements remain staged |
| Microphone recording | Implemented, but actual device capture was not verified because the browser permission request did not resolve |
| Human quality assessment | First model partly understandable; later models not rated |

## 2. Important distinction: installed versus staged work

There are two code locations. They are not identical.

### A. Installed project: `E:\VAANI-AI`

This contains the initial one-channel V3 implementation, its final trained checkpoint, evaluation recordings, React frontend, and four initial documentation files. Starting `backend/main_v3.py` here uses the installed one-channel model by default.

### B. Latest development copy: `C:\Users\hp\Documents\ChatGPT\unsupervised\staging`

This contains later changes: support for two/three-channel packed-int4 models, stronger incoming-request byte limits, sample-recording endpoints and buttons, an optional V2 quality-reference player, additional tests, and frontend validation fixes.

The newer checkpoints are under `C:\Users\hp\Documents\ChatGPT\unsupervised\experiments`. They have **not** been promoted into the installed project's default model directory. Merely having those experiment files does not mean the app at `E:\VAANI-AI` is using them.

The installed `PROJECT_EXPLANATION.md`, `CODE_WALKTHROUGH.md`, and `VERIFICATION.md` describe an earlier snapshot. This report is the authoritative consolidated progress record for the date above.

## 3. What existed before this work

The project already had:

- A V1 CNN Mel autoencoder and Griffin-Lim reconstruction path.
- V1 codec scripts and an API in `main.py` that imported `full_codec.py`.
- A trained V2 CNN, V2 audio preprocessing, dataset loader, and training history.
- A downloaded SpeechBrain HiFi-GAN vocoder.
- Hindi and Indian English recordings divided into training, validation, and test folders.
- V2 codec experiments that reduced a large latent using `adaptive_avg_pool2d`.
- Diagnostic recordings showing relatively good full-latent V2 reconstruction and severe degradation after aggressive pooling.

At the initial inspection, **`model_v3.py` did not exist**, and the `frontend` folder was empty. The old API was still connected to V1. The V2 baseline's best recorded validation normalized-Mel MSE was **0.001899839981791748**.

Those earlier models, dataset acquisition work, and historical V2 results were not created by me in this chat. I inspected and reused them.

## 4. Files added and modified

### New backend files

| File | What I added | Later changes in staging |
|---|---|---|
| `backend/model_v3.py` | Small CNN with a learned compact latent and training-time quantization | Configurable 1/2/3 latent channels; int8 or packed-int4 precision |
| `backend/train_v3.py` | Explicit PyTorch training/validation loop, seed, CSV history, best checkpoint | `--channels` argument and quantization configuration logging |
| `backend/codec_v3.py` | VAI3 header, encoder, packet serialization, validation, overlap-add decoder | Int4 packing/unpacking, model-shape inference, variable 320/480-byte packets |
| `backend/main_v3.py` | Local API, cached models, upload handling, encode/decode, downloads and metrics | Stream byte counting, local sample routes, optional full-latent V2 audio reference |
| `backend/evaluate_v3.py` | Held-out evaluation with real files and V2 comparisons | `--offset` to select a fresh diagnostic subset |
| `backend/test_v3.py` | Model/codec contract tests | Int4 serialization tests and exhaustive three-channel file-budget checks |
| `backend/test_api_v3.py` | Real model/vocoder API round-trip test | Upload-limit, sample-route, and V2-reference checks |

### New frontend files

| File | Responsibility |
|---|---|
| `frontend/package.json` | React/Vite dependencies and development/build commands |
| `frontend/package-lock.json` | Locked dependency versions |
| `frontend/index.html` | Browser entry document |
| `frontend/src.jsx` | Uploading, recording, waveform, API requests, playback, statistics and downloads |
| `frontend/style.css` | Responsive dark interface with purple/lavender accents |
| `frontend/vite.config.js` | Local proxy for `/api` and `/files` to port 8000 |

`node_modules` was installed and `dist` was built in the project frontend. These are generated dependency/build directories, not handwritten application source.

### Documentation and other artifacts

- `README.md`: setup, execution, API overview, architecture and limitations.
- `PROJECT_EXPLANATION.md`: college-level concepts and twenty viva questions.
- `CODE_WALKTHROUGH.md`: important files and how requests move through them.
- `VERIFICATION.md`: first installed experiment's tests, results and gaps.
- This complete progress report.
- `outputs/vaani-preview.jpg`: screenshot of the browser-verified first interface.
- `outputs/v3_evaluation`: first-model listening WAVs, compressed files and metrics.
- `backend/checkpoints/v3`: installed first-model checkpoint, configuration and history.

Additional working-area helpers are `audit_dataset.py`, `compare_validation.py`, `inspect_quantization.py`, and `deploy-vaani.ps1`. They support audit, experiment comparison and controlled installation. They are not required by the app at runtime.

### Existing files preserved

I did not overwrite `main.py`, `full_codec.py`, `codec_v2.py`, `model_v2.py`, V1/V2 checkpoints, the downloaded vocoder, or dataset folders. The staged copies of `audio_v2.py` and `model_v2.py` are copies for development/testing, not redesigned implementations. The new path intentionally has its own filenames.

## 5. Why the codec design changed

The known V2 failure was a mismatch between training and compression: its decoder learned to reconstruct from a large latent, but the codec later averaged away much of that latent. Bilinear enlargement could not recover the removed information.

V3 learns the small representation directly. The encoder, quantizer, and decoder are present during training, so the decoder is trained on the representation actually stored in files. No adaptive average pooling is used to force the trained V3 latent into its bitrate budget.

This fixes that design mismatch. It does **not** automatically solve the broader rate-versus-quality problem. The first V3 model remained only partly understandable.

## 6. Shared audio preprocessing

I reused the existing V2 feature convention so model comparisons use the same representation:

| Setting | Value |
|---|---|
| Working sample rate | 16,000 Hz |
| Channels | Mono |
| Training segment | 16,000 samples, normally one second |
| FFT/window length | 1,024 samples |
| STFT hop | 256 samples |
| STFT magnitude | Power 1.0, centered framing |
| Mel bands | 80 |
| Mel filterbank | Slaney scale and normalization, 0–8,000 Hz |
| Log transform | Natural logarithm after clamping to at least 0.00001 |
| CNN normalization | `(log_mel + 5) / 5` |
| Inverse normalization | `normalized_mel * 5 - 5` |
| One-second Mel shape | `80 × 63` |

The dataset loader pads short final segments with zeros. Input uploads are validated from their audio metadata, converted from mono/stereo to mono, and resampled to 16 kHz. They must be 1–30 seconds long. This is sample-rate/channel normalization, not a promise that every recording's loudness is normalized.

## 7. Neural architecture

Let `C` be the number of latent channels: 1, 2, or 3 in the latest staged code.

| Step | Operation | Output shape, excluding batch |
|---|---|---|
| Input | Normalized Mel | `1 × 80 × 63` |
| Encoder 1 | Conv2d 1→16, 3×3, stride 2, padding 1; ReLU | `16 × 40 × 32` |
| Encoder 2 | Conv2d 16→8, 3×3, stride 2, padding 1; ReLU | `8 × 20 × 16` |
| Bottleneck | Conv2d 8→C, 1×1; tanh | `C × 20 × 16` |
| Quantization | Rounding with a straight-through gradient estimator | Same shape |
| Decoder 1 | Conv2d C→8, 1×1; ReLU | `8 × 20 × 16` |
| Decoder 2 | ConvTranspose2d 8→16, stride 2; ReLU | `16 × 40 × 32` |
| Decoder 3 | ConvTranspose2d 16→1, stride 2 | `1 × 80 × 64` |
| Shape correction | Bilinear interpolation | `1 × 80 × 63` |

There is no sigmoid at the final decoder output because normalized log-Mel values are not restricted to [0,1]. This remains a small, explicit `nn.Module`, without a training framework or an elaborate configuration system.

## 8. Quantization and model variants

### One channel, int8

The tanh latent is bounded to [-1,1]. Quantization computes `round(latent × 127)` and clamps to -127…127. Each integer uses one signed byte. Decode divides by 127.

There are `1 × 20 × 16 = 320` values, so each packet contains 320 bytes. The latest staged decoder rejects the unused -128 code.

### Two or three channels, packed int4

Quantization computes `round(latent × 7)`, clamps to -7…7, and adds 7 to obtain unsigned codes 0…14. Two codes are packed into each byte using low and high nibbles. Code 15 is unused and rejected by the decoder.

| Variant | Values/window | Stored bits/value | Packet bytes |
|---|---:|---:|---:|
| One channel | 320 | 8 | 320 |
| Two channels | 640 | 4 | 320 |
| Three channels | 960 | 4 | 480 |

The two-channel experiment isolates a useful tradeoff at the same storage cost: more learned features versus less precision per feature. The three-channel experiment uses more of the available 8 kbps budget.

### Straight-through estimator

Training returns `latent + (rounded - latent).detach()`. The forward pass sees rounded values. The backward pass approximates the rounding derivative as one. This allows encoder weights to learn despite rounding, whose ordinary derivative is unsuitable for gradient training.

It is an approximate gradient, not mathematically exact differentiation through rounding.

## 9. Training implementation and results

Training is self-supervised reconstruction learning: the input Mel spectrogram is also the target. No transcripts or word labels were introduced.

The loop explicitly calls forward prediction, calculates MSE, calls `zero_grad()`, `backward()`, and `step()`, then performs validation with gradients disabled. The checkpoint is saved only when validation MSE improves.

Common configuration: seed 42; Adam; learning rate 0.001; batch size 32; CPU; no data-loader worker processes. The first two full experiments use four CPU threads; the three-channel experiment uses two. Full experiments use all existing training and validation segments. Smoke experiments use random subsets of 512 segments per split and two epochs.

The output directory must be new. This prevents the script from silently replacing an existing experiment. The script saves best model weights, configuration, and CSV history. **It does not save optimizer state or implement resume training.** The incomplete three-channel run cannot be described as resumable from the exact optimizer state with the current script.

### Experiment summary

| Experiment directory | Channels | Epochs saved | Epochs planned | Best validation MSE | Best epoch | Status |
| --- | --- | --- | --- | --- | --- | --- |
| v3_smoke | 1 | 2 | 2 | 0.323328165 | 2 | Completed |
| v3_full | 1 | 10 | 10 | 0.013554958 | 9 | Completed |
| v3_int4_smoke | 2 | 2 | 2 | 0.357281443 | 2 | Completed |
| v3_int4_full | 2 | 10 | 10 | 0.008359243 | 10 | Completed |
| v3_3ch_smoke | 3 | 2 | 2 | 0.226385050 | 2 | Completed |
| v3_3ch_full | 3 | 6 | 10 | 0.007375948 | 6 | Incomplete; not running |

The three-channel run has six completed history rows and a saved checkpoint. A read-only process check on this report date found no `python.exe` process. The reason it stopped is not established from the available records. Its configuration still says ten planned epochs; that is not proof ten epochs completed.

### Full validation histories

| Epoch | 1 channel / int8 | 2 channels / int4 | 3 channels / int4 |
| --- | --- | --- | --- |
| 1 | 0.014656661 | 0.010939006 | 0.011214625 |
| 2 | 0.014096375 | 0.009624627 | 0.009092809 |
| 3 | 0.013874065 | 0.009059051 | 0.008488766 |
| 4 | 0.013739093 | 0.008849804 | 0.008328095 |
| 5 | 0.013708978 | 0.008614778 | 0.008100286 |
| 6 | 0.013626441 | 0.008530610 | 0.007375948 |
| 7 | 0.013722906 | 0.008458234 | Not recorded |
| 8 | 0.013600812 | 0.008402069 | Not recorded |
| 9 | 0.013554958 | 0.008392127 | Not recorded |
| 10 | 0.013571989 | 0.008359243 | Not recorded |

These are normalized-Mel MSE values over validation data. They are not waveform MSE, word error rates, or human intelligibility percentages. Later variants have lower validation error, but no later model has yet received a documented listening rating.

## 10. Dataset audit performed

I inspected the existing dataset rather than downloading it again or recreating its split.

| Split | Language | Files | Seconds | One-second segments |
| --- | --- | --- | --- | --- |
| train | hindi | 1696 | 14457.120 | 15092 |
| train | english | 2564 | 14396.124 | 15668 |
| validation | hindi | 212 | 1796.040 | 1870 |
| validation | english | 320 | 1835.616 | 1999 |
| test | hindi | 212 | 1746.840 | 1829 |
| test | english | 321 | 1768.260 | 1932 |

Totals: 5,325 WAV files; 30,760 training segments; 3,869 validation segments; 3,761 test segments. The Hindi files total approximately five hours, as do the English files. The metadata counts match the stated 80/10/10 file-level split apart from integer rounding.

No repeated language/filename pairs were found between train/validation, train/test, or validation/test. This does **not** check duplicate waveforms saved under different names, overlapping speakers, recording-session leakage, or corpus licensing. Those remain unaudited.

The split script was inspected, not rerun. Its historical split is based on shuffled files, not an explicitly verified speaker-disjoint protocol.

## 11. VAI3 binary format and independent decoding

The header uses little-endian Python `struct` format `<4sII16sI`, totaling 32 bytes:

| Offset | Bytes | Field |
|---|---:|---|
| 0 | 4 | Magic `VAI3` |
| 4 | 4 | Original sample count, unsigned integer |
| 8 | 4 | Encoded window count, unsigned integer |
| 12 | 16 | First 16 bytes of SHA-256 of the checkpoint file |
| 28 | 4 | CRC32 of the payload |
| 32 onward | Variable | Fixed-size quantized latent packets |

The installed version stores 320-byte int8 packets. The latest staged version accepts 320-byte int8/int4 or 480-byte int4 packets, determined by the matching checkpoint's architecture. Its model loader infers the channel count from the bottleneck convolution's weight dimensions.

The fingerprint prevents accidentally using different model weights. It identifies the exact checkpoint file bytes, so reserializing equivalent weights may produce a different fingerprint. CRC detects payload corruption; it is not cryptographic authentication and does not cover every possible malicious modification.

The `.vai` file does not include the source WAV or the source Mel spectrogram. Standalone decoding requires only the VAI3 bytes, the matching CNN checkpoint, the fixed feature conventions, and the local pretrained vocoder. Original audio is used only to calculate comparison metrics when it is available.

V1/V2 files are explicitly rejected by this decoder. Their original version-specific scripts remain available; automatic legacy-format migration was not added.

## 12. Real bitrate calculation and limits

All rates are computed from the complete compressed file:

```text
duration_seconds = sample_count / 16000
actual_kbps = complete_file_bytes * 8 / duration_seconds / 1000
complete_file_bytes = 32 + window_count * packet_bytes
```

For `N` samples, centered STFT gives `frames = N // 256 + 1`. Windows contain 63 frames and start every 31 frames. Window count is `max(1, ceil((frames - 63) / 31) + 1)`.

The long-recording payload rates approach approximately 5.161 kbps for 320-byte packets and 7.742 kbps for 480-byte packets. Actual rates differ because of the header, window overlap, clip duration, and final-window padding. One-second files can be much lower because they use only one window.

The encoder checks the complete file budget before encoding and rejects output above 8,000 bits/second. There is no undocumented allowance above the target. This checks an **upper bound**, not an exactly constant rate.

The three-channel budget test checked every integer sample length from 16,000 through 480,000 samples. All fit the 8 kbps ceiling with the implemented framing. The one-channel/two-channel formats have a smaller packet size.

No V3 evidence supports advertising 2, 4, or 16 kbps. A file happening to measure under 4 kbps for a short clip is not a trained general-purpose 4 kbps mode.

## 13. Continuous waveform reconstruction

I implemented continuous Mel reconstruction with overlapping CNN windows. Each window is weighted by `0.1 + 0.9 × Hann(window)`. The decoded windows are summed and divided by the accumulated weights. The positive floor avoids zero-weight edge samples. The reconstructed Mel sequence is trimmed to its original frame count, denormalized, and passed through HiFi-GAN once for the complete recording.

Generated audio is trimmed to the original sample count. Non-finite or insufficient waveform output is rejected. Peaks above 0.99 are scaled down before saving.

This avoids independently concatenating vocoder outputs for every one-second window. However, weighted overlap-add was already present in the V2 experiments: I reused that strategy in V3 rather than claiming it as a novel invention. I have not demonstrated complete removal of audible clicks.

The downloaded vocoder loads from the existing local folder using `LocalStrategy.COPY`. No second vocoder download, GPU setup, or replacement of the original environment was required.

## 14. Backend changes

### Installed functionality

- Separate FastAPI app in `main_v3.py`, listening at loopback port 8000.
- `GET /api/health` reports experimental status and whether a checkpoint file exists.
- `POST /api/process` accepts multipart `file` and `bitrate=8`.
- `POST /api/decode` decodes an existing VAI3 upload.
- `/files/...` serves generated original WAV, reconstructed WAV, and compressed file.
- Cached CNN/vocoder loading instead of reloading on every request.
- Nonblocking lock allowing one inference job at a time; concurrent requests receive 429.
- 20 MB upload limit, 1–30 second audio duration, up to stereo/192 kHz input before conversion.
- Checks for empty data, invalid samples, unsupported bitrate, malformed file, wrong checkpoint and corrupt payload.
- Real byte count, measured kbps, WAV-to-VAI size ratio, duration, runtime, waveform MSE, and log-Mel MSE.

The health check's checkpoint flag proves file presence, not that the model is successfully loaded or has acceptable quality.

### Later staged additions

- An ASGI upload-limit wrapper counts incoming body bytes before multipart spooling, instead of relying only on the Content-Length check.
- `GET /api/samples` lists locally available Hindi and English examples.
- `GET /api/samples/{language}` serves only the allowed example filenames.
- Optional multipart `compare=true` produces a full-latent V2 quality-reference WAV.
- A separate cached V2 model and continuous reference reconstruction function.
- `baseline_audio_url` in the response when comparison is requested.
- Runtime measurement moved after result saving/metrics so it includes more of the processing work.

The V2 reference is not a comparable-bitrate conventional codec. It is an upper-quality neural baseline with a much larger latent.

This local API has no multiuser authentication, job queue, database, cloud infrastructure, automatic output expiry, or production deployment. Persistent local output files need housekeeping. Those systems were deliberately not introduced for this college project.

## 15. Frontend additions and modifications

I created a React/Vite application with a dark responsive layout and restrained lavender accents.

Installed functionality includes file selection, microphone start/stop code and a pending-permission message, WAV creation in the browser, waveform visualization, original and reconstructed audio players, bitrate controls, compression/decompression, file downloads, measured statistics, loading/error states, and an experimental-quality notice.

Microphone capture uses the browser audio stream and a ScriptProcessorNode to collect mono PCM samples, then writes a WAV header and signed 16-bit samples locally. Recording stops automatically after approximately 29 seconds. ScriptProcessorNode is a legacy API; migration to AudioWorklet is a possible improvement, not completed work.

Later staged changes include Hindi/Indian English sample buttons, an optional V2-reference checkbox/player, a client-side 20 MB file-size check, case-insensitive `.vai` detection in waveform-preview handling, and clearing stale waveforms when a VAI file is selected. The installed compression/decompression action already recognizes uppercase `.VAI`; the later fix makes the preview handling consistent with it.

The installed package manifest/lock uses React and React DOM 19.3.1 and Vite 8.3.8. The environment already had Node 22.13.1 and npm 10.9.2. Existing Python packages were reused. Fonts are requested from Google Fonts in the stylesheet; speech processing itself stays on the local backend.

## 16. Evaluation results for the first installed model

The final one-channel checkpoint was evaluated on the first two sorted eligible recordings per language from the test folders. These four recordings are a small diagnostic sample, not a statistically representative benchmark.

| Recording | Seconds | Bytes | Measured kbps | V3 normalized Mel MSE | V2 normalized Mel MSE | Decode seconds |
| --- | --- | --- | --- | --- | --- | --- |
| hindi_00001.wav | 11.1 | 7072 | 5.096937 | 0.007441417 | 0.000871587 | 3.825 |
| hindi_00006.wav | 9.96 | 6432 | 5.166265 | 0.016929252 | 0.001144955 | 3.453 |
| english_00002.wav | 4.14 | 2592 | 5.008696 | 0.023970839 | 0.001419756 | 1.586 |
| english_00008.wav | 10.008 | 6432 | 5.141487 | 0.013643754 | 0.001232960 | 3.776 |

The reported Mel errors compare decoded Mel features against the original Mel features, normalized by the factor of five used in training. This differs from the API's log-Mel MSE, which compares features extracted from the generated waveform to those extracted from the original waveform.

All four actual file rates meet the 8 kbps upper bound. CPU decoding took approximately 1.59–3.82 seconds, excluding initial model loading. V3 spectral error was substantially higher than the uncompressed V2 baseline.

Each evaluation folder contains `original.wav`, `v3.wav`, `v2_uncompressed.wav`, and `compressed.vai`. The metrics CSV also records source path, duration, size, encoding time, decoding time, waveform MSE, and an unrated-intelligibility field.

Your later listening assessment was **partly understandable**. That feedback applies to the first-model listening files you were asked to compare. It does not constitute a rating of the later two/three-channel models. A formal per-language or per-file listening study has not been conducted.

No fresh held-out evaluation of the wider models has yet been completed. The staged `--offset` option exists to avoid reusing the first diagnostic examples for a subsequent check.

## 17. Quantization ablation

A separate diagnostic used 128 randomly selected validation segments and compared decoding unrounded latents against decoding quantized latents. It did not use test recordings.

| Checkpoint available during diagnostic | Decoded MSE without rounding | Decoded MSE with rounding | Latent rounding MSE | Latent values above 0.99 absolute |
| --- | --- | --- | --- | --- |
| v3_full | 0.013320550 | 0.013327771 | 0.000005349 | 0.00000% |
| v3_int4_full | 0.007797804 | 0.008688826 | 0.001694236 | 0.02563% |

The first model's int8 rounding adds little error. The intermediate two-channel model shows a larger but limited int4 penalty while still improving on the first model's sampled error. This suggests the original one-channel bottleneck's capacity was an important limitation; it does not prove that precision never matters.

These ablation measurements were taken at the checkpoint states available when the diagnostic ran. In particular, the two-channel values are **not documented as final-epoch ablation results**. The diagnostic did not record checkpoint hashes, so its exact intermediate training epoch cannot be reconstructed from this JSON alone. No three-channel row was recorded.

## 18. Tests and verification actually completed

### Codec unit/contract tests

The original installed suite had four passing tests. The latest staged suite has six passing tests, covering:

1. Model input/output shapes and nonzero encoder gradients through quantization.
2. Complete-file budget checks across supported durations and window boundaries; decoded shape/sample count; finite Mel output.
3. Truncated/extra/corrupt payload rejection and wrong-checkpoint rejection.
4. Too-short, too-long and non-finite audio rejection.
5. Exact agreement between training-time int4 quantization and packed/unpacked values, reserved-code rejection, and two-channel round trip.
6. Three-channel 480-byte packing and an exhaustive file-budget check for all supported sample counts.

These tests establish software contracts. Random-weight tests do not establish speech quality.

### Real API integration tests

Tests used an actual smoke-trained model and the local HiFi-GAN, not a mocked decoder. They verified health response, upload, real compressed-file download, standalone decode, WAV sample rate/count, unsupported bitrate errors, malformed WAV errors, and truncated VAI errors.

Later staged tests also passed for excessive declared request length, sample-list/unknown-sample endpoints, optional V2 reference creation, and retrieval of its WAV. Tests were run for the initial and packed-int4 codec paths.

The synthetic tone test produced a one-second, 352-byte file at 2.816 kbps. This is a plumbing test, not an intelligibility result or a 2 kbps codec claim. A three-channel real-vocoder/API integration test has not yet been recorded.

### Frontend build and browser checks

Production builds succeeded in staging and in the installed frontend directory. The final staged build was checked again for this report.

In the browser, the first interface connected to the API, accepted the existing three-second Hindi WAV, displayed its waveform/player, compressed it, and showed decoded audio and statistics. It produced **1,952 bytes at 5.205 kbps**, with about **5.48 seconds** reported processing time in that run. The `.vai` download was completed to `C:\Users\hp\Downloads\compressed.vai`.

The backend served WAV range requests to the browser audio controls. This verifies media delivery, not a human auditory quality rating. A screenshot was saved. The tested backend cached the full-run checkpoint that existed when it first loaded, so the browser sample is not treated as the definitive final-checkpoint benchmark.

Microphone capture was attempted but the permission request did not resolve. Actual captured-device audio and responsive/mobile behavior were not fully verified. Later sample buttons, reference controls, and frontend guards were built and backend-tested, but not all were retested in the browser.

### Environment issues encountered

The first npm install could not resolve the registry in the sandbox. The dependency install succeeded with approved network access. The sandboxed preview was unreachable from the browser; running the local preview outside that sandbox resolved it. FastAPI TestClient stalled because Python's event-loop socket was blocked; the same test succeeded outside the sandbox.

Those failures were execution-environment problems, not successful tests. I stopped the temporary preview servers after the browser check. No always-on service or scheduled training automation was created.

## 19. Artifact locations and model compatibility

| Artifact | Location |
|---|---|
| Installed first-model weights | `E:\VAANI-AI\backend\checkpoints\v3\model.pth` |
| Installed first-model config/history | Same `checkpoints\v3` directory |
| Installed first-model evaluations | `E:\VAANI-AI\outputs\v3_evaluation` |
| Installed frontend | `E:\VAANI-AI\frontend` |
| Latest development source | `C:\Users\hp\Documents\ChatGPT\unsupervised\staging` |
| First full experiment | Working area `experiments\v3_full` |
| Two-channel full experiment | Working area `experiments\v3_int4_full` |
| Three-channel incomplete experiment | Working area `experiments\v3_3ch_full` |
| Smoke experiments | Working area `experiments\v3_smoke`, `v3_int4_smoke`, `v3_3ch_smoke` |
| Dataset audit | Working area `experiments\dataset_audit.json` |
| Quantization ablation | Working area `experiments\quantization_ablation.json` |
| Browser screenshot | Working area `vaani-preview.jpg`; copy in project `outputs` |

Installed first-model SHA-256:

```text
F13160FB20FCC9C262646ADC9098C9DF9D369A264EFB4F6D785ADF4A6E6E11F1
```

The copied installed checkpoint hash matched the working-area final first-model checkpoint when verified. The newer staged decoder remains able to load the older one-channel checkpoint; the old installed decoder does not understand the new multi-channel weights. Do not point the old installed code at the new checkpoints and assume compatibility.

### Current source comparison

The following comparison was generated from the files present for this report. “Different” means there are newer staged edits, not that the installed file is missing.

| File | Comparison | Installed SHA-256 prefix | Staged SHA-256 prefix |
| --- | --- | --- | --- |
| backend/model_v3.py | Different: staged updates exist | 6984088235ea | 520c250217ae |
| backend/train_v3.py | Different: staged updates exist | 184d659e61d2 | 7d554f071019 |
| backend/codec_v3.py | Different: staged updates exist | 45ab9037a335 | 877fc2e083fb |
| backend/main_v3.py | Different: staged updates exist | d55df6d721aa | 2782d271c6c6 |
| backend/evaluate_v3.py | Different: staged updates exist | 8ee3cf0c25d7 | 306206cd30af |
| backend/test_v3.py | Different: staged updates exist | 9243d31501d6 | 10b95c89a0f4 |
| backend/test_api_v3.py | Different: staged updates exist | ef6329ff5a6e | f6c5a2baf798 |
| frontend/package.json | Identical | 120f4d7605c7 | 120f4d7605c7 |
| frontend/package-lock.json | Identical | f938f75a1a25 | f938f75a1a25 |
| frontend/index.html | Identical | 316e5d8751ec | 316e5d8751ec |
| frontend/src.jsx | Different: staged updates exist | 83db03e4f5bb | d6078ef8d2e4 |
| frontend/style.css | Different: staged updates exist | cff4431b7523 | ec36defe24fc |
| frontend/vite.config.js | Identical | 0dc8a1d1df21 | 0dc8a1d1df21 |
| README.md | Different: staged updates exist | e6701bf5b44c | 4c9572f46617 |
| PROJECT_EXPLANATION.md | Different: staged updates exist | 9735f3261440 | 57072c47fc27 |
| CODE_WALKTHROUGH.md | Different: staged updates exist | 15082380443b | 5df0afcb8451 |
| VERIFICATION.md | Identical | aa82f047a698 | aa82f047a698 |

## 20. How to run the installed version

Backend terminal:

```powershell
cd E:\VAANI-AI\backend
.\venv\Scripts\python.exe main_v3.py
```

Frontend terminal:

```powershell
cd E:\VAANI-AI\frontend
npm run dev
```

Open `http://127.0.0.1:5173`. Interactive API documentation is at `http://127.0.0.1:8000/docs`. The installed model is experimental and one-channel. Starting `main.py` instead would start the old V1 API, not the new V3 API.

To run the installed codec tests:

```powershell
cd E:\VAANI-AI\backend
.\venv\Scripts\python.exe test_v3.py
```

The latest staged training script also supports `--channels 1`, `--channels 2`, or `--channels 3`. That argument is not present in the earlier installed training script. Output experiment directories must be new. `VAANI_PROJECT`, `VAANI_CHECKPOINT`, and `VAANI_OUTPUT` configure the newer API's project, checkpoint and output paths; models are cached, so restart after changing weights.

## 21. What remains unfinished

1. Complete or deliberately replace the interrupted three-channel experiment; current code lacks optimizer-state resume.
2. Compare completed variants on validation data before selecting a default model.
3. Run fresh held-out Hindi/English evaluation for the selected wider model.
4. Obtain human listening feedback for that exact checkpoint and its actual serialized files.
5. Promote matching latest code, checkpoint, documentation and frontend together into `E:\VAANI-AI`.
6. Verify microphone permission/capture, audible playback, mobile layout, longer recordings and updated interface controls end to end.
7. Assess boundary clicks and intelligibility directly; numerical MSE is insufficient.
8. Only after usable 8 kbps speech is established, train/evaluate genuine 16/4/2 kbps modes.
9. Add a conventional matched-bitrate codec baseline if available and appropriate.
10. Audit speaker overlap and duplicate recording content, and establish a reproducible listening/evaluation protocol.

The project has moved from missing V3/UI code to an installed experimental application and several measured bottleneck experiments. It is not yet a completed, quality-validated multi-bitrate speech codec.
