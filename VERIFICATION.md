# Verification — 22 November 2026

## Completed checks

- Four codec contract tests passed: model shape/gradient flow, complete-file
  rate budget across window transitions, corrupt/wrong-model file rejection,
  and invalid-audio rejection. These use random weights and prove contracts,
  not speech quality.
- Small learning experiment: 512 random segments per split, two epochs;
  validation MSE 0.471217 then 0.323328.
- Full training: 30,760 training segments and 3,869 validation segments, ten
  epochs, seed 42. Best validation normalized-Mel MSE **0.01355496 at epoch 9**.
- Existing V2 history records best validation MSE **0.00189984**. V3's error is
  about 7.1 times larger. The one-channel architecture has not established
  acceptable speech quality; this is a completed experiment, not a successful
  quality milestone.
- API integration passed with the smoke checkpoint and local HiFi-GAN: tone
  upload, real VAI3 output, standalone decode, downloadable WAV, unsupported
  bitrate rejection, malformed WAV rejection, and truncated VAI rejection.
- React production build passed. Browser connected to the real API and showed
  waveform, audio players, and compression statistics for a three-second Hindi
  file. It produced **1,952 bytes, 5.205 kbps**, and downloaded `compressed.vai`.
  That browser session used the full-run checkpoint available when first loaded;
  use the final archived checkpoint for reproducible evaluation below.

## Held-out evaluation of final checkpoint

The first two sorted eligible files per language were selected before looking
at results. This four-file sample is a diagnostic, not a population estimate.

| File | Seconds | Bytes | kbps | V3 normalized Mel MSE | V2 full-latent MSE |
|---|---:|---:|---:|---:|---:|
| Hindi 00001 | 11.100 | 7072 | 5.09694 | 0.007441 | 0.000872 |
| Hindi 00006 | 9.960 | 6432 | 5.16627 | 0.016929 | 0.001145 |
| English 00002 | 4.140 | 2592 | 5.00870 | 0.023971 | 0.001420 |
| English 00008 | 10.008 | 6432 | 5.14149 | 0.013644 | 0.001233 |

CPU decoding took approximately 1.59–3.82 seconds per recording, excluding
initial model loading. Full metrics and listening comparisons are under
`outputs/v3_evaluation`. The original, V3, and V2 WAVs are distinct saved files.
The V3 decoder receives only serialized bytes and models.

## Open quality and verification gaps

- Human intelligibility/listening ratings are not available. No claim of clear
  Hindi or English reconstruction is made. MSE does not prove understanding.
- 2, 4, and 16 kbps modes are untrained and disabled. Do not relabel the current
  representation or reuse destructive V2 pooling to pretend these modes work.
- Microphone access did not resolve in the embedded browser test. Recording
  code exists, but device capture needs verification in a browser with microphone
  permission. The interface now displays the pending permission state.
- Audio players loaded and the backend served WAV ranges; audible playback
  quality and click removal have not been certified.
- No comparable-rate conventional codec baseline or speaker-leakage audit has
  been completed. V2 is an uncompressed neural quality reference.
- Retained local outputs need manual housekeeping. Do not expose the local API
  as a public service without further deployment/security work.

The next research step is a validation-only bottleneck-capacity experiment,
followed by listening assessment. Keep this final test subset out of model
selection. Preserve V1/V2 checkpoints as reference evidence.
