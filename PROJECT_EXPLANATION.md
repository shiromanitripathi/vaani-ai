# Vaani AI — project explanation

## What the project does

Vaani AI studies how a small neural network can represent speech with fewer
bytes. The encoder turns Mel features into a compact representation. A decoder
recovers approximate Mel features, and a pretrained HiFi-GAN generates audio.
Compression is lossy: the reconstruction is not the original waveform.

## Why self-supervised learning?

The input Mel spectrogram is also the training target. No transcript, word label,
or language label is required for reconstruction training. This is commonly
described as self-supervised representation learning, or unsupervised learning
in a college project. The pretrained vocoder is a separate model; we do not
claim to have trained HiFi-GAN from scratch.

## Dataset and preprocessing

The supplied project describes Hindi FLEURS and Indian-accented English Common
Voice recordings, about five hours of each. The existing split folders are
reused, not regenerated. The loader reports 30,760 training and 3,869 validation
one-second segments. The historical specification reports 3,761 test segments.
Corpus provenance, licensing, and speaker-disjointness require a separate audit;
folder separation alone does not prove speaker independence.

SoundFile reads 16 kHz mono samples. Short final segments are zero-padded.
Magnitude STFT uses a 1024-sample Hann window and 256-sample hop with centered
framing. A Slaney-normalized filterbank produces 80 Mel bands. Magnitudes are
clamped to 0.00001 before the natural logarithm. The reversible normalization
is `(log_mel + 5) / 5`. A one-second segment has shape 80 × 63.

These are the existing V2 feature conventions. We preserve them to compare
models fairly. Compatibility with the local vocoder was previously tested in
V2; matching nominal feature settings alone does not prove perceptual quality.

## V3 network, layer by layer

| Layer | Output excluding batch | Purpose |
|---|---|---|
| Input | 1 × 80 × 63 | Normalized log-Mel |
| 3×3 convolution, stride 2, ReLU | 16 × 40 × 32 | Learn local patterns and reduce resolution |
| 3×3 convolution, stride 2, ReLU | 8 × 20 × 16 | Learn more compact features |
| 1×1 convolution, tanh | 1 × 20 × 16 | Learn channel reduction and bound values |
| Signed int8 rounding | 1 × 20 × 16 | Retain 320 bytes per window |
| 1×1 convolution, ReLU | 8 × 20 × 16 | Expand learned channels |
| Transposed convolution, ReLU | 16 × 40 × 32 | Upsample |
| Transposed convolution | 1 × 80 × 64 | Recover Mel features |
| Bilinear resize | 1 × 80 × 63 | Match training target shape |

The latent representation is the encoder's learned summary. Unlike V2's failed
post-training pooling, V3 is trained with this smaller representation from the
start. Small size does not guarantee that enough speech detail is retained.

## Quantization and backpropagation

An encoded value is bounded to [-1, 1]. Multiply by 127, round, and store as
signed int8. Decoding divides by 127. Training also rounds, so the decoder sees
the same precision as serialized files. Since rounding has no useful gradient,
the straight-through estimator passes gradients as if rounding were identity.
It is an approximation, not the exact derivative of rounding.

Training explicitly performs forward prediction, mean squared reconstruction
loss, zeroing gradients, backward propagation, and Adam's update. Validation
runs without gradients. The checkpoint with lowest validation MSE is retained.

## What 2, 4, 8, and 16 kbps mean

Kilobits per second measures `complete_file_bytes × 8 / duration_seconds / 1000`.
It is not a file extension or a quality score. V3 implements only the initial
8 kbps ceiling experiment. A packet is 320 bytes, and windows start every
31 Mel frames (0.496 seconds). The long-recording payload rate approaches
5.161 kbps. A 32-byte header and final window padding also count.
The encoder rejects a file exceeding 8 kbps; there is no hidden tolerance.
Inputs are restricted to 1–30 seconds, avoiding extreme short-clip overhead.

The interface shows 2/4/16 kbps as unavailable. They need separately validated
capacity/quantization configurations. Relabeling this same checkpoint would
not demonstrate those rates, and fewer bits could destroy intelligibility.

## VAI3 binary layout

The little-endian `struct` format is `<4sII16sI`: four magic bytes `VAI3`, a
32-bit original sample count, a 32-bit window count, a 16-byte SHA-256 prefix
identifying the checkpoint, and a 32-bit CRC of the payload. Then come the
320-byte signed-int8 packets. CRC detects accidental corruption, not malicious
tampering. The fingerprint detects decoder mismatch, not authentication.
The file contains no source waveform or Mel spectrogram. Decoding needs only
the file, matching CNN weights, and the fixed pretrained vocoder.

## Continuous reconstruction and HiFi-GAN

Each decoded window contributes to one continuous Mel sequence using a Hann
weight plus a small positive floor. Dividing by accumulated weights avoids
amplitude loss where windows overlap. This reduces hard boundaries but does
not prove clicks are eliminated. HiFi-GAN synthesizes the complete sequence
once. The original sample count trims the generated waveform accurately.

## Backend and frontend

FastAPI accepts multipart uploads, checks limits and audio metadata, converts
to mono 16 kHz, runs the codec, and returns JSON with download links and real
statistics. One inference job runs at a time. Models load once and are cached.
React uses FormData and fetch to call the API through Vite's local proxy.
Microphone samples are assembled into a PCM WAV in the browser. Canvas draws
the input waveform; audio controls play the original and reconstructed WAVs.

## Results and limitations

Consult VERIFICATION.md and the experiment CSVs for measured results. Historical
V2 best validation normalized-Mel MSE is 0.00189984, but V2's full latent is far
larger. Neither MSE nor waveform SNR establishes intelligibility. Listen to
held-out Hindi and English recordings, compare V2 and V3, and record human
ratings or transcription accuracy before claiming success.

Known limitations include an experimental one-channel bottleneck, no validated
2/4/16 kbps modes, no speaker-leakage audit, CPU vocoder latency, and a local-only
server without multiuser authentication or output-retention automation.
Improvements should use validation data: wider compact bottlenecks, learned
temporal reduction, perceptual losses, and structured listening studies.

## Twenty viva questions

1. **What is the aim?** Compress speech into a small binary representation while retaining understandable content.
2. **Why no labels?** The input itself supplies the reconstruction target.
3. **What is a spectrogram?** A time-frequency representation of a signal.
4. **Why Mel bands?** They summarize frequency energy using perceptually motivated spacing.
5. **Why take a logarithm?** It reduces dynamic range and suits the vocoder's feature convention.
6. **Why normalize?** Moderate feature scales make optimization easier.
7. **What does the encoder learn?** Features that help reconstruct speech through a constrained bottleneck.
8. **What is the latent?** The intermediate representation between encoder and decoder.
9. **What does a convolution do?** Applies learned local filters with shared weights.
10. **Why stride two?** To reduce spatial dimensions while learning features.
11. **What is quantization?** Mapping continuous values onto a finite set of numbers.
12. **Why train with quantization?** To expose the decoder to the precision used in actual files.
13. **What is the straight-through estimator?** An approximate gradient for an operation such as rounding.
14. **What is the loss?** Mean squared difference between input and reconstructed normalized Mel features.
15. **Why validation data?** To select checkpoints using unseen examples without tuning on the final test set.
16. **Why did V2 pooling fail?** It removed detail that its decoder had not learned to reconstruct.
17. **What is bitrate?** Complete encoded bits divided by audio duration.
18. **What does HiFi-GAN do?** Synthesizes a waveform from reconstructed Mel features.
19. **Does low MSE prove clarity?** No. Intelligibility needs listening or a defensible speech-understanding evaluation.
20. **Is this project finished?** Only when the documented quality and end-to-end checks pass; implemented features alone do not prove the research objective.
