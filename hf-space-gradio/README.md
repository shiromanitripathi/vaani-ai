---
title: Vaani AI Backend
emoji: 🎙️
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Neural speech compression for Hindi and Indian English
---

# Vaani AI: backend

This Space runs the API for **Vaani AI**, a B.Tech Computer Science project on
neural speech compression for Hindi and Indian English.

The website (React + Vite) is hosted on Vercel and sends its `/api/...` and
`/files/...` requests to this Space.

**How it works:** audio is converted to a 16 kHz Mel spectrogram, compressed by a
convolutional autoencoder with latent quantization into a custom `.vai` file, then
decoded and turned back into speech with a SpeechBrain HiFi-GAN vocoder.

**Modes:** 2, 4, 8 and 16 kbps.

**Endpoints:**
- `GET /api/health`: status and available bitrates
- `POST /api/process`: compress and reconstruct an audio file
- `POST /api/decode`: decode a `.vai` file
- `GET /api/analytics`: training history for the dashboard

Recordings must be between 1 and 30 seconds long.
