FROM python:3.12-slim

# ffmpeg lets librosa read compressed uploads such as MP3 or M4A
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces run the app as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only PyTorch (no GPU on the free tier, and much smaller)
RUN pip install --no-cache-dir --user \
    torch==2.15.0 torchaudio==2.11.1 \
    --index-url https://download.pytorch.org/whl/cpu

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .

# Download the HiFi-GAN vocoder once at build time so the first request is fast
RUN python -c "from audio import get_vocoder; get_vocoder()"

EXPOSE 7860
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
