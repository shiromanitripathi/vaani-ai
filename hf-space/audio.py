
import numpy as np
import torch
import torchaudio


SAMPLE_RATE = 16000
SEGMENT_SAMPLES = 16000

N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 80


spectrogram = torchaudio.transforms.Spectrogram(
    n_fft=N_FFT,
    win_length=N_FFT,
    hop_length=HOP_LENGTH,
    power=1.0,
    center=True,
    normalized=False
)

mel_filter = torchaudio.transforms.MelScale(
    n_mels=N_MELS,
    sample_rate=SAMPLE_RATE,
    f_min=0.0,
    f_max=8000.0,
    n_stft=N_FFT // 2 + 1,
    norm="slaney",
    mel_scale="slaney"
)


def audio_to_vocoder_mel(waveform):
    """
    Produce log-Mel features compatible with
    SpeechBrain's 16 kHz HiFi-GAN.
    """

    if isinstance(waveform, np.ndarray):
        waveform = torch.from_numpy(
            waveform.astype(np.float32)
        )

    waveform = waveform.float()

    magnitude = spectrogram(waveform)
    mel = mel_filter(magnitude)

    mel = torch.log(
        torch.clamp(mel, min=1e-5)
    )

    return mel

# Fixed, reversible scaling for CNN training.
# These constants are not estimated from the test set.
MEL_OFFSET = 5.0
MEL_SCALE = 5.0


def normalize_mel(mel):
    """
    Scale log-Mel features for CNN training.
    Do not clip; preserve information.
    """
    return (mel + MEL_OFFSET) / MEL_SCALE


def denormalize_mel(normalized):
    """
    Recover log-Mel features for HiFi-GAN.
    """
    return normalized * MEL_SCALE - MEL_OFFSET



# ---------------------------------------------------------------
# HiFi-GAN vocoder: loaded ONCE and reused.
# (Loading it takes seconds; before, every decode loaded it again.)
# ---------------------------------------------------------------
_vocoder = None


def get_vocoder():
    global _vocoder

    if _vocoder is None:
        from pathlib import Path
        from speechbrain.inference.vocoders import HIFIGAN
        from speechbrain.utils.fetching import LocalStrategy

        import os

        folder = Path(__file__).resolve().parent / "pretrained_models" / "hifigan"
        source = "speechbrain/tts-hifigan-libritts-16kHz"

        if os.environ.get("VERCEL"):
            # Vercel's code folder is read-only: keep the vocoder in /tmp.
            # Use the bundled copy if it was deployed, else download it.
            if (folder / "generator.ckpt").is_file():
                source = str(folder)
            folder = Path("/tmp/vaani-pretrained/hifigan")

        _vocoder = HIFIGAN.from_hparams(
            source=source,
            savedir=str(folder),
            run_opts={"device": "cpu"},
            local_strategy=LocalStrategy.COPY
        )
        _vocoder.eval()

    return _vocoder


if __name__ == "__main__":
    sample = torch.randn(16000) * 0.01

    mel = audio_to_vocoder_mel(sample)

    print("Mel shape:", mel.shape)
    print("Minimum:", mel.min().item())
    print("Maximum:", mel.max().item())

    assert mel.shape == (80, 63)

    print("HiFi-GAN Mel preprocessing passed!")
