
from pathlib import Path

import numpy as np
import soundfile as sf

from torch.utils.data import Dataset, DataLoader

from audio import (
    SAMPLE_RATE,
    SEGMENT_SAMPLES,
    audio_to_vocoder_mel,
    normalize_mel
)


BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"


class SpeechDataset(Dataset):

    def __init__(self, split="train"):

        self.segments = []

        for language in ["hindi", "english"]:

            folder = DATASET_DIR / split / language

            if not folder.exists():
                raise FileNotFoundError(folder)

            for file in sorted(folder.glob("*.wav")):

                info = sf.info(file)

                if (
                    info.samplerate != SAMPLE_RATE
                    or info.channels != 1
                ):
                    raise ValueError(
                        f"Invalid audio format: {file}"
                    )

                count = (
                    info.frames + SEGMENT_SAMPLES - 1
                ) // SEGMENT_SAMPLES

                for index in range(count):
                    self.segments.append(
                        (file, index)
                    )

        if not self.segments:
            raise RuntimeError("No segments found")

        print(
            f"{split.upper()} dataset: "
            f"{len(self.segments)} segments"
        )

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, index):

        file, segment_index = self.segments[index]

        start = segment_index * SEGMENT_SAMPLES

        with sf.SoundFile(file) as f:

            f.seek(start)

            waveform = f.read(
                SEGMENT_SAMPLES,
                dtype="float32"
            )

        if len(waveform) < SEGMENT_SAMPLES:
            waveform = np.pad(
                waveform,
                (0, SEGMENT_SAMPLES - len(waveform))
            )

        mel = audio_to_vocoder_mel(waveform)

        mel = normalize_mel(mel)

        # Shape: (1, 80, 63)
        return mel.unsqueeze(0)


def get_dataloader(split="train", batch_size=16):

    dataset = SpeechDataset(split)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=0
    )
