from pathlib import Path
from typing import Dict

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "wav"
OUTPUT_DIR = PROJECT_ROOT / "dataset"

SR = 16000
DURATION = 2.0
STRIDE = 0.5

CLASSES: Dict[str, int] = {
    "blinker": 0,
    "horn": 1,
    "wiper": 2,
    "normal": 3,
}


def is_silent(audio_chunk: np.ndarray, threshold: float = 0.01) -> bool:
    return np.max(np.abs(audio_chunk)) < threshold


def mix_audio(event_audio: np.ndarray, bg_audio: np.ndarray, mix_ratio: float = 0.4) -> np.ndarray:
    if len(bg_audio) > len(event_audio):
        start = np.random.randint(0, len(bg_audio) - len(event_audio))
        bg_segment = bg_audio[start : start + len(event_audio)]
    else:
        repeat = int(np.ceil(len(event_audio) / len(bg_audio)))
        bg_segment = np.tile(bg_audio, repeat)[: len(event_audio)]

    mixed = event_audio + (bg_segment * mix_ratio)
    max_val = np.max(np.abs(mixed))
    if max_val > 0:
        mixed = mixed / max_val * 0.9

    return mixed


def process_data():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    bg_path = INPUT_DIR / "normal.wav"
    if not bg_path.exists():
        print(f"Error: {bg_path} 파일이 없습니다. 먼저 wav 변환을 해주세요.")
        return
    bg_raw, _ = librosa.load(bg_path, sr=SR)

    chunk_length = int(SR * DURATION)
    stride_length = int(SR * STRIDE)

    for class_name in CLASSES.keys():
        save_dir = OUTPUT_DIR / class_name
        save_dir.mkdir(parents=True, exist_ok=True)

        file_path = INPUT_DIR / f"{class_name}.wav"
        if not file_path.exists():
            print(f"경고: {file_path.name} 이 없습니다. 건너뜁니다.")
            continue

        print(f"Processing {class_name}...")
        y, _ = librosa.load(file_path, sr=SR)

        count = 0
        for i in range(0, len(y) - chunk_length, stride_length):
            chunk = y[i : i + chunk_length]

            if class_name != "normal" and is_silent(chunk, threshold=0.02):
                continue

            final_chunk = chunk
            if class_name != "normal" and np.random.rand() > 0.3:
                final_chunk = mix_audio(chunk, bg_raw, mix_ratio=float(np.random.uniform(0.3, 0.6)))

            save_name = f"{class_name}_{count:04d}.wav"
            sf.write(save_dir / save_name, final_chunk, SR)
            count += 1

        print(f"  -> {count} files generated for {class_name}")


if __name__ == "__main__":
    process_data()