from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable, Tuple

import librosa
import numpy as np
import soundfile as sf

try:
    from moviepy.editor import VideoFileClip  # type: ignore
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError("moviepy가 설치되어 있는지 확인하세요.") from exc

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VIDEO = Path("/Users/joonseokim/Desktop/차량음성분리/IMG_6053.MOV")
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "dataset" / "normal"

SR = 16000
DURATION = 2.0
STRIDE = 1.0

EXCLUDE_RANGES: Tuple[Tuple[float, float], ...] = (
    (0, 4),
    (22, 27),
    (59, 133),
    (257, 269),
    (300, 339),
)


def is_excluded(current_time: float, exclude_ranges: Iterable[Tuple[float, float]]) -> bool:
    return any(start <= current_time <= end for start, end in exclude_ranges)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="영상에서 Normal 하드 네거티브 데이터 추출")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO, help="입력 영상 경로 (.MOV 등)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR, help="추가 데이터를 저장할 Normal 폴더")
    parser.add_argument("--stride", type=float, default=STRIDE, help="윈도우 이동 간격(초)")
    parser.add_argument("--duration", type=float, default=DURATION, help="조각 길이(초)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    video_path = args.video
    output_dir = args.output
    stride = args.stride
    duration = args.duration

    if not video_path.exists():
        print(f"파일을 찾을 수 없습니다: {video_path}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"1. 영상 로드 및 오디오 추출 중... ({video_path})")
    temp_wav = PROJECT_ROOT / "temp_hard_negative.wav"
    with VideoFileClip(str(video_path)) as clip:
        clip.audio.write_audiofile(str(temp_wav), logger=None)

    y, _ = librosa.load(str(temp_wav), sr=SR)
    total_duration = len(y) / SR
    print(f"   -> 전체 길이: {total_duration:.2f}초")

    print("2. 데이터 자르기 및 추가 저장 중...")
    chunk_length = int(SR * duration)
    stride_length = int(SR * stride)

    existing = sorted(output_dir.glob("hard_negative_*.wav"))
    start_idx = len(existing) + 1
    saved_count = 0

    for i in range(0, len(y) - chunk_length, stride_length):
        current_time = i / SR
        if is_excluded(current_time, EXCLUDE_RANGES):
            continue

        chunk = y[i : i + chunk_length]
        save_name = output_dir / f"hard_negative_{start_idx:04d}.wav"
        sf.write(save_name, chunk, SR)
        start_idx += 1
        saved_count += 1

    if temp_wav.exists():
        temp_wav.unlink()

    print(f"\n완료! 총 {saved_count}개의 데이터를 '{output_dir}'에 추가했습니다.")
    print("이제 model.py/train.py를 다시 실행해서 재학습하세요.")


if __name__ == "__main__":
    main()