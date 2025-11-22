from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import cv2
import librosa
import numpy as np
import torch

try:
    from moviepy.editor import AudioFileClip, VideoFileClip  # type: ignore
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError("moviepy가 설치되어 있는지 확인하세요.") from exc

from model import AudioCNN, Config, CLASS_NAMES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "model_save"
DEFAULT_MODEL_PATH = MODEL_DIR / "best.pth"
DEFAULT_VIDEO_PATH = PROJECT_ROOT / "data" / "sample.MOV"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "result_video.mp4"


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(model_path: Path, device: torch.device) -> AudioCNN:
    model = AudioCNN().to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict_chunk(
    model: AudioCNN,
    audio_chunk: np.ndarray,
    config: Config,
    device: torch.device,
) -> Tuple[str, float, torch.Tensor]:
    target_len = int(config.sr * config.duration)
    if len(audio_chunk) < target_len:
        audio_chunk = np.pad(audio_chunk, (0, target_len - len(audio_chunk)))
    else:
        audio_chunk = audio_chunk[:target_len]

    mel_spec = librosa.feature.melspectrogram(
        y=audio_chunk,
        sr=config.sr,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        n_mels=config.n_mels,
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    mel_spec_db = (mel_spec_db - mel_spec_db.mean()) / (mel_spec_db.std() + 1e-6)

    tensor = torch.tensor(mel_spec_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        score, pred_idx = torch.max(probs, dim=1)

    return CLASS_NAMES[pred_idx.item()], score.item(), probs.squeeze(0).cpu()


def draw_overlay(frame: np.ndarray, label: str, score: float, probs: torch.Tensor) -> np.ndarray:
    color_map: Dict[str, Tuple[int, int, int]] = {
        "horn": (0, 0, 255),
        "wiper": (255, 255, 0),
        "blinker": (0, 165, 255),
        "normal": (0, 255, 0),
    }
    text_color = color_map.get(label, (255, 255, 255))

    top_y = 20
    left_x = 20
    width = 460
    height = 160
    cv2.rectangle(frame, (left_x, top_y), (left_x + width, top_y + height), (0, 0, 0), -1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    y_offset = top_y + 30
    for name, prob in zip(CLASS_NAMES, probs.tolist()):
        bar_length = int(prob * (width - 40))
        bar_color = color_map.get(name, (255, 255, 255))
        cv2.putText(frame, f"{name:>8}: {prob*100:5.1f}%", (left_x + 10, y_offset), font, 0.6, (255, 255, 255), 1)
        cv2.rectangle(
            frame,
            (left_x + 170, y_offset - 15),
            (left_x + 170 + bar_length, y_offset - 5),
            bar_color,
            thickness=-1,
        )
        y_offset += 25

    y_offset += 10
    cv2.putText(frame, "Detected:", (left_x + 10, y_offset), font, 0.7, (200, 200, 200), 2)
    cv2.putText(frame, label.upper(), (left_x + 140, y_offset), font, 1.0, text_color, 3)
    cv2.putText(frame, f"({score*100:5.1f}%)", (left_x + 320, y_offset), font, 0.7, (255, 255, 255), 2)
    return frame


def combine_audio_video(video_path: Path, audio_path: Path, output_path: Path) -> None:
    final_clip = VideoFileClip(str(video_path))
    original_audio = AudioFileClip(str(audio_path))
    final_clip = final_clip.set_audio(original_audio.set_duration(final_clip.duration))
    final_clip.write_videofile(str(output_path), codec="libx264", audio_codec="aac", logger=None)


def run_inference(video_path: Path, model_path: Path, output_path: Path, inference_interval: int) -> None:
    config = Config()
    device = get_device()
    print(f"Using device: {device}")

    model = load_model(model_path, device)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        temp_wav = tmpdir_path / "extracted.wav"
        temp_silent_video = tmpdir_path / "video_silent.mp4"

        print("오디오 추출 중...")
        clip = VideoFileClip(str(video_path))
        clip.audio.write_audiofile(str(temp_wav), logger=None)
        y_full, _ = librosa.load(str(temp_wav), sr=config.sr)

        print("프레임 처리 시작...")
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(temp_silent_video), fourcc, fps, (width, height))

        frame_idx = 0
        current_label = "initializing"
        current_score = 0.0
        current_probs = torch.zeros(len(CLASS_NAMES))

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % inference_interval == 0:
                current_time_sec = frame_idx / fps
                end_sample = int(current_time_sec * config.sr)
                start_sample = max(0, end_sample - int(config.duration * config.sr))
                if end_sample - start_sample < int(config.duration * config.sr):
                    current_label = "initializing"
                    current_score = 0.0
                    current_probs = torch.zeros(len(CLASS_NAMES))
                else:
                    audio_chunk = y_full[start_sample:end_sample]
                    current_label, current_score, current_probs = predict_chunk(model, audio_chunk, config, device)
                    blinker_idx = CLASS_NAMES.index("blinker")
                    blinker_prob = current_probs[blinker_idx].item()
                    if blinker_prob >= 0.05:
                        current_label = "blinker"
                        current_score = blinker_prob

            frame = draw_overlay(frame, current_label, current_score, current_probs)
            out.write(frame)

            if frame_idx % 100 == 0 and total_frames:
                print(f"Processing: {frame_idx}/{total_frames} frames ({frame_idx/total_frames*100:.1f}%)")

            frame_idx += 1

        cap.release()
        out.release()

        print("오디오와 영상 합치는 중...")
        combine_audio_video(temp_silent_video, temp_wav, output_path)

    print(f"완료: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict audio events from video.")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO_PATH, help="입력 영상 경로 (.MOV 등)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="학습된 모델 파라미터 경로")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH, help="출력 영상 경로")
    parser.add_argument("--interval", type=int, default=5, help="몇 프레임마다 추론할지")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(args.video, args.model, args.output, args.interval)