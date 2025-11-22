from pathlib import Path
import unicodedata

import librosa
import librosa.display
import matplotlib.pyplot as plt
from matplotlib import font_manager

try:
    from moviepy.editor import VideoFileClip  # type: ignore
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError(
        "moviepy가 설치되어 있는지 확인하세요. 예: pip install moviepy==1.0.3"
    ) from exc

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
WAV_DIR = PROJECT_ROOT / "wav"
WAVEFORM_DIR = PROJECT_ROOT / "outputs" / "waveforms"
LABEL_MAP = {
    "방향지시등": "blinker",
    "와이퍼": "wiper",
    "일반주행": "normal",
    "클락션": "horn",
}
NORMALIZED_LABEL_MAP = {
    unicodedata.normalize("NFC", key): value for key, value in LABEL_MAP.items()
}


def _configure_font():
    preferred_fonts = (
        "AppleGothic",
        "NanumGothic",
        "Malgun Gothic",
        "Noto Sans CJK KR",
        "Noto Sans KR",
    )
    available_fonts = {f.name for f in font_manager.fontManager.ttflist}

    for font_name in preferred_fonts:
        if font_name in available_fonts:
            plt.rcParams["font.family"] = font_name
            break
    else:
        print("경고: 한글 폰트를 찾지 못했습니다. 제목이 깨질 수 있습니다.")

    plt.rcParams["axes.unicode_minus"] = False


def extract_audio_and_plot():
    _configure_font()
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    WAVEFORM_DIR.mkdir(parents=True, exist_ok=True)

    video_files = sorted(DATA_DIR.glob("*.MOV"))

    if not video_files:
        print("data 폴더에 변환할 .MOV 파일이 없습니다.")
        return

    for video_path in video_files:
        stem = video_path.stem
        stem_nfc = unicodedata.normalize("NFC", stem)
        label = NORMALIZED_LABEL_MAP.get(stem_nfc, stem_nfc)
        wav_path = WAV_DIR / f"{label}.wav"
        waveform_path = WAVEFORM_DIR / f"{label}.png"

        print(f"변환 중: {video_path.name} -> {wav_path.name}")

        with VideoFileClip(str(video_path)) as video:
            audio = video.audio
            if audio is None:
                print(f"오디오가 없는 파일입니다: {video_path.name}")
                continue
            audio.write_audiofile(str(wav_path), logger=None)

        y, sr = librosa.load(wav_path, sr=16000)
        duration = len(y) / sr if sr else 0

        plt.figure(figsize=(12, 4))
        librosa.display.waveshow(y, sr=sr)
        plt.title(f"{label} (Length: {duration:.2f} sec)")
        plt.tight_layout()
        plt.savefig(waveform_path)
        plt.close()

        print(f"파형 저장: {waveform_path.name}")

    print(f"변환 완료! wav 파일은 {WAV_DIR} 에 저장되었습니다.")
    print(f"파형 이미지는 {WAVEFORM_DIR} 에 저장되었습니다.")


if __name__ == "__main__":
    extract_audio_and_plot()