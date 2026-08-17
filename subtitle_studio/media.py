from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from threading import Event

from .config import APP_DIR
from .errors import SubtitleStudioError
from .models import MediaInfo, SubtitleStream
from .tools import discover_tool

CREATE_NO_WINDOW = 0x08000000


class MediaToolError(SubtitleStudioError):
    pass


def resolve_tool(configured: str) -> str:
    expanded = Path(configured).expanduser()
    if expanded.is_file():
        return str(expanded)
    located = shutil.which(configured)
    if located:
        return located
    discovered = discover_tool(Path(configured).stem.lower())
    if discovered:
        return discovered
    raise MediaToolError(f"找不到 {configured}，请在设置中指定程序路径。")


def run_process(
    command: list[str],
    cancel_event: Event | None = None,
) -> subprocess.CompletedProcess[str]:
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=CREATE_NO_WINDOW,
    )
    while True:
        try:
            stdout, stderr = process.communicate(timeout=0.1)
            break
        except subprocess.TimeoutExpired:
            if not cancel_event or not cancel_event.is_set():
                continue
            process.terminate()
            try:
                stdout, stderr = process.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                stdout, stderr = process.communicate()
            raise MediaToolError("任务已取消。") from None
    result = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    if result.returncode != 0:
        detail = stderr.strip().splitlines()[-1] if stderr.strip() else "未知错误"
        raise MediaToolError(detail)
    return result


def probe_media(
    path: str | Path,
    ffprobe_path: str = "ffprobe",
    cancel_event: Event | None = None,
) -> MediaInfo:
    result = run_process(
        [
            resolve_tool(ffprobe_path),
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        cancel_event,
    )
    payload = json.loads(result.stdout)
    format_data = payload.get("format", {})
    duration_ms = int(float(format_data.get("duration") or 0) * 1000)
    streams: list[SubtitleStream] = []
    width = 0
    height = 0
    for stream in payload.get("streams", []):
        if stream.get("codec_type") == "video" and not width:
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
        if stream.get("codec_type") != "subtitle":
            continue
        tags = stream.get("tags") or {}
        disposition = stream.get("disposition") or {}
        streams.append(
            SubtitleStream(
                index=int(stream.get("index", 0)),
                codec=str(stream.get("codec_name") or "unknown"),
                language=str(tags.get("language") or "und"),
                title=str(tags.get("title") or ""),
                disposition_default=bool(disposition.get("default", 0)),
            )
        )
    return MediaInfo(
        path=Path(path),
        duration_ms=duration_ms,
        width=width,
        height=height,
        format_name=str(
            format_data.get("format_long_name")
            or format_data.get("format_name")
            or ""
        ),
        subtitle_streams=streams,
    )


def extract_subtitle_stream(
    media_path: str | Path,
    stream_index: int,
    output_path: str | Path,
    ffmpeg_path: str = "ffmpeg",
    cancel_event: Event | None = None,
) -> Path:
    output = Path(output_path)
    run_process(
        [
            resolve_tool(ffmpeg_path),
            "-y",
            "-v",
            "error",
            "-i",
            str(media_path),
            "-map",
            f"0:{stream_index}",
            "-c:s",
            "srt",
            str(output),
        ],
        cancel_event,
    )
    return output


def extract_audio_chunks(
    media_path: str | Path,
    output_dir: str | Path,
    ffmpeg_path: str = "ffmpeg",
    cancel_event: Event | None = None,
    segment_seconds: int = 600,
) -> list[Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    pattern = directory / "audio_%04d.mp3"
    run_process(
        [
            resolve_tool(ffmpeg_path),
            "-y",
            "-v",
            "error",
            "-i",
            str(media_path),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "48k",
            "-f",
            "segment",
            "-segment_time",
            str(segment_seconds),
            "-reset_timestamps",
            "1",
            str(pattern),
        ],
        cancel_event,
    )
    chunks = sorted(directory.glob("audio_*.mp3"))
    if not chunks:
        raise MediaToolError("视频中没有可识别的音频轨道。")
    return chunks


def extract_preview_frame(
    media_path: str | Path,
    output_path: str | Path,
    position_seconds: float,
    ffmpeg_path: str = "ffmpeg",
    cancel_event: Event | None = None,
) -> Path:
    output = Path(output_path)
    run_process(
        [
            resolve_tool(ffmpeg_path),
            "-y",
            "-v",
            "error",
            "-ss",
            f"{max(0, position_seconds):.3f}",
            "-i",
            str(media_path),
            "-frames:v",
            "1",
            str(output),
        ],
        cancel_event,
    )
    return output


def extract_ocr_frames(
    media_path: str | Path,
    output_dir: str | Path,
    region: tuple[float, float, float, float],
    interval_seconds: float,
    ffmpeg_path: str = "ffmpeg",
    cancel_event: Event | None = None,
    enhance: bool = False,
    grayscale: bool = False,
) -> list[Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    x, y, width, height = region
    crop = (
        f"crop=floor(iw*{width}/2)*2:floor(ih*{height}/2)*2:"
        f"floor(iw*{x}/2)*2:floor(ih*{y}/2)*2"
    )
    frame_rate = 1 / max(0.2, interval_seconds)
    filters = [f"fps={frame_rate:.8f}", crop]
    if enhance:
        filters.extend(
            (
                "scale='min(2880,iw*3)':-2:flags=lanczos",
                "format=gray" if grayscale else "format=rgb24",
                "eq=contrast=1.35:brightness=0.02",
                "unsharp=5:5:0.8:5:5:0.0",
            )
        )
    else:
        filters.append("scale='min(1600,iw)':-2")
    run_process(
        [
            resolve_tool(ffmpeg_path),
            "-y",
            "-v",
            "error",
            "-i",
            str(media_path),
            "-vf",
            ",".join(filters),
            "-q:v",
            "3",
            str(directory / "frame_%07d.jpg"),
        ],
        cancel_event,
    )
    frames = sorted(directory.glob("frame_*.jpg"))
    if not frames:
        raise MediaToolError("未能从视频中提取画面。")
    return frames


@dataclass(slots=True)
class VisualFrameSegment:
    start_index: int
    end_index: int
    keyframe: Path


def _visual_frame_features(image_path: Path) -> tuple[object, object, float]:
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        raise MediaToolError(
            "智能视觉需要 OpenCV。请运行：py -3 -m pip install opencv-python"
        ) from error
    try:
        image_bytes = image_path.read_bytes()
    except OSError as error:
        raise MediaToolError(f"无法读取 OCR 画面：{image_path.name}") from error
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise MediaToolError(f"无法读取 OCR 画面：{image_path.name}")
    target_width = min(384, image.shape[1])
    target_height = max(32, round(image.shape[0] * target_width / image.shape[1]))
    gray = cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA)
    normalized = cv2.equalizeHist(gray)
    blurred = cv2.GaussianBlur(normalized, (3, 3), 0)
    edges = cv2.Canny(blurred, 60, 160)
    sharpness = float(cv2.Laplacian(normalized, cv2.CV_64F).var())
    return normalized, edges, sharpness


def _visual_feature_similarity(
    left: tuple[object, object, float],
    right: tuple[object, object, float],
) -> float:
    import cv2
    import numpy as np

    left_gray, left_edges, _left_sharpness = left
    right_gray, right_edges, _right_sharpness = right
    gray_score = 1.0 - float(
        np.mean(cv2.absdiff(left_gray, right_gray), dtype=np.float64) / 255.0
    )
    kernel = np.ones((3, 3), dtype=np.uint8)
    left_wide = cv2.dilate(left_edges, kernel)
    right_wide = cv2.dilate(right_edges, kernel)
    left_count = int(np.count_nonzero(left_edges))
    right_count = int(np.count_nonzero(right_edges))
    edge_total = left_count + right_count
    if edge_total < 40:
        return gray_score
    matched_left = int(np.count_nonzero(cv2.bitwise_and(left_edges, right_wide)))
    matched_right = int(np.count_nonzero(cv2.bitwise_and(right_edges, left_wide)))
    edge_score = min(1.0, (matched_left + matched_right) / edge_total)
    return 0.25 * gray_score + 0.75 * edge_score


def segment_visual_frames(
    frames: list[Path],
    *,
    similarity_threshold: float = 0.60,
    max_segment_frames: int = 32,
    cancel_event: Event | None = None,
) -> list[VisualFrameSegment]:
    if not frames:
        return []
    features: list[tuple[object, object, float]] = []
    for frame in frames:
        if cancel_event is not None and cancel_event.is_set():
            raise MediaToolError("任务已取消。")
        features.append(_visual_frame_features(frame))

    segments: list[VisualFrameSegment] = []
    start_index = 0
    keyframe_index = 0
    segment_limit = max(1, max_segment_frames)
    for frame_index in range(1, len(frames)):
        similarity = _visual_feature_similarity(features[frame_index - 1], features[frame_index])
        segment_full = frame_index - start_index >= segment_limit
        if similarity < similarity_threshold or segment_full:
            segments.append(
                VisualFrameSegment(start_index, frame_index, frames[keyframe_index])
            )
            start_index = frame_index
            keyframe_index = frame_index
            continue
        if features[frame_index][2] > features[keyframe_index][2]:
            keyframe_index = frame_index
    segments.append(VisualFrameSegment(start_index, len(frames), frames[keyframe_index]))
    return segments


def temporary_workspace() -> tempfile.TemporaryDirectory[str]:
    temp_root = APP_DIR / "temp"
    temp_root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="task-", dir=temp_root)
