from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import re
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from pathlib import Path
from threading import Event

from .api import ApiError, api_url, chat_completion, post_multipart
from .media import (
    CREATE_NO_WINDOW,
    MediaToolError,
    VisualFrameSegment,
    resolve_tool,
    segment_visual_frames,
)
from .models import SubtitleCue

ProgressCallback = Callable[[int, int, str], None]
_text_detector: object | None = None
_text_detector_unavailable = False
_scene_reader: object | None = None
_scene_reader_unavailable = False
_scene_reader_device = ""


def transcribe_audio_chunks(
    chunks: list[Path],
    base_url: str,
    api_key: str,
    model: str,
    language: str,
    cancel_event: Event,
    progress: ProgressCallback,
    chunk_seconds: int = 600,
) -> list[SubtitleCue]:
    if not api_key.strip():
        raise ApiError("请先在设置中填写语音识别 API Key。")
    cues: list[SubtitleCue] = []
    for chunk_index, chunk in enumerate(chunks):
        if cancel_event.is_set():
            raise MediaToolError("任务已取消。")
        progress(chunk_index, len(chunks), f"正在识别音频 {chunk_index + 1}/{len(chunks)}")
        fields = {
            "model": model,
            "response_format": "verbose_json",
        }
        if language.strip():
            fields["language"] = language.strip()
        payload = post_multipart(
            api_url(base_url, "audio/transcriptions"),
            fields,
            "file",
            chunk,
            api_key,
        )
        offset_ms = chunk_index * chunk_seconds * 1000
        segments = payload.get("segments") or []
        if not segments and payload.get("text"):
            segments = [{"start": 0, "end": chunk_seconds, "text": payload["text"]}]
        for segment in segments:
            text = str(segment.get("text") or "").strip()
            if not text:
                continue
            start_ms = offset_ms + int(float(segment.get("start") or 0) * 1000)
            end_ms = offset_ms + int(float(segment.get("end") or 0) * 1000)
            cues.append(
                SubtitleCue(
                    index=len(cues) + 1,
                    start_ms=start_ms,
                    end_ms=max(start_ms + 300, end_ms),
                    source=text,
                )
            )
    progress(len(chunks), len(chunks), "语音识别完成")
    return cues


def _clean_ocr_text(value: str) -> str:
    without_separators = re.sub(r"[\\/]+", " ", value)
    text = re.sub(r"\s+", " ", without_separators).strip()
    # Tesseract 常把汉字拆成单字并加空格，这里把中文字符之间的空格去掉
    return re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)


def _comparison_text(value: str) -> str:
    return re.sub(r"[\W_]+", "", value, flags=re.UNICODE).lower()


def merge_ocr_samples(
    samples: list[tuple[int, str]],
    interval_ms: int,
    similarity_threshold: float = 0.82,
    require_confirmation: bool = False,
) -> list[SubtitleCue]:
    if require_confirmation:
        return _merge_confirmed_ocr_samples(samples, interval_ms, similarity_threshold)

    cues: list[SubtitleCue] = []
    active: SubtitleCue | None = None

    for timestamp_ms, raw_text in samples:
        text = _clean_ocr_text(raw_text)
        comparison = _comparison_text(text)
        if len(comparison) < 2:
            active = None
            continue

        if active is not None:
            previous = _comparison_text(active.source)
            similarity = SequenceMatcher(None, previous, comparison).ratio()
            if similarity >= similarity_threshold:
                active.end_ms = timestamp_ms + interval_ms
                if len(comparison) > len(previous):
                    active.source = text
                continue

        active = SubtitleCue(
            index=len(cues) + 1,
            start_ms=timestamp_ms,
            end_ms=timestamp_ms + interval_ms,
            source=text,
        )
        cues.append(active)
    return cues


def _merge_confirmed_ocr_samples(
    samples: list[tuple[int, str]],
    interval_ms: int,
    similarity_threshold: float,
) -> list[SubtitleCue]:
    cues: list[SubtitleCue] = []
    candidate_text = ""
    candidate_start = 0
    candidate_last = 0
    observations = 0

    def finish_candidate() -> None:
        nonlocal candidate_text, candidate_start, candidate_last, observations
        if observations >= 2:
            cues.append(
                SubtitleCue(
                    index=len(cues) + 1,
                    start_ms=candidate_start,
                    end_ms=candidate_last + interval_ms,
                    source=candidate_text,
                )
            )
        candidate_text = ""
        candidate_start = 0
        candidate_last = 0
        observations = 0

    for timestamp_ms, raw_text in samples:
        text = _clean_ocr_text(raw_text)
        comparison = _comparison_text(text)
        if len(comparison) < 2:
            finish_candidate()
            continue

        if candidate_text:
            previous = _comparison_text(candidate_text)
            similarity = SequenceMatcher(None, previous, comparison).ratio()
            consecutive = timestamp_ms - candidate_last <= round(interval_ms * 1.5)
            if consecutive and similarity >= similarity_threshold:
                candidate_last = timestamp_ms
                observations += 1
                if len(comparison) > len(previous) or len(text) > len(candidate_text):
                    candidate_text = text
                continue
            finish_candidate()

        candidate_text = text
        candidate_start = timestamp_ms
        candidate_last = timestamp_ms
        observations = 1

    finish_candidate()
    return cues


def _bundled_tessdata_dir() -> Path | None:
    """返回程序自带的 tessdata 目录；找不到时返回 None。

    源码运行时是项目根目录下的 tessdata，
    打包成 EXE 后是 EXE 内部 _internal\\tessdata。
    这样中文识别数据跟着程序走，不依赖系统 Tesseract 装没装中文包。
    """
    try:
        import sys

        if getattr(sys, "frozen", False):
            base_dir = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
            candidate = base_dir / "tessdata"
            if candidate.is_dir() and any(candidate.glob("*.traineddata")):
                return candidate
    except Exception:
        pass
    candidate = Path(__file__).resolve().parents[1] / "tessdata"
    if candidate.is_dir() and any(candidate.glob("*.traineddata")):
        return candidate
    return None


def recognize_tesseract(
    image_path: str | Path,
    executable: str,
    language: str,
    layout_mode: str = "block",
) -> str:
    normalized_language = language.strip() or "eng"
    source = Path(image_path)
    try:
        image_bytes = source.read_bytes()
    except OSError as error:
        raise MediaToolError(f"无法读取 OCR 画面：{source.name}") from error
    command = [
        resolve_tool(executable),
        "stdin",
        "stdout",
        "-l",
        normalized_language,
        "--psm",
        "3" if layout_mode == "sparse" else "6",
        "-c",
        "preserve_interword_spaces=1",
    ]
    tessdata_dir = _bundled_tessdata_dir()
    if tessdata_dir is not None:
        # 优先用程序自带的语言包，避免跑到系统目录里找不到中文
        command += ["--tessdata-dir", str(tessdata_dir)]
    command.append("tsv")
    result = subprocess.run(
        command,
        input=image_bytes,
        capture_output=True,
        check=False,
        creationflags=CREATE_NO_WINDOW,
        timeout=120,
    )
    stdout = result.stdout.decode("utf-8", errors="replace")
    stderr = result.stderr.decode("utf-8", errors="replace")
    if result.returncode != 0:
        detail = stderr.strip().splitlines()[-1] if stderr.strip() else "未知错误"
        raise MediaToolError(f"Tesseract 识别失败：{detail}")
    return _parse_tesseract_tsv(stdout, sparse=layout_mode == "sparse")


def _parse_tesseract_tsv(
    value: str,
    minimum_confidence: float = 45.0,
    sparse: bool = False,
) -> str:
    lines: dict[tuple[str, str, str, str], list[tuple[str, float]]] = {}
    try:
        rows = csv.DictReader(io.StringIO(value), delimiter="\t")
        for row in rows:
            text = str(row.get("text") or "").strip()
            if not text:
                continue
            try:
                confidence = float(row.get("conf") or -1)
            except ValueError:
                continue
            if not sparse and confidence < minimum_confidence:
                continue
            key = (
                str(row.get("page_num") or ""),
                str(row.get("block_num") or ""),
                str(row.get("par_num") or ""),
                str(row.get("line_num") or ""),
            )
            lines.setdefault(key, []).append((text, confidence))
    except csv.Error:
        return ""
    output_lines: list[str] = []
    for entries in lines.values():
        if sparse:
            confidences = [confidence for _, confidence in entries]
            strongest = max(confidences, default=-1)
            average = sum(confidences) / max(1, len(confidences))
            if strongest < minimum_confidence or average < minimum_confidence:
                continue
        words = [word for word, _ in entries]
        line = " ".join(words).strip()
        if sparse:
            line = re.sub(r"^[\s_=|—–-]+", "", line).strip()
            letters = re.findall(r"[A-Za-z\u4e00-\u9fff]", line)
            if len(letters) < 2 or len(_comparison_text(line)) < 2:
                continue
            if len(entries) == 1 and strongest < 80:
                has_chinese = bool(re.search(r"[\u4e00-\u9fff]", line))
                if not has_chinese and len(letters) < 4:
                    continue
        output_lines.append(line)
    if not lines and "\t" not in value:
        # 部分 Tesseract 版本找不到 TSV 配置时会输出纯文本，这里兜底不丢结果
        return _clean_ocr_text(value)
    return _clean_ocr_text("\n".join(output_lines))


def _detect_text_regions(image: object) -> list[tuple[int, int, int, int]] | None:
    global _text_detector, _text_detector_unavailable
    if _text_detector_unavailable:
        return None
    try:
        if _text_detector is None:
            import easyocr

            _text_detector = easyocr.Reader(
                ["en"],
                gpu=False,
                recognizer=False,
                download_enabled=False,
                verbose=False,
            )
        horizontal_groups, free_groups = _text_detector.detect(
            image,
            text_threshold=0.65,
            low_text=0.30,
            link_threshold=0.30,
            add_margin=0.15,
        )
    except (ImportError, OSError, RuntimeError, AttributeError):
        _text_detector_unavailable = True
        return None

    regions: list[tuple[int, int, int, int]] = []
    if horizontal_groups:
        for x1, x2, y1, y2 in horizontal_groups[0]:
            regions.append((int(x1), int(y1), int(x2), int(y2)))
    if free_groups:
        for polygon in free_groups[0]:
            xs = [int(point[0]) for point in polygon]
            ys = [int(point[1]) for point in polygon]
            if xs and ys:
                regions.append((min(xs), min(ys), max(xs), max(ys)))
    return regions


def _filter_scene_ocr_results(results: list[object]) -> str:
    accepted: list[tuple[float, float, str]] = []
    for result in results:
        try:
            polygon, raw_text, raw_confidence = result
            confidence = float(raw_confidence)
            text = re.sub(r"\s+", " ", str(raw_text)).strip()
            points = list(polygon)
        except (TypeError, ValueError):
            continue
        if confidence < 0.45 or not text or not points:
            continue
        visible = [character for character in text if not character.isspace()]
        meaningful = [
            character
            for character in visible
            if character.isalnum() or "\u4e00" <= character <= "\u9fff"
        ]
        letters = [
            character
            for character in meaningful
            if character.isalpha() or "\u4e00" <= character <= "\u9fff"
        ]
        if len(meaningful) < 2 or len(letters) < 2:
            continue
        if len(letters) / max(1, len(meaningful)) < 0.55:
            continue
        if len(meaningful) / max(1, len(visible)) < 0.60:
            continue
        text = re.sub(r"\s+([,.!?;:])", r"\1", text)
        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]
        accepted.append((sum(ys) / len(ys), min(xs), text))
    accepted.sort(key=lambda item: (item[0], item[1]))
    return _clean_ocr_text("\n".join(text for _, _, text in accepted))


def resolve_scene_ocr_device(preference: str = "auto") -> tuple[bool, str]:
    normalized = preference if preference in {"auto", "gpu", "cpu"} else "auto"
    if normalized == "cpu":
        return False, "CPU"
    try:
        import torch

        available = bool(torch.cuda.is_available())
        if available:
            return True, str(torch.cuda.get_device_name(0) or "NVIDIA GPU")
    except (ImportError, RuntimeError):
        available = False
    if normalized == "gpu":
        raise MediaToolError(
            "已选择 GPU OCR，但当前 PyTorch 无法使用 CUDA。"
            "请安装 CUDA 版 PyTorch，或把 OCR 计算设备改为“自动选择”。"
        )
    return False, "CPU"


def scene_ocr_device_label(preference: str = "auto") -> str:
    try:
        use_gpu, name = resolve_scene_ocr_device(preference)
    except MediaToolError:
        return "GPU（CUDA 不可用）"
    if use_gpu:
        model = re.search(r"RTX\s+\d+(?:\s*(?:Ti|SUPER))?", name, flags=re.IGNORECASE)
        return f"GPU（{model.group(0).upper()}）" if model else "NVIDIA GPU"
    return "CPU（自动回退）" if preference == "auto" else "CPU"


def recognize_scene_text(
    image_path: str | Path,
    device_preference: str = "auto",
) -> str | None:
    global _scene_reader, _scene_reader_device, _scene_reader_unavailable
    if _scene_reader_unavailable:
        return None
    try:
        import cv2
        import easyocr
        import numpy as np

        source = Path(image_path)
        image = cv2.imdecode(
            np.frombuffer(source.read_bytes(), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if image is None:
            raise MediaToolError(f"无法读取 OCR 画面：{source.name}")
        use_gpu, _device_name = resolve_scene_ocr_device(device_preference)
        device_key = "gpu" if use_gpu else "cpu"
        if _scene_reader is None or _scene_reader_device != device_key:
            _scene_reader = easyocr.Reader(
                ["ch_sim", "en"],
                gpu=use_gpu,
                download_enabled=False,
                verbose=False,
            )
            _scene_reader_device = device_key
        results = _scene_reader.readtext(
            image,
            detail=1,
            paragraph=False,
            min_size=10,
            text_threshold=0.65,
            low_text=0.30,
            link_threshold=0.30,
            add_margin=0.12,
        )
    except MediaToolError:
        raise
    except RuntimeError as error:
        if device_preference == "gpu":
            raise MediaToolError(f"GPU OCR 运行失败：{error}") from error
        try:
            _scene_reader = easyocr.Reader(
                ["ch_sim", "en"],
                gpu=False,
                download_enabled=False,
                verbose=False,
            )
            _scene_reader_device = "cpu"
            results = _scene_reader.readtext(
                image,
                detail=1,
                paragraph=False,
                min_size=10,
                text_threshold=0.65,
                low_text=0.30,
                link_threshold=0.30,
                add_margin=0.12,
            )
        except (OSError, RuntimeError, AttributeError):
            _scene_reader = None
            _scene_reader_device = ""
            return None
    except (ImportError, OSError, AttributeError):
        _scene_reader_unavailable = True
        return None
    return _filter_scene_ocr_results(results)


def prepare_sparse_text_image(
    image_path: str | Path, upscale: int = 2
) -> Path:
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        raise MediaToolError(
            "画面文字预处理需要 OpenCV。请运行：py -3 -m pip install opencv-python"
        ) from error

    source = Path(image_path)
    try:
        source_bytes = source.read_bytes()
    except OSError as error:
        raise MediaToolError(f"无法读取 OCR 画面：{source.name}") from error
    image = cv2.imdecode(np.frombuffer(source_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise MediaToolError(f"无法读取 OCR 画面：{source.name}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        41,
        11,
    )
    text_regions = _detect_text_regions(image)
    if text_regions is not None:
        text_mask = np.zeros_like(mask)
        image_height, image_width = mask.shape
        for x1, y1, x2, y2 in text_regions:
            x1 = max(0, min(image_width, x1))
            x2 = max(0, min(image_width, x2))
            y1 = max(0, min(image_height, y1))
            y2 = max(0, min(image_height, y2))
            if x2 > x1 and y2 > y1:
                text_mask[y1:y2, x1:x2] = 255
        mask = cv2.bitwise_and(mask, text_mask)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    height, width = mask.shape
    cleaned = np.zeros_like(mask)
    for component in range(1, component_count):
        _, _, component_width, component_height, area = stats[component]
        if area < 10 or component_width < 2 or component_height < 4:
            continue
        if (
            component_width > width * 0.30
            or component_height > height * 0.22
            or area > width * height * 0.012
        ):
            continue
        aspect = component_width / component_height
        if aspect > 12 or aspect < 1 / 18:
            continue
        cleaned[labels == component] = 255
    prepared = cv2.resize(
        255 - cleaned, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC
    )
    output = source.with_name(f"{source.stem}_text.png")
    encoded, output_bytes = cv2.imencode(".png", prepared)
    if not encoded:
        raise MediaToolError("无法保存整屏文字预处理画面。")
    try:
        output.write_bytes(output_bytes.tobytes())
    except OSError as error:
        raise MediaToolError("无法保存整屏文字预处理画面。") from error
    return output


def recognize_vision(
    image_path: str | Path,
    base_url: str,
    api_key: str,
    model: str,
) -> str:
    if not api_key.strip():
        raise ApiError("请先在设置中填写视觉识别 API Key。")
    image_bytes = Path(image_path).read_bytes()
    encoded = base64.b64encode(image_bytes).decode("ascii")
    content = chat_completion(
        base_url,
        api_key,
        model,
        [
            {
                "role": "system",
                "content": (
                    "You extract subtitle text from video frames. Return only visible "
                    "subtitle text, preserving line breaks. When no subtitle is visible, "
                    "return exactly EMPTY. Do not describe the image."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Extract the subtitle text."},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                    },
                ],
            },
        ],
    )
    return _clean_vision_response(content)


def recognize_vision_batch(
    image_paths: list[Path],
    base_url: str,
    api_key: str,
    model: str,
) -> list[str]:
    if not image_paths:
        return []
    if len(image_paths) == 1:
        return [recognize_vision(image_paths[0], base_url, api_key, model)]
    if not api_key.strip():
        raise ApiError("请先在设置中填写视觉识别 API Key。")

    user_content: list[dict] = []
    for frame_number, image_path in enumerate(image_paths, start=1):
        try:
            image_bytes = image_path.read_bytes()
        except OSError as error:
            raise MediaToolError(f"无法读取 OCR 画面：{image_path.name}") from error
        encoded = base64.b64encode(image_bytes).decode("ascii")
        user_content.extend(
            (
                {"type": "text", "text": f"Frame {frame_number}:"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                },
            )
        )
    user_content.append(
        {
            "type": "text",
            "text": (
                f"Return exactly {len(image_paths)} JSON strings now, one for every "
                "frame above. Use the literal string EMPTY for each frame without "
                "a visible subtitle, including trailing empty frames."
            ),
        }
    )

    content = chat_completion(
        base_url,
        api_key,
        model,
        [
            {
                "role": "system",
                "content": (
                    "Extract the visible subtitle from each numbered video frame. "
                    "Return only a JSON array with exactly one string per frame, in "
                    "input order. Use the literal string EMPTY when no subtitle is "
                    "visible. Never omit a frame. Do not describe the images. "
                    "Example: [\"Hello\", \"EMPTY\"]"
                ),
            },
            {"role": "user", "content": user_content},
        ],
    )
    return _parse_vision_batch_response(content, len(image_paths))


def _parse_vision_batch_response(content: str, expected_count: int) -> list[str]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    candidates = [text]
    array_start = text.find("[")
    array_end = text.rfind("]")
    if 0 <= array_start < array_end:
        candidates.append(text[array_start : array_end + 1])

    payload: object | None = None
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
            break
        except (json.JSONDecodeError, TypeError):
            continue
    if isinstance(payload, dict):
        payload = payload.get("results")
    if isinstance(payload, list):
        if len(payload) != expected_count:
            raise ApiError(
                f"视觉批量响应数量不一致：期望 {expected_count} 项，收到 {len(payload)} 项。"
            )
        return [_clean_vision_response(str(value or "")) for value in payload]

    numbered = re.findall(
        r"(?:^|\n)\s*\[?\s*(\d+)\s*\]?[：:]\s*(.*?)(?="
        r"\n\s*\[?\s*\d+\s*\]?[：:]|\Z)",
        text,
        flags=re.DOTALL,
    )
    if numbered:
        results = [""] * expected_count
        seen: set[int] = set()
        for raw_index, raw_text in numbered:
            index = int(raw_index) - 1
            if 0 <= index < expected_count:
                results[index] = _clean_vision_response(raw_text)
                seen.add(index)
        if len(seen) == expected_count:
            return results
    raise ApiError("视觉批量响应格式无法解析，请重试或改用纯视觉模式。")


def _clean_vision_response(content: str) -> str:
    text = content.strip().strip('"').strip()
    normalized = re.sub(r"[\s.!]+", " ", text).strip().lower()
    if normalized in {"", "empty", "none", "null", "no subtitle", "no subtitles"}:
        return ""
    absence_phrases = (
        "no visible subtitle",
        "no subtitle text",
        "does not contain any visible subtitle",
        "doesn't contain any visible subtitle",
        "there is no subtitle",
        "没有可见字幕",
        "没有字幕",
        "无字幕",
        "未检测到字幕",
    )
    if len(normalized) <= 120 and any(phrase in normalized for phrase in absence_phrases):
        return ""
    return _clean_ocr_text(text)


def _local_text_presence(image_path: Path) -> bool | None:
    try:
        import cv2
        import numpy as np

        image = cv2.imdecode(
            np.frombuffer(image_path.read_bytes(), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
    except (ImportError, OSError):
        return None
    if image is None:
        return None
    regions = _detect_text_regions(image)
    return None if regions is None else bool(regions)


def _vision_cache_key(image_path: Path) -> str:
    try:
        return hashlib.sha256(image_path.read_bytes()).hexdigest()
    except OSError:
        return str(image_path)


def _vision_error_is_retryable(error: ApiError) -> bool:
    return re.search(r"HTTP (?:400|401|403|404|422)\b", str(error)) is None


def _recognize_vision_with_retry(
    image_path: Path,
    base_url: str,
    api_key: str,
    model: str,
    cancel_event: Event,
    *,
    max_attempts: int = 3,
    retry_delay_seconds: float = 1.0,
) -> str:
    attempts = max(1, max_attempts)
    for attempt in range(attempts):
        if cancel_event.is_set():
            raise MediaToolError("任务已取消。")
        try:
            return recognize_vision(image_path, base_url, api_key, model)
        except ApiError as error:
            if attempt + 1 >= attempts or not _vision_error_is_retryable(error):
                raise
            if cancel_event.wait(retry_delay_seconds * (2**attempt)):
                raise MediaToolError("任务已取消。") from None
    return ""


def _recognize_vision_batch_with_retry(
    image_paths: list[Path],
    base_url: str,
    api_key: str,
    model: str,
    cancel_event: Event,
    *,
    max_attempts: int = 3,
    retry_delay_seconds: float = 1.0,
) -> list[str]:
    attempts = max(1, max_attempts)
    for attempt in range(attempts):
        if cancel_event.is_set():
            raise MediaToolError("任务已取消。")
        try:
            return recognize_vision_batch(image_paths, base_url, api_key, model)
        except ApiError as error:
            if attempt + 1 >= attempts or not _vision_error_is_retryable(error):
                raise
            if cancel_event.wait(retry_delay_seconds * (2**attempt)):
                raise MediaToolError("任务已取消。") from None
    return [""] * len(image_paths)


def _merge_visual_segments(
    results: list[tuple[VisualFrameSegment, str]], interval_ms: int
) -> list[SubtitleCue]:
    cues: list[SubtitleCue] = []
    for segment, raw_text in results:
        text = _clean_ocr_text(raw_text)
        comparison = _comparison_text(text)
        if len(comparison) < 2:
            continue
        start_ms = segment.start_index * interval_ms
        end_ms = max(start_ms + interval_ms, segment.end_index * interval_ms)
        if cues:
            previous = _comparison_text(cues[-1].source)
            similarity = SequenceMatcher(None, previous, comparison).ratio()
            if similarity >= 0.82 and start_ms <= cues[-1].end_ms + interval_ms:
                cues[-1].end_ms = max(cues[-1].end_ms, end_ms)
                if len(comparison) > len(previous):
                    cues[-1].source = text
                continue
        cues.append(
            SubtitleCue(
                index=len(cues) + 1,
                start_ms=start_ms,
                end_ms=end_ms,
                source=text,
            )
        )
    return cues


def recognize_smart_vision_frames(
    frames: list[Path],
    interval_seconds: float,
    cancel_event: Event,
    progress: ProgressCallback,
    *,
    base_url: str,
    api_key: str,
    model: str,
) -> list[SubtitleCue]:
    if not api_key.strip():
        raise ApiError("请先在设置中填写视觉识别 API Key。")
    progress(0, len(frames), "正在本地分析字幕画面变化")
    max_segment_frames = max(1, round(8.0 / max(0.2, interval_seconds)))
    segments = segment_visual_frames(
        frames,
        max_segment_frames=max_segment_frames,
        cancel_event=cancel_event,
    )
    cache: dict[str, str] = {}
    texts = [""] * len(segments)
    pending: list[tuple[int, VisualFrameSegment, str]] = []
    locally_skipped = 0
    for segment_index, segment in enumerate(segments):
        if cancel_event.is_set():
            raise MediaToolError("任务已取消。")
        cache_key = _vision_cache_key(segment.keyframe)
        has_local_text = _local_text_presence(segment.keyframe)
        if has_local_text is False:
            locally_skipped += 1
        elif cache_key in cache:
            texts[segment_index] = cache[cache_key]
        else:
            pending.append((segment_index, segment, cache_key))
        if (segment_index + 1) % 25 == 0 or segment_index + 1 == len(segments):
            progress(
                segment_index + 1,
                len(segments),
                f"正在本地筛选关键帧 {segment_index + 1}/{len(segments)}",
            )

    batch_size = 5
    batches = [pending[index : index + batch_size] for index in range(0, len(pending), batch_size)]
    submitted_keyframes = len(pending)
    submitted_batches = len(batches)
    if batches:
        progress(0, submitted_batches, f"准备批量视觉识别，共 {submitted_batches} 批")
        with ThreadPoolExecutor(max_workers=min(2, submitted_batches)) as executor:
            future_batches = {
                executor.submit(
                    _recognize_vision_batch_with_retry,
                    [item[1].keyframe for item in batch],
                    base_url,
                    api_key,
                    model,
                    cancel_event,
                ): batch
                for batch in batches
            }
            for completed_batches, future in enumerate(
                as_completed(future_batches), start=1
            ):
                if cancel_event.is_set():
                    for pending_future in future_batches:
                        pending_future.cancel()
                    raise MediaToolError("任务已取消。")
                batch = future_batches[future]
                batch_texts = future.result()
                if len(batch_texts) != len(batch):
                    raise ApiError("视觉批量响应数量不一致。")
                for item, raw_text in zip(batch, batch_texts, strict=True):
                    segment_index, _segment, cache_key = item
                    text = _clean_vision_response(raw_text)
                    cache[cache_key] = text
                    texts[segment_index] = text
                progress(
                    completed_batches,
                    submitted_batches,
                    f"批量视觉识别 {completed_batches}/{submitted_batches}",
                )

    results = list(zip(segments, texts, strict=True))
    progress(
        len(segments),
        len(segments),
        (
            f"智能视觉完成：本地 {len(segments)} 段，跳过 {locally_skipped} 段，"
            f"提交 {submitted_keyframes} 张关键帧 / {submitted_batches} 批"
        ),
    )
    return _merge_visual_segments(results, round(interval_seconds * 1000))


def recognize_ocr_frames(
    frames: list[Path],
    interval_seconds: float,
    engine: str,
    cancel_event: Event,
    progress: ProgressCallback,
    *,
    tesseract_path: str,
    ocr_language: str,
    vision_base_url: str,
    vision_api_key: str,
    vision_model: str,
    ocr_scope: str = "region",
    ocr_device: str = "auto",
) -> list[SubtitleCue]:
    if engine == "smart_vision":
        return recognize_smart_vision_frames(
            frames,
            interval_seconds,
            cancel_event,
            progress,
            base_url=vision_base_url,
            api_key=vision_api_key,
            model=vision_model,
        )
    samples: list[tuple[int, str]] = []
    used_tesseract_fallback = False
    for frame_index, frame in enumerate(frames):
        if cancel_event.is_set():
            raise MediaToolError("任务已取消。")
        progress(frame_index, len(frames), f"正在识别画面 {frame_index + 1}/{len(frames)}")
        if engine == "vision":
            text = _recognize_vision_with_retry(
                frame,
                vision_base_url,
                vision_api_key,
                vision_model,
                cancel_event,
            )
        else:
            text = (
                recognize_scene_text(frame, ocr_device)
                if engine == "easyocr" or ocr_scope == "fullscreen"
                else None
            )
            if text is None:
                if ocr_scope == "fullscreen":
                    used_tesseract_fallback = True
                    input_frame = prepare_sparse_text_image(frame)
                    layout = "sparse"
                else:
                    input_frame = prepare_sparse_text_image(frame, upscale=1)
                    layout = "block"
                text = recognize_tesseract(
                    input_frame,
                    tesseract_path,
                    ocr_language,
                    layout,
                )
        samples.append((round(frame_index * interval_seconds * 1000), text))

    progress(len(frames), len(frames), "正在合并重复画面")
    return merge_ocr_samples(
        samples,
        round(interval_seconds * 1000),
        similarity_threshold=0.68 if ocr_scope == "fullscreen" else 0.82,
        require_confirmation=ocr_scope == "fullscreen" and used_tesseract_fallback,
    )
