from __future__ import annotations

import json
import logging
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from .security import protect_secret, unprotect_secret

_custom_data_dir = os.environ.get("SUBTITLE_STUDIO_DATA_DIR")
APP_DIR = (
    Path(_custom_data_dir)
    if _custom_data_dir
    else Path(os.environ.get("LOCALAPPDATA", Path.home())) / "SubtitleStudioAgent"
)


def _migrate_from_original() -> None:
    """首次启动时把原版 SubtitleStudio 的配置和术语库复制到 Agent 版目录。

    只读原版文件、不删不改；原版 D:\\translate 的使用完全不受影响。
    复制后两边各用各的数据目录，互不干扰。
    """
    if _custom_data_dir:
        return
    original_dir = (
        Path(os.environ.get("LOCALAPPDATA", Path.home())) / "SubtitleStudio"
    )
    if APP_DIR.exists() or not original_dir.exists():
        return
    try:
        APP_DIR.mkdir(parents=True, exist_ok=True)
        original_config = original_dir / "config.json"
        if original_config.exists():
            data = json.loads(original_config.read_text(encoding="utf-8"))
            # 全屏 OCR 需要中文，迁移时顺手把语言改成 中文+英文
            data["ocr_language"] = "chi_sim+eng"
            (APP_DIR / "config.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logger.info("已从原版 SubtitleStudio 迁移配置到 %s", APP_DIR)
        original_terms = original_dir / "terms"
        if original_terms.is_dir():
            shutil.copytree(original_terms, APP_DIR / "terms", dirs_exist_ok=True)
            logger.info("已迁移术语库到 %s", APP_DIR / "terms")
    except (OSError, ValueError, TypeError) as error:
        logger.warning("迁移原版数据失败，将使用默认配置：%s", error)
logger = logging.getLogger("subtitle_studio.config")
CONFIG_PATH = APP_DIR / "config.json"
CACHE_PATH = APP_DIR / "translations.db"
SECRET_FIELDS = (
    "transcription_api_key",
    "vision_api_key",
    "translation_api_key",
)


@dataclass(slots=True)
class AppConfig:
    ffmpeg_path: str = "ffmpeg"
    ffprobe_path: str = "ffprobe"
    tesseract_path: str = "tesseract"
    ocr_mode: str = "local"
    ocr_engine: str = "tesseract"
    ocr_device: str = "auto"
    ocr_scope: str = "region"
    ocr_language: str = "eng"
    ocr_interval_seconds: float = 1.0
    ocr_preview_seconds: float = 30.0
    ocr_region_x: float = 0.05
    ocr_region_y: float = 0.65
    ocr_region_width: float = 0.90
    ocr_region_height: float = 0.30
    transcription_base_url: str = "https://api.openai.com/v1"
    transcription_api_key: str = ""
    transcription_model: str = "whisper-1"
    transcription_language: str = ""
    vision_base_url: str = "https://open.bigmodel.cn/api/paas/v4"
    vision_api_key: str = ""
    vision_model: str = "glm-4v-flash"
    translation_base_url: str = "https://api.deepseek.com/v1"
    translation_api_key: str = ""
    translation_model: str = "deepseek-chat"
    translation_batch_size: int = 16
    enable_review_agent: bool = True
    enable_term_memory: bool = True
    source_language: str = "自动检测"
    target_language: str = "简体中文"
    export_mode: str = "translated"
    window_geometry: str = "1180x760"


def load_config() -> AppConfig:
    _migrate_from_original()
    APP_DIR.mkdir(parents=True, exist_ok=True)
    if not CONFIG_PATH.exists():
        return AppConfig()
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        allowed = AppConfig.__dataclass_fields__.keys()
        values = {key: value for key, value in data.items() if key in allowed}
        for field_name in SECRET_FIELDS:
            if field_name in values:
                values[field_name] = unprotect_secret(str(values[field_name]))
        config = AppConfig(**values)
        if "ocr_mode" not in data and config.ocr_engine in {"smart_vision", "vision"}:
            config.ocr_mode = config.ocr_engine
            config.ocr_engine = "tesseract"
        if config.ocr_mode not in {"local", "smart_vision", "vision"}:
            config.ocr_mode = "local"
        if config.ocr_engine not in {"tesseract", "easyocr"}:
            config.ocr_engine = "tesseract"
        region_area = config.ocr_region_width * config.ocr_region_height
        if (
            "ocr_scope" not in data
            and config.ocr_region_width >= 0.90
            and config.ocr_region_height >= 0.90
        ):
            config.ocr_scope = "fullscreen"
            config.ocr_region_x = 0.0
            config.ocr_region_y = 0.0
            config.ocr_region_width = 1.0
            config.ocr_region_height = 1.0
        if config.ocr_scope != "fullscreen" and (
            config.ocr_region_height > 0.55 or region_area > 0.55
        ):
            config.ocr_region_x = 0.05
            config.ocr_region_y = 0.65
            config.ocr_region_width = 0.90
            config.ocr_region_height = 0.30
        return config
    except (OSError, ValueError, TypeError):
        logger.warning("配置读取失败，使用默认配置", exc_info=True)
        return AppConfig()


def save_config(config: AppConfig) -> None:
    APP_DIR.mkdir(parents=True, exist_ok=True)
    temporary = CONFIG_PATH.with_suffix(".tmp")
    values = asdict(config)
    for field_name in SECRET_FIELDS:
        values[field_name] = protect_secret(str(values[field_name]))
    temporary.write_text(
        json.dumps(values, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(CONFIG_PATH)
