from __future__ import annotations

import importlib.util
import os
import shutil
import string
import sys
from functools import lru_cache
from pathlib import Path

TOOL_KINDS = ("ffmpeg", "ffprobe", "tesseract", "easyocr")

_EXECUTABLES: dict[str, tuple[str, ...]] = {
    "ffmpeg": ("ffmpeg.exe", "ffmpeg"),
    "ffprobe": ("ffprobe.exe", "ffprobe"),
    "tesseract": ("tesseract.exe", "tesseract"),
}

_FFMPEG_DIRS: tuple[Path, ...] = (
    Path("C:/ffmpeg/bin"),
    Path("D:/ffmpeg/bin"),
    Path("C:/Program Files/ffmpeg/bin"),
    Path("C:/Program Files (x86)/ffmpeg/bin"),
    Path(os.environ.get("LOCALAPPDATA", "")) / "ffmpeg/bin",
)

_TESSERACT_DIRS: tuple[Path, ...] = (
    Path("C:/Program Files/Tesseract-OCR"),
    Path("C:/Program Files (x86)/Tesseract-OCR"),
    Path(os.environ.get("LOCALAPPDATA", "")) / "Tesseract-OCR",
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Tesseract-OCR",
)

_COMMON_DIRS: dict[str, tuple[Path, ...]] = {
    "ffmpeg": _FFMPEG_DIRS,
    "ffprobe": _FFMPEG_DIRS,
    "tesseract": _TESSERACT_DIRS,
}


def _existing_drives() -> tuple[Path, ...]:
    return tuple(
        Path(f"{letter}:/")
        for letter in string.ascii_uppercase
        if Path(f"{letter}:/").exists()
    )


@lru_cache(maxsize=1)
def _search_dirs() -> tuple[Path, ...]:
    """自动探寻目录：程序自带 → 同盘其他软件（如 D:\\lada\\_internal\\bin）。"""
    directories: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        directories.extend(
            (exe_dir, exe_dir / "_internal", exe_dir / "_internal" / "bin")
        )
    for drive in _existing_drives():
        try:
            children = list(drive.iterdir())
        except OSError:
            continue
        for child in children:
            if child.is_dir():
                directories.append(child / "_internal" / "bin")
    return tuple(directories)


def _discover_easyocr() -> str | None:
    """EasyOCR 是 Python 库：找到返回它的安装目录，找不到返回 None。"""
    spec = importlib.util.find_spec("easyocr")
    if spec is None:
        return None
    origin = getattr(spec, "origin", None)
    if origin:
        candidate = Path(origin).resolve().parent
        if candidate.exists():
            return str(candidate)
    locations = getattr(spec, "submodule_search_locations", None)
    if locations:
        for location in locations:
            candidate = Path(location).resolve()
            if candidate.exists():
                return str(candidate)
    return None


def easyocr_status_text() -> str:
    """返回设置页 EasyOCR 一行要显示的文字：安装路径或未安装提示。"""
    found = _discover_easyocr()
    if found:
        return found
    if getattr(sys, "frozen", False):
        return "未安装（精简版不含 EasyOCR）"
    return "未安装（pip install easyocr）"


def discover_tool(kind: str) -> str | None:
    """按名称查找本地工具，找到返回完整路径，找不到返回 None。"""
    if kind == "easyocr":
        return _discover_easyocr()
    names = _EXECUTABLES.get(kind)
    if not names:
        return None
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    for directory in (*_search_dirs(), *_COMMON_DIRS.get(kind, ())):
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return str(candidate)
    return None


def discover_all_tools() -> dict[str, str]:
    """一次查找全部工具，返回 {工具名: 完整路径}。"""
    return {kind: path for kind in TOOL_KINDS if (path := discover_tool(kind))}
