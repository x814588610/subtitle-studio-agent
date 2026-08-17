from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

_configured = False



def setup_logging() -> None:
    """初始化日志：控制台 + 滚动文件（只执行一次）。"""
    global _configured
    if _configured:
        return
    from .config import APP_DIR  # 局部导入，避免和 config.py 循环依赖

    log_dir = APP_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        log_dir / "subtitle_studio.log",
        maxBytes=1_000_000,  # 1MB 滚动
        backupCount=3,       # 保留 3 个旧文件
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.addHandler(file_handler)
    root.addHandler(console)
    _configured = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)

def get_log_path() -> Path:
    from .config import APP_DIR  # 局部导入，避免循环依赖
    return APP_DIR / "logs" / "subtitle_studio.log"