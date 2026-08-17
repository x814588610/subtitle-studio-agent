from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class SubtitleCue:
    index: int
    start_ms: int
    end_ms: int
    source: str
    translation: str = ""

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)


@dataclass(slots=True)
class SubtitleStream:
    index: int
    codec: str
    language: str = "und"
    title: str = ""
    disposition_default: bool = False

    @property
    def can_extract_as_text(self) -> bool:
        return self.codec.lower() not in {
            "hdmv_pgs_subtitle",
            "dvd_subtitle",
            "dvb_subtitle",
            "xsub",
        }

    @property
    def display_name(self) -> str:
        details = [self.language.upper() if self.language else "UND", self.codec]
        if self.title:
            details.insert(1, self.title)
        suffix = " · 默认" if self.disposition_default else ""
        if not self.can_extract_as_text:
            suffix += " · 图像字幕"
        return " / ".join(details) + suffix


@dataclass(slots=True)
class MediaInfo:
    path: Path
    duration_ms: int = 0
    width: int = 0
    height: int = 0
    format_name: str = ""
    subtitle_streams: list[SubtitleStream] = field(default_factory=list)


@dataclass(slots=True)
class TranscriptionResult:
    text: str
    segments: list[dict]
