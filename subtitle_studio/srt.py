from __future__ import annotations

import re
from pathlib import Path

from .models import SubtitleCue

TIMING_RE = re.compile(
    r"(?P<start>\d{1,3}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*"
    r"(?P<end>\d{1,3}:\d{2}:\d{2}[,.]\d{1,3})(?:\s+.*)?$"
)


def timestamp_to_ms(value: str) -> int:
    normalized = value.strip().replace(".", ",")
    hours, minutes, rest = normalized.split(":")
    seconds, millis = rest.split(",")
    millis = millis.ljust(3, "0")[:3]
    return (
        int(hours) * 3_600_000
        + int(minutes) * 60_000
        + int(seconds) * 1_000
        + int(millis)
    )


def ms_to_timestamp(value: int) -> str:
    value = max(0, int(value))
    hours, remainder = divmod(value, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def parse_srt(text: str) -> list[SubtitleCue]:
    normalized = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n{2,}", normalized.strip()) if normalized.strip() else []
    cues: list[SubtitleCue] = []

    for block in blocks:
        lines = [line.rstrip() for line in block.split("\n")]
        timing_position = next(
            (position for position, line in enumerate(lines[:3]) if TIMING_RE.match(line.strip())),
            None,
        )
        if timing_position is None:
            continue
        timing_match = TIMING_RE.match(lines[timing_position].strip())
        if timing_match is None:
            continue
        content = "\n".join(lines[timing_position + 1 :]).strip()
        if not content:
            continue
        cues.append(
            SubtitleCue(
                index=len(cues) + 1,
                start_ms=timestamp_to_ms(timing_match.group("start")),
                end_ms=timestamp_to_ms(timing_match.group("end")),
                source=content,
            )
        )
    return cues


def serialize_srt(cues: list[SubtitleCue], mode: str = "translated") -> str:
    blocks: list[str] = []
    for position, cue in enumerate(cues, start=1):
        if mode == "source":
            text = cue.source
        elif mode == "bilingual":
            text = cue.source
            if cue.translation.strip():
                text = f"{cue.source}\n{cue.translation}"
        else:
            text = cue.translation.strip() or cue.source
        blocks.append(
            f"{position}\n{ms_to_timestamp(cue.start_ms)} --> "
            f"{ms_to_timestamp(cue.end_ms)}\n{text.strip()}"
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def read_subtitle_file(path: str | Path) -> list[SubtitleCue]:
    raw = Path(path).read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "utf-16"):
        try:
            return parse_srt(raw.decode(encoding))
        except UnicodeDecodeError:
            continue
    return parse_srt(raw.decode("utf-8", errors="replace"))


def write_srt_file(path: str | Path, cues: list[SubtitleCue], mode: str) -> None:
    Path(path).write_text(serialize_srt(cues, mode), encoding="utf-8-sig", newline="\n")
