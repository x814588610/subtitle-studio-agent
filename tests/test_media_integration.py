from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from subtitle_studio.media import (
    extract_ocr_frames,
    extract_preview_frame,
    extract_subtitle_stream,
    probe_media,
)
from subtitle_studio.srt import read_subtitle_file


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is required")
class MediaIntegrationTests(unittest.TestCase):
    def test_probe_extract_and_capture_frames(self) -> None:
        media = Path(__file__).parent / "fixtures" / "sample.mkv"
        if not media.exists():
            self.skipTest("generated media fixture is missing")

        info = probe_media(media)
        self.assertEqual((info.width, info.height), (640, 360))
        self.assertEqual(len(info.subtitle_streams), 1)

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            subtitle_path = extract_subtitle_stream(
                media,
                info.subtitle_streams[0].index,
                workspace / "out.srt",
            )
            cues = read_subtitle_file(subtitle_path)
            self.assertEqual(len(cues), 2)
            self.assertTrue(cues[0].source.startswith("Hello"))

            preview = extract_preview_frame(media, workspace / "preview.png", 1.0)
            self.assertGreater(preview.stat().st_size, 1000)

            frames = extract_ocr_frames(
                media,
                workspace / "frames",
                (0.05, 0.7, 0.9, 0.28),
                1.0,
            )
            self.assertGreaterEqual(len(frames), 3)
            self.assertLessEqual(len(frames), 5)


if __name__ == "__main__":
    unittest.main()
