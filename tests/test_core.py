from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest import mock

from subtitle_studio import config as config_module
from subtitle_studio.api import ApiError, api_url
from subtitle_studio.config import AppConfig
from subtitle_studio.media import MediaToolError, VisualFrameSegment, segment_visual_frames
from subtitle_studio.models import SubtitleCue, SubtitleStream
from subtitle_studio.recognition import (
    _clean_ocr_text,
    _clean_vision_response,
    _filter_scene_ocr_results,
    _parse_tesseract_tsv,
    _parse_vision_batch_response,
    _recognize_vision_batch_with_retry,
    _recognize_vision_with_retry,
    merge_ocr_samples,
    prepare_sparse_text_image,
    recognize_ocr_frames,
    recognize_smart_vision_frames,
    recognize_tesseract,
    resolve_scene_ocr_device,
)
from subtitle_studio.security import protect_secret, unprotect_secret
from subtitle_studio.srt import ms_to_timestamp, parse_srt, serialize_srt, timestamp_to_ms
from subtitle_studio.translation import TranslationCache


class SrtTests(unittest.TestCase):
    def test_timestamp_roundtrip(self) -> None:
        value = 3_723_045
        self.assertEqual(ms_to_timestamp(value), "01:02:03,045")
        self.assertEqual(timestamp_to_ms("01:02:03.045"), value)

    def test_parse_tolerates_missing_numeric_index(self) -> None:
        cues = parse_srt(
            "00:00:01,000 --> 00:00:02,500\nHello\nworld\n\n"
            "2\n00:00:03.000 --> 00:00:04.000\nSecond\n"
        )
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0].source, "Hello\nworld")
        self.assertEqual(cues[1].start_ms, 3000)

    def test_bilingual_serialization(self) -> None:
        cue = SubtitleCue(1, 0, 1000, "Hello", "你好")
        content = serialize_srt([cue], "bilingual")
        self.assertIn("Hello\n你好", content)
        self.assertTrue(content.endswith("\n"))


class OcrMergeTests(unittest.TestCase):
    def test_scene_device_uses_cuda_when_available(self) -> None:
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_name", return_value="Test GPU"),
        ):
            self.assertEqual(resolve_scene_ocr_device("auto"), (True, "Test GPU"))

    def test_forced_gpu_reports_unavailable_cuda(self) -> None:
        with (
            mock.patch("torch.cuda.is_available", return_value=False),
            self.assertRaisesRegex(MediaToolError, "CUDA"),
        ):
            resolve_scene_ocr_device("gpu")

    def test_ocr_text_flattens_lines_and_slash_separators(self) -> None:
        self.assertEqual(
            _clean_ocr_text("Did You wait /\nfor me to wake \\ up?"),
            "Did You wait for me to wake up?",
        )

    def test_filters_low_confidence_tesseract_noise(self) -> None:
        tsv = (
            "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
            "5\t1\t1\t1\t1\t1\t0\t0\t10\t10\t96.1\tHello\n"
            "5\t1\t1\t1\t1\t2\t12\t0\t10\t10\t91.0\tworld\n"
            "5\t1\t1\t1\t2\t1\t0\t20\t10\t10\t12.0\t///\n"
        )
        self.assertEqual(_parse_tesseract_tsv(tsv), "Hello world")

    def test_sparse_parser_keeps_a_line_with_one_uncertain_word(self) -> None:
        tsv = (
            "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
            "5\t1\t1\t1\t1\t1\t0\t0\t100\t20\t17.4\tDifferent\n"
            "5\t1\t1\t1\t1\t2\t105\t0\t80\t20\t96.8\tceiling?\n"
            "5\t1\t2\t1\t1\t1\t0\t40\t30\t10\t66.0\thal\n"
            "5\t1\t3\t1\t1\t1\t0\t80\t10\t20\t93.5\tI\n"
            "5\t1\t3\t1\t1\t2\t20\t80\t60\t20\t96.5\tbuilt\n"
        )
        self.assertEqual(
            _parse_tesseract_tsv(tsv, sparse=True),
            "Different ceiling? I built",
        )

    def test_sparse_preprocessing_reports_missing_opencv(self) -> None:
        original_import = __import__

        def import_without_cv2(name: str, *args: object, **kwargs: object) -> object:
            if name == "cv2":
                raise ImportError("not installed")
            return original_import(name, *args, **kwargs)

        with (
            mock.patch("builtins.__import__", side_effect=import_without_cv2),
            self.assertRaisesRegex(MediaToolError, "OpenCV"),
        ):
            prepare_sparse_text_image("unused.png")

    def test_sparse_preprocessing_supports_a_unicode_path(self) -> None:
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("OpenCV is not installed")
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory_name:
            unicode_directory = Path(directory_name) / "中文路径"
            unicode_directory.mkdir()
            source = unicode_directory / "frame_0000001.jpg"
            source_image = np.full((120, 240, 3), 255, dtype=np.uint8)
            cv2.putText(
                source_image,
                "English text",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 0),
                2,
            )
            encoded, image_bytes = cv2.imencode(".jpg", source_image)
            self.assertTrue(encoded)
            source.write_bytes(image_bytes.tobytes())

            with mock.patch(
                "subtitle_studio.recognition._detect_text_regions",
                return_value=None,
            ):
                output = prepare_sparse_text_image(source)

            self.assertTrue(output.exists())
            decoded = cv2.imdecode(
                np.frombuffer(output.read_bytes(), dtype=np.uint8),
                cv2.IMREAD_GRAYSCALE,
            )
            self.assertIsNotNone(decoded)

    def test_tesseract_receives_image_bytes_instead_of_a_unicode_path(self) -> None:
        tsv = (
            "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
            "5\t1\t1\t1\t1\t1\t0\t0\t20\t10\t96.0\tHello\n"
        )
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory_name:
            source = Path(directory_name) / "中文画面.jpg"
            source.write_bytes(b"image bytes")
            completed = mock.Mock(
                returncode=0,
                stdout=tsv.encode("utf-8"),
                stderr=b"",
            )
            with (
                mock.patch(
                    "subtitle_studio.recognition.resolve_tool",
                    return_value="tesseract.exe",
                ),
                mock.patch(
                    "subtitle_studio.recognition.subprocess.run",
                    return_value=completed,
                ) as run,
            ):
                result = recognize_tesseract(source, "tesseract", "eng")

        self.assertEqual(result, "Hello")
        command = run.call_args.args[0]
        self.assertEqual(command[1], "stdin")
        self.assertEqual(run.call_args.kwargs["input"], b"image bytes")

    def test_scene_results_filter_low_confidence_and_symbol_noise(self) -> None:
        box1 = [[0, 10], [100, 10], [100, 30], [0, 30]]
        box2 = [[0, 40], [100, 40], [100, 60], [0, 60]]
        box3 = [[0, 70], [100, 70], [100, 90], [0, 90]]
        result = _filter_scene_ocr_results(
            [
                (box2, "Oh, that's right ,", 0.79),
                (box1, "Different ceiling?", 0.80),
                (box3, "// @ 5 1 1", 0.95),
                (box3, "ae / sf / 5 1 1 4 4 3062", 0.95),
                (box3, "background shape", 0.41),
            ]
        )
        self.assertEqual(result, "Different ceiling? Oh, that's right,")

    def test_merges_similar_consecutive_frames(self) -> None:
        cues = merge_ocr_samples(
            [(0, "Hello world"), (1000, "Hello world!"), (2000, ""), (3000, "A new line")],
            interval_ms=1000,
        )
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0].start_ms, 0)
        self.assertEqual(cues[0].end_ms, 2000)
        self.assertEqual(cues[1].start_ms, 3000)

    def test_fullscreen_confirmation_discards_single_frame_noise(self) -> None:
        cues = merge_ocr_samples(
            [
                (0, "real words on screen"),
                (1000, "real words on screen!"),
                (2000, "x 4 / 55 random 1920"),
                (3000, "another / different / noise"),
                (4000, ""),
            ],
            1000,
            similarity_threshold=0.68,
            require_confirmation=True,
        )
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0].source, "real words on screen!")
        self.assertEqual((cues[0].start_ms, cues[0].end_ms), (0, 2000))

    def test_fullscreen_confirmation_discards_an_unconfirmed_tail(self) -> None:
        cues = merge_ocr_samples(
            [(0, "first random result"), (1000, "second unrelated result")],
            1000,
            similarity_threshold=0.68,
            require_confirmation=True,
        )
        self.assertEqual(cues, [])

    def test_fullscreen_pipeline_uses_scene_text_and_keeps_a_single_frame(self) -> None:
        with (
            mock.patch(
                "subtitle_studio.recognition.recognize_scene_text",
                side_effect=["Visible English text", ""],
            ) as scene,
            mock.patch(
                "subtitle_studio.recognition.prepare_sparse_text_image"
            ) as prepare,
            mock.patch("subtitle_studio.recognition.recognize_tesseract") as tesseract,
        ):
            cues = recognize_ocr_frames(
                [Path("frame1.jpg"), Path("frame2.jpg")],
                1.0,
                "tesseract",
                Event(),
                lambda *_args: None,
                tesseract_path="tesseract",
                ocr_language="eng",
                vision_base_url="",
                vision_api_key="",
                vision_model="",
                ocr_scope="fullscreen",
            )

        self.assertEqual(scene.call_count, 2)
        prepare.assert_not_called()
        tesseract.assert_not_called()
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0].source, "Visible English text")

    def test_fullscreen_tesseract_fallback_requires_confirmation(self) -> None:
        with (
            mock.patch(
                "subtitle_studio.recognition.recognize_scene_text",
                return_value=None,
            ),
            mock.patch(
                "subtitle_studio.recognition.prepare_sparse_text_image",
                side_effect=lambda path: path,
            ),
            mock.patch(
                "subtitle_studio.recognition.recognize_tesseract",
                side_effect=["random first noise", "unrelated second noise"],
            ),
        ):
            cues = recognize_ocr_frames(
                [Path("frame1.jpg"), Path("frame2.jpg")],
                1.0,
                "tesseract",
                Event(),
                lambda *_args: None,
                tesseract_path="tesseract",
                ocr_language="eng",
                vision_base_url="",
                vision_api_key="",
                vision_model="",
                ocr_scope="fullscreen",
            )

        self.assertEqual(cues, [])

    def test_easyocr_region_uses_scene_text_without_fallback(self) -> None:
        with (
            mock.patch(
                "subtitle_studio.recognition.recognize_scene_text",
                return_value="Subtitle text",
            ) as scene,
            mock.patch(
                "subtitle_studio.recognition.prepare_sparse_text_image"
            ) as prepare,
            mock.patch("subtitle_studio.recognition.recognize_tesseract") as tesseract,
        ):
            cues = recognize_ocr_frames(
                [Path("frame1.jpg")],
                1.0,
                "easyocr",
                Event(),
                lambda *_args: None,
                tesseract_path="tesseract",
                ocr_language="eng",
                vision_base_url="",
                vision_api_key="",
                vision_model="",
                ocr_scope="region",
            )

        scene.assert_called_once()
        prepare.assert_not_called()
        tesseract.assert_not_called()
        self.assertEqual(cues[0].source, "Subtitle text")

    def test_easyocr_region_falls_back_to_tesseract_block(self) -> None:
        with (
            mock.patch(
                "subtitle_studio.recognition.recognize_scene_text",
                return_value=None,
            ) as scene,
            mock.patch(
                "subtitle_studio.recognition.prepare_sparse_text_image",
                side_effect=lambda path, upscale=1: path,
            ) as prepare,
            mock.patch(
                "subtitle_studio.recognition.recognize_tesseract",
                return_value="Subtitle text",
            ) as tesseract,
        ):
            cues = recognize_ocr_frames(
                [Path("frame1.jpg")],
                1.0,
                "easyocr",
                Event(),
                lambda *_args: None,
                tesseract_path="tesseract",
                ocr_language="eng",
                vision_base_url="",
                vision_api_key="",
                vision_model="",
                ocr_scope="region",
            )

        scene.assert_called_once()
        prepare.assert_called_once_with(Path("frame1.jpg"), upscale=1)
        tesseract.assert_called_once()
        self.assertEqual(cues[0].source, "Subtitle text")

    def test_easyocr_fullscreen_uses_scene_text_without_fallback(self) -> None:
        with (
            mock.patch(
                "subtitle_studio.recognition.recognize_scene_text",
                side_effect=["Visible English text", ""],
            ) as scene,
            mock.patch(
                "subtitle_studio.recognition.prepare_sparse_text_image"
            ) as prepare,
            mock.patch("subtitle_studio.recognition.recognize_tesseract") as tesseract,
        ):
            cues = recognize_ocr_frames(
                [Path("frame1.jpg"), Path("frame2.jpg")],
                1.0,
                "easyocr",
                Event(),
                lambda *_args: None,
                tesseract_path="tesseract",
                ocr_language="eng",
                vision_base_url="",
                vision_api_key="",
                vision_model="",
                ocr_scope="fullscreen",
            )

        self.assertEqual(scene.call_count, 2)
        prepare.assert_not_called()
        tesseract.assert_not_called()
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0].source, "Visible English text")

    def test_ignores_noise(self) -> None:
        self.assertEqual(merge_ocr_samples([(0, "-"), (1000, " ")], 1000), [])

    def test_vision_response_discards_model_descriptions_of_empty_frames(self) -> None:
        self.assertEqual(
            _clean_vision_response("The image does not contain any visible subtitle."),
            "",
        )
        self.assertEqual(_clean_vision_response("Come on, open up."), "Come on, open up.")

    def test_vision_batch_response_parses_json_in_input_order(self) -> None:
        self.assertEqual(
            _parse_vision_batch_response(
                '```json\n["First subtitle", "", "Third subtitle"]\n```',
                3,
            ),
            ["First subtitle", "", "Third subtitle"],
        )

    def test_vision_batch_response_normalizes_empty_markers(self) -> None:
        self.assertEqual(
            _parse_vision_batch_response('["EMPTY", "No subtitle", null]', 3),
            ["", "", ""],
        )

    def test_vision_batch_response_accepts_numbered_text_fallback(self) -> None:
        self.assertEqual(
            _parse_vision_batch_response("1: First subtitle\n2: EMPTY", 2),
            ["First subtitle", ""],
        )

    def test_vision_batch_response_rejects_a_wrong_result_count(self) -> None:
        with self.assertRaisesRegex(ApiError, "期望 2 项，收到 1 项"):
            _parse_vision_batch_response('["Only one"]', 2)

    def test_smart_vision_skips_keyframes_without_local_text_regions(self) -> None:
        segments = [
            VisualFrameSegment(0, 1, Path("blank0.jpg")),
            VisualFrameSegment(1, 2, Path("subtitle.jpg")),
            VisualFrameSegment(2, 3, Path("blank1.jpg")),
        ]
        with (
            mock.patch("subtitle_studio.recognition.segment_visual_frames", return_value=segments),
            mock.patch(
                "subtitle_studio.recognition._local_text_presence",
                side_effect=[False, True, False],
            ),
            mock.patch(
                "subtitle_studio.recognition.recognize_vision",
                return_value="Visible subtitle",
            ) as vision,
        ):
            cues = recognize_smart_vision_frames(
                [Path("frame0.jpg")],
                1.0,
                Event(),
                lambda *_args: None,
                base_url="https://example.com/v1",
                api_key="key",
                model="vision-model",
            )

        vision.assert_called_once()
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0].source, "Visible subtitle")

    def test_visual_segments_choose_the_sharpest_keyframe(self) -> None:
        frames = [Path("frame0.jpg"), Path("frame1.jpg"), Path("frame2.jpg"), Path("frame3.jpg")]
        features = [("gray0", "edge0", 1.0), ("gray1", "edge1", 4.0)]
        features += [("gray2", "edge2", 2.0), ("gray3", "edge3", 3.0)]
        with (
            mock.patch("subtitle_studio.media._visual_frame_features", side_effect=features),
            mock.patch(
                "subtitle_studio.media._visual_feature_similarity",
                side_effect=[0.95, 0.20, 0.95],
            ),
        ):
            segments = segment_visual_frames(frames)

        self.assertEqual(
            segments,
            [
                VisualFrameSegment(0, 2, frames[1]),
                VisualFrameSegment(2, 4, frames[3]),
            ],
        )

    def test_smart_vision_batches_segments_and_merges_same_text(self) -> None:
        segments = [
            VisualFrameSegment(0, 2, Path("key0.jpg")),
            VisualFrameSegment(2, 4, Path("key1.jpg")),
        ]
        with (
            mock.patch("subtitle_studio.recognition.segment_visual_frames", return_value=segments),
            mock.patch(
                "subtitle_studio.recognition.recognize_vision_batch",
                return_value=["Come on, open up.", "Come on, open up."],
            ) as vision_batch,
        ):
            cues = recognize_smart_vision_frames(
                [Path("frame0.jpg"), Path("frame1.jpg")],
                1.0,
                Event(),
                lambda *_args: None,
                base_url="https://example.com/v1",
                api_key="key",
                model="vision-model",
            )

        vision_batch.assert_called_once()
        self.assertEqual(
            vision_batch.call_args.args[0],
            [Path("key0.jpg"), Path("key1.jpg")],
        )
        self.assertEqual(len(cues), 1)
        self.assertEqual((cues[0].start_ms, cues[0].end_ms), (0, 4000))

    def test_smart_vision_discards_empty_model_results(self) -> None:
        segments = [
            VisualFrameSegment(0, 1, Path("blank.jpg")),
            VisualFrameSegment(1, 2, Path("subtitle.jpg")),
        ]
        with (
            mock.patch("subtitle_studio.recognition.segment_visual_frames", return_value=segments),
            mock.patch(
                "subtitle_studio.recognition.recognize_vision_batch",
                return_value=["", "Visible subtitle"],
            ),
        ):
            cues = recognize_smart_vision_frames(
                [Path("frame0.jpg")],
                1.0,
                Event(),
                lambda *_args: None,
                base_url="https://example.com/v1",
                api_key="key",
                model="vision-model",
            )

        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0].source, "Visible subtitle")
        self.assertEqual(cues[0].start_ms, 1000)

    def test_smart_vision_splits_seven_keyframes_into_two_batches(self) -> None:
        segments = [
            VisualFrameSegment(index, index + 1, Path(f"key{index}.jpg"))
            for index in range(7)
        ]

        def recognize_batch(
            image_paths: list[Path], *_args: object, **_kwargs: object
        ) -> list[str]:
            return [path.stem for path in image_paths]

        with (
            mock.patch("subtitle_studio.recognition.segment_visual_frames", return_value=segments),
            mock.patch("subtitle_studio.recognition._local_text_presence", return_value=True),
            mock.patch(
                "subtitle_studio.recognition.recognize_vision_batch",
                side_effect=recognize_batch,
            ) as vision_batch,
        ):
            recognize_smart_vision_frames(
                [Path("frame.jpg")],
                1.0,
                Event(),
                lambda *_args: None,
                base_url="https://example.com/v1",
                api_key="key",
                model="vision-model",
            )

        self.assertEqual(vision_batch.call_count, 2)
        self.assertCountEqual(
            [len(call.args[0]) for call in vision_batch.call_args_list],
            [5, 2],
        )

    def test_smart_vision_preserves_timeline_when_batches_finish_out_of_order(self) -> None:
        segments = [
            VisualFrameSegment(index, index + 1, Path(f"key{index}.jpg"))
            for index in range(7)
        ]
        second_batch_finished = Event()

        def recognize_batch(
            image_paths: list[Path], *_args: object, **_kwargs: object
        ) -> list[str]:
            if len(image_paths) == 5:
                self.assertTrue(second_batch_finished.wait(timeout=2))
                return ["First subtitle", "", "", "", ""]
            second_batch_finished.set()
            return ["", "Last subtitle"]

        with (
            mock.patch("subtitle_studio.recognition.segment_visual_frames", return_value=segments),
            mock.patch("subtitle_studio.recognition._local_text_presence", return_value=True),
            mock.patch(
                "subtitle_studio.recognition.recognize_vision_batch",
                side_effect=recognize_batch,
            ),
        ):
            cues = recognize_smart_vision_frames(
                [Path("frame.jpg")],
                1.0,
                Event(),
                lambda *_args: None,
                base_url="https://example.com/v1",
                api_key="key",
                model="vision-model",
            )

        self.assertEqual([cue.source for cue in cues], ["First subtitle", "Last subtitle"])
        self.assertEqual([cue.start_ms for cue in cues], [0, 6000])

    def test_vision_retry_retries_rate_limit(self) -> None:
        event = mock.Mock()
        event.is_set.return_value = False
        event.wait.return_value = False
        with mock.patch(
            "subtitle_studio.recognition.recognize_vision",
            side_effect=[ApiError("HTTP 429: rate limited"), "Recovered text"],
        ) as vision:
            text = _recognize_vision_with_retry(
                Path("frame.jpg"),
                "https://example.com/v1",
                "key",
                "model",
                event,
                retry_delay_seconds=0,
            )

        self.assertEqual(text, "Recovered text")
        self.assertEqual(vision.call_count, 2)

    def test_vision_batch_retry_retries_rate_limit(self) -> None:
        event = mock.Mock()
        event.is_set.return_value = False
        event.wait.return_value = False
        with mock.patch(
            "subtitle_studio.recognition.recognize_vision_batch",
            side_effect=[ApiError("HTTP 429: rate limited"), ["Recovered text", ""]],
        ) as vision_batch:
            texts = _recognize_vision_batch_with_retry(
                [Path("frame0.jpg"), Path("frame1.jpg")],
                "https://example.com/v1",
                "key",
                "model",
                event,
                retry_delay_seconds=0,
            )

        self.assertEqual(texts, ["Recovered text", ""])
        self.assertEqual(vision_batch.call_count, 2)

    def test_vision_batch_retry_honors_cancellation_during_backoff(self) -> None:
        event = mock.Mock()
        event.is_set.return_value = False
        event.wait.return_value = True
        with (
            mock.patch(
                "subtitle_studio.recognition.recognize_vision_batch",
                side_effect=ApiError("HTTP 429: rate limited"),
            ) as vision_batch,
            self.assertRaisesRegex(MediaToolError, "取消"),
        ):
            _recognize_vision_batch_with_retry(
                [Path("frame.jpg")],
                "https://example.com/v1",
                "key",
                "model",
                event,
                retry_delay_seconds=0,
            )

        vision_batch.assert_called_once()

    def test_smart_vision_honors_cancellation(self) -> None:
        event = Event()
        event.set()
        with self.assertRaisesRegex(MediaToolError, "取消"):
            recognize_smart_vision_frames(
                [Path("frame.jpg")],
                1.0,
                event,
                lambda *_args: None,
                base_url="https://example.com/v1",
                api_key="key",
                model="vision-model",
            )


class StorageTests(unittest.TestCase):
    def test_translation_cache_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            cache = TranslationCache(Path(directory) / "cache.db")
            key = cache.key("hello", "English", "Chinese", "model")
            self.assertIsNone(cache.get(key))
            cache.put(key, "你好")
            self.assertEqual(cache.get(key), "你好")

    def test_secret_roundtrip(self) -> None:
        protected = protect_secret("secret-value")
        self.assertEqual(unprotect_secret(protected), "secret-value")
        if protected.startswith("dpapi:"):
            self.assertNotIn("secret-value", protected)


class ConfigTests(unittest.TestCase):
    def _load_values(self, directory: Path, values: dict[str, object]) -> AppConfig:
        path = directory / "config.json"
        path.write_text(json.dumps(values), encoding="utf-8")
        with (
            mock.patch.object(config_module, "APP_DIR", directory),
            mock.patch.object(config_module, "CONFIG_PATH", path),
        ):
            return config_module.load_config()

    def _load_from(self, directory: Path, config: AppConfig) -> AppConfig:
        return self._load_values(
            directory,
            {
                "ocr_scope": config.ocr_scope,
                "ocr_region_x": config.ocr_region_x,
                "ocr_region_y": config.ocr_region_y,
                "ocr_region_width": config.ocr_region_width,
                "ocr_region_height": config.ocr_region_height,
            },
        )

    def test_fullscreen_scope_preserves_full_frame_region(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory_name:
            loaded = self._load_from(
                Path(directory_name),
                AppConfig(
                    ocr_scope="fullscreen",
                    ocr_region_x=0.0,
                    ocr_region_y=0.0,
                    ocr_region_width=1.0,
                    ocr_region_height=1.0,
                ),
            )
        self.assertEqual(loaded.ocr_scope, "fullscreen")
        self.assertEqual((loaded.ocr_region_width, loaded.ocr_region_height), (1.0, 1.0))

    def test_region_scope_resets_an_oversized_region(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory_name:
            loaded = self._load_from(
                Path(directory_name),
                AppConfig(
                    ocr_scope="region",
                    ocr_region_x=0.0,
                    ocr_region_y=0.0,
                    ocr_region_width=1.0,
                    ocr_region_height=1.0,
                ),
            )
        self.assertEqual(loaded.ocr_scope, "region")
        self.assertEqual((loaded.ocr_region_width, loaded.ocr_region_height), (0.90, 0.30))

    def test_legacy_nearly_full_frame_region_migrates_to_fullscreen(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory_name:
            loaded = self._load_values(
                Path(directory_name),
                {
                    "ocr_region_x": 0.006,
                    "ocr_region_y": 0.011,
                    "ocr_region_width": 0.994,
                    "ocr_region_height": 0.989,
                },
            )
        self.assertEqual(loaded.ocr_scope, "fullscreen")
        self.assertEqual(
            (
                loaded.ocr_region_x,
                loaded.ocr_region_y,
                loaded.ocr_region_width,
                loaded.ocr_region_height,
            ),
            (0.0, 0.0, 1.0, 1.0),
        )


    def test_legacy_vision_engine_migrates_to_pure_vision_mode(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory_name:
            loaded = self._load_values(
                Path(directory_name),
                {"ocr_engine": "vision"},
            )
        self.assertEqual(loaded.ocr_mode, "vision")
        self.assertEqual(loaded.ocr_engine, "tesseract")


class ApiAndModelTests(unittest.TestCase):
    def test_glm_versioned_base_does_not_receive_an_extra_v1(self) -> None:
        self.assertEqual(
            api_url("https://open.bigmodel.cn/api/paas/v4", "chat/completions"),
            "https://open.bigmodel.cn/api/paas/v4/chat/completions",
        )
    def test_api_url_handles_versioned_base(self) -> None:
        self.assertEqual(
            api_url("https://example.com/v1/", "/chat/completions"),
            "https://example.com/v1/chat/completions",
        )
        self.assertEqual(
            api_url("https://example.com", "audio/transcriptions"),
            "https://example.com/v1/audio/transcriptions",
        )

    def test_image_subtitle_stream_is_not_text_extractable(self) -> None:
        stream = SubtitleStream(3, "hdmv_pgs_subtitle", "chi")
        self.assertFalse(stream.can_extract_as_text)
        self.assertIn("图像字幕", stream.display_name)


if __name__ == "__main__":
    unittest.main()
