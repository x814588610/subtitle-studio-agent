from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest import mock

from subtitle_studio.models import SubtitleCue
from subtitle_studio.translation import (
    TranslationCache,
    _translate_batch,
    build_review_graph,
    translate_cues,
)


class FakeTermMemory:
    """假术语库：不连 Chroma，只按单词前缀返回固定术语。"""

    def __init__(self, lines: list[str]) -> None:
        self.lines = lines

    def search_terms(self, text: str) -> list[str]:
        return [
            line for line in self.lines
            if line.split(" -> ")[0] in text.lower()
        ]


class TranslateBatchTermTests(unittest.TestCase):
    def test_term_lines_are_injected_into_system_prompt(self) -> None:
        memory = FakeTermMemory(["titan -> 巨人"])
        captured: dict[str, str] = {}

        def fake_chat(base_url, api_key, model, messages, **kwargs) -> str:
            captured["system"] = messages[0]["content"]
            captured["user"] = messages[1]["content"]
            return '[{"id": 0, "text": "巨人来袭。"}]'

        with mock.patch(
            "subtitle_studio.translation.chat_completion",
            side_effect=fake_chat,
        ):
            result = _translate_batch(
                [(0, "The Titan is approaching.")],
                "英语", "简体中文", "url", "key", "model",
                term_memory=memory,
            )

        self.assertIn("titan -> 巨人", captured["system"])
        self.assertIn("choose the one that fits", captured["system"])
        self.assertEqual(
            json.loads(captured["user"]),
            [{"id": 0, "text": "The Titan is approaching."}],
        )
        self.assertEqual(result, {0: "巨人来袭。"})

    def test_without_term_memory_no_term_section(self) -> None:
        captured: dict[str, str] = {}

        def fake_chat(base_url, api_key, model, messages, **kwargs) -> str:
            captured["system"] = messages[0]["content"]
            return '[{"id": 0, "text": "巨人来袭。"}]'

        with mock.patch(
            "subtitle_studio.translation.chat_completion",
            side_effect=fake_chat,
        ):
            _translate_batch(
                [(0, "The Titan is approaching.")],
                "英语", "简体中文", "url", "key", "model",
            )

        self.assertNotIn("Use these established term translations", captured["system"])


class ReviewGraphSwitchTests(unittest.TestCase):
    def run_graph(self, enable_review: bool, enable_term: bool):
        calls = {"translate": 0, "review": 0, "search": 0}

        def fake_translate(*args, **kwargs):
            calls["translate"] += 1
            entries = args[0]
            return {pos: f"T{pos}" for pos, _ in entries}

        def fake_review(*args, **kwargs):
            calls["review"] += 1
            return []

        class Memory:
            def search_terms(self, text):
                calls["search"] += 1
                return ["titan -> 巨人"]

        with mock.patch(
            "subtitle_studio.translation._translate_batch",
            side_effect=fake_translate,
        ), mock.patch(
            "subtitle_studio.translation._review_batch",
            side_effect=fake_review,
        ):
            app = build_review_graph(
                "url", "key", "model", "英语", "简体中文", Memory(),
                enable_review=enable_review,
                enable_term_memory=enable_term,
            )
            state = app.invoke({
                "entries": [(0, "hello"), (1, "world")],
                "translated": {},
                "term_lines": [],
                "issues": [],
                "previous_feedback": [],
                "round_no": 0,
            })
        return state, calls

    def test_both_off(self) -> None:
        state, calls = self.run_graph(False, False)
        self.assertEqual(state["round_no"], 1)
        self.assertEqual(calls["review"], 0)
        self.assertEqual(calls["search"], 0)

    def test_terms_only(self) -> None:
        state, calls = self.run_graph(False, True)
        self.assertEqual(calls["review"], 0)
        self.assertEqual(calls["search"], 2)
        self.assertEqual(state["term_lines"], ["titan -> 巨人"])

    def test_review_only(self) -> None:
        state, calls = self.run_graph(True, False)
        self.assertEqual(calls["review"], 1)
        self.assertEqual(calls["search"], 0)

    def test_both_on(self) -> None:
        state, calls = self.run_graph(True, True)
        self.assertEqual(calls["review"], 1)
        self.assertEqual(calls["search"], 2)


class TranslateCuesTests(unittest.TestCase):
    def test_cached_lines_do_not_call_api(self) -> None:
        cues = [SubtitleCue(0, 0, 1000, "Hello", "已缓存译文")]
        with tempfile.TemporaryDirectory() as directory:
            cache = TranslationCache(Path(directory) / "t.db")
            key = cache.key("Hello", "英语", "简体中文", "model")
            cache.put(key, "已缓存译文")
            with mock.patch(
                "subtitle_studio.translation.chat_completion",
                return_value='[{"id": 0, "text": "不该调用"}]',
            ) as fake:
                translate_cues(
                    cues,
                    source_language="英语",
                    target_language="简体中文",
                    base_url="url",
                    api_key="key",
                    model="model",
                    batch_size=16,
                    cache=cache,
                    cancel_event=Event(),
                    progress=lambda done, total, msg: None,
                    enable_review=False,
                    enable_term_memory=False,
                )
                fake.assert_not_called()
        self.assertEqual(cues[0].translation, "已缓存译文")

    def test_uncached_lines_are_batched_and_written_back(self) -> None:
        cues = [
            SubtitleCue(0, 0, 1000, "One", ""),
            SubtitleCue(1, 2000, 3000, "Two", ""),
        ]
        calls: list = []

        def fake_chat(base_url, api_key, model, messages, **kwargs) -> str:
            calls.append(1)
            items = json.loads(messages[1]["content"])
            return json.dumps(
                [{"id": item["id"], "text": "T" + str(item["id"])} for item in items],
                ensure_ascii=False,
            )

        with tempfile.TemporaryDirectory() as directory:
            cache = TranslationCache(Path(directory) / "t.db")
            with mock.patch(
                "subtitle_studio.translation.chat_completion",
                side_effect=fake_chat,
            ):
                translate_cues(
                    cues,
                    source_language="英语",
                    target_language="简体中文",
                    base_url="url",
                    api_key="key",
                    model="model",
                    batch_size=1,
                    cache=cache,
                    cancel_event=Event(),
                    progress=lambda done, total, msg: None,
                    enable_review=False,
                    enable_term_memory=False,
                )
        self.assertEqual(len(calls), 2)  # 两条未缓存、批大小 1 → 调 2 次
        self.assertEqual(cues[0].translation, "T0")
        self.assertEqual(cues[1].translation, "T1")
