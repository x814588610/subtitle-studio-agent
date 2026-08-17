from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from threading import Event
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .api import ApiError, chat_completion
from .models import SubtitleCue

ProgressCallback = Callable[[int, int, str], None]

LANGUAGE_HINTS = {
    "自动检测": "the detected source language",
    "简体中文": "Simplified Chinese",
    "繁体中文": "Traditional Chinese",
    "英语": "English",
    "日语": "Japanese",
    "韩语": "Korean",
    "西班牙语": "Spanish",
    "法语": "French",
    "德语": "German",
    "俄语": "Russian",
}


class TranslationCache:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS translations (
                    cache_key TEXT PRIMARY KEY,
                    translated TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    @staticmethod
    def key(text: str, source: str, target: str, model: str) -> str:
        raw = f"{text}\x00{source}\x00{target}\x00{model}".encode()
        return hashlib.sha256(raw).hexdigest()

    def get(self, key: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT translated FROM translations WHERE cache_key = ?",
                (key,),
            ).fetchone()
        return str(row[0]) if row else None

    def put(self, key: str, translated: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO translations(cache_key, translated) VALUES (?, ?)",
                (key, translated),
            )


def _extract_json_array(content: str) -> list:
    cleaned = content.strip().strip(chr(96)).strip()
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start < 0 or end <= start:
            raise ApiError("翻译接口未按要求返回 JSON 数据。") from None
        try:
            payload = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as error:
            raise ApiError("翻译结果格式错误，无法对应到字幕行。") from error
    if not isinstance(payload, list):
        raise ApiError("翻译结果不是字幕列表。")
    return payload


def _translate_batch(
    entries: list[tuple[int, str]],
    source_language: str,
    target_language: str,
    base_url: str,
    api_key: str,
    model: str,
    term_memory=None,
    feedback=None,               # 新增：审校意见，如 [{"id": 0, "problem": "..."}]
    previous_translations=None,  # 新增：旧译文，如 {0: "泰坦..."}
) -> dict[int, str]:
    source_hint = LANGUAGE_HINTS.get(source_language, source_language)
    target_hint = LANGUAGE_HINTS.get(target_language, target_language)

        # 第1步：收集本批原文里命中的术语，去重
    term_lines = []
    seen = set()

    if term_memory is not None:
        for _, text in entries:
            for line in term_memory.search_terms(text):
                if line not in seen:
                    seen.add(line)
                    term_lines.append(line)
    # 第2步：拼 system prompt，命中术语就追加约束
    system_content = (
        "You are a professional audiovisual subtitle translator. Translate "
        f"from {source_hint} to {target_hint}. Keep wording concise and natural. "
        "Preserve names, inline formatting, and line breaks where useful. "
        "Return only a valid JSON array with objects shaped exactly as "
        '{"id": number, "text": "translation"}. Do not add markdown.'
    )
        # 第2.5步：命中术语就追加约束
    if term_lines:
        system_content += (
            "\n\nUse these established term translations without exception:\n"
            + "\n".join("- " + line for line in term_lines)
            + "\n\nIf a term lists multiple meanings, "
            "choose the one that fits the sentence context."
        )
    if feedback and previous_translations:
        system_content += (
            "\n\nPrevious translations received review feedback. "
            "Revise them to fix the problems, keeping the JSON format."
        )
    # 第3步：构造请求并调用 API
    input_payload = [{"id": cue_index, "text": text} for cue_index, text in entries]
    user_content = json.dumps(input_payload, ensure_ascii=False)
    if feedback and previous_translations:
            old_payload = [
                {"id": cue_index, "text": previous_translations.get(cue_index, "")}
                for cue_index, _ in entries
            ]
            user_content = (
                "Previous translations:\n"
                + json.dumps(old_payload, ensure_ascii=False)
                + "\n\nReview feedback:\n"
                + json.dumps(feedback, ensure_ascii=False)
                + "\n\nTranslate these source lines again:\n"
                + user_content
            )
    content = chat_completion(
        base_url,
        api_key,
        model,

        [
            {
                "role": "system",
                "content": system_content,
            },
            {
                "role": "user",
                "content": user_content,
            },
        ],
        temperature=0.1,
    )
    output: dict[int, str] = {}
    for item in _extract_json_array(content):
        if not isinstance(item, dict):
            continue
        try:
            cue_index = int(item["id"])
            text = str(item["text"]).strip()
        except (KeyError, TypeError, ValueError):
            continue
        if text:
            output[cue_index] = text
    return output



def _review_batch(
    entries: list[tuple[int, str]],
    translations: dict[int, str],
    source_language: str,
    target_language: str,
    base_url: str,
    api_key: str,
    model: str,
    term_lines: list[str] | None = None,
    previous_feedback: list[dict] | None = None,
) -> list[dict]:
    source_hint = LANGUAGE_HINTS.get(source_language, source_language)
    target_hint = LANGUAGE_HINTS.get(target_language, target_language)

    # 审校的 system 规则：术语、忠实、通顺，只输出问题 JSON
    system_content = (
        "You are a professional audiovisual subtitle reviewer. "
        f"Source: {source_hint}, Target: {target_hint}. "
        "Check terminology compliance, faithfulness, and naturalness. "
        "Return only a JSON array of problems shaped as "
        '[{"id": number, "problem": "..."}], or [] if all good.'
    )
    if term_lines:
        system_content += (
            "\n\nTerm table:\n"
            + "\n".join("- " + line for line in term_lines)
            + "\n\nIf a term lists multiple meanings, "
            "check the translation uses the meaning that fits the context."
        )


    # 要审校的内容：原文 + 译文
    payload = [
        {"id": cue_index, "source": text, "translation": translations.get(cue_index, "")}
        for cue_index, text in entries
    ]
    user_content = json.dumps(payload, ensure_ascii=False)

     # 防抖动：第二轮把第一轮意见也放进去，要求别重复挑刺
    if previous_feedback:
        user_content = (
            "Previous round feedback (do not repeat it unless the issue persists):\n"
            + json.dumps(previous_feedback, ensure_ascii=False)
            + "\n\nNew translations:\n"
            + user_content
        )

    content = chat_completion(
        base_url,
        api_key,
        model,
        [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ],
        temperature=0,
    )
    try:
        issues = _extract_json_array(content)
    except ApiError:
        return []  # 审校失败就保守通过，不阻塞翻译
    return [item for item in issues if isinstance(item, dict) and "id" in item]

class ReviewState(TypedDict):
        entries: list[tuple[int, str]]      # 本批 (位置, 原文)
        translated: dict[int, str]          # 当前译文
        term_lines: list[str]               # 本批命中术语
        issues: list[dict]                  # 最新一轮审校意见
        previous_feedback: list[dict]       # 第一轮意见（第二轮审校防抖）
        round_no: int                       # 已翻译次数


def build_review_graph(
    base_url: str,
    api_key: str,
    model: str,
    source_language: str,
    target_language: str,
    term_memory,
    enable_review: bool = True,
    enable_term_memory: bool = True,
):


    # 节点1：收集本批术语
    def collect_terms(state: ReviewState) -> dict:
        if not enable_term_memory or term_memory is None:
            return {"term_lines": []}
        term_lines = []
        seen = set()
        for _, text in state["entries"]:
            for line in term_memory.search_terms(text):
                if line not in seen:
                    seen.add(line)
                    term_lines.append(line)
        return {"term_lines": term_lines}

        # 节点2：翻译（第一轮不带意见，修改轮带 feedback）
    def translate_node(state: ReviewState) -> dict:
        translated = _translate_batch(
            state["entries"],
            source_language,
            target_language,
            base_url,
            api_key,
            model,
            term_memory=term_memory,
            feedback=state["issues"] if state["round_no"] > 0 else None,
            previous_translations=state["translated"] if state["round_no"] > 0 else None,
        )
        return {"translated": translated, "round_no": state["round_no"] + 1}

        # 节点3：审校（第二轮把第一轮意见带回去防抖）
    def review_node(state: ReviewState) -> dict:
        if not enable_review:
            return {"issues": []}
        issues = _review_batch(
            state["entries"],
            state["translated"],
            source_language,
            target_language,
            base_url,
            api_key,
            model,
            term_lines=state["term_lines"],
            previous_feedback=state["previous_feedback"] or None,
        )
        update = {"issues": issues}
        if not state["previous_feedback"] and issues:
            update["previous_feedback"] = issues   # 记住第一轮意见
        return update

    # 分支：没问题或已翻 2 次就结束，否则回翻译节点
    def should_continue(state: ReviewState) -> str:
        if not state["issues"] or state["round_no"] >= 2:
            return "finish"
        return "translate"


        # 组装图：collect_terms → translate → review → (循环/结束)
    graph = StateGraph(ReviewState)
    graph.add_node("collect_terms", collect_terms)
    graph.add_node("translate", translate_node)
    graph.add_node("review", review_node)
    graph.add_edge(START, "collect_terms")
    graph.add_edge("collect_terms", "translate")
    graph.add_edge("translate", "review")
    graph.add_conditional_edges(
        "review", should_continue,
        {"translate": "translate", "finish": END},
    )
    return graph.compile()


def translate_cues(
    cues: list[SubtitleCue],
    *,
    source_language: str,
    target_language: str,
    base_url: str,
    api_key: str,
    model: str,
    batch_size: int,
    cache: TranslationCache,
    cancel_event: Event,
    progress: ProgressCallback,
    term_memory=None,
    enable_review: bool = True,
    enable_term_memory: bool = True,
) -> None:
    from .config import APP_DIR
    from .terms import TermMemory
    if enable_term_memory and term_memory is None:
        term_memory = TermMemory(APP_DIR / "terms")
    # term_memory = TermMemory(APP_DIR / "terms")
    review_app = build_review_graph(
        base_url, api_key, model, source_language, target_language,
        term_memory=term_memory,
        enable_review=enable_review,
        enable_term_memory=enable_term_memory,
    )




    if not api_key.strip():
        raise ApiError("请先在设置中填写翻译 API Key。")

    pending: list[tuple[int, str, str]] = []
    for position, cue in enumerate(cues):
        cache_key = cache.key(cue.source, source_language, target_language, model)
        cached = cache.get(cache_key)
        if cached is not None:
            cue.translation = cached
        else:
            pending.append((position, cue.source, cache_key))

    if not pending:
        progress(len(cues), len(cues), "已从本地缓存加载全部译文")
        return

    batch_size = max(1, min(50, int(batch_size)))
    completed = len(cues) - len(pending)
    for offset in range(0, len(pending), batch_size):
        if cancel_event.is_set():
            raise ApiError("任务已取消。")
        batch = pending[offset : offset + batch_size]
        progress(completed, len(cues), f"正在翻译 {completed + 1}-{completed + len(batch)}")
        # translated = _translate_batch(
        #     [(position, text) for position, text, _ in batch],
        #     source_language,
        #     target_language,
        #     base_url,
        #     api_key,
        #     model,
        #     term_memory=term_memory,
        # )
        result = review_app.invoke(
            {
                "entries": [(position, text) for position, text, _ in batch],
                "translated": {},
                "term_lines": [],
                "issues": [],
                "previous_feedback": [],
                "round_no": 0,
            }
        )
        translated = result["translated"]


        for position, _, cache_key in batch:
            result = translated.get(position)
            if not result:
                raise ApiError(f"第 {position + 1} 条字幕缺少翻译结果。")
            cues[position].translation = result
            cache.put(cache_key, result)
        completed += len(batch)
    progress(len(cues), len(cues), "翻译完成")
