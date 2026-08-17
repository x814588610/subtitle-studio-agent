"""eval_regression.py —— 第6周 Day5：评估回归
固定考卷 + 程序判分 + 裁判打分 + 区分度检查
考生 = 生产同款的 LangGraph 翻译流水线（subtitle_studio.translation.translate_cues）

运行：py eval_regression.py
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from threading import Event

from subtitle_studio.api import ApiError, chat_completion
from subtitle_studio.config import AppConfig, load_config
from subtitle_studio.models import SubtitleCue
from subtitle_studio.translation import TranslationCache, translate_cues

# ========== 1. 固定考卷 ==========
# required：必须包含的词；required_any：至少包含一个；forbidden：禁止出现
EVAL_SET = [
    {
        "original": "I have a date tonight.",
        "required": ["约会"],
        "forbidden": ["枣", "日期"],
    },
    {
        "original": "I'm feeling blue today.",
        "required": ["忧郁"],
        "forbidden": ["蓝色"],
    },
    {
        "original": "Don't worry, I'm just pulling your leg.",
        "required_any": ["玩笑", "逗你", "闹着玩"],
        "forbidden": ["腿"],
    },
    {
        "original": "It cost me a fortune.",
        "required": ["花", "一大笔钱"],
        "forbidden": [],
    },
    {
        "original": "Zorblax is coming with us.",
        "required": [],
        "forbidden": [],
    },
]

# 考卷自带的术语表（临时隔离库，不碰生产术语库）
EXAM_TERMS = {
    "date": "约会/枣子",
    "blue": "蓝色/忧郁",
    "leg": "腿/开玩笑",
}
def _exam_term_memory():
    """建一个临时术语库给考卷专用：目录是临时目录，跑完不影响生产库"""
    from subtitle_studio.terms import TermMemory
    memory = TermMemory(Path(tempfile.mkdtemp(prefix="subtitle_studio_eval_terms_")) / "terms")
    for word, meaning in EXAM_TERMS.items():
        memory.add_term(word, meaning)
    return memory


def program_check(case: dict, translation: str) -> list[str]:
    """程序判分：代码写死的阅卷规则，返回问题列表，空列表 = 通过"""
    problems = []
    if not translation.strip():
        problems.append("译文为空")
        return problems
    for word in case.get("required", []):
        if word not in translation:
            problems.append(f"缺少关键词：{word}")
    any_words = case.get("required_any", [])
    if any_words and not any(word in translation for word in any_words):
        problems.append(f"至少需要出现一个：{'/'.join(any_words)}")
    for word in case.get("forbidden", []):
        if word in translation:
            problems.append(f"出现禁用词：{word}")
    return problems


# ========== 2. 裁判打分 ==========
JUDGE_SYSTEM = """你是字幕翻译质量评审员。请按以下评分卡给译文打分：
1. 忠实度：是否漏译、错译、加戏（0-10 分）
2. 通顺度：是否自然、像人说话，不像机翻（0-10 分）
3. 术语规范：是否遵守术语库译名（0-10 分）
4. 风格：是否口语化、符合字幕节奏（0-10 分）
只输出 JSON：
{"scores": {"忠实度": 8, "通顺度": 9, "术语规范": 10, "风格": 8},
 "comment": "一句话总评"}
分数是整数，严格按标准打分。"""


def _parse_json_object(content: str) -> dict:
    """从模型输出里抠出 JSON 对象；失败返回空 dict"""
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        result = json.loads(text)
        return result if isinstance(result, dict) else {}
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                result = json.loads(text[start : end + 1])
                return result if isinstance(result, dict) else {}
            except json.JSONDecodeError:
                pass
    return {}


def judge(original: str, translation: str, config: AppConfig) -> dict:
    """裁判打分：返回 {"scores": {...}, "comment": "..."}"""
    try:
        content = chat_completion(
            config.translation_base_url,
            config.translation_api_key,
            config.translation_model,
            [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": f"原文：{original}\n译文：{translation}"},
            ],
            temperature=0,
        )
        result = _parse_json_object(content)
        if not isinstance(result.get("scores"), dict):
            return {"scores": {}, "comment": "裁判返回格式错误"}
        return result
    except ApiError as error:
        return {"scores": {}, "comment": f"裁判调用失败：{error}"}


def judge_avg(result: dict) -> float:
    """四个分数求平均；没分返回 0"""
    scores = result.get("scores", {})
    if not scores:
        return 0.0
    return round(sum(float(value) for value in scores.values()) / len(scores), 1)


# ========== 3. 考生 ==========
def translate_one(original: str, config: AppConfig, term_memory) -> str:
    """用生产同款 translate_cues 翻译一条字幕，术语库由考卷自带"""
    cue = SubtitleCue(index=0, start_ms=0, end_ms=1000, source=original)
    cache_dir = Path(tempfile.mkdtemp(prefix="subtitle_studio_eval_"))
    cache = TranslationCache(cache_dir / "eval.db")
    translate_cues(
        [cue],
        source_language=config.source_language,
        target_language=config.target_language,
        base_url=config.translation_base_url,
        api_key=config.translation_api_key,
        model=config.translation_model,
        batch_size=1,
        cache=cache,
        cancel_event=Event(),
        progress=lambda done, total, message: print(f"    [{done}/{total}] {message}"),
        term_memory=term_memory,          # 新增：用考卷自带的术语库
    )
    return cue.translation





# ========== 4. 回归跑分 ==========
def run_regression(config: AppConfig, term_memory) -> None:
    print("=" * 50)
    print("回归测试：固定考卷 + 程序判分 + 裁判打分")
    print("=" * 50)
    results = []
    for i, case in enumerate(EVAL_SET, 1):
        print(f"第{i}条：{case['original']}")
        translation = translate_one(case["original"], config, term_memory)
        problems = program_check(case, translation)
        judge_result = judge(case["original"], translation, config)
        avg = judge_avg(judge_result)
        results.append({"ok": not problems, "avg": avg})
        print(f"  译文：{translation}")
        print(f"  程序判分：【{'通过' if not problems else '失败'}】"
              + ("；".join(problems) if problems else "规则全部命中"))
        print(f"  裁判打分：{avg} 分")
        print(f"  总评：{judge_result.get('comment', '')}")
        print()
    passed = sum(1 for r in results if r["ok"])
    avg_all = round(sum(r["avg"] for r in results) / len(results), 1)
    print(f"通过率：{passed}/{len(results)}")
    print(f"裁判平均分：{avg_all}")


# ========== 5. 区分度检查 ==========
DISCRIMINATION = [
    {
        "original": "I have a date tonight.",
        "good": "我今晚有个约会。",
        "bad": "我今晚带了些枣子。",
    },
    {
        "original": "Don't worry, I'm just pulling your leg.",
        "good": "别担心，我就是跟你开玩笑呢。",
        "bad": "别担心，我刚刚拉了一下你的腿。",
    },
    {
        "original": "It cost me a fortune.",
        "good": "这花了我一大笔钱。",
        "bad": "它花费了我一个运气。",
    },
]


def check_discrimination(config: AppConfig) -> None:
    print("=" * 50)
    print("裁判区分度：同一句原文，好译文 vs 坏译文")
    print("=" * 50)
    for item in DISCRIMINATION:
        good = judge_avg(judge(item["original"], item["good"], config))
        bad = judge_avg(judge(item["original"], item["bad"], config))
        diff = round(good - bad, 1)
        flag = "OK" if diff >= 1 else "可疑"
        print(f"原文：{item['original']}")
        print(f"  好译文 {good} 分：{item['good']}")
        print(f"  坏译文 {bad} 分：{item['bad']}")
        print(f"  分差 {diff} → {flag}")
        print()


def main() -> None:
    config = load_config()
    if not config.translation_api_key.strip():
        config.translation_api_key = os.getenv("DEEPSEEK_API_KEY", "")
    if not config.translation_api_key.strip():
        raise SystemExit("请先在设置中填写翻译 API Key，或设置 DEEPSEEK_API_KEY 环境变量。")
    term_memory = _exam_term_memory()
    run_regression(config, term_memory)
    check_discrimination(config)


if __name__ == "__main__":
    main()