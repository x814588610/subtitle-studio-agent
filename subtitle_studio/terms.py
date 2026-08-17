from __future__ import annotations

import os
import re
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")# 必须在 fastembed 导入前设置


import chromadb
from fastembed import TextEmbedding

INIT_TERMS = {
    "date": "约会/枣子",
    "blue": "蓝色/忧郁",
    "leg": "腿/开玩笑",
    "eren": "艾伦",
    "titan": "巨人",
    "colossal": "超大型",
    "wall": "墙",
    "armored": "铠之",
}


class TermMemory:
    def __init__(self, path: str | Path):
        self._client = chromadb.PersistentClient(path=str(path))
        self._col = self._client.get_or_create_collection(
            "terms", metadata={"hnsw:space": "cosine"}
        )
        self._model = None  # 懒加载：用到才加载向量模型
        self._seed_if_empty()

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            self._model = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5")
        return list(self._model.embed(texts))

    def _seed_if_empty(self) -> None:
        if self._col.count() == 0:
            words = list(INIT_TERMS.keys())
            self._col.add(
                ids=words,
                documents=words,
                metadatas=[{"meaning": INIT_TERMS[w]} for w in words],
                embeddings=self._embed(words),
            )

    def _semantic(self, text: str, top_k: int, threshold: float):
        result = self._col.query(
            query_embeddings=self._embed([text]), n_results=top_k
        )
        hits = []
        for i in range(len(result["ids"][0])):
            score = 1 - result["distances"][0][i]
            if score >= threshold:
                hits.append(
                    (score, result["documents"][0][i],
                     result["metadatas"][0][i]["meaning"])
                )
        return hits

    def lookup(self, word: str, threshold: float = 0.6) -> str:
        """查术语：先精确匹配，再语义近似；查不到就如实说明"""
        word = word.strip().lower()
        if not word:
            return "查无此词"
        exact = self._col.get(ids=[word])
        if exact["ids"]:
            return f"{word} = {exact['metadatas'][0]['meaning']}"
        hits = self._semantic(word, top_k=3, threshold=threshold)
        if hits:
            return "\n".join(
                f"{w} = {m}（相似度 {s:.3f}）" for s, w, m in hits
            )
        return f"查无此词：{word}"

    def search_terms(self, text: str) -> list[str]:
        """在一句话里找命中的术语（精确匹配，词典方式，不误报）。"""
        terms = dict(self.all_terms())
        words = set(re.findall(r"[a-z]+", text.lower()))
        return [f"{w} = {terms[w]}" for w in terms if w in words]

    def add_term(self, word: str, meaning: str) -> str:
        """收录新术语，永久保存到磁盘"""
        word = word.strip().lower()
        if not word or not meaning.strip():
            return "错误：单词和译名都不能为空"
        self._col.upsert(
            ids=[word],
            documents=[word],
            metadatas=[{"meaning": meaning.strip()}],
            embeddings=self._embed([word]),
        )
        return f"已收录术语：{word} = {meaning.strip()}"

    def all_terms(self) -> list[tuple[str, str]]:
        data = self._col.get()
        return list(zip(data["ids"], [m["meaning"] for m in data["metadatas"]], strict=True))