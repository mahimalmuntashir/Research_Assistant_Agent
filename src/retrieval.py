from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import settings
from .schemas import Paper


class PaperRetriever:
    def __init__(
        self,
        vectorizer_path: Path | None = None,
        matrix_path: Path | None = None,
    ) -> None:
        self.vectorizer_path = vectorizer_path or settings.vectorizer_path
        self.matrix_path = matrix_path or settings.matrix_path
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        self.paper_ids: List[str] = []

    def build(self, papers: Sequence[Paper]) -> None:
        if not papers:
            self.vectorizer = None
            self.matrix = None
            self.paper_ids = []
            return
        corpus = [self._paper_text(paper) for paper in papers]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=12000)
        self.matrix = self.vectorizer.fit_transform(corpus)
        self.paper_ids = [paper.paper_id for paper in papers]
        joblib.dump({"paper_ids": self.paper_ids, "vectorizer": self.vectorizer}, self.vectorizer_path)
        joblib.dump(self.matrix, self.matrix_path)

    def load(self) -> bool:
        if not self.vectorizer_path.exists() or not self.matrix_path.exists():
            return False
        payload = joblib.load(self.vectorizer_path)
        self.paper_ids = payload["paper_ids"]
        self.vectorizer = payload["vectorizer"]
        self.matrix = joblib.load(self.matrix_path)
        return True

    def search(self, query: str, papers: Sequence[Paper], top_k: int = 5) -> List[Tuple[Paper, float]]:
        if not papers:
            return []
        paper_map = {paper.paper_id: paper for paper in papers}
        if self.vectorizer is None or self.matrix is None or self.paper_ids != [p.paper_id for p in papers]:
            self.build(papers)
        assert self.vectorizer is not None
        assert self.matrix is not None
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix).flatten()
        ranked = sorted(
            ((paper_map[self.paper_ids[i]], float(score)) for i, score in enumerate(scores)),
            key=lambda item: item[1],
            reverse=True,
        )
        return [item for item in ranked[:top_k] if item[1] > 0.0]

    @staticmethod
    def search_texts(query: str, texts: Sequence[str], top_k: int = 5) -> List[Tuple[str, float]]:
        cleaned = [text.strip() for text in texts if text and text.strip()]
        if not cleaned:
            return []
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=12000)
        matrix = vectorizer.fit_transform(cleaned)
        query_vector = vectorizer.transform([query])
        scores = cosine_similarity(query_vector, matrix).flatten()
        ranked = sorted(((cleaned[i], float(score)) for i, score in enumerate(scores)), key=lambda item: item[1], reverse=True)
        return [item for item in ranked[:top_k] if item[1] > 0.0]

    @staticmethod
    def _paper_text(paper: Paper) -> str:
        base = f"{paper.title}. {paper.abstract}"
        if paper.full_text:
            return f"{base} {paper.full_text}"
        return base
