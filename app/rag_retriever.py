from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Optional
import numpy as np
from sentence_transformers import SentenceTransformer

from .config import MODEL_NAME
from .utils_text import normalize_bn

@dataclass
class RetrievalResult:
    found: bool
    score: float
    answer_bn: str
    matched_question_bn: str
    matched_id: str
    matched_topic_bn: str
    matched_difficulty_bn: str

class RAGRetriever:
    """
    Basic FAQ-RAG:
    - Retrieve best matching FAQ question using sentence embeddings + cosine similarity
    - Return the corresponding FAQ answer
    """
    def __init__(self) -> None:
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(MODEL_NAME)
        return self._model

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        normed = [normalize_bn(t) for t in texts]
        # normalize_embeddings=True lets us use dot-product as cosine similarity
        return self.model.encode(normed, convert_to_numpy=True, normalize_embeddings=True)

    def retrieve_best(self, faqs_subset: List[Dict], query_bn: str) -> RetrievalResult:
        if not faqs_subset:
            return RetrievalResult(False, 0.0, "", "", "", "", "")

        questions = [x.get("question_bn", "") for x in faqs_subset]
        mat = self.embed_texts(questions)

        qvec = self.embed_texts([query_bn])[0]
        scores = mat @ qvec  # cosine similarity because vectors are normalized

        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        best = faqs_subset[best_idx]

        return RetrievalResult(
            found=True,
            score=best_score,
            answer_bn=best.get("answer_bn", ""),
            matched_question_bn=best.get("question_bn", ""),
            matched_id=best.get("id", ""),
            matched_topic_bn=best.get("topic_bn", ""),
            matched_difficulty_bn=best.get("difficulty_bn", ""),
        )
