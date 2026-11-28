#!/usr/bin/env python3
"""
Phase 2: Dual Search Engine (BM25Okapi + Dense Sentence-Transformers) & Disk Caching
Implements:
  1. tech_tokenize(text: str) -> list[str]:
     Lowercases input, strips leading/trailing punctuation, and emits both intact
     compound tokens (e.g., 'e_auth_501', 'v2.4') and their split alphanumeric
     sub-parts on '_', '-', and '.' (e.g., ['e', 'auth', '501'], ['v2', '4']).
  2. Sparse BM25Okapi index over all 250 KB articles:
     Drops any candidate with score <= 0.0 and returns Top 50 with 1-indexed ranks.
  3. Dense Bi-Encoder index ('all-MiniLM-L6-v2') with normalize_embeddings=True:
     Caches normalized 384-d vectors to 'embeddings.npy' alongside a SHA-256 corpus
     checksum ('embeddings.meta.json') so subsequent loads finish in milliseconds.
     Computes dot-product cosine similarity and returns Top 50 with 1-indexed ranks.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# Matches alphanumeric tokens optionally joined by internal '_', '-', or '.'
# Automatically strips leading and trailing punctuation (e.g. 'v2.4.' -> 'v2.4', '(E_AUTH_501)' -> 'e_auth_501')
_COMPOUND_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_SUBPART_SPLIT_RE = re.compile(r"[._-]+")


def tech_tokenize(text: str) -> list[str]:
    """
    Compound + Sub-Part Technical Tokenizer.
    Rule:
      - Lowercase input
      - Strip leading/trailing punctuation ('501.' -> '501', 'v2.4.' -> 'v2.4')
      - Emit the intact compound token AND its split alphanumeric sub-parts on '_', '-', and '.'

    Worked Example:
      >>> tech_tokenize("Error E_AUTH_501 on v2.4.")
      ['error', 'e_auth_501', 'e', 'auth', '501', 'on', 'v2.4', 'v2', '4']
    """
    if not text:
        return []

    tokens: list[str] = []
    for match in _COMPOUND_TOKEN_RE.finditer(text.lower()):
        compound = match.group(0)
        tokens.append(compound)
        if "_" in compound or "-" in compound or "." in compound:
            sub_parts = [part for part in _SUBPART_SPLIT_RE.split(compound) if part]
            if len(sub_parts) > 1:
                tokens.extend(sub_parts)
    return tokens


def format_article_text(article: dict[str, Any]) -> str:
    """
    Combines the searchable fields of a KB article into a single indexing string.
    Note: 'trap_cluster' is intentionally excluded so cluster grouping labels never
    leak into retrieval scoring.
    """
    return (
        f"{article['title']} "
        f"{article['error_code']} "
        f"{article['product']} "
        f"{article['domain']} "
        f"{article['symptom']} "
        f"{article['resolution']}"
    )


def compute_corpus_checksum(articles: list[dict[str, Any]], model_name: str) -> str:
    """
    Computes a deterministic SHA-256 hash over the searchable text of all articles
    plus the embedding model name so cache invalidation happens automatically if
    any article text or model changes.
    """
    hasher = hashlib.sha256()
    hasher.update(model_name.encode("utf-8"))
    for art in articles:
        payload = f"{art['id']}|{format_article_text(art)}\n"
        hasher.update(payload.encode("utf-8"))
    return hasher.hexdigest()


class HybridRetriever:
    """
    Manages the in-memory BM25Okapi sparse index and the disk-cached
    SentenceTransformer ('all-MiniLM-L6-v2') dense vector index.
    """

    def __init__(
        self,
        dataset_path: str | Path = "dataset.json",
        embeddings_path: str | Path = "embeddings.npy",
        meta_path: str | Path = "embeddings.meta.json",
        model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        self.base_dir = Path(__file__).resolve().parent
        self.dataset_path = (
            Path(dataset_path)
            if Path(dataset_path).is_absolute()
            else self.base_dir / dataset_path
        )
        self.embeddings_path = (
            Path(embeddings_path)
            if Path(embeddings_path).is_absolute()
            else self.base_dir / embeddings_path
        )
        self.meta_path = (
            Path(meta_path)
            if Path(meta_path).is_absolute()
            else self.base_dir / meta_path
        )
        self.model_name = model_name

        # 1. Load corpus
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            self.articles: list[dict[str, Any]] = json.load(f)

        self.articles_by_id: dict[str, dict[str, Any]] = {
            art["id"]: art for art in self.articles
        }
        self.corpus_texts: list[str] = [
            format_article_text(art) for art in self.articles
        ]

        # 2. Build Sparse BM25Okapi index
        t0 = time.perf_counter()
        self.tokenized_corpus: list[list[str]] = [
            tech_tokenize(text) for text in self.corpus_texts
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        self.bm25_build_ms = (time.perf_counter() - t0) * 1000.0

        # 3. Load bi-encoder model and initialize or load cached embeddings.npy
        self.model = SentenceTransformer(self.model_name)
        self.loaded_from_cache = False
        self.embeddings_load_ms = 0.0
        self.corpus_checksum = compute_corpus_checksum(self.articles, self.model_name)
        self.embeddings = self._load_or_build_embeddings()

    def _load_or_build_embeddings(self) -> np.ndarray:
        """
        Loads normalized embeddings from disk if 'embeddings.npy' and 'embeddings.meta.json'
        match the current dataset SHA-256 checksum; otherwise encodes all 250 articles
        and writes both files to disk.
        """
        t0 = time.perf_counter()
        if self.embeddings_path.exists() and self.meta_path.exists():
            try:
                with open(self.meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if (
                    meta.get("checksum") == self.corpus_checksum
                    and meta.get("model_name") == self.model_name
                    and meta.get("num_articles") == len(self.articles)
                ):
                    matrix = np.load(self.embeddings_path)
                    if matrix.shape[0] == len(self.articles):
                        self.loaded_from_cache = True
                        self.embeddings_load_ms = (time.perf_counter() - t0) * 1000.0
                        return matrix.astype(np.float32, copy=False)
            except Exception:
                pass

        # Cache miss or checksum mismatch -> encode and persist
        matrix = self.model.encode(
            self.corpus_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)

        np.save(self.embeddings_path, matrix)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "checksum": self.corpus_checksum,
                    "model_name": self.model_name,
                    "num_articles": len(self.articles),
                    "embedding_dim": int(matrix.shape[1]),
                },
                f,
                indent=2,
            )

        self.loaded_from_cache = False
        self.embeddings_load_ms = (time.perf_counter() - t0) * 1000.0
        return matrix

    def search_bm25(self, query: str, top_k: int = 50) -> list[dict[str, Any]]:
        """
        Retrieves up to top_k candidates using BM25Okapi.
        CRITICAL RULE: Any BM25 candidate with score <= 0.0 is dropped immediately
        so zero-score documents never receive arbitrary ranks.
        Returns items with 1-indexed 'rank' and float 'score'.
        """
        query_tokens = tech_tokenize(query)
        if not query_tokens:
            return []

        raw_scores = self.bm25.get_scores(query_tokens)

        # Filter strictly for score > 0.0
        positive_indices = [
            idx for idx, s in enumerate(raw_scores) if float(s) > 0.0
        ]
        # Deterministic sort: score descending, then article ID ascending
        positive_indices.sort(
            key=lambda idx: (-float(raw_scores[idx]), self.articles[idx]["id"])
        )

        results: list[dict[str, Any]] = []
        for rank_idx, doc_idx in enumerate(positive_indices[:top_k], start=1):
            art = self.articles[doc_idx]
            results.append(
                {
                    "id": art["id"],
                    "rank": rank_idx,  # 1-indexed rank (1..50)
                    "score": round(float(raw_scores[doc_idx]), 6),
                    "article": art,
                }
            )
        return results

    def search_dense(self, query: str, top_k: int = 50) -> list[dict[str, Any]]:
        """
        Encodes the query with 'all-MiniLM-L6-v2' (normalize_embeddings=True) and
        computes dot-product cosine similarity against the normalized corpus matrix.
        Returns top_k candidates with 1-indexed 'rank' and float 'score'.
        """
        if not query or not query.strip():
            return []

        query_vec = self.model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)

        # Dot product of L2-normalized vectors equals cosine similarity (-1.0 to 1.0)
        cosine_scores = np.dot(self.embeddings, query_vec)

        all_indices = list(range(len(self.articles)))
        all_indices.sort(
            key=lambda idx: (-float(cosine_scores[idx]), self.articles[idx]["id"])
        )

        results: list[dict[str, Any]] = []
        for rank_idx, doc_idx in enumerate(all_indices[:top_k], start=1):
            art = self.articles[doc_idx]
            results.append(
                {
                    "id": art["id"],
                    "rank": rank_idx,  # 1-indexed rank (1..50)
                    "score": round(float(cosine_scores[doc_idx]), 6),
                    "article": art,
                }
            )
        return results


def _run_verification_smoke_tests() -> None:
    print("=" * 82)
    print("PHASE 2 VERIFICATION: TOKENIZER, BM25OKAPI, DENSE EMBEDDINGS & DISK CACHE")
    print("=" * 82)

    # 1. Verify Worked Example A tokenizer contract
    sample_input = "Error E_AUTH_501 on v2.4."
    expected_tokens = ["error", "e_auth_501", "e", "auth", "501", "on", "v2.4", "v2", "4"]
    actual_tokens = tech_tokenize(sample_input)
    print(f"Tokenizer Input   : {sample_input!r}")
    print(f"Tokenizer Output  : {actual_tokens}")
    assert actual_tokens == expected_tokens, (
        f"Tokenizer mismatch!\nExpected: {expected_tokens}\nActual:   {actual_tokens}"
    )
    print("Tokenizer Check   : PASSED (matches Worked Example A exactly)\n")

    # 2. Cold build (or cache check) + Warm disk cache reload verification
    retriever_first = HybridRetriever()
    print(
        f"Initial Load      : {len(retriever_first.articles)} articles | "
        f"shape={retriever_first.embeddings.shape} | "
        f"from_cache={retriever_first.loaded_from_cache} | "
        f"time={retriever_first.embeddings_load_ms:.2f} ms"
    )

    # Verify normalized vectors (L2 norm == 1.0)
    norms = np.linalg.norm(retriever_first.embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5), "Embeddings are not L2-normalized!"

    # Instantiate a second time to verify millisecond disk cache hit
    t_warm_start = time.perf_counter()
    retriever_warm = HybridRetriever()
    warm_cache_only_ms = retriever_warm.embeddings_load_ms
    assert retriever_warm.loaded_from_cache is True, "Expected second load to hit embeddings.npy cache!"
    print(
        f"Warm Cache Reload : from_cache={retriever_warm.loaded_from_cache} | "
        f"npy_load_time={warm_cache_only_ms:.2f} ms | "
        f"checksum={retriever_warm.corpus_checksum[:16]}...\n"
    )

    # 3. Test Queries demonstrating Sparse vs Dense behavior
    test_cases = [
        ("Exact Sibling Code Trap", "E_AUTH_501", "KB-001"),
        ("Partial Sub-Part Code", "auth 501 login loop", "KB-001"),
        ("Zero-Jargon Symptom", "how do I completely wipe my office router back to default out-of-the-box settings", "KB-022"),
        ("Zero-Overlap Token Check", "zzzz_xxxx_99999", None),
    ]

    for label, q_text, target_id in test_cases:
        bm25_res = retriever_warm.search_bm25(q_text, top_k=50)
        dense_res = retriever_warm.search_dense(q_text, top_k=50)

        print(f"[{label}] Query: {q_text!r} (Target: {target_id})")
        if bm25_res:
            top_b = bm25_res[0]
            target_b_rank = next((r["rank"] for r in bm25_res if r["id"] == target_id), None)
            print(
                f"  BM25  (returned {len(bm25_res):2d}/50): "
                f"#1={top_b['id']} ({top_b['article']['error_code']}, score={top_b['score']:.4f}) | "
                f"target_rank={target_b_rank}"
            )
        else:
            print("  BM25  (returned  0/50): [] (all zero-score docs dropped!)")

        if dense_res:
            top_d = dense_res[0]
            target_d_rank = next((r["rank"] for r in dense_res if r["id"] == target_id), None)
            print(
                f"  Dense (returned {len(dense_res):2d}/50): "
                f"#1={top_d['id']} ({top_d['article']['error_code']}, score={top_d['score']:.4f}) | "
                f"target_rank={target_d_rank}"
            )
        print("-" * 82)


if __name__ == "__main__":
    _run_verification_smoke_tests()
