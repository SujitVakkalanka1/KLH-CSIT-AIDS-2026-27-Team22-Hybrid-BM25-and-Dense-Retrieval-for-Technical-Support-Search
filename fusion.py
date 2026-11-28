#!/usr/bin/env python3
"""
Phase 3 (Part 1): 1-Indexed Reciprocal Rank Fusion (RRF) Merger
Fuses BM25 Top 50 and Dense Top 50 candidate lists using 1-indexed ranks:

    RRF_Score(d) = (1 / (k + rank_bm25) if in_bm25 else 0.0)
                 + (1 / (k + rank_dense) if in_dense else 0.0)

Default smoothing constant: k = 60 (configurable via function parameter).

Deterministic Tie-Breaking Rule:
    1. rrf_score descending
    2. min(rank_bm25, rank_dense) ascending
    3. article_id ascending
"""

from __future__ import annotations

from typing import Any

DEFAULT_RRF_K = 60
_INF_RANK = 10**9


def reciprocal_rank_fusion(
    bm25_results: list[dict[str, Any]],
    dense_results: list[dict[str, Any]],
    k: int = DEFAULT_RRF_K,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """
    Merges 1-indexed ranked candidate lists from BM25 and Dense retrieval via RRF.

    Parameters
    ----------
    bm25_results : list[dict]
        Ranked BM25 candidates (already filtered for score > 0.0) with keys
        'id', 'rank' (1-indexed), 'score', and 'article'.
    dense_results : list[dict]
        Ranked Dense candidates with keys 'id', 'rank' (1-indexed), 'score', and 'article'.
    k : int, default=60
        RRF smoothing constant.
    top_k : int | None, default=None
        Optional cap on number of fused results returned. If None, returns all
        unique union candidates sorted by RRF rank.

    Returns
    -------
    list[dict]
        Fused candidates with full provenance:
        'id', 'rank' (1-indexed), 'rrf_score', 'bm25_rank', 'bm25_score',
        'dense_rank', 'dense_score', and 'article'.
    """
    if k <= 0:
        raise ValueError(f"RRF smoothing constant k must be positive, got {k}")

    candidates: dict[str, dict[str, Any]] = {}

    for idx, item in enumerate(bm25_results, start=1):
        art_id = item["id"]
        rank_bm25 = int(item.get("rank", idx))
        if rank_bm25 < 1:
            raise ValueError(f"BM25 rank must be 1-indexed (>= 1), got {rank_bm25}")

        entry = candidates.setdefault(
            art_id,
            {
                "id": art_id,
                "bm25_rank": None,
                "bm25_score": None,
                "dense_rank": None,
                "dense_score": None,
                "article": item.get("article"),
            },
        )
        entry["bm25_rank"] = rank_bm25
        entry["bm25_score"] = round(float(item["score"]), 6)
        if entry["article"] is None and item.get("article") is not None:
            entry["article"] = item["article"]

    for idx, item in enumerate(dense_results, start=1):
        art_id = item["id"]
        rank_dense = int(item.get("rank", idx))
        if rank_dense < 1:
            raise ValueError(f"Dense rank must be 1-indexed (>= 1), got {rank_dense}")

        entry = candidates.setdefault(
            art_id,
            {
                "id": art_id,
                "bm25_rank": None,
                "bm25_score": None,
                "dense_rank": None,
                "dense_score": None,
                "article": item.get("article"),
            },
        )
        entry["dense_rank"] = rank_dense
        entry["dense_score"] = round(float(item["score"]), 6)
        if entry["article"] is None and item.get("article") is not None:
            entry["article"] = item["article"]

    scored_rows: list[tuple[tuple[float, int, str], dict[str, Any]]] = []
    for art_id, entry in candidates.items():
        r_b = entry["bm25_rank"]
        r_d = entry["dense_rank"]

        bm25_contrib = (1.0 / (k + r_b)) if r_b is not None else 0.0
        dense_contrib = (1.0 / (k + r_d)) if r_d is not None else 0.0
        exact_rrf = bm25_contrib + dense_contrib

        min_rank = min(
            r_b if r_b is not None else _INF_RANK,
            r_d if r_d is not None else _INF_RANK,
        )

        # Deterministic Tie-Breaking:
        # 1. rrf_score descending -> -exact_rrf
        # 2. min(rank_bm25, rank_dense) ascending -> min_rank
        # 3. article_id ascending -> art_id
        sort_key = (-exact_rrf, min_rank, art_id)

        entry["rrf_score"] = round(exact_rrf, 6)
        scored_rows.append((sort_key, entry))

    scored_rows.sort(key=lambda pair: pair[0])

    fused: list[dict[str, Any]] = []
    limit = len(scored_rows) if top_k is None else top_k
    for hybrid_rank, (_, entry) in enumerate(scored_rows[:limit], start=1):
        fused.append(
            {
                "id": entry["id"],
                "rank": hybrid_rank,
                "rrf_score": entry["rrf_score"],
                "bm25_rank": entry["bm25_rank"],
                "bm25_score": entry["bm25_score"],
                "dense_rank": entry["dense_rank"],
                "dense_score": entry["dense_score"],
                "article": entry["article"],
            }
        )
    return fused


def _run_worked_example_tests() -> None:
    print("=" * 78)
    print("PHASE 3 (fusion.py) VERIFICATION: WORKED EXAMPLE B & TIE-BREAKING RULES")
    print("=" * 78)

    # Worked Example B:
    # KB-012: rank #2 in BM25, rank #4 in Dense -> 1/62 + 1/64 = 0.031754
    # KB-099: absent in BM25, rank #1 in Dense  -> 0 + 1/61    = 0.016393
    bm25_mock = [
        {"id": "KB-001", "rank": 1, "score": 14.2, "article": {"id": "KB-001"}},
        {"id": "KB-012", "rank": 2, "score": 11.8, "article": {"id": "KB-012"}},
    ]
    dense_mock = [
        {"id": "KB-099", "rank": 1, "score": 0.89, "article": {"id": "KB-099"}},
        {"id": "KB-050", "rank": 2, "score": 0.81, "article": {"id": "KB-050"}},
        {"id": "KB-051", "rank": 3, "score": 0.77, "article": {"id": "KB-051"}},
        {"id": "KB-012", "rank": 4, "score": 0.74, "article": {"id": "KB-012"}},
    ]

    fused = reciprocal_rank_fusion(bm25_mock, dense_mock, k=60)
    assert fused[0]["id"] == "KB-012", f"Expected KB-012 at #1, got {fused[0]['id']}"
    assert abs(fused[0]["rrf_score"] - (1 / 62 + 1 / 64)) < 1e-6
    assert fused[0]["bm25_rank"] == 2 and fused[0]["dense_rank"] == 4

    # Tie-breaking test:
    # KB-001 (BM25 #1, Dense None) and KB-099 (BM25 None, Dense #1) have identical RRF = 1/61
    # and identical min_rank = 1 -> article_id ascending picks KB-001 (#2) before KB-099 (#3).
    assert fused[1]["id"] == "KB-001" and fused[2]["id"] == "KB-099"

    for row in fused:
        b_rank_str = f"#{row['bm25_rank']}" if row["bm25_rank"] is not None else "—"
        b_score_str = f"{row['bm25_score']:.4f}" if row["bm25_score"] is not None else "—"
        d_rank_str = f"#{row['dense_rank']}" if row["dense_rank"] is not None else "—"
        d_score_str = f"{row['dense_score']:.4f}" if row["dense_score"] is not None else "—"
        print(
            f"  #{row['rank']} {row['id']} | "
            f"BM25: {b_rank_str:>3} ({b_score_str}) | "
            f"Dense: {d_rank_str:>3} ({d_score_str}) | "
            f"RRF: {row['rrf_score']:.6f}"
        )

    # Tie-breaking test 2: same RRF score, different min_rank
    # Doc A: (BM25 #1, Dense #5) vs Doc B: (BM25 #3, Dense #3) — not equal, so test exact symmetry:
    # Doc Z: (BM25 #2, Dense None) vs Doc A: (BM25 None, Dense #2) -> same RRF & min_rank, A < Z
    tie_bm25 = [{"id": "KB-020", "rank": 2, "score": 5.0, "article": {"id": "KB-020"}}]
    tie_dense = [{"id": "KB-005", "rank": 2, "score": 0.5, "article": {"id": "KB-005"}}]
    tie_fused = reciprocal_rank_fusion(tie_bm25, tie_dense, k=60)
    assert [r["id"] for r in tie_fused] == ["KB-005", "KB-020"]

    print("Worked Example B & Deterministic Tie-Breaking: PASSED")
    print("=" * 78)


if __name__ == "__main__":
    _run_worked_example_tests()
