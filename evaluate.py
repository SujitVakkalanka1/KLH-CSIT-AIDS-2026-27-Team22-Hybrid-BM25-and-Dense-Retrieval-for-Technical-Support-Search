#!/usr/bin/env python3
"""
Phase 3 (Part 2): Evaluation Scorecard Harness (Recall@5 & MRR@5)
Runs all 42 labeled evaluation queries from eval_queries.json across:
  - BM25 Only (Top 50 filtered for score > 0.0)
  - Dense Only (all-MiniLM-L6-v2 cosine similarity Top 50)
  - Hybrid RRF (1-indexed Reciprocal Rank Fusion, k = 60)

Reporting Rules:
  - Overall Recall@5 and MRR@5 are computed strictly over the 40 answerable queries
    (14 exact_code + 14 symptom + 12 mixed).
  - Per-category Recall@5 and MRR@5 are reported for exact_code, symptom, and mixed.
  - The 2 unanswerable queries (expected_id: null) are excluded from Recall@5 and
    MRR@5 averages and reported separately in 'unanswerable_report'.
  - Full per-query diagnostics for all 42 queries are exported to 'eval_results.json'
    to power the interactive Per-Query Evaluation Debugger in Phase 4.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from retriever import HybridRetriever

ANSWERABLE_CATEGORIES = ("exact_code", "symptom", "mixed")
EVAL_AT_K = 5
CANDIDATE_POOL_K = 50


def find_rank(results: list[dict[str, Any]], expected_id: str) -> int | None:
    """Returns 1-indexed rank of expected_id in results, or None if absent."""
    for item in results:
        if item["id"] == expected_id:
            return int(item["rank"])
    return None


def compute_query_metrics(rank: int | None, k: int = EVAL_AT_K) -> tuple[float, float]:
    """
    Computes (Recall@k, ReciprocalRank@k) for a single query.
    - Recall@k: 1.0 if rank is not None and rank <= k else 0.0
    - MRR@k   : 1.0 / rank if rank is not None and rank <= k else 0.0
    """
    if rank is not None and 1 <= rank <= k:
        return 1.0, 1.0 / float(rank)
    return 0.0, 0.0


def aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregates Recall@5 and MRR@5 across a list of answerable query records."""
    n = len(rows)
    if n == 0:
        empty = {"recall_at_5": 0.0, "mrr_at_5": 0.0, "passed_count": 0, "total": 0}
        return {"count": 0, "bm25": empty, "dense": empty, "hybrid": empty}

    summary: dict[str, Any] = {"count": n}
    for engine in ("bm25", "dense", "hybrid"):
        recalls = [r[f"{engine}_recall_at_5"] for r in rows]
        mrrs = [r[f"{engine}_mrr_at_5"] for r in rows]
        passed = sum(1 for val in recalls if val >= 1.0)
        summary[engine] = {
            "recall_at_5": round(sum(recalls) / n, 4),
            "mrr_at_5": round(sum(mrrs) / n, 4),
            "passed_count": passed,
            "total": n,
        }
    return summary


def run_evaluation(
    retriever: HybridRetriever | None = None,
    queries_path: str | Path = "eval_queries.json",
    output_path: str | Path = "eval_results.json",
    rrf_k: int = DEFAULT_RRF_K,
) -> dict[str, Any]:
    base_dir = Path(__file__).resolve().parent
    q_path = (
        Path(queries_path)
        if Path(queries_path).is_absolute()
        else base_dir / queries_path
    )
    out_path = (
        Path(output_path)
        if Path(output_path).is_absolute()
        else base_dir / output_path
    )

    if retriever is None:
        retriever = HybridRetriever()

    with open(q_path, "r", encoding="utf-8") as f:
        eval_queries: list[dict[str, Any]] = json.load(f)

    answerable_rows: list[dict[str, Any]] = []
    unanswerable_rows: list[dict[str, Any]] = []
    per_query_details: list[dict[str, Any]] = []

    for q in eval_queries:
        q_id = q["id"]
        q_text = q["query"]
        category = q["category"]
        expected_id = q["expected_id"]

        bm25_top50 = retriever.search_bm25(q_text, top_k=CANDIDATE_POOL_K)
        dense_top50 = retriever.search_dense(q_text, top_k=CANDIDATE_POOL_K)
        hybrid_top50 = reciprocal_rank_fusion(
            bm25_top50, dense_top50, k=rrf_k, top_k=CANDIDATE_POOL_K
        )

        def top1_summary(res_list: list[dict[str, Any]], score_key: str) -> dict[str, Any] | None:
            if not res_list:
                return None
            first = res_list[0]
            art = first["article"]
            return {
                "id": first["id"],
                "title": art["title"],
                "error_code": art["error_code"],
                "product": art["product"],
                "score": first[score_key],
            }

        if expected_id is None:
            # Unanswerable query: excluded from Recall@5 / MRR@5 and reported separately
            unans_entry = {
                "id": q_id,
                "category": category,
                "query": q_text,
                "expected_id": None,
                "notes": q.get("notes", ""),
                "bm25_returned_count": len(bm25_top50),
                "dense_returned_count": len(dense_top50),
                "hybrid_returned_count": len(hybrid_top50),
                "top1_bm25": top1_summary(bm25_top50, "score"),
                "top1_dense": top1_summary(dense_top50, "score"),
                "top1_hybrid": top1_summary(hybrid_top50, "rrf_score"),
                "top5_bm25_ids": [r["id"] for r in bm25_top50[:EVAL_AT_K]],
                "top5_dense_ids": [r["id"] for r in dense_top50[:EVAL_AT_K]],
                "top5_hybrid_ids": [r["id"] for r in hybrid_top50[:EVAL_AT_K]],
            }
            unanswerable_rows.append(unans_entry)

            per_query_details.append(
                {
                    "id": q_id,
                    "category": category,
                    "query": q_text,
                    "expected_id": None,
                    "expected_title": None,
                    "expected_error_code": None,
                    "expected_product": None,
                    "notes": q.get("notes", ""),
                    "bm25_rank": None,
                    "dense_rank": None,
                    "hybrid_rank": None,
                    "bm25_pass": None,
                    "dense_pass": None,
                    "hybrid_pass": None,
                    "bm25_mrr_at_5": None,
                    "dense_mrr_at_5": None,
                    "hybrid_mrr_at_5": None,
                    "top1_bm25": unans_entry["top1_bm25"],
                    "top1_dense": unans_entry["top1_dense"],
                    "top1_hybrid": unans_entry["top1_hybrid"],
                }
            )
            continue

        expected_art = retriever.articles_by_id[expected_id]
        b_rank = find_rank(bm25_top50, expected_id)
        d_rank = find_rank(dense_top50, expected_id)
        h_rank = find_rank(hybrid_top50, expected_id)

        b_rec, b_mrr = compute_query_metrics(b_rank, k=EVAL_AT_K)
        d_rec, d_mrr = compute_query_metrics(d_rank, k=EVAL_AT_K)
        h_rec, h_mrr = compute_query_metrics(h_rank, k=EVAL_AT_K)

        record = {
            "id": q_id,
            "category": category,
            "query": q_text,
            "expected_id": expected_id,
            "expected_title": expected_art["title"],
            "expected_error_code": expected_art["error_code"],
            "expected_product": expected_art["product"],
            "notes": q.get("notes", ""),
            "bm25_rank": b_rank,
            "dense_rank": d_rank,
            "hybrid_rank": h_rank,
            "bm25_pass": b_rec >= 1.0,
            "dense_pass": d_rec >= 1.0,
            "hybrid_pass": h_rec >= 1.0,
            "bm25_recall_at_5": b_rec,
            "dense_recall_at_5": d_rec,
            "hybrid_recall_at_5": h_rec,
            "bm25_mrr_at_5": round(b_mrr, 4),
            "dense_mrr_at_5": round(d_mrr, 4),
            "hybrid_mrr_at_5": round(h_mrr, 4),
            "top1_bm25": top1_summary(bm25_top50, "score"),
            "top1_dense": top1_summary(dense_top50, "score"),
            "top1_hybrid": top1_summary(hybrid_top50, "rrf_score"),
        }
        answerable_rows.append(record)
        per_query_details.append(record)

    overall_summary = aggregate_metrics(answerable_rows)
    by_category: dict[str, Any] = {}
    for cat in ANSWERABLE_CATEGORIES:
        cat_rows = [r for r in answerable_rows if r["category"] == cat]
        by_category[cat] = aggregate_metrics(cat_rows)

    eval_payload = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "corpus_size": len(retriever.articles),
            "total_queries": len(eval_queries),
            "answerable_queries_count": len(answerable_rows),
            "unanswerable_queries_count": len(unanswerable_rows),
            "dense_model": retriever.model_name,
            "rrf_k": rrf_k,
            "candidate_pool_k": CANDIDATE_POOL_K,
            "eval_at_k": EVAL_AT_K,
            "note": (
                "Overall Recall@5 and MRR@5 are computed strictly over the 40 answerable queries "
                "(14 exact_code, 14 symptom, 12 mixed). The 2 unanswerable queries are excluded "
                "from Recall@5 / MRR@5 averages and reported separately in unanswerable_report."
            ),
        },
        "overall": overall_summary,
        "by_category": by_category,
        "unanswerable_report": unanswerable_rows,
        "per_query_details": per_query_details,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2, ensure_ascii=False)

    return eval_payload


def print_ascii_scorecard(payload: dict[str, Any]) -> None:
    overall = payload["overall"]
    by_cat = payload["by_category"]
    unans = payload["unanswerable_report"]
    details = payload["per_query_details"]
    meta = payload["metadata"]

    sep = "=" * 96
    thin = "-" * 96

    print(sep)
    print(
        f"HYBRID SEARCH PROTOTYPE EVALUATION SCORECARD  "
        f"(Corpus: {meta['corpus_size']} KB | Answerable: {meta['answerable_queries_count']} | "
        f"RRF k={meta['rrf_k']})"
    )
    print(sep)
    header = (
        f"{'Category':<20} | {'N':>2} | "
        f"{'BM25 R@5':>9} {'BM25 MRR':>9} | "
        f"{'Dense R@5':>9} {'Dense MRR':>9} | "
        f"{'Hybrid R@5':>10} {'Hybrid MRR':>10}"
    )
    print(header)
    print(thin)

    def fmt_row(label: str, block: dict[str, Any]) -> str:
        b = block["bm25"]
        d = block["dense"]
        h = block["hybrid"]
        return (
            f"{label:<20} | {block['count']:>2} | "
            f"{b['recall_at_5']*100:>8.1f}% {b['mrr_at_5']:>9.4f} | "
            f"{d['recall_at_5']*100:>8.1f}% {d['mrr_at_5']:>9.4f} | "
            f"{h['recall_at_5']*100:>9.1f}% {h['mrr_at_5']:>10.4f}"
        )

    print(fmt_row("exact_code", by_cat["exact_code"]))
    print(fmt_row("symptom", by_cat["symptom"]))
    print(fmt_row("mixed", by_cat["mixed"]))
    print(thin)
    print(fmt_row("OVERALL (Answerable)", overall))
    print(sep)

    # Report per-query misses or rescues
    answerable_details = [d for d in details if d["expected_id"] is not None]
    bm25_misses = [d for d in answerable_details if not d["bm25_pass"]]
    dense_misses = [d for d in answerable_details if not d["dense_pass"]]
    hybrid_misses = [d for d in answerable_details if not d["hybrid_pass"]]

    print(
        f"\nRecall@5 Pass Counts (out of {len(answerable_details)} answerable queries): "
        f"BM25={overall['bm25']['passed_count']}/{overall['count']} | "
        f"Dense={overall['dense']['passed_count']}/{overall['count']} | "
        f"Hybrid={overall['hybrid']['passed_count']}/{overall['count']}"
    )

    rescued = [
        d for d in answerable_details
        if d["hybrid_pass"] and (not d["bm25_pass"] or not d["dense_pass"])
    ]
    if rescued:
        print(f"\nHybrid Rescues ({len(rescued)} queries where Hybrid passed Recall@5 despite a single-engine miss):")
        for r in rescued:
            b_str = f"#{r['bm25_rank']}" if r["bm25_rank"] else "MISS"
            d_str = f"#{r['dense_rank']}" if r["dense_rank"] else "MISS"
            h_str = f"#{r['hybrid_rank']}" if r["hybrid_rank"] else "MISS"
            print(
                f"  - {r['id']} ({r['category']:<10} -> {r['expected_id']}): "
                f"BM25={b_str:<4} | Dense={d_str:<4} -> Hybrid={h_str:<4} | \"{r['query'][:54]}\""
            )

    if hybrid_misses:
        print(f"\nRemaining Hybrid Recall@5 Misses ({len(hybrid_misses)}):")
        for m in hybrid_misses:
            b_str = f"#{m['bm25_rank']}" if m["bm25_rank"] else "MISS"
            d_str = f"#{m['dense_rank']}" if m["dense_rank"] else "MISS"
            h_str = f"#{m['hybrid_rank']}" if m["hybrid_rank"] else "MISS"
            print(
                f"  - {m['id']} ({m['category']:<10} -> {m['expected_id']}): "
                f"BM25={b_str:<4} | Dense={d_str:<4} | Hybrid={h_str:<4} | \"{m['query'][:54]}\""
            )
    else:
        print("\nRemaining Hybrid Recall@5 Misses: 0")

    print("\n" + sep)
    print(f"SEPARATE REPORT: UNANSWERABLE IN-DOMAIN QUERIES (N={len(unans)}, excluded from Recall@5 & MRR@5)")
    print(sep)
    for u in unans:
        tb = u["top1_bm25"]
        td = u["top1_dense"]
        th = u["top1_hybrid"]
        tb_str = f"{tb['id']} (score={tb['score']:.4f})" if tb else "NONE (0 returned)"
        td_str = f"{td['id']} (cosine={td['score']:.4f})" if td else "NONE"
        th_str = f"{th['id']} (rrf={th['score']:.4f})" if th else "NONE"
        print(f"[{u['id']}] Query: \"{u['query']}\"")
        print(f"  BM25   ({u['bm25_returned_count']:2d} returned): Top #1 = {tb_str}")
        print(f"  Dense  ({u['dense_returned_count']:2d} returned): Top #1 = {td_str}")
        print(f"  Hybrid ({u['hybrid_returned_count']:2d} returned): Top #1 = {th_str}")
    print(sep)


def main() -> None:
    payload = run_evaluation()
    print_ascii_scorecard(payload)
    print("Successfully exported evaluation metrics and 42-query diagnostics to eval_results.json.")


if __name__ == "__main__":
    main()
