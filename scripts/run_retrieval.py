#!/usr/bin/env python3
"""Evaluate QCR vs. Full Index and static baselines across storage ratios (Fig. 3, Table 1 & 5)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qcr.config import QCRConfig, load_config_file
from qcr.datasets import DocumentPage, QuerySample, RetrievalBenchmark, load_benchmark
from qcr.evaluation import evaluate_methods
from qcr.models import BaseMultiVectorRetriever, build_retriever


def _load_cached_benchmark(cache_dir: Path) -> RetrievalBenchmark:
    page_ids, page_embs = BaseMultiVectorRetriever.load_embedding_cache(cache_dir / "pages.npz")
    query_ids, query_embs = BaseMultiVectorRetriever.load_embedding_cache(cache_dir / "queries.npz")
    meta = json.loads((cache_dir / "queries_meta.json").read_text(encoding="utf-8"))
    emb_by_qid = dict(zip(query_ids, query_embs))

    pages = [
        DocumentPage(page_id=pid, doc_id=pid.split("::")[0], embedding=emb)
        for pid, emb in zip(page_ids, page_embs)
    ]
    queries = [
        QuerySample(
            query_id=row["query_id"],
            text=row["text"],
            relevant_page_ids=row["relevant_page_ids"],
            relevance_grades=row.get("relevance_grades", {}),
            doc_id=row.get("doc_id"),
            answer=row.get("answer"),
            evidence_category=row.get("evidence_category"),
            embedding=emb_by_qid[row["query_id"]],
        )
        for row in meta
        if row["query_id"] in emb_by_qid
    ]
    return RetrievalBenchmark(name=cache_dir.name, pages=pages, queries=queries)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run compressed visual document retrieval benchmark.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--dataset",
        type=str,
        default="synthetic",
        choices=["synthetic", "vidore_v1", "vidore_v2", "cached"],
    )
    parser.add_argument("--subset", type=str, default="arxivqa", help="ViDoRe subset name.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Directory with pages.npz/queries.npz.")
    parser.add_argument(
        "--backbone",
        type=str,
        default="mock",
        choices=["jina-v4", "colqwen3", "colembed", "mock"],
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["full_index", "sap", "visual_cues", "semantic_clustering", "anchorfold", "sculpting", "qcr"],
    )
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.50, 0.20, 0.10, 0.05])
    parser.add_argument("--top-k", type=int, default=4, help="QCR per-token activated group budget K.")
    parser.add_argument("--rank", type=int, default=None, help="Optional fixed QCR residual rank r.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON path to save results.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    qcr_cfg_dict = load_config_file(args.config).get("qcr", {}) if args.config.exists() else {}
    qcr_cfg = QCRConfig.from_dict(qcr_cfg_dict)
    qcr_cfg.top_k = args.top_k
    if args.rank is not None:
        qcr_cfg.rank = args.rank

    if args.dataset == "cached":
        if args.cache_dir is None:
            raise ValueError("--cache-dir is required when --dataset cached")
        benchmark = _load_cached_benchmark(args.cache_dir)
    elif args.dataset == "synthetic":
        benchmark = load_benchmark("synthetic")
    else:
        benchmark = load_benchmark(args.dataset, subset=args.subset)
        retriever = build_retriever(args.backbone)
        page_embs = retriever.encode_images([p.load_image() for p in benchmark.pages])
        query_embs = retriever.encode_queries([q.text for q in benchmark.queries])
        for p, emb in zip(benchmark.pages, page_embs):
            p.embedding = emb
        for q, emb in zip(benchmark.queries, query_embs):
            q.embedding = emb

    all_records: List[dict] = []
    for ratio in args.ratios:
        print(f"\n=== Benchmark: {benchmark.name} | Storage Ratio rho = {ratio:.2f} ===")
        summaries = evaluate_methods(
            benchmark=benchmark,
            methods=args.methods,
            storage_ratio=ratio,
            qcr_config=qcr_cfg,
            top_k=5,
        )
        header = (
            f"{'Method':20s} | {'Actual rho':>10s} | {'Off (s)':>8s} | {'On (ms)':>8s} | "
            f"{'NDCG@5 Ret':>10s} | {'Capped R@5':>10s} | {'AllEv R@5':>9s}"
        )
        print(header)
        print("-" * len(header))
        for s in summaries:
            print(
                f"{s.method:20s} | {s.storage_ratio_actual:10.4f} | {s.offline_latency_s:8.3f} | "
                f"{s.online_latency_ms:8.2f} | {s.ndcg_retention:9.2f}% | "
                f"{s.capped_recall_at_5:9.2f}% | {s.all_evidence_recall_at_5:8.2f}%"
            )
            all_records.append(
                {
                    "benchmark": benchmark.name,
                    "method": s.method,
                    "target_ratio": s.storage_ratio_target,
                    "actual_ratio": s.storage_ratio_actual,
                    "offline_latency_s": s.offline_latency_s,
                    "online_latency_ms": s.online_latency_ms,
                    "ndcg_at_5": s.ndcg_at_5,
                    "ndcg_retention": s.ndcg_retention,
                    "recall_at_5": s.recall_at_5,
                    "capped_recall_at_5": s.capped_recall_at_5,
                    "all_evidence_recall_at_5": s.all_evidence_recall_at_5,
                }
            )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(all_records, indent=2), encoding="utf-8")
        print(f"\nSaved metrics JSON to {args.out_json}")


if __name__ == "__main__":
    main()
