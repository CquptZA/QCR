#!/usr/bin/env python3
"""Offline multi-vector embedding extraction & caching for jina-v4, ColQwen3-4B, and ColEmbed-3B."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qcr.datasets import load_benchmark
from qcr.models import BaseMultiVectorRetriever, build_retriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract and cache multi-vector embeddings.")
    parser.add_argument(
        "--backbone",
        type=str,
        required=True,
        choices=["jina-v4", "colqwen3", "colembed", "mock"],
        help="Retrieval backbone to use.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["vidore_v1", "vidore_v2", "mmlongbench_doc", "longdocurl"],
        help="Target benchmark.",
    )
    parser.add_argument("--subset", type=str, default="arxivqa", help="ViDoRe subset name.")
    parser.add_argument("--pdf-dir", type=str, default=None, help="Local PDF folder (MMLongBench/LongDocURL).")
    parser.add_argument("--batch-size", type=int, default=4, help="Image encoding batch size.")
    parser.add_argument("--query-batch-size", type=int, default=16, help="Query encoding batch size.")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cuda, mps, cpu).")
    parser.add_argument("--dtype", type=str, default=None, help="Precision (bf16, fp16, fp32).")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap for debugging.")
    parser.add_argument("--outdir", type=Path, default=Path("./cache/embeddings"), help="Cache output dir.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ds_kwargs = {}
    if args.dataset == "vidore_v1":
        ds_kwargs = {"subset": args.subset, "max_samples": args.max_samples}
    elif args.dataset == "vidore_v2":
        ds_kwargs = {"subset": args.subset, "max_queries": args.max_samples}
    else:
        ds_kwargs = {"pdf_dir": args.pdf_dir, "max_docs": args.max_samples}

    print(f"Loading benchmark={args.dataset} ({ds_kwargs}) ...")
    benchmark = load_benchmark(args.dataset, **ds_kwargs)
    print("Benchmark summary:", benchmark.summary())

    print(f"Initializing backbone={args.backbone} ...")
    if args.backbone == "mock":
        retriever = build_retriever("mock")
    else:
        retriever = build_retriever(args.backbone, device=args.device, dtype=args.dtype)

    page_images = [p.load_image() for p in benchmark.pages]
    page_ids = [p.page_id for p in benchmark.pages]
    print(f"Encoding {len(page_images)} pages ...")
    page_embs = retriever.encode_images(page_images, batch_size=args.batch_size)

    query_texts = [q.text for q in benchmark.queries]
    query_ids = [q.query_id for q in benchmark.queries]
    print(f"Encoding {len(query_texts)} queries ...")
    query_embs = retriever.encode_queries(query_texts, batch_size=args.query_batch_size)

    tag = f"{args.backbone}_{args.dataset}_{args.subset}".replace("/", "_")
    out_dir = args.outdir / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    BaseMultiVectorRetriever.save_embedding_cache(out_dir / "pages.npz", page_embs, page_ids)
    BaseMultiVectorRetriever.save_embedding_cache(out_dir / "queries.npz", query_embs, query_ids)

    qrels_payload = [
        {
            "query_id": q.query_id,
            "text": q.text,
            "relevant_page_ids": q.relevant_page_ids,
            "relevance_grades": q.get_qrels(),
            "doc_id": q.doc_id,
            "answer": q.answer,
            "evidence_category": q.evidence_category,
        }
        for q in benchmark.queries
    ]
    (out_dir / "queries_meta.json").write_text(json.dumps(qrels_payload, indent=2), encoding="utf-8")
    print(f"Saved cached embeddings and metadata to {out_dir}")


if __name__ == "__main__":
    main()
