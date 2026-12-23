"""End-to-end integration tests for QCR models, datasets, runner, and ablation pipeline."""

from __future__ import annotations

import unittest

from PIL import Image

from qcr.config import QCRConfig, load_config_file
from qcr.datasets import load_benchmark
from qcr.datasets.longdocurl import classify_longdocurl_evidence
from qcr.datasets.mmlongbench import classify_mmlongbench_evidence
from qcr.evaluation import evaluate_methods, run_progressive_ablation
from qcr.models import (
    ColQwen3Retriever,
    JinaV4Retriever,
    NemotronColEmbedRetriever,
    build_retriever,
)


class TestEndToEndPipeline(unittest.TestCase):
    def test_backbone_factory_and_lazy_instantiation(self) -> None:
        self.assertIsInstance(build_retriever("jina-v4"), JinaV4Retriever)
        self.assertIsInstance(build_retriever("colqwen3"), ColQwen3Retriever)
        self.assertIsInstance(build_retriever("colembed"), NemotronColEmbedRetriever)

        # Mock retriever encodes real PIL images and text queries on CPU
        mock = build_retriever("mock", embedding_dim=64, tokens_per_page=80)
        imgs = [Image.new("RGB", (64, 64), color=(i * 40, 100, 150)) for i in range(3)]
        p_embs = mock.encode_images(imgs)
        q_embs = mock.encode_queries(["revenue growth in 2026"])
        self.assertEqual(len(p_embs), 3)
        self.assertEqual(p_embs[0].shape, (80, 64))
        self.assertEqual(q_embs[0].shape, (4, 64))

    def test_evidence_category_classifiers(self) -> None:
        self.assertEqual(classify_mmlongbench_evidence([3], ["text"], "What is the CEO's name?"), "Single-Evidence")
        self.assertEqual(classify_mmlongbench_evidence([3], ["text", "table"], "What is the revenue?"), "Multi-Evidence")
        self.assertEqual(classify_mmlongbench_evidence([3, 7], ["text"], "List the projects."), "Cross-Page")
        self.assertEqual(
            classify_mmlongbench_evidence([3, 7], ["table", "chart"], "Compare total growth between 2025 and 2026."),
            "Compositional",
        )
        self.assertEqual(classify_longdocurl_evidence([2, 5], task_tag="reasoning"), "Compositional")
        self.assertEqual(classify_longdocurl_evidence([2, 5], task_tag="locating"), "Cross-Page")

    def test_config_loading_and_full_benchmark_and_ablation(self) -> None:
        raw_cfg = load_config_file("/Users/za/QCR/configs/default.yaml")
        qcr_cfg = QCRConfig.from_dict(raw_cfg.get("qcr", {}))
        self.assertAlmostEqual(qcr_cfg.storage_ratio, 0.05)

        benchmark = load_benchmark("synthetic", num_pages=24, num_queries=24, tokens_per_page=360, dim=64, seed=42)
        summaries = evaluate_methods(
            benchmark=benchmark,
            methods=["full_index", "sap", "visual_cues", "semantic_clustering", "anchorfold", "sculpting", "qcr"],
            storage_ratio=0.05,
            qcr_config=qcr_cfg,
        )
        self.assertEqual(len(summaries), 7)
        by_name = {s.method: s for s in summaries}
        self.assertAlmostEqual(by_name["full_index"].ndcg_retention, 100.0, places=4)
        self.assertLessEqual(by_name["qcr"].storage_ratio_actual, 0.05 + 1e-6)

        # Verify progressive ablation executes all 4 stages cleanly
        ablation = run_progressive_ablation(benchmark, storage_ratio=0.05, base_config=qcr_cfg)
        self.assertEqual(len(ablation), 4)
        self.assertGreaterEqual(ablation[-1].ndcg_retention, ablation[0].ndcg_retention)


if __name__ == "__main__":
    unittest.main()
