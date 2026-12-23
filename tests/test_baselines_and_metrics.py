"""Unit tests for all 5 static baselines, retrieval/QA metrics, and heterogeneity H(P)."""

from __future__ import annotations

import unittest

import numpy as np

from qcr.baselines import build_baseline
from qcr.evaluation.heterogeneity import (
    compute_page_heterogeneity,
    evaluate_by_heterogeneity,
    partition_heterogeneity_tertiles,
)
from qcr.evaluation.metrics import (
    all_evidence_recall_at_k,
    capped_recall_at_k,
    ndcg_at_k,
    ndcg_retention,
    pair_score_retention,
    qa_accuracy,
    recall_at_k,
)
from qcr.datasets.base import QuerySample


class TestBaselinesAndMetrics(unittest.TestCase):
    def test_all_baselines_respect_storage_ratio_and_normalize(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.standard_normal((200, 64)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)

        for name in ("full_index", "sap", "visual_cues", "semantic_clustering", "anchorfold", "sculpting"):
            comp = build_baseline(name, storage_ratio=0.05)
            page = comp.compress_page(x, page_id="p1")
            expected_m = 200 if name == "full_index" else 10
            self.assertEqual(page.vectors.shape, (expected_m, 64), msg=f"Shape mismatch for {name}")
            np.testing.assert_allclose(
                np.linalg.norm(page.vectors, axis=1), np.ones(expected_m), atol=1e-5, err_msg=f"Norm fail for {name}"
            )

    def test_metrics_exact_values(self) -> None:
        ranked = ["p1", "p2", "p3", "p4", "p5"]
        qrels = {"p1": 1.0, "p3": 1.0}
        self.assertAlmostEqual(recall_at_k(ranked, qrels, k=5), 1.0)
        self.assertAlmostEqual(capped_recall_at_k(ranked, qrels, k=5), 1.0)
        self.assertAlmostEqual(all_evidence_recall_at_k(ranked, qrels, k=5), 1.0)
        self.assertAlmostEqual(all_evidence_recall_at_k(["p1", "p2", "p4", "p5", "p6"], qrels, k=5), 0.0)

        # Capped recall when |relevant| > k
        many_qrels = {f"p{i}": 1.0 for i in range(1, 8)}  # 7 relevant pages
        self.assertAlmostEqual(recall_at_k(ranked, many_qrels, k=5), 5.0 / 7.0)
        self.assertAlmostEqual(capped_recall_at_k(ranked, many_qrels, k=5), 1.0)

        self.assertAlmostEqual(ndcg_at_k(["p1", "p3", "p2"], qrels, k=5), 1.0)
        self.assertAlmostEqual(ndcg_retention(0.90, 0.95), 100.0 * 0.90 / 0.95)
        self.assertAlmostEqual(pair_score_retention(18.0, 20.0), 0.90)
        self.assertAlmostEqual(qa_accuracy(["The answer is 42.", "wrong"], ["42", "correct"]), 50.0)

    def test_heterogeneity_increases_with_within_page_spread(self) -> None:
        rng = np.random.default_rng(5)
        base = rng.standard_normal((1, 64)).astype(np.float32)
        base /= np.linalg.norm(base)

        low_page = base + 0.05 * rng.standard_normal((120, 64)).astype(np.float32)
        low_page /= np.linalg.norm(low_page, axis=1, keepdims=True)

        high_page = rng.standard_normal((120, 64)).astype(np.float32)
        high_page /= np.linalg.norm(high_page, axis=1, keepdims=True)

        h_low = compute_page_heterogeneity(low_page, storage_ratio=0.10)
        h_high = compute_page_heterogeneity(high_page, storage_ratio=0.10)
        self.assertLess(h_low, h_high)

        groups = partition_heterogeneity_tertiles({"a": 0.1, "b": 0.2, "c": 0.5, "d": 0.6, "e": 0.9, "f": 1.0})
        self.assertEqual(groups["a"], "Low")
        self.assertEqual(groups["c"], "Medium")
        self.assertEqual(groups["f"], "High")

        qs = [
            QuerySample("q1", "t1", ["a"]),
            QuerySample("q2", "t2", ["c"]),
            QuerySample("q3", "t3", ["f"]),
        ]
        full_r = {"q1": ["a", "b"], "q2": ["c", "d"], "q3": ["f", "e"]}
        comp_r = {"q1": ["a", "b"], "q2": ["d", "c"], "q3": ["e", "f"]}
        strat = evaluate_by_heterogeneity(qs, comp_r, full_r, groups, {"a": 0.1, "b": 0.2, "c": 0.5, "d": 0.6, "e": 0.9, "f": 1.0})
        self.assertAlmostEqual(strat["Low"], 100.0)
        self.assertLess(strat["High"], 100.0)


if __name__ == "__main__":
    unittest.main()
