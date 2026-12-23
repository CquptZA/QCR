"""Unit tests for matched byte-level storage accounting and index persistence."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from qcr import QCRConfig, QCRRetriever, StorageAccountant
from qcr.core.memory import CompactResidualMemory, build_residual_memory


class TestStorageBudgetAndPersistence(unittest.TestCase):
    def test_matched_byte_level_budget_never_exceeds_target(self) -> None:
        rng = np.random.default_rng(7)
        embeddings = rng.standard_normal((500, 128)).astype(np.float32)
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

        for rho in (0.50, 0.20, 0.10, 0.05):
            cfg = QCRConfig(storage_ratio=rho, explained_energy=0.85, dtype_bytes=2)
            mem = build_residual_memory(embeddings, cfg, page_id="p_budget")
            self.assertIsNotNone(mem.breakdown)
            assert mem.breakdown is not None
            self.assertLessEqual(
                mem.breakdown.compressed_bytes,
                int(mem.breakdown.full_index_bytes * rho) + 1,
                msg=f"QCR exceeded target byte budget at rho={rho}",
            )
            self.assertLessEqual(mem.breakdown.actual_ratio, rho + 1e-6)

    def test_extreme_budget_gracefully_reduces_rank(self) -> None:
        acc = StorageAccountant(dtype_bytes=2)
        m, r = acc.solve_qcr_budget(num_vectors=40, dim=128, storage_ratio=0.05, desired_rank=16)
        self.assertGreaterEqual(m, 1)
        self.assertGreaterEqual(r, 0)
        self.assertLessEqual(acc.total_qcr_bytes(m, 128, r), int(acc.full_index_bytes(40, 128) * 0.05))

    def test_memory_and_index_save_load_roundtrip(self) -> None:
        rng = np.random.default_rng(11)
        pages = []
        for _ in range(5):
            x = rng.standard_normal((120, 64)).astype(np.float32)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            pages.append(x)
        q = rng.standard_normal((8, 64)).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)

        cfg = QCRConfig(storage_ratio=0.10, rank=6, top_k=3)
        retriever, _ = QCRRetriever.from_embeddings(pages, config=cfg, page_ids=[f"doc_{i}" for i in range(5)])
        before = retriever.retrieve(q)

        with tempfile.TemporaryDirectory() as tmp:
            idx_dir = Path(tmp) / "qcr_idx"
            retriever.save_index(idx_dir)
            reloaded = QCRRetriever.load_index(idx_dir)
            after = reloaded.retrieve(q)

            self.assertEqual(before.page_ids, after.page_ids)
            np.testing.assert_allclose(before.scores, after.scores, atol=2e-2)

            # Single-memory roundtrip check
            single_path = Path(tmp) / "single.npz"
            retriever.memories[0].save(single_path, dtype=np.float32)
            m_loaded = CompactResidualMemory.load(single_path)
            np.testing.assert_allclose(retriever.memories[0].centers, m_loaded.centers, atol=1e-5)
            np.testing.assert_allclose(retriever.memories[0].basis, m_loaded.basis, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
