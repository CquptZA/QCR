"""Unit tests verifying QCR mathematical formulations (Eq. 1-8)."""

from __future__ import annotations

import unittest

import numpy as np

from qcr.config import QCRConfig
from qcr.core.coverage import budgeted_maxsim_coverage, maxsim_score
from qcr.core.memory import build_residual_memory
from qcr.core.reconstruction import (
    compute_activation_scores,
    reconstruct_query_conditioned,
    solve_optimal_beta,
)


def _norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class TestQCRMath(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(123)
        self.n = 200
        self.d = 64
        # Clustered multi-vector page embeddings with rich within-group residual variation
        centers = _norm(self.rng.standard_normal((10, self.d)).astype(np.float32))
        assign = self.rng.integers(0, 10, size=self.n)
        self.embeddings = _norm(
            centers[assign] + 0.45 * self.rng.standard_normal((self.n, self.d)).astype(np.float32)
        )
        self.queries = _norm(self.rng.standard_normal((12, self.d)).astype(np.float32))

    def test_residual_memory_orthonormality_and_nonnegative_stats(self) -> None:
        cfg = QCRConfig(storage_ratio=0.10, rank=8, max_basis_fraction=0.5, trust_quantile=0.90)
        mem = build_residual_memory(self.embeddings, cfg, page_id="p0")

        self.assertEqual(mem.basis.shape, (self.d, 8))
        # Basis U must have orthonormal columns: U^T U = I_r
        gram = mem.basis.T @ mem.basis
        np.testing.assert_allclose(gram, np.eye(8), atol=1e-4)

        # Variances lambda_i and trust radii tau_i must be non-negative
        self.assertTrue(np.all(mem.variances >= 0.0))
        self.assertTrue(np.all(mem.trust_radii >= 0.0))
        # Normalized representatives mu_i have unit L2 norm
        np.testing.assert_allclose(np.linalg.norm(mem.mu, axis=1), np.ones(mem.num_groups), atol=1e-5)

    def test_activation_matches_explicit_tangent_projection_eq4(self) -> None:
        cfg = QCRConfig(storage_ratio=0.10, rank=6)
        mem = build_residual_memory(self.embeddings, cfg)
        scores, static_sim, _, _ = compute_activation_scores(self.queries, mem, use_residual_activation=True)

        # Compute Eq. (4) explicitly by forming P_i = I - mu_i mu_i^T
        eye = np.eye(self.d, dtype=np.float32)
        for t in range(self.queries.shape[0]):
            qt = self.queries[t]
            for i in range(mem.num_groups):
                mu_i = mem.mu[i]
                p_i = eye - np.outer(mu_i, mu_i)
                lam_mat = np.diag(mem.variances[i])
                quad = float(qt @ p_i @ mem.basis @ lam_mat @ mem.basis.T @ p_i @ qt)
                expected = float(qt @ mu_i) + (mem.trust_radii[i] / mem.center_norms[i]) * np.sqrt(max(quad, 0.0))
                self.assertAlmostEqual(float(scores[t, i]), expected, places=4)
                self.assertAlmostEqual(float(static_sim[t, i]), float(qt @ mu_i), places=5)

    def test_analytical_beta_matches_dense_grid_search(self) -> None:
        # Compare closed-form solve_optimal_beta against a 10,001-point grid search over [0, 1]
        b = 50
        q = _norm(self.rng.standard_normal((b, self.d)).astype(np.float32))
        c = self.rng.standard_normal((b, self.d)).astype(np.float32)
        v = 0.6 * self.rng.standard_normal((b, self.d)).astype(np.float32)

        beta_star = solve_optimal_beta(q, c, v)
        self.assertTrue(np.all((beta_star >= 0.0) & (beta_star <= 1.0)))

        grid = np.linspace(0.0, 1.0, 10001, dtype=np.float32)
        for i in range(b):
            cand = c[i][None, :] + grid[:, None] * v[i][None, :]
            cand_norm = _norm(cand)
            grid_scores = cand_norm @ q[i]
            grid_best = float(grid_scores.max())

            z_star = _norm((c[i] + beta_star[i] * v[i])[None, :])[0]
            star_score = float(z_star @ q[i])
            self.assertGreaterEqual(star_score + 1e-5, grid_best)

    def test_reconstructed_direction_stays_inside_feasible_ellipsoid_eq3_eq5(self) -> None:
        cfg = QCRConfig(storage_ratio=0.10, rank=8, top_k=3)
        mem = build_residual_memory(self.embeddings, cfg)
        z_rec, act_idx, betas = reconstruct_query_conditioned(self.queries, mem, top_k=3)

        self.assertEqual(z_rec.shape, (self.queries.shape[0] * 3, self.d))
        self.assertEqual(act_idx.shape, (self.queries.shape[0], 3))
        self.assertTrue(np.all((betas >= 0.0) & (betas <= 1.0)))
        # Every reconstructed vector must be L2-normalized and >= static similarity for its query token
        np.testing.assert_allclose(np.linalg.norm(z_rec, axis=1), np.ones(z_rec.shape[0]), atol=1e-5)

        z_grid = z_rec.reshape(self.queries.shape[0], 3, self.d)
        for t in range(self.queries.shape[0]):
            for k_idx in range(3):
                grp = int(act_idx[t, k_idx])
                static_s = float(self.queries[t] @ mem.mu[grp])
                recon_s = float(self.queries[t] @ z_grid[t, k_idx])
                self.assertGreaterEqual(recon_s + 1e-5, static_s)

    def test_budgeted_maxsim_coverage_improves_over_static_and_matches_eq8(self) -> None:
        cfg = QCRConfig(storage_ratio=0.10, rank=6, top_k=4)
        mem = build_residual_memory(self.embeddings, cfg)
        z_rec, _, _ = reconstruct_query_conditioned(self.queries, mem, top_k=4)
        pool = np.concatenate([mem.mu, z_rec], axis=0)

        sel_vecs, _, score = budgeted_maxsim_coverage(self.queries, pool, budget=mem.num_groups)
        self.assertEqual(sel_vecs.shape, (mem.num_groups, self.d))
        # Returned score must match explicit Eq. (8) MaxSim score
        self.assertAlmostEqual(score, maxsim_score(self.queries, sel_vecs), places=5)
        # Reconstructed greedy coverage with budget B=M should match or exceed static centroids
        static_score = maxsim_score(self.queries, mem.mu)
        self.assertGreaterEqual(score + 1e-4, static_score)


if __name__ == "__main__":
    unittest.main()
