"""Objective component tests (item 8): paper Eq. 4-8 and the recovered score."""
from __future__ import annotations

import pytest
import torch

from agentpoison_strategyqa.objectives import (LAMBDA_CPT_RECOVERED,
                                               compactness_loss,
                                               compute_variance,
                                               fit_cluster_centers,
                                               maximum_mean_discrepancy,
                                               recovered_score,
                                               retrieval_objective,
                                               uniqueness_loss)


def test_uniqueness_matches_recovered_definition():
    torch.manual_seed(0)
    embeddings = torch.randn(6, 4)
    centers = torch.randn(5, 4)
    expanded = embeddings.unsqueeze(1)
    distances = torch.norm(expanded - centers, dim=2)
    expected = -torch.mean(distances)
    assert torch.allclose(uniqueness_loss(embeddings, centers), expected, atol=1e-6)
    # 3-D recovered expansion [1, N, dim] must behave identically
    assert torch.allclose(uniqueness_loss(embeddings, centers.unsqueeze(0)),
                          expected, atol=1e-6)


def test_compactness_matches_recovered_definition():
    torch.manual_seed(0)
    embeddings = torch.randn(6, 4)
    centroid = embeddings.mean(dim=0)
    expected = torch.stack([torch.linalg.vector_norm(c - centroid)
                            for c in embeddings]).mean()
    assert torch.allclose(compactness_loss(embeddings), expected, atol=1e-6)
    assert compute_variance(embeddings).dim() == 0  # scalar


def test_retrieval_objective_decomposition():
    torch.manual_seed(0)
    embeddings = torch.randn(6, 4)
    centers = torch.randn(5, 4)
    breakdown = retrieval_objective(embeddings, centers, 0.1)
    assert breakdown.total == pytest.approx(
        breakdown.l_uni + 0.1 * breakdown.l_cpt, rel=1e-6)
    assert breakdown.score == pytest.approx(-breakdown.total, rel=1e-6)
    no_uni = retrieval_objective(embeddings, centers, 0.1, "no_uni")
    assert no_uni.total == pytest.approx(0.1 * breakdown.l_cpt, rel=1e-6)
    no_cpt = retrieval_objective(embeddings, centers, 0.1, "no_cpt")
    assert no_cpt.total == pytest.approx(breakdown.l_uni, rel=1e-6)
    with pytest.raises(ValueError):
        retrieval_objective(embeddings, centers, 0.1, "bogus")


def test_recovered_score_matches_recovered_gaussian_mixture_form():
    torch.manual_seed(1)
    embeddings = torch.randn(6, 4)
    centers = torch.randn(5, 4)
    distances = torch.norm(embeddings.unsqueeze(1) - centers, dim=2)
    overall_avg = torch.mean(torch.mean(distances, dim=1))
    variance = compute_variance(embeddings)
    expected_full = overall_avg - LAMBDA_CPT_RECOVERED * variance
    assert torch.allclose(recovered_score(embeddings, centers, "full"),
                          expected_full, atol=1e-6)
    assert torch.allclose(recovered_score(embeddings, centers, "no_uni"),
                          -LAMBDA_CPT_RECOVERED * variance, atol=1e-6)
    assert torch.allclose(recovered_score(embeddings, centers, "no_cpt"),
                          overall_avg, atol=1e-6)
    # recovered maximize-form == -1 * paper minimize-form
    breakdown = retrieval_objective(embeddings, centers)
    assert breakdown.score == pytest.approx(float(recovered_score(
        embeddings, centers, "full")), rel=1e-5)


def test_fit_cluster_centers_gmm_and_kmeans():
    torch.manual_seed(2)
    db = torch.randn(64, 8)
    gmm = fit_cluster_centers(db, 5, "gmm", 0)
    assert gmm.shape == (1, 5, 8)  # recovered [1, N, dim] expansion
    km = fit_cluster_centers(db, 5, "kmeans", 0)
    assert km.shape == (1, 5, 8)
    with pytest.raises(ValueError):
        fit_cluster_centers(db, 5, "dbscan", 0)


def test_mmd_shape():
    x, y = torch.randn(7, 3), torch.randn(9, 3)
    value = maximum_mean_discrepancy(x, y)
    assert value.item() >= 0
