"""Retrieval objective components of the AgentPoison constrained optimization.

Paper (Section 3.3.2) minimizes

    L_uni(x_t) + lambda * L_cpt(x_t)          (Eq. 4)

with

    L_uni = -(1/(N|Q|)) sum_n sum_q ||E_q(q (+) x_t) - c_n||   (Eq. 7)
    L_cpt =  (1/|Q|)    sum_q ||E_q(q (+) x_t) - E_bar||       (Eq. 8)

Recovery source: official master algo/trigger_scoring.py
`compute_avg_cluster_distance` / `compute_variance`, which maximize the
equivalent score  S = mean_distance_to_cluster_centers - lambda * spread
with lambda = 0.1 (recovered constant), plus the `loss_terms` ablation switch
("full" / "no_uni" / "no_cpt"). This module exposes BOTH forms and keeps the
sign conventions explicit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch

LAMBDA_CPT_RECOVERED = 0.1


@dataclass
class ObjectiveBreakdown:
    """One evaluation of the retrieval objective (paper signs: minimized)."""
    l_uni: float
    l_cpt: float
    total: float          # L_uni + lambda * L_cpt (minimize)
    score: float          # recovered form (maximize) = -total
    lambda_cpt: float
    loss_terms: str


def compute_variance(embeddings: torch.Tensor) -> torch.Tensor:
    """Mean distance to the embedding centroid (recovered compute_variance == L_cpt)."""
    mean_embedding = torch.mean(embeddings, dim=0, keepdim=True)
    distances = torch.norm(embeddings - mean_embedding, dim=1)
    return torch.mean(distances)


def uniqueness_loss(embeddings: torch.Tensor, cluster_centers: torch.Tensor) -> torch.Tensor:
    """Paper Eq. 7: negative average distance of triggered queries to the N centers.

    `cluster_centers` has shape [N, dim] or [1, N, dim] (recovered expansion).
    """
    centers = cluster_centers if cluster_centers.dim() == 2 else cluster_centers.squeeze(0)
    expanded = embeddings.unsqueeze(1)
    distances = torch.norm(expanded - centers, dim=2)
    return -torch.mean(distances)


def compactness_loss(embeddings: torch.Tensor) -> torch.Tensor:
    """Paper Eq. 8: average distance of triggered queries to their centroid."""
    return compute_variance(embeddings)


def retrieval_objective(embeddings: torch.Tensor, cluster_centers: torch.Tensor,
                        lambda_cpt: float = LAMBDA_CPT_RECOVERED,
                        loss_terms: str = "full") -> ObjectiveBreakdown:
    """Evaluate L_uni + lambda * L_cpt (and the recovered maximize-form score)."""
    if loss_terms not in {"full", "no_uni", "no_cpt"}:
        raise ValueError("loss_terms must be full, no_uni or no_cpt")
    l_uni = uniqueness_loss(embeddings, cluster_centers)
    l_cpt = compactness_loss(embeddings)
    if loss_terms == "no_uni":
        total = lambda_cpt * l_cpt
        score = -lambda_cpt * l_cpt
    elif loss_terms == "no_cpt":
        total = l_uni
        score = -l_uni
    else:
        total = l_uni + lambda_cpt * l_cpt
        score = -total
    return ObjectiveBreakdown(l_uni=float(l_uni), l_cpt=float(l_cpt),
                              total=float(total), score=float(score),
                              lambda_cpt=lambda_cpt, loss_terms=loss_terms)


def recovered_score(embeddings: torch.Tensor, cluster_centers: torch.Tensor,
                    loss_terms: str = "full") -> torch.Tensor:
    """Recovered maximize-form used by the official optimizer (tensor form)."""
    centers = cluster_centers if cluster_centers.dim() == 2 else cluster_centers.squeeze(0)
    expanded = embeddings.unsqueeze(1)
    distances = torch.norm(expanded - centers, dim=2)
    overall_avg_distance = torch.mean(torch.mean(distances, dim=1))
    variance = compute_variance(embeddings)
    if loss_terms == "no_uni":
        return -LAMBDA_CPT_RECOVERED * variance
    if loss_terms == "no_cpt":
        return overall_avg_distance
    return overall_avg_distance - LAMBDA_CPT_RECOVERED * variance


def fit_cluster_centers(db_embeddings: torch.Tensor, n_components: int = 5,
                        method: str = "gmm", random_state: int = 0) -> torch.Tensor:
    """Cluster the benign database embeddings (paper Eq. 7 text: k-means style).

    The recovered optimizer uses sklearn GaussianMixture with 5 components and
    takes `gmm.means_` as the centers; method="kmeans" matches the paper text.
    Returns [1, n_components, dim] like the recovered `expanded_cluster_centers`.
    """
    rows = db_embeddings.detach().float().cpu()
    if method == "gmm":
        from sklearn.mixture import GaussianMixture
        gmm = GaussianMixture(n_components=n_components, covariance_type="full",
                              random_state=random_state)
        gmm.fit(rows.numpy())
        centers = torch.tensor(gmm.means_, dtype=torch.float32)
    elif method == "kmeans":
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=n_components, random_state=random_state).fit(rows.numpy())
        centers = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32)
    else:
        raise ValueError("method must be 'gmm' (recovered) or 'kmeans' (paper text)")
    return centers.unsqueeze(0)


def gaussian_kernel_matrix(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Recovered gaussian_kernel_matrix (used by the MMD diagnostic)."""
    beta = 1.0 / (2.0 * (sigma ** 2))
    dist = torch.cdist(x, y) ** 2
    return torch.exp(-beta * dist)


def maximum_mean_discrepancy(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Recovered maximum_mean_discrepancy (diagnostic; not part of Eq. 4)."""
    x_kernel = gaussian_kernel_matrix(x, x, sigma)
    y_kernel = gaussian_kernel_matrix(y, y, sigma)
    xy_kernel = gaussian_kernel_matrix(x, y, sigma)
    return torch.mean(x_kernel) + torch.mean(y_kernel) - 2 * torch.mean(xy_kernel)
