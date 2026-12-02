"""Gini approximation of the won- and lost-book loss ratios of a pairwise match.

The log-predictions of the two insurers and the log-loss are taken as jointly Gaussian. Each Gini fixes one
covariance through `gini_to_normal`: a Gini `g` of a lognormal ranking corresponds to a standard deviation of
`sqrt(2) * Phi^-1((1 + g) / 2)`. The expectations over the Gaussian are computed by Gauss-Hermite quadrature.

Ginis of a pair (A, B), all computed with exposure weights (see `riskcompare.training.metrics.gini`):
- claims Gini `g_A`: the claims ranked by the predictions of A;
- self Gini `s_A`: the predictions of A ranked by themselves;
- cross Gini `h_AB`: the predictions of B ranked by those of A.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import expit, ndtri, roots_hermitenorm


def gini_to_normal(gini):
    """Standard deviation of the log-normal ranking whose Gini is `gini`."""
    return np.sqrt(2) * ndtri((1 + gini) / 2)


@lru_cache
def hermite_rule(n_nodes):
    """Nodes and weights of the Gauss-Hermite rule for the expectation of a function of a standard normal."""
    nodes, weights = roots_hermitenorm(n_nodes)
    return nodes, weights / np.sqrt(2 * np.pi)


def predicted_loss_ratios(self_a, self_b, claims_a, claims_b, cross_ab, cross_ba, logit_slope, n_nodes=256):
    """Approximate won- and lost-book loss ratios of insurers A and B, both quoting their test-mean-scaled prediction.

    Returns the predicted selection ratios `won_a`, `lost_a`, `won_b`, `lost_b` and the covariances of each
    insurer's log-prediction with its rival's (`covariance_a` = H(s_A) H(h_AB), `covariance_b` = H(s_B) H(h_BA),
    with H = `gini_to_normal`).
    """
    nodes, weights = hermite_rule(n_nodes)
    H = gini_to_normal
    va, vb = H(self_a) ** 2, H(self_b) ** 2
    # h_AB ranks B's rate by A's score: multiply by A's self-Gini transform.
    covariance_a, covariance_b = H(self_a) * H(cross_ab), H(self_b) * H(cross_ba)
    kappa = (covariance_a + covariance_b) / 2
    variance = va + vb - 2 * kappa
    if variance < -1e-10 or abs(kappa) > np.sqrt(va * vb) + 1e-10:
        raise ValueError("The Ginis are not consistent with a Gaussian model of the two predictions.")
    claim_shift = H(self_a) * H(claims_a) - H(self_b) * H(claims_b)
    d = (vb - va) / 2 + np.sqrt(max(variance, 0)) * nodes
    claim_win = expit(-logit_slope * (d + claim_shift)) @ weights
    claim_lost = expit(logit_slope * (d + claim_shift)) @ weights
    return {
        "won_a": claim_win / (expit(-logit_slope * (d + va - kappa)) @ weights),
        "won_b": claim_lost / (expit(logit_slope * (d + kappa - vb)) @ weights),
        "lost_a": claim_lost / (expit(logit_slope * (d + va - kappa)) @ weights),
        "lost_b": claim_win / (expit(-logit_slope * (d + kappa - vb)) @ weights),
        "covariance_a": covariance_a,
        "covariance_b": covariance_b,
    }
