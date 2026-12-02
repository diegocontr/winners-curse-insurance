"""Who wins each policy, and what the won and lost books are worth.

Insurer `i` quotes `quote_i` per unit of exposure. Against one rival it wins a policy with probability
`1 / (1 + (quote_i / quote_j) ** logit_slope)`; in a market of several insurers with probability proportional to
`quote_i ** (-logit_slope)`. Every policy is bought from exactly one insurer.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit


def win_probability(quote, rival_quote, logit_slope):
    """Probability that the insurer quoting `quote` wins each policy against the one quoting `rival_quote`."""
    return expit(-logit_slope * np.log(quote / rival_quote))


def market_probabilities(quotes, logit_slope):
    """Probability that each insurer (column of `quotes`) wins each policy (row) of a simultaneous market."""
    utility = -logit_slope * np.log(quotes)
    probability = np.exp(utility - utility.max(axis=1, keepdims=True))
    return probability / probability.sum(axis=1, keepdims=True)


def side_metrics(weight, loss_rate, estimate, loading, won):
    """Metrics of one insurer that quotes `loading * estimate`; `won` is the probability (or 0/1) of winning.

    `share` is the share of the exposure won, `policy_share` the share of the policies (unweighted). The selection
    ratios are the loss over the unloaded estimate on the won and lost policies: a ratio above 1 means the book costs
    more than the insurer predicted. With a loading of 1 they are the won- and lost-book loss ratios.
    """
    quote = loading * estimate
    lost = 1 - won
    exposure = weight.sum()
    premium_won, premium_lost = (weight * quote * won).sum(), (weight * quote * lost).sum()
    loss_won, loss_lost = (weight * loss_rate * won).sum(), (weight * loss_rate * lost).sum()
    profit = premium_won - loss_won
    return {
        "share": (weight * won).sum() / exposure,
        "policy_share": np.mean(won),
        "premium_won": premium_won,
        "loss_won": loss_won,
        "loss_ratio_won": loss_won / premium_won,
        "loss_ratio_lost": loss_lost / premium_lost,
        "selection_ratio_won": loss_won / (weight * estimate * won).sum(),
        "selection_ratio_lost": loss_lost / (weight * estimate * lost).sum(),
        "profit": profit,
        "profit_per_exposure_offered": profit / exposure,
        "profit_per_exposure_won": profit / (weight * won).sum(),
    }
