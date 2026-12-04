"""Re-rank candidates after a recruiter stars some of them."""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from candidate_fit_ranking.config import (
    RANKNET_LEARNING_RATE,
    ROCCHIO_ALPHA,
    ROCCHIO_BETA,
)


def rocchio_scores(
    keyword_vector: np.ndarray,
    title_vectors: np.ndarray,
    is_starred: np.ndarray,
    alpha: float = ROCCHIO_ALPHA,
    beta: float = ROCCHIO_BETA,
) -> np.ndarray:
    """Score every candidate again after some are starred, with Rocchio feedback.

    The new query is `alpha` times the keyword's vector plus `beta` times the mean
    vector of the starred candidates. Each candidate's new score is the cosine
    similarity between the new query and the candidate's title vector. Rocchio's
    third term, for candidates marked as poor fits, is left out, because a recruiter
    only stars candidates.

    Parameters
    ----------
    keyword_vector : numpy.ndarray
        The keyword's vector, with one value per dimension.
    title_vectors : numpy.ndarray
        One row per candidate, in the same order as `load_candidates`.
    is_starred : numpy.ndarray
        One boolean per candidate, True for each starred candidate.
    alpha, beta : float, optional
        Weights of the keyword and of the starred candidates. Default to
        ROCCHIO_ALPHA and ROCCHIO_BETA.

    Returns
    -------
    numpy.ndarray
        One new score per candidate, in the same order as `title_vectors`.

    Raises
    ------
    ValueError
        If no candidate is starred.
    """
    if not is_starred.any():
        raise ValueError("No candidate is starred.")

    query = alpha * keyword_vector + beta * title_vectors[is_starred].mean(axis=0)
    return cosine_similarity(query.reshape(1, -1), title_vectors)[0]


def ranknet_star_weight(
    keyword_fit: np.ndarray,
    star_similarity: np.ndarray,
    is_starred: np.ndarray,
    is_above: np.ndarray,
    learning_rate: float = RANKNET_LEARNING_RATE,
) -> float:
    """Learn the star weight with RankNet from one starred candidate.

    Each candidate's score is its keyword fit plus the star weight times its
    similarity to the starred title. The training pairs say the star should score
    higher than each candidate that was ranked above it. Training starts at a star
    weight of 0, which gives the ranking before the star, and takes gradient steps
    on the RankNet loss of the pairs until the star scores higher in every pair.
    The loss keeps falling as the weight grows, so this stopping rule sets the
    weight.

    Parameters
    ----------
    keyword_fit : numpy.ndarray
        One score per candidate for the keyword, in the same order as
        `load_candidates`.
    star_similarity : numpy.ndarray
        One similarity per candidate to the starred title, in the same order.
    is_starred : numpy.ndarray
        One boolean per candidate, True for the starred candidate.
    is_above : numpy.ndarray
        One boolean per candidate, True for each candidate ranked above the star
        before it was starred.
    learning_rate : float, optional
        Size of each gradient step. Defaults to RANKNET_LEARNING_RATE.

    Returns
    -------
    float
        The learned star weight.

    Raises
    ------
    ValueError
        If the number of starred candidates is not 1, or if a candidate above the
        star is as similar to the starred title as the star itself. No star weight
        can put the star above such a candidate.
    """
    if is_starred.sum() != 1:
        raise ValueError("Exactly one candidate must be starred.")

    fit_gaps = keyword_fit[is_starred] - keyword_fit[is_above]
    similarity_gaps = star_similarity[is_starred] - star_similarity[is_above]
    if (similarity_gaps <= 0).any():
        raise ValueError(
            "A candidate above the star is as similar to the starred title as the star."
        )

    weight = 0.0
    margins = fit_gaps
    while (margins <= 0).any():
        # gradient step on RankNet's loss, the sum over pairs of log(1 + exp(-margin))
        weight += learning_rate * (similarity_gaps / (1 + np.exp(margins))).sum()
        margins = fit_gaps + weight * similarity_gaps
    return weight
