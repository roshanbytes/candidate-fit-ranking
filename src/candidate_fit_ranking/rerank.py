"""Re-rank candidates after a recruiter stars some of them."""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from candidate_fit_ranking.config import ROCCHIO_ALPHA, ROCCHIO_BETA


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
