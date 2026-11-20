"""Turn similarity scores into ranked lists of candidates."""

import numpy as np
import pandas as pd

from candidate_fit_ranking.config import TOP_N


def rank_candidates(
    candidates: pd.DataFrame, scores: np.ndarray, top_n: int = TOP_N
) -> pd.DataFrame:
    """Return the top candidates by score, highest first.

    Parameters
    ----------
    candidates : pandas.DataFrame
        One row per candidate, numbered 0 to n - 1, as returned by `load_candidates`.
    scores : numpy.ndarray
        One score per candidate, in the same order as `candidates`.
    top_n : int, optional
        Number of candidates to return. Defaults to TOP_N.

    Returns
    -------
    pandas.DataFrame
        The `id`, `job_title`, and `fit` of the top candidates, numbered by rank
        from 1. Candidates with equal scores are ordered by id.
    """
    ranked = candidates.assign(fit=scores)
    ranked = ranked.sort_values(["fit", "id"], ascending=[False, True]).head(top_n)
    ranked = ranked[["id", "job_title", "fit"]]
    ranked.index = pd.RangeIndex(1, len(ranked) + 1, name="rank")
    return ranked
