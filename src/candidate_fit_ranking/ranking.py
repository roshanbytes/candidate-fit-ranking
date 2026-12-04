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


def case_ranks(
    candidates: pd.DataFrame, fit: dict[str, np.ndarray], case_ids: list[int]
) -> pd.DataFrame:
    """Return the rank and score of selected candidates for each keyword.

    Parameters
    ----------
    candidates : pandas.DataFrame
        One row per candidate, numbered 0 to n - 1, as returned by `load_candidates`.
    fit : dict of {str : numpy.ndarray}
        For each keyword, one score per candidate, in the same order as `candidates`.
    case_ids : list of int
        Ids of the candidates to look up.

    Returns
    -------
    pandas.DataFrame
        One row per case, labeled by id and job title, with each keyword's `rank`
        among all candidates and `fit` side by side.
    """
    tables = {}
    for keyword, scores in fit.items():
        ranked = rank_candidates(candidates, scores, top_n=len(candidates))
        by_id = ranked.reset_index().set_index(["id", "job_title"])
        tables[keyword] = by_id.loc[case_ids, ["rank", "fit"]]
    return pd.concat(tables, axis=1)


def rank_changes(
    candidates: pd.DataFrame,
    before: np.ndarray,
    after: np.ndarray,
    top_n: int = TOP_N,
) -> pd.DataFrame:
    """Return the top candidates by the new scores, with each one's rank before.

    Parameters
    ----------
    candidates : pandas.DataFrame
        One row per candidate, numbered 0 to n - 1, as returned by `load_candidates`.
    before, after : numpy.ndarray
        One score per candidate before and after re-ranking, in the same order as
        `candidates`.
    top_n : int, optional
        Number of candidates to return. Defaults to TOP_N.

    Returns
    -------
    pandas.DataFrame
        The output of `rank_candidates` for the new scores, with a first column,
        `rank_before`, that gives each candidate's rank among all candidates before
        re-ranking.
    """
    ranked_before = rank_candidates(candidates, before, top_n=len(candidates))
    rank_before = pd.Series(ranked_before.index, index=ranked_before["id"])
    ranked_after = rank_candidates(candidates, after, top_n=top_n)
    ranked_after = ranked_after.assign(rank_before=ranked_after["id"].map(rank_before))
    return ranked_after[["rank_before", "id", "job_title", "fit"]]
