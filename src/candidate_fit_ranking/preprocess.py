"""Prepare the candidate profiles for ranking, following the decisions in the EDA."""

import pandas as pd

from candidate_fit_ranking.data import load_raw_data

PROFILE_COLUMNS = ["job_title", "location", "connection"]
NON_CANDIDATE_IDS = [75]  # job advertisement found in the EDA


def remove_repeats(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per profile, matched on title, location, and connections."""
    return df.drop_duplicates(subset=PROFILE_COLUMNS)


def remove_non_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the profiles that are not candidates, such as job advertisements."""
    return df[~df["id"].isin(NON_CANDIDATE_IDS)]


def load_candidates() -> pd.DataFrame:
    """Load the raw data and return one row per candidate, ready for ranking.

    The rows are numbered 0 to n - 1, so scores computed in the same order
    can be attached by position.
    """
    candidates = remove_non_candidates(remove_repeats(load_raw_data()))
    return candidates.reset_index(drop=True)
