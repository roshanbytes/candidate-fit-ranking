"""Encode job titles and keywords with the pinned SBERT model."""

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from candidate_fit_ranking.config import KEYWORDS, SBERT_MODEL, SBERT_REVISION


def sbert_vectors(candidates: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return the SBERT vectors of the job titles and of the keywords.

    Parameters
    ----------
    candidates : pandas.DataFrame
        One row per candidate, as returned by `load_candidates`.

    Returns
    -------
    title_vectors : numpy.ndarray
        One row per candidate, in the same order as `candidates`.
    keyword_vectors : numpy.ndarray
        One row per keyword, in the order of KEYWORDS.
    """
    model = SentenceTransformer(SBERT_MODEL, revision=SBERT_REVISION)
    title_vectors = model.encode(candidates["job_title"].tolist())
    keyword_vectors = model.encode(KEYWORDS)
    return title_vectors, keyword_vectors
