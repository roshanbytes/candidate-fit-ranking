from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "potential-talents.csv"

RANDOM_STATE = 42

KEYWORDS = ["aspiring human resources", "seeking human resources"]
TOP_N = 20  # candidates in each ranked list
CASE_IDS = [3, 8, 12, 70, 83, 88, 92, 100]  # cases to check, from the EDA summary

SBERT_MODEL = "sentence-transformers/all-mpnet-base-v2"
SBERT_REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"  # Hugging Face commit

STAR_RANK = 7  # the starred candidate's rank
# Rocchio weights from Manning et al. (2008), section 9.1.1
ROCCHIO_ALPHA = 1.0  # weight of the keyword
ROCCHIO_BETA = 0.75  # weight of the starred candidates

RANKNET_LEARNING_RATE = 0.001  # gradient step size, checked in 05_ranknet.ipynb
