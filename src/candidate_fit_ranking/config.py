from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "potential-talents.csv"

RANDOM_STATE = 42

KEYWORDS = ["aspiring human resources", "seeking human resources"]
TOP_N = 20  # candidates in each ranked list
