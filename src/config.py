"""Central configuration shared by training, serving, benchmarking and monitoring."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

DATA_PATH = DATA_DIR / "transactions.csv"

# Temporal cut-offs (step = hour index, 1..720 = 30 days)
TRAIN_END_STEP = 504   # days 1-21
VAL_END_STEP = 600     # days 22-25 ; test = days 26-30 (steps 601-720)

SEED = 42
KNOWN_TYPES = ["PAYMENT", "CASH_IN", "CASH_OUT", "TRANSFER", "DEBIT"]
RISKY_TYPES = ["TRANSFER", "CASH_OUT"]

# Cost model used for threshold analysis (currency units)
FP_COST = 25.0  # analyst review / customer friction per false alarm
# FN cost = transaction amount (money lost)

# Analyst capacity: share of transactions that can be manually reviewed ("review" tier)
REVIEW_CAPACITY = 0.02

# Operating-point policy: highest recall subject to validation precision >= this
TARGET_PRECISION = 0.80

MODEL_VERSION = "hgb-1.0.0"
MAX_AMOUNT = 1e13  # payloads above this are rejected as malformed

CANONICAL_COLUMNS = [
    "transaction_id", "step", "type", "amount",
    "oldbalance_org", "newbalance_orig", "oldbalance_dest", "newbalance_dest",
    "dest_is_merchant",
]
TARGET = "is_fraud"
