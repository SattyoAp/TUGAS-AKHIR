
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

BOOK_DETAILS_PATH = DATA_DIR / "Book_Details.csv"
BOOK_REVIEWS_DB_PATH = DATA_DIR / "book_reviews.db"
MODEL_PATH = MODEL_DIR / "novel_search_model.pkl"

MAX_RATINGS = 300000
TOP_K = 10
