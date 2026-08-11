import re
import math
import sqlite3
import pickle
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from config import BOOK_DETAILS_PATH, BOOK_REVIEWS_DB_PATH, MODEL_PATH, MAX_RATINGS


# ==========================
# GENRE KHUSUS NOVEL SAJA
# ==========================

NOVEL_ONLY_GENRES = [
    "Fantasy",
    "Romance",
    "Mystery",
    "Thriller",
    "Adventure",
    "Science Fiction",
    "Historical Fiction",
    "Young Adult",
    "Horror",
    "Paranormal",
    "Crime",
    "Suspense",
    "Contemporary",
    "Urban Fantasy",
    "Dystopia",
    "Action",
    "Drama",
    "Magic"
]

INCLUDE_GENRE_KEYWORDS = [
    "fantasy",
    "romance",
    "mystery",
    "thriller",
    "adventure",
    "science fiction",
    "historical fiction",
    "young adult",
    "horror",
    "paranormal",
    "crime",
    "suspense",
    "contemporary",
    "urban fantasy",
    "dystopia",
    "action",
    "drama",
    "magic"
]

EXCLUDE_GENRE_KEYWORDS = [
    "nonfiction",
    "non-fiction",
    "self help",
    "self-help",
    "business",
    "economics",
    "cookbook",
    "cookbooks",
    "textbook",
    "reference",
    "manual",
    "guide",
    "health",
    "politics",
    "biography",
    "autobiography",
    "history",
    "religion",
    "philosophy",
    "science",
    "education",
    "art",
    "poetry",
    "essays",
    "memoir",
    "travel"
]

STOPWORDS = set("""
the a an and or of to in on for with is are was were be been being by from as at
that this it its his her their but about into over after before between through
during without within he she they you i we will can could would should book books
story novel reader read
""".split())


# ==========================
# FUNGSI BANTUAN
# ==========================

def extract_rating(value):
    m = re.search(r"(\d+(?:\.\d+)?)", str(value))
    return float(m.group(1)) if m else np.nan


def norm(text):
    text = str(text).lower().replace("_", " ")
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def has_phrase(text, phrase):
    return re.search(
        r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])",
        text
    ) is not None


def split_genres(text):
    text = str(text)
    text = text.replace("[", "")
    text = text.replace("]", "")
    text = text.replace("'", "")
    text = text.replace('"', "")

    parts = [
        g.strip()
        for g in text.split(",")
        if g.strip()
    ]

    cleaned = []

    for g in parts:
        if len(g) > 2 and g.lower() not in ["nan", "none", "null"]:
            cleaned.append(g)

    return cleaned


def is_novel(row):
    genre = norm(row["genres"])
    desc = norm(row["description"])

    if len(desc.split()) < 15:
        return False

    has_include = any(
        has_phrase(genre, keyword)
        for keyword in INCLUDE_GENRE_KEYWORDS
    )

    has_exclude = any(
        has_phrase(genre, keyword)
        for keyword in EXCLUDE_GENRE_KEYWORDS
    )

    return has_include and not has_exclude


def preprocess_text(text):
    text = re.sub(r"[^a-z0-9\s]", " ", str(text).lower())

    return [
        token
        for token in text.split()
        if token not in STOPWORDS and len(token) > 2
    ]


# ==========================
# BM25 MANUAL
# ==========================

class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.N = len(corpus)
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = np.mean(self.doc_len) if self.doc_len else 0

        self.term_freqs = []
        self.doc_freq = defaultdict(int)

        for doc in corpus:
            tf = Counter(doc)
            self.term_freqs.append(tf)

            for term in tf:
                self.doc_freq[term] += 1

        self.idf = {
            term: math.log((self.N - df + 0.5) / (df + 0.5) + 1)
            for term, df in self.doc_freq.items()
        }

    def score(self, query, idx):
        if self.avgdl == 0:
            return 0.0

        tf = self.term_freqs[idx]
        dl = self.doc_len[idx]

        score = 0.0

        for term in query:
            if term not in tf:
                continue

            freq = tf[term]

            denom = freq + self.k1 * (
                1 - self.b + self.b * dl / self.avgdl
            )

            score += self.idf.get(term, 0) * (
                freq * (self.k1 + 1)
            ) / denom

        return score

    def get_scores(self, query):
        return np.array([
            self.score(query, idx)
            for idx in range(self.N)
        ])


# ==========================
# MODEL REKOMENDASI
# ==========================

class NovelSearchRecommender:
    def __init__(self):
        self.books = None
        self.bm25 = None
        self.book_id_to_idx = None
        self.summary = {}
        self.genre_options = []
        self.genre_counts = []

    def load_data(self):
        if not BOOK_DETAILS_PATH.exists():
            raise FileNotFoundError(
                f"File tidak ditemukan: {BOOK_DETAILS_PATH}. "
                "Masukkan Book_Details.csv ke folder data."
            )

        raw = pd.read_csv(BOOK_DETAILS_PATH)

        expected = [
            "book_id",
            "book_title",
            "author",
            "genres",
            "book_details",
            "cover_image_uri",
            "average_rating",
            "num_ratings"
        ]

        for col in expected:
            if col not in raw.columns:
                raw[col] = ""

        books = raw[expected].copy()

        books.columns = [ # type: ignore
            "book_id",
            "title",
            "author",
            "genres",
            "description",
            "cover_url",
            "dataset_rating",
            "num_ratings"
        ]

        books["book_id"] = pd.to_numeric(
            books["book_id"],
            errors="coerce"
        )

        books = books.dropna(
            subset=["book_id", "title", "genres", "description"]
        ) # type: ignore

        books["book_id"] = books["book_id"].astype(int)

        for col in ["title", "author", "genres", "description", "cover_url"]:
            books[col] = books[col].fillna("").astype(str)

        books["dataset_rating"] = pd.to_numeric(
            books["dataset_rating"],
            errors="coerce"
        )

        books["num_ratings"] = pd.to_numeric(
            books["num_ratings"],
            errors="coerce"
        )

        books = books.drop_duplicates("book_id").reset_index(drop=True)

        try:
            conn = sqlite3.connect(BOOK_REVIEWS_DB_PATH)

            reviews = pd.read_sql_query(
                "SELECT book_id, review_rating FROM book_reviews",
                conn
            )

            conn.close()

            reviews["book_id"] = pd.to_numeric(
                reviews["book_id"],
                errors="coerce"
            )

            reviews["rating"] = reviews["review_rating"].apply(extract_rating)

            reviews = reviews.dropna(
                subset=["book_id", "rating"]
            )

            reviews["book_id"] = reviews["book_id"].astype(int)

            reviews = reviews[
                (reviews["rating"] >= 1) &
                (reviews["rating"] <= 5)
            ]

            if MAX_RATINGS is not None and len(reviews) > MAX_RATINGS:
                reviews = reviews.sample(
                    MAX_RATINGS,
                    random_state=42
                )

            stats = (
                reviews
                .groupby("book_id")
                .agg(
                    avg_user_rating=("rating", "mean"),
                    user_rating_count=("rating", "count")
                )
                .reset_index()
            )

            books = books.merge(
                stats,
                on="book_id",
                how="left"
            )

        except Exception:
            books["avg_user_rating"] = np.nan
            books["user_rating_count"] = np.nan

        books["rating"] = (
            books["avg_user_rating"]
            .fillna(books["dataset_rating"])
            .fillna(0)
        )

        books["rating_count"] = (
            books["user_rating_count"]
            .fillna(books["num_ratings"])
            .fillna(0)
            .astype(int)
        )

        # ==========================
        # FILTER HANYA NOVEL
        # ==========================

        novels = books[
            books.apply(is_novel, axis=1)
        ].copy().reset_index(drop=True)

        novels["content_text"] = (
            novels["title"].astype(str) + " " +
            novels["author"].astype(str) + " " +
            novels["genres"].astype(str) + " " +
            novels["description"].astype(str)
        )

        novels["tokens"] = novels["content_text"].apply(preprocess_text)

        self.books = novels.reset_index(drop=True)

        self.bm25 = BM25(
            self.books["tokens"].tolist()
        )

        self.book_id_to_idx = dict(
            zip(self.books["book_id"], self.books.index)
        )

        # ==========================
        # GENRE YANG DITAMPILKAN
        # HANYA GENRE NOVEL
        # ==========================

        allowed_genres_lower = [
            genre.lower()
            for genre in NOVEL_ONLY_GENRES
        ]

        genre_counter = Counter()

        for genres in self.books["genres"].tolist():
            for genre in split_genres(genres):
                if genre.lower() in allowed_genres_lower:
                    genre_counter[genre] += 1

        self.genre_counts = sorted(
            [
                {
                    "genre": genre,
                    "count": count
                }
                for genre, count in genre_counter.items()
            ],
            key=lambda x: x["count"],
            reverse=True
        )

        self.genre_options = [
            item["genre"]
            for item in self.genre_counts
        ]

        self.summary = {
            "total_buku_awal": len(books),
            "total_novel": len(self.books),
            "total_dengan_rating": int(
                (self.books["rating"] > 0).sum()
            ),
            "total_dengan_cover": int(
                (self.books["cover_url"].str.len() > 5).sum()
            ),
            "total_genre": len(self.genre_options)
        }

    def search_books(self, title="", author="", genre="", limit=40):
        df = self.books.copy() # type: ignore

        title = title.strip().lower()
        author = author.strip().lower()
        genre = genre.strip().lower()

        if title:
            df = df[
                df["title"]
                .str.lower()
                .str.contains(title, na=False, regex=False)
            ]

        if author:
            df = df[
                df["author"]
                .str.lower()
                .str.contains(author, na=False, regex=False)
            ]

        if genre:
            df = df[
                df["genres"]
                .str.lower()
                .str.contains(genre, na=False, regex=False)
            ]

        if not title and not author and not genre:
            df = df.sort_values(
                ["rating", "rating_count"],
                ascending=False
            )

        return (
            df.sort_values(
                ["rating", "rating_count"],
                ascending=[False, False]
            )
        )

    def get_book(self, book_id):
        result = self.books[ # type: ignore
            self.books["book_id"] == int(book_id) # type: ignore
        ]

        if result.empty:
            return None

        return result.iloc[0].to_dict()

    def recommend_similar(self, book_id, top_k=10):
        book_id = int(book_id)

        if book_id not in self.book_id_to_idx: # type: ignore
            return pd.DataFrame()

        idx = self.book_id_to_idx[book_id] # type: ignore
        query_tokens = self.books.loc[idx, "tokens"] # type: ignore

        scores = self.bm25.get_scores(query_tokens) # type: ignore

        result = self.books.copy() # type: ignore
        result["bm25_score"] = scores

        result = result[result["book_id"] != book_id]

        if result["bm25_score"].max() != result["bm25_score"].min():
            result["bm25_norm"] = (
                (result["bm25_score"] - result["bm25_score"].min()) /
                (result["bm25_score"].max() - result["bm25_score"].min())
            )
        else:
            result["bm25_norm"] = 0

        result["final_score"] = (
            0.75 * result["bm25_norm"] +
            0.25 * (result["rating"].fillna(0) / 5)
        )

        result = result.sort_values("final_score", ascending=False).head(top_k)

        max_score = result["final_score"].max()
        if max_score > 0:
            result["match_percent"] = (result["final_score"] / max_score) * 100
        else:
            result["match_percent"] = 0

        return result

    def popular_books(self, limit=8):
        return (
            self.books
            .sort_values( # type: ignore
                ["rating", "rating_count"],
                ascending=False
            )
            .head(limit)
        )


# ==========================
# SAVE / LOAD MODEL
# ==========================

def save_model(model):
    MODEL_PATH.parent.mkdir(exist_ok=True)

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(model, file)


def load_model():
    if not MODEL_PATH.exists():
        return None

    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


def get_or_build_model(force=False):
    if not force:
        model = load_model()

        if model is not None:
            return model

    model = NovelSearchRecommender()
    model.load_data()
    save_model(model)

    return model