
from flask import Flask, render_template, request, redirect, url_for, flash
from recommender import get_or_build_model
from config import TOP_K

app = Flask(__name__)
app.secret_key = "skripsi-rekomendasi-novel"

print("Menyiapkan data dan model BM25...")
model = get_or_build_model(force=False)
print("Website siap digunakan.")

@app.route("/")
def index():
    return render_template(
        "index.html",
        popular_books=model.popular_books(16).to_dict("records"),
        genre_options=model.genre_options[:18],
        summary=model.summary,
        active="home"
    )

@app.route("/explore")
def explore():
    books = model.search_books(limit=120)
    return render_template(
        "search_results.html",
        results=books.to_dict("records"),
        title_query="",
        author_query="",
        genre_query="",
        page_title="Jelajah Novel",
        subtitle="Kumpulan novel dari dataset yang dapat kamu jelajahi.",
        active="search"
    )

@app.route("/search")
def search():
    title = request.args.get("title", "")
    author = request.args.get("author", "")
    genre = request.args.get("genre", "")

    if not title and not author and not genre:
        return redirect(url_for("explore"))

    results = model.search_books(
        title=title,
        author=author,
        genre=genre,
        limit=120
    )

    return render_template(
        "search_results.html",
        results=results.to_dict("records"),
        title_query=title,
        author_query=author,
        genre_query=genre,
        page_title="Hasil Pencarian",
        subtitle="Novel yang sesuai dengan kata kunci pencarian.",
        active="search"
    )

@app.route("/genres")
def genres():

    NOVEL_GENRE_ALLOWED = [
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

    allowed_lower = [g.lower() for g in NOVEL_GENRE_ALLOWED]

    filtered_genres = [
        item for item in model.genre_counts
        if item["genre"].lower() in allowed_lower
    ]

    return render_template(
        "genres.html",
        genres=filtered_genres,
        active="genre"
    )


@app.route("/genre/<genre>")
def genre_page(genre):

    books = model.search_books(
        genre=genre,
        limit=120
    )

    return render_template(
        "search_results.html",
        results=books.to_dict("records"),
        title_query="",
        author_query="",
        genre_query=genre,
        page_title=f"Genre {genre}",
        subtitle=f"Novel dengan genre {genre}.",
        active="genre"
    )

@app.route("/book/<int:book_id>")
def detail(book_id):
    book = model.get_book(book_id)

    if not book:
        flash("Novel tidak ditemukan.")
        return redirect(url_for("index"))

    recs = model.recommend_similar(book_id, top_k=TOP_K)

    return render_template(
        "detail.html",
        book=book,
        recommendations=recs.to_dict("records"),
        active="home"
    )

if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)
