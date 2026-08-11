
# WEBSITE REKOMENDASI NOVEL DARK SIDEBAR FINAL

Versi ini dibuat berdasarkan contoh yang kamu kirim.

Perubahan:
- Sidebar hanya: Home, Cari, Genre.
- Tidak ada menu Fantasy/Romance/Mystery di sidebar.
- Halaman Genre menampilkan semua genre dari dataset, bukan cuma 3 atau 5 genre.
- Data novel ditampilkan dari database/CSV yang ada di folder data.
- Klik novel -> detail novel -> rekomendasi novel terkait.

## Cara pakai

1. Extract ZIP.
2. Masukkan file berikut ke folder `data/`:
   - Book_Details.csv
   - book_reviews.db

3. Hapus file model lama kalau ada:
   - models/novel_search_model.pkl

4. Jalankan:

```bash
pip install -r requirements.txt
python app.py
```

5. Buka browser:

```text
http://127.0.0.1:5000
```

## Catatan penting

Kalau genre belum berubah atau masih sedikit, hapus dulu:

```text
models/novel_search_model.pkl
```

Karena model menyimpan cache data lama.
