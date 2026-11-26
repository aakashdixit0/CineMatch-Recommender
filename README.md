# 🎬 CineMatch — Movie Recommender System

CineMatch is a content-based movie recommendation web application built with **Streamlit**, **Scikit-Learn**, and the **OMDb API**. Select a movie you enjoy to preview its details and discover similar movies based on story, genres, keywords, cast, and director.

## ✨ Key Features

- **Dark Cinema UI:** Modern OTT-inspired dark theme with responsive movie cards and hover effects.
- **Selected Movie Banner:** Displays the poster, IMDb rating, release year, genre, and plot summary of the chosen movie.
- **Customizable Recommendations:** Adjust the number of recommended movies (from **5 to 10**) using the sidebar slider.
- **Rich Movie Metadata:** Fetches posters, IMDb ratings, release years, genres, and plots via the OMDb API with caching and fallback placeholders.
- **Expandable Plot View:** View each recommended movie's genre and plot summary directly below its card.

## 🧠 How It Works

1. **Data Preprocessing & Tag Creation:** Merges the movies and credits datasets, cleans missing entries, extracts top cast members and the director, removes spaces in multi-word tags, and combines `overview`, `genres`, `keywords`, `cast`, and `crew` into a single `tags` feature.
2. **Text Stemming & Vectorization:** Applies Porter stemming and converts text tags into numerical vectors using `CountVectorizer` (`max_features=5000`, English stop words removed).
3. **Similarity Calculation:** Computes pairwise `cosine_similarity` across movie vectors to rank and return the closest matches.

## 📊 Dataset & APIs

- **Dataset:** TMDB 5000 Movies & Credits dataset (`tmdb_5000_movies.csv` and `tmdb_5000_credits.csv`).
- **Metadata & Posters:** [OMDb API](https://www.omdbapi.com/) for movie posters, ratings, release years, genres, and plots.

## 📁 Project Structure

- `app.py` — Streamlit web application and UI layout.
- `Movie-Recommender-System.ipynb` — Jupyter/Colab notebook for data preprocessing, vectorization, similarity calculation, and exporting `.pkl` artifacts.
- `movies.pkl` — Processed movie dataset used by the app.
- `similarity.pkl` — Precomputed cosine similarity matrix.
- `requirements.txt` — Python dependencies required to run the project.
- `README.md` — Project documentation.

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd "Movie Recommender System"