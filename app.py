import streamlit as st
import pickle
import pandas as pd
import requests

# ---------------------------------------------------------
# 1. Page Configuration & Custom Dark Cinema CSS
# ---------------------------------------------------------
st.set_page_config(
    page_title="CineMatch | Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #0b0d14;
        color: #f5f5f5;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #111521;
        border-right: 1px solid #1f2638;
    }

    /* Hero Header */
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #e50914, #ff6b6b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .hero-subtitle {
        color: #9aa5b1;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }

    /* Featured Selected Movie Banner */
    .featured-box {
        background: linear-gradient(135deg, #161b29 0%, #1d2436 100%);
        border: 1px solid #2a344d;
        border-radius: 14px;
        padding: 20px;
        margin-top: 15px;
        margin-bottom: 25px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    }

    /* Movie Card Styling */
    .movie-card {
        background-color: #141926;
        border: 1px solid #232b3e;
        border-radius: 12px;
        padding: 10px;
        transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .movie-card:hover {
        transform: translateY(-6px);
        box-shadow: 0 10px 25px rgba(229, 9, 20, 0.25);
        border-color: #e50914;
    }
    .poster-img {
        width: 100%;
        height: 310px;
        object-fit: cover;
        border-radius: 8px;
        margin-bottom: 10px;
    }
    .movie-title {
        font-size: 1rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 6px;
        line-height: 1.3;
        min-height: 2.6em;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }
    .movie-meta {
        font-size: 0.85rem;
        color: #cbd5e1;
        display: flex;
        justify-content: space-between;
        align-items: center;
        background-color: #0f131d;
        padding: 5px 8px;
        border-radius: 6px;
    }
    .rating-badge {
        color: #fbbf24;
        font-weight: 600;
    }
    .year-badge {
        color: #94a3b8;
    }

    /* Primary Button Styling */
    div.stButton > button {
        background: linear-gradient(90deg, #e50914, #b80710);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
        font-size: 1rem;
        width: 100%;
        transition: all 0.2s ease;
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg, #ff1e27, #d10813);
        box-shadow: 0 4px 15px rgba(229, 9, 20, 0.4);
        color: white;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #64748b;
        font-size: 0.85rem;
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #1e293b;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. Load Data (Cached for faster performance)
# ---------------------------------------------------------
# @st.cache_resource
# def load_data():
#     movies_df = pickle.load(open('movies.pkl', 'rb'))
#     similarity_matrix = pickle.load(open('similarity.pkl', 'rb'))
#     return movies_df, similarity_matrix



from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@st.cache_resource
def load_data():
  with open("movies.pkl", "rb") as f_movies:
    movies_df = pickle.load(f_movies)

  cv = CountVectorizer(max_features=5000, stop_words="english")
  vectors = cv.fit_transform(movies_df["tags"]).toarray()
  similarity_matrix = cosine_similarity(vectors).astype("float32")

  return movies_df, similarity_matrix

movies, similarity = load_data()

# Fallback placeholder image if OMDb poster is unavailable
PLACEHOLDER_POSTER = "https://via.placeholder.com/500x750/161b29/94a3b8?text=No+Poster+Available"

# ---------------------------------------------------------
# 3. Fetch Movie Details from OMDb API
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def fetch_movie_details(movie_title):
    url = "https://www.omdbapi.com/"
    params = {
        "apikey": "301cddf0",
        "t": movie_title
    }
    default_details = {
        "poster": PLACEHOLDER_POSTER,
        "year": "N/A",
        "rating": "N/A",
        "genre": "Genre unavailable",
        "plot": "Plot summary not available for this title."
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        if data.get("Response") == "True":
            poster = data.get("Poster")
            return {
                "poster": poster if poster and poster != "N/A" else PLACEHOLDER_POSTER,
                "year": data.get("Year", "N/A"),
                "rating": data.get("imdbRating", "N/A"),
                "genre": data.get("Genre", "N/A"),
                "plot": data.get("Plot", "Plot summary not available.")
            }
        return default_details

    except requests.exceptions.RequestException:
        return default_details

# ---------------------------------------------------------
# 4. Recommendation Function
# ---------------------------------------------------------
def recommend(movie, num_recommendations=5):
    movie_index = movies[movies['title'] == movie].index[0]
    distances = sorted(
        list(enumerate(similarity[movie_index])),
        reverse=True,
        key=lambda x: x[1]
    )

    recommendations = []
    for i in distances[1 : num_recommendations + 1]:
        title = movies.iloc[i[0]].title
        details = fetch_movie_details(title)
        details["title"] = title
        recommendations.append(details)

    return recommendations

# ---------------------------------------------------------
# 5. Sidebar (Controls & Model Info)
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Preferences")
    num_recs = st.slider(
        "Number of recommendations",
        min_value=5,
        max_value=10,
        value=5,
        step=1,
        help="Choose how many similar movies you want to see."
    )

    st.markdown("---")
    st.markdown("## 🧠 How It Works")
    st.info(
        "This **Content-Based Movie Recommender** analyzes movie **overviews, genres, keywords, top cast, and directors** "
        "using **Bag of Words (CountVectorizer)** and **Cosine Similarity** to find movies closest to your selection."
    )
    st.caption(f"Database loaded: **{len(movies):,}** movies")

# ---------------------------------------------------------
# 6. Main Header & Search Section
# ---------------------------------------------------------
st.markdown('<div class="hero-title">🎬 CineMatch Recommender</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Pick a movie you love and discover similar titles tailored to its story, cast, and vibe.</div>',
    unsafe_allow_html=True
)

movie_list = movies['title'].values

col_select, col_btn = st.columns([4, 1], vertical_alignment="bottom")
with col_select:
    selected_movie_name = st.selectbox(
        "Select a movie you like:",
        movie_list,
        index=0
    )
with col_btn:
    recommend_clicked = st.button("✨ Recommend")

# ---------------------------------------------------------
# 7. Selected Movie Featured Banner
# ---------------------------------------------------------
selected_details = fetch_movie_details(selected_movie_name)

st.markdown('<div class="featured-box">', unsafe_allow_html=True)
banner_col1, banner_col2 = st.columns([1, 4], gap="medium")

with banner_col1:
    st.image(selected_details["poster"], use_container_width=True)

with banner_col2:
    st.markdown(f"### 🎯 Selected: {selected_movie_name}")
    st.markdown(
        f"**⭐ IMDb Rating:** `{selected_details['rating']}` &nbsp;|&nbsp; "
        f"**📅 Year:** `{selected_details['year']}` &nbsp;|&nbsp; "
        f"**🎭 Genre:** `{selected_details['genre']}`"
    )
    st.markdown(f"**Plot Summary:** {selected_details['plot']}")
st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------
# 8. Recommended Movies Grid
# ---------------------------------------------------------
if recommend_clicked:
    with st.spinner("🔍 Finding the best matches for you..."):
        recommended_movies = recommend(selected_movie_name, num_recs)

    st.markdown(f"### 🍿 Top {num_recs} Movies Similar to *{selected_movie_name}*")
    st.write("")

    # Display in rows of 5 cards per row so 5 to 10 cards look clean and balanced
    cards_per_row = 5
    for row_start in range(0, len(recommended_movies), cards_per_row):
        row_items = recommended_movies[row_start : row_start + cards_per_row]
        cols = st.columns(cards_per_row, gap="medium")

        for col, movie_info in zip(cols, row_items):
            with col:
                st.markdown(f"""
                <div class="movie-card">
                    <div>
                        <img src="{movie_info['poster']}" class="poster-img" alt="{movie_info['title']}">
                        <div class="movie-title" title="{movie_info['title']}">{movie_info['title']}</div>
                    </div>
                    <div class="movie-meta">
                        <span class="rating-badge">⭐ {movie_info['rating']}</span>
                        <span class="year-badge">{movie_info['year']}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                with st.expander("📖 Plot & Genre"):
                    st.caption(f"**Genre:** {movie_info['genre']}")
                    st.write(movie_info['plot'])

# ---------------------------------------------------------
# 9. Footer
# ---------------------------------------------------------
st.markdown(
    '<div class="footer">Built with Streamlit, Scikit-Learn & OMDb API • Content-Based Filtering Engine</div>',
    unsafe_allow_html=True
)
