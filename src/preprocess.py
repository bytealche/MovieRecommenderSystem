"""
preprocess.py
----------------------------------------
Preprocesses TMDB 5000 dataset to build
movies.pkl and similarity.pkl for the Flask recommender.

Usage:
    python src/preprocess.py
----------------------------------------
"""

import os, ast, pickle, re
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.stem.porter import PorterStemmer
from nltk.corpus import stopwords

# Download tokenizer data if not already
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# --- Paths ---
BASE_DIR = os.path.join(os.path.dirname(__file__), '..')
TMDB_DIR = os.path.join(BASE_DIR, 'data', 'tmdb')
OUTPUT_DIR = os.path.join(BASE_DIR, 'data')

MOVIES_CSV = os.path.join(TMDB_DIR, 'tmdb_5000_movies.csv')
CREDITS_CSV = os.path.join(TMDB_DIR, 'tmdb_5000_credits.csv')


# --- Helper functions ---
def convert(obj):
    """Convert JSON-like string list to string of names"""
    try:
        return " ".join([i["name"] for i in ast.literal_eval(obj)])
    except Exception:
        return ""


def fetch_director(obj):
    """Extract director name from crew list"""
    try:
        for i in ast.literal_eval(obj):
            if i.get("job") == "Director":
                return i.get("name", "")
    except Exception:
        return ""


def clean_text(text):
    """Lowercase and remove non-alphabetic characters"""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return text


def stem_text(text):
    """Tokenize and stem words"""
    tokens = nltk.word_tokenize(text)
    return " ".join([ps.stem(word) for word in tokens])


def stem_text_for_title(text):
    """Tokenize, remove stopwords, and stem words for title matching"""
    tokens = nltk.word_tokenize(text)
    # Remove stopwords like 'the', 'a', 'an', etc.
    filtered_tokens = [ps.stem(word) for word in tokens if word not in stop_words]
    return " ".join(filtered_tokens)


# --- Main Preprocessing ---
def main():
    if not os.path.exists(MOVIES_CSV) or not os.path.exists(CREDITS_CSV):
        print("❌ TMDB CSV files not found. Place tmdb_5000_movies.csv and tmdb_5000_credits.csv under data/tmdb/")
        return

    print("🔹 Loading datasets...")
    movies = pd.read_csv(MOVIES_CSV)
    credits = pd.read_csv(CREDITS_CSV)

    print("🔹 Merging datasets on 'title'...")
    movies = movies.merge(credits, on="title")

    # Select useful columns only
    movies = movies[["movie_id", "title", "overview", "genres", "keywords", "cast", "crew"]]

    print("🔹 Extracting features...")
    movies["genres"] = movies["genres"].apply(convert)
    movies["keywords"] = movies["keywords"].apply(convert)
    movies["cast"] = movies["cast"].apply(convert)
    movies["crew"] = movies["crew"].apply(fetch_director)

    print("🔹 Creating 'tags' column...")
    movies["tags"] = (
        movies["overview"].fillna("")
        + " "
        + movies["genres"]
        + " "
        + movies["keywords"]
        + " "
        + movies["cast"]
        + " "
        + movies["crew"]
    )

    new_df = movies[["movie_id", "title", "tags"]].copy()
    new_df["tags"] = new_df["tags"].fillna("").astype(str)

    print("🔹 Cleaning + stemming text...")
    new_df["tags"] = new_df["tags"].apply(clean_text)
    new_df["tags"] = new_df["tags"].apply(stem_text)
    
    # ✅ Create a stemmed version of the title WITHOUT stopwords for matching
    print("🔹 Creating stemmed title column (removing 'the', 'a', 'an', etc.)...")
    new_df["title_stemmed"] = new_df["title"].apply(lambda x: stem_text_for_title(clean_text(x)))

    print("🔹 Generating word vectors...")
    cv = CountVectorizer(max_features=5000, stop_words="english")
    vectors = cv.fit_transform(new_df["tags"]).toarray()

    print("🔹 Computing cosine similarity matrix...")
    similarity = cosine_similarity(vectors)

    print("💾 Saving pickles...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pickle.dump(new_df, open(os.path.join(OUTPUT_DIR, "movies.pkl"), "wb"))
    pickle.dump(similarity, open(os.path.join(OUTPUT_DIR, "similarity.pkl"), "wb"))

    print("✅ Preprocessing complete!")
    print(f"→ Processed {len(new_df)} movies")
    print("→ movies.pkl and similarity.pkl saved in 'data/'")
    print(f"→ Columns: {list(new_df.columns)}")


if __name__ == "__main__":
    main()