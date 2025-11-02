import pickle
import requests
import nltk
from nltk.stem.porter import PorterStemmer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from rapidfuzz import process, fuzz
from config import TMDB_API_KEY
import re

# Initialize stemmer and stopwords
ps = PorterStemmer()
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

# Load your data
movies = pickle.load(open('data/movies.pkl', 'rb'))
similarity = pickle.load(open('data/similarity.pkl', 'rb'))


def clean_text(text):
    """Lowercase and remove non-alphabetic characters"""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return text


def stem_text_for_title(text):
    """
    Tokenize, remove stopwords (the, a, an, etc.), and stem text for title matching.
    """
    if not isinstance(text, str):
        return ""
    tokens = word_tokenize(text.lower())
    # Remove stopwords and stem
    filtered_tokens = [ps.stem(word) for word in tokens if word.isalnum() and word not in stop_words]
    return " ".join(filtered_tokens)


def fetch_poster(movie_id):
    """
    Fetch movie poster from TMDB using movie_id.
    """
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}&language=en-US"
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        data = response.json()
        poster_path = data.get('poster_path')

        if poster_path:
            return f"https://image.tmdb.org/t/p/w500{poster_path}"
        else:
            return "https://via.placeholder.com/200x300?text=No+Poster"
    except Exception as e:
        print(f"⚠️ Error fetching poster for movie_id {movie_id}: {e}")
        return "https://via.placeholder.com/200x300?text=Error"


def fuzzy_match(movie_name):
    """
    Use RapidFuzz to find the closest movie name match.
    Returns: (matched_title, matched_index) or (None, None)
    """
    titles = movies['title'].values
    result = process.extractOne(movie_name, titles, scorer=fuzz.WRatio)
    
    if result and result[1] > 70:
        match, score, idx = result
        return match, idx
    return None, None


def recommend(movie_name):
    """
    Recommend top 5 similar movies with stemming + stopword removal + fuzzy match.
    """
    if not movie_name or not isinstance(movie_name, str):
        return {"error": "Please enter a valid movie name."}

    movie_name_cleaned = movie_name.strip()
    # ✅ Remove stopwords like 'the', 'a', 'an' before matching
    movie_name_stemmed = stem_text_for_title(clean_text(movie_name_cleaned))

    # Try exact match on stemmed titles (without stopwords)
    matching_indices = movies[movies['title_stemmed'] == movie_name_stemmed].index
    
    if len(matching_indices) > 0:
        index = matching_indices[0]
        actual_title = movies.iloc[index]['title']
    else:
        # Try fuzzy match on original titles
        close_match, idx = fuzzy_match(movie_name_cleaned)
        if close_match:
            return {
                "error": f"Movie '{movie_name_cleaned}' not found. Did you mean '{close_match}'?",
                "suggestion": close_match
            }
        else:
            return {"error": "Movie not found. Please try another title."}

    # Get recommendations
    distances = similarity[index]
    movie_list = sorted(
        list(enumerate(distances)), reverse=True, key=lambda x: x[1]
    )[1:6]

    recommended_movies = []
    for i in movie_list:
        movie_id = movies.iloc[i[0]].movie_id
        title = movies.iloc[i[0]].title
        poster_url = fetch_poster(movie_id)
        recommended_movies.append({"title": title, "poster": poster_url})

    return {
        "movies": recommended_movies,
        "searched_title": actual_title
    }