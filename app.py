from flask import Flask, render_template, request
from src.recommender import recommend
import pickle

app = Flask(__name__)

# Load data once at startup
movies = pickle.load(open('data/movies.pkl', 'rb'))
similarity = pickle.load(open('data/similarity.pkl', 'rb'))


@app.route('/')
def home():
    """Render the home page."""
    return render_template('index.html')


@app.route('/recommend', methods=['POST'])
def recommend_movies():
    """Handle movie recommendation requests."""
    movie_name = request.form.get('movie', '').strip()
    
    if not movie_name:
        return render_template('index.html', error="Please enter a movie name.")

    result = recommend(movie_name)

    # Handle error or suggestion
    if result.get("error"):
        return render_template(
            'index.html',
            error=result["error"],
            suggestion=result.get("suggestion"),
            user_input=movie_name
        )

    # Successful recommendation
    return render_template(
        'index.html',
        movies=result["movies"],
        user_input=movie_name
    )


if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)