# 🎬 Movie Recommender System

A content-based movie recommendation system built with Flask, scikit-learn, and TMDB API. Get personalized movie recommendations based on your favorite films!

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-3.0.0-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## ✨ Features

- **Smart Matching**: Handles typos and variations (e.g., "avengers" matches "The Avengers")
- **Content-Based Filtering**: Uses movie metadata (genres, cast, crew, keywords, overview)
- **Fuzzy Search**: Suggests similar titles when exact match isn't found
- **Real-time Posters**: Fetches movie posters from TMDB API
- **Stemming & NLP**: Advanced text processing with NLTK
- **5000+ Movies**: Comprehensive TMDB dataset

## 🚀 Demo

![Demo Screenshot](screenshots/demo.gif)

## 📁 Project Structure

```
movie-recommender-flask/
│
├── app.py                      # Flask application
├── config.py.example           # API key template
├── requirements.txt            # Python dependencies
│
├── src/
│   ├── preprocess.py          # Dataset preprocessing
│   └── recommender.py         # Recommendation engine
│
├── data/
│   ├── tmdb/
│   │   ├── tmdb_5000_movies.csv
│   │   └── tmdb_5000_credits.csv
│   ├── movies.pkl             # Processed movie data
│   └── similarity.pkl         # Cosine similarity matrix
│
├── templates/
│   └── index.html             # Frontend UI
│
└── static/
    ├── css/
    └── js/
```

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- TMDB API key ([Get it here](https://www.themoviedb.org/settings/api))

### Setup Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/movie-recommender-flask.git
   cd movie-recommender-flask
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download NLTK data**
   ```python
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
   ```

5. **Setup TMDB API Key**
   ```bash
   # Copy the example config
   cp config.py.example config.py
   
   # Edit config.py and add your API key
   # TMDB_API_KEY = "your_actual_api_key_here"
   ```

6. **Download Dataset**
   
   Download the TMDB 5000 dataset:
   - [tmdb_5000_movies.csv](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
   - [tmdb_5000_credits.csv](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
   
   Place them in `data/tmdb/` folder.

7. **Preprocess Data**
   ```bash
   python src/preprocess.py
   ```
   
   This will generate `movies.pkl` and `similarity.pkl` in the `data/` folder.

8. **Run the application**
   ```bash
   python app.py
   ```
   
   Open your browser and visit: `http://127.0.0.1:5000`

## 🎯 Usage

1. Enter a movie name in the search box (e.g., "Avatar", "Inception", "avengers")
2. Click "Get Recommendations"
3. View 5 similar movies with posters

**Examples:**
- "The Dark Knight" → Batman Begins, The Prestige, Inception...
- "avengers" → Matches "The Avengers" automatically
- "inceptoin" → Suggests "Inception" (typo correction)

## 🧠 How It Works

### 1. Data Preprocessing
- Extracts features: genres, keywords, cast, crew, overview
- Applies text cleaning, stemming, and stopword removal
- Creates TF-IDF vectors using CountVectorizer
- Computes cosine similarity matrix

### 2. Recommendation Algorithm
```python
# User inputs: "avengers"
→ Clean text: "avengers"
→ Remove stopwords: "avengers"
→ Stem: "aveng"
→ Match in database: "The Avengers" (stemmed: "aveng")
→ Find top 5 most similar movies using cosine similarity
→ Fetch posters from TMDB API
→ Display results
```

### 3. Technologies Used
- **Flask**: Web framework
- **Pandas**: Data manipulation
- **scikit-learn**: Cosine similarity, CountVectorizer
- **NLTK**: Text processing, stemming
- **RapidFuzz**: Fuzzy string matching
- **TMDB API**: Movie posters and metadata

## 📊 Dataset Information

- **Source**: TMDB 5000 Movie Dataset
- **Movies**: ~4800 movies
- **Features**: Title, genres, keywords, cast, crew, overview, budget, revenue
- **Time Period**: Various decades up to 2017

## 🔧 Configuration

### Customize Number of Recommendations

Edit `src/recommender.py`:
```python
# Change from 5 to your desired number
)[1:6]  # Recommends 5 movies
```

### Adjust Fuzzy Match Threshold

```python
if result and result[1] > 70:  # 70% similarity threshold
```

## 🐛 Troubleshooting

**Issue**: `KeyError: 'title_stemmed'`
- **Solution**: Run `python src/preprocess.py` to regenerate data files

**Issue**: `API key invalid`
- **Solution**: Check your TMDB API key in `config.py`

**Issue**: `nltk.download() fails`
- **Solution**: Manually download from [NLTK Data](https://www.nltk.org/data.html)

**Issue**: Movie not found
- **Solution**: Try variations or check if it exists in the dataset

## 📝 API Reference

### Recommend Endpoint
```
POST /recommend
Body: movie=<movie_name>
Returns: JSON with 5 movie recommendations
```

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [TMDB](https://www.themoviedb.org/) for the movie database and API
- [Kaggle](https://www.kaggle.com/) for the dataset
- Flask community for excellent documentation


## 🔮 Future Enhancements

- [ ] Add user ratings integration
- [ ] Implement collaborative filtering
- [ ] Deploy to Heroku/AWS
- [ ] Add movie trailers
- [ ] Dark mode UI
- [ ] Search history
- [ ] Mobile responsive design improvements

---

⭐ **Star this repo if you found it helpful!**