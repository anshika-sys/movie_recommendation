# app.py — Your Movie Recommendation API

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import ast
import kagglehub
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Setup ──────────────────────────────────────────────
app = Flask(__name__)
CORS(app)  # Allows frontend to talk to this server

print("⏳ Loading dataset and building model...")

# ── Load Data ──────────────────────────────────────────
df = pd.read_csv("tmdb_5000_movies.csv")

# ── Clean & Prepare ────────────────────────────────────
df['overview'] = df['overview'].fillna('')


def extract_genres(genre_str):
    try:
        genres = ast.literal_eval(genre_str)
        return ' '.join([g['name'] for g in genres])
    except:
        return ''


df['genre_text'] = df['genres'].apply(extract_genres)
df['combined_features'] = df['overview'] + ' ' + df['genre_text']

# ── Build TF-IDF Model ─────────────────────────────────
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
tfidf_matrix = tfidf.fit_transform(df['combined_features'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
indices = pd.Series(df.index, index=df['title']).drop_duplicates()

print("✅ Model ready! Starting server...")

# ── API Routes ─────────────────────────────────────────

# Route 1: Recommend movies


@app.route('/recommend', methods=['GET'])
def recommend():
    movie_title = request.args.get('movie', '')

    if not movie_title:
        return jsonify({'error': 'No movie title provided'}), 400

    if movie_title not in indices:
        return jsonify({'error': f'Movie "{movie_title}" not found'}), 404

    idx = indices[movie_title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:11]  # Top 10

    results = []
    for i, score in sim_scores:
        results.append({
            'title':      df.iloc[i]['title'],
            'rating':     round(float(df.iloc[i]['vote_average']), 1),
            'genres':     df.iloc[i]['genre_text'],
            'similarity': round(float(score), 3),
            'overview':   df.iloc[i]['overview'][:150] + '...'
        })

    return jsonify({
        'query': movie_title,
        'recommendations': results
    })


# Route 2: Search movies by keyword
@app.route('/search', methods=['GET'])
def search():
    keyword = request.args.get('q', '').lower()
    if not keyword:
        return jsonify([])

    matches = df[df['title'].str.lower().str.contains(
        keyword, na=False)]['title'].tolist()
    return jsonify(matches[:10])


# Route 3: Health check (just to confirm server is running)
@app.route('/', methods=['GET'])
def home():
    return jsonify({'status': 'CineMatch API is running!'})


# ── Start Server ───────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, port=5000)
