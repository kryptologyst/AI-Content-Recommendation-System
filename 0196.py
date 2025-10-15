# Project 196. Content recommendation based on text
# Description:
# A modern content-based recommender system that suggests similar content using advanced NLP techniques.
# This project demonstrates TF-IDF vectorization, BERT embeddings, and hybrid approaches for content recommendation.

# Modern Python Implementation: Advanced Content Recommender
# Features:
# - Multiple recommendation algorithms (TF-IDF, BERT, Hybrid)
# - Comprehensive mock database with diverse content types
# - Modern web UI with Streamlit
# - Configuration system and evaluation metrics
# - Unit tests and performance benchmarking

# Quick Start Example
from mock_database import get_all_content
from recommendation_engine import ContentRecommendationEngine, RecommendationConfig

# Load content data
content_data = get_all_content()

# Initialize recommendation engine with hybrid algorithm
config = RecommendationConfig(algorithm="hybrid", top_k=3)
engine = ContentRecommendationEngine(config)
engine.load_content(content_data)

# Get recommendations for a specific content item
recommendations = engine.recommend(content_id="art_001")  # Introduction to AI

print(f"🧠 Modern Recommendations for: \"{engine.content_data[engine.content_index['art_001']]['title']}\"\n")
for i, rec in enumerate(recommendations, 1):
    print(f"{i}. {rec['title']} (Score: {rec['similarity_score']:.3f})")
    print(f"   Type: {rec['content_type']}, Category: {rec['category']}")
    print(f"   → {rec['content'][:80]}...\n")

# Query-based recommendations
query_recommendations = engine.recommend(query="machine learning neural networks")
print(f"🔍 Query-based recommendations for: 'machine learning neural networks'\n")
for i, rec in enumerate(query_recommendations, 1):
    print(f"{i}. {rec['title']} (Score: {rec['similarity_score']:.3f})")
    print(f"   Type: {rec['content_type']}, Category: {rec['category']}\n")

# 🚀 To run the full application:
# streamlit run app.py

# 🧪 To run tests:
# python tests.py

# 📊 What This Modern Project Demonstrates:
# - Advanced NLP techniques (TF-IDF + BERT embeddings)
# - Hybrid recommendation algorithms combining multiple approaches
# - Comprehensive content database with metadata
# - Modern web interface with visualizations
# - Configuration management and evaluation metrics
# - Production-ready code with testing and documentation