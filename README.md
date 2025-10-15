# AI Content Recommendation System

A production-ready content recommendation system that uses advanced NLP techniques to suggest similar content based on textual analysis. This project demonstrates multiple recommendation algorithms including TF-IDF, BERT embeddings, and hybrid approaches.

## Features

- **Multiple Recommendation Algorithms**: TF-IDF, BERT embeddings, and hybrid approaches
- **Comprehensive Content Database**: Mock database with diverse content types (articles, videos, podcasts, courses)
- **Modern Web Interface**: Interactive Streamlit UI with visualizations and analytics
- **Advanced Filtering**: Filter recommendations by content type, category, and difficulty
- **Configuration System**: Flexible configuration management for different environments
- **Evaluation Metrics**: Built-in evaluation tools for recommendation quality
- **Performance Testing**: Benchmarking utilities for speed and memory usage
- **Unit Tests**: Comprehensive test suite with pytest

## Quick Start

### Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/AI-Content-Recommendation-System.git
cd AI-Content-Recommendation-System
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Basic Usage

```python
from mock_database import get_all_content
from recommendation_engine import ContentRecommendationEngine, RecommendationConfig

# Load content data
content_data = get_all_content()

# Initialize recommendation engine
config = RecommendationConfig(algorithm="hybrid", top_k=5)
engine = ContentRecommendationEngine(config)
engine.load_content(content_data)

# Get recommendations
recommendations = engine.recommend(content_id="art_001")
```

### Web Interface

Launch the interactive web application:

```bash
streamlit run app.py
```

## Algorithms

### 1. TF-IDF (Term Frequency-Inverse Document Frequency)
- Traditional keyword-based similarity
- Fast and lightweight
- Good for exact keyword matching

### 2. BERT Embeddings
- Semantic similarity using transformer models
- Better understanding of context and meaning
- More accurate but computationally intensive

### 3. Hybrid Approach
- Combines TF-IDF and BERT embeddings
- Balances speed and accuracy
- Weighted combination of both methods

## Architecture

```
├── 0196.py                 # Main entry point with examples
├── mock_database.py        # Comprehensive content database
├── recommendation_engine.py # Core recommendation algorithms
├── config.py              # Configuration management
├── app.py                 # Streamlit web interface
├── tests.py               # Unit tests and evaluation
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## 🔧 Configuration

The system supports flexible configuration through multiple methods:

### Environment Variables
```bash
export ML_ALGORITHM="hybrid"
export BERT_MODEL="all-MiniLM-L6-v2"
export TOP_K=5
```

### Configuration Files
```python
from config import ConfigManager, load_preset_config

# Load preset configurations
config = load_preset_config("balanced_hybrid")
```

### Available Presets
- `fast_tfidf`: Optimized for speed
- `accurate_bert`: Optimized for accuracy
- `balanced_hybrid`: Balanced approach
- `research_mode`: Extended analysis mode

## Evaluation Metrics

The system includes comprehensive evaluation tools:

- **Precision@K**: Relevance of top-K recommendations
- **Coverage**: Percentage of content items recommended
- **Diversity**: Category distribution of recommendations
- **Performance**: Speed and memory usage benchmarks

```python
from tests import RecommendationEvaluator

evaluator = RecommendationEvaluator(engine, test_data)
metrics = evaluator.evaluate_all()
print(f"Precision@5: {metrics['precision_at_k']:.3f}")
```

## Testing

Run the comprehensive test suite:

```bash
# Run all tests
python tests.py

# Run with pytest (if installed)
pytest tests.py -v
```

## Content Database

The mock database includes diverse content types:

- **Articles**: Technical articles with metadata
- **Videos**: Educational videos with duration and views
- **Podcasts**: Audio content with episode information
- **Courses**: Structured learning content with enrollments

Each content item includes:
- Title and description
- Tags and categories
- Difficulty levels
- Popularity metrics
- Author information

## Web Interface Features

The Streamlit application provides:

- **Content Overview**: Dashboard with statistics and visualizations
- **Recommendations**: Interactive recommendation interface
- **Similarity Analysis**: Detailed similarity analysis and visualizations
- **Algorithm Comparison**: Side-by-side algorithm performance comparison

## Advanced Features

### Similarity Analysis
```python
analysis = engine.get_similarity_analysis("content_id")
print(f"Mean similarity: {analysis['similarity_distribution']['mean']:.3f}")
```

### Performance Benchmarking
```python
from tests import PerformanceTester

benchmark = PerformanceTester.benchmark_recommendation_speed(
    engine, test_queries, iterations=10
)
print(f"Queries per second: {benchmark['queries_per_second']:.2f}")
```

## Development

### Adding New Algorithms

1. Extend the `ContentRecommendationEngine` class
2. Implement the new algorithm in `_compute_similarity_matrix()`
3. Add configuration options in `RecommendationConfig`
4. Update tests and documentation

### Adding New Content Types

1. Extend the `CONTENT_DATABASE` in `mock_database.py`
2. Update the content preparation logic
3. Modify the UI to handle new content types

## API Reference

### ContentRecommendationEngine

```python
class ContentRecommendationEngine:
    def __init__(self, config: RecommendationConfig)
    def load_content(self, content_data: List[Dict[str, Any]])
    def recommend(self, content_id: str = None, query: str = None, 
                 content_type: str = None, category: str = None, 
                 difficulty: str = None) -> List[Dict[str, Any]]
    def get_similarity_analysis(self, content_id: str) -> Dict[str, Any]
```

### RecommendationConfig

```python
@dataclass
class RecommendationConfig:
    algorithm: str = "hybrid"
    top_k: int = 5
    min_similarity: float = 0.1
    bert_model: str = "all-MiniLM-L6-v2"
    tfidf_max_features: int = 5000
    tfidf_ngram_range: tuple = (1, 2)
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

This project is part of the "1000 AI Projects" series and is available under the MIT License.

## Acknowledgments

- scikit-learn for TF-IDF implementation
- sentence-transformers for BERT embeddings
- Streamlit for the web interface
- Plotly for visualizations

## Future Enhancements

- [ ] Real database integration (PostgreSQL, MongoDB)
- [ ] User behavior tracking and collaborative filtering
- [ ] A/B testing framework for recommendation algorithms
- [ ] Real-time recommendation updates
- [ ] Multi-language support
- [ ] Advanced visualization dashboards
- [ ] API endpoints for external integration
- [ ] Docker containerization
- [ ] Cloud deployment configurations


# AI-Content-Recommendation-System
