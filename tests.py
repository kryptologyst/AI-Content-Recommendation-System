"""
Unit tests and evaluation metrics for the Content Recommendation System
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock, patch
from typing import List, Dict, Any

# Import our modules
from mock_database import get_all_content, search_content, get_popular_content
from recommendation_engine import ContentRecommendationEngine, RecommendationConfig
from config import ConfigManager, load_preset_config

class TestMockDatabase:
    """Test cases for mock database functionality"""
    
    def test_get_all_content(self):
        """Test getting all content from database"""
        content = get_all_content()
        assert isinstance(content, list)
        assert len(content) > 0
        
        # Check that all items have required fields
        for item in content:
            assert 'id' in item
            assert 'title' in item
            assert 'content' in item
            assert 'content_type' in item
    
    def test_search_content(self):
        """Test content search functionality"""
        # Test search for AI-related content
        ai_content = search_content("AI")
        assert isinstance(ai_content, list)
        
        # Check that results contain AI-related terms
        for item in ai_content:
            text = f"{item['title']} {item['content']} {' '.join(item.get('tags', []))}"
            assert "ai" in text.lower() or "artificial intelligence" in text.lower()
    
    def test_get_popular_content(self):
        """Test getting popular content"""
        popular = get_popular_content(5)
        assert isinstance(popular, list)
        assert len(popular) <= 5
        
        # Check that results are sorted by popularity
        if len(popular) > 1:
            for i in range(len(popular) - 1):
                current_views = popular[i].get('views', popular[i].get('enrollments', 0))
                next_views = popular[i + 1].get('views', popular[i + 1].get('enrollments', 0))
                assert current_views >= next_views

class TestRecommendationEngine:
    """Test cases for recommendation engine"""
    
    @pytest.fixture
    def sample_content(self):
        """Sample content for testing"""
        return [
            {
                "id": "test_001",
                "title": "Machine Learning Basics",
                "content": "Introduction to machine learning algorithms and techniques",
                "tags": ["machine learning", "algorithms", "basics"],
                "content_type": "article",
                "category": "AI/ML",
                "difficulty": "beginner"
            },
            {
                "id": "test_002", 
                "title": "Deep Learning Fundamentals",
                "content": "Neural networks and deep learning concepts",
                "tags": ["deep learning", "neural networks", "fundamentals"],
                "content_type": "article",
                "category": "AI/ML",
                "difficulty": "intermediate"
            },
            {
                "id": "test_003",
                "title": "Python Programming",
                "content": "Learn Python programming language",
                "tags": ["python", "programming", "language"],
                "content_type": "course",
                "category": "Programming",
                "difficulty": "beginner"
            }
        ]
    
    def test_tfidf_recommendation(self, sample_content):
        """Test TF-IDF based recommendations"""
        config = RecommendationConfig(algorithm="tfidf", top_k=2)
        engine = ContentRecommendationEngine(config)
        engine.load_content(sample_content)
        
        # Test recommendation by content ID
        recommendations = engine.recommend(content_id="test_001")
        assert isinstance(recommendations, list)
        assert len(recommendations) <= 2
        
        # Check that recommendations don't include the original item
        for rec in recommendations:
            assert rec['id'] != "test_001"
            assert 'similarity_score' in rec
    
    def test_query_recommendation(self, sample_content):
        """Test query-based recommendations"""
        config = RecommendationConfig(algorithm="tfidf", top_k=2)
        engine = ContentRecommendationEngine(config)
        engine.load_content(sample_content)
        
        # Test recommendation by query
        recommendations = engine.recommend(query="machine learning")
        assert isinstance(recommendations, list)
        assert len(recommendations) <= 2
        
        # Check that results have similarity scores
        for rec in recommendations:
            assert 'similarity_score' in rec
            assert rec['similarity_score'] >= 0
    
    def test_filtering(self, sample_content):
        """Test recommendation filtering"""
        config = RecommendationConfig(algorithm="tfidf", top_k=10)
        engine = ContentRecommendationEngine(config)
        engine.load_content(sample_content)
        
        # Test filtering by content type
        recommendations = engine.recommend(
            content_id="test_001",
            content_type="article"
        )
        
        for rec in recommendations:
            assert rec['content_type'] == "article"
    
    def test_similarity_analysis(self, sample_content):
        """Test similarity analysis functionality"""
        config = RecommendationConfig(algorithm="tfidf")
        engine = ContentRecommendationEngine(config)
        engine.load_content(sample_content)
        
        analysis = engine.get_similarity_analysis("test_001")
        
        assert 'content_id' in analysis
        assert 'similarity_distribution' in analysis
        assert 'top_similar' in analysis
        
        # Check similarity distribution
        dist = analysis['similarity_distribution']
        assert 'mean' in dist
        assert 'std' in dist
        assert 'min' in dist
        assert 'max' in dist
        
        # Check top similar items
        assert isinstance(analysis['top_similar'], list)

class TestConfiguration:
    """Test cases for configuration system"""
    
    def test_default_config(self):
        """Test default configuration creation"""
        config_manager = ConfigManager("test_config.json")
        config = config_manager.get_config()
        
        assert config.ml.algorithm == "hybrid"
        assert config.ml.top_k == 5
        assert config.environment == "development"
    
    def test_preset_configs(self):
        """Test preset configuration loading"""
        presets = ["fast_tfidf", "accurate_bert", "balanced_hybrid", "research_mode"]
        
        for preset in presets:
            config = load_preset_config(preset)
            assert config.ml.algorithm in ["tfidf", "bert", "hybrid"]
            assert config.ml.top_k > 0
    
    def test_environment_config(self):
        """Test environment-specific configurations"""
        config_manager = ConfigManager("test_env_config.json")
        
        # Test production config
        config_manager.create_environment_config("production")
        assert config_manager.config.ml.use_gpu == True
        assert config_manager.config.debug == False
        
        # Test development config
        config_manager.create_environment_config("development")
        assert config_manager.config.debug == True

class RecommendationEvaluator:
    """Evaluation metrics for recommendation systems"""
    
    def __init__(self, engine: ContentRecommendationEngine, test_data: List[Dict[str, Any]]):
        self.engine = engine
        self.test_data = test_data
    
    def precision_at_k(self, k: int = 5) -> float:
        """Calculate precision@k for recommendations"""
        total_precision = 0
        valid_tests = 0
        
        for item in self.test_data:
            try:
                recommendations = self.engine.recommend(content_id=item['id'], top_k=k)
                
                if recommendations:
                    # Simple relevance check: same category or similar tags
                    relevant_count = 0
                    for rec in recommendations:
                        if (rec['category'] == item['category'] or 
                            any(tag in rec.get('tags', []) for tag in item.get('tags', []))):
                            relevant_count += 1
                    
                    precision = relevant_count / len(recommendations)
                    total_precision += precision
                    valid_tests += 1
                    
            except Exception:
                continue
        
        return total_precision / valid_tests if valid_tests > 0 else 0
    
    def coverage(self) -> float:
        """Calculate recommendation coverage"""
        recommended_items = set()
        total_items = len(self.engine.content_data)
        
        for item in self.test_data:
            try:
                recommendations = self.engine.recommend(content_id=item['id'])
                for rec in recommendations:
                    recommended_items.add(rec['id'])
            except Exception:
                continue
        
        return len(recommended_items) / total_items
    
    def diversity(self) -> float:
        """Calculate recommendation diversity based on categories"""
        category_counts = {}
        total_recommendations = 0
        
        for item in self.test_data:
            try:
                recommendations = self.engine.recommend(content_id=item['id'])
                for rec in recommendations:
                    category = rec['category']
                    category_counts[category] = category_counts.get(category, 0) + 1
                    total_recommendations += 1
            except Exception:
                continue
        
        if total_recommendations == 0:
            return 0
        
        # Calculate entropy-based diversity
        entropy = 0
        for count in category_counts.values():
            p = count / total_recommendations
            if p > 0:
                entropy -= p * np.log2(p)
        
        return entropy
    
    def evaluate_all(self, k: int = 5) -> Dict[str, float]:
        """Run all evaluation metrics"""
        return {
            'precision_at_k': self.precision_at_k(k),
            'coverage': self.coverage(),
            'diversity': self.diversity()
        }

# Performance testing
class PerformanceTester:
    """Performance testing utilities"""
    
    @staticmethod
    def benchmark_recommendation_speed(engine: ContentRecommendationEngine, 
                                     test_queries: List[str], 
                                     iterations: int = 10) -> Dict[str, float]:
        """Benchmark recommendation generation speed"""
        import time
        
        times = []
        
        for _ in range(iterations):
            start_time = time.time()
            
            for query in test_queries:
                try:
                    engine.recommend(query=query)
                except Exception:
                    continue
            
            end_time = time.time()
            times.append(end_time - start_time)
        
        return {
            'mean_time': np.mean(times),
            'std_time': np.std(times),
            'min_time': np.min(times),
            'max_time': np.max(times),
            'queries_per_second': len(test_queries) / np.mean(times)
        }
    
    @staticmethod
    def memory_usage_test(engine: ContentRecommendationEngine) -> Dict[str, Any]:
        """Test memory usage of the recommendation engine"""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        memory_info = process.memory_info()
        
        return {
            'rss_mb': memory_info.rss / 1024 / 1024,  # Resident Set Size
            'vms_mb': memory_info.vms / 1024 / 1024,  # Virtual Memory Size
            'tfidf_matrix_size': engine.tfidf_matrix.nbytes / 1024 / 1024 if engine.tfidf_matrix is not None else 0,
            'bert_embeddings_size': engine.bert_embeddings.nbytes / 1024 / 1024 if engine.bert_embeddings is not None else 0
        }

# Integration tests
class TestIntegration:
    """Integration tests for the complete system"""
    
    def test_end_to_end_recommendation(self):
        """Test complete recommendation pipeline"""
        # Load real content data
        content_data = get_all_content()
        
        # Test different algorithms
        algorithms = ["tfidf", "bert", "hybrid"]
        
        for algorithm in algorithms:
            try:
                config = RecommendationConfig(algorithm=algorithm, top_k=3)
                engine = ContentRecommendationEngine(config)
                engine.load_content(content_data)
                
                # Test recommendation
                recommendations = engine.recommend(content_id=content_data[0]['id'])
                assert isinstance(recommendations, list)
                
                # Test query recommendation
                query_recs = engine.recommend(query="machine learning")
                assert isinstance(query_recs, list)
                
            except Exception as e:
                # Skip if BERT model not available
                if "BERT" in str(e):
                    continue
                raise
    
    def test_ui_integration(self):
        """Test UI integration (mock test)"""
        # This would test the Streamlit app integration
        # For now, just verify that the app can be imported
        try:
            import app
            assert hasattr(app, 'main')
        except ImportError:
            pytest.skip("Streamlit not available")

# Run tests
if __name__ == "__main__":
    # Run basic tests
    print("Running basic tests...")
    
    # Test database
    print("Testing database...")
    test_db = TestMockDatabase()
    test_db.test_get_all_content()
    test_db.test_search_content()
    test_db.test_get_popular_content()
    print("✓ Database tests passed")
    
    # Test configuration
    print("Testing configuration...")
    test_config = TestConfiguration()
    test_config.test_default_config()
    test_config.test_preset_configs()
    print("✓ Configuration tests passed")
    
    # Test recommendation engine with sample data
    print("Testing recommendation engine...")
    sample_content = [
        {
            "id": "test_001",
            "title": "Machine Learning Basics",
            "content": "Introduction to machine learning algorithms and techniques",
            "tags": ["machine learning", "algorithms", "basics"],
            "content_type": "article",
            "category": "AI/ML",
            "difficulty": "beginner"
        },
        {
            "id": "test_002", 
            "title": "Deep Learning Fundamentals",
            "content": "Neural networks and deep learning concepts",
            "tags": ["deep learning", "neural networks", "fundamentals"],
            "content_type": "article",
            "category": "AI/ML",
            "difficulty": "intermediate"
        }
    ]
    
    test_engine = TestRecommendationEngine()
    test_engine.test_tfidf_recommendation(sample_content)
    test_engine.test_query_recommendation(sample_content)
    test_engine.test_filtering(sample_content)
    print("✓ Recommendation engine tests passed")
    
    print("\nAll tests completed successfully! 🎉")
