"""
Modern Content Recommendation Engine
Uses multiple algorithms including TF-IDF, BERT embeddings, and hybrid approaches
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sentence_transformers import SentenceTransformer
import torch
from dataclasses import dataclass
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class RecommendationConfig:
    """Configuration for recommendation algorithms"""
    algorithm: str = "hybrid"  # "tfidf", "bert", "hybrid"
    top_k: int = 5
    min_similarity: float = 0.1
    use_content_type_weight: bool = True
    use_popularity_weight: bool = True
    bert_model: str = "all-MiniLM-L6-v2"
    tfidf_max_features: int = 5000
    tfidf_ngram_range: Tuple[int, int] = (1, 2)

class ContentRecommendationEngine:
    """
    Advanced content recommendation engine supporting multiple algorithms
    """
    
    def __init__(self, config: RecommendationConfig = None):
        self.config = config or RecommendationConfig()
        self.content_data = None
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.bert_model = None
        self.bert_embeddings = None
        self.similarity_matrix = None
        self.content_index = {}
        
        # Initialize BERT model if needed
        if self.config.algorithm in ["bert", "hybrid"]:
            self._initialize_bert_model()
    
    def _initialize_bert_model(self):
        """Initialize the BERT model for semantic embeddings"""
        try:
            logger.info(f"Loading BERT model: {self.config.bert_model}")
            self.bert_model = SentenceTransformer(self.config.bert_model)
            logger.info("BERT model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load BERT model: {e}")
            self.bert_model = None
    
    def load_content(self, content_data: List[Dict[str, Any]]):
        """
        Load content data and prepare for recommendations
        
        Args:
            content_data: List of content dictionaries
        """
        self.content_data = content_data
        self._build_content_index()
        
        # Prepare text for vectorization
        texts = self._prepare_texts()
        
        if self.config.algorithm in ["tfidf", "hybrid"]:
            self._compute_tfidf_embeddings(texts)
        
        if self.config.algorithm in ["bert", "hybrid"] and self.bert_model:
            self._compute_bert_embeddings(texts)
        
        self._compute_similarity_matrix()
        logger.info(f"Loaded {len(content_data)} content items")
    
    def _build_content_index(self):
        """Build index mapping for content items"""
        self.content_index = {item['id']: idx for idx, item in enumerate(self.content_data)}
    
    def _prepare_texts(self) -> List[str]:
        """Prepare text content for vectorization"""
        texts = []
        for item in self.content_data:
            # Combine title, content, and tags
            text_parts = [
                item.get('title', ''),
                item.get('content', ''),
                ' '.join(item.get('tags', []))
            ]
            combined_text = ' '.join(text_parts)
            texts.append(combined_text)
        return texts
    
    def _compute_tfidf_embeddings(self, texts: List[str]):
        """Compute TF-IDF embeddings"""
        logger.info("Computing TF-IDF embeddings...")
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=self.config.tfidf_max_features,
            ngram_range=self.config.tfidf_ngram_range,
            stop_words='english',
            lowercase=True
        )
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
        logger.info(f"TF-IDF matrix shape: {self.tfidf_matrix.shape}")
    
    def _compute_bert_embeddings(self, texts: List[str]):
        """Compute BERT embeddings"""
        if not self.bert_model:
            logger.warning("BERT model not available, skipping BERT embeddings")
            return
        
        logger.info("Computing BERT embeddings...")
        try:
            # Process in batches to avoid memory issues
            batch_size = 32
            embeddings = []
            
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                batch_embeddings = self.bert_model.encode(batch_texts)
                embeddings.append(batch_embeddings)
            
            self.bert_embeddings = np.vstack(embeddings)
            logger.info(f"BERT embeddings shape: {self.bert_embeddings.shape}")
        except Exception as e:
            logger.error(f"Error computing BERT embeddings: {e}")
            self.bert_embeddings = None
    
    def _compute_similarity_matrix(self):
        """Compute similarity matrix based on selected algorithm"""
        logger.info(f"Computing similarity matrix using {self.config.algorithm} algorithm...")
        
        if self.config.algorithm == "tfidf":
            if self.tfidf_matrix is not None:
                self.similarity_matrix = cosine_similarity(self.tfidf_matrix)
            else:
                raise ValueError("TF-IDF matrix not available")
        
        elif self.config.algorithm == "bert":
            if self.bert_embeddings is not None:
                self.similarity_matrix = cosine_similarity(self.bert_embeddings)
            else:
                raise ValueError("BERT embeddings not available")
        
        elif self.config.algorithm == "hybrid":
            self.similarity_matrix = self._compute_hybrid_similarity()
        
        else:
            raise ValueError(f"Unknown algorithm: {self.config.algorithm}")
        
        logger.info("Similarity matrix computed successfully")
    
    def _compute_hybrid_similarity(self) -> np.ndarray:
        """Compute hybrid similarity combining TF-IDF and BERT"""
        similarities = []
        
        if self.tfidf_matrix is not None:
            tfidf_sim = cosine_similarity(self.tfidf_matrix)
            similarities.append(tfidf_sim)
        
        if self.bert_embeddings is not None:
            bert_sim = cosine_similarity(self.bert_embeddings)
            similarities.append(bert_sim)
        
        if not similarities:
            raise ValueError("No embeddings available for hybrid similarity")
        
        # Weighted combination (equal weights for now)
        weights = [1.0 / len(similarities)] * len(similarities)
        hybrid_sim = np.zeros_like(similarities[0])
        
        for sim, weight in zip(similarities, weights):
            hybrid_sim += weight * sim
        
        return hybrid_sim
    
    def recommend(self, 
                  content_id: str = None, 
                  query: str = None, 
                  content_type: str = None,
                  category: str = None,
                  difficulty: str = None) -> List[Dict[str, Any]]:
        """
        Generate content recommendations
        
        Args:
            content_id: ID of content to find similar items for
            query: Text query to find similar content
            content_type: Filter by content type
            category: Filter by category
            difficulty: Filter by difficulty level
        
        Returns:
            List of recommended content items with similarity scores
        """
        if content_id:
            return self._recommend_by_content_id(content_id, content_type, category, difficulty)
        elif query:
            return self._recommend_by_query(query, content_type, category, difficulty)
        else:
            raise ValueError("Either content_id or query must be provided")
    
    def _recommend_by_content_id(self, 
                                content_id: str, 
                                content_type: str = None,
                                category: str = None,
                                difficulty: str = None) -> List[Dict[str, Any]]:
        """Recommend content similar to a specific content item"""
        if content_id not in self.content_index:
            raise ValueError(f"Content ID {content_id} not found")
        
        idx = self.content_index[content_id]
        sim_scores = self.similarity_matrix[idx]
        
        # Get recommendations with scores
        recommendations = []
        for i, score in enumerate(sim_scores):
            if i == idx:  # Skip the same item
                continue
            
            item = self.content_data[i].copy()
            item['similarity_score'] = float(score)
            
            # Apply filters
            if self._matches_filters(item, content_type, category, difficulty):
                recommendations.append(item)
        
        # Sort by similarity score
        recommendations.sort(key=lambda x: x['similarity_score'], reverse=True)
        
        # Apply minimum similarity threshold
        recommendations = [r for r in recommendations 
                          if r['similarity_score'] >= self.config.min_similarity]
        
        return recommendations[:self.config.top_k]
    
    def _recommend_by_query(self, 
                           query: str, 
                           content_type: str = None,
                           category: str = None,
                           difficulty: str = None) -> List[Dict[str, Any]]:
        """Recommend content based on a text query"""
        if self.config.algorithm == "tfidf":
            return self._recommend_by_query_tfidf(query, content_type, category, difficulty)
        elif self.config.algorithm == "bert":
            return self._recommend_by_query_bert(query, content_type, category, difficulty)
        elif self.config.algorithm == "hybrid":
            return self._recommend_by_query_hybrid(query, content_type, category, difficulty)
        else:
            raise ValueError(f"Unknown algorithm: {self.config.algorithm}")
    
    def _recommend_by_query_tfidf(self, query: str, content_type: str = None,
                                 category: str = None, difficulty: str = None) -> List[Dict[str, Any]]:
        """Recommend using TF-IDF similarity to query"""
        if self.tfidf_vectorizer is None:
            raise ValueError("TF-IDF vectorizer not available")
        
        query_vector = self.tfidf_vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self.tfidf_matrix)[0]
        
        return self._process_query_results(similarities, content_type, category, difficulty)
    
    def _recommend_by_query_bert(self, query: str, content_type: str = None,
                                category: str = None, difficulty: str = None) -> List[Dict[str, Any]]:
        """Recommend using BERT similarity to query"""
        if self.bert_model is None:
            raise ValueError("BERT model not available")
        
        query_embedding = self.bert_model.encode([query])
        similarities = cosine_similarity(query_embedding, self.bert_embeddings)[0]
        
        return self._process_query_results(similarities, content_type, category, difficulty)
    
    def _recommend_by_query_hybrid(self, query: str, content_type: str = None,
                                  category: str = None, difficulty: str = None) -> List[Dict[str, Any]]:
        """Recommend using hybrid similarity to query"""
        similarities = []
        
        if self.tfidf_vectorizer is not None:
            query_tfidf = self.tfidf_vectorizer.transform([query])
            tfidf_sim = cosine_similarity(query_tfidf, self.tfidf_matrix)[0]
            similarities.append(tfidf_sim)
        
        if self.bert_model is not None:
            query_bert = self.bert_model.encode([query])
            bert_sim = cosine_similarity(query_bert, self.bert_embeddings)[0]
            similarities.append(bert_sim)
        
        if not similarities:
            raise ValueError("No embeddings available for hybrid recommendation")
        
        # Combine similarities
        weights = [1.0 / len(similarities)] * len(similarities)
        combined_sim = np.zeros_like(similarities[0])
        
        for sim, weight in zip(similarities, weights):
            combined_sim += weight * sim
        
        return self._process_query_results(combined_sim, content_type, category, difficulty)
    
    def _process_query_results(self, similarities: np.ndarray, content_type: str = None,
                              category: str = None, difficulty: str = None) -> List[Dict[str, Any]]:
        """Process query results and apply filters"""
        recommendations = []
        
        for i, score in enumerate(similarities):
            item = self.content_data[i].copy()
            item['similarity_score'] = float(score)
            
            # Apply filters
            if self._matches_filters(item, content_type, category, difficulty):
                recommendations.append(item)
        
        # Sort by similarity score
        recommendations.sort(key=lambda x: x['similarity_score'], reverse=True)
        
        # Apply minimum similarity threshold
        recommendations = [r for r in recommendations 
                          if r['similarity_score'] >= self.config.min_similarity]
        
        return recommendations[:self.config.top_k]
    
    def _matches_filters(self, item: Dict[str, Any], content_type: str = None,
                        category: str = None, difficulty: str = None) -> bool:
        """Check if item matches the specified filters"""
        if content_type and item.get('content_type') != content_type:
            return False
        if category and item.get('category') != category:
            return False
        if difficulty and item.get('difficulty') != difficulty:
            return False
        return True
    
    def get_similarity_analysis(self, content_id: str) -> Dict[str, Any]:
        """Get detailed similarity analysis for a content item"""
        if content_id not in self.content_index:
            raise ValueError(f"Content ID {content_id} not found")
        
        idx = self.content_index[content_id]
        similarities = self.similarity_matrix[idx]
        
        # Get top similar items
        sim_scores = list(enumerate(similarities))
        sim_scores.sort(key=lambda x: x[1], reverse=True)
        
        analysis = {
            'content_id': content_id,
            'content_title': self.content_data[idx]['title'],
            'similarity_distribution': {
                'mean': float(np.mean(similarities)),
                'std': float(np.std(similarities)),
                'min': float(np.min(similarities)),
                'max': float(np.max(similarities))
            },
            'top_similar': []
        }
        
        for i, score in sim_scores[1:6]:  # Top 5 excluding self
            analysis['top_similar'].append({
                'content_id': self.content_data[i]['id'],
                'title': self.content_data[i]['title'],
                'similarity_score': float(score),
                'content_type': self.content_data[i]['content_type']
            })
        
        return analysis

# Example usage and testing
if __name__ == "__main__":
    from mock_database import get_all_content
    
    # Load content data
    content_data = get_all_content()
    
    # Test different algorithms
    algorithms = ["tfidf", "bert", "hybrid"]
    
    for algorithm in algorithms:
        print(f"\n{'='*50}")
        print(f"Testing {algorithm.upper()} Algorithm")
        print(f"{'='*50}")
        
        config = RecommendationConfig(algorithm=algorithm, top_k=3)
        engine = ContentRecommendationEngine(config)
        
        try:
            engine.load_content(content_data)
            
            # Test recommendation by content ID
            test_content_id = "art_001"  # Introduction to AI
            recommendations = engine.recommend(content_id=test_content_id)
            
            print(f"\nRecommendations for '{engine.content_data[engine.content_index[test_content_id]]['title']}':")
            for i, rec in enumerate(recommendations, 1):
                print(f"{i}. {rec['title']} (Score: {rec['similarity_score']:.3f})")
                print(f"   Type: {rec['content_type']}, Category: {rec['category']}")
            
            # Test recommendation by query
            query = "machine learning neural networks"
            query_recs = engine.recommend(query=query)
            
            print(f"\nRecommendations for query '{query}':")
            for i, rec in enumerate(query_recs, 1):
                print(f"{i}. {rec['title']} (Score: {rec['similarity_score']:.3f})")
                print(f"   Type: {rec['content_type']}, Category: {rec['category']}")
                
        except Exception as e:
            print(f"Error with {algorithm} algorithm: {e}")
