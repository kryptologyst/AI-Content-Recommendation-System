"""
Mock Database for Content Recommendation System
Contains diverse content types including articles, videos, podcasts, and courses
"""

import json
import random
from datetime import datetime, timedelta
from typing import List, Dict, Any

# Sample content database with diverse topics and types
CONTENT_DATABASE = {
    "articles": [
        {
            "id": "art_001",
            "title": "Introduction to Artificial Intelligence",
            "content": "Artificial intelligence involves machines that can learn, reason, and make decisions. This comprehensive guide covers the fundamentals of AI, including machine learning, neural networks, and practical applications across various industries.",
            "category": "AI/ML",
            "tags": ["artificial intelligence", "machine learning", "neural networks", "automation"],
            "author": "Dr. Sarah Chen",
            "publish_date": "2024-01-15",
            "read_time": 8,
            "views": 15420,
            "likes": 892,
            "difficulty": "beginner"
        },
        {
            "id": "art_002", 
            "title": "Deep Learning for Image Recognition",
            "content": "Deep learning uses neural networks for tasks like image classification and object detection. Learn about convolutional neural networks, transfer learning, and state-of-the-art architectures like ResNet and Vision Transformers.",
            "category": "AI/ML",
            "tags": ["deep learning", "computer vision", "neural networks", "image processing"],
            "author": "Prof. Michael Rodriguez",
            "publish_date": "2024-02-03",
            "read_time": 12,
            "views": 22150,
            "likes": 1205,
            "difficulty": "intermediate"
        },
        {
            "id": "art_003",
            "title": "AI in Healthcare: Opportunities and Challenges",
            "content": "Healthcare applications of AI include diagnosis, treatment planning, and patient monitoring. Explore how AI is revolutionizing medical imaging, drug discovery, and personalized medicine while addressing ethical concerns.",
            "category": "Healthcare AI",
            "tags": ["healthcare", "medical AI", "diagnosis", "drug discovery", "ethics"],
            "author": "Dr. Emily Watson",
            "publish_date": "2024-01-28",
            "read_time": 15,
            "views": 18900,
            "likes": 1103,
            "difficulty": "intermediate"
        },
        {
            "id": "art_004",
            "title": "Understanding Natural Language Processing",
            "content": "NLP enables machines to understand and process human language in text or speech. Discover transformer models, attention mechanisms, and applications in chatbots, translation, and sentiment analysis.",
            "category": "AI/ML",
            "tags": ["natural language processing", "transformers", "attention", "chatbots", "translation"],
            "author": "Dr. James Liu",
            "publish_date": "2024-02-10",
            "read_time": 10,
            "views": 16750,
            "likes": 945,
            "difficulty": "intermediate"
        },
        {
            "id": "art_005",
            "title": "The Future of Autonomous Vehicles",
            "content": "Self-driving cars rely on AI to perceive their environment and make driving decisions. Learn about sensor fusion, path planning, and the challenges of achieving full autonomy in complex traffic scenarios.",
            "category": "Autonomous Systems",
            "tags": ["autonomous vehicles", "self-driving", "sensor fusion", "path planning", "robotics"],
            "author": "Dr. Alex Thompson",
            "publish_date": "2024-02-15",
            "read_time": 14,
            "views": 20300,
            "likes": 1156,
            "difficulty": "advanced"
        },
        {
            "id": "art_006",
            "title": "Quantum Computing Fundamentals",
            "content": "Quantum computing leverages quantum mechanical phenomena to process information. Explore qubits, quantum gates, quantum algorithms, and the potential to solve problems intractable for classical computers.",
            "category": "Quantum Computing",
            "tags": ["quantum computing", "qubits", "quantum algorithms", "quantum gates", "quantum supremacy"],
            "author": "Dr. Maria Santos",
            "publish_date": "2024-01-20",
            "read_time": 18,
            "views": 12800,
            "likes": 678,
            "difficulty": "advanced"
        },
        {
            "id": "art_007",
            "title": "Blockchain Technology Explained",
            "content": "Blockchain is a distributed ledger technology that ensures data integrity through cryptographic hashing. Learn about consensus mechanisms, smart contracts, and applications beyond cryptocurrency.",
            "category": "Blockchain",
            "tags": ["blockchain", "cryptocurrency", "smart contracts", "distributed ledger", "consensus"],
            "author": "Dr. Robert Kim",
            "publish_date": "2024-02-01",
            "read_time": 11,
            "views": 14500,
            "likes": 789,
            "difficulty": "intermediate"
        },
        {
            "id": "art_008",
            "title": "Cybersecurity Best Practices",
            "content": "Protect your digital assets with comprehensive cybersecurity strategies. Covering threat detection, incident response, encryption, and security awareness training for organizations.",
            "category": "Cybersecurity",
            "tags": ["cybersecurity", "threat detection", "encryption", "incident response", "security"],
            "author": "Dr. Lisa Park",
            "publish_date": "2024-01-25",
            "read_time": 9,
            "views": 19800,
            "likes": 1023,
            "difficulty": "intermediate"
        }
    ],
    
    "videos": [
        {
            "id": "vid_001",
            "title": "Machine Learning Crash Course",
            "content": "A comprehensive introduction to machine learning concepts, algorithms, and practical applications. Perfect for beginners looking to understand supervised and unsupervised learning.",
            "category": "AI/ML",
            "tags": ["machine learning", "tutorial", "algorithms", "supervised learning"],
            "author": "TechEd Channel",
            "publish_date": "2024-01-10",
            "duration": 45,
            "views": 125000,
            "likes": 8900,
            "difficulty": "beginner"
        },
        {
            "id": "vid_002",
            "title": "Building Neural Networks from Scratch",
            "content": "Learn to implement neural networks using only NumPy. Understand backpropagation, activation functions, and gradient descent through hands-on coding examples.",
            "category": "AI/ML",
            "tags": ["neural networks", "numpy", "backpropagation", "gradient descent", "coding"],
            "author": "CodeMaster AI",
            "publish_date": "2024-02-05",
            "duration": 67,
            "views": 89000,
            "likes": 6200,
            "difficulty": "intermediate"
        },
        {
            "id": "vid_003",
            "title": "Computer Vision Applications",
            "content": "Explore real-world computer vision applications including facial recognition, object detection, and medical imaging. See how CV is transforming industries.",
            "category": "Computer Vision",
            "tags": ["computer vision", "facial recognition", "object detection", "medical imaging"],
            "author": "VisionTech",
            "publish_date": "2024-01-30",
            "duration": 52,
            "views": 156000,
            "likes": 11200,
            "difficulty": "intermediate"
        }
    ],
    
    "podcasts": [
        {
            "id": "pod_001",
            "title": "AI Ethics and Responsible Development",
            "content": "Discussion on ethical considerations in AI development, including bias, fairness, transparency, and the societal impact of artificial intelligence systems.",
            "category": "AI Ethics",
            "tags": ["AI ethics", "bias", "fairness", "transparency", "responsible AI"],
            "author": "AI Ethics Podcast",
            "publish_date": "2024-02-08",
            "duration": 38,
            "views": 45000,
            "likes": 3200,
            "difficulty": "intermediate"
        },
        {
            "id": "pod_002",
            "title": "The Future of Work in the AI Era",
            "content": "How artificial intelligence is reshaping the job market, creating new opportunities while displacing traditional roles. Expert insights on adaptation strategies.",
            "category": "Future of Work",
            "tags": ["future of work", "job market", "automation", "career adaptation", "AI impact"],
            "author": "FutureWork Insights",
            "publish_date": "2024-01-22",
            "duration": 42,
            "views": 67000,
            "likes": 4800,
            "difficulty": "beginner"
        }
    ],
    
    "courses": [
        {
            "id": "crs_001",
            "title": "Complete Python for Data Science",
            "content": "Master Python programming for data science with hands-on projects. Cover pandas, NumPy, matplotlib, and machine learning libraries. Perfect for career changers.",
            "category": "Data Science",
            "tags": ["python", "data science", "pandas", "numpy", "matplotlib", "career"],
            "author": "DataScience Academy",
            "publish_date": "2024-01-05",
            "duration": 120,
            "enrollments": 25000,
            "rating": 4.8,
            "difficulty": "beginner",
            "price": 199
        },
        {
            "id": "crs_002",
            "title": "Advanced Machine Learning Engineering",
            "content": "Deep dive into ML engineering practices including MLOps, model deployment, monitoring, and scaling machine learning systems in production environments.",
            "category": "ML Engineering",
            "tags": ["MLOps", "model deployment", "production", "monitoring", "scaling"],
            "author": "ML Engineering Pro",
            "publish_date": "2024-02-12",
            "duration": 180,
            "enrollments": 8500,
            "rating": 4.9,
            "difficulty": "advanced",
            "price": 399
        }
    ]
}

def get_all_content() -> List[Dict[str, Any]]:
    """Get all content from the database as a flat list"""
    all_content = []
    for content_type, items in CONTENT_DATABASE.items():
        for item in items:
            item['content_type'] = content_type
            all_content.append(item)
    return all_content

def get_content_by_type(content_type: str) -> List[Dict[str, Any]]:
    """Get content by specific type"""
    return CONTENT_DATABASE.get(content_type, [])

def get_content_by_category(category: str) -> List[Dict[str, Any]]:
    """Get content by category across all types"""
    all_content = get_all_content()
    return [item for item in all_content if item.get('category') == category]

def get_content_by_difficulty(difficulty: str) -> List[Dict[str, Any]]:
    """Get content by difficulty level"""
    all_content = get_all_content()
    return [item for item in all_content if item.get('difficulty') == difficulty]

def search_content(query: str) -> List[Dict[str, Any]]:
    """Search content by title, content, or tags"""
    all_content = get_all_content()
    query_lower = query.lower()
    
    results = []
    for item in all_content:
        # Search in title, content, and tags
        if (query_lower in item.get('title', '').lower() or
            query_lower in item.get('content', '').lower() or
            any(query_lower in tag.lower() for tag in item.get('tags', []))):
            results.append(item)
    
    return results

def get_popular_content(limit: int = 10) -> List[Dict[str, Any]]:
    """Get most popular content based on views/likes"""
    all_content = get_all_content()
    
    # Sort by views (or enrollments for courses)
    def popularity_score(item):
        if item['content_type'] == 'courses':
            return item.get('enrollments', 0)
        else:
            return item.get('views', 0)
    
    sorted_content = sorted(all_content, key=popularity_score, reverse=True)
    return sorted_content[:limit]

def get_recent_content(limit: int = 10) -> List[Dict[str, Any]]:
    """Get most recently published content"""
    all_content = get_all_content()
    
    # Sort by publish date
    sorted_content = sorted(all_content, 
                           key=lambda x: x.get('publish_date', ''), 
                           reverse=True)
    return sorted_content[:limit]

if __name__ == "__main__":
    # Test the database functions
    print("📊 Content Database Statistics:")
    print(f"Total Articles: {len(CONTENT_DATABASE['articles'])}")
    print(f"Total Videos: {len(CONTENT_DATABASE['videos'])}")
    print(f"Total Podcasts: {len(CONTENT_DATABASE['podcasts'])}")
    print(f"Total Courses: {len(CONTENT_DATABASE['courses'])}")
    print(f"Total Content: {len(get_all_content())}")
    
    print("\n🔍 Sample Search Results for 'AI':")
    ai_content = search_content("AI")
    for item in ai_content[:3]:
        print(f"- {item['title']} ({item['content_type']})")
    
    print("\n⭐ Popular Content:")
    popular = get_popular_content(3)
    for item in popular:
        print(f"- {item['title']} - {item.get('views', item.get('enrollments', 0))} views/enrollments")
