#!/usr/bin/env python3
"""
Run script for the Content Recommendation System
Provides easy access to different components of the system
"""

import sys
import argparse
from pathlib import Path

def run_basic_example():
    """Run the basic example from 0196.py"""
    print("🧠 Running Basic Content Recommendation Example...")
    print("=" * 60)
    
    try:
        exec(open('0196.py').read())
    except FileNotFoundError:
        print("Error: 0196.py not found")
        return False
    except Exception as e:
        print(f"Error running example: {e}")
        return False
    
    return True

def run_web_app():
    """Run the Streamlit web application"""
    print("🌐 Starting Streamlit Web Application...")
    print("=" * 60)
    
    try:
        import subprocess
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])
    except ImportError:
        print("Error: Streamlit not installed. Run: pip install streamlit")
        return False
    except Exception as e:
        print(f"Error starting web app: {e}")
        return False
    
    return True

def run_tests():
    """Run the test suite"""
    print("🧪 Running Test Suite...")
    print("=" * 60)
    
    try:
        exec(open('tests.py').read())
    except FileNotFoundError:
        print("Error: tests.py not found")
        return False
    except Exception as e:
        print(f"Error running tests: {e}")
        return False
    
    return True

def run_database_test():
    """Test the mock database functionality"""
    print("📊 Testing Mock Database...")
    print("=" * 60)
    
    try:
        from mock_database import get_all_content, search_content, get_popular_content
        
        # Test basic functionality
        content = get_all_content()
        print(f"✓ Loaded {len(content)} content items")
        
        # Test search
        ai_content = search_content("AI")
        print(f"✓ Found {len(ai_content)} AI-related content items")
        
        # Test popular content
        popular = get_popular_content(3)
        print(f"✓ Retrieved {len(popular)} popular content items")
        
        print("\n📋 Sample Content:")
        for i, item in enumerate(content[:3], 1):
            print(f"{i}. {item['title']} ({item['content_type']})")
        
        return True
        
    except Exception as e:
        print(f"Error testing database: {e}")
        return False

def run_recommendation_test():
    """Test the recommendation engine"""
    print("🔍 Testing Recommendation Engine...")
    print("=" * 60)
    
    try:
        from mock_database import get_all_content
        from recommendation_engine import ContentRecommendationEngine, RecommendationConfig
        
        # Load content
        content_data = get_all_content()
        print(f"✓ Loaded {len(content_data)} content items")
        
        # Test TF-IDF algorithm
        config = RecommendationConfig(algorithm="tfidf", top_k=3)
        engine = ContentRecommendationEngine(config)
        engine.load_content(content_data)
        print("✓ Initialized TF-IDF recommendation engine")
        
        # Test recommendations
        recommendations = engine.recommend(content_id=content_data[0]['id'])
        print(f"✓ Generated {len(recommendations)} recommendations")
        
        print("\n🎯 Sample Recommendations:")
        for i, rec in enumerate(recommendations[:2], 1):
            print(f"{i}. {rec['title']} (Score: {rec['similarity_score']:.3f})")
        
        return True
        
    except Exception as e:
        print(f"Error testing recommendation engine: {e}")
        return False

def check_dependencies():
    """Check if all required dependencies are installed"""
    print("📦 Checking Dependencies...")
    print("=" * 60)
    
    required_packages = [
        'pandas', 'numpy', 'scikit-learn', 'streamlit', 
        'plotly', 'sentence-transformers', 'torch'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} (missing)")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Install with: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All dependencies are installed!")
        return True

def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(
        description="Content Recommendation System Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py example          # Run basic example
  python run.py web              # Start web application
  python run.py test             # Run tests
  python run.py check            # Check dependencies
  python run.py all              # Run all components
        """
    )
    
    parser.add_argument(
        'command',
        choices=['example', 'web', 'test', 'database', 'recommendation', 'check', 'all'],
        help='Command to run'
    )
    
    args = parser.parse_args()
    
    print("🧠 AI Content Recommendation System")
    print("=" * 60)
    
    success = True
    
    if args.command == 'example':
        success = run_basic_example()
    elif args.command == 'web':
        success = run_web_app()
    elif args.command == 'test':
        success = run_tests()
    elif args.command == 'database':
        success = run_database_test()
    elif args.command == 'recommendation':
        success = run_recommendation_test()
    elif args.command == 'check':
        success = check_dependencies()
    elif args.command == 'all':
        print("🚀 Running All Components...")
        print("=" * 60)
        
        # Check dependencies first
        if not check_dependencies():
            print("\n❌ Dependency check failed. Please install missing packages.")
            return False
        
        # Run database test
        if not run_database_test():
            success = False
        
        # Run recommendation test
        if not run_recommendation_test():
            success = False
        
        # Run basic example
        if not run_basic_example():
            success = False
        
        print("\n" + "=" * 60)
        if success:
            print("🎉 All components ran successfully!")
            print("\nTo start the web application, run:")
            print("  python run.py web")
        else:
            print("❌ Some components failed. Check the output above.")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
