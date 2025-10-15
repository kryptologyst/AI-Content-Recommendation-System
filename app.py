"""
Modern Streamlit Web UI for Content Recommendation System
Interactive interface with visualizations and multiple recommendation algorithms
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from typing import List, Dict, Any

# Import our modules
from mock_database import get_all_content, get_content_by_type, get_content_by_category
from recommendation_engine import ContentRecommendationEngine, RecommendationConfig

# Page configuration
st.set_page_config(
    page_title="AI Content Recommendation System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .recommendation-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        margin: 0.5rem 0;
    }
    
    .similarity-bar {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        height: 8px;
        border-radius: 4px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_content_data():
    """Load and cache content data"""
    return get_all_content()

@st.cache_resource
def initialize_recommendation_engine(algorithm: str):
    """Initialize and cache recommendation engine"""
    config = RecommendationConfig(algorithm=algorithm, top_k=10)
    engine = ContentRecommendationEngine(config)
    content_data = load_content_data()
    engine.load_content(content_data)
    return engine

def create_content_overview():
    """Create content overview dashboard"""
    content_data = load_content_data()
    df = pd.DataFrame(content_data)
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Content", len(content_data))
    
    with col2:
        st.metric("Content Types", df['content_type'].nunique())
    
    with col3:
        st.metric("Categories", df['category'].nunique())
    
    with col4:
        avg_views = df['views'].mean() if 'views' in df.columns else 0
        st.metric("Avg Views", f"{avg_views:,.0f}")
    
    # Content distribution charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Content type distribution
        type_counts = df['content_type'].value_counts()
        fig_type = px.pie(
            values=type_counts.values,
            names=type_counts.index,
            title="Content Type Distribution",
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        fig_type.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_type, use_container_width=True)
    
    with col2:
        # Category distribution
        category_counts = df['category'].value_counts()
        fig_category = px.bar(
            x=category_counts.index,
            y=category_counts.values,
            title="Content by Category",
            color=category_counts.values,
            color_continuous_scale='viridis'
        )
        fig_category.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_category, use_container_width=True)
    
    # Popular content table
    st.subheader("📈 Popular Content")
    popular_df = df.nlargest(10, 'views') if 'views' in df.columns else df.head(10)
    st.dataframe(
        popular_df[['title', 'content_type', 'category', 'views', 'likes']],
        use_container_width=True
    )

def create_recommendation_interface():
    """Create the main recommendation interface"""
    st.subheader("🔍 Content Recommendation")
    
    # Algorithm selection
    algorithm = st.selectbox(
        "Select Recommendation Algorithm",
        ["tfidf", "bert", "hybrid"],
        help="TF-IDF: Traditional keyword-based similarity\nBERT: Semantic similarity using transformer models\nHybrid: Combines both approaches"
    )
    
    # Initialize engine with progress bar
    with st.spinner(f"Loading {algorithm.upper()} recommendation engine..."):
        engine = initialize_recommendation_engine(algorithm)
    
    # Recommendation type selection
    rec_type = st.radio(
        "Recommendation Type",
        ["Similar Content", "Query-based Search"],
        horizontal=True
    )
    
    if rec_type == "Similar Content":
        # Content selection for similarity
        content_data = load_content_data()
        content_options = {f"{item['title']} ({item['content_type']})": item['id'] 
                          for item in content_data}
        
        selected_content = st.selectbox(
            "Select content to find similar items:",
            list(content_options.keys())
        )
        
        content_id = content_options[selected_content]
        
        # Filters
        col1, col2, col3 = st.columns(3)
        with col1:
            content_type_filter = st.selectbox("Filter by Type", ["All"] + list(set(item['content_type'] for item in content_data)))
        with col2:
            category_filter = st.selectbox("Filter by Category", ["All"] + list(set(item['category'] for item in content_data)))
        with col3:
            difficulty_filter = st.selectbox("Filter by Difficulty", ["All"] + list(set(item['difficulty'] for item in content_data)))
        
        # Apply filters
        filters = {}
        if content_type_filter != "All":
            filters['content_type'] = content_type_filter
        if category_filter != "All":
            filters['category'] = category_filter
        if difficulty_filter != "All":
            filters['difficulty'] = difficulty_filter
        
        # Generate recommendations
        if st.button("Get Recommendations", type="primary"):
            with st.spinner("Generating recommendations..."):
                recommendations = engine.recommend(content_id=content_id, **filters)
            
            if recommendations:
                st.success(f"Found {len(recommendations)} recommendations!")
                
                # Display recommendations
                for i, rec in enumerate(recommendations, 1):
                    with st.container():
                        st.markdown(f"""
                        <div class="recommendation-card">
                            <h4>{i}. {rec['title']}</h4>
                            <p><strong>Type:</strong> {rec['content_type']} | 
                               <strong>Category:</strong> {rec['category']} | 
                               <strong>Difficulty:</strong> {rec['difficulty']}</p>
                            <p><strong>Similarity Score:</strong> {rec['similarity_score']:.3f}</p>
                            <div class="similarity-bar" style="width: {rec['similarity_score'] * 100}%"></div>
                            <p>{rec['content'][:200]}...</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Show additional details in expander
                        with st.expander(f"View Details - {rec['title']}"):
                            st.write("**Full Content:**")
                            st.write(rec['content'])
                            st.write("**Tags:**", ", ".join(rec.get('tags', [])))
                            if 'author' in rec:
                                st.write("**Author:**", rec['author'])
                            if 'publish_date' in rec:
                                st.write("**Published:**", rec['publish_date'])
            else:
                st.warning("No recommendations found with the current filters.")
    
    else:  # Query-based search
        query = st.text_input(
            "Enter your search query:",
            placeholder="e.g., machine learning neural networks"
        )
        
        # Filters for query search
        col1, col2, col3 = st.columns(3)
        with col1:
            content_type_filter = st.selectbox("Filter by Type", ["All"] + list(set(item['content_type'] for item in load_content_data())))
        with col2:
            category_filter = st.selectbox("Filter by Category", ["All"] + list(set(item['category'] for item in load_content_data())))
        with col3:
            difficulty_filter = st.selectbox("Filter by Difficulty", ["All"] + list(set(item['difficulty'] for item in load_content_data())))
        
        # Apply filters
        filters = {}
        if content_type_filter != "All":
            filters['content_type'] = content_type_filter
        if category_filter != "All":
            filters['category'] = category_filter
        if difficulty_filter != "All":
            filters['difficulty'] = difficulty_filter
        
        if st.button("Search Content", type="primary") and query:
            with st.spinner("Searching content..."):
                recommendations = engine.recommend(query=query, **filters)
            
            if recommendations:
                st.success(f"Found {len(recommendations)} matching content items!")
                
                # Display search results
                for i, rec in enumerate(recommendations, 1):
                    with st.container():
                        st.markdown(f"""
                        <div class="recommendation-card">
                            <h4>{i}. {rec['title']}</h4>
                            <p><strong>Type:</strong> {rec['content_type']} | 
                               <strong>Category:</strong> {rec['category']} | 
                               <strong>Difficulty:</strong> {rec['difficulty']}</p>
                            <p><strong>Relevance Score:</strong> {rec['similarity_score']:.3f}</p>
                            <div class="similarity-bar" style="width: {rec['similarity_score'] * 100}%"></div>
                            <p>{rec['content'][:200]}...</p>
                        </div>
                        """, unsafe_allow_html=True)

def create_similarity_analysis():
    """Create similarity analysis visualization"""
    st.subheader("📊 Similarity Analysis")
    
    content_data = load_content_data()
    content_options = {f"{item['title']} ({item['content_type']})": item['id'] 
                      for item in content_data}
    
    selected_content = st.selectbox(
        "Select content for similarity analysis:",
        list(content_options.keys()),
        key="analysis_content"
    )
    
    content_id = content_options[selected_content]
    
    # Algorithm selection for analysis
    algorithm = st.selectbox(
        "Analysis Algorithm",
        ["tfidf", "bert", "hybrid"],
        key="analysis_algorithm"
    )
    
    if st.button("Analyze Similarity", type="primary"):
        with st.spinner("Analyzing similarity patterns..."):
            engine = initialize_recommendation_engine(algorithm)
            analysis = engine.get_similarity_analysis(content_id)
        
        # Display analysis results
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Mean Similarity", f"{analysis['similarity_distribution']['mean']:.3f}")
            st.metric("Max Similarity", f"{analysis['similarity_distribution']['max']:.3f}")
        
        with col2:
            st.metric("Std Deviation", f"{analysis['similarity_distribution']['std']:.3f}")
            st.metric("Min Similarity", f"{analysis['similarity_distribution']['min']:.3f}")
        
        # Similarity distribution histogram
        st.subheader("Similarity Score Distribution")
        
        # Get all similarity scores for the selected content
        idx = engine.content_index[content_id]
        similarities = engine.similarity_matrix[idx]
        
        # Create histogram
        fig = px.histogram(
            x=similarities,
            nbins=20,
            title=f"Similarity Score Distribution for '{analysis['content_title']}'",
            labels={'x': 'Similarity Score', 'y': 'Count'}
        )
        fig.add_vline(x=analysis['similarity_distribution']['mean'], 
                     line_dash="dash", 
                     line_color="red",
                     annotation_text="Mean")
        st.plotly_chart(fig, use_container_width=True)
        
        # Top similar items
        st.subheader("Most Similar Content")
        similar_df = pd.DataFrame(analysis['top_similar'])
        st.dataframe(similar_df, use_container_width=True)

def create_algorithm_comparison():
    """Create algorithm comparison interface"""
    st.subheader("⚖️ Algorithm Comparison")
    
    content_data = load_content_data()
    content_options = {f"{item['title']} ({item['content_type']})": item['id'] 
                      for item in content_data}
    
    selected_content = st.selectbox(
        "Select content for comparison:",
        list(content_options.keys()),
        key="comparison_content"
    )
    
    content_id = content_options[selected_content]
    
    if st.button("Compare Algorithms", type="primary"):
        algorithms = ["tfidf", "bert", "hybrid"]
        results = {}
        
        # Generate recommendations for each algorithm
        for algorithm in algorithms:
            with st.spinner(f"Running {algorithm.upper()} algorithm..."):
                engine = initialize_recommendation_engine(algorithm)
                recommendations = engine.recommend(content_id=content_id)
                results[algorithm] = recommendations
        
        # Display comparison results
        st.success("Algorithm comparison completed!")
        
        # Create comparison table
        comparison_data = []
        for algorithm, recs in results.items():
            for i, rec in enumerate(recs[:5], 1):  # Top 5 for each
                comparison_data.append({
                    'Algorithm': algorithm.upper(),
                    'Rank': i,
                    'Title': rec['title'],
                    'Score': rec['similarity_score'],
                    'Type': rec['content_type'],
                    'Category': rec['category']
                })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Pivot table for better comparison
        pivot_df = comparison_df.pivot_table(
            index=['Rank', 'Title', 'Type', 'Category'],
            columns='Algorithm',
            values='Score',
            fill_value=0
        ).reset_index()
        
        st.dataframe(pivot_df, use_container_width=True)
        
        # Visualization
        fig = px.bar(
            comparison_df,
            x='Algorithm',
            y='Score',
            color='Rank',
            title='Similarity Scores by Algorithm and Rank',
            facet_col='Rank',
            facet_col_wrap=3
        )
        st.plotly_chart(fig, use_container_width=True)

def main():
    """Main application"""
    # Header
    st.markdown('<h1 class="main-header">🧠 AI Content Recommendation System</h1>', unsafe_allow_html=True)
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["Overview", "Recommendations", "Similarity Analysis", "Algorithm Comparison"]
    )
    
    # Sidebar info
    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.markdown("""
    This system uses advanced NLP techniques to recommend content based on:
    - **TF-IDF**: Traditional keyword-based similarity
    - **BERT**: Semantic similarity using transformer models  
    - **Hybrid**: Combines both approaches for optimal results
    """)
    
    # Main content based on selected page
    if page == "Overview":
        create_content_overview()
    elif page == "Recommendations":
        create_recommendation_interface()
    elif page == "Similarity Analysis":
        create_similarity_analysis()
    elif page == "Algorithm Comparison":
        create_algorithm_comparison()

if __name__ == "__main__":
    main()
