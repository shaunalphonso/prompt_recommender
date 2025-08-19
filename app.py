# Complete Prompt Recommendation System with Streamlit Interface

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
import hdbscan
from sentence_transformers import SentenceTransformer
from datasets import load_dataset
import pickle
import os
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="AI Prompt Recommendation System",
    page_icon="🤖",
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
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .prompt-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .metric-container {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

class PromptRecommendationSystem:
    def __init__(self):
        self.prompts = None
        self.embeddings = None
        self.labels = None
        self.classifier = None
        self.embedding_model = None
        self.cluster_info = None
        self.df_clustered = None
        
    @st.cache_data
    def load_and_process_data(_self):
        """Load and process the prompts dataset"""
        try:
            # Load dataset
            with st.spinner("Loading prompts dataset..."):
                dataset = load_dataset("fka/awesome-chatgpt-prompts")
                df = pd.DataFrame(dataset['train'])
                
            # Identify prompt column
            prompt_col = 'prompt' if 'prompt' in df.columns else df.columns[0]
            
            # Clean data
            df_clean = df.copy()
            df_clean = df_clean.dropna(subset=[prompt_col])
            df_clean[prompt_col] = df_clean[prompt_col].astype(str)
            df_clean['prompt_length'] = df_clean[prompt_col].str.len()
            df_clean = df_clean[
                (df_clean['prompt_length'] >= 20) & 
                (df_clean['prompt_length'] <= 2000)
            ]
            
            return df_clean, prompt_col
            
        except Exception as e:
            st.error(f"Error loading dataset: {str(e)}")
            return None, None
    
    @st.cache_resource
    def load_embedding_model(_self):
        """Load the sentence transformer model"""
        with st.spinner("Loading AI embedding model..."):
            model = SentenceTransformer('all-MiniLM-L6-v2')
        return model
    
    @st.cache_data
    def generate_embeddings(_self, prompts_list):
        """Generate embeddings for all prompts"""
        model = _self.load_embedding_model()
        with st.spinner("Generating semantic embeddings for all prompts..."):
            embeddings = model.encode(prompts_list, show_progress_bar=False)
        return embeddings, model
    
    @st.cache_data
    def perform_clustering(_self, embeddings, max_k=15):
        """Perform clustering analysis"""
        with st.spinner("Analyzing prompt patterns and creating clusters..."):
            # Find optimal number of clusters
            silhouette_scores = []
            K_range = range(2, min(max_k + 1, len(embeddings) // 2))
            
            for k in K_range:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(embeddings)
                score = silhouette_score(embeddings, labels)
                silhouette_scores.append(score)
            
            # Get best k
            best_k = K_range[np.argmax(silhouette_scores)]
            
            # Apply final clustering
            kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
            final_labels = kmeans.fit_predict(embeddings)
            
            return final_labels, best_k
    
    @st.cache_data
    def analyze_clusters(_self, prompts_list, labels):
        """Analyze and describe clusters"""
        cluster_analysis = {}
        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english', ngram_range=(1, 2))
        
        unique_clusters = sorted([c for c in set(labels) if c != -1])
        
        for cluster_id in unique_clusters:
            cluster_indices = [i for i, label in enumerate(labels) if label == cluster_id]
            cluster_prompts = [prompts_list[i] for i in cluster_indices]
            
            if len(cluster_prompts) < 3:
                continue
            
            # Get top TF-IDF words
            try:
                tfidf_matrix = vectorizer.fit_transform(cluster_prompts)
                feature_names = vectorizer.get_feature_names_out()
                mean_scores = np.mean(tfidf_matrix.toarray(), axis=0)
                top_indices = np.argsort(mean_scores)[-10:][::-1]
                top_words = [feature_names[i] for i in top_indices]
            except:
                top_words = []
            
            cluster_analysis[cluster_id] = {
                'size': len(cluster_prompts),
                'keywords': top_words,
                'sample_prompts': cluster_prompts[:3]
            }
        
        return cluster_analysis
    
    @st.cache_data
    def train_classifier(_self, embeddings, labels):
        """Train classifier for prompt categorization"""
        try:
            # Remove noise points
            valid_indices = labels != -1
            X_clean = embeddings[valid_indices]
            y_clean = labels[valid_indices]
            
            if len(set(y_clean)) < 2:
                return None
            
            # Split and train
            X_train, X_test, y_train, y_test = train_test_split(
                X_clean, y_clean, test_size=0.2, random_state=42, stratify=y_clean
            )
            
            clf = RandomForestClassifier(n_estimators=100, random_state=42)
            clf.fit(X_train, y_train)
            
            return clf
            
        except Exception as e:
            st.error(f"Error training classifier: {str(e)}")
            return None
    
    def initialize_system(self):
        """Initialize the complete recommendation system"""
        if self.prompts is not None:
            return  # Already initialized
        
        # Load and process data
        df_clean, prompt_col = self.load_and_process_data()
        if df_clean is None:
            return
        
        prompts_list = df_clean[prompt_col].tolist()
        
        # Generate embeddings
        embeddings, embedding_model = self.generate_embeddings(prompts_list)
        
        # Perform clustering
        labels, optimal_k = self.perform_clustering(embeddings)
        
        # Analyze clusters
        cluster_info = self.analyze_clusters(prompts_list, labels)
        
        # Train classifier
        classifier = self.train_classifier(embeddings, labels)
        
        # Store everything
        self.prompts = prompts_list
        self.embeddings = embeddings
        self.labels = labels
        self.classifier = classifier
        self.embedding_model = embedding_model
        self.cluster_info = cluster_info
        self.df_clustered = df_clean
        
        st.success(f"✅ System initialized! Found {optimal_k} prompt categories with {len(prompts_list)} total prompts.")
    
    def find_similar_prompts(self, query, top_k=5):
        """Find most similar prompts to query"""
        if self.embedding_model is None:
            return []
        
        # Generate embedding for query
        query_embedding = self.embedding_model.encode([query])
        
        # Calculate similarities
        similarities = np.dot(self.embeddings, query_embedding.T).flatten()
        
        # Get top-k most similar
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            results.append({
                'prompt': self.prompts[idx],
                'similarity': float(similarities[idx]),
                'cluster': int(self.labels[idx])
            })
        
        return results
    
    def categorize_query(self, query):
        """Predict cluster for new query"""
        if self.classifier is None or self.embedding_model is None:
            return -1
        
        query_embedding = self.embedding_model.encode([query])
        predicted_cluster = self.classifier.predict(query_embedding)[0]
        
        return int(predicted_cluster)
    
    def generate_tailored_prompt(self, user_query, similar_prompts):
        """Generate a tailored prompt based on user query and similar prompts"""
        
        # Analyze the user's request to create a more specific tailored prompt
        query_lower = user_query.lower()
        
        # Determine the domain/type of request
        if any(word in query_lower for word in ['blog', 'article', 'write', 'content', 'technical']):
            prompt_template = self._get_writing_prompt_template(user_query)
        elif any(word in query_lower for word in ['code', 'programming', 'develop', 'software']):
            prompt_template = self._get_coding_prompt_template(user_query)
        elif any(word in query_lower for word in ['business', 'marketing', 'strategy', 'analysis']):
            prompt_template = self._get_business_prompt_template(user_query)
        elif any(word in query_lower for word in ['learn', 'teach', 'education', 'explain']):
            prompt_template = self._get_educational_prompt_template(user_query)
        else:
            prompt_template = self._get_general_prompt_template(user_query)
        
        return prompt_template
    
    def _get_writing_prompt_template(self, user_query):
        return f"""I want you to act as a world-class content writer and expert in your field. Your task is to help me with: {user_query}

Your expertise includes:
- Deep knowledge of content creation best practices
- Understanding of audience engagement techniques  
- Ability to craft compelling and informative content
- Knowledge of SEO and content optimization
- Experience with various writing styles and formats

For this specific request, please:

1. **Content Strategy**: Suggest the best approach and unique angle
2. **Structure**: Provide a detailed outline with engaging sections
3. **Key Elements**: Identify the most important points to cover
4. **Style Guide**: Recommend tone, voice, and writing techniques
5. **Optimization**: Suggest ways to maximize impact and engagement

Please create content that is:
- Engaging and well-researched
- Tailored to the target audience
- Optimized for readability and impact
- Original and valuable to readers
- Professional yet accessible

My specific request is: "{user_query}"

Please provide a comprehensive approach and framework for creating this content, including specific elements to include and how to structure the final piece."""

    def _get_coding_prompt_template(self, user_query):
        return f"""I want you to act as an expert software engineer and programming mentor. Your task is to help me with: {user_query}

Your expertise includes:
- Proficiency in multiple programming languages and frameworks
- Understanding of software design patterns and best practices
- Knowledge of debugging, testing, and optimization techniques
- Experience with project architecture and code organization
- Ability to explain complex concepts clearly

For this coding request, please:

1. **Problem Analysis**: Break down the requirements and constraints
2. **Solution Design**: Propose the best approach and architecture
3. **Implementation**: Provide clean, efficient, and well-documented code
4. **Best Practices**: Include proper error handling, testing, and optimization
5. **Explanation**: Explain key concepts and decision-making process

Please provide code that is:
- Clean, readable, and well-commented
- Following industry best practices
- Efficient and optimized for performance
- Properly structured and modular
- Include relevant examples and use cases

My specific coding request is: "{user_query}"

Please provide a complete solution with code examples, explanations, and any necessary setup instructions."""

    def _get_business_prompt_template(self, user_query):
        return f"""I want you to act as a senior business consultant and strategic advisor. Your task is to help me with: {user_query}

Your expertise includes:
- Strategic business planning and analysis
- Market research and competitive intelligence
- Financial modeling and business metrics
- Operations optimization and process improvement
- Leadership and organizational development

For this business challenge, please:

1. **Situation Analysis**: Assess the current state and key factors
2. **Strategic Recommendations**: Provide actionable solutions and approaches
3. **Implementation Plan**: Outline steps, timelines, and resources needed
4. **Risk Assessment**: Identify potential challenges and mitigation strategies
5. **Success Metrics**: Define KPIs and measurement criteria

Please provide advice that is:
- Data-driven and analytically sound
- Practical and implementable
- Aligned with business objectives
- Considers market conditions and constraints
- Includes specific action items and next steps

My specific business request is: "{user_query}"

Please provide a comprehensive business strategy with detailed recommendations, implementation guidance, and success metrics."""

    def _get_educational_prompt_template(self, user_query):
        return f"""I want you to act as an expert educator and learning facilitator. Your task is to help me with: {user_query}

Your expertise includes:
- Curriculum design and instructional strategies
- Learning psychology and educational best practices
- Ability to adapt content for different learning styles
- Assessment and feedback methodologies
- Educational technology and resource utilization

For this learning objective, please:

1. **Learning Assessment**: Identify current knowledge level and learning goals
2. **Curriculum Design**: Structure content in logical, progressive modules
3. **Teaching Methods**: Use varied approaches to accommodate different learning styles
4. **Practice Activities**: Provide exercises, examples, and hands-on applications
5. **Progress Tracking**: Include checkpoints and assessment methods

Please create educational content that is:
- Clear, engaging, and easy to understand
- Progressive from basic to advanced concepts
- Interactive with practical exercises
- Includes real-world examples and applications
- Provides multiple ways to reinforce learning

My specific learning request is: "{user_query}"

Please provide a comprehensive learning plan with structured content, practice exercises, and progress milestones."""

    def _get_general_prompt_template(self, user_query):
        return f"""I want you to act as an expert assistant specializing in: {user_query}

Your approach should include:
- Deep understanding of the subject matter
- Ability to provide comprehensive and actionable guidance
- Clear communication and structured responses
- Practical examples and real-world applications
- Step-by-step methodology when appropriate

For this request, please:

1. **Understanding**: Clarify the specific requirements and context
2. **Analysis**: Break down the challenge into manageable components
3. **Solutions**: Provide detailed, actionable recommendations
4. **Implementation**: Offer step-by-step guidance for execution
5. **Optimization**: Suggest ways to improve and refine the approach

Please ensure your response is:
- Comprehensive yet focused
- Practical and actionable
- Well-structured and easy to follow
- Includes relevant examples or case studies
- Addresses potential challenges or considerations

My specific request is: "{user_query}"

Please provide detailed guidance and recommendations tailored specifically to this request."""
    
    def get_recommendations(self, user_query, top_k=3):
        """Get complete recommendations for user query"""
        if self.prompts is None:
            return None
        
        # Categorize the query
        predicted_cluster = self.categorize_query(user_query)
        
        # Find similar prompts
        similar_prompts = self.find_similar_prompts(user_query, top_k)
        
        # Generate tailored prompt
        tailored_prompt = self.generate_tailored_prompt(user_query, similar_prompts)
        
        # Get cluster keywords
        keywords = self.cluster_info.get(predicted_cluster, {}).get('keywords', [])[:5]
        
        return {
            'predicted_category': predicted_cluster,
            'category_keywords': keywords,
            'recommended_prompts': similar_prompts,
            'tailored_prompt': tailored_prompt
        }

# Initialize the recommendation system
@st.cache_resource
def get_recommendation_system():
    return PromptRecommendationSystem()

def main():
    # Header
    st.markdown('<h1 class="main-header">🤖 AI Prompt Recommendation System</h1>', unsafe_allow_html=True)
    st.markdown("**Discover the perfect AI prompts for your needs!** Get both similar existing prompts and custom-tailored prompts for your specific use case.")
    
    # Initialize system
    rec_system = get_recommendation_system()
    
    # Initialize system (this will be cached)
    with st.spinner("🚀 Initializing AI system... This may take a moment on first load."):
        rec_system.initialize_system()
    
    if rec_system.prompts is None:
        st.error("Failed to initialize the system. Please refresh the page and try again.")
        return
    
    # Sidebar
    with st.sidebar:
        st.header("📊 System Stats")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Prompts", len(rec_system.prompts))
        with col2:
            st.metric("Categories", len(set(rec_system.labels)))
        
        st.header("💡 Try These Examples")
        example_queries = [
            "Write world-class technical blog posts",
            "Create engaging social media content", 
            "Debug and optimize Python code",
            "Develop a business strategy",
            "Learn advanced mathematics",
            "Write compelling marketing copy",
            "Build a web application",
            "Analyze financial data"
        ]
        
        for i, query in enumerate(example_queries):
            if st.button(query, key=f"example_{i}", use_container_width=True):
                st.session_state.user_input = query
        
        st.header("ℹ️ How It Works")
        st.info("""
        1. **Enter your goal** in the text box
        2. **AI analyzes** your request using semantic understanding
        3. **Get recommendations** from our database of expert prompts
        4. **Receive a custom prompt** tailored specifically for your use case
        5. **Copy and use** with any AI assistant!
        """)
    
    # Main input section
    st.header("🎯 What do you want to accomplish?")
    
    user_input = st.text_area(
        "",
        placeholder="Example: 'I want to write compelling product descriptions for my e-commerce store' or 'Help me create a machine learning model for customer segmentation'",
        height=100,
        key="user_input"
    )
    
    # Submit button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🚀 Get My Recommendations", type="primary", use_container_width=True):
            if user_input.strip():
                with st.spinner("🧠 AI is analyzing your request and finding the best recommendations..."):
                    recommendations = rec_system.get_recommendations(user_input, top_k=3)
                
                if recommendations:
                    # Store results in session state
                    st.session_state.recommendations = recommendations
                    st.session_state.user_query = user_input
                    st.rerun()
            else:
                st.warning("⚠️ Please enter your goal or task to get recommendations.")
    
    # Display results if available
    if 'recommendations' in st.session_state:
        st.markdown("---")
        
        recommendations = st.session_state.recommendations
        user_query = st.session_state.user_query
        
        # Query analysis
        st.header("🔍 Analysis Results")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Predicted Category", f"Cluster {recommendations['predicted_category']}")
        with col2:
            st.metric("Similar Prompts Found", len(recommendations['recommended_prompts']))
        with col3:
            if recommendations['category_keywords']:
                st.metric("Top Keywords", len(recommendations['category_keywords']))
        
        if recommendations['category_keywords']:
            st.write("**Category Keywords:**", ", ".join(recommendations['category_keywords']))
        
        # Two-column layout for results
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.header("📋 Similar Expert Prompts")
            st.write("These are the most similar prompts from our curated database:")
            
            for i, rec in enumerate(recommendations['recommended_prompts'], 1):
                with st.expander(f"🎯 Prompt {i} - Match: {rec['similarity']:.1%} | Category: {rec['cluster']}"):
                    st.write(rec['prompt'])
                    
                    if st.button(f"📋 Copy Prompt {i}", key=f"copy_similar_{i}"):
                        st.code(rec['prompt'], language=None)
                        st.success("Prompt copied to display! Select and copy the text above.")
        
        with col2:
            st.header("✨ Your Custom Tailored Prompt")
            st.write("This prompt is specifically designed for your exact use case:")
            
            st.success("🎉 **Ready to use!** Copy this prompt and paste it into any AI assistant.")
            
            # Display the tailored prompt
            st.code(recommendations['tailored_prompt'], language=None)
            
            # Download button
            st.download_button(
                label="💾 Download Custom Prompt",
                data=recommendations['tailored_prompt'],
                file_name=f"custom_prompt_{user_query[:30].replace(' ', '_')}.txt",
                mime="text/plain",
                use_container_width=True
            )
            
            st.info("💡 **Pro Tip:** This prompt works great with ChatGPT, Claude, Gemini, or any other AI assistant!")
        
        # Feedback section
        st.markdown("---")
        st.header("💭 How did we do?")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("👍 Very Helpful", use_container_width=True):
                st.success("Thank you for your feedback!")
        
        with col2:
            if st.button("👌 Somewhat Helpful", use_container_width=True):
                st.success("Thanks! We're always improving.")
        
        with col3:
            if st.button("👎 Not Helpful", use_container_width=True):
                st.success("Thank you for your feedback. We'll work on improving!")
        
        # Clear results button
        if st.button("🔄 Start New Search", use_container_width=True):
            for key in ['recommendations', 'user_query', 'user_input']:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem;'>
        <p>Built with ❤️ using Streamlit, Hugging Face Transformers, and Scikit-learn</p>
        <p>Powered by open-source AI models and curated prompt datasets</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()