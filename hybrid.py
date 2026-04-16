import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from api.services.ml_service import ml_service

st.set_page_config(page_title="Recommender ML Test Dashboard", layout="wide")
st.title("🧠 ML Engine Testing Dashboard")

# Initialize models
@st.cache_resource
def load_and_train():
    if not ml_service.is_trained:
        with st.spinner("Training models & calculating embeddings..."):
            ml_service.train_models()
    return ml_service

service = load_and_train()

st.sidebar.header("Testing Parameters")
test_mode = st.sidebar.radio(
    "Select ML Pipeline to Test", 
    ("User Recommendations", "Cross-Domain Mapping (Movie -> Edu)")
)

if test_mode == "User Recommendations":
    st.subheader("👤 User Hybrid Recommendations")
    user_id = st.number_input("Enter User ID", min_value=1, max_value=20, value=1)
    
    if st.button("Generate Recommendations"):
        recs = service.recommend_for_user(user_id)
        
        st.write(f"### Results for User {user_id}")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🎬 Top Movies")
            for m in recs["movies"]:
                cf_score = round(m['components']['cf'], 4)
                cb_score = round(m['components']['cb'], 4)
                st.info(f"**{m['title']}**\n\nTotal Score: {round(m['score'], 4)} (CF: {cf_score} | CB: {cb_score})")
                
        with col2:
            st.markdown("#### 📚 Top Educational Products")
            for e in recs["education"]:
                cf_score = round(e['components']['cf'], 4)
                cb_score = round(e['components']['cb'], 4)
                st.success(f"**{e['title']}**\n\nTotal Score: {round(e['score'], 4)} (CF: {cf_score} | CB: {cb_score})")

elif test_mode == "Cross-Domain Mapping (Movie -> Edu)":
    st.subheader("🔀 Cross-Domain Recommendation Mapping")
    st.write("Demonstrates Semantic Embeddings bridging movies and distinct educational materials.")
    
    movie_id = st.number_input("Enter Source Movie ID", min_value=1, max_value=30, value=1)
    
    if st.button("Map semantic equivalents"):
        movie_title = service.movies[service.movies['item_id'] == str(movie_id)]['title'].values
        if len(movie_title) > 0:
            st.write(f"Source Movie: **{movie_title[0]}**")
        
        related_edu = service.get_education_for_movie(movie_id)
        for edu in related_edu:
            score = round(edu['score'], 4)
            sim = round(edu['content_sim'], 4)
            tag = round(edu['tag_sim'], 4)
            st.warning(f"📘 **{edu['title']}**\n\nMapping Score: {score} | (Semantic: {sim}, Tag Match: {tag})")
