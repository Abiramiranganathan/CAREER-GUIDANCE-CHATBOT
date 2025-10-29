import streamlit as st
import pandas as pd
import numpy as np
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from difflib import SequenceMatcher
import warnings
warnings.filterwarnings('ignore')

# --- Page Config ---
st.set_page_config(page_title="Career & Course Recommendation Chatbot", page_icon="💼", layout="wide")

# --- Step 1: Load Preprocessed Datasets ---
@st.cache_data
def load_data():
    coursera_df = pd.read_csv('cleaned_coursera_dataset.csv', encoding='utf-8-sig', index_col=False)
    
    # Convert Ratings to numeric if not already (handle strings like '4.6')
    coursera_df['Ratings'] = pd.to_numeric(coursera_df['Ratings'], errors='coerce')
    
    # Remove duplicates based on Title and course_url, keeping the one with highest Ratings
    coursera_df = coursera_df.sort_values('Ratings', ascending=False).drop_duplicates(subset=['Title', 'course_url'], keep='first')
    
    career_skills_df = pd.read_csv('cleaned_combined_dataset.csv', encoding='utf-8-sig', index_col=False)
    career_skills_df.columns = career_skills_df.columns.str.strip()  # Strip any hidden whitespace in headers
    
    # Group skills by career
    career_to_skills = {}
    for _, row in career_skills_df.iterrows():
        career = row['Career']
        skills_str = row['Skill']
        if pd.notna(skills_str) and skills_str != '':
            skills = [s.strip() for s in skills_str.split(',') if s.strip()]
            if career not in career_to_skills:
                career_to_skills[career] = set()
            career_to_skills[career].update(skills)
    
    return coursera_df, career_to_skills

coursera_df, career_to_skills = load_data()
st.sidebar.info(f"Loaded Coursera dataset with {len(coursera_df)} rows.\nLoaded {len(career_to_skills)} unique careers.")

# --- Step 2: Initialize BERT Model ---
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# --- Step 3: Helper Functions ---
def normalize_text(text):
    """Clean and lowercase text for consistent comparison."""
    return re.sub(r'[^a-zA-Z0-9\s]', '', text).lower().strip()

def is_similar(a, b, min_ratio=0.8):
    """Check fuzzy similarity between two strings."""
    return SequenceMatcher(None, a.lower(), b.lower()).ratio() >= min_ratio

def embed_texts(texts):
    """Embed a list of texts using BERT."""
    if isinstance(texts, str):
        texts = [texts]
    embeddings = model.encode(texts)
    return embeddings

def compute_similarity(user_skills_emb, career_skills_emb):
    """Compute average cosine similarity between user's and career's skills."""
    if len(user_skills_emb) == 0 or len(career_skills_emb) == 0:
        return 0.0
    sim_matrix = cosine_similarity(user_skills_emb, career_skills_emb)
    return np.mean(sim_matrix)

def find_missing_skills(user_skills, career_skills, threshold=0.6):
    """Find missing skills using both fuzzy and semantic similarity."""
    user_skills_norm = [normalize_text(s) for s in user_skills]
    career_skills_norm = [normalize_text(s) for s in career_skills]

    user_emb = embed_texts(user_skills_norm)
    missing = []

    for i, skill in enumerate(career_skills_norm):
        # Skip if fuzzy similar to any user skill
        if any(is_similar(skill, u) for u in user_skills_norm):
            continue

        # Use semantic similarity (BERT)
        skill_emb = embed_texts([skill])
        max_sim = np.max(cosine_similarity(user_emb, skill_emb))

        if max_sim < threshold:
            missing.append(career_skills[i])  # keep original name
    return missing

def recommend_top_careers(user_skills, top_n=10):
    """Recommend top careers based on semantic similarity to user's skills."""
    if not user_skills:
        return []

    user_emb = embed_texts(user_skills)
    career_similarities = []

    for career, skills in career_to_skills.items():
        if not skills:
            continue
        career_skills_list = list(skills)
        career_emb = embed_texts(career_skills_list)
        similarity = compute_similarity(user_emb, career_emb)
        career_similarities.append((career, similarity, career_skills_list))

    career_similarities.sort(key=lambda x: x[1], reverse=True)
    top_careers = career_similarities[:top_n]
    return top_careers

def recommend_courses(skill, top_n=5, start_idx=0):
    """Recommend Coursera courses based on semantic similarity to the skill title."""
    if not skill:
        return []

    skill_emb = embed_texts([skill])
    title_col = 'Title' if 'Title' in coursera_df.columns else (
        'course_title' if 'course_title' in coursera_df.columns else 'Name'
    )
    course_titles = coursera_df[title_col].fillna('').astype(str).tolist()
    course_emb = embed_texts(course_titles)

    sim_scores = cosine_similarity(skill_emb, course_emb)[0]
    top_indices = np.argsort(sim_scores)[::-1][start_idx:start_idx + top_n]

    recommendations = []
    for idx in top_indices:
        row = coursera_df.iloc[idx]
        recommendations.append({
            'title': row[title_col],
            'url': row['course_url'],
            'rating': row['Ratings'],
            'enrollment': row['course_students_enrolled'],
            'similarity': sim_scores[idx]
        })
    return recommendations

# --- Step 4: Streamlit Chatbot Logic ---
if 'messages' not in st.session_state:
    st.session_state.messages = []
    st.session_state.user_skills = None
    st.session_state.top_careers = None
    st.session_state.selected_career = None
    st.session_state.missing_skills = None
    st.session_state.chosen_skill = None
    st.session_state.course_start_idx = 0
    st.session_state.current_step = 'welcome'  # 'welcome', 'get_skills', 'select_career', 'select_skill', 'view_courses'

# Initialize chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Welcome message if first run
if st.session_state.current_step == 'welcome':
    welcome_msg = """
    === Career & Course Recommendation System ===
    
    This system uses BERT for semantic analysis to suggest careers, missing skills, and Coursera courses.
    
    To get started, please enter your current skills (comma-separated, e.g., 'Python, Machine Learning').
    """
    st.session_state.messages.append({"role": "assistant", "content": welcome_msg})
    st.session_state.current_step = 'get_skills'
    st.rerun()

# Chat input
if prompt := st.chat_input("Enter your skills or respond based on the options..."):
    # Append user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response based on current step
    response = ""
    if st.session_state.current_step == 'get_skills':
        if prompt.lower() in ['exit', 'quit']:
            response = "Okay, session reset. You can start over anytime by entering your skills!"
            st.session_state.current_step = 'get_skills'
            # Clear session data to allow fresh start
            st.session_state.user_skills = None
            st.session_state.top_careers = None
            st.session_state.selected_career = None
            st.session_state.missing_skills = None
            st.session_state.chosen_skill = None
            st.session_state.course_start_idx = 0
        else:
            user_skills_raw = [s.strip() for s in prompt.split(',') if s.strip()]
            st.session_state.user_skills = [normalize_text(s) for s in user_skills_raw]
            st.session_state.top_careers = recommend_top_careers(st.session_state.user_skills)
            
            response = f"### Top 10 Careers Based on Your Skills: {', '.join([s[0] for s in st.session_state.top_careers[:3]])}..."
            for i, (career, sim, skills) in enumerate(st.session_state.top_careers, 1):
                missing = find_missing_skills(st.session_state.user_skills, skills)
                response += f"\n\n{i}. **{career}**"
                if missing:
                    response += f"\n   Missing Skills: {', '.join(missing[:5])}{'...' if len(missing) > 5 else ''} ({len(missing)} total)"
                else:
                    response += "\n   ✅ You already have all the required skills!"
            
            response += "\n\nReply with a career number (1-10), 'exit' to reset, or 'update skills' to change your skills."
            st.session_state.current_step = 'select_career'

    elif st.session_state.current_step == 'select_career':
        if prompt.lower() in ['exit', 'quit']:
            response = "Okay, session reset. You can start over anytime by entering your skills!"
            st.session_state.current_step = 'get_skills'
            # Clear session data to allow fresh start
            st.session_state.user_skills = None
            st.session_state.top_careers = None
            st.session_state.selected_career = None
            st.session_state.missing_skills = None
            st.session_state.chosen_skill = None
            st.session_state.course_start_idx = 0
        elif prompt.lower() == 'update skills':
            response = "Please enter your updated skills (comma-separated)."
            st.session_state.current_step = 'get_skills'
        else:
            try:
                career_idx = int(prompt) - 1
                if 0 <= career_idx < len(st.session_state.top_careers):
                    selected_career, sim, career_skills = st.session_state.top_careers[career_idx]
                    st.session_state.selected_career = selected_career
                    st.session_state.missing_skills = find_missing_skills(st.session_state.user_skills, career_skills)
                    
                    if not st.session_state.missing_skills:
                        response = f"✅ Great! You already have all skills for **{selected_career}**.\n\nReply 'back' to select another career, 'exit' to reset, or 'update skills'."
                        st.session_state.current_step = 'select_career'
                    else:
                        response = f"### Missing Skills for **{selected_career}**"
                        for i, skill in enumerate(st.session_state.missing_skills, 1):
                            response += f"\n{i}. {skill}"
                        response += "\n\nReply with a skill number to learn, 'back' to select another career, 'exit' to reset, or 'update skills'."
                        st.session_state.current_step = 'select_skill'
                else:
                    response = "Invalid career choice. Please enter a number 1-10."
            except ValueError:
                response = "Invalid input. Please enter a number 1-10, 'back', 'update skills', or 'exit'."

    elif st.session_state.current_step == 'select_skill':
        if prompt.lower() in ['exit', 'quit']:
            response = "Okay, session reset. You can start over anytime by entering your skills!"
            st.session_state.current_step = 'get_skills'
            # Clear session data to allow fresh start
            st.session_state.user_skills = None
            st.session_state.top_careers = None
            st.session_state.selected_career = None
            st.session_state.missing_skills = None
            st.session_state.chosen_skill = None
            st.session_state.course_start_idx = 0
        elif prompt.lower() == 'back':
            response = "Back to career selection.\n\nReply with a career number (1-10) or 'update skills'."
            st.session_state.current_step = 'select_career'
            st.session_state.selected_career = None
            st.session_state.missing_skills = None
        elif prompt.lower() == 'update skills':
            response = "Please enter your updated skills (comma-separated)."
            st.session_state.current_step = 'get_skills'
        else:
            try:
                skill_idx = int(prompt) - 1
                if 0 <= skill_idx < len(st.session_state.missing_skills):
                    st.session_state.chosen_skill = st.session_state.missing_skills[skill_idx]
                    st.session_state.course_start_idx = 0
                    
                    courses = recommend_courses(st.session_state.chosen_skill, top_n=5, start_idx=0)
                    response = f"### Top Coursera Courses for '{st.session_state.chosen_skill}'"
                    for i, course in enumerate(courses, 1):
                        response += f"\n\n{i}. **{course['title']}**"
                        response += f"\n   📎 URL: [{course['url']}]({course['url']})"
                        response += f"\n   ⭐ Rating: {course['rating']}"
                        response += f"\n   👥 Enrollment: {course['enrollment']:,}"
                    
                    response += "\n\nReply 'next' for more courses, 'another' for another skill, 'update skills', 'back' to careers, or 'exit' to reset."
                    st.session_state.current_step = 'view_courses'
                else:
                    response = "Invalid skill choice. Please enter a number."
            except ValueError:
                response = "Invalid input. Please enter a number, 'back', 'update skills', or 'exit'."

    elif st.session_state.current_step == 'view_courses':
        if prompt.lower() in ['exit', 'quit']:
            response = "Okay, session reset. You can start over anytime by entering your skills!"
            st.session_state.current_step = 'get_skills'
            # Clear session data to allow fresh start
            st.session_state.user_skills = None
            st.session_state.top_careers = None
            st.session_state.selected_career = None
            st.session_state.missing_skills = None
            st.session_state.chosen_skill = None
            st.session_state.course_start_idx = 0
        elif prompt.lower() == 'back':
            response = "Back to career selection."
            st.session_state.current_step = 'select_career'
            st.session_state.chosen_skill = None
            st.session_state.course_start_idx = 0
        elif prompt.lower() == 'another':
            response = f"### Missing Skills for **{st.session_state.selected_career}**"
            for i, skill in enumerate(st.session_state.missing_skills, 1):
                response += f"\n{i}. {skill}"
            response += "\n\nReply with a skill number, 'back', 'update skills', or 'exit'."
            st.session_state.current_step = 'select_skill'
            st.session_state.chosen_skill = None
            st.session_state.course_start_idx = 0
        elif prompt.lower() == 'update skills':
            response = "Please enter your updated skills (comma-separated)."
            st.session_state.current_step = 'get_skills'
        elif prompt.lower() == 'next':
            st.session_state.course_start_idx += 5
            courses = recommend_courses(st.session_state.chosen_skill, top_n=5, start_idx=st.session_state.course_start_idx)
            response = "### Next 5 Courses"
            for i, course in enumerate(courses, 1):
                response += f"\n\n{i}. **{course['title']}** - [URL]({course['url']}) (Rating: {course['rating']})"
            response += "\n\nReply 'next' for more, 'another', 'update skills', 'back', or 'exit'."
        else:
            response = "Invalid option. Reply 'next', 'another', 'update skills', 'back', or 'exit'."

    # Append assistant response
    st.session_state.messages.append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        st.markdown(response)

    # Rerun to update display
    st.rerun()

# Sidebar for reset
if st.sidebar.button("Reset Chat"):
    st.session_state.messages = []
    st.session_state.user_skills = None
    st.session_state.top_careers = None
    st.session_state.selected_career = None
    st.session_state.missing_skills = None
    st.session_state.chosen_skill = None
    st.session_state.course_start_idx = 0
    st.session_state.current_step = 'welcome'
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("**Instructions:**")
st.sidebar.markdown("- Start by entering your skills.")
st.sidebar.markdown("- Select careers by number.")
st.sidebar.markdown("- Choose missing skills by number.")
st.sidebar.markdown("- Use 'next', 'another', 'back', 'update skills' as needed.")
st.sidebar.markdown("- 'exit' or 'quit' will reset the session—type skills to continue!")

