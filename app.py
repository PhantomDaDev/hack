import streamlit as st
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity

# ---------- Sample Database ----------
data = [
    ["Alice", "School 1", 9, "Math", "Morning", "Visual", 12],
    ["Bob", "School 2", 10, "Physics", "Afternoon", "Auditory", 8],
    ["Charlie", "School 1", 11, "Chemistry", "Evening", "Visual", 15],
    ["Diana", "School 3", 12, "Math", "Morning", "Kinesthetic", 10],
    ["Ethan", "School 1", 10, "Biology", "Afternoon", "Auditory", 9],
]

student_df = pd.DataFrame(data, columns=["Name", "School", "Grade", "Subject", "Available", "Style", "Sessions"])

encoder = OneHotEncoder()
encoded_features = encoder.fit_transform(student_df[["Subject", "Available", "Style"]]).toarray()

# ---------- Matching Function ----------
def find_peer_matches(subject, available, style, confidence, school, school_filter):
    request_df = pd.DataFrame([[subject, available, style]], columns=["Subject", "Available", "Style"])
    request_encoded = encoder.transform(request_df).toarray()
    
    n_subject = len(encoder.categories_[0])
    n_available = len(encoder.categories_[1])
    n_style = len(encoder.categories_[2])

    subject_similarity = cosine_similarity(request_encoded[:, :n_subject], encoded_features[:, :n_subject])[0]
    available_similarity = cosine_similarity(
        request_encoded[:, n_subject:n_subject+n_available], 
        encoded_features[:, n_subject:n_subject+n_available]
    )[0]
    style_similarity = cosine_similarity(
        request_encoded[:, n_subject+n_available:], 
        encoded_features[:, n_subject+n_available:]
    )[0]

    weighted_score = 0.5*subject_similarity + 0.3*available_similarity + 0.2*style_similarity
    if confidence <= 2:
        weighted_score *= 1.2
    weighted_score = weighted_score.clip(max=1.0)
    
    student_df["Score"] = weighted_score
    
    # Apply school filter
    if school_filter == "Same School":
        filtered = student_df[student_df["School"] == school]
    elif school_filter == "Other Schools":
        filtered = student_df[student_df["School"] != school]
    else:
        filtered = student_df

    matched = filtered.sort_values(by="Score", ascending=False)
    return matched.head(3)[["Name","School","Subject","Available","Style","Score"]]

# ---------- Streamlit App ----------
st.set_page_config(page_title="MindLink", page_icon="🧠", layout="centered")

# ---------- Inter Font + Global Styles ----------
st.markdown("""
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
    html, body, [class*="css"]  {font-family: 'Inter', sans-serif;}
    .card {
        padding: 20px; 
        border-radius: 20px; 
        margin: 10px 0;
        background: linear-gradient(135deg, #1e3c72, #2a5298);
        color: #fff;
        box-shadow: 0 8px 20px rgba(0,0,0,0.3);
        transition: transform 0.2s ease;
    }
    .card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 25px rgba(0,0,0,0.4);
    }
    .score {
        font-weight: 700;
        font-size: 18px;
        color: #00FFE0;
    }
    h1 {text-align:center; color:#00FFE0;}
    p.subtitle {text-align:center; color:gray; font-size:16px;}
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1>🧠 MindLink</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Find your perfect study partner — smarter, faster, together.</p>", unsafe_allow_html=True)

# ---------- Input Form ----------
with st.form("peer_form"):
    name = st.text_input("Your Name")
    school = st.selectbox("Your School", student_df["School"].unique())
    subject = st.selectbox("Subject you need help with", ["Math","Physics","Chemistry","Biology"])
    available = st.selectbox("Available Time", ["Morning","Afternoon","Evening"])
    style = st.selectbox("Learning Style", ["Visual","Auditory","Kinesthetic"])
    confidence = st.slider("Confidence Level (1-Low → 5-High)", 1, 5, 3)
    school_filter = st.radio("Search Tutors From:", ["Same School","Other Schools","All Schools"])
    submitted = st.form_submit_button("🔍 Find Peer Tutors")

# ---------- Display Matches ----------
if submitted:
    if not name:
        st.warning("⚠️ Please enter your name!")
    else:
        matches = find_peer_matches(subject, available, style, confidence, school, school_filter)
        if matches.empty:
            st.error("No matches found! Try changing your filters.")
        else:
            st.markdown("### 🎯 Top Matches")
            for _, row in matches.iterrows():
                score_percent = round(row["Score"]*100,1)
                st.markdown(f"""
                    <div class='card'>
                        <h3>{row['Name']} ({row['School']})</h3>
                        <p>📘 {row['Subject']} | 🕐 {row['Available']} | 🎨 {row['Style']}</p>
                        <p class='score'>Match Score: {score_percent}%</p>
                    </div>
                """, unsafe_allow_html=True)
