import streamlit as st
import pandas as pd
from recommender import get_recommendations, generate_learning_path

st.set_page_config(
    page_title="Explainable AI Course Recommender",
    page_icon="🎓",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .card {
        background: linear-gradient(135deg, #1e2130, #252840);
        border: 1px solid #2e3250;
        border-radius: 14px;
        padding: 20px 24px;
        margin-bottom: 18px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }
    .card:hover { border-color: #4f6ef7; transition: border-color 0.2s; }
    .course-title { font-size: 1.2rem; font-weight: 700; color: #e8eaf6; margin-bottom: 4px; }
    .meta-row { font-size: 0.82rem; color: #9e9eb8; margin-bottom: 12px; }
    .explanation-box {
        background: rgba(79, 110, 247, 0.1);
        border-left: 3px solid #4f6ef7;
        border-radius: 6px;
        padding: 10px 14px;
        font-size: 0.9rem;
        color: #c5cae9;
        margin-top: 10px;
    }
    .ai-badge {
        background: linear-gradient(90deg, #7c3aed, #4f6ef7);
        color: white;
        font-size: 0.7rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 20px;
        margin-left: 8px;
    }
    .rule-badge {
        background: #2e3250;
        color: #9e9eb8;
        font-size: 0.7rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 20px;
        margin-left: 8px;
    }
    .skill-chip {
        display: inline-block;
        background: #1a2040;
        border: 1px solid #3a4070;
        color: #8892d8;
        font-size: 0.72rem;
        padding: 2px 9px;
        border-radius: 12px;
        margin: 2px 3px 2px 0;
    }
    .matched-chip {
        background: rgba(79,110,247,0.2);
        border-color: #4f6ef7;
        color: #a5b4fc;
    }
    .score-bar-bg {
        background: #1a2040;
        border-radius: 6px;
        height: 6px;
        margin-top: 6px;
    }
    .section-header {
        font-size: 1.05rem;
        font-weight: 600;
        color: #a5b4fc;
        margin: 18px 0 10px 0;
        letter-spacing: 0.03em;
    }
    .history-item {
        background: #1a2040;
        border-radius: 8px;
        padding: 6px 12px;
        margin-bottom: 6px;
        font-size: 0.82rem;
        color: #9e9eb8;
        cursor: pointer;
    }
    div[data-testid="stMetricValue"] { font-size: 1.4rem !important; color: #a5b4fc !important; }
</style>
""", unsafe_allow_html=True)

# ── Session State ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "results" not in st.session_state:
    st.session_state.results = []
if "last_input" not in st.session_state:
    st.session_state.last_input = {}
if "feedback" not in st.session_state:
    st.session_state.feedback = {}   # {course_name: 1 or -1}
if "learning_path" not in st.session_state:
    st.session_state.learning_path = ""
if "user_input" not in st.session_state:
    st.session_state.user_input = ""

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    gemini_key = st.text_input(
        "Gemini API Key (optional)",
        type="password",
        placeholder="AIza...",
        help="Add your Gemini API key to get AI-generated explanations. Leave blank for rule-based explanations.",
    )
    if gemini_key:
        st.success("✅ Gemini AI explanations enabled")
    else:
        st.info("ℹ️ Using rule-based explanations. Add a Gemini API key for richer AI explanations.")

    st.markdown("---")
    st.markdown("## 🎯 Quick Interest Tags")
    st.markdown("Click to auto-fill interests:")

    tag_groups = {
        "🤖 AI / ML": "AI, machine learning, python",
        "🧠 Deep Learning": "deep learning, neural networks, tensorflow",
        "✨ Generative AI": "generative AI, LLM, prompt engineering",
        "🔐 Cybersecurity": "cybersecurity, ethical hacking, networking",
        "☁️ Cloud": "cloud computing, AWS, DevOps",
        "🌐 Web Dev": "web development, javascript, react",
        "📊 Data Science": "data science, pandas, statistics",
        "🔤 NLP": "NLP, transformers, BERT, text processing",
    }

    for label, value in tag_groups.items():
        if st.button(label, use_container_width=True, key=f"tag_{label}"):
            st.session_state.user_input = value

    st.markdown("---")
    if st.session_state.history:
        st.markdown("## 🕓 Search History")
        for h in reversed(st.session_state.history[-6:]):
            st.markdown(f"<div class='history-item'>🔍 {h}</div>", unsafe_allow_html=True)
        if st.button("Clear History", use_container_width=True):
            st.session_state.history = []

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 10px 0 4px 0;'>
    <span style='font-size:2.6rem;'>🎓</span>
    <h1 style='color:#e8eaf6; margin:4px 0 2px 0; font-size:2rem;'>Explainable AI Course Recommender</h1>
    <p style='color:#6b7280; font-size:0.95rem;'>Powered by TF-IDF · Cosine Similarity · Generative AI</p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ── Input Form ────────────────────────────────────────────────────────────────
col_left, col_right = st.columns([2, 1])

with col_left:
    user_input = st.text_input(
        "📌 Your Interests",
        key="user_input",
        placeholder="e.g. AI, Python, deep learning, neural networks",
        help="Enter topics, skills, or technologies you are interested in.",
    )
    goal = st.text_input(
        "🚀 Your Learning Goal (optional)",
        placeholder="e.g. get a job in AI, build a chatbot, learn data analysis",
        help="Describing your goal helps generate more specific explanations.",
    )

with col_right:
    level_filter = st.selectbox("🎚️ Difficulty Level", ["All", "Beginner", "Intermediate", "Advanced"])
    top_n = st.slider("📋 Number of Recommendations", min_value=1, max_value=10, value=5)

search_clicked = st.button("🔍 Get Recommendations", use_container_width=True, type="primary")

# ── Run Recommendation ────────────────────────────────────────────────────────
if search_clicked:
    if not user_input.strip():
        st.warning("⚠️ Please enter at least one interest to get recommendations.")
    else:
        with st.spinner("Analyzing your interests and generating recommendations..."):
            results = get_recommendations(
                user_interests=user_input,
                top_n=top_n,
                goal=goal,
                level_filter=level_filter,
                gemini_key=gemini_key,
            )
        st.session_state.results = results
        st.session_state.last_input = {"interests": user_input, "goal": goal}
        if user_input not in st.session_state.history:
            st.session_state.history.append(user_input)

# ── Display Results ───────────────────────────────────────────────────────────
LEVEL_ICON = {"Beginner": "🟢", "Intermediate": "🟡", "Advanced": "🔴"}
CATEGORY_ICON = {
    "AI": "🤖", "Generative AI": "✨", "Data Science": "📊",
    "Web Development": "🌐", "Cybersecurity": "🔐",
    "Cloud": "☁️", "Programming": "💻",
}

if st.session_state.results:
    results = st.session_state.results
    inp = st.session_state.last_input

    st.markdown("---")

    # Summary metrics
    m1, m2, m3, m4 = st.columns(4)
    ai_count = sum(1 for r in results if r["ai_powered"])
    avg_rating = sum(r["rating"] for r in results) / len(results)
    avg_score = sum(r["score"] for r in results) / len(results)
    m1.metric("📚 Courses Found", len(results))
    m2.metric("⭐ Avg Rating", f"{avg_rating:.1f}")
    m3.metric("🎯 Avg Match", f"{avg_score:.0%}")
    m4.metric("✨ AI Explanations", f"{ai_count}/{len(results)}")

    st.markdown(f"<div class='section-header'>Recommendations for: <span style='color:#e8eaf6'>{inp['interests']}</span>"
                + (f" &nbsp;·&nbsp; Goal: <span style='color:#e8eaf6'>{inp['goal']}</span>" if inp.get("goal") else "")
                + "</div>", unsafe_allow_html=True)

    # ── Apply feedback re-ranking ─────────────────────────────────────────────
    fb = st.session_state.feedback
    if fb:
        def feedback_score(r):
            return r["score"] + fb.get(r["course"], 0) * 0.15
        results = sorted(results, key=feedback_score, reverse=True)

    for i, r in enumerate(results, 1):
        cat_icon = CATEGORY_ICON.get(r["category"], "📂")
        lvl_icon = LEVEL_ICON.get(r["level"], "⚪")
        badge = "<span class='ai-badge'>✨ Gemini AI</span>" if r["ai_powered"] else "<span class='rule-badge'>⚡ Rule-Based</span>"

        skills_list = r["skills"].split()
        matched_set = set(r["matched_keywords"])
        chips_html = "".join(
            f"<span class='skill-chip {'matched-chip' if s in matched_set else ''}'>{s}</span>"
            for s in skills_list
        )

        st.markdown(f"""
        <div class='card'>
            <div class='course-title'>{i}. {r['course']} {badge}</div>
            <div class='meta-row'>
                {cat_icon} {r['category']} &nbsp;·&nbsp;
                {lvl_icon} {r['level']} &nbsp;·&nbsp;
                ⭐ {r['rating']} &nbsp;·&nbsp;
                🎯 Match: <strong style='color:#a5b4fc'>{r['score']:.0%}</strong>
            </div>
            <div style='margin-bottom:10px; font-size:0.83rem; color:#6b7280;'>{r['description']}</div>
            <div style='margin-bottom:10px;'>{chips_html}</div>
            <div class='explanation-box'>
                💡 <strong>Why this course?</strong><br>{r['explanation']}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── 1. Feedback buttons ───────────────────────────────────────────────
        current_fb = fb.get(r["course"], 0)
        fb_col1, fb_col2, fb_col3 = st.columns([1, 1, 8])
        with fb_col1:
            liked = current_fb == 1
            if st.button(
                f"👍 {'Liked' if liked else 'Like'}",
                key=f"like_{i}",
                type="primary" if liked else "secondary",
                use_container_width=True,
            ):
                st.session_state.feedback[r["course"]] = 0 if liked else 1
                st.rerun()
        with fb_col2:
            disliked = current_fb == -1
            if st.button(
                f"👎 {'Disliked' if disliked else 'Dislike'}",
                key=f"dislike_{i}",
                type="primary" if disliked else "secondary",
                use_container_width=True,
            ):
                st.session_state.feedback[r["course"]] = 0 if disliked else -1
                st.rerun()

    # ── 2. Category Distribution Chart ───────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📊 Category Distribution of Recommendations")
    cat_counts = {}
    for r in results:
        cat_counts[r["category"]] = cat_counts.get(r["category"], 0) + 1
    chart_df = pd.DataFrame(
        {"Category": list(cat_counts.keys()), "Courses": list(cat_counts.values())}
    ).set_index("Category")
    st.bar_chart(chart_df, use_container_width=True, height=260, color="#4f6ef7")
    st.caption("Each bar shows how many of your recommended courses belong to that category.")

    # ── 3. Learning Path Generator ────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🗺️ Generate My Learning Path")
    st.caption("Creates a week-by-week roadmap from your recommended courses.")

    if st.button("✨ Generate Learning Path", use_container_width=True, type="primary"):
        with st.spinner("Building your personalized roadmap..."):
            path = generate_learning_path(
                courses=results,
                interests=inp["interests"],
                goal=inp.get("goal", ""),
                gemini_key=gemini_key,
            )
        st.session_state.learning_path = path

    if st.session_state.learning_path:
        st.markdown(
            f"<div class='explanation-box' style='white-space:pre-wrap; font-size:0.88rem;'>"
            f"{st.session_state.learning_path}</div>",
            unsafe_allow_html=True,
        )
        st.download_button(
            "⬇️ Download Learning Path",
            data=st.session_state.learning_path,
            file_name="learning_path.txt",
            mime="text/plain",
        )

    # ── Export CSV ────────────────────────────────────────────────────────────
    st.markdown("---")
    export_df = pd.DataFrame([{
        "Course": r["course"], "Category": r["category"],
        "Level": r["level"], "Rating": r["rating"],
        "Match Score": f"{r['score']:.0%}",
        "Feedback": {1: "👍 Liked", -1: "👎 Disliked"}.get(fb.get(r["course"], 0), "—"),
        "Explanation": r["explanation"],
    } for r in results])
    st.download_button(
        "⬇️ Download Recommendations as CSV",
        data=export_df.to_csv(index=False),
        file_name="recommendations.csv",
        mime="text/csv",
        use_container_width=True,
    )

elif not search_clicked:
    st.markdown("""
    <div style='text-align:center; padding:40px 20px; color:#4b5563;'>
        <div style='font-size:3rem;'>🎯</div>
        <div style='font-size:1rem; margin-top:10px;'>Enter your interests above and click <strong style='color:#6b7280'>Get Recommendations</strong></div>
        <div style='font-size:0.85rem; margin-top:6px;'>Or use the Quick Interest Tags in the sidebar to get started instantly</div>
    </div>
    """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; font-size:0.78rem; color:#374151; padding:6px 0;'>
    Explainable AI Course Recommender &nbsp;·&nbsp; TF-IDF + Cosine Similarity + Gemini GenAI
    &nbsp;·&nbsp; Built with Streamlit
</div>
""", unsafe_allow_html=True)
