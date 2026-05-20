import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Load & preprocess dataset ─────────────────────────────────────────────────
df = pd.read_csv("courses.csv")
df["combined"] = (
    df["course_name"] + " " +
    df["skills"] + " " +
    df["category"] + " " +
    df["description"]
).str.lower()

vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
tfidf_matrix = vectorizer.fit_transform(df["combined"])

# ── Synonym / concept expansion map ──────────────────────────────────────────
# Covers common short inputs that don't literally appear in course text
SYNONYM_MAP = {
    "networking": "networking network protocols TCP IP routing switching LAN WAN cisco",
    "network": "networking network protocols TCP IP routing switching LAN WAN infrastructure",
    "ai": "artificial intelligence machine learning deep learning neural networks python",
    "ml": "machine learning python scikit-learn algorithms data science",
    "dl": "deep learning neural networks tensorflow keras CNN RNN",
    "nlp": "natural language processing text transformers BERT sentiment analysis",
    "genai": "generative AI LLM prompt engineering chatgpt langchain",
    "llm": "large language models generative AI prompt engineering chatgpt",
    "cv": "computer vision opencv image processing object detection deep learning",
    "web": "web development javascript html css frontend backend",
    "frontend": "frontend web development javascript react html css",
    "backend": "backend web development nodejs django REST API server",
    "fullstack": "full stack web development javascript nodejs react mongodb",
    "mobile": "mobile development android iOS flutter react native",
    "android": "android mobile development java kotlin UI activities",
    "ios": "iOS mobile development swift xcode UIKit SwiftUI",
    "cloud": "cloud computing AWS azure google cloud devops infrastructure",
    "aws": "amazon web services cloud computing EC2 S3 lambda serverless",
    "azure": "microsoft azure cloud virtual machines storage networking",
    "gcp": "google cloud platform bigquery kubernetes cloud storage",
    "devops": "devops CI CD pipeline jenkins git automation infrastructure",
    "docker": "docker containerization devops kubernetes microservices",
    "kubernetes": "kubernetes orchestration docker containerization microservices deployment",
    "security": "cybersecurity network security ethical hacking penetration testing",
    "cybersecurity": "cybersecurity ethical hacking penetration testing network security firewall",
    "hacking": "ethical hacking penetration testing cybersecurity kali linux exploits",
    "blockchain": "blockchain cryptocurrency bitcoin ethereum distributed ledger",
    "crypto": "cryptocurrency blockchain bitcoin ethereum token web3",
    "web3": "web3 blockchain ethereum smart contracts decentralized",
    "game": "game development unity unreal engine C# 3D 2D design",
    "unity": "unity game development C# 3D 2D physics animation",
    "data": "data science python pandas statistics machine learning analysis",
    "database": "database SQL mysql postgresql data management queries",
    "sql": "SQL database mysql postgresql queries joins data management",
    "bigdata": "big data hadoop spark kafka distributed computing ETL",
    "spark": "apache spark big data data engineering distributed computing",
    "iot": "internet of things IoT raspberry pi arduino sensors embedded",
    "robotics": "robotics automation ROS python sensors control systems",
    "quantum": "quantum computing qubits algorithms IBM quantum python",
    "ar": "augmented reality AR VR unity 3D immersive experiences",
    "vr": "virtual reality VR AR unity 3D immersive experiences",
    "design": "UI UX design figma prototyping wireframing user experience",
    "uiux": "UI UX design figma user research wireframing prototyping",
    "marketing": "digital marketing SEO social media content analytics",
    "seo": "SEO search engine optimization content marketing keywords ranking",
    "agile": "agile scrum sprint planning project management kanban",
    "scrum": "scrum agile sprint planning retrospective product backlog",
    "linux": "linux system administration bash scripting shell server management",
    "git": "git github version control branching merging collaboration",
    "python": "python programming machine learning data science automation",
    "javascript": "javascript web development frontend nodejs react",
    "java": "java programming object oriented spring boot backend",
    "cpp": "C++ object oriented programming data structures algorithms",
    "rust": "rust systems programming memory safety concurrency performance",
    "golang": "go programming backend microservices concurrency performance",
    "r": "R programming data science statistics visualization",
    "excel": "excel data analysis pivot tables formulas business reporting",
    "tableau": "tableau data visualization dashboard business intelligence",
    "powerbi": "power bi data visualization dashboard business intelligence",
    "mlops": "MLOps model deployment docker kubernetes flask production",
    "5g": "5G wireless technology network protocols telecommunications",
    "edge": "edge computing IoT distributed systems real-time processing",
}


def _expand_query(user_interests: str, gemini_key: str) -> str:
    """Expand user query using Gemini API or synonym map fallback."""
    tokens = re.split(r"[,\s]+", user_interests.lower().strip())
    tokens = [t for t in tokens if t]

    if gemini_key:
        try:
            return _gemini_expand(user_interests, gemini_key)
        except Exception:
            pass

    # Rule-based synonym expansion
    expanded_parts = [user_interests]
    for token in tokens:
        clean = token.strip(".,!?")
        if clean in SYNONYM_MAP:
            expanded_parts.append(SYNONYM_MAP[clean])
    return " ".join(expanded_parts)


def _gemini_expand(user_interests: str, api_key: str) -> str:
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-1.5-flash")
    prompt = (
        f"The user is interested in: '{user_interests}'.\n"
        f"Expand this into a rich list of related technical keywords, concepts, tools, "
        f"technologies, and subject areas that would appear in course titles and descriptions. "
        f"Return ONLY a space-separated list of keywords, no sentences, no punctuation, no explanation. "
        f"Include at least 20 relevant keywords."
    )
    response = model.generate_content(prompt)
    expanded = response.text.strip().replace("\n", " ").replace(",", " ")
    return f"{user_interests} {expanded}"


def get_recommendations(
    user_interests: str,
    top_n: int = 5,
    goal: str = "",
    level_filter: str = "All",
    gemini_key: str = "",
):
    # Step 1: Expand the query
    expanded_query = _expand_query(user_interests, gemini_key)
    full_query = f"{expanded_query} {goal}".strip()

    # Step 2: Vectorize and score
    user_vec = vectorizer.transform([full_query.lower()])
    scores = cosine_similarity(user_vec, tfidf_matrix).flatten()
    top_indices = scores.argsort()[::-1]

    results = []
    for idx in top_indices:
        if scores[idx] == 0:
            break
        course = df.iloc[idx]
        if level_filter != "All" and course["level"] != level_filter:
            continue
        matched = _matched_keywords(user_interests, expanded_query, course)
        explanation, ai_powered = _explain(user_interests, goal, course, matched, gemini_key)
        results.append({
            "course": course["course_name"],
            "category": course["category"],
            "level": course["level"],
            "rating": course["rating"],
            "description": course["description"],
            "skills": course["skills"],
            "matched_keywords": list(matched),
            "score": round(float(scores[idx]), 3),
            "explanation": explanation,
            "ai_powered": ai_powered,
        })
        if len(results) == top_n:
            break
    return results


def _matched_keywords(user_interests: str, expanded_query: str, course: pd.Series) -> set:
    # Match original user tokens against course text (not expanded, to keep explanations honest)
    user_keywords = set(re.split(r"[,\s]+", user_interests.lower().strip()))
    course_text = (
        course["skills"] + " " + course["category"] + " " +
        course["description"] + " " + course["course_name"]
    ).lower()
    course_words = set(re.split(r"\s+", course_text))
    direct = {kw for kw in user_keywords if kw and kw in course_words}

    # Also match expanded synonyms for display
    expanded_keywords = set(re.split(r"\s+", expanded_query.lower()))
    indirect = {kw for kw in expanded_keywords if kw and kw in course_words and len(kw) > 3}
    return direct | (indirect & user_keywords)


def _explain(user_interests: str, goal: str, course: pd.Series, matched: set, gemini_key: str):
    if gemini_key:
        try:
            return _gemini_explain(user_interests, goal, course, gemini_key), True
        except Exception:
            pass
    return _rule_explain(user_interests, goal, course, matched), False


def _rule_explain(user_interests: str, goal: str, course: pd.Series, matched: set) -> str:
    parts = []
    if matched:
        parts.append(f"your interest in {', '.join(sorted(matched))}")
    if goal:
        parts.append(f"your goal to {goal.lower()}")
    if parts:
        reason = " and ".join(parts)
        return (
            f"This {course['level'].lower()}-level {course['category']} course is recommended because "
            f"it directly aligns with {reason}. "
            f"It covers {', '.join(course['skills'].split()[:6])}, which matches your learning profile."
        )
    # Fallback: explain via category match
    tokens = re.split(r"[,\s]+", user_interests.lower())
    for token in tokens:
        if token in SYNONYM_MAP:
            related = SYNONYM_MAP[token].split()[:4]
            return (
                f"This {course['level'].lower()}-level {course['category']} course is recommended "
                f"because '{token}' relates to {', '.join(related)}, which this course covers."
            )
    return (
        f"This {course['level'].lower()}-level {course['category']} course is recommended "
        f"based on strong content similarity with your stated interests in {user_interests}."
    )


def _gemini_explain(user_interests: str, goal: str, course: pd.Series, api_key: str) -> str:
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-1.5-flash")
    prompt = (
        f"A user is interested in: {user_interests}.\n"
        f"Their learning goal: {goal or 'Not specified'}.\n"
        f"Recommended course: '{course['course_name']}' (Level: {course['level']}, Category: {course['category']}).\n"
        f"Course covers: {course['skills']}.\n"
        f"Course description: {course['description']}.\n\n"
        f"In 2-3 sentences, explain in a friendly and specific way why this course is a great match for this user. "
        f"Mention their specific interests and how the course helps them reach their goal."
    )
    response = model.generate_content(prompt)
    return response.text.strip()


def generate_learning_path(courses: list, interests: str, goal: str, gemini_key: str) -> str:
    course_list = "\n".join(
        f"- {c['course']} (Level: {c['level']}, Skills: {c['skills']})"
        for c in courses
    )
    if gemini_key:
        try:
            import google.generativeai as genai
            genai.configure(api_key=gemini_key)
            model = genai.GenerativeModel("gemini-1.5-flash")
            prompt = (
                f"A learner is interested in: {interests}.\n"
                f"Their goal: {goal or 'Not specified'}.\n"
                f"They have been recommended these courses:\n{course_list}\n\n"
                f"Create a practical week-by-week learning roadmap using these courses. "
                f"For each course assign a realistic week range (e.g. Week 1-2). "
                f"Add one motivational tip per course. Format as a clean numbered list. "
                f"End with a short 2-sentence summary of what they will achieve."
            )
            response = model.generate_content(prompt)
            return response.text.strip()
        except Exception:
            pass
    lines = ["Your Personalized Learning Roadmap\n"]
    week = 1
    for c in courses:
        duration = {"Beginner": 2, "Intermediate": 3, "Advanced": 4}.get(c["level"], 2)
        lines.append(f"Week {week}-{week + duration - 1} -> {c['course']} ({c['level']})")
        lines.append(f"   Skills you will gain: {', '.join(c['skills'].split()[:6])}\n")
        week += duration
    lines.append(f"Goal: {goal or interests} - estimated completion in {week - 1} weeks.")
    return "\n".join(lines)
