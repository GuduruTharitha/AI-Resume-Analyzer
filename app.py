import hashlib
import re
from html import escape
from io import BytesIO

import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from vectorizer import vectorize_text
from similarity import calculate_similarity
from skill_matcher import analyze_skills


st.set_page_config(page_title="AI Resume Analyzer", page_icon="📄", layout="wide")

SKILLS = [
    "python", "java", "c", "c++", "c#", "sql", "html", "css",
    "javascript", "react", "angular", "node.js", "git", "github",
    "mysql", "mongodb", "machine learning", "deep learning",
    "artificial intelligence", "ai", "ml", "data science",
    "data structures", "algorithms", "nlp", "tensorflow", "pytorch",
    "numpy", "pandas", "scikit-learn", "streamlit", "flask", "django",
    "docker", "kubernetes", "aws", "azure", "linux", "rest api",
    "dbms", "computer networks", "operating systems"
]

st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem;}
.score-card {
    background: #18263a; border: 1px solid #334155;
    border-radius: 16px; padding: 22px 10px; text-align: center;
    color: #f1f5f9; margin-bottom: 12px;
}
.score-ring {
    width: 136px; height: 136px; border-radius: 50%;
    display: grid; place-items: center; margin: 0 auto 12px;
}
.score-center {
    width: 112px; height: 112px; border-radius: 50%;
    background: #18263a; display: grid; place-items: center;
    font-size: 23px; font-weight: 700; font-variant-numeric: tabular-nums;
}
.skill-chip {
    display: inline-block; padding: 6px 11px; margin: 4px 3px;
    border-radius: 20px; font-size: 14px; line-height: 1.4;
    overflow-wrap: anywhere;
}
[data-testid="stMetric"] {
    background: #18263a; border: 1px solid #334155;
    border-radius: 12px; padding: 12px;
}
</style>
""", unsafe_allow_html=True)


def extract_text_from_pdf(pdf_bytes):
    reader = PdfReader(BytesIO(pdf_bytes))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    return text, len(reader.pages)


def clean_text(text):
    text = text.lower()
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", " ", text)
    text = re.sub(r"(?<!\w)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\w)", " ", text)
    text = re.sub(r"\bjava\s+script\b", "javascript", text)
    text = re.sub(r"\bnode\.js\b", "nodejs", text)
    text = re.sub(r"\bscikit-learn\b", "scikit learn", text)
    text = re.sub(r"[^a-z0-9+#\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    return text.split()


def remove_stop_words(tokens):
    return [word for word in tokens if word not in ENGLISH_STOP_WORDS]


def extract_skills(text):
    found = []
    aliases = {"ai": "artificial intelligence", "ml": "machine learning"}
    for skill in SKILLS:
        pattern = (
            r"(?<![a-z0-9+#])"
            + re.escape(clean_text(skill))
            + r"(?![a-z0-9+#])"
        )
        if re.search(pattern, text):
            found.append(aliases.get(skill, skill))
    return sorted(set(found))


def generate_suggestions(missing_skills, job_skills):
    if not job_skills:
        suggestions = [
            "No known technical skills were detected in the job description. "
            "Review its requirements manually."
        ]
    elif missing_skills:
        suggestions = [
            f"Consider learning {skill}, or highlight it if you already have relevant experience."
            for skill in missing_skills
        ]
    else:
        suggestions = ["No missing skills identified among the detected job skills."]
    return suggestions + [
        "Highlight projects relevant to the job description.",
        "Use clear action verbs and measurable achievements.",
        "Include only skills you genuinely possess.",
        "Keep your resume concise and well structured."
    ]


def run_analysis(resume_text, job_description):
    cleaned_resume = clean_text(resume_text)
    cleaned_job = clean_text(job_description)
    resume_tokens = tokenize(cleaned_resume)
    job_tokens = tokenize(cleaned_job)
    filtered_resume = remove_stop_words(resume_tokens)
    filtered_job = remove_stop_words(job_tokens)
    resume_skills = extract_skills(cleaned_resume)
    job_skills = extract_skills(cleaned_job)
    skills = analyze_skills(resume_skills, job_skills)

    matrix = None
    similarity = None
    if filtered_resume and filtered_job:
        try:
            matrix = vectorize_text(" ".join(filtered_resume), " ".join(filtered_job))
            if matrix[0:1].nnz and matrix[1:2].nnz:
                similarity = max(0.0, min(1.0, float(calculate_similarity(matrix))))
        except ValueError:
            matrix = None

    return {
        "resume_text": resume_text,
        "cleaned_resume": cleaned_resume,
        "cleaned_job": cleaned_job,
        "resume_tokens": resume_tokens,
        "job_tokens": job_tokens,
        "filtered_resume": filtered_resume,
        "filtered_job": filtered_job,
        "resume_skills": resume_skills,
        "job_skills": job_skills,
        **skills,
        "tfidf_matrix": matrix,
        "similarity_score": similarity,
        "match_percentage": None if similarity is None else similarity * 100,
        "suggestions": generate_suggestions(skills["missing_skills"], job_skills),
    }


def format_score(value):
    return "N/A" if value is None else f"{value:.2f}%"


def score_card(label, value, color):
    percent = 0.0 if value is None else max(0.0, min(100.0, float(value)))
    st.markdown(
        f'<div class="score-card">'
        f'<div class="score-ring" style="background:conic-gradient({color} {percent:.4f}%, #334155 0);">'
        f'<div class="score-center">{format_score(value)}</div></div>'
        f'<strong>{escape(label)}</strong></div>',
        unsafe_allow_html=True
    )


def show_skills(skills, background, color, empty_message):
    if not skills:
        st.caption(empty_message)
        return
    chips = "".join(
        f'<span class="skill-chip" style="background:{background};color:{color};">'
        f'{escape(skill)}</span>'
        for skill in skills
    )
    st.markdown(chips, unsafe_allow_html=True)


def build_report(result):
    sections = [
        "AI RESUME ANALYZER",
        "=" * 40,
        f"File Name: {result['file_name']}",
        f"Total Pages: {result['page_count']}",
        f"TEXT SIMILARITY: {format_score(result['match_percentage'])}",
        f"SKILL MATCH: {format_score(result['skill_percentage'])}",
    ]
    for heading, key in [
        ("MATCHED SKILLS", "matched_skills"),
        ("MISSING SKILLS", "missing_skills"),
        ("ADDITIONAL SKILLS", "additional_skills")
    ]:
        sections += ["", heading, ", ".join(result[key]) or "None detected"]
    sections += ["", "IMPROVEMENT SUGGESTIONS"]
    sections += [f"{i}. {s}" for i, s in enumerate(result["suggestions"], 1)]
    sections += [
        "", "=" * 40,
        "Scores measure text similarity and detected skill overlap, not hiring probability.",
        "Missing skills are not detected in the resume; they are not independently verified.",
        "Developed by Guduru Tharitha"
    ]
    return "\n".join(sections)


with st.sidebar:
    st.header("AI Resume Analyzer")
    st.caption("NLP-based resume comparison")
    st.divider()
    st.subheader("Technologies")
    st.write("Python · Streamlit · Scikit-learn · PyPDF")
    st.write("TF-IDF · Cosine Similarity · Skill Matching")
    st.divider()
    st.caption("Developed by Guduru Tharitha")
    st.markdown("[View source code](https://github.com/GuduruTharitha/AI-Resume-Analyzer)")


st.title("AI Resume Analyzer")
st.write("Compare your resume with a job description and identify relevant skills.")

left, right = st.columns([1, 1.4])
with left:
    uploaded_file = st.file_uploader("Upload your resume", type=["pdf"])
    st.caption("For this public demo, use a sample resume without sensitive personal details.")
with right:
    job_description = st.text_area(
        "Job description", height=190,
        placeholder="Paste the job description here..."
    )

pdf_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
input_key = (
    uploaded_file.name, hashlib.sha256(pdf_bytes).hexdigest(), job_description
) if uploaded_file is not None else None

# Discard results whenever the actual inputs change, even if filenames match.
if "analysis" in st.session_state:
    if st.session_state["analysis"]["input_key"] != input_key:
        st.session_state.pop("analysis", None)
        st.info("Inputs changed. Click Analyze Resume again.")

if st.button("🔍 Analyze Resume", type="primary", use_container_width=True):
    st.session_state.pop("analysis", None)
    if uploaded_file is None:
        st.warning("Please upload your resume.")
    elif not job_description.strip():
        st.warning("Please enter the job description.")
    else:
        try:
            with st.spinner("Analyzing your resume..."):
                resume_text, page_count = extract_text_from_pdf(pdf_bytes)
                if not resume_text.strip():
                    st.warning("No readable text found in the PDF.")
                else:
                    result = run_analysis(resume_text, job_description)
                    result.update(
                        file_name=uploaded_file.name,
                        page_count=page_count,
                        input_key=input_key
                    )
                    st.session_state["analysis"] = result
        except Exception:
            st.error("Unable to process the resume. Please use a valid, unlocked PDF.")


if "analysis" in st.session_state:
    result = st.session_state["analysis"]
    st.success("Resume analysis completed successfully!")
    st.divider()
    st.header("Resume Analysis Dashboard")
    col1, col2 = st.columns(2)
    with col1:
        score_card("Text Similarity", result["match_percentage"], "#818cf8")
    with col2:
        score_card("Skill Match", result["skill_percentage"], "#34d399")

    if result["match_percentage"] is None:
        st.warning("Insufficient valid text for similarity analysis.")
    if result["skill_percentage"] is None:
        st.warning("No known technical skills detected in the job description.")

    st.caption("Scores measure text similarity and detected skill overlap, not hiring probability.")
    a, b, c = st.columns(3)
    a.metric("Matched skills", len(result["matched_skills"]))
    b.metric("Missing skills", len(result["missing_skills"]))
    c.metric("Additional skills", len(result["additional_skills"]))

    st.divider()
    st.header("Technical Skills Analysis")
    a, b, c = st.columns(3)
    with a:
        st.subheader("Matched Skills")
        show_skills(result["matched_skills"], "#064e3b", "#a7f3d0", "No matched skills detected.")
    with b:
        st.subheader("Missing Skills")
        show_skills(result["missing_skills"], "#7f1d1d", "#fecaca", "No missing skills identified.")
    with c:
        st.subheader("Additional Skills")
        show_skills(result["additional_skills"], "#1e3a8a", "#bfdbfe", "No additional skills detected.")
    st.caption("Missing means not detected in the resume text, not proof that you lack the skill.")

    st.divider()
    st.header("Resume Improvement Suggestions")
    for suggestion in result["suggestions"]:
        st.write("•", suggestion)

    st.divider()
    st.header("Resume Information")
    a, b, c, d = st.columns(4)
    a.metric("Pages", result["page_count"])
    b.metric("Original words", len(result["resume_text"].split()))
    c.metric("Cleaned words", len(result["resume_tokens"]))
    d.metric("Filtered words", len(result["filtered_resume"]))
    st.text("File: " + result["file_name"])

    st.header("Detailed NLP Analysis")
    with st.expander("Original Resume Text"):
        st.text_area("Original content", result["resume_text"], height=230, disabled=True)
    with st.expander("Preprocessed Text"):
        st.text_area("Cleaned resume", result["cleaned_resume"], height=200, disabled=True)
        st.text_area("Cleaned job description", result["cleaned_job"], height=140, disabled=True)
    with st.expander("Tokenization Results"):
        st.write("Resume tokens:", result["resume_tokens"])
        st.write("Job description tokens:", result["job_tokens"])
    with st.expander("Stop Words Removal"):
        st.write("Filtered resume tokens:", result["filtered_resume"])
        st.write("Filtered job tokens:", result["filtered_job"])
    with st.expander("Detected Technical Skills"):
        st.write("Resume skills:", result["resume_skills"])
        st.write("Job description skills:", result["job_skills"])
    with st.expander("TF-IDF Vectorization"):
        matrix = result["tfidf_matrix"]
        if matrix is not None:
            a, b = st.columns(2)
            a.metric("Total documents", matrix.shape[0])
            b.metric("Unique features", matrix.shape[1])
            # Limit the dense preview to avoid large displays for long PDFs.
            st.write(matrix[:, :200].toarray())
            if matrix.shape[1] > 200:
                st.caption("Showing the first 200 features. Scores use the full matrix.")
        else:
            st.warning("TF-IDF matrix unavailable.")
    with st.expander("Cosine Similarity"):
        score = result["similarity_score"]
        st.metric("Cosine similarity", "N/A" if score is None else f"{score:.4f}")

    st.divider()
    st.header("Download Analysis Report")
    st.download_button(
        "📥 Download Resume Analysis Report",
        data=build_report(result),
        file_name="Resume_Analysis_Report.txt",
        mime="text/plain",
        use_container_width=True
    )

st.divider()
st.caption("Developed by Guduru Tharitha | AI Resume Analyzer")
