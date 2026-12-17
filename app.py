import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from vectorizer import vectorize_text
from similarity import calculate_similarity
from skill_matcher import analyze_skills
import re

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)


# Technical skills dictionary
SKILLS = [
    "python", "java", "c", "c++", "c#",
    "sql", "html", "css", "javascript",
    "react", "angular", "node.js",
    "git", "github", "mysql", "mongodb",
    "machine learning", "deep learning",
    "artificial intelligence", "ai", "ml",
    "data science", "data structures",
    "algorithms", "nlp", "tensorflow",
    "pytorch", "numpy", "pandas",
    "scikit-learn", "streamlit",
    "flask", "django", "docker",
    "kubernetes", "aws", "azure",
    "linux", "rest api", "dbms",
    "computer networks", "operating systems"
]


# PDF text extraction
def extract_text_from_pdf(pdf_file):

    reader = PdfReader(pdf_file)
    text = ""

    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"

    return text, len(reader.pages)


# Text preprocessing
def clean_text(text):

    text = text.lower()

    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b",
        " ",
        text
    )

    text = re.sub(
        r"(?<!\w)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\w)",
        " ",
        text
    )

    text = re.sub(
        r"\bjava\s+script\b",
        "javascript",
        text
    )

    text = re.sub(r"\bnode\.js\b", "nodejs", text)

    text = re.sub(
        r"\bscikit-learn\b",
        "scikit learn",
        text
    )

    text = re.sub(
        r"[^a-z0-9+#\s]",
        " ",
        text
    )

    text = re.sub(r"\s+", " ", text).strip()

    return text


# Tokenization
def tokenize(text):

    return text.split()


# Stop words removal
def remove_stop_words(tokens):

    return [
        word for word in tokens
        if word not in ENGLISH_STOP_WORDS
    ]


# Technical skill extraction
def extract_skills(text):

    found_skills = []

    for skill in SKILLS:

        normalized_skill = clean_text(skill)

        pattern = (
            r"(?<![a-z0-9+#])"
            + re.escape(normalized_skill)
            + r"(?![a-z0-9+#])"
        )

        if re.search(pattern, text):
            found_skills.append(skill)

    # Combine common skill aliases
    aliases = {
        "ai": "artificial intelligence",
        "ml": "machine learning"
    }

    found_skills = [
        aliases.get(skill, skill)
        for skill in found_skills
    ]

    return sorted(set(found_skills))


# Resume improvement suggestions
def generate_suggestions(missing_skills):

    suggestions = []

    if missing_skills:

        for skill in missing_skills:

            suggestions.append(
                f"Consider learning or highlighting {skill} "
                "if relevant to your experience."
            )

    else:

        suggestions.append(
            "No missing skills identified among "
            "the detected job skills."
        )

    suggestions.append(
        "Highlight projects relevant to the job description."
    )

    suggestions.append(
        "Use clear action verbs and measurable achievements."
    )

    suggestions.append(
        "Include only skills that you genuinely possess."
    )

    suggestions.append(
        "Keep your resume clear, concise and well structured."
    )

    return suggestions


# Sidebar
with st.sidebar:

    st.header("📌 About Project")

    st.write(
        "AI Resume Analyzer compares a resume "
        "with a job description using NLP techniques."
    )

    st.subheader("Technologies Used")

    st.write("""
    - Python
    - Streamlit
    - Scikit-learn
    - Natural Language Processing
    - TF-IDF
    - Cosine Similarity
    - PyPDF
    """)

    st.divider()

    st.caption("Developed by Guduru Tharitha")


# Website heading
st.title("📄 AI Resume Analyzer")

st.markdown(
    "Upload your resume, enter a job description "
    "and discover how closely they match."
)

st.divider()


# Input section
input_col1, input_col2 = st.columns(2)

with input_col1:

    uploaded_file = st.file_uploader(
        "Upload your Resume",
        type=["pdf"]
    )

with input_col2:

    job_description = st.text_area(
        "Enter Job Description",
        placeholder="Paste the job description here...",
        height=200
    )


# Analyze button
if st.button(
    "🔍 Analyze Resume",
    type="primary",
    use_container_width=True
):

    # Clear previous results
    st.session_state.pop("analysis", None)

    if uploaded_file is None:

        st.warning("Please upload your resume.")

    elif not job_description.strip():

        st.warning("Please enter the job description.")

    else:

        try:

            with st.spinner("Analyzing your resume..."):

                resume_text, page_count = extract_text_from_pdf(
                    uploaded_file
                )

                if not resume_text.strip():

                    st.warning(
                        "No readable text found in the PDF."
                    )

                else:

                    # Preprocessing
                    cleaned_resume = clean_text(resume_text)

                    cleaned_job = clean_text(job_description)

                    # Tokenization
                    resume_tokens = tokenize(cleaned_resume)

                    job_tokens = tokenize(cleaned_job)

                    # Stop words removal
                    filtered_resume = remove_stop_words(
                        resume_tokens
                    )

                    filtered_job = remove_stop_words(
                        job_tokens
                    )

                    # Skill extraction
                    resume_skills = extract_skills(
                        cleaned_resume
                    )

                    job_skills = extract_skills(
                        cleaned_job
                    )

                    # Skill matching
                    skill_result = analyze_skills(
                        resume_skills,
                        job_skills
                    )

                    matched_skills = skill_result[
                        "matched_skills"
                    ]

                    missing_skills = skill_result[
                        "missing_skills"
                    ]

                    additional_skills = skill_result[
                        "additional_skills"
                    ]

                    skill_percentage = skill_result[
                        "skill_percentage"
                    ]

                    # TF-IDF Vectorization
                    resume_document = " ".join(
                        filtered_resume
                    )

                    job_document = " ".join(
                        filtered_job
                    )

                    tfidf_matrix = None
                    similarity_score = None
                    match_percentage = None

                    if resume_document and job_document:

                        try:

                            tfidf_matrix = vectorize_text(
                                resume_document,
                                job_document
                            )

                            if (
                                tfidf_matrix[0:1].nnz > 0
                                and tfidf_matrix[1:2].nnz > 0
                            ):

                                similarity_score = (
                                    calculate_similarity(
                                        tfidf_matrix
                                    )
                                )

                                similarity_score = max(
                                    0.0,
                                    min(1.0, similarity_score)
                                )

                                match_percentage = (
                                    similarity_score * 100
                                )

                        except ValueError:

                            tfidf_matrix = None

                    # Improvement suggestions
                    suggestions = generate_suggestions(
                        missing_skills
                    )

                    if not job_skills:

                        suggestions[0] = (
                            "No known technical skills were "
                            "detected in the job description. "
                            "Review its requirements manually."
                        )

                    # Save analysis results
                    st.session_state["analysis"] = {
                        "file_name": uploaded_file.name,
                        "job_description": job_description,
                        "page_count": page_count,
                        "resume_text": resume_text,
                        "cleaned_resume": cleaned_resume,
                        "cleaned_job": cleaned_job,
                        "resume_tokens": resume_tokens,
                        "job_tokens": job_tokens,
                        "filtered_resume": filtered_resume,
                        "filtered_job": filtered_job,
                        "resume_skills": resume_skills,
                        "job_skills": job_skills,
                        "matched_skills": matched_skills,
                        "missing_skills": missing_skills,
                        "additional_skills": additional_skills,
                        "skill_percentage": skill_percentage,
                        "similarity_score": similarity_score,
                        "match_percentage": match_percentage,
                        "tfidf_matrix": tfidf_matrix,
                        "suggestions": suggestions
                    }

        except Exception as error:

            st.error(
                "Unable to process the resume. "
                "Please upload a valid, unlocked PDF."
            )

            st.error(str(error))


# Display analysis dashboard
if "analysis" in st.session_state:

    result = st.session_state["analysis"]

    # Hide outdated results when inputs change
    if (
        uploaded_file is None
        or uploaded_file.name != result["file_name"]
        or job_description != result["job_description"]
    ):

        st.session_state.pop("analysis", None)

        st.info(
            "Inputs changed. Click Analyze Resume again."
        )

    else:

        st.success("Resume analysis completed successfully!")

        st.divider()

        st.header("📊 Resume Analysis Dashboard")

        # Main score cards
        col1, col2, col3 = st.columns(3)

        match_percentage = result["match_percentage"]

        skill_percentage = result["skill_percentage"]

        if match_percentage is not None:

            col1.metric(
                "Text Similarity",
                f"{match_percentage:.2f}%"
            )

        else:

            col1.metric(
                "Text Similarity",
                "N/A"
            )

        if skill_percentage is not None:

            col2.metric(
                "Skill Match",
                f"{skill_percentage:.2f}%"
            )

        else:

            col2.metric(
                "Skill Match",
                "N/A"
            )

        col3.metric(
            "Resume Pages",
            result["page_count"]
        )

        # Progress bars
        st.subheader("📈 Match Overview")

        if match_percentage is not None:

            st.write(
                f"Text Similarity: {match_percentage:.2f}%"
            )

            st.progress(match_percentage / 100)

        else:

            st.warning(
                "Insufficient valid text for similarity analysis."
            )

        if skill_percentage is not None:

            st.write(
                f"Skill Match: {skill_percentage:.2f}%"
            )

            st.progress(skill_percentage / 100)

        else:

            st.warning(
                "No known technical skills detected "
                "in the job description."
            )

        st.caption(
            "These scores measure text similarity and "
            "detected skill overlap, not hiring probability."
        )

        st.divider()

        # Skills analysis
        st.header("🛠️ Technical Skills Analysis")

        skill_col1, skill_col2, skill_col3 = st.columns(3)

        with skill_col1:

            st.subheader("✅ Matched Skills")

            st.metric(
                "Total Matched",
                len(result["matched_skills"])
            )

            if result["matched_skills"]:

                for skill in result["matched_skills"]:

                    st.success(skill)

            else:

                st.info("No matched skills detected.")

        with skill_col2:

            st.subheader("❌ Missing Skills")

            st.metric(
                "Total Missing",
                len(result["missing_skills"])
            )

            if result["missing_skills"]:

                for skill in result["missing_skills"]:

                    st.error(skill)

            else:

                st.info("No missing skills identified.")

        with skill_col3:

            st.subheader("➕ Additional Skills")

            st.metric(
                "Total Additional",
                len(result["additional_skills"])
            )

            if result["additional_skills"]:

                for skill in result["additional_skills"]:

                    st.info(skill)

            else:

                st.info("No additional skills detected.")

        st.caption(
            "Missing skills are skills not detected in the "
            "resume text. This does not prove you lack them."
        )

        st.divider()

        # Suggestions
        st.header("💡 Resume Improvement Suggestions")

        for index, suggestion in enumerate(
            result["suggestions"],
            start=1
        ):

            st.write(f"{index}. {suggestion}")

        st.divider()

        # Resume information
        st.header("📋 Resume Information")

        info_col1, info_col2, info_col3 = st.columns(3)

        info_col1.metric(
            "Original Words",
            len(result["resume_text"].split())
        )

        info_col2.metric(
            "Cleaned Words",
            len(result["resume_tokens"])
        )

        info_col3.metric(
            "After Stop Words Removal",
            len(result["filtered_resume"])
        )

        st.info(
            "File Name: " + result["file_name"]
        )

        # Detailed NLP analysis
        st.header("🧠 Detailed NLP Analysis")

        with st.expander("Original Resume Text"):

            st.text_area(
                "Original Content",
                value=result["resume_text"],
                height=250,
                disabled=True
            )

        with st.expander("Preprocessed Text"):

            st.text_area(
                "Cleaned Resume",
                value=result["cleaned_resume"],
                height=250,
                disabled=True
            )

            st.text_area(
                "Cleaned Job Description",
                value=result["cleaned_job"],
                height=150,
                disabled=True
            )

        with st.expander("Tokenization Results"):

            st.write("Resume Tokens:")

            st.write(result["resume_tokens"])

            st.write("Job Description Tokens:")

            st.write(result["job_tokens"])

        with st.expander("Stop Words Removal"):

            st.write("Filtered Resume Tokens:")

            st.write(result["filtered_resume"])

            st.write("Filtered Job Tokens:")

            st.write(result["filtered_job"])

        with st.expander("Detected Technical Skills"):

            st.write("Resume Skills:")

            st.write(result["resume_skills"])

            st.write("Job Description Skills:")

            st.write(result["job_skills"])

        with st.expander("TF-IDF Vectorization"):

            matrix = result["tfidf_matrix"]

            if matrix is not None:

                matrix_col1, matrix_col2 = st.columns(2)

                matrix_col1.metric(
                    "Total Documents",
                    matrix.shape[0]
                )

                matrix_col2.metric(
                    "Unique Features",
                    matrix.shape[1]
                )

                st.write(matrix.toarray())

            else:

                st.warning("TF-IDF matrix unavailable.")

        with st.expander("Cosine Similarity"):

            score = result["similarity_score"]

            if score is not None:

                st.metric(
                    "Cosine Similarity",
                    f"{score:.4f}"
                )

            else:

                st.warning("Similarity score unavailable.")

        st.divider()

        # Downloadable analysis report
        st.header("📥 Download Analysis Report")

        text_score = (
            f"{match_percentage:.2f}%"
            if match_percentage is not None
            else "N/A"
        )

        skill_score = (
            f"{skill_percentage:.2f}%"
            if skill_percentage is not None
            else "N/A"
        )

        report = f"""
AI RESUME ANALYZER
========================================

RESUME ANALYSIS REPORT

File Name: {result["file_name"]}
Total Pages: {result["page_count"]}

TEXT SIMILARITY: {text_score}
SKILL MATCH: {skill_score}

MATCHED SKILLS
----------------------------------------
{", ".join(result["matched_skills"]) or "None detected"}

MISSING SKILLS
----------------------------------------
{", ".join(result["missing_skills"]) or "None identified"}

ADDITIONAL SKILLS
----------------------------------------
{", ".join(result["additional_skills"]) or "None detected"}

IMPROVEMENT SUGGESTIONS
----------------------------------------
"""

        for index, suggestion in enumerate(
            result["suggestions"],
            start=1
        ):

            report += f"{index}. {suggestion}\n"

        report += """
========================================
Scores measure text similarity and detected
skill overlap, not hiring probability.

Developed by Guduru Tharitha
"""

        st.download_button(
            label="📥 Download Resume Analysis Report",
            data=report,
            file_name="Resume_Analysis_Report.txt",
            mime="text/plain",
            use_container_width=True
        )


st.divider()

st.caption(
    "Developed by Guduru Tharitha | AI Resume Analyzer"
)