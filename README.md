# 📄 AI Resume Analyzer

An NLP-based web application that analyzes resumes
against job descriptions and provides text similarity,
technical skill matching, and improvement suggestions.

## 🌐 Live Demo

[Launch AI Resume Analyzer](https://tharitha-ai-resume-analyzer.streamlit.app)

## 🚀 Features

- PDF resume upload and text extraction
- Text preprocessing and tokenization
- Stop words removal
- Technical skill extraction
- TF-IDF vectorization
- Cosine similarity analysis
- Resume and job description comparison
- Matched, missing and additional skills detection
- Skill match percentage
- Personalized improvement suggestions
- Interactive analysis dashboard
- Downloadable resume analysis report

## 🛠️ Technologies Used

- Python
- Streamlit
- Scikit-learn
- PyPDF
- Natural Language Processing (NLP)
- Regular Expressions
- TF-IDF
- Cosine Similarity

## ⚙️ Project Workflow

1. Upload a resume in PDF format.
2. Enter the job description.
3. Extract text from the resume.
4. Clean and preprocess the text.
5. Perform tokenization and stop words removal.
6. Extract technical skills.
7. Generate TF-IDF vectors.
8. Calculate cosine similarity.
9. Identify matched and missing skills.
10. Generate the analysis report.

## 📂 Project Structure

    AI_Resume_Analyzer/
    ├── app.py
    ├── vectorizer.py
    ├── similarity.py
    ├── skill_matcher.py
    ├── tfidf_test.py
    ├── similarity_test.py
    ├── skill_matcher_test.py
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## 💻 Installation and Usage

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

Open the local application in your browser:

http://localhost:8501

## 📊 Analysis Results

The application provides:

- Text similarity percentage
- Technical skill match percentage
- Matched skills
- Missing skills
- Additional skills
- Resume improvement suggestions

## ⚠️ Limitations

- Supports PDFs containing extractable text.
- Skill extraction depends on a predefined dictionary.
- Similarity scores do not represent hiring probability.
- Skills mentioned in a resume are not independently verified.

## 🔮 Future Enhancements

- OCR support for scanned resumes
- Semantic similarity using transformer models
- Expanded technical skills database
- PDF report generation
- Multiple resume comparison

## 👩‍💻 Developer

**Guduru Tharitha**

B.Tech - Computer Science and Engineering (AI & ML)

KIIT University

---

Developed as a practical NLP and machine learning portfolio project.