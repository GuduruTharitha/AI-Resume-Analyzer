# AI Resume Analyzer

An NLP-based web application that compares resumes against job descriptions and provides text similarity scores, technical skill matching, and actionable improvement suggestions.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Deployed-success)

## 🌐 Live Demo

[Launch AI Resume Analyzer](https://tharitha-ai-resume-analyzer.streamlit.app)

## 📸 Application Screenshots

### Home Page

![Home Page](screenshots/home.png)

### Resume Analysis Dashboard

![Analysis Dashboard](screenshots/dashboard.png)

### Technical Skills Analysis

![Skills Analysis](screenshots/skills.png)

## 🚀 Features

- PDF resume upload and text extraction
- Text preprocessing and tokenization
- Stop words removal
- Technical skill extraction
- TF-IDF vectorization
- Cosine similarity analysis
- Resume match percentage
- Matched, missing and additional skills detection
- Resume improvement suggestions
- Interactive analysis dashboard
- Downloadable analysis report
- Input validation and error handling

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| Scikit-learn | TF-IDF and cosine similarity |
| PyPDF | PDF text extraction |
| Regular Expressions | Text cleaning and skill extraction |
| Git and GitHub | Version control |
| Streamlit Community Cloud | Deployment |

## 🧠 Project Architecture

```mermaid
flowchart TD
    A[Resume PDF and Job Description] --> B[Text Extraction]
    B --> C[Text Preprocessing]
    C --> D[Tokenization and Stop Words Removal]
    D --> E[TF-IDF Vectorization]
    C --> F[Technical Skill Extraction]
    E --> G[Cosine Similarity]
    F --> H[Skill Matching]
    G --> I[Analysis Dashboard]
    H --> I
    I --> J[Improvement Suggestions]
    I --> K[Downloadable Report]
```

## 📂 Project Structure

```text
AI-Resume-Analyzer/
├── screenshots/
│   ├── home.png
│   ├── dashboard.png
│   └── skills.png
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
```

## 💻 Installation and Usage

Clone the repository:

```bash id="v5cw5n"
git clone https://github.com/GuduruTharitha/AI-Resume-Analyzer.git
cd AI-Resume-Analyzer
```

Install dependencies:

```bash id="f9x43a"
pip install -r requirements.txt
```

Run the application:

```bash id="tpj5fh"
python -m streamlit run app.py
```

Open the application at:

http://localhost:8501

## 🧪 Manual Testing

| Test Case | Status |
|---|---|
| Missing PDF validation | Pass |
| Missing job description validation | Pass |
| Empty or scanned PDF handling | Pass |
| Valid resume analysis | Pass |
| Invalid text handling | Pass |
| Identical text comparison | Pass |
| Report download | Pass |
| Same filename PDF replacement | Pass |

All eight manual test cases passed during the reported testing session.

## ⚠️ Limitations

- Supports PDFs containing extractable text.
- Skill detection depends on a predefined dictionary.
- Text similarity scores do not represent hiring probability.
- Skills mentioned in resumes are not independently verified.
- This application does not use a trained predictive model.

## 🔮 Future Enhancements

- OCR support for scanned resumes
- Semantic similarity using transformer models
- Expanded technical skills database
- PDF report generation
- Multiple resume comparison
- Job recommendations

## 👩‍💻 Developer

**Guduru Tharitha**

B.Tech - Computer Science and Engineering (AI & ML)

KIIT University

[GitHub Profile](https://github.com/GuduruTharitha)

---

Developed as a practical Natural Language Processing portfolio project.