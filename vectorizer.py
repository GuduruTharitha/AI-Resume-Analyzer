from sklearn.feature_extraction.text import TfidfVectorizer


def vectorize_text(resume_text, job_description):

    documents = [resume_text, job_description]

    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform(documents)

    return tfidf_matrix