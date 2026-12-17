from vectorizer import vectorize_text

resume = "Python Java Machine Learning SQL"

job_description = "Python Machine Learning Data Analysis"

matrix = vectorize_text(resume, job_description)

print("TF-IDF Matrix:")
print(matrix.toarray())

print("\nMatrix Shape:")
print(matrix.shape)