from vectorizer import vectorize_text
from similarity import calculate_similarity

resume = "Python Java Machine Learning SQL"

job_description = "Python Machine Learning Data Analysis"

tfidf_matrix = vectorize_text(
    resume,
    job_description
)

score = calculate_similarity(tfidf_matrix)

print("Resume:", resume)

print("Job Description:", job_description)

print("\nCosine Similarity:", round(score, 4))

print(f"Resume Match Percentage: {score * 100:.2f}%")