from sklearn.metrics.pairwise import cosine_similarity


def calculate_similarity(tfidf_matrix):

    similarity = cosine_similarity(
        tfidf_matrix[0:1],
        tfidf_matrix[1:2]
    )[0][0]

    return float(similarity)