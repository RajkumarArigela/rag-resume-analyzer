from langchain_core.embeddings import Embeddings
from sklearn.feature_extraction.text import HashingVectorizer


class HashingEmbeddings(Embeddings):
    """Small local embedding adapter that avoids torch-based model loading."""

    def __init__(self, n_features=384):
        self.vectorizer = HashingVectorizer(
            n_features=n_features,
            alternate_sign=False,
            norm="l2",
        )

    def embed_documents(self, texts):
        vectors = self.vectorizer.transform(texts).astype("float32")
        return vectors.toarray().tolist()

    def embed_query(self, text):
        return self.embed_documents([text])[0]
