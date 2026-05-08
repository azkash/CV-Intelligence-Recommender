from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, util
import numpy as np

# ==========================================
# OPSI 1: Pendekatan Ringan (TF-IDF + Cosine Similarity)
# ==========================================
def calculate_similarity_tfidf(cv_text: str, job_descriptions: list) -> list:
    """
    Menghitung skor kecocokan menggunakan TF-IDF.
    Cocok untuk pencocokan berbasis kata kunci secara langsung.
    """
    # Gabungkan CV dengan list job description untuk membentuk corpus
    corpus = [cv_text] + job_descriptions
    
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(corpus)
    
    # Hitung cosine similarity antara dokumen pertama (CV) dengan sisa dokumen (Jobs)
    cosine_sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    
    return cosine_sim.tolist()

# ==========================================
# OPSI 2: Pendekatan Modern (Sentence-Transformers / SBERT)
# ==========================================
# Load model secara global agar tidak diload berulang kali saat fungsi dipanggil
# Model 'all-MiniLM-L6-v2' adalah standar industri yang cepat dan akurat untuk bahasa Inggris
sbert_model = SentenceTransformer('all-MiniLM-L6-v2')

def calculate_similarity_sbert(cv_text: str, job_descriptions: list) -> list:
    """
    Menghitung skor kecocokan semantik menggunakan Sentence-Transformers.
    Mampu memahami konteks meskipun kata yang digunakan berbeda.
    """
    # Encode teks menjadi vektor embedding
    cv_embedding = sbert_model.encode(cv_text, convert_to_tensor=True)
    job_embeddings = sbert_model.encode(job_descriptions, convert_to_tensor=True)
    
    # Hitung cosine similarity (output dalam bentuk tensor)
    cosine_scores = util.cos_sim(cv_embedding, job_embeddings)[0]
    
    # Ubah tensor menjadi list python biasa
    return cosine_scores.tolist()