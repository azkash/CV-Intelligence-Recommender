import json
import os
from src.extraction import extract_text_from_pdf
from src.similarity import calculate_similarity_tfidf, calculate_similarity_sbert

def load_jobs(filepath):
    with open(filepath, 'r', encoding='utf-8') as file:
        return json.load(file)

def main():
    print("=== Memulai Pipeline CV-IR ===")
    
    # 1. Setup Path
    cv_path = "data/raw/azka_cv.pdf"
    jobs_path = "data/raw/jobs_dummy.json"

    # Validasi file
    if not os.path.exists(cv_path):
        print(f"[Error] File CV tidak ditemukan di: {cv_path}")
        return
    if not os.path.exists(jobs_path):
        print(f"[Error] File JSON Job tidak ditemukan di: {jobs_path}")
        return

    # 2. Ekstrak Teks dari PDF
    print("\n[1/3] Mengekstrak teks dari CV...")
    cv_text = extract_text_from_pdf(cv_path)
    if not cv_text:
        print("[Error] Teks CV kosong atau gagal diekstrak.")
        return
    print(f"      Berhasil mengekstrak {len(cv_text)} karakter.")

    # 3. Load Data Lowongan Kerja
    print("[2/3] Memuat data lowongan kerja dummy...")
    jobs_data = load_jobs(jobs_path)
    job_descriptions = [job['description'] for job in jobs_data]
    job_titles = [job['title'] for job in jobs_data]

    # 4. Hitung Similarity (Pilih salah satu)
    print("[3/3] Menghitung skor kecocokan (Semantic Similarity)...")
    
    # Kita gunakan SBERT (Pendekatan Modern) untuk uji coba ini
    # Jika ingin mencoba TF-IDF, ganti dengan calculate_similarity_tfidf
    scores = calculate_similarity_sbert(cv_text, job_descriptions)

    # 5. Tampilkan Hasil (Ranking)
    print("\n=== Hasil Rekomendasi ===")
    # Gabungkan judul pekerjaan dengan skornya, lalu urutkan dari yang tertinggi
    results = list(zip(job_titles, scores))
    results.sort(key=lambda x: x[1], reverse=True)

    for i, (title, score) in enumerate(results, 1):
        # Konversi skor ke persentase
        match_percentage = round(score * 100, 2)
        print(f"{i}. {title} - Tingkat Kecocokan: {match_percentage}%")

if __name__ == "__main__":
    main()