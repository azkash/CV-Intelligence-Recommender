import fitz  # PyMuPDF
import os

def extract_text_from_pdf(file_path: str) -> str:
    """
    Mengekstrak seluruh teks dari file PDF.
    
    Args:
        file_path (str): Path absolut atau relatif menuju file PDF.
        
    Returns:
        str: Teks mentah yang berhasil diekstrak dari PDF.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File tidak ditemukan: {file_path}")
        
    extracted_text = ""
    
    try:
        # Buka dokumen PDF
        with fitz.open(file_path) as pdf_doc:
            for page_num in range(pdf_doc.page_count):
                page = pdf_doc.load_page(page_num)
                # Ekstrak teks per halaman
                extracted_text += page.get_text("text") + " "
                
        return extracted_text.strip()
    
    except Exception as e:
        print(f"Terjadi kesalahan saat memproses {file_path}: {e}")
        return ""

# Contoh penggunaan (bisa dijalankan di main.py)
# if __name__ == "__main__":
#     cv_text = extract_text_from_pdf("../data/raw/cv_sample.pdf")
#     print(cv_text[:500])