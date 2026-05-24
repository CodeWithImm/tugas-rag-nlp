import os
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

def generate_pdf():
    pdf_filename = "rag_exploration_guide.pdf"
    doc = SimpleDocTemplate(pdf_filename, pagesize=letter,
                            rightMargin=72, leftMargin=72,
                            topMargin=72, bottomMargin=72)
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Title'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        spaceAfter=20
    )
    heading_style = ParagraphStyle(
        'DocHeading',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=18,
        spaceBefore=15,
        spaceAfter=10
    )
    body_style = ParagraphStyle(
        'DocBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10.5,
        leading=14,
        spaceAfter=10
    )
    
    story = []
    
    # Page 1
    story.append(Paragraph("Panduan Retrieval-Augmented Generation (RAG)", title_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph("<b>Definisi RAG:</b> Retrieval-Augmented Generation (RAG) adalah teknik yang menggabungkan model pencarian dokumen (retrieval) dengan model bahasa besar (large language model / LLM) untuk menghasilkan jawaban yang lebih akurat, faktual, dan kontekstual. RAG bekerja dengan mencari dokumen atau potongan teks yang relevan dari basis pengetahuan internal terlebih dahulu sebelum mengirimkannya bersama dengan pertanyaan pengguna ke LLM.", body_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph("<b>Manfaat RAG:</b>", heading_style))
    story.append(Paragraph("1. <b>Mengurangi Halusinasi:</b> Karena model bahasa diharuskan menjawab berdasarkan dokumen yang disediakan, kecenderungan untuk mengarang jawaban (halusinasi) berkurang drastis.", body_style))
    story.append(Paragraph("2. <b>Mengatasi Keterbatasan Pengetahuan:</b> LLM memiliki batas waktu pengetahuan (knowledge cutoff). RAG memungkinkan LLM mengakses informasi terbaru tanpa perlu melatih ulang model.", body_style))
    story.append(Paragraph("3. <b>Keamanan Data:</b> Dokumen sensitif perusahaan dapat disimpan dalam database lokal dan hanya dikirim sebagai konteks saat dibutuhkan, menjaga kerahasiaan data.", body_style))
    story.append(Spacer(1, 15))
    story.append(Paragraph("<b>Bagaimana RAG Bekerja:</b>", heading_style))
    story.append(Paragraph("Proses RAG terdiri dari tiga tahap utama. Pertama, <b>Ingestion</b>, di mana dokumen PDF dipecah menjadi potongan-potongan teks kecil yang disebut chunk, kemudian diubah menjadi representasi vektor menggunakan model embedding dan disimpan ke database vektor. Kedua, <b>Retrieval</b>, di mana pertanyaan pengguna diubah menjadi vektor lalu dicari chunk yang paling mirip secara semantik. Ketiga, <b>Generation</b>, di mana LLM memproses pertanyaan bersama dengan chunk terpilih sebagai konteks untuk menyusun jawaban akhir.", body_style))
    
    story.append(PageBreak())
    
    # Page 2
    story.append(Paragraph("Parameter Utama RAG dan Pengaruhnya", title_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph("Untuk mengoptimalkan sistem RAG, terdapat beberapa parameter utama yang perlu disesuaikan (di-tune) sesuai dengan jenis dokumen dan kebutuhan sistem:", body_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph("<b>1. Chunk Size:</b>", heading_style))
    story.append(Paragraph("Menentukan panjang teks (jumlah kata atau token) dalam satu potongan dokumen. Chunk size yang kecil (100-200 kata) meningkatkan presisi pencarian tetapi berisiko kehilangan konteks global. Chunk size sedang (250-400 kata) adalah ukuran ideal karena seimbang. Chunk size besar (500-1000 kata) mempertahankan konteks dengan sangat baik namun dapat memasukkan banyak teks yang tidak relevan (noise) dan meningkatkan latensi.", body_style))
    story.append(Spacer(1, 5))
    story.append(Paragraph("<b>2. Top-K Initial:</b>", heading_style))
    story.append(Paragraph("Menentukan berapa banyak chunk kandidat awal yang diambil dari database vektor berdasarkan kemiripan kosinus (cosine similarity). Nilai kecil (5-10) membuat pencarian sangat cepat namun berisiko melewatkan informasi penting. Nilai besar (30-50) meningkatkan peluang menemukan informasi (recall tinggi) tetapi memakan waktu pemrosesan lebih lama terutama jika menggunakan reranker.", body_style))
    story.append(Spacer(1, 5))
    story.append(Paragraph("<b>3. Final Top-M:</b>", heading_style))
    story.append(Paragraph("Jumlah potongan dokumen terbaik yang dikirim langsung ke LLM setelah proses penyaringan atau reranking. Semakin sedikit (2-3 chunk) membuat jawaban lebih fokus dan hemat token, tetapi berisiko melewatkan jawaban lengkap. Semakin banyak (7-10 chunk) memberikan jawaban yang sangat lengkap namun dapat membuat LLM bingung jika informasinya bertentangan, serta meningkatkan biaya token dan latensi.", body_style))
    story.append(Spacer(1, 5))
    story.append(Paragraph("<b>4. Use Reranker:</b>", heading_style))
    story.append(Paragraph("Reranker menggunakan model Cross-Encoder untuk menilai kembali hubungan antara pertanyaan dan chunk secara lebih mendalam daripada pencarian vektor biasa. Mengaktifkan Reranker (True) meningkatkan relevansi dan akurasi jawaban secara signifikan, tetapi menambah sedikit latensi. Mematikannya (False) mengutamakan kecepatan pencarian.", body_style))
    story.append(Spacer(1, 5))
    story.append(Paragraph("<b>5. Temperature:</b>", heading_style))
    story.append(Paragraph("Mengontrol tingkat keacakan atau kreativitas LLM dalam menyusun jawaban. Untuk RAG, temperatur rendah (0.0-0.2) sangat disarankan agar jawaban tetap patuh pada dokumen referensi. Temperatur tinggi (0.7-1.0) menyebabkan model bersikap kreatif, meningkatkan risiko halusinasi, dan membuat jawaban kurang konsisten.", body_style))
    
    doc.build(story)
    print("PDF sampel sukses dibuat: rag_exploration_guide.pdf")

if __name__ == '__main__':
    generate_pdf()
