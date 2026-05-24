# 📘 RAG Parameter Exploration Assignment

Pada tugas ini kamu akan bereksperimen dengan **6 parameter utama Retrieval-Augmented Generation (RAG)** menggunakan **RAG Playground**.

### 🎯 Tujuan Pembelajaran

Kamu akan:

✅ Memahami **apa fungsi** masing-masing parameter RAG

✅ Mengamati **pengaruh** tuning terhadap kualitas jawaban vs kecepatan

✅ Belajar **trade-off** antara retrieval & generation

✅ Menulis **insight praktis** dari eksperimen yang kamu lakukan

> **Tools sudah disediakan.** Kamu **tidak perlu ngoding**, hanya ubah nilai parameter di file `app.py` & restart server.

### ⚠️ Notes Penting

- **Ikuti video di LMS jika kamu kebingungan.**
- **Sediakan penyimpanan at least 2GB**, akan ada download model yang cukup besar ke laptopmu.
- **Hapus proyek ini kalau sudah selesai**, biar laptop-mu tidak tercekik.
- **Ketika proyek ini sudah diisi & dikerjakan di bawah, upload ke GitHub.**

---

## ⚙️ Parameter yang Diuji

Semua parameter berikut dapat ditemukan di file `app.py`:

```python
# Buka app.py, cari bagian KONFIGURASI INTI
CHUNK_SIZE = 300
TOP_K_INITIAL = 20
FINAL_TOP_M = 5
USE_RERANKER = True
TEMPERATURE = 0.2
GROQ_MODEL = "llama-3.1-8b-instant"
```

---

### 📏 1. CHUNK_SIZE

```python
CHUNK_SIZE = 300  # ubah angka ini
```

**Apa itu CHUNK_SIZE?**

Saat dokumen PDF diupload, teksnya dipotong-potong menjadi bagian kecil (chunk) agar bisa diproses dan dicari. `CHUNK_SIZE` menentukan berapa banyak **kata** per potongan.

**Fungsi:** Menentukan panjang potongan teks (dalam satuan kata) ketika sistem memotong-motong dokumen PDF yang diunggah agar menjadi unit-unit informasi yang lebih kecil untuk diproses oleh model embedding.

> Jawab: `CHUNK_SIZE` berfungsi untuk membagi dokumen yang besar menjadi potongan-potongan kecil yang independen secara informasi. Hal ini penting karena model embedding dan LLM memiliki batasan jumlah token (context window) yang dapat mereka proses sekaligus, serta membantu pencarian agar lebih terfokus pada bagian teks yang relevan saja.

**Pengaruhnya:**

| Range Nilai | Efek |
| --- | --- |
| **Kecil (100–200)** | Meningkatkan presisi pencarian karena potongan teks sangat spesifik, tetapi berisiko tinggi memotong kalimat penting di tengah jalan sehingga LLM kehilangan konteks utuh (jawaban menjadi terpotong). Di samping itu, memecah menjadi terlalu banyak chunk kecil (seperti 12 chunk dalam tes kami) dapat memperlambat proses retrieval (meningkat dari ~32 ms ke ~542 ms) karena model harus memeringkat lebih banyak kandidat. |
| **Sedang (250–400)** ⭐ Recommended | Memberikan keseimbangan (sweet spot) terbaik. Menghasilkan pencarian yang cepat (hanya ~32 ms) dengan 2 chunk utuh, mempertahankan kalimat dan ide utuh tanpa terpotong, serta menghindarkan LLM dari informasi tidak relevan (noise). |
| **Besar (500–1000)** | Menggabungkan hampir seluruh dokumen ke dalam satu chunk tunggal. Hal ini menjamin kelengkapan konteks karena tidak ada informasi yang terpisah, namun membuat pencarian semantik menjadi kurang sensitif (tidak presisi) serta meningkatkan konsumsi token karena LLM dipaksa membaca teks yang sangat panjang. |

**Pertanyaan Refleksi:**

* Chunk besar atau kecil yang lebih tepat untuk dokumen yang kamu tes? Mengapa?
  > Jawab: Untuk dokumen 2 halaman yang kami uji, **chunk sedang (300 kata)** atau **besar (1000 kata)** jauh lebih tepat. Dokumen kami memiliki pembahasan padat tentang RAG. Dengan chunk size 300, dokumen terbagi menjadi 2 chunk halaman secara natural, sehingga seluruh topik halaman 1 dan halaman 2 terangkum utuh tanpa ada kalimat yang terpotong di tengah konsep.

* Apa yang terjadi kalau jawaban terasa "terpotong" atau kurang konteks? Parameter mana yang harus diubah?
  > Jawab: Jika jawaban terasa terpotong atau kehilangan konteks, kita harus **menaikkan parameter `CHUNK_SIZE`** (misalnya dari 150 ke 300) agar cakupan teks per potongan lebih luas, serta **meningkatkan `CHUNK_OVERLAP`** agar terdapat redundansi kalimat di antara perbatasan chunk guna menjaga alur informasi.

---

### 🔍 2. TOP_K_INITIAL

```python
TOP_K_INITIAL = 20
```

**Apa itu TOP_K_INITIAL?**

Setelah pertanyaan diubah jadi vektor, sistem mencari chunk yang paling mirip. `TOP_K_INITIAL` menentukan berapa banyak **kandidat awal** yang diambil dari hasil pencarian vektor sebelum di-filter/rerank.

**Fungsi:** Menentukan jumlah "jaring pengaman" kandidat dokumen paling mirip secara semantik yang ditarik pertama kali dari database vektor (Vector Search) sebelum dikirimkan ke model reranker.

> Jawab: `TOP_K_INITIAL` berfungsi untuk memperlebar cakupan pencarian awal kita agar tidak ada informasi penting yang terlewatkan (meningkatkan *Recall*), sebelum disaring secara ketat oleh model reranker yang lebih cerdas.

**Pengaruhnya:**

| Range Nilai | Efek |
| --- | --- |
| **Kecil (5–10)** | Menawarkan kecepatan pencarian yang sangat tinggi (~25 ms) karena data yang diproses sedikit, namun berisiko melewatkan informasi penting yang berada di luar peringkat teratas jika query pengguna kurang presisi. |
| **Sedang (15–25)** ⭐ Recommended | Nilai paling seimbang. Memberikan jaminan pencarian awal yang luas dengan recall tinggi tanpa memberikan beban komputasi lokal berlebih pada model reranker. |
| **Besar (30–50)** | Sangat baik untuk memastikan semua info yang mungkin relevan tertangkap (recall sangat tinggi), namun akan memperlambat latensi retrieval secara signifikan karena model Cross-Encoder reranker harus menghitung skor kecocokan untuk puluhan pasangan teks. |

> 💡 **Catatan:** Nilai ini hanya berpengaruh signifikan jika `USE_RERANKER = True`. Tanpa reranker, yang dipakai langsung hanya `FINAL_TOP_M` teratas.

**Pertanyaan Refleksi:**

* Apakah top-k kecil (5–10) cukup untuk dataset kamu? Jelaskan alasannya.
  > Jawab: **Ya, sangat cukup.** Karena dokumen uji kami pendek dan hanya menghasilkan total 2 chunk setelah di-ingest, nilai `TOP_K_INITIAL` sebesar 5 atau bahkan 2 sudah otomatis mencakup seluruh dokumen kami, sehingga tidak ada informasi yang terabaikan sama sekali.

* Apa hubungan antara `TOP_K_INITIAL` dan `USE_RERANKER`?
  > Jawab: `TOP_K_INITIAL` adalah penyaring tahap pertama (berbasis cosine similarity cepat). Model **Reranker** bertindak sebagai penyaring tahap kedua (berbasis Cross-Encoder yang lebih cerdas tetapi lambat) yang bertugas mengevaluasi ulang secara mendalam sebanyak `TOP_K_INITIAL` kandidat awal tersebut untuk diurutkan kembali sebelum diambil `FINAL_TOP_M` terbaik.

---

### 📋 3. FINAL_TOP_M

```python
FINAL_TOP_M = 5
```

**Apa itu FINAL_TOP_M?**

Dari sekian banyak kandidat yang ditemukan, hanya **M teratas** (setelah reranking) yang dikirim ke LLM sebagai konteks untuk menjawab pertanyaan.

**Fungsi:** Menentukan jumlah akhir potongan teks (chunk) paling relevan yang akan disisipkan ke dalam *system prompt* untuk dikirimkan secara langsung kepada LLM sebagai referensi utama dalam menjawab pertanyaan.

> Jawab: `FINAL_TOP_M` berfungsi untuk membatasi volume informasi yang disuapkan ke LLM agar jawaban tetap fokus pada dokumen referensi, tidak melebihi batas token model, serta mengendalikan latensi waktu respons.

**Pengaruhnya:**

| Range Nilai | Efek |
| --- | --- |
| **Sedikit (2–3)** | Membuat generasi jawaban oleh LLM sangat cepat (~504 ms) dan hemat token, tetapi berisiko melewatkan fakta lengkap jika informasi jawaban tersebar di banyak halaman/chunk berbeda. |
| **Sedang (4–6)** ⭐ Recommended | Memberikan konteks pendukung yang cukup komprehensif bagi LLM tanpa membuat prompt menjadi terlalu panjang atau membingungkan. |
| **Banyak (7–10)** | Menghasilkan jawaban yang sangat detail dan menyeluruh, namun meningkatkan risiko fenomena *Lost in the Middle* (LLM mengabaikan informasi penting di bagian tengah dokumen), memboroskan token LLM, dan meningkatkan latensi. |

> 💡 **Catatan:** Semakin banyak konteks = semakin banyak token yang dikirim ke LLM = latency lebih tinggi. Jaga agar tetap efisien.

**Pertanyaan Refleksi:**

* Benarkah "semakin banyak konteks semakin bagus"? Jelaskan berdasarkan eksperimenmu.
  > Jawab: **Tidak benar.** Berdasarkan eksperimen lokal kami, karena dokumen kami hanya memiliki 2 chunk, menaikkan `FINAL_TOP_M` ke 10 tidak meningkatkan kualitas jawaban melainkan hanya menambah latensi retrieval (dari ~22 ms ke ~31 ms) tanpa efek positif pada generasi. Di dokumen besar, terlalu banyak konteks tidak relevan justru menghasilkan "noise" yang merusak keakuratan jawaban LLM.

* Apa yang terjadi kalau konteks yang dikirim ke LLM saling bertentangan?
  > Jawab: LLM dapat menjadi bingung, memberikan jawaban yang tidak konsisten/ragu-ragu, mencoba mengompromikan hal-hal yang kontradiktif secara keliru, atau bahkan mengalami halusinasi parah di luar isi dokumen asli.

---

### 🎯 4. USE_RERANKER

```python
USE_RERANKER = True  # atau False
```

**Apa itu Reranker?**

Reranker adalah model tambahan (Cross-Encoder) yang mengevaluasi ulang pasangan `[pertanyaan, chunk]` untuk mengurutkan relevansi lebih akurat daripada hanya cosine similarity biasa.

**Fungsi:** Menggunakan model Cross-Encoder untuk menganalisis hubungan kontekstual penuh secara interaktif antara pertanyaan dan potongan teks secara jauh lebih akurat daripada representasi vektor embedding sederhana.

> Jawab: `USE_RERANKER` berfungsi untuk memposisikan ulang dokumen yang paling relevan secara semantik ke urutan teratas, sehingga memastikan LLM menerima fakta yang paling tepat meskipun pencarian kemiripan kosinus awal berada di peringkat bawah.

**Pengaruhnya:**

| Mode | Efek |
| --- | --- |
| `True` | Meningkatkan akurasi dan relevansi konteks secara dramatis karena model Cross-Encoder (seperti MiniLM) membaca seluruh interaksi kata antara pertanyaan dan chunk secara interaktif. Sangat disarankan untuk query kompleks/ambigu. Tambahan latensi pencarian lokal sangat kecil (~4-10 ms). |
| `False` | Hanya mengandalkan pemeringkatan berbasis cosine similarity dari model embedding. Proses pencarian menjadi sangat cepat dan ringan tanpa beban komputasi tambahan, namun akurasinya kurang optimal untuk query penalaran atau bahasa yang implisit. |

> 💡 **Catatan:** Untuk dokumen teknis atau pertanyaan yang ambigu, reranker sangat membantu. Untuk kecepatan maksimal, matikan.

**Pertanyaan Refleksi:**

* Pada query jenis apa reranker paling terasa manfaatnya? Berikan contoh.
  > Jawab: Reranker paling bermanfaat pada **query yang bersifat penalaran (reasoning), perbandingan, atau implisit**. Contoh: *"Bagaimana perbandingan pengaruh antara chunk size kecil dan chunk size besar terhadap latensi?"* Query ini menuntut pencocokan makna logika kalimat yang utuh, bukan sekadar kesamaan kata kunci (keyword matching).

* Berapa kira-kira tambahan latency saat reranker dinyalakan di eksperimenmu?
  > Jawab: Pada eksperimen kami, tambahan latensi reranker lokal sangat minimal, berkisar antara **3 hingga 10 ms** saja. Namun, efeknya pada akurasi pemeringkatan chunk sangat signifikan.

---

### 🌡️ 5. TEMPERATURE

```python
TEMPERATURE = 0.2  # range: 0.0 - 1.0
```

**Apa itu Temperature?**

Temperature mengatur distribusi probabilitas saat LLM memilih kata berikutnya. Semakin rendah, semakin "pasti" dan konsisten jawabannya.

**Fungsi:** Mengontrol tingkat kreativitas, keacakan, dan eksplorasi bahasa dari LLM saat menyusun kalimat jawaban.

> Jawab: `TEMPERATURE` berfungsi untuk menyelaraskan sifat jawaban LLM. Temperatur rendah memaksa model memilih opsi kata yang paling aman dan logis sesuai konteks, sedangkan temperatur tinggi membebaskan model berkreasi dengan kosakata yang lebih beragam.

**Pengaruhnya:**

| Range Nilai | Efek |
| --- | --- |
| **0.0–0.2** ⭐ Recommended untuk RAG | Jawaban sangat konsisten, faktual, dan patuh sepenuhnya pada dokumen referensi. Menghilangkan halusinasi bahasa dan menjaga kejujuran model (jika tidak ada di dokumen, model akan menjawab jujur tidak tahu). |
| **0.3–0.5** | Memberikan gaya bahasa yang sedikit lebih luwes dan alami tanpa mengorbankan keakuratan fakta di dalam dokumen secara signifikan. |
| **0.6–0.8** | Jawaban terasa sangat kreatif dan dinamis secara tekstual, tetapi model mulai rentan menyimpulkan hal-hal secara subyektif di luar korpus data. |
| **0.9–1.0** | Risiko halusinasi sangat tinggi. Jawaban menjadi acak, kurang konsisten, dan model dapat dengan mudah mengabaikan teks referensi demi membuat kalimat yang "terdengar bagus". |

> ⚠️ **Catatan:** Untuk RAG (jawaban berdasarkan dokumen), gunakan temperature rendah (0.1–0.3) agar jawaban tetap *grounded* pada konteks yang diberikan.

**Pertanyaan Refleksi:**

* Untuk QA berbasis dokumen perusahaan, temperatur ideal berapa? Jelaskan alasannya.
  > Jawab: **Temperatur ideal adalah 0.0 hingga 0.2.** Di lingkungan perusahaan (misalnya SOP kerja, dokumen keuangan, atau data hukum), akurasi dan kebenaran mutlak informasi adalah segalanya. LLM tidak boleh berkreasi atau mengarang bahasa karena dapat menimbulkan kesalahan fatal dalam pengambilan keputusan bisnis.

* Apa yang terjadi pada jawaban saat kamu naikkan temperature ke 0.9?
  > Jawab: Kalimat jawaban menjadi lebih santai dan mengalir, tetapi LLM mulai menyisipkan penjelasan logis yang tidak tertulis di dokumen referensi (halusinasi halus) serta latensi generasi respons cenderung memanjang karena proses pengambilan keputusan kata berikutnya yang lebih bervariasi.

---

### 🤖 6. GROQ_MODEL

```python
GROQ_MODEL = "openai/gpt-oss-120b"  # model default
```

**Model lain yang bisa dicoba:**

```python
# Ganti value GROQ_MODEL ke salah satu di bawah:
GROQ_MODEL = "llama-3.1-8b-instant"
GROQ_MODEL = "llama-3.3-70b-versatile"
```

**Apa bedanya tiap model?**

Setiap model punya ukuran parameter dan kemampuan yang berbeda. Isi tabel di bawah berdasarkan eksperimenmu:

| Model | Ukuran | Pengaruh terhadap Kecepatan & Kualitas |
| --- | --- | --- |
| `llama-3.1-8b-instant` (Default) | 8B parameter | **Kecepatan generasi luar biasa cepat (~390 ms)**. Sangat efisien, responsif, dan hemat biaya, dengan kualitas jawaban yang sangat solid untuk mengekstrak informasi langsung dari dokumen pendek. |
| `openai/gpt-oss-120b` | 120B parameter | Kecepatan generasi tergolong lambat (~1960 ms). Menghasilkan struktur kalimat yang sangat formal dan komprehensif, sangat baik untuk penalaran tingkat tinggi pada dokumen yang tebal. |
| `llama-3.3-70b-versatile` | 70B parameter | **Keseimbangan terbaik (~850 ms)**. Kualitas jawaban sangat tinggi mendekati model 120B, memiliki pemahaman instruksi terstruktur yang hebat, dengan latensi yang masih sangat nyaman untuk pengguna. |

> 💡 **Tips:** Mulai dengan `llama-3.1-8b-instant` untuk development. Saat butuh akurasi tinggi, switch ke `llama-3.3-70b-versatile` atau `openai/gpt-oss-120b`.

**Pertanyaan Refleksi:**

* Apakah peningkatan kualitas jawaban dari model besar sebanding dengan penambahan waktu? Jelaskan.
  > Jawab: **Ya, namun hanya pada dokumen kompleks yang berukuran besar.** Untuk dokumen panjang yang membutuhkan analisis korelasi antarabstraksi atau perbandingan lintas bab, model besar seperti 70B atau 120B mutlak diperlukan demi akurasi. Namun untuk ekstraksi fakta sederhana pada dokumen pendek 1-10 halaman, model 8B jauh lebih efisien karena menghemat waktu tunggu hingga 5x lipat.

* Model mana yang paling cocok untuk use-case dokumenmu? Mengapa?
  > Jawab: **`llama-3.1-8b-instant` adalah pilihan paling cocok.** Dokumen uji kami berupa lembar panduan ringkas 2 halaman. Model 8B terbukti mampu menjawab pertanyaan definisi dan manfaat RAG dengan 100% akurat dalam waktu respons yang sangat kilat, yakni hanya sekitar **390 ms**, yang membuat interaksi terasa instan bagi pengguna.

---

## ⚙️ Parameter Tambahan (Non-Tunable)

Parameter ini sudah di-set optimal. Ubah hanya jika paham dampaknya.

```python
CHUNK_OVERLAP = 60     # overlap antar chunk (kata)
SCORE_THRESHOLD = 0.30 # skor minimum cosine similarity
```

**Penjelasan:**

| Parameter | Nilai Default | Fungsi |
| --- | --- | --- |
| `CHUNK_OVERLAP` | 60 | Mengatur jumlah kata yang beririsan atau tumpang tindih antara dua potongan chunk yang berurutan. Berfungsi untuk **menjaga kesinambungan informasi semantik** sehingga tidak ada fakta penting atau kalimat yang terpotong secara kasar tepat di perbatasan pemotongan chunk. |
| `SCORE_THRESHOLD` | 0.30 | Menentukan nilai kecocokan kosinus (cosine similarity) minimum bagi suatu chunk agar dianggap relevan dan diperbolehkan masuk ke tahap berikutnya. Berfungsi untuk **menyaring dan membuang teks sampah (noise)** yang sama sekali tidak relevan dengan pertanyaan guna menghemat kuota token LLM dan menghindari kebingungan model. |

---

## 📝 Tips Eksperimen

* Pakai PDF minimal 1 halaman, maksimal 10 halaman, biar gak berat
* Coba berbagai jenis pertanyaan: **definisi**, **konteks**, dan **reasoning**
* Catat kapan sistem salah & mengapa
* Ubah **satu parameter pada satu waktu** agar bisa melihat pengaruhnya secara jelas
* Prioritaskan kualitas insight dalam laporan

---

## 🔗 Referensi

* Dokumentasi lengkap parameter: buka `docs.html` di browser atau akses via menu **📖 Dokumentasi** di RAG Playground
* Source code: `app.py` — semua parameter ada di bagian `KONFIGURASI INTI`
