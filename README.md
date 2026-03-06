# 📊 Analisis Sentimen Naive Bayes dengan Negation Handler

Aplikasi Machine Learning untuk Analisis Sentimen Bahasa Indonesia menggunakan algoritma **Naive Bayes**, **TF-IDF**, dan **Negation Handler** yang canggih.

## ✨ Fitur Utama

### 1. Preprocessing Teks
- Pembersihan URL, mention, hashtag, emoji
- Normalisasi slang (menggunakan indoNLP)
- Stemming Bahasa Indonesia (menggunakan Sastrawi)
- Penghapusan stopword dengan mempertahankan kata sentimen

### 2. Pembobotan TF-IDF
- Analisis TF, DF, IDF untuk setiap kata
- Visualisasi hasil per dokumen
- Parameter yang dioptimasi untuk bahasa Indonesia

### 3. Klasifikasi Naive Bayes
- Pembagian data training/testing (80/20, 70/30, 60/40)
- Stratified split untuk distribusi label yang seimbang
- Evaluasi lengkap dengan classification report dan confusion matrix

### 4. 🔄 Negation Handler (BARU!)
Modul lanjutan untuk meningkatkan akurasi dengan:
- **Multi-pattern Detection**: Mendeteksi berbagai pola negasi bahasa Indonesia
- **Context-aware Analysis**: Memahami konteks kalimat (pembela vs penuduh)
- **Sentiment Flipping**: Membalik sentimen secara otomatis jika diperlukan
- **Neutral Detection**: Mendeteksi kalimat netral berdasarkan indikator khusus
- **Double Negation Handling**: Menangani negasi ganda dengan tepat

## 📁 Struktur File

```
sentiment_analysis/
├── app.py                      # Aplikasi Streamlit utama
├── preprocessing.py            # Modul preprocessing teks
├── negation_handler.py         # Modul negation handler
├── requirements.txt            # Dependencies
├── README.md                   # Dokumentasi
├── templates/
│   ├── __init__.py
│   └── html_templates.py       # Template HTML untuk UI
└── static/
    └── css/
        └── styles.css          # Stylesheet
```

## 🚀 Cara Menjalankan

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Jalankan Aplikasi
```bash
streamlit run app.py
```

### 3. Akses di Browser
Buka `http://localhost:8501`

## 📝 Cara Penggunaan

### Tab 1: Upload File
1. Upload file CSV atau XLSX
2. Pilih kolom teks sentimen
3. Pilih kolom label sentimen

### Tab 2: Pembobotan TF-IDF
1. Pilih dokumen untuk dianalisis
2. Lihat hasil TF-IDF setiap kata

### Tab 3: Klasifikasi Naive Bayes
1. Pilih rasio pembagian data
2. Klik "Proses Data"
3. Lihat hasil prediksi dan statistik

### Tab 4: Evaluasi Model
- Lihat Classification Report
- Lihat Confusion Matrix
- Analisis performa model

### Tab 5: Analisis Teks Baru
1. Aktifkan/nonaktifkan Negation Handler
2. Masukkan teks untuk dianalisis
3. Lihat hasil prediksi dengan penjelasan

## 🔄 Contoh Negation Handler

| Teks | Tanpa Negation Handler | Dengan Negation Handler |
|------|------------------------|-------------------------|
| "Produk ini bagus" | Positif ✓ | Positif ✓ |
| "Produk ini tidak bagus" | Positif ✗ | Negatif ✓ |
| "Ijazahnya palsu" | Negatif ✓ | Negatif ✓ |
| "Ijazahnya tidak palsu" | Negatif ✗ | Positif ✓ |
| "Isu ijazah palsu hanya hoax" | Negatif ✗ | Positif ✓ |

## 📦 Dependencies

- **streamlit**: Framework web app
- **pandas**: Manipulasi data
- **numpy**: Komputasi numerik
- **scikit-learn**: Machine learning
- **plotly**: Visualisasi interaktif
- **wordcloud**: Visualisasi word cloud
- **Sastrawi**: Stemming bahasa Indonesia
- **indoNLP**: Normalisasi slang (opsional)

## 👨‍💻 Author

**Usamah Robbani Abdullah**

## 📄 Lisensi

MIT License
# SENTIMEN_ANALYST
