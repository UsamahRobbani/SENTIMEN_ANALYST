"""
Module Preprocessing Teks untuk Analisis Sentimen Bahasa Indonesia
==================================================================
Versi yang diperbarui dengan integrasi Negation Handler

Features:
- Pembersihan teks (URL, mention, hashtag, emoji, dll)
- Normalisasi slang menggunakan indoNLP
- Stemming menggunakan Sastrawi
- Penandaan negasi dengan prefix NEG_
- Penghapusan stopword dengan mempertahankan kata sentimen
- Integrasi dengan negation_handler untuk analisis negasi lanjutan
"""

import re
import pandas as pd

# ============================================================================
# INISIALISASI LIBRARY
# ============================================================================

SASTRAWI_AVAILABLE = False
INDONLP_AVAILABLE = False
_sastrawi_stemmer = None
_sastrawi_stopwords = set()
_stem_cache = {}

try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    SASTRAWI_AVAILABLE = True
    _stemmer_factory = StemmerFactory()
    _sastrawi_stemmer = _stemmer_factory.create_stemmer()
    _stopword_factory = StopWordRemoverFactory()
    _sastrawi_stopwords = set(_stopword_factory.get_stop_words())
except ImportError:
    pass

try:
    from indoNLP.preprocessing import replace_slang, replace_word_elongation
    INDONLP_AVAILABLE = True
except ImportError:
    pass

# ============================================================================
# DAFTAR KATA
# ============================================================================

# Kata negasi untuk penandaan negasi
NEGATION_WORDS = frozenset({
    'tidak', 'bukan', 'jangan', 'belum', 'tanpa', 'tak', 'tiada',
    'enggak', 'engga', 'nggak', 'ngga', 'gak', 'ga', 'kagak', 'kaga',
    'takkan', 'tidaklah', 'bukanlah', 'janganlah', 'gk', 'tdk', 'ndak',
    'ora', 'ogah', 'mustahil', 'impossible', 'never'
})

# Kata pemutus scope negasi
SCOPE_BREAKERS = frozenset({
    'tetapi', 'tapi', 'namun', 'melainkan', 'sedangkan',
    'karena', 'sebab', 'sehingga', 'maka', 'agar', 'supaya',
    'meskipun', 'walaupun', 'walau', 'biarpun', 'jika', 'kalau', 'bila'
})

# Kata intensifier
INTENSIFIERS = frozenset({
    'sangat', 'sekali', 'banget', 'amat', 'terlalu', 'paling',
    'lebih', 'kurang', 'cukup', 'agak', 'sedikit', 'begitu', 'sungguh',
    'super', 'ultra', 'mega', 'benar-benar', 'betul-betul'
})

# Kata penting sentimen yang tidak dihapus sebagai stopword
SENTIMENT_WORDS = frozenset({
    # Positif
    'bagus', 'baik', 'hebat', 'keren', 'mantap', 'sempurna', 'luar biasa',
    'suka', 'senang', 'cinta', 'puas', 'bangga', 'berhasil', 'sukses',
    'enak', 'lezat', 'nikmat', 'murah', 'asli', 'benar', 'jujur',
    'menang', 'unggul', 'terbaik', 'istimewa', 'recommended', 'rekomen',
    # Negatif
    'jelek', 'buruk', 'parah', 'hancur', 'rusak', 'bobrok', 'gagal',
    'benci', 'kesal', 'marah', 'kecewa', 'sedih', 'takut', 'kalah',
    'palsu', 'bohong', 'hoax', 'hoaks', 'fitnah', 'tipu', 'curang',
    'korupsi', 'koruptor', 'mahal', 'salah', 'buruk', 'bodoh',
    # Netral yang penting
    'mungkin', 'barangkali', 'kemungkinan', 'netral', 'objektif'
})

# ============================================================================
# FUNGSI PEMBERSIHAN TEKS
# ============================================================================

def remove_urls(text):
    """Menghapus URL dari teks"""
    text = re.sub(r'http[s]?://\S+', '', text)
    text = re.sub(r'www\.\S+', '', text)
    text = re.sub(r'\b(?:bit\.ly|t\.co|goo\.gl|tinyurl\.com|ow\.ly|buff\.ly)\S*', '', text, flags=re.IGNORECASE)
    return text

def remove_twitter_attributes(text):
    """Menghapus atribut Twitter (RT, CC, via, FAV, dll)"""
    text = re.sub(r'\bRT\b\s*:?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\bCC\b\s*:?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\bvia\s*@\w+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\bFAV\b\s*:?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\bMT\b\s*:?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\bPRT\b\s*:?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\bHT\b\s*:?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\bDM\b\s*:?\s*', '', text, flags=re.IGNORECASE)
    return text

def remove_mentions(text):
    """Menghapus mention (@username)"""
    return re.sub(r'@\w+', '', text)

def remove_hashtags(text):
    """Menghapus hashtag beserta teksnya"""
    return re.sub(r'#\w+', '', text)

def remove_retweet_text(text):
    """Menghapus pola retweet"""
    text = re.sub(r'\bretweet(ed)?\b', '', text, flags=re.IGNORECASE)
    text = re.sub(r'RT\s*@\w+\s*:?\s*', '', text, flags=re.IGNORECASE)
    return text

def remove_html_entities(text):
    """Menghapus HTML entities"""
    text = re.sub(r'&amp;', 'dan', text)
    text = re.sub(r'&lt;', '', text)
    text = re.sub(r'&gt;', '', text)
    text = re.sub(r'&quot;', '', text)
    text = re.sub(r'&nbsp;', ' ', text)
    text = re.sub(r'&#\d+;', '', text)
    text = re.sub(r'&\w+;', '', text)
    return text

def remove_emojis(text):
    """Menghapus emoji"""
    emoji_pattern = re.compile("["
        u"\U0001F600-\U0001F64F"
        u"\U0001F300-\U0001F5FF"
        u"\U0001F680-\U0001F6FF"
        u"\U0001F1E0-\U0001F1FF"
        u"\U00002702-\U000027B0"
        u"\U000024C2-\U0001F251"
        u"\U0001f926-\U0001f937"
        u"\U00010000-\U0010ffff"
        u"\u2640-\u2642"
        u"\u2600-\u2B55"
        u"\u200d"
        u"\u23cf"
        u"\u23e9"
        u"\u231a"
        u"\ufe0f"
        u"\u3030"
        "]+", flags=re.UNICODE)
    return emoji_pattern.sub('', text)

def remove_special_chars(text):
    """Menghapus karakter spesial"""
    return re.sub(r'[^a-zA-Z0-9\s]', ' ', text)

def remove_numbers(text):
    """Menghapus angka"""
    return re.sub(r'\d+', '', text)

def remove_extra_whitespace(text):
    """Menormalisasi spasi"""
    return ' '.join(text.split())

def remove_single_characters(text):
    """Menghapus karakter tunggal"""
    words = text.split()
    filtered = [word for word in words if len(word) > 1 or word.lower() in ['a', 'i']]
    return ' '.join(filtered)

def case_folding(text):
    """Mengubah teks menjadi huruf kecil"""
    return text.lower()

# ============================================================================
# NORMALISASI SLANG (menggunakan indoNLP)
# ============================================================================

def normalize_slang(text):
    """Normalisasi kata-kata slang dan elongasi"""
    if not INDONLP_AVAILABLE:
        return text
    try:
        text = replace_slang(text)
        text = replace_word_elongation(text)
    except Exception:
        pass
    return text

# ============================================================================
# STEMMING (menggunakan Sastrawi)
# ============================================================================

def stem_word(word):
    """Melakukan stemming pada satu kata dengan caching"""
    if not word or len(word) <= 3:
        return word
    
    word_lower = word.lower()

    if SASTRAWI_AVAILABLE and _sastrawi_stemmer:
        stemmed = _sastrawi_stemmer.stem(word_lower)
        if len(stemmed) >= 3:
            _stem_cache[word_lower] = stemmed
            return stemmed
    
    _stem_cache[word_lower] = word_lower
    return word_lower

def apply_stemming(text):
    """Menerapkan stemming pada semua kata dalam teks"""
    words = text.split()
    stemmed = []
    for word in words:
        if word.startswith('NEG_'):
            base = word[4:]
            stemmed_base = stem_word(base)
            stemmed.append(f'NEG_{stemmed_base}')
        else:
            stemmed.append(stem_word(word))
    return ' '.join(stemmed)

# ============================================================================
# PENANDAAN NEGASI
# ============================================================================

def apply_negation_marking(text, window=3):
    """Menandai kata setelah negasi dengan prefix NEG_"""
    words = text.split()
    result = []
    neg_active = False
    neg_count = 0
    
    for word in words:
        if word in NEGATION_WORDS:
            result.append(word)
            neg_active = True
            neg_count = 0
            continue
        
        if word in SCOPE_BREAKERS:
            neg_active = False
            result.append(word)
            continue
        
        if any(c in word for c in '.,!?;:'):
            neg_active = False
            result.append(word)
            continue
        
        if neg_active and neg_count < window:
            if word in INTENSIFIERS:
                result.append(word)
            else:
                result.append(f'NEG_{word}')
            neg_count += 1
        else:
            neg_active = False
            result.append(word)
    
    return ' '.join(result)

def handle_double_negation(text):
    """Menangani negasi ganda (tidak tidak -> positif)"""
    words = text.split()
    result = []
    i = 0
    
    while i < len(words):
        word = words[i]
        if word in NEGATION_WORDS and i + 1 < len(words) and words[i + 1] in NEGATION_WORDS:
            i += 2
            continue
        result.append(word)
        i += 1
    
    return ' '.join(result)

# ============================================================================
# PENGHAPUSAN STOPWORD (menggunakan Sastrawi)
# ============================================================================

def remove_stopwords(text):
    """Menghapus stopword dengan mempertahankan kata penting sentimen"""
    words = text.split()
    filtered = []
    
    for word in words:
        if word.startswith('NEG_'):
            filtered.append(word)
            continue
        if word in NEGATION_WORDS:
            filtered.append(word)
            continue
        if word in SENTIMENT_WORDS:
            filtered.append(word)
            continue
        if word in INTENSIFIERS:
            filtered.append(word)
            continue
        if SASTRAWI_AVAILABLE:
            if word not in _sastrawi_stopwords:
                filtered.append(word)
        else:
            filtered.append(word)
    
    return ' '.join(filtered)

# ============================================================================
# PIPELINE PREPROCESSING UTAMA
# ============================================================================

def preprocess_text(text, use_negation_marking=True):
    """
    Pipeline preprocessing utama untuk teks sentimen.
    
    Args:
        text: Teks mentah yang akan dipreprocess
        use_negation_marking: Apakah menggunakan penandaan negasi dengan prefix NEG_
        
    Returns:
        Teks yang sudah dipreprocess
    """
    if pd.isna(text) or not text:
        return ''
    
    text = str(text)
    text = remove_urls(text)
    text = remove_twitter_attributes(text)
    text = remove_retweet_text(text)
    text = remove_mentions(text)
    text = remove_hashtags(text)
    text = remove_html_entities(text)
    text = remove_emojis(text)
    text = case_folding(text)
    text = remove_special_chars(text)
    text = remove_numbers(text)
    text = remove_single_characters(text)
    text = remove_extra_whitespace(text)
    text = normalize_slang(text)
    
    if use_negation_marking:
        text = handle_double_negation(text)
        text = apply_negation_marking(text, window=3)
    
    text = remove_stopwords(text)
    text = apply_stemming(text)
    text = remove_extra_whitespace(text)
    
    return text

def preprocess_text_light(text):
    """
    Preprocessing ringan untuk negation handler (tanpa stemming dan stopword removal).
    Digunakan untuk analisis konteks yang lebih akurat.
    
    Args:
        text: Teks mentah
        
    Returns:
        Teks yang dibersihkan tapi tidak di-stem
    """
    if pd.isna(text) or not text:
        return ''
    
    text = str(text)
    text = remove_urls(text)
    text = remove_twitter_attributes(text)
    text = remove_retweet_text(text)
    text = remove_mentions(text)
    text = remove_hashtags(text)
    text = remove_html_entities(text)
    text = remove_emojis(text)
    text = case_folding(text)
    text = remove_extra_whitespace(text)
    
    return text

def remove_neg_marking(text):
    """Menghapus prefix NEG_ untuk tampilan"""
    if not text:
        return ''
    return text.replace('NEG_', '')

# ============================================================================
# FUNGSI UTILITAS
# ============================================================================

def preprocess_dataframe(df, text_column):
    """Preprocessing seluruh DataFrame"""
    df_copy = df.copy()
    df_copy['preprocessed_text'] = df_copy[text_column].apply(preprocess_text)
    return df_copy

def get_recommended_vectorizer_params():
    """Parameter TF-IDF yang direkomendasikan"""
    return {
        'ngram_range': (1, 2),
        'max_features': 10000,
        'min_df': 2,
        'max_df': 0.95,
        'sublinear_tf': True,
    }

def get_tfidf_display_params():
    return {
        'ngram_range': (1, 1),
        'max_features': 10000,
        'min_df': 1,            # Angka 1 agar semua kata tampil
        'max_df': 1.0,          # Tidak ada batas atas
        'sublinear_tf': True,
    }


def get_preprocessing_stats(original_text, preprocessed_text):
    """Mendapatkan statistik preprocessing"""
    orig_words = original_text.split() if original_text else []
    prep_words = preprocessed_text.split() if preprocessed_text else []
    
    neg_count = sum(1 for w in prep_words if w in NEGATION_WORDS)
    neg_marked = sum(1 for w in prep_words if w.startswith('NEG_'))
    
    return {
        'original_length': len(original_text) if original_text else 0,
        'preprocessed_length': len(preprocessed_text) if preprocessed_text else 0,
        'original_word_count': len(orig_words),
        'preprocessed_word_count': len(prep_words),
        'negation_words': neg_count,
        'neg_marked_words': neg_marked,
    }

# ============================================================================
# INFORMASI STATUS LIBRARY
# ============================================================================

def get_library_status():
    """Mendapatkan status library yang tersedia"""
    return {
        'sastrawi': SASTRAWI_AVAILABLE,
        'indonlp': INDONLP_AVAILABLE,
    }