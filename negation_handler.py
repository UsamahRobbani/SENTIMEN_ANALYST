"""
Advanced Negation Handler for Indonesian Sentiment Analysis
===========================================================
Module ini menangani deteksi negasi dan pembalikan sentimen secara otomatis.
Menggunakan pendekatan multi-layer untuk akurasi maksimal.

Features:
- Multi-pattern negation detection
- Sentiment lexicon-based analysis
- Negation scope detection (window-based)
- Double/multiple negation handling
- Intensifier and diminisher detection
- Context-aware sentiment flipping
- NEUTRAL SENTIMENT DETECTION (NEW!)

Author: AI Assistant
Version: 3.0
"""

import re
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
from enum import Enum
import numpy as np


class SentimentPolarity(Enum):
    """Enum untuk polaritas sentimen"""
    POSITIVE = "positif"
    NEGATIVE = "negatif"
    NEUTRAL = "netral"


@dataclass
class NegationScope:
    """Data class untuk menyimpan informasi scope negasi"""
    negation_word: str
    negation_index: int
    scope_start: int
    scope_end: int
    affected_words: List[str] = field(default_factory=list)
    affected_indices: List[int] = field(default_factory=list)


@dataclass
class SentimentWord:
    """Data class untuk kata dengan sentimen"""
    word: str
    index: int
    polarity: SentimentPolarity
    strength: float  # 0.0 - 1.0
    is_negated: bool = False
    negation_count: int = 0


@dataclass
class NegationAnalysisResult:
    """Hasil analisis negasi lengkap"""
    original_text: str
    preprocessed_text: str
    detected_negations: List[NegationScope]
    sentiment_words: List[SentimentWord]
    negation_count: int
    should_flip: bool
    flip_confidence: float
    original_prediction: str
    final_prediction: str
    original_probabilities: Dict[str, float]
    adjusted_probabilities: Dict[str, float]
    explanation: str


class IndonesianSentimentLexicon:
    """
    Lexicon sentimen Bahasa Indonesia yang komprehensif.
    Berisi kata-kata positif, negatif, netral dan kekuatannya.
    """
    
    def __init__(self):
        # =====================================================================
        # NEUTRAL INDICATORS - Kata/frasa yang menunjukkan netralitas
        # =====================================================================
        self.neutral_indicators: Dict[str, float] = {
            # Frasa meminta bukti/klarifikasi (0.8 - 1.0)
            'belum ada bukti': 0.95,
            'perlu bukti': 0.90,
            'butuh bukti': 0.90,
            'memerlukan bukti': 0.90,
            'menunggu bukti': 0.90,
            'belum terbukti': 0.85,
            'belum jelas': 0.85,
            'belum pasti': 0.85,
            'masih diselidiki': 0.90,
            'dalam penyelidikan': 0.90,
            'perlu klarifikasi': 0.90,
            'butuh klarifikasi': 0.90,
            
            # Frasa observasi/deskriptif (0.7 - 0.89)
            'menjadi topik': 0.85,
            'menjadi perbincangan': 0.85,
            'ramai dibicarakan': 0.80,
            'viral': 0.75,
            'trending': 0.75,
            'menjadi sorotan': 0.80,
            'menarik perhatian': 0.75,
            
            # Frasa tidak memihak (0.8 - 0.95)
            'kedua pihak': 0.90,
            'kedua sisi': 0.90,
            'pro kontra': 0.90,
            'pro dan kontra': 0.90,
            'dua sisi': 0.85,
            'masing-masing punya': 0.85,
            'bisa dipertimbangkan': 0.80,
            
            # Frasa menahan diri (0.85 - 0.95)
            'tidak ingin berkomentar': 0.90,
            'tidak mau berkomentar': 0.90,
            'lebih baik menunggu': 0.90,
            'sebaiknya menunggu': 0.90,
            'observasi dulu': 0.85,
            'lihat dulu': 0.80,
            'tunggu dulu': 0.80,
            'sabar dulu': 0.80,
            
            # Kata tanya/keraguan netral
            'apakah benar': 0.75,
            'benarkah': 0.75,
            'apa benar': 0.75,
        }
        
        # Kata-kata netral tunggal
        self.neutral_words: Set[str] = {
            'mungkin', 'barangkali', 'kemungkinan', 'bisa jadi',
            'entahlah', 'entah', 'tidak tahu', 'gatau', 'gak tau',
            'netral', 'objektif', 'imparsial',
            'observasi', 'mengamati', 'memantau',
            'menunggu', 'tunggu', 'nunggu',
        }
        
        # =====================================================================
        # POSITIVE WORDS - Kata-kata dengan sentimen positif
        # Format: word -> (polarity, strength)
        # Strength: 0.0 (lemah) - 1.0 (sangat kuat)
        # =====================================================================
        self.positive_words: Dict[str, float] = {
            # Kata positif sangat kuat (0.9 - 1.0)
            'bagus': 0.9, 'baik': 0.85, 'hebat': 0.95, 'luar biasa': 1.0,
            'sempurna': 1.0, 'excellent': 1.0, 'amazing': 1.0, 'fantastic': 1.0,
            'mantap': 0.9, 'keren': 0.85, 'wow': 0.9, 'bravo': 0.9,
            'sukses': 0.9, 'berhasil': 0.85, 'menang': 0.85, 'juara': 0.9,
            'terbaik': 1.0, 'unggul': 0.9, 'istimewa': 0.95, 'fenomenal': 0.95,
            'gemilang': 0.95, 'spektakuler': 0.95, 'memukau': 0.9,
            
            # Kata positif kuat (0.7 - 0.89)
            'suka': 0.8, 'senang': 0.8, 'gembira': 0.85, 'bahagia': 0.85,
            'puas': 0.8, 'nyaman': 0.75, 'aman': 0.7, 'tenang': 0.7,
            'indah': 0.8, 'cantik': 0.8, 'tampan': 0.75, 'elegan': 0.8,
            'cerdas': 0.85, 'pintar': 0.85, 'pandai': 0.8, 'bijak': 0.85,
            'jujur': 0.85, 'amanah': 0.85, 'terpercaya': 0.85, 'kredibel': 0.8,
            'profesional': 0.8, 'kompeten': 0.8, 'handal': 0.8, 'capable': 0.8,
            'ramah': 0.75, 'sopan': 0.7, 'santun': 0.75, 'hormat': 0.7,
            'asli': 0.8, 'genuine': 0.8, 'otentik': 0.8, 'valid': 0.8,
            'benar': 0.85, 'betul': 0.8, 'tepat': 0.75, 'akurat': 0.8,
            'cepat': 0.7, 'efisien': 0.75, 'efektif': 0.75, 'produktif': 0.75,
            'murah': 0.7, 'terjangkau': 0.7, 'worth': 0.75, 'value': 0.7,
            'bersih': 0.7, 'rapi': 0.7, 'teratur': 0.7, 'organized': 0.7,
            'sehat': 0.8, 'bugar': 0.75, 'fit': 0.75, 'prima': 0.8,
            'oke': 0.7, 'okay': 0.7, 'ok': 0.7, 'sip': 0.75,
            'recommended': 0.85, 'rekomen': 0.85, 'rekomendasi': 0.8,
            
            # Kata positif medium (0.5 - 0.69)
            'lumayan': 0.6, 'cukup': 0.55, 'standar': 0.5, 'wajar': 0.5,
            'normal': 0.5, 'biasa': 0.5, 'sedang': 0.5, 'moderat': 0.5,
            'menarik': 0.65, 'unik': 0.6, 'kreatif': 0.65, 'inovatif': 0.7,
            'fresh': 0.6, 'segar': 0.6, 'baru': 0.55, 'modern': 0.6,
            'berguna': 0.65, 'bermanfaat': 0.7, 'membantu': 0.65, 'helpful': 0.65,
            'mudah': 0.6, 'simpel': 0.6, 'praktis': 0.65, 'convenient': 0.65,
            'stabil': 0.6, 'konsisten': 0.65, 'reliable': 0.7, 'solid': 0.65,
            'legal': 0.7, 'sah': 0.75, 'resmi': 0.7, 'legitimate': 0.75,
        }
        
        # =====================================================================
        # NEGATIVE WORDS - Kata-kata dengan sentimen negatif
        # =====================================================================
        self.negative_words: Dict[str, float] = {
            # Kata negatif sangat kuat (0.9 - 1.0)
            'buruk': 0.9, 'jelek': 0.9, 'parah': 0.95, 'hancur': 1.0,
            'terrible': 1.0, 'horrible': 1.0, 'awful': 1.0, 'worst': 1.0,
            'gagal': 0.9, 'kalah': 0.85, 'rugi': 0.9, 'bangkrut': 0.95,
            'terburuk': 1.0, 'terparah': 1.0, 'terhancur': 1.0,
            'korupsi': 1.0, 'korup': 1.0, 'curang': 0.95, 'manipulasi': 0.95,
            'tipu': 0.95, 'bohong': 0.9, 'dusta': 0.9, 'palsu': 0.95,
            'fake': 0.95, 'hoax': 0.95, 'penipuan': 0.95, 'fraud': 0.95,
            'kriminal': 0.95, 'jahat': 0.9, 'kejam': 0.95, 'brutal': 0.95,
            'bodoh': 0.85, 'tolol': 0.9, 'idiot': 0.9, 'dungu': 0.85,
            'benci': 0.9, 'muak': 0.85, 'jijik': 0.9, 'disgusting': 0.9,
            
            # Kata negatif kuat (0.7 - 0.89)
            'malas': 0.75, 'lambat': 0.7, 'lelet': 0.75, 'lemot': 0.75,
            'mahal': 0.7, 'kemahalan': 0.75, 'overpriced': 0.75,
            'susah': 0.7, 'sulit': 0.7, 'ribet': 0.75, 'complicated': 0.7,
            'bingung': 0.65, 'pusing': 0.7, 'stress': 0.8, 'frustrated': 0.8,
            'kecewa': 0.85, 'disappointed': 0.85, 'menyesal': 0.8,
            'sedih': 0.75, 'duka': 0.8, 'nelangsa': 0.8, 'pilu': 0.8,
            'marah': 0.8, 'kesal': 0.75, 'jengkel': 0.75, 'annoyed': 0.75,
            'takut': 0.7, 'khawatir': 0.65, 'cemas': 0.7, 'anxious': 0.7,
            'kotor': 0.75, 'jorok': 0.8, 'kumuh': 0.8, 'berantakan': 0.7,
            'rusak': 0.8, 'broken': 0.8, 'cacat': 0.85, 'defect': 0.8,
            'salah': 0.75, 'keliru': 0.7, 'error': 0.75, 'wrong': 0.75,
            'ilegal': 0.85, 'haram': 0.8, 'terlarang': 0.8, 'illegal': 0.85,
            'berbahaya': 0.85, 'bahaya': 0.8, 'berisiko': 0.75, 'risky': 0.75,
            'sakit': 0.75, 'penyakit': 0.8, 'sick': 0.75, 'ill': 0.75,
            'mati': 0.85, 'meninggal': 0.8, 'wafat': 0.75, 'dead': 0.85,
            'miskin': 0.7, 'melarat': 0.8, 'sengsara': 0.85, 'menderita': 0.85,
            
            # Kata negatif medium (0.5 - 0.69)
            'kurang': 0.55, 'minim': 0.6, 'sedikit': 0.5, 'lack': 0.6,
            'biasa saja': 0.5, 'so-so': 0.5, 'mediocre': 0.55,
            'membosankan': 0.65, 'bosan': 0.6, 'boring': 0.6, 'monoton': 0.6,
            'lama': 0.55, 'tua': 0.5, 'usang': 0.6, 'outdated': 0.6,
            'aneh': 0.55, 'janggal': 0.6, 'ganjil': 0.55, 'weird': 0.55,
            'ragu': 0.55, 'bimbang': 0.55, 'uncertain': 0.55, 'doubt': 0.6,
        }
        
        # =====================================================================
        # NEGATION WORDS - Kata-kata negasi
        # =====================================================================
        self.negation_words: Set[str] = {
            # Negasi standar
            'tidak', 'bukan', 'jangan', 'belum', 'tanpa', 'tak', 'tiada',
            # Negasi informal/slang
            'enggak', 'engga', 'nggak', 'ngga', 'gak', 'ga', 'kagak', 'kaga',
            'gk', 'tdk', 'ndak', 'ora', 'ogah',
            # Negasi lainnya
            'mustahil', 'impossible', 'never', 'takkan',
            'tidaklah', 'bukanlah', 'janganlah', 'belumlah',
        }
        
        # Prefix negasi (harus di awal kata)
        self.negation_prefixes: Set[str] = {
            'non', 'anti', 'dis', 'un',
        }
        
        # =====================================================================
        # INTENSIFIERS - Kata penguat
        # =====================================================================
        self.intensifiers: Dict[str, float] = {
            # Penguat sangat kuat (multiplier > 1.5)
            'sangat': 1.8, 'amat': 1.7, 'sungguh': 1.7, 'benar-benar': 1.9,
            'betul-betul': 1.9, 'super': 1.8, 'ultra': 1.9, 'mega': 1.8,
            'extremely': 2.0, 'very': 1.7, 'really': 1.7, 'totally': 1.8,
            'absolutely': 1.9, 'completely': 1.8, 'highly': 1.7,
            'luar biasa': 1.9, 'paling': 1.8, 'ter': 1.5, 'banget': 1.7,
            'bgt': 1.7, 'bngt': 1.7, 'sekali': 1.6, 'parah': 1.5,
            
            # Penguat medium (multiplier 1.2 - 1.5)
            'cukup': 1.2, 'quite': 1.3, 'fairly': 1.2, 'rather': 1.3,
            'lumayan': 1.25, 'agak': 1.15, 'sedikit': 1.1, 'somewhat': 1.2,
            'lebih': 1.3, 'more': 1.3, 'makin': 1.3, 'semakin': 1.35,
            'terlalu': 1.4, 'too': 1.3, 'over': 1.3, 'kelewat': 1.35,
        }
        
        # =====================================================================
        # DIMINISHERS - Kata pelemah
        # =====================================================================
        self.diminishers: Dict[str, float] = {
            'kurang': 0.6, 'less': 0.6, 'sedikit': 0.7, 'slightly': 0.7,
            'agak': 0.75, 'somewhat': 0.75, 'hampir': 0.8, 'almost': 0.8,
            'nyaris': 0.85, 'nearly': 0.85, 'mungkin': 0.7, 'maybe': 0.7,
            'barangkali': 0.7, 'perhaps': 0.7, 'sepertinya': 0.75,
            'kayaknya': 0.75, 'keknya': 0.75, 'seems': 0.75,
        }
        
        # =====================================================================
        # ADVERSATIVE CONJUNCTIONS - Kata penghubung adversatif
        # Kata-kata ini bisa membatasi scope negasi
        # =====================================================================
        self.adversatives: Set[str] = {
            'tetapi', 'tapi', 'namun', 'akan tetapi', 'meskipun', 'walaupun',
            'walau', 'kendati', 'biarpun', 'sekalipun', 'but', 'however',
            'although', 'though', 'despite', 'nevertheless', 'nonetheless',
            'melainkan', 'sedangkan', 'sementara', 'padahal',
        }
        
        # =====================================================================
        # PUNCTUATION SCOPE BREAKERS - Tanda baca pemutus scope
        # =====================================================================
        self.scope_breakers: Set[str] = {
            '.', ',', ';', ':', '!', '?', '-', '–', '—',
            '(', ')', '[', ']', '{', '}', '"', "'",
        }
        
        # =====================================================================
        # CONTEXT-SPECIFIC SENTIMENT WORDS
        # Kata-kata yang sentimennya bergantung konteks
        # =====================================================================
        self.context_words: Dict[str, Dict[str, float]] = {
            'ijazah': {'positif': 0.3, 'negatif': -0.3},  # netral tapi bisa dipengaruhi
            'gelar': {'positif': 0.3, 'negatif': -0.3},
            'sertifikat': {'positif': 0.3, 'negatif': -0.3},
            'dokumen': {'positif': 0.2, 'negatif': -0.2},
            'bukti': {'positif': 0.3, 'negatif': -0.3},
        }
    
    def get_word_sentiment(self, word: str) -> Tuple[Optional[SentimentPolarity], float]:
        """
        Mendapatkan sentimen dan kekuatan dari sebuah kata.
        
        Returns:
            Tuple[polarity, strength] atau (None, 0.0) jika tidak ditemukan
        """
        word_lower = word.lower().strip()
        
        if word_lower in self.positive_words:
            return (SentimentPolarity.POSITIVE, self.positive_words[word_lower])
        elif word_lower in self.negative_words:
            return (SentimentPolarity.NEGATIVE, self.negative_words[word_lower])
        else:
            return (None, 0.0)
    
    def is_negation(self, word: str) -> bool:
        """Cek apakah kata adalah kata negasi"""
        word_lower = word.lower().strip()
        
        # Check exact match first
        if word_lower in self.negation_words:
            return True
        
        # Check prefix negation (word must start with prefix and be longer)
        for prefix in self.negation_prefixes:
            if word_lower.startswith(prefix) and len(word_lower) > len(prefix):
                return True
        
        return False
    
    def is_intensifier(self, word: str) -> Tuple[bool, float]:
        """Cek apakah kata adalah intensifier dan return multiplier-nya"""
        word_lower = word.lower().strip()
        if word_lower in self.intensifiers:
            return (True, self.intensifiers[word_lower])
        return (False, 1.0)
    
    def is_diminisher(self, word: str) -> Tuple[bool, float]:
        """Cek apakah kata adalah diminisher dan return multiplier-nya"""
        word_lower = word.lower().strip()
        if word_lower in self.diminishers:
            return (True, self.diminishers[word_lower])
        return (False, 1.0)
    
    def is_adversative(self, word: str) -> bool:
        """Cek apakah kata adalah konjungsi adversatif"""
        return word.lower().strip() in self.adversatives
    
    def is_scope_breaker(self, word: str) -> bool:
        """Cek apakah kata/karakter adalah pemutus scope"""
        return word.strip() in self.scope_breakers


class NegationScopeDetector:
    """
    Mendeteksi scope (jangkauan) dari kata negasi.
    Menggunakan berbagai heuristic untuk menentukan kata mana yang terpengaruh negasi.
    """
    
    def __init__(self, lexicon: IndonesianSentimentLexicon):
        self.lexicon = lexicon
        # Default window size untuk scope negasi
        self.default_window_size = 4
        # Maximum window size
        self.max_window_size = 7
    
    def detect_scopes(self, words: List[str]) -> List[NegationScope]:
        """
        Mendeteksi semua scope negasi dalam list kata.
        
        Args:
            words: List kata hasil tokenisasi
            
        Returns:
            List NegationScope yang terdeteksi
        """
        scopes = []
        i = 0
        
        while i < len(words):
            word = words[i]
            
            if self.lexicon.is_negation(word):
                scope = self._determine_scope(words, i)
                scopes.append(scope)
                # Skip ke akhir scope untuk menghindari overlap
                i = scope.scope_end + 1
            else:
                i += 1
        
        return scopes
    
    def _determine_scope(self, words: List[str], negation_index: int) -> NegationScope:
        """
        Menentukan scope dari satu kata negasi.
        
        Algoritma:
        1. Mulai dari kata setelah negasi
        2. Lanjutkan sampai menemukan:
           - Scope breaker (punctuation, adversative conjunction)
           - Negasi lain
           - Batas maksimum window
        3. Catat semua kata yang terpengaruh
        """
        negation_word = words[negation_index]
        scope_start = negation_index + 1
        scope_end = min(negation_index + self.default_window_size, len(words) - 1)
        
        affected_words = []
        affected_indices = []
        
        # Iterasi untuk menentukan batas scope
        for j in range(scope_start, min(scope_start + self.max_window_size, len(words))):
            current_word = words[j]
            
            # Cek apakah harus berhenti
            if self._should_break_scope(current_word, j, negation_index):
                scope_end = j - 1
                break
            
            # Tambahkan kata ke affected words
            affected_words.append(current_word)
            affected_indices.append(j)
            scope_end = j
        
        return NegationScope(
            negation_word=negation_word,
            negation_index=negation_index,
            scope_start=scope_start,
            scope_end=scope_end,
            affected_words=affected_words,
            affected_indices=affected_indices
        )
    
    def _should_break_scope(self, word: str, current_index: int, negation_index: int) -> bool:
        """
        Menentukan apakah scope harus berhenti pada kata ini.
        """
        # Break jika menemukan scope breaker
        if self.lexicon.is_scope_breaker(word):
            return True
        
        # Break jika menemukan konjungsi adversatif
        if self.lexicon.is_adversative(word):
            return True
        
        # Break jika menemukan negasi lain (akan dihandle sebagai scope terpisah)
        if self.lexicon.is_negation(word) and current_index != negation_index:
            return True
        
        return False
    
    def is_word_negated(self, word_index: int, scopes: List[NegationScope]) -> Tuple[bool, int]:
        """
        Cek apakah kata pada index tertentu terpengaruh negasi.
        
        Returns:
            Tuple[is_negated, negation_count]
        """
        negation_count = 0
        
        for scope in scopes:
            if word_index in scope.affected_indices:
                negation_count += 1
        
        # Genap = tidak dinegasi (double negative = positive)
        # Ganjil = dinegasi
        is_negated = (negation_count % 2) == 1
        
        return (is_negated, negation_count)


class SentimentAnalyzer:
    """
    Analyzer sentimen dengan kemampuan deteksi dan handling negasi.
    """
    
    def __init__(self):
        self.lexicon = IndonesianSentimentLexicon()
        self.scope_detector = NegationScopeDetector(self.lexicon)
    
    def analyze_text(self, text: str) -> Dict:
        """
        Analisis teks untuk sentimen dan negasi.
        
        Returns:
            Dictionary berisi hasil analisis lengkap
        """
        # Tokenisasi sederhana
        words = self._tokenize(text)
        
        # Deteksi scope negasi
        negation_scopes = self.scope_detector.detect_scopes(words)
        
        # Analisis setiap kata
        sentiment_words = []
        positive_score = 0.0
        negative_score = 0.0
        
        for i, word in enumerate(words):
            polarity, strength = self.lexicon.get_word_sentiment(word)
            
            if polarity is not None:
                # Cek apakah kata ini dinegasi
                is_negated, neg_count = self.scope_detector.is_word_negated(i, negation_scopes)
                
                # Cek intensifier sebelum kata
                intensity_multiplier = self._get_intensity_multiplier(words, i)
                
                # Hitung effective strength
                effective_strength = strength * intensity_multiplier
                
                # Jika dinegasi, balik polaritas
                if is_negated:
                    if polarity == SentimentPolarity.POSITIVE:
                        negative_score += effective_strength
                    else:
                        positive_score += effective_strength
                else:
                    if polarity == SentimentPolarity.POSITIVE:
                        positive_score += effective_strength
                    else:
                        negative_score += effective_strength
                
                sentiment_words.append(SentimentWord(
                    word=word,
                    index=i,
                    polarity=polarity,
                    strength=effective_strength,
                    is_negated=is_negated,
                    negation_count=neg_count
                ))
        
        return {
            'words': words,
            'negation_scopes': negation_scopes,
            'sentiment_words': sentiment_words,
            'positive_score': positive_score,
            'negative_score': negative_score,
            'negation_count': len(negation_scopes),
            'has_negation': len(negation_scopes) > 0
        }
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenisasi sederhana"""
        # Tambahkan spasi sebelum dan sesudah punctuation
        text = re.sub(r'([.,!?;:])', r' \1 ', text)
        # Split dan filter empty strings
        words = [w.strip() for w in text.lower().split() if w.strip()]
        return words
    
    def _get_intensity_multiplier(self, words: List[str], word_index: int) -> float:
        """
        Mendapatkan multiplier intensitas dari intensifier/diminisher sebelum kata.
        """
        multiplier = 1.0
        
        # Cek 2 kata sebelumnya
        for i in range(max(0, word_index - 2), word_index):
            word = words[i]
            
            is_intensifier, int_mult = self.lexicon.is_intensifier(word)
            if is_intensifier:
                multiplier *= int_mult
                continue
            
            is_diminisher, dim_mult = self.lexicon.is_diminisher(word)
            if is_diminisher:
                multiplier *= dim_mult
        
        return multiplier


class NegationHandler:
    """
    Handler utama untuk pembalikan sentimen berdasarkan negasi.
    Class ini yang akan digunakan oleh aplikasi utama.
    
    ENHANCED: Menambahkan context-aware analysis untuk kasus khusus
    seperti "ijazah palsu" yang sering salah diprediksi.
    """
    
    def __init__(self):
        self.analyzer = SentimentAnalyzer()
        self.lexicon = self.analyzer.lexicon
        
        # Threshold untuk menentukan apakah perlu flip
        self.flip_confidence_threshold = 0.3
        
        # Weight untuk berbagai faktor dalam keputusan flip
        self.weights = {
            'negation_presence': 0.4,
            'sentiment_word_negation': 0.35,
            'score_difference': 0.25
        }
        
        # =====================================================================
        # CONTEXT-AWARE PATTERNS
        # Pattern khusus yang menentukan sentimen berdasarkan konteks kata
        # Format: (pattern_words, sentiment_without_negation, sentiment_with_negation)
        # IMPORTANT: More specific patterns should come FIRST!
        # =====================================================================
        self.context_patterns = [
            # === PATTERN PEMBELA (lebih spesifik, harus dicek duluan) ===
            {
                'keywords': ['hoax', 'ijazah', 'palsu'],
                'sentiment_no_negation': 'positif',  # Membela: "hoax ijazah palsu" = positif
                'sentiment_with_negation': 'negatif',
                'confidence': 0.92,
                'description': 'Membela dengan klaim hoax ijazah palsu'
            },
            {
                'keywords': ['hoax', 'palsu'],
                'sentiment_no_negation': 'positif',
                'sentiment_with_negation': 'negatif',
                'confidence': 0.88,
                'description': 'Membela dengan klaim hoax'
            },
            {
                'keywords': ['fitnah', 'ijazah'],
                'sentiment_no_negation': 'positif',
                'sentiment_with_negation': 'negatif',
                'confidence': 0.88,
                'description': 'Membela dengan klaim fitnah'
            },
            {
                'keywords': ['isu', 'murahan'],
                'sentiment_no_negation': 'positif',
                'sentiment_with_negation': 'positif',  # Tetap positif karena konteksnya membela
                'confidence': 0.85,
                'description': 'Membela dengan klaim isu murahan'
            },
            {
                'keywords': ['ijazah', 'asli'],
                'sentiment_no_negation': 'positif',
                'sentiment_with_negation': 'negatif',
                'confidence': 0.90,
                'description': 'Klaim ijazah asli'
            },
            
            # === PATTERN NEGATIF (ijazah palsu tanpa pembela) ===
            {
                'keywords': ['ijazahnya', 'palsu'],
                'sentiment_no_negation': 'negatif',
                'sentiment_with_negation': 'positif',
                'confidence': 0.95,
                'description': 'Klaim ijazahnya palsu'
            },
            {
                'keywords': ['ijazah', 'palsu'],
                'sentiment_no_negation': 'negatif',
                'sentiment_with_negation': 'positif',
                'confidence': 0.95,
                'description': 'Klaim ijazah palsu'
            },
            {
                'keywords': ['gelar', 'palsu'],
                'sentiment_no_negation': 'negatif',
                'sentiment_with_negation': 'positif',
                'confidence': 0.90,
                'description': 'Klaim gelar palsu'
            },
            {
                'keywords': ['sertifikat', 'palsu'],
                'sentiment_no_negation': 'negatif',
                'sentiment_with_negation': 'positif',
                'confidence': 0.90,
                'description': 'Klaim sertifikat palsu'
            },
            {
                'keywords': ['dokumen', 'palsu'],
                'sentiment_no_negation': 'negatif',
                'sentiment_with_negation': 'positif',
                'confidence': 0.85,
                'description': 'Klaim dokumen palsu'
            },
            
            # === PATTERN PRODUK/LAYANAN ===
            {
                'keywords': ['produk', 'jelek'],
                'sentiment_no_negation': 'negatif',
                'sentiment_with_negation': 'positif',
                'confidence': 0.90,
                'description': 'Review produk jelek'
            },
            {
                'keywords': ['produk', 'bagus'],
                'sentiment_no_negation': 'positif',
                'sentiment_with_negation': 'negatif',
                'confidence': 0.90,
                'description': 'Review produk bagus'
            },
            {
                'keywords': ['pelayanan', 'buruk'],
                'sentiment_no_negation': 'negatif',
                'sentiment_with_negation': 'positif',
                'confidence': 0.90,
                'description': 'Review pelayanan buruk'
            },
            {
                'keywords': ['pelayanan', 'bagus'],
                'sentiment_no_negation': 'positif',
                'sentiment_with_negation': 'negatif',
                'confidence': 0.90,
                'description': 'Review pelayanan bagus'
            },
            {
                'keywords': ['makanan', 'enak'],
                'sentiment_no_negation': 'positif',
                'sentiment_with_negation': 'negatif',
                'confidence': 0.88,
                'description': 'Review makanan enak'
            },
            {
                'keywords': ['makanan', 'tidak', 'enak'],
                'sentiment_no_negation': 'negatif',
                'sentiment_with_negation': 'positif',
                'confidence': 0.90,
                'description': 'Review makanan tidak enak'
            },
        ]
    
    def analyze_and_adjust(
        self, 
        text: str,
        preprocessed_text: str,
        model_prediction: str,
        model_probabilities: Dict[str, float],
        available_labels: List[str]
    ) -> NegationAnalysisResult:
        """
        Analisis teks dan sesuaikan prediksi berdasarkan negasi DAN context patterns.
        
        ENHANCED v3: Sekarang juga mendeteksi SENTIMEN NETRAL
        - Kalimat observasi/deskriptif tanpa opini
        - Kalimat yang meminta bukti/klarifikasi
        - Kalimat yang tidak memihak
        
        Args:
            text: Teks asli
            preprocessed_text: Teks setelah preprocessing
            model_prediction: Prediksi dari model ML
            model_probabilities: Probabilitas dari model untuk setiap label
            available_labels: Label yang tersedia (positif, negatif, netral)
            
        Returns:
            NegationAnalysisResult dengan prediksi yang sudah disesuaikan
        """
        # Analisis teks untuk negasi
        analysis = self.analyzer.analyze_text(preprocessed_text)
        
        # =====================================================================
        # STEP 0: Check for NEUTRAL sentiment FIRST (highest priority)
        # Kalimat netral harus dideteksi sebelum context patterns
        # =====================================================================
        neutral_result = self._check_neutral_sentiment(text, preprocessed_text, analysis)
        
        if neutral_result is not None:
            # Neutral sentiment detected
            final_prediction = 'netral'
            adjusted_probabilities = self._create_context_probabilities(
                'netral',
                neutral_result['confidence'],
                available_labels
            )
            
            explanation = (
                f"Sentimen NETRAL terdeteksi: {neutral_result['description']} | "
                f"Indikator: {neutral_result['indicator']} | "
                f"Confidence: {neutral_result['confidence']:.0%}"
            )
            
            return NegationAnalysisResult(
                original_text=text,
                preprocessed_text=preprocessed_text,
                detected_negations=analysis['negation_scopes'],
                sentiment_words=analysis['sentiment_words'],
                negation_count=analysis['negation_count'],
                should_flip=(model_prediction.lower() != 'netral'),
                flip_confidence=neutral_result['confidence'],
                original_prediction=model_prediction,
                final_prediction=final_prediction,
                original_probabilities=model_probabilities,
                adjusted_probabilities=adjusted_probabilities,
                explanation=explanation
            )
        
        # =====================================================================
        # STEP 1: Check context patterns (second priority)
        # =====================================================================
        context_result = self._check_context_patterns(text, preprocessed_text, analysis)
        
        if context_result is not None:
            # Context pattern matched - use context-based prediction
            final_prediction = context_result['sentiment']
            adjusted_probabilities = self._create_context_probabilities(
                context_result['sentiment'],
                context_result['confidence'],
                available_labels
            )
            
            explanation = (
                f"Context pattern terdeteksi: {context_result['description']} | "
                f"Kata kunci: {', '.join(context_result['matched_keywords'])} | "
                f"Negasi: {'Ya' if context_result['has_negation'] else 'Tidak'} | "
                f"Sentimen: {context_result['sentiment']} (confidence: {context_result['confidence']:.0%})"
            )
            
            return NegationAnalysisResult(
                original_text=text,
                preprocessed_text=preprocessed_text,
                detected_negations=analysis['negation_scopes'],
                sentiment_words=analysis['sentiment_words'],
                negation_count=analysis['negation_count'],
                should_flip=(model_prediction.lower() != context_result['sentiment'].lower()),
                flip_confidence=context_result['confidence'],
                original_prediction=model_prediction,
                final_prediction=final_prediction,
                original_probabilities=model_probabilities,
                adjusted_probabilities=adjusted_probabilities,
                explanation=explanation
            )
        
        # =====================================================================
        # STEP 2: Standard negation-based analysis (fallback)
        # =====================================================================
        flip_confidence, should_flip = self._calculate_flip_decision(
            analysis, 
            model_prediction, 
            model_probabilities,
            available_labels
        )
        
        # Tentukan prediksi final
        final_prediction = model_prediction
        adjusted_probabilities = model_probabilities.copy()
        
        if should_flip:
            final_prediction, adjusted_probabilities = self._flip_sentiment(
                model_prediction,
                model_probabilities,
                available_labels,
                flip_confidence
            )
        
        # Generate explanation
        explanation = self._generate_explanation(
            analysis,
            should_flip,
            flip_confidence,
            model_prediction,
            final_prediction
        )
        
        return NegationAnalysisResult(
            original_text=text,
            preprocessed_text=preprocessed_text,
            detected_negations=analysis['negation_scopes'],
            sentiment_words=analysis['sentiment_words'],
            negation_count=analysis['negation_count'],
            should_flip=should_flip,
            flip_confidence=flip_confidence,
            original_prediction=model_prediction,
            final_prediction=final_prediction,
            original_probabilities=model_probabilities,
            adjusted_probabilities=adjusted_probabilities,
            explanation=explanation
        )
    
    def _check_neutral_sentiment(
        self, 
        text: str, 
        preprocessed_text: str, 
        analysis: Dict
    ) -> Optional[Dict]:
        """
        Check if text expresses NEUTRAL sentiment.
        
        Neutral indicators:
        1. Observational/descriptive statements without opinion
        2. Requests for evidence/clarification
        3. Balanced/impartial statements
        4. "Wait and see" attitudes
        
        Args:
            text: Original text
            preprocessed_text: Preprocessed text
            analysis: Analysis result
            
        Returns:
            Dict with neutral info if detected, None otherwise
        """
        text_lower = text.lower()
        
        # =====================================================================
        # Pattern 1: Frasa netral eksplisit (confidence tinggi)
        # =====================================================================
        for indicator, confidence in self.lexicon.neutral_indicators.items():
            if indicator in text_lower:
                return {
                    'indicator': indicator,
                    'confidence': confidence,
                    'description': f'Frasa netral terdeteksi: "{indicator}"'
                }
        
        # =====================================================================
        # Pattern 2: Struktur kalimat observasi + meminta bukti
        # "Isu X menjadi topik... namun/tetapi belum ada bukti"
        # =====================================================================
        observasi_words = ['menjadi topik', 'menjadi perbincangan', 'ramai dibicarakan', 
                          'viral', 'trending', 'menjadi sorotan', 'dibicarakan']
        bukti_words = ['belum ada bukti', 'perlu bukti', 'butuh bukti', 'belum terbukti',
                      'tidak ada bukti', 'tanpa bukti valid', 'belum ada bukti yang valid']
        
        has_observasi = any(obs in text_lower for obs in observasi_words)
        has_bukti = any(bkt in text_lower for bkt in bukti_words)
        
        if has_observasi and has_bukti:
            return {
                'indicator': 'observasi + meminta bukti',
                'confidence': 0.92,
                'description': 'Kalimat observasi yang meminta bukti (tidak memihak)'
            }
        
        # =====================================================================
        # Pattern 3: Kalimat dengan "namun" yang menyeimbangkan
        # "[statement] namun [counter-statement]"
        # =====================================================================
        balancing_conjunctions = ['namun', 'tetapi', 'akan tetapi', 'meskipun demikian',
                                  'di sisi lain', 'however']
        
        has_balancing = any(conj in text_lower for conj in balancing_conjunctions)
        
        if has_balancing and has_bukti:
            return {
                'indicator': 'balanced statement + bukti',
                'confidence': 0.88,
                'description': 'Kalimat seimbang yang meminta bukti'
            }
        
        # =====================================================================
        # Pattern 4: Kedua pihak/sisi (explicitly neutral)
        # =====================================================================
        both_sides = ['kedua pihak', 'kedua sisi', 'kedua belah pihak', 
                     'pro kontra', 'pro dan kontra', 'dua sisi']
        
        if any(bs in text_lower for bs in both_sides):
            return {
                'indicator': 'kedua sisi/pihak',
                'confidence': 0.90,
                'description': 'Mengakui kedua sisi (netral/tidak memihak)'
            }
        
        # =====================================================================
        # Pattern 5: Menahan diri dari opini
        # =====================================================================
        withhold_opinion = ['tidak ingin berkomentar', 'tidak mau berkomentar',
                          'lebih baik menunggu', 'sebaiknya menunggu',
                          'observasi dulu', 'lihat dulu', 'tunggu dulu',
                          'tidak ingin terjebak', 'tidak mau terjebak',
                          'menunggu klarifikasi', 'diminta menunggu',
                          'menunggu hasil', 'menunggu keputusan',
                          'belum mengambil sikap', 'menahan diri']
        
        if any(wo in text_lower for wo in withhold_opinion):
            return {
                'indicator': 'menahan opini',
                'confidence': 0.88,
                'description': 'Menahan diri dari memberikan opini'
            }
        
        # =====================================================================
        # Pattern 6: Harapan/doa tanpa memihak
        # "Apapun hasilnya...", "Semoga Indonesia tetap..."
        # =====================================================================
        hopeful_neutral = [
            ('apapun hasil', 'semoga'),
            ('apapun hasilnya', None),
            ('apapun keputusan', 'semoga'),
            ('bagaimanapun hasil', None),
            ('terlepas dari', 'semoga'),
        ]
        
        for pattern_tuple in hopeful_neutral:
            pattern1 = pattern_tuple[0]
            pattern2 = pattern_tuple[1]
            
            if pattern1 in text_lower:
                if pattern2 is None or pattern2 in text_lower:
                    return {
                        'indicator': f'{pattern1}',
                        'confidence': 0.85,
                        'description': 'Pernyataan harapan tanpa memihak'
                    }
        
        # =====================================================================
        # Pattern 6: Kalimat informatif murni tentang isu (tanpa opini)
        # Cek apakah tidak ada kata sentimen kuat
        # =====================================================================
        isu_keywords = ['isu', 'topik', 'perbincangan', 'kabar', 'berita']
        has_isu = any(isu in text_lower for isu in isu_keywords)
        
        # Cek kata opini kuat
        strong_opinion_positive = ['yakin', 'percaya', 'pasti', 'jelas', 'terbukti', 
                                   'memang', 'sudah pasti', 'tentu saja']
        strong_opinion_negative = ['bohong', 'palsu', 'penipuan', 'skandal', 
                                   'memalukan', 'harus dihukum', 'harus diusut']
        
        has_strong_positive = any(sop in text_lower for sop in strong_opinion_positive)
        has_strong_negative = any(son in text_lower for son in strong_opinion_negative)
        
        # Jika ada isu + meminta bukti + tidak ada opini kuat = NETRAL
        if has_isu and has_bukti and not has_strong_positive and not has_strong_negative:
            return {
                'indicator': 'informatif tanpa opini kuat',
                'confidence': 0.85,
                'description': 'Kalimat informatif yang meminta bukti tanpa opini kuat'
            }
        
        # Tidak terdeteksi sebagai netral
        return None
    
    def _check_context_patterns(
        self, 
        text: str, 
        preprocessed_text: str, 
        analysis: Dict
    ) -> Optional[Dict]:
        """
        Check if text matches any context-aware patterns.
        
        IMPROVED v3: 
        1. Checks if negation is actually NEAR the pattern keywords
        2. Detects "defender" words (hoax, fitnah) anywhere in sentence
        3. Prioritizes defender context over accusation context
        
        Returns:
            Dict with pattern info if matched, None otherwise
        """
        text_lower = text.lower()
        preprocessed_lower = preprocessed_text.lower()
        words = text_lower.split()
        
        # =====================================================================
        # STEP 1: Check for DEFENDER words first (hoax, fitnah, dll)
        # These indicate the speaker is DEFENDING, regardless of other patterns
        # =====================================================================
        defender_result = self._check_defender_context(text_lower, analysis)
        if defender_result is not None:
            return defender_result
        
        # =====================================================================
        # STEP 2: Check regular context patterns
        # =====================================================================
        for pattern in self.context_patterns:
            keywords = pattern['keywords']
            
            # Skip defender patterns (already checked above)
            if any(kw in ['hoax', 'hoaks', 'fitnah', 'tuduhan'] for kw in keywords):
                continue
            
            # Check if all keywords are present
            all_present_original = all(kw.lower() in text_lower for kw in keywords)
            all_present_preprocessed = all(kw.lower() in preprocessed_lower for kw in keywords)
            
            if all_present_original or all_present_preprocessed:
                # Pattern matched! Now check if negation is NEAR the keywords
                has_relevant_negation = self._is_negation_near_keywords(
                    text_lower, 
                    keywords, 
                    analysis
                )
                
                # Determine sentiment based on relevant negation
                if has_relevant_negation:
                    sentiment = pattern['sentiment_with_negation']
                else:
                    sentiment = pattern['sentiment_no_negation']
                
                return {
                    'matched_keywords': keywords,
                    'has_negation': has_relevant_negation,
                    'sentiment': sentiment,
                    'confidence': pattern['confidence'],
                    'description': pattern['description']
                }
        
        return None
    
    def _check_defender_context(self, text: str, analysis: Dict) -> Optional[Dict]:
        """
        Check if text contains defender context words that indicate
        the speaker is DEFENDING against accusations.
        
        IMPROVED v2: Also detects:
        1. Defender words: hoax, hoaks, fitnah, bohong
        2. Concessive structures: "meskipun", "walaupun", "walau" 
        3. Positive main clause with negative subordinate clause
        
        Examples:
        - "ijazah palsu Jokowi hanya hoaks" -> POSITIF (membela)
        - "Jokowi tetap bekerja meskipun ada isu ijazah palsu" -> POSITIF (memuji)
        - "tuduhan ijazah palsu adalah fitnah" -> POSITIF (membela)
        
        Args:
            text: Lowercased text
            analysis: Analysis dict
            
        Returns:
            Dict with defender context info, or None
        """
        # =====================================================================
        # STEP 1: Check for CONCESSIVE structures first
        # "meskipun", "walaupun", "walau", "biarpun" + ijazah palsu
        # These indicate the speaker is DEFENDING by showing resilience
        # =====================================================================
        concessive_result = self._check_concessive_structure(text)
        if concessive_result is not None:
            return concessive_result
        
        # =====================================================================
        # STEP 2: Check for positive framing words
        # Words that indicate the speaker views the subject positively
        # =====================================================================
        positive_framing_result = self._check_positive_framing(text)
        if positive_framing_result is not None:
            return positive_framing_result
        
        # =====================================================================
        # STEP 3: Check for defender words (hoax, fitnah, dll)
        # =====================================================================
        # Check if text contains accusation keywords (ijazah palsu, dll)
        has_accusation = ('ijazah' in text and 'palsu' in text) or \
                        ('gelar' in text and 'palsu' in text) or \
                        ('dokumen' in text and 'palsu' in text)
        
        if not has_accusation:
            return None
        
        # Defender words that indicate the speaker is defending
        defender_words = {
            'hoax': 0.92, 
            'hoaks': 0.92, 
            'fitnah': 0.90,
            'bohong': 0.85,
            'tidak benar': 0.88,
            'tidak berdasar': 0.88,
            'tanpa bukti': 0.85,
            'tidak terbukti': 0.88,
            'rumor': 0.80,
            'gosip': 0.80,
            'akal-akalan': 0.85,
            'karangan': 0.85,
            'rekayasa': 0.85,
            'isu': 0.70,  # Lower confidence, needs other positive words
        }
        
        # Check for defender words
        for defender_word, confidence in defender_words.items():
            if defender_word in text:
                # For weaker defender words like "rumor", "isu", check for positive context
                if confidence < 0.85:
                    if not self._has_positive_context(text):
                        continue
                    confidence = 0.85  # Boost confidence if positive context exists
                
                return {
                    'matched_keywords': ['ijazah', 'palsu', defender_word],
                    'has_negation': False,
                    'sentiment': 'positif',
                    'confidence': confidence,
                    'description': f'Membela dengan kata "{defender_word}"'
                }
        
        # Check for specific defending phrases
        defending_phrases = [
            ('tuduhan', 'tidak benar'),
            ('tuduhan', 'salah'),
            ('isu', 'tidak benar'),
            ('isu', 'hoax'),
            ('isu', 'hoaks'),
            ('tidak', 'merusak'),
            ('tidak', 'mempengaruhi'),
            ('tetap', 'kredibel'),
            ('tetap', 'baik'),
        ]
        
        for phrase1, phrase2 in defending_phrases:
            if phrase1 in text and phrase2 in text:
                return {
                    'matched_keywords': [phrase1, phrase2],
                    'has_negation': False,
                    'sentiment': 'positif',
                    'confidence': 0.85,
                    'description': f'Membela dengan frasa "{phrase1} ... {phrase2}"'
                }
        
        return None
    
    def _check_concessive_structure(self, text: str) -> Optional[Dict]:
        """
        Check for concessive clause structures that indicate positive sentiment
        despite mentioning negative topics.
        
        Pattern: [POSITIVE MAIN CLAUSE] + [meskipun/walaupun] + [negative subordinate]
        
        Examples:
        - "Jokowi tetap fokus bekerja meskipun ada isu ijazah palsu"
        - "walaupun banyak rumor, Jokowi tetap dicintai rakyat"
        
        Args:
            text: Lowercased text
            
        Returns:
            Dict with concessive context info, or None
        """
        # Concessive conjunctions
        concessive_words = ['meskipun', 'walaupun', 'walau', 'biarpun', 'kendati', 
                          'sekalipun', 'meski', 'although', 'despite', 'even though']
        
        # Check if any concessive word is present
        has_concessive = any(cw in text for cw in concessive_words)
        
        if not has_concessive:
            return None
        
        # Check if text mentions ijazah palsu (the negative topic)
        has_negative_topic = ('ijazah' in text and 'palsu' in text) or \
                            'rumor' in text or 'isu' in text or 'tuduhan' in text
        
        if not has_negative_topic:
            return None
        
        # Check for positive words in the main clause
        positive_indicators = [
            'tetap', 'terus', 'tetep',  # Persistence
            'fokus', 'bekerja', 'kerja',  # Work ethic
            'dicintai', 'didukung', 'dipercaya',  # Public support
            'berhasil', 'sukses', 'prestasi',  # Achievement
            'baik', 'bagus', 'hebat',  # Quality
            'kuat', 'tangguh', 'tegar',  # Strength
            'bangsa', 'rakyat', 'negara',  # Service to nation
            'profesional', 'dedikasi',  # Professionalism
        ]
        
        has_positive = any(pw in text for pw in positive_indicators)
        
        if has_positive:
            # This is a positive sentence with concessive structure
            # The speaker is PRAISING despite acknowledging negative rumors
            return {
                'matched_keywords': ['concessive_structure', 'positive_main_clause'],
                'has_negation': False,
                'sentiment': 'positif',
                'confidence': 0.88,
                'description': 'Memuji dengan struktur konsesif (tetap positif meskipun ada isu negatif)'
            }
        
        return None
    
    def _check_positive_framing(self, text: str) -> Optional[Dict]:
        """
        Check if the text frames the subject positively, even when mentioning
        negative topics like "ijazah palsu".
        
        Positive framing indicators:
        - Praise words: hebat, bagus, baik, luar biasa
        - Support words: dukung, percaya, cinta, bangga
        - Achievement words: berhasil, sukses, prestasi
        
        Args:
            text: Lowercased text
            
        Returns:
            Dict with positive framing info, or None
        """
        # Only apply if text mentions ijazah palsu
        has_accusation = ('ijazah' in text and 'palsu' in text)
        
        if not has_accusation:
            return None
        
        # Strong positive framing words (high confidence)
        strong_positive = [
            'tetap fokus', 'tetap bekerja', 'tetap berjuang',
            'terus bekerja', 'terus berjuang', 'terus melayani',
            'sangat baik', 'sangat bagus', 'sangat hebat',
            'luar biasa', 'membanggakan', 'inspiratif',
            'dicintai rakyat', 'didukung rakyat', 'dipercaya rakyat',
            'untuk bangsa', 'untuk rakyat', 'untuk negara',
            'pemimpin hebat', 'pemimpin baik', 'presiden baik',
        ]
        
        for phrase in strong_positive:
            if phrase in text:
                return {
                    'matched_keywords': ['positive_framing', phrase],
                    'has_negation': False,
                    'sentiment': 'positif',
                    'confidence': 0.90,
                    'description': f'Memuji dengan frasa positif "{phrase}"'
                }
        
        # Medium positive words (need multiple or context)
        medium_positive = ['tetap', 'terus', 'fokus', 'bekerja', 'dedikasi', 
                          'bangsa', 'rakyat', 'melayani', 'berjuang']
        
        positive_count = sum(1 for pw in medium_positive if pw in text)
        
        if positive_count >= 2:
            return {
                'matched_keywords': ['positive_framing', 'multiple_positive_words'],
                'has_negation': False,
                'sentiment': 'positif',
                'confidence': 0.85,
                'description': f'Memuji dengan {positive_count} kata positif'
            }
        
        return None
    
    def _has_positive_context(self, text: str) -> bool:
        """
        Check if text has overall positive context/framing.
        Used to validate weak defender words like "rumor", "isu".
        
        Args:
            text: Lowercased text
            
        Returns:
            True if positive context detected
        """
        positive_words = [
            'tetap', 'terus', 'fokus', 'bekerja', 'baik', 'bagus', 
            'hebat', 'bangsa', 'rakyat', 'dicintai', 'didukung',
            'berhasil', 'sukses', 'prestasi', 'dedikasi', 'profesional'
        ]
        
        return any(pw in text for pw in positive_words)
    
    def _is_negation_near_keywords(
        self, 
        text: str, 
        keywords: List[str], 
        analysis: Dict
    ) -> bool:
        """
        Check if any negation word is actually NEAR (within window) the pattern keywords.
        
        This prevents false positives like:
        "ijazah palsu ... tanpa penyelesaian" 
        where "tanpa" negates "penyelesaian", NOT "palsu"
        
        Also handles:
        "saya tidak percaya, ijazahnya palsu" - comma breaks scope
        "tanpa bukti, tuduhan ijazah palsu" - comma breaks scope
        
        Args:
            text: Lowercased text
            keywords: Pattern keywords to check proximity to
            analysis: Analysis result containing negation scopes
            
        Returns:
            True if negation is near keywords, False otherwise
        """
        words = text.split()
        
        # Find positions of all keywords in text
        keyword_positions = []
        for i, word in enumerate(words):
            # Clean word from punctuation for matching
            clean_word = word.lower().strip('.,;:!?()[]{}"\'-')
            for kw in keywords:
                # Check if keyword matches
                if kw.lower() == clean_word or kw.lower() in clean_word or clean_word in kw.lower():
                    keyword_positions.append(i)
                    break
        
        if not keyword_positions:
            return False
        
        # Get the range of keyword positions
        min_kw_pos = min(keyword_positions)
        max_kw_pos = max(keyword_positions)
        
        # Check each negation word
        for i, word in enumerate(words):
            clean_word = word.lower().strip('.,;:!?()[]{}"\'-')
            
            if clean_word in self.lexicon.negation_words:
                # Found a negation - check if it affects the keywords
                if self._negation_affects_keywords_v2(words, i, min_kw_pos, max_kw_pos):
                    return True
        
        return False
    
    def _negation_affects_keywords_v2(
        self, 
        words: List[str], 
        negation_pos: int, 
        min_kw_pos: int,
        max_kw_pos: int
    ) -> bool:
        """
        Verify that a negation at given position actually affects the keywords.
        
        Rules:
        1. Negation must be BEFORE the keywords (or between them)
        2. There should be no scope-breaking punctuation between them
        3. Distance should be reasonable (max 3 words before first keyword)
        
        Args:
            words: List of words in text
            negation_pos: Position of negation word
            min_kw_pos: Position of first keyword
            max_kw_pos: Position of last keyword
            
        Returns:
            True if negation affects keywords
        """
        # Case 1: Negation is AFTER all keywords - doesn't affect them
        if negation_pos > max_kw_pos:
            return False
        
        # Case 2: Negation is BEFORE keywords
        if negation_pos < min_kw_pos:
            distance = min_kw_pos - negation_pos
            
            # Must be within 3 words before the keyword
            if distance > 3:
                return False
            
            # Check for scope breakers between negation and first keyword
            for i in range(negation_pos + 1, min_kw_pos):
                if i < len(words):
                    word = words[i]
                    # Check if word contains scope-breaking punctuation
                    if ',' in word or ';' in word or '.' in word:
                        return False
                    # Check for scope-breaking words
                    clean_word = word.lower().strip('.,;:!?')
                    if clean_word in {'tetapi', 'tapi', 'namun', 'akan', 'bahwa', 'karena'}:
                        return False
            
            return True
        
        # Case 3: Negation is BETWEEN keywords - affects them
        if min_kw_pos <= negation_pos <= max_kw_pos:
            return True
        
        return False
    
    def _create_context_probabilities(
        self,
        sentiment: str,
        confidence: float,
        available_labels: List[str]
    ) -> Dict[str, float]:
        """
        Create probability distribution based on context pattern result.
        """
        probabilities = {}
        remaining = 1.0 - confidence
        other_labels = [l for l in available_labels if sentiment.lower() not in l.lower()]
        
        for label in available_labels:
            if sentiment.lower() in label.lower():
                probabilities[label] = confidence
            else:
                # Distribute remaining probability evenly
                probabilities[label] = remaining / len(other_labels) if other_labels else 0.0
        
        return probabilities
    
    def _calculate_flip_decision(
        self,
        analysis: Dict,
        prediction: str,
        probabilities: Dict[str, float],
        available_labels: List[str]
    ) -> Tuple[float, bool]:
        """
        Menghitung apakah harus flip sentimen dan confidence-nya.
        
        Returns:
            Tuple[flip_confidence, should_flip]
        """
        # Jika tidak ada negasi, tidak perlu flip
        if not analysis['has_negation']:
            return (0.0, False)
        
        # Hitung berbagai faktor
        factors = {}
        
        # Factor 1: Keberadaan negasi
        negation_count = analysis['negation_count']
        # Genap = cancel out, Ganjil = aktif
        effective_negations = negation_count % 2
        factors['negation_presence'] = 1.0 if effective_negations > 0 else 0.0
        
        # Factor 2: Apakah sentiment words terpengaruh negasi
        sentiment_words = analysis['sentiment_words']
        if sentiment_words:
            negated_sentiment_words = sum(1 for sw in sentiment_words if sw.is_negated)
            factors['sentiment_word_negation'] = negated_sentiment_words / len(sentiment_words)
        else:
            factors['sentiment_word_negation'] = 0.0
        
        # Factor 3: Perbedaan score setelah mempertimbangkan negasi
        pos_score = analysis['positive_score']
        neg_score = analysis['negative_score']
        total_score = pos_score + neg_score
        
        if total_score > 0:
            # Cek apakah score analysis berlawanan dengan prediksi
            analysis_sentiment = 'positif' if pos_score > neg_score else 'negatif'
            prediction_lower = prediction.lower()
            
            if 'positif' in prediction_lower and analysis_sentiment == 'negatif':
                factors['score_difference'] = abs(neg_score - pos_score) / total_score
            elif 'negatif' in prediction_lower and analysis_sentiment == 'positif':
                factors['score_difference'] = abs(pos_score - neg_score) / total_score
            else:
                factors['score_difference'] = 0.0
        else:
            factors['score_difference'] = 0.0
        
        # Hitung weighted confidence
        flip_confidence = sum(
            factors[key] * self.weights[key] 
            for key in factors
        )
        
        # Normalisasi ke 0-1
        flip_confidence = min(1.0, max(0.0, flip_confidence))
        
        # Keputusan flip
        should_flip = flip_confidence >= self.flip_confidence_threshold
        
        # Tambahan: Cek apakah prediksi netral - jika ya, pertimbangkan untuk tidak flip
        if 'netral' in prediction.lower():
            # Untuk netral, perlu confidence lebih tinggi untuk flip
            should_flip = flip_confidence >= (self.flip_confidence_threshold + 0.2)
        
        return (flip_confidence, should_flip)
    
    def _flip_sentiment(
        self,
        original_prediction: str,
        original_probabilities: Dict[str, float],
        available_labels: List[str],
        flip_confidence: float
    ) -> Tuple[str, Dict[str, float]]:
        """
        Membalik sentimen dari positif ke negatif atau sebaliknya.
        
        Returns:
            Tuple[new_prediction, adjusted_probabilities]
        """
        # Identifikasi label positif dan negatif
        positive_label = None
        negative_label = None
        neutral_label = None
        
        for label in available_labels:
            label_lower = label.lower()
            if 'positif' in label_lower or 'positive' in label_lower:
                positive_label = label
            elif 'negatif' in label_lower or 'negative' in label_lower:
                negative_label = label
            elif 'netral' in label_lower or 'neutral' in label_lower:
                neutral_label = label
        
        # Tentukan prediksi baru
        original_lower = original_prediction.lower()
        new_prediction = original_prediction
        
        if 'positif' in original_lower or 'positive' in original_lower:
            if negative_label:
                new_prediction = negative_label
        elif 'negatif' in original_lower or 'negative' in original_lower:
            if positive_label:
                new_prediction = positive_label
        # Netral tetap netral (atau bisa diubah berdasarkan analisis lebih lanjut)
        
        # Adjust probabilities
        adjusted_probabilities = self._adjust_probabilities(
            original_probabilities,
            positive_label,
            negative_label,
            neutral_label,
            flip_confidence
        )
        
        return (new_prediction, adjusted_probabilities)
    
    def _adjust_probabilities(
        self,
        original_probs: Dict[str, float],
        positive_label: Optional[str],
        negative_label: Optional[str],
        neutral_label: Optional[str],
        flip_confidence: float
    ) -> Dict[str, float]:
        """
        Menyesuaikan probabilitas berdasarkan flip confidence.
        """
        adjusted = original_probs.copy()
        
        if positive_label and negative_label:
            # Swap probabilitas positif dan negatif dengan mempertimbangkan confidence
            pos_prob = original_probs.get(positive_label, 0.0)
            neg_prob = original_probs.get(negative_label, 0.0)
            
            # Interpolasi berdasarkan confidence
            new_pos_prob = pos_prob * (1 - flip_confidence) + neg_prob * flip_confidence
            new_neg_prob = neg_prob * (1 - flip_confidence) + pos_prob * flip_confidence
            
            adjusted[positive_label] = new_pos_prob
            adjusted[negative_label] = new_neg_prob
        
        # Normalisasi agar total = 1
        total = sum(adjusted.values())
        if total > 0:
            adjusted = {k: v / total for k, v in adjusted.items()}
        
        return adjusted
    
    def _generate_explanation(
        self,
        analysis: Dict,
        should_flip: bool,
        flip_confidence: float,
        original_prediction: str,
        final_prediction: str
    ) -> str:
        """
        Generate penjelasan tentang keputusan flip.
        """
        explanations = []
        
        # Info negasi
        negation_count = analysis['negation_count']
        if negation_count > 0:
            negation_words = [scope.negation_word for scope in analysis['negation_scopes']]
            explanations.append(
                f"Terdeteksi {negation_count} kata negasi: {', '.join(negation_words)}"
            )
        
        # Info sentiment words yang terpengaruh
        sentiment_words = analysis['sentiment_words']
        negated_words = [sw for sw in sentiment_words if sw.is_negated]
        if negated_words:
            words_info = [f"'{sw.word}' ({sw.polarity.value})" for sw in negated_words]
            explanations.append(
                f"Kata sentimen yang dinegasi: {', '.join(words_info)}"
            )
        
        # Info keputusan
        if should_flip:
            explanations.append(
                f"Sentimen dibalik dari '{original_prediction}' menjadi '{final_prediction}' "
                f"dengan confidence {flip_confidence:.2%}"
            )
        else:
            if negation_count > 0:
                explanations.append(
                    f"Meskipun ada negasi, sentimen tidak dibalik karena confidence rendah ({flip_confidence:.2%})"
                )
            else:
                explanations.append("Tidak ada negasi yang terdeteksi, sentimen tidak berubah")
        
        return " | ".join(explanations)
    
    def get_detailed_analysis(self, text: str, preprocessed_text: str) -> Dict:
        """
        Mendapatkan analisis detail tanpa prediksi model.
        Berguna untuk debugging atau visualisasi.
        """
        analysis = self.analyzer.analyze_text(preprocessed_text)
        
        return {
            'original_text': text,
            'preprocessed_text': preprocessed_text,
            'words': analysis['words'],
            'negation_count': analysis['negation_count'],
            'has_negation': analysis['has_negation'],
            'negation_details': [
                {
                    'negation_word': scope.negation_word,
                    'position': scope.negation_index,
                    'affected_words': scope.affected_words,
                    'scope_range': (scope.scope_start, scope.scope_end)
                }
                for scope in analysis['negation_scopes']
            ],
            'sentiment_words': [
                {
                    'word': sw.word,
                    'polarity': sw.polarity.value if sw.polarity else None,
                    'strength': sw.strength,
                    'is_negated': sw.is_negated,
                    'effective_polarity': (
                        ('negatif' if sw.polarity == SentimentPolarity.POSITIVE else 'positif')
                        if sw.is_negated else sw.polarity.value
                    ) if sw.polarity else None
                }
                for sw in analysis['sentiment_words']
            ],
            'scores': {
                'positive': analysis['positive_score'],
                'negative': analysis['negative_score'],
                'dominant': 'positive' if analysis['positive_score'] > analysis['negative_score'] else 'negative'
            }
        }


# =============================================================================
# INTEGRATION FUNCTION - Fungsi yang akan dipanggil dari app.py
# =============================================================================

# Global instance
_negation_handler = None

def get_negation_handler() -> NegationHandler:
    """Mendapatkan singleton instance dari NegationHandler"""
    global _negation_handler
    if _negation_handler is None:
        _negation_handler = NegationHandler()
    return _negation_handler


def analyze_with_negation(
    text: str,
    preprocessed_text: str,
    model_prediction: str,
    model_probabilities: Dict[str, float],
    model_classes: List[str]
) -> NegationAnalysisResult:
    """
    Fungsi utama untuk menganalisis teks dengan penanganan negasi.
    
    Args:
        text: Teks asli dari user
        preprocessed_text: Teks setelah preprocessing
        model_prediction: Hasil prediksi dari model Naive Bayes
        model_probabilities: Dictionary probabilitas untuk setiap class
        model_classes: List class/label yang tersedia
        
    Returns:
        NegationAnalysisResult dengan prediksi yang sudah disesuaikan
    """
    handler = get_negation_handler()
    return handler.analyze_and_adjust(
        text=text,
        preprocessed_text=preprocessed_text,
        model_prediction=model_prediction,
        model_probabilities=model_probabilities,
        available_labels=model_classes
    )


def get_text_analysis(text: str, preprocessed_text: str) -> Dict:
    """
    Mendapatkan analisis detail dari teks (untuk debugging/visualisasi).
    
    Args:
        text: Teks asli
        preprocessed_text: Teks setelah preprocessing
        
    Returns:
        Dictionary berisi analisis detail
    """
    handler = get_negation_handler()
    return handler.get_detailed_analysis(text, preprocessed_text)


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    # Test cases
    test_cases = [
        {
            'text': "jokowi ijazahnya palsu",
            'expected': "negatif"
        },
        {
            'text': "jokowi ijazahnya tidak palsu",
            'expected': "positif"
        },
        {
            'text': "produk ini bagus",
            'expected': "positif"
        },
        {
            'text': "produk ini tidak bagus",
            'expected': "negatif"
        },
        {
            'text': "produk ini tidak tidak bagus",  # double negation
            'expected': "positif"
        },
        {
            'text': "makanan ini sangat tidak enak",
            'expected': "negatif"
        },
        {
            'text': "pelayanan buruk",
            'expected': "negatif"
        },
        {
            'text': "pelayanan tidak buruk",
            'expected': "positif"
        },
        {
            'text': "saya bukan tidak suka, tapi kurang tertarik",
            'expected': "netral/negatif"
        },
        {
            'text': "ijazahnya asli bukan palsu",
            'expected': "positif"
        },
    ]
    
    print("="*80)
    print("NEGATION HANDLER TEST")
    print("="*80)
    
    handler = NegationHandler()
    
    for i, test in enumerate(test_cases, 1):
        text = test['text']
        expected = test['expected']
        
        print(f"\nTest {i}:")
        print(f"  Input: {text}")
        print(f"  Expected: {expected}")
        
        # Get detailed analysis
        analysis = handler.get_detailed_analysis(text, text.lower())
        
        print(f"  Negation count: {analysis['negation_count']}")
        print(f"  Has negation: {analysis['has_negation']}")
        
        if analysis['negation_details']:
            for neg in analysis['negation_details']:
                print(f"    - '{neg['negation_word']}' affects: {neg['affected_words']}")
        
        if analysis['sentiment_words']:
            print(f"  Sentiment words:")
            for sw in analysis['sentiment_words']:
                eff_pol = sw['effective_polarity'] or 'unknown'
                neg_status = " (NEGATED)" if sw['is_negated'] else ""
                print(f"    - '{sw['word']}': {sw['polarity']} -> {eff_pol}{neg_status}")
        
        print(f"  Scores: pos={analysis['scores']['positive']:.2f}, neg={analysis['scores']['negative']:.2f}")
        print(f"  Dominant: {analysis['scores']['dominant']}")
        print("-"*80)