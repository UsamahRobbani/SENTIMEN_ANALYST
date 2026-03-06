"""
Template HTML untuk Aplikasi Analisis Sentimen
==============================================
Versi yang diperbarui dengan template untuk Negation Handler

Features:
- Template dasar (header, footer, info boxes)
- Template untuk hasil klasifikasi
- Template untuk analisis negasi (BARU)
- Template untuk tampilan detail negation scope (BARU)
"""

# ============================================================================
# HEADER DAN SUBTITLE
# ============================================================================

MAIN_HEADER = '<h1 class="main-header">ANALISIS SENTIMEN NAIVE BAYES</h1>'

SUBTITLE = """
<div style='text-align: center; color: #718096; font-size: 1.2rem; margin-bottom: 2rem;'>
    <p>Aplikasi Machine Learning untuk Analisis Sentimen dengan Algoritma Naive Bayes, TF-IDF & Negation Handler</p>
</div>
"""

# ============================================================================
# INFO BOX
# ============================================================================

def tips_box(content):
    """Box tips dengan background gradient"""
    return f"""
    <div style='background: linear-gradient(135deg, #e0c3fc 0%, #8ec5fc 100%); 
                padding: 1.5rem; border-radius: 15px; margin-bottom: 2rem;'>
        <p style='margin: 0; color: black; font-weight: 500;'>
            💡 <strong>Tips:</strong> {content}
        </p>
    </div>
    """

def warning_box(content):
    """Box peringatan"""
    return f"""
    <div style='background: linear-gradient(135deg, #fff3cd 0%, #ffeeba 100%); 
                padding: 1rem; border-radius: 10px; margin-bottom: 1rem; border-left: 5px solid #ffc107;'>
        <p style='margin: 0; color: #856404; font-weight: 500;'>
            ⚠️ <strong>Penting:</strong> {content}
        </p>
    </div>
    """

def success_box(title, content):
    """Box sukses"""
    return f"""
    <div style='background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%); 
                padding: 1.5rem; border-radius: 15px; border-left: 5px solid #28a745;'>
        <p style='margin: 0; color: #155724; font-weight: 500;'>
            ✅ <strong>{title}</strong><br><br>
            {content}
        </p>
    </div>
    """

def info_box(content):
    """Box informasi umum"""
    return f"""
    <div style='background: linear-gradient(135deg, #e0c3fc 0%, #8ec5fc 100%); 
                padding: 1rem; border-radius: 10px; margin-bottom: 1rem;'>
        <p style='margin: 0; color: black; font-size: 0.9rem;'>
            {content}
        </p>
    </div>
    """

# ============================================================================
# TAMPILAN TEKS
# ============================================================================

def original_text_box(text):
    """Box teks asli"""
    return f"""
    <div style='background: #f8f9fa; padding: 1.5rem; border-radius: 15px; 
                margin-bottom: 1rem; border-left: 5px solid #667eea;'>
        <p style='margin: 0; color: #2d3748; font-size: 1rem;'>
            <strong>📝 Teks Asli:</strong><br><br>
            <em>"{text}"</em>
        </p>
    </div>
    """

def preprocessed_text_box(text):
    """Box teks setelah preprocessing"""
    return f"""
    <div style='background: #e8f5e9; padding: 1.5rem; border-radius: 15px; 
                margin-bottom: 2rem; border-left: 5px solid #4caf50;'>
        <p style='margin: 0; color: #2d3748; font-size: 1rem;'>
            <strong>🔧 Setelah Preprocessing:</strong><br><br>
            <em>"{text}"</em>
        </p>
    </div>
    """

def expandable_text_box(title, text, box_type="original"):
    """Box teks yang dapat diperluas"""
    max_preview_length = 150
    truncated = text[:max_preview_length] + "..." if len(text) > max_preview_length else text
    char_count = len(text)
    
    if box_type == "original":
        icon = "📝"
        bg_gradient = "linear-gradient(135deg, #e0e7ff 0%, #c7d2fe 100%)"
        border_color = "#6366f1"
    else:
        icon = "🔧"
        bg_gradient = "linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%)"
        border_color = "#10b981"
    
    return f"""
    <div class="expandable-text-container">
        <div class="expandable-text-box" style="
            background: {bg_gradient};
            border-radius: 12px;
            padding: 15px 20px;
            border-left: 5px solid {border_color};
            margin-bottom: 5px;
        ">
            <div style="
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 10px;
            ">
                <span style="
                    font-weight: 600;
                    color: #1e293b;
                    font-size: 14px;
                ">{icon} {title}</span>
                <span style="
                    font-size: 12px;
                    color: #64748b;
                    background: rgba(255,255,255,0.7);
                    padding: 4px 10px;
                    border-radius: 20px;
                ">📖 {char_count} karakter</span>
            </div>
            <div style="
                color: #374151;
                font-size: 14px;
                line-height: 1.6;
                overflow: hidden;
                text-overflow: ellipsis;
                white-space: nowrap;
            ">{truncated}</div>
        </div>
    </div>
    """

# ============================================================================
# KARTU HASIL
# ============================================================================

def accuracy_card(title, value, gradient):
    """Kartu akurasi"""
    return f"""
    <div style='background: {gradient}; 
                padding: 2rem; border-radius: 15px; color: white; text-align: center;'>
        <div style='font-size: 1rem; opacity: 0.9;'>{title}</div>
        <div style='font-size: 2.5rem; font-weight: 700;'>{value:.2f}%</div>
    </div>
    """

def status_card(diff, status, color):
    """Kartu status"""
    return f"""
    <div style='background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); 
                padding: 2rem; border-radius: 15px; text-align: center;
                border: 3px solid {color};'>
        <div style='font-size: 1rem; color: #4a5568;'>Selisih Akurasi</div>
        <div style='font-size: 2rem; font-weight: 700; color: {color};'>{abs(diff):.2f}%</div>
        <div style='font-size: 0.9rem; color: {color}; margin-top: 0.5rem;'>{status}</div>
    </div>
    """

def probability_card(label, prob, emoji, is_highest=False):
    """Kartu probabilitas"""
    if is_highest:
        bg_color = "linear-gradient(135deg, #10b981 0%, #059669 100%)"
        border_color = "#10b981"
        text_color = "white"
    else:
        bg_color = "linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%)"
        border_color = "#e2e8f0"
        text_color = "#4a5568"
    
    return f"""
    <div style='background: {bg_color}; padding: 2rem; border-radius: 15px; 
                text-align: center; box-shadow: 0 5px 20px rgba(0,0,0,0.1);
                border: 3px solid {border_color};
                transition: transform 0.3s ease;'>
        <div style='font-size: 2.5rem; margin-bottom: 0.5rem;'>{emoji}</div>
        <div style='font-size: 1.2rem; font-weight: 600; color: {text_color}; 
                    text-transform: uppercase; margin-bottom: 1rem;'>
            {label}
        </div>
        <div style='font-size: 2.5rem; font-weight: 700; color: {"white" if is_highest else "#667eea"};'>
            {prob*100:.2f}%
        </div>
    </div>
    """

def prediction_result_card(prediction, probability, emoji, gradient):
    """Kartu hasil prediksi"""
    return f"""
    <div style='background: {gradient}; 
                padding: 3rem; border-radius: 20px; color: white; text-align: center;
                box-shadow: 0 15px 40px rgba(0,0,0,0.2); margin: 2rem 0;'>
        <div style='font-size: 4rem; margin-bottom: 1rem;'>{emoji}</div>
        <div style='font-size: 1.2rem; font-weight: 400; opacity: 0.9; margin-bottom: 0.5rem;'>
            Teks terdeteksi sebagai sentimen:
        </div>
        <div style='font-size: 3rem; font-weight: 700; text-transform: uppercase; 
                    letter-spacing: 3px; margin-bottom: 1rem;'>
            {prediction}
        </div>
        <div style='font-size: 1.5rem; font-weight: 500; opacity: 0.95;'>
            dengan tingkat kepercayaan <strong>{probability*100:.2f}%</strong>
        </div>
    </div>
    """

# ============================================================================
# TEMPLATE NEGATION HANDLER (BARU)
# ============================================================================

def negation_analysis_box(negation_result):
    """
    Box untuk menampilkan hasil analisis negasi.
    
    Args:
        negation_result: NegationAnalysisResult dari negation_handler
    """
    # Determine colors based on flip
    if negation_result.should_flip:
        header_bg = "linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%)"
        header_text = "🔄 SENTIMEN DIBALIK OLEH NEGASI"
    else:
        header_bg = "linear-gradient(135deg, #34d399 0%, #10b981 100%)"
        header_text = "✓ SENTIMEN TIDAK BERUBAH"
    
    # Build negation details
    negation_details = ""
    if negation_result.negation_count > 0:
        negation_words = [scope.negation_word for scope in negation_result.detected_negations]
        negation_details = f"""
        <div style='margin-top: 1rem; padding: 1rem; background: rgba(0,0,0,0.05); border-radius: 10px;'>
            <strong>🔍 Kata Negasi Terdeteksi ({negation_result.negation_count}):</strong><br>
            <span style='color: #dc2626; font-weight: 600;'>{', '.join(negation_words)}</span>
        </div>
        """
    
    # Build sentiment words details
    sentiment_details = ""
    if negation_result.sentiment_words:
        words_html = []
        for sw in negation_result.sentiment_words:
            if sw.is_negated:
                words_html.append(f'<span style="color: #dc2626; text-decoration: line-through;">{sw.word}</span>')
            else:
                color = "#10b981" if sw.polarity.value == "positif" else "#ef4444" if sw.polarity.value == "negatif" else "#6b7280"
                words_html.append(f'<span style="color: {color};">{sw.word}</span>')
        
        sentiment_details = f"""
        <div style='margin-top: 1rem; padding: 1rem; background: rgba(0,0,0,0.05); border-radius: 10px;'>
            <strong>💬 Kata Sentimen:</strong><br>
            {' | '.join(words_html)}
        </div>
        """
    
    return f"""
    <div style='background: white; border-radius: 15px; overflow: hidden; 
                box-shadow: 0 10px 30px rgba(0,0,0,0.1); margin: 1.5rem 0;'>
        <div style='background: {header_bg}; padding: 1rem 1.5rem; color: white;'>
            <strong style='font-size: 1.1rem;'>{header_text}</strong>
        </div>
        <div style='padding: 1.5rem;'>
            <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 1rem;'>
                <div style='padding: 1rem; background: #fef3c7; border-radius: 10px;'>
                    <small style='color: #92400e;'>Prediksi Model Awal</small>
                    <div style='font-size: 1.3rem; font-weight: 700; color: #92400e;'>
                        {negation_result.original_prediction.upper()}
                    </div>
                </div>
                <div style='padding: 1rem; background: #d1fae5; border-radius: 10px;'>
                    <small style='color: #065f46;'>Prediksi Final</small>
                    <div style='font-size: 1.3rem; font-weight: 700; color: #065f46;'>
                        {negation_result.final_prediction.upper()}
                    </div>
                </div>
            </div>
            {negation_details}
            {sentiment_details}
            <div style='margin-top: 1rem; padding: 1rem; background: #f0f9ff; border-radius: 10px; border-left: 4px solid #0ea5e9;'>
                <strong>📋 Penjelasan:</strong><br>
                <span style='font-size: 0.9rem; color: #0369a1;'>{negation_result.explanation}</span>
            </div>
        </div>
    </div>
    """

def negation_scope_visualization(negation_result):
    """
    Visualisasi scope negasi dalam teks.
    
    Args:
        negation_result: NegationAnalysisResult dari negation_handler
    """
    if not negation_result.detected_negations:
        return ""
    
    scopes_html = []
    for i, scope in enumerate(negation_result.detected_negations):
        affected = ", ".join(scope.affected_words) if scope.affected_words else "(tidak ada)"
        scopes_html.append(f"""
        <div style='padding: 1rem; background: #fef2f2; border-radius: 10px; margin-bottom: 0.5rem;
                    border-left: 4px solid #ef4444;'>
            <div style='font-weight: 600; color: #991b1b;'>
                🚫 Negasi #{i+1}: "{scope.negation_word}"
            </div>
            <div style='font-size: 0.9rem; color: #7f1d1d; margin-top: 0.5rem;'>
                <strong>Posisi:</strong> kata ke-{scope.negation_index + 1}<br>
                <strong>Kata yang terkena:</strong> {affected}
            </div>
        </div>
        """)
    
    return f"""
    <div style='background: white; border-radius: 15px; padding: 1.5rem;
                box-shadow: 0 5px 15px rgba(0,0,0,0.05); margin: 1rem 0;'>
        <h4 style='margin: 0 0 1rem 0; color: #1e293b;'>🔬 Detail Scope Negasi</h4>
        {''.join(scopes_html)}
    </div>
    """

def negation_toggle_info():
    """Info box untuk toggle negation handler"""
    return """
    <div style='background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
                padding: 1rem; border-radius: 10px; margin-bottom: 1.5rem;
                border-left: 5px solid #f59e0b;'>
        <p style='margin: 0; color: #92400e; font-size: 0.95rem;'>
            <strong>⚡ Negation Handler</strong><br>
            Fitur ini menganalisis konteks negasi dalam teks untuk meningkatkan akurasi prediksi sentimen.
            Ketika diaktifkan, sistem akan mendeteksi kata-kata negasi dan menyesuaikan prediksi secara otomatis.
        </p>
    </div>
    """

def comparison_result_card(original_pred, adjusted_pred, is_different):
    """
    Kartu perbandingan hasil prediksi sebelum dan sesudah negation handling.
    """
    if is_different:
        icon = "🔄"
        title = "Prediksi Berubah"
        bg_color = "#fef3c7"
        border_color = "#f59e0b"
    else:
        icon = "✓"
        title = "Prediksi Sama"
        bg_color = "#d1fae5"
        border_color = "#10b981"
    
    return f"""
    <div style='background: {bg_color}; border: 2px solid {border_color};
                border-radius: 15px; padding: 1.5rem; margin: 1rem 0;'>
        <div style='text-align: center;'>
            <span style='font-size: 2rem;'>{icon}</span>
            <h4 style='margin: 0.5rem 0; color: #1e293b;'>{title}</h4>
            <div style='display: flex; justify-content: center; align-items: center; gap: 1rem; margin-top: 1rem;'>
                <div style='padding: 0.5rem 1rem; background: white; border-radius: 8px;'>
                    <small style='color: #6b7280;'>Model</small>
                    <div style='font-weight: 700;'>{original_pred}</div>
                </div>
                <span style='font-size: 1.5rem;'>→</span>
                <div style='padding: 0.5rem 1rem; background: white; border-radius: 8px;'>
                    <small style='color: #6b7280;'>Final</small>
                    <div style='font-weight: 700;'>{adjusted_pred}</div>
                </div>
            </div>
        </div>
    </div>
    """

# ============================================================================
# PERINGATAN MODEL BELUM DILATIH
# ============================================================================

MODEL_NOT_TRAINED_WARNING = """
<div style='background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%); 
            padding: 2rem; border-radius: 15px; text-align: center; margin: 2rem 0;'>
    <div style='font-size: 4rem; margin-bottom: 1rem;'>⚠️</div>
    <h3 style='color: #92400e; margin-bottom: 1rem;'>Model Belum Dilatih</h3>
    <p style='color: #78350f; font-size: 1.1rem;'>
        Silakan lakukan langkah-langkah berikut terlebih dahulu:
    </p>
</div>
"""

def step_instruction(step_number, title, description):
    """Instruksi langkah"""
    return f"""
    <div style='display: flex; align-items: center; margin-bottom: 1.5rem;'>
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    width: 40px; height: 40px; border-radius: 50%; display: flex; 
                    align-items: center; justify-content: center; color: white; 
                    font-weight: bold; margin-right: 1rem;'>{step_number}</div>
        <div style='color: #2d3748; font-size: 1.1rem;'>
            <strong>{title}</strong> - {description}
        </div>
    </div>
    """

STEPS_CONTAINER_START = """
<div style='background: white; padding: 2rem; border-radius: 15px; box-shadow: 0 5px 20px rgba(0,0,0,0.1);'>
"""

STEPS_CONTAINER_END = "</div>"

# ============================================================================
# FOOTER
# ============================================================================

FOOTER = """
<div class='footer'>
    <p style='margin: 0; font-size: 1rem;'>
        🎓 <strong>Analisis Sentimen dengan Naive Bayes, TF-IDF & Negation Handler</strong><br>
        <span style='font-size: 0.9rem; opacity: 0.8;'>⭐By Usamah Robbani Abdullah⭐</span>
    </p>
</div>
"""

# ============================================================================
# INFO TF-IDF
# ============================================================================

TFIDF_INFO = """
<div style='background: linear-gradient(135deg, #e0c3fc 0%, #8ec5fc 100%); 
            padding: 1rem; border-radius: 10px; margin-bottom: 1rem;'>
    <p style='margin: 0; color: black; font-size: 0.9rem;'>
        📌 <strong>Keterangan:</strong><br>
        • <strong>TF (Total)</strong> = Jumlah total kemunculan kata di seluruh dokumen<br>
        • <strong>DF</strong> = Jumlah dokumen yang mengandung kata tersebut<br>
        • <strong>IDF</strong> = Inverse Document Frequency<br>
        • <strong>TF-IDF (Rata-rata)</strong> = Rata-rata nilai TF-IDF dari seluruh dokumen
    </p>
</div>
"""

# ============================================================================
# NEGATION HANDLER INFO
# ============================================================================

NEGATION_HANDLER_INFO = """
<div style='background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%); 
            padding: 1.5rem; border-radius: 15px; margin-bottom: 2rem;
            border-left: 5px solid #f59e0b;'>
    <h4 style='margin: 0 0 1rem 0; color: #92400e;'>🔄 Tentang Negation Handler</h4>
    <p style='margin: 0; color: #78350f; font-size: 0.95rem;'>
        <strong>Negation Handler</strong> adalah modul lanjutan yang menganalisis konteks negasi dalam kalimat 
        untuk meningkatkan akurasi prediksi sentimen. Fitur utama:<br><br>
        • <strong>Multi-pattern Detection</strong>: Mendeteksi berbagai pola negasi dalam bahasa Indonesia<br>
        • <strong>Context-aware Analysis</strong>: Memahami konteks kalimat untuk menentukan sentimen<br>
        • <strong>Sentiment Flipping</strong>: Membalik sentimen secara otomatis jika diperlukan<br>
        • <strong>Neutral Detection</strong>: Mendeteksi kalimat netral berdasarkan indikator khusus<br>
        • <strong>Double Negation Handling</strong>: Menangani negasi ganda dengan tepat
    </p>
</div>
"""
