"""
Aplikasi Analisis Sentimen Naive Bayes dengan Negation Handler
==============================================================
Negation Handler berjalan otomatis di backend untuk meningkatkan akurasi.
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt

from preprocessing import (
    preprocess_text, 
    preprocess_text_light,
    remove_neg_marking,
    get_recommended_vectorizer_params, 
    get_tfidf_display_params,
    NEGATION_WORDS
)

from negation_handler import analyze_with_negation

from templates.html_templates import (
    MAIN_HEADER, SUBTITLE, FOOTER, TFIDF_INFO,
    MODEL_NOT_TRAINED_WARNING,
    STEPS_CONTAINER_START, STEPS_CONTAINER_END,
    tips_box, warning_box, success_box,
    original_text_box, preprocessed_text_box, accuracy_card,
    probability_card, prediction_result_card, step_instruction,
    expandable_text_box
)

# ============================================================================
# KONFIGURASI APLIKASI
# ============================================================================

def load_css():
    try:
        with open('static/css/styles.css', 'r') as f:
            css = f.read()
        st.markdown(f'<style>{css}</style>', unsafe_allow_html=True)
    except FileNotFoundError:
        pass

def init_session_state():
    defaults = {
        'df': None,
        'filename': None,
        'text_column': None,
        'label_column': None,
        'tfidf_results': None,
        'classification_results': None,
        'model': None,
        'vectorizer': None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

def configure_page():
    st.set_page_config(
        page_title="Analisis Sentimen Naive Bayes",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="collapsed"
    )

# ============================================================================
# TAB UPLOAD FILE
# ============================================================================

def render_upload_tab():
    st.markdown('<h2 class="page-header">📁 UNGGAH FILE</h2>', unsafe_allow_html=True)
    
    st.markdown(tips_box(
        "Unggah file CSV atau XLSX yang memiliki kolom untuk teks sentimen dan label sentimen "
        "(contoh: positif, negatif, netral)"
    ), unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "📂 Drag and drop file dataset atau klik untuk browse",
        type=['xlsx', 'csv'],
        help="Unggah file yang memiliki kolom teks sentimen dan label sentimen"
    )
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            
            st.session_state.df = df
            st.session_state.filename = uploaded_file.name
            
            st.success(f"✅ File berhasil diupload: **{uploaded_file.name}**")
            render_column_config(df, is_new_upload=True)
            
        except Exception as e:
            st.error(f"❌ Error membaca file: {str(e)}")
    else:
        if st.session_state.df is not None:
            df = st.session_state.df
            st.success(f"📁 File yang sedang digunakan: **{st.session_state.filename}**")
            render_column_config(df, is_new_upload=False)

def render_column_config(df, is_new_upload):
    st.markdown("---")
    st.markdown("### ⚙️ Konfigurasi Kolom untuk Klasifikasi")
    
    if is_new_upload:
        st.markdown(warning_box(
            "Pilih kolom yang sesuai untuk proses klasifikasi. "
            "Kolom yang dipilih di sini akan digunakan di halaman Klasifikasi Naive Bayes."
        ), unsafe_allow_html=True)
    
    columns_list = df.columns.tolist()
    
    if is_new_upload:
        default_text_index = 0
        default_label_index = 1 if len(columns_list) > 1 else 0
    else:
        default_text_index = columns_list.index(st.session_state.text_column) if st.session_state.text_column in columns_list else 0
        default_label_index = columns_list.index(st.session_state.label_column) if st.session_state.label_column in columns_list else (1 if len(columns_list) > 1 else 0)
    
    col1, col2 = st.columns(2)
    
    with col1:
        text_col = st.selectbox(
            "📝 Pilih kolom yang berisi TEKS SENTIMEN:",
            options=columns_list,
            index=default_text_index,
            key=f"text_col_{'new' if is_new_upload else 'existing'}",
            help="Pilih kolom yang berisi teks/kalimat yang akan dianalisis sentimennya"
        )
        st.session_state.text_column = text_col
    
    with col2:
        label_col = st.selectbox(
            "🏷️ Pilih kolom yang berisi LABEL SENTIMEN:",
            options=columns_list,
            index=default_label_index,
            key=f"label_col_{'new' if is_new_upload else 'existing'}",
            help="Pilih kolom yang berisi label (positif/negatif/netral)"
        )
        st.session_state.label_column = label_col
    
    if text_col and label_col:
        render_data_preview(df, text_col, label_col)

def render_data_preview(df, text_col, label_col):
    st.markdown("---")
    st.markdown("### 👁️ Preview Kolom yang Dipilih")
    
    preview_df = df[[text_col, label_col]].copy()
    preview_df.columns = [f"Teks ({text_col})", f"Label ({label_col})"]
    st.dataframe(preview_df, use_container_width=True, height=400)
    
    st.markdown("---")
    st.markdown("### 📈 Informasi Dataset")
    
    label_counts = df[label_col].value_counts()
    num_labels = len(label_counts)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📊 Jumlah Data", df.shape[0])
    with col2:
        st.metric("📋 Jumlah Kolom", df.shape[1])
    with col3:
        st.metric("🏷️ Jumlah Label", num_labels)
    
    st.markdown("#### 📊 Distribusi Label")
    cols = st.columns(num_labels)
    for i, (label, count) in enumerate(label_counts.items()):
        with cols[i]:
            percentage = (count / len(df)) * 100
            st.metric(f"🏷️ {label}", f"{count}", f"{percentage:.1f}%")
    
    st.markdown("---")
    st.markdown(success_box(
        "Kolom berhasil dikonfigurasi!",
        f"📝 <strong>Kolom Teks:</strong> {text_col}<br>🏷️ <strong>Kolom Label:</strong> {label_col}"
    ), unsafe_allow_html=True)

# ============================================================================
# TAB PEMBOBOTAN TF-IDF
# ============================================================================

def render_tfidf_tab():
    st.markdown('<h2 class="page-header">📈 PEMBOBOTAN TF-IDF</h2>', unsafe_allow_html=True)
    
    if st.session_state.df is None:
        st.warning("⚠️ Silakan unggah file terlebih dahulu di halaman Unggah File")
        return
    
    if st.session_state.text_column is None or st.session_state.label_column is None:
        st.warning("⚠️ Silakan pilih kolom teks dan label terlebih dahulu di halaman Unggah File")
        return
    
    df = st.session_state.df
    text_column = st.session_state.text_column
    label_column = st.session_state.label_column
    
    cache_key = f"preprocessed_{text_column}_{len(df)}"
    
    if cache_key not in st.session_state:
        with st.spinner("🔄 Melakukan preprocessing teks..."):
            documents_raw = df[text_column].astype(str).tolist()
            documents = [preprocess_text(doc) for doc in documents_raw]
            documents_display = [remove_neg_marking(doc) for doc in documents]
            
            st.session_state[cache_key] = {
                'documents_raw': documents_raw,
                'documents': documents,
                'documents_display': documents_display
            }
    
    cached_data = st.session_state[cache_key]
    documents_raw = cached_data['documents_raw']
    documents = cached_data['documents']
    documents_display = cached_data['documents_display']
    
    total_docs = len(documents)
    all_words = ' '.join(documents).lower().split()
    unique_words = len(set(all_words))
    sentimen_counts = df[label_column].value_counts()
    
    st.markdown("### 📊 Informasi Data")
    
    num_labels = len(sentimen_counts)
    cols = st.columns(num_labels + 2)
    
    with cols[0]:
        st.metric("📚 Total Dokumen", total_docs)
    
    for i, (label, count) in enumerate(sentimen_counts.items()):
        with cols[i + 1]:
            st.metric(f"🏷️ {label}", count)
    
    with cols[-1]:
        st.metric("🔤 Kata Unik / Vocabulary", unique_words)
    
    st.markdown("---")
    
    doc_options = [f"Dokumen {i+1}" for i in range(min(100, total_docs))]
    selected_doc = st.selectbox("📄 Pilih dokumen yang ingin dianalisis:", options=doc_options)
    
    if selected_doc:
        render_tfidf_analysis(documents, documents_raw, documents_display, selected_doc)

def render_tfidf_analysis(documents, documents_raw, documents_display, selected_doc):
    with st.spinner("🔄 Memproses TF-IDF..."):
        doc_idx = int(selected_doc.split()[1]) - 1
        single_doc = [documents[doc_idx]]
        
        params = get_tfidf_display_params()
        vectorizer = TfidfVectorizer(**params)
        vectorizer.fit(documents)
        
        tfidf_vector = vectorizer.transform(single_doc)
        feature_names = vectorizer.get_feature_names_out()
        tfidf_scores = tfidf_vector.toarray()[0]
        
        count_vectorizer = CountVectorizer(vocabulary=vectorizer.vocabulary_)
        tf_matrix = count_vectorizer.fit_transform(documents[:100])
        
        tf_scores = count_vectorizer.transform(single_doc).toarray()[0]
        df_scores = np.asarray((tf_matrix > 0).sum(axis=0)).flatten()
        idf_scores = vectorizer.idf_
        
        results = []
        for i, word in enumerate(feature_names):
            if tfidf_scores[i] > 0:
                results.append({
                    'Kata': remove_neg_marking(word),
                    'TF': int(tf_scores[i]),
                    'DF': int(df_scores[i]),
                    'IDF': idf_scores[i],
                    'TF-IDF': tfidf_scores[i]
                })
        
        tfidf_df = pd.DataFrame(results).sort_values('TF-IDF', ascending=False)
        
        st.markdown(f"### 📊 Hasil Analisis TF-IDF - {selected_doc}")
        
        st.markdown(expandable_text_box("Teks Asli", documents_raw[doc_idx], "original"), unsafe_allow_html=True)
        with st.expander(f"👁️ Lihat teks asli lengkap ({len(documents_raw[doc_idx])} karakter)"):
            st.markdown(f'<div class="expanded-text-content">{documents_raw[doc_idx]}</div>', unsafe_allow_html=True)
        
        st.markdown(expandable_text_box("Setelah Preprocessing", documents_display[doc_idx], "preprocessed"), unsafe_allow_html=True)
        with st.expander(f"👁️ Lihat teks preprocessed lengkap ({len(documents_display[doc_idx])} karakter)"):
            st.markdown(f'<div class="expanded-text-content">{documents_display[doc_idx]}</div>', unsafe_allow_html=True)
        
        st.markdown(TFIDF_INFO, unsafe_allow_html=True)
        st.dataframe(tfidf_df, use_container_width=True, height=400)
        
        if len(tfidf_df) > 0:
            st.markdown("### 📈 Statistik Analisis")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("📊 Rata-rata TF-IDF", f"{tfidf_df['TF-IDF'].mean():.4f}")
            with col2:
                st.metric("⬆️ Nilai Tertinggi", f"{tfidf_df['TF-IDF'].max():.4f}")
            with col3:
                st.metric("⬇️ Nilai Terendah", f"{tfidf_df['TF-IDF'].min():.4f}")

# ============================================================================
# TAB KLASIFIKASI NAIVE BAYES
# ============================================================================

def render_naive_bayes_tab():
    st.markdown('<h2 class="page-header">🤖 IMPLEMENTASI NAIVE BAYES</h2>', unsafe_allow_html=True)
    
    if st.session_state.df is None:
        st.warning("⚠️ Silakan unggah file terlebih dahulu di halaman Unggah File")
        return
    
    if st.session_state.text_column is None or st.session_state.label_column is None:
        st.warning("⚠️ Silakan pilih kolom teks dan label terlebih dahulu di halaman Unggah File")
        return
    
    df = st.session_state.df
    
    st.markdown("### ⚙️ Konfigurasi Model")
    
    split_ratio = st.selectbox(
        "📊 Pilih pembagian dataset:",
        options=["80/20%", "70/30%", "60/40%"],
        key="nb_split_ratio"
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    if st.button("🚀 Proses Data", type="primary", use_container_width=True):
        process_naive_bayes(df, split_ratio)
    
    if st.session_state.classification_results is not None:
        render_classification_results()

def process_naive_bayes(df, split_ratio):
    with st.spinner("🔄 Memproses data dengan Naive Bayes..."):
        try:
            text_column = st.session_state.text_column
            label_column = st.session_state.label_column
            
            X_raw = df[text_column].astype(str)
            X = X_raw.apply(lambda x: preprocess_text(x, use_negation_marking=True))
            y = df[label_column].astype(str)
            
            test_size = {"80/20%": 0.2, "70/30%": 0.3, "60/40%": 0.4}[split_ratio]
            
            X_train_list, X_test_list, y_train_list, y_test_list = [], [], [], []
            X_raw_train_list, X_raw_test_list = [], []
            
            for label in y.unique():
                X_label = X[y == label]
                X_raw_label = X_raw[y == label]
                y_label = y[y == label]
                
                indices = X_label.index.tolist()
                train_indices, test_indices = train_test_split(indices, test_size=test_size, random_state=42)
                
                X_train_list.append(X_label.loc[train_indices])
                X_test_list.append(X_label.loc[test_indices])
                X_raw_train_list.append(X_raw_label.loc[train_indices])
                X_raw_test_list.append(X_raw_label.loc[test_indices])
                y_train_list.append(y_label.loc[train_indices])
                y_test_list.append(y_label.loc[test_indices])
            
            X_train = pd.concat(X_train_list)
            X_test = pd.concat(X_test_list)
            X_raw_train = pd.concat(X_raw_train_list)
            X_raw_test = pd.concat(X_raw_test_list)
            y_train = pd.concat(y_train_list)
            y_test = pd.concat(y_test_list)
            
            vectorizer_params = get_recommended_vectorizer_params()
            vectorizer = TfidfVectorizer(**vectorizer_params)
            X_train_tfidf = vectorizer.fit_transform(X_train)
            X_test_tfidf = vectorizer.transform(X_test)
            
            model = MultinomialNB()
            model.fit(X_train_tfidf, y_train)
            
            y_pred_test = model.predict(X_test_tfidf)
            y_pred_proba_test = model.predict_proba(X_test_tfidf)
            
            st.session_state.model = model
            st.session_state.vectorizer = vectorizer
            
            results_df_test = pd.DataFrame({
                'No': range(1, len(X_test) + 1),
                'Teks Asli': X_raw_test.values,
                'Teks Preprocessed': [remove_neg_marking(x) for x in X_test.values],
                'Label Aktual': y_test.values,
                'Label Prediksi': y_pred_test,
                'Probabilitas Tertinggi': np.max(y_pred_proba_test, axis=1)
            })
            
            for i, label in enumerate(model.classes_):
                results_df_test[f'Prob. {label}'] = y_pred_proba_test[:, i]
            
            st.session_state.classification_results = {
                'results_df': results_df_test,
                'results_df_test': results_df_test,
                'y_test': y_test,
                'y_pred': y_pred_test,
                'y_pred_test': y_pred_test,
                'y_train': y_train,
                'X_train': X_train,
                'X_test': X_test,
                'model': model,
                'vectorizer': vectorizer
            }
            
            st.success("✅ Proses klasifikasi berhasil!")
            
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

def render_classification_results():
    results = st.session_state.classification_results
    results_df_test = results['results_df_test']
    y_test = results['y_test']
    y_train = results['y_train']
    X_train = results['X_train']
    
    st.markdown("---")
    st.markdown("### 🧪 Hasil Pengujian Data Uji")
    st.dataframe(results_df_test, use_container_width=True, height=300)
    
    correct_test = (results_df_test['Label Aktual'] == results_df_test['Label Prediksi']).sum()
    total_test = len(results_df_test)
    total_train = len(y_train)
    accuracy_test = (correct_test / total_test) * 100
    
    st.markdown("#### 📈 Statistik Pengujian")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📚 Data Latih", total_train)
    with col2:
        st.metric("🧪 Data Uji", total_test)
    with col3:
        st.metric("✅ Prediksi Benar", correct_test, delta=f"{(correct_test/total_test)*100:.1f}%")
    with col4:
        st.metric("❌ Prediksi Salah", total_test - correct_test, delta=f"-{((total_test-correct_test)/total_test)*100:.1f}%", delta_color="inverse")
    
    st.markdown("---")
    st.markdown("### 📊 Hasil Akurasi Model")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(accuracy_card("Akurasi Data Uji", accuracy_test, "linear-gradient(135deg, #667eea 0%, #764ba2 100%)"), unsafe_allow_html=True)
    
    st.markdown("---")
    render_distribution_chart(y_train, y_test)
    st.markdown("---")
    render_wordcloud(X_train)

def render_distribution_chart(y_train, y_test):
    st.markdown("### 📊 Distribusi Data Latih dan Uji")
    
    train_counts = y_train.value_counts()
    test_counts = y_test.value_counts()
    labels = list(set(list(train_counts.index) + list(test_counts.index)))
    
    train_values = [train_counts.get(label, 0) for label in labels]
    test_values = [test_counts.get(label, 0) for label in labels]
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name='Latih', x=labels, y=train_values,
        marker_color='rgb(102, 126, 234)', marker_line_color='rgb(82, 106, 214)',
        marker_line_width=2, opacity=0.8, text=train_values, textposition='inside',
        textfont=dict(size=14, color='white', family='Poppins')
    ))
    fig.add_trace(go.Bar(
        name='Uji', x=labels, y=test_values,
        marker_color='rgb(255, 153, 102)', marker_line_color='rgb(235, 133, 82)',
        marker_line_width=2, opacity=0.8, text=test_values, textposition='inside',
        textfont=dict(size=14, color='white', family='Poppins')
    ))
    
    fig.update_layout(
        title={'text': "Distribusi Data per Label", 'font': {'size': 20, 'color': '#2d3748'}},
        xaxis_title="Label", yaxis_title="Jumlah Data", barmode='group', height=450,
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font={'family': 'Poppins'}
    )
    
    st.plotly_chart(fig, use_container_width=True)

def render_wordcloud(X_train):
    st.markdown("### ☁️ WordCloud (Setelah Preprocessing)")
    
    all_text = ' '.join([remove_neg_marking(x) for x in X_train.values])
    
    wordcloud = WordCloud(
        width=800, height=400, background_color='white',
        colormap='viridis', relative_scaling=0.5, min_font_size=10
    ).generate(all_text)
    
    fig_wc, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    plt.tight_layout(pad=0)
    st.pyplot(fig_wc)

# ============================================================================
# TAB EVALUASI MODEL
# ============================================================================

def render_evaluation_tab():
    st.markdown('<h2 class="page-header">✅ EVALUASI MODEL NAIVE BAYES</h2>', unsafe_allow_html=True)
    
    if st.session_state.classification_results is None:
        st.warning("⚠️ Silakan lakukan klasifikasi terlebih dahulu di halaman Klasifikasi Naive Bayes")
        return
    
    results = st.session_state.classification_results
    y_test = results['y_test']
    y_pred = results['y_pred']
    y_train = results['y_train']
    
    st.markdown("### 📋 Laporan Klasifikasi")
    report = classification_report(y_test, y_pred, output_dict=True)
    report_df = pd.DataFrame(report).transpose().round(4)
    st.dataframe(report_df, use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 🔢 Matriks Konfusi")
    cm = confusion_matrix(y_test, y_pred)
    labels = sorted(y_test.unique())
    
    fig_cm = go.Figure(data=go.Heatmap(
        z=cm, x=[f'Prediksi<br>{label}' for label in labels],
        y=[f'Aktual<br>{label}' for label in labels],
        colorscale='Purples', text=cm, texttemplate='<b>%{text}</b>',
        textfont={"size": 18, "color": "black"}, showscale=True,
        colorbar=dict(title="Count")
    ))
    
    fig_cm.update_layout(
        xaxis_title="Label Prediksi", yaxis_title="Label Aktual",
        height=550, font={'family': 'Poppins', 'size': 14}
    )
    
    st.plotly_chart(fig_cm, use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 📊 Ringkasan Hasil Klasifikasi")
    
    accuracy = accuracy_score(y_test, y_pred)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("🎯 Akurasi", f"{accuracy*100:.2f}%")
    with col2:
        st.metric("🏷️ Jumlah Label", len(labels))
    with col3:
        st.metric("📚 Data Latih", len(y_train))
    with col4:
        st.metric("🧪 Data Uji", len(y_test))

# ============================================================================
# TAB ANALISIS TEKS BARU (NEGATION HANDLER OTOMATIS DI BACKEND)
# ============================================================================

def render_new_text_tab():
    st.markdown('<h2 class="page-header">🔍 ANALISIS TEKS BARU</h2>', unsafe_allow_html=True)
    
    if st.session_state.model is None or st.session_state.vectorizer is None:
        st.markdown(MODEL_NOT_TRAINED_WARNING, unsafe_allow_html=True)
        st.markdown(STEPS_CONTAINER_START, unsafe_allow_html=True)
        st.markdown(step_instruction(1, "Unggah File & Pilih Kolom", 
            'Unggah dataset dan pilih kolom teks & label di tab "📁 Unggah File"'), unsafe_allow_html=True)
        st.markdown(step_instruction(2, "Latih Model", 
            'Proses klasifikasi di tab "🤖 Klasifikasi Naive Bayes"'), unsafe_allow_html=True)
        st.markdown(step_instruction(3, "Analisis Teks", 
            "Kembali ke tab ini untuk menganalisis teks baru"), unsafe_allow_html=True)
        st.markdown(STEPS_CONTAINER_END, unsafe_allow_html=True)
        return
    
    model = st.session_state.model
    vectorizer = st.session_state.vectorizer
    
    st.markdown("### ✏️ Masukkan Teks untuk Dianalisis")
    
    input_text = st.text_area(
        "Ketik atau tempel teks sentimen yang ingin dianalisis:",
        height=150,
        placeholder="Contoh: Produk ini sangat bagus dan memuaskan...",
        key="new_text_input"
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        process_button = st.button("🚀 Analisis Sentimen", type="primary", use_container_width=True, key="analyze_btn")
    
    if process_button:
        if input_text.strip() == "":
            st.warning("⚠️ Silakan masukkan teks terlebih dahulu!")
        else:
            analyze_new_text(input_text, model, vectorizer)

def analyze_new_text(input_text, model, vectorizer):
    """Menganalisis teks baru dengan Negation Handler otomatis di backend"""
    with st.spinner("🔄 Menganalisis teks..."):
        try:
            # Preprocessing
            preprocessed_text = preprocess_text(input_text, use_negation_marking=True)
            preprocessed_text_display = remove_neg_marking(preprocessed_text)
            preprocessed_light = preprocess_text_light(input_text)
            
            # Model prediction
            text_tfidf = vectorizer.transform([preprocessed_text])
            model_prediction = model.predict(text_tfidf)[0]
            model_probabilities = model.predict_proba(text_tfidf)[0]
            
            # Create probability dictionary
            prob_dict = {label: prob for label, prob in zip(model.classes_, model_probabilities)}
            
            # Apply Negation Handler otomatis di backend
            negation_result = analyze_with_negation(
                text=input_text,
                preprocessed_text=preprocessed_light,
                model_prediction=model_prediction,
                model_probabilities=prob_dict,
                model_classes=list(model.classes_)
            )
            
            # Gunakan hasil final dari negation handler
            final_prediction = negation_result.final_prediction
            final_probabilities = negation_result.adjusted_probabilities
            
            st.markdown("---")
            st.markdown("### 📊 Hasil Analisis")
            
            # Tampilkan teks
            st.markdown(original_text_box(input_text), unsafe_allow_html=True)
            st.markdown(preprocessed_text_box(preprocessed_text_display), unsafe_allow_html=True)
            
            # Tampilkan probabilitas
            st.markdown("### 📈 Probabilitas Setiap Label")
            
            max_label = max(final_probabilities, key=final_probabilities.get)
            prob_cols = st.columns(len(model.classes_))
            
            for i, label in enumerate(model.classes_):
                with prob_cols[i]:
                    prob = final_probabilities.get(label, 0)
                    emoji = "😊" if "positif" in label.lower() else ("😞" if "negatif" in label.lower() else "😐")
                    is_highest = label == max_label
                    st.markdown(probability_card(label, prob, emoji, is_highest), unsafe_allow_html=True)
            
            # Hasil prediksi final
            st.markdown("---")
            st.markdown("### 🎯 Hasil Prediksi")
            
            result_emoji = "😊" if "positif" in final_prediction.lower() else ("😞" if "negatif" in final_prediction.lower() else "😐")
            
            if "positif" in final_prediction.lower():
                result_gradient = "linear-gradient(135deg, #10b981 0%, #059669 100%)"
            elif "negatif" in final_prediction.lower():
                result_gradient = "linear-gradient(135deg, #ef4444 0%, #dc2626 100%)"
            else:
                result_gradient = "linear-gradient(135deg, #f59e0b 0%, #d97706 100%)"
            
            max_prob = final_probabilities.get(max_label, 0)
            st.markdown(prediction_result_card(
                final_prediction, 
                max_prob, 
                result_emoji, 
                result_gradient
            ), unsafe_allow_html=True)
            
        except Exception as e:
            st.error(f"❌ Error dalam analisis: {str(e)}")

# ============================================================================
# FUNGSI UTAMA
# ============================================================================

def main():
    configure_page()
    init_session_state()
    load_css()
    
    st.markdown(MAIN_HEADER, unsafe_allow_html=True)
    st.markdown(SUBTITLE, unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📁 Unggah File", 
        "📈 Pembobotan TF-IDF", 
        "🤖 Klasifikasi Naive Bayes", 
        "✅ Evaluasi Model", 
        "🔍 Analisis Teks Baru"
    ])
    
    with tab1:
        render_upload_tab()
    
    with tab2:
        render_tfidf_tab()
    
    with tab3:
        render_naive_bayes_tab()
    
    with tab4:
        render_evaluation_tab()
    
    with tab5:
        render_new_text_tab()
    
    st.markdown("---")
    st.markdown(FOOTER, unsafe_allow_html=True)


if __name__ == "__main__":
    main()