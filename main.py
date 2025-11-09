import streamlit as st
import os

# Set environment variables BEFORE importing heavy libraries
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import warnings
warnings.filterwarnings("ignore")

import sys

# Function to check and import transformers
def check_transformers():
    try:
        from transformers import Wav2Vec2Processor, Wav2Vec2ForSequenceClassification
        return True, None
    except ImportError as e:
        return False, str(e)
    except AttributeError as e:
        return False, f"AttributeError: {str(e)}"

# Check transformers import
transformers_ok, error_msg = check_transformers()

if not transformers_ok:
    st.error(f"""
    ### ❌ Transformers Import Error
    
    **Error:** {error_msg}
    
    **Solusi:**
    
    1. Uninstall dependencies yang konflik:
    ```bash
    pip uninstall protobuf tensorflow transformers -y
    ```
    
    2. Install dengan versi yang benar:
    ```bash
    pip install protobuf==3.20.3
    pip install transformers==4.35.0
    pip install torch torchaudio
    pip install librosa soundfile
    ```
    
    3. Restart Streamlit app:
    ```bash
    streamlit run app.py
    ```
    
    **Cek versi installed:**
    ```bash
    pip show protobuf transformers torch
    ```
    """)
    st.stop()

# Import after check passes
import torch
import librosa
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
import torch.nn.functional as F
from pathlib import Path
import random

from transformers import Wav2Vec2Processor, Wav2Vec2ForSequenceClassification

# Konfigurasi halaman
st.set_page_config(
    page_title="Speech Emotion Recognition Dashboard",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .stAlert {
        padding: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Konstanta
EMOTION_COLORS = {
    'neutral': '#95a5a6',
    'calm': '#3498db',
    'happy': '#f39c12',
    'sad': '#34495e',
    'angry': '#e74c3c',
    'fear': '#9b59b6',
    'disgust': '#16a085',
    'surprise': '#e67e22'
}

EMOTION_EMOJIS = {
    'neutral': '😐',
    'calm': '😌',
    'happy': '😊',
    'sad': '😢',
    'angry': '😠',
    'fear': '😨',
    'disgust': '🤢',
    'surprise': '😲'
}

# Cache untuk loading dataset
@st.cache_data
def load_ravdess_dataset(dataset_path):
    """Load RAVDESS dataset"""
    try:
        ravdess_data = []
        ravdess_root = os.path.join(dataset_path, "audio_speech_actors_01-24")
        
        emotion_map_code = {
            "01": "neutral",
            "02": "calm",
            "03": "happy",
            "04": "sad",
            "05": "angry",
            "06": "fear",
            "07": "disgust",
            "08": "surprise"
        }
        
        if not os.path.exists(ravdess_root):
            st.warning(f"Dataset path tidak ditemukan: {ravdess_root}")
            return None
        
        for root, dirs, files in os.walk(ravdess_root):
            for fname in files:
                if fname.endswith(".wav"):
                    parts = fname.split("-")
                    if len(parts) >= 3:
                        emo_code = parts[2]
                        if emo_code in emotion_map_code:
                            ravdess_data.append({
                                "path": os.path.join(root, fname),
                                "label": emotion_map_code[emo_code],
                                "filename": fname
                            })
        
        if len(ravdess_data) == 0:
            return None
        
        df = pd.DataFrame(ravdess_data)
        return df
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return None

# Cache model loading dengan error handling yang lebih baik
@st.cache_resource
def load_model(model_path):
    """Load model dan processor"""
    try:
        if not os.path.exists(model_path):
            return None, None, f"Model path tidak ditemukan: {model_path}"
        
        # Check for required files
        required_files = ['config.json', 'preprocessor_config.json']
        missing_files = [f for f in required_files if not os.path.exists(os.path.join(model_path, f))]
        
        if missing_files:
            return None, None, f"Missing files: {', '.join(missing_files)}"
        
        processor = Wav2Vec2Processor.from_pretrained(model_path, local_files_only=True)
        model = Wav2Vec2ForSequenceClassification.from_pretrained(model_path, local_files_only=True)
        model.eval()
        
        return model, processor, None
        
    except Exception as e:
        return None, None, f"Error loading model: {str(e)}"

def preprocess_audio(audio_path, target_sr=16000, target_length=None, trim_silence=True, 
                    use_preemphasis=False, noise_reduce=False, normalize_method='peak'):
    """
    Preprocess audio file dengan robust preprocessing
    """
    try:
        # Load dan resample ke target sampling rate
        speech_array, sr = librosa.load(audio_path, sr=target_sr, mono=True)
        
        # Trim silence jika diminta
        if trim_silence:
            speech_array, _ = librosa.effects.trim(
                speech_array, 
                top_db=20,
                frame_length=512,
                hop_length=128
            )
        
        # Noise reduction (simple spectral gating)
        if noise_reduce:
            noise_sample = speech_array[:int(0.5 * sr)]
            noise_level = np.std(noise_sample)
            speech_array = np.where(np.abs(speech_array) < noise_level * 0.1, 0, speech_array)
        
        # Pre-emphasis filter
        if use_preemphasis:
            speech_array = librosa.effects.preemphasis(speech_array, coef=0.97)
        
        # Normalisasi amplitude
        if np.max(np.abs(speech_array)) > 0:
            if normalize_method == 'peak':
                speech_array = speech_array / (np.max(np.abs(speech_array)) + 1e-8)
            elif normalize_method == 'rms':
                rms = np.sqrt(np.mean(speech_array**2))
                target_rms = 0.1
                speech_array = speech_array * (target_rms / (rms + 1e-8))
                speech_array = np.clip(speech_array, -1.0, 1.0)
        
        # Pad atau crop ke target length jika dispesifikasikan
        if target_length is not None:
            if len(speech_array) < target_length:
                pad_length = target_length - len(speech_array)
                speech_array = np.pad(speech_array, (0, pad_length), mode='constant')
            elif len(speech_array) > target_length:
                start = (len(speech_array) - target_length) // 2
                speech_array = speech_array[start:start + target_length]
        
        return speech_array, target_sr, None
    except Exception as e:
        return None, None, f"Error preprocessing audio: {str(e)}"

def predict_emotion_with_timing(model, processor, audio_array, sr=16000):
    """Prediksi emosi dengan timing measurement"""
    import time
    
    try:
        start_time = time.time()
        
        inputs = processor(
            audio_array,
            sampling_rate=sr,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=160000
        )
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = F.softmax(logits, dim=-1)
        
        predicted_id = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][predicted_id].item()
        
        # Get all probabilities
        all_probs = {model.config.id2label[i]: probs[0][i].item() 
                     for i in range(len(probs[0]))}
        
        inference_time = time.time() - start_time
        
        return model.config.id2label[predicted_id], confidence, all_probs, inference_time, None
    except Exception as e:
        return None, None, None, None, f"Error during prediction: {str(e)}"

def plot_waveform(audio_array, sr):
    """Plot waveform"""
    try:
        fig, ax = plt.subplots(figsize=(10, 3))
        librosa.display.waveshow(audio_array, sr=sr, ax=ax, color='#1f77b4')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude')
        ax.set_title('Waveform')
        plt.tight_layout()
        return fig
    except Exception as e:
        st.error(f"Error plotting waveform: {e}")
        return None

def plot_spectrogram(audio_array, sr):
    """Plot mel-spectrogram"""
    try:
        S = librosa.feature.melspectrogram(y=audio_array, sr=sr, n_mels=128)
        S_dB = librosa.power_to_db(S, ref=np.max)
        
        fig, ax = plt.subplots(figsize=(10, 4))
        img = librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel', 
                                        ax=ax, cmap='magma')
        ax.set_title('Mel-Spectrogram')
        fig.colorbar(img, ax=ax, format='%+2.0f dB')
        plt.tight_layout()
        return fig
    except Exception as e:
        st.error(f"Error plotting spectrogram: {e}")
        return None

def plot_emotion_probabilities(probs_dict, emotion_colors):
    """Plot probabilitas emosi dengan plotly"""
    emotions = list(probs_dict.keys())
    probabilities = list(probs_dict.values())
    colors = [emotion_colors.get(e, '#808080') for e in emotions]
    
    fig = go.Figure(data=[
        go.Bar(
            x=emotions,
            y=probabilities,
            marker_color=colors,
            text=[f'{p:.2%}' for p in probabilities],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title='Emotion Prediction Probabilities',
        xaxis_title='Emotion',
        yaxis_title='Probability',
        yaxis=dict(range=[0, 1]),
        showlegend=False,
        height=400
    )
    
    return fig

def plot_audio_features(audio_array, sr):
    """Plot berbagai fitur audio"""
    try:
        # Extract features
        mfccs = librosa.feature.mfcc(y=audio_array, sr=sr, n_mfcc=13)
        chroma = librosa.feature.chroma_stft(y=audio_array, sr=sr)
        spectral_contrast = librosa.feature.spectral_contrast(y=audio_array, sr=sr)
        
        fig, axes = plt.subplots(3, 1, figsize=(10, 8))
        
        # MFCCs
        img1 = librosa.display.specshow(mfccs, x_axis='time', ax=axes[0], cmap='coolwarm')
        axes[0].set_title('MFCCs')
        axes[0].set_ylabel('MFCC Coefficients')
        fig.colorbar(img1, ax=axes[0])
        
        # Chroma
        img2 = librosa.display.specshow(chroma, x_axis='time', y_axis='chroma', 
                                         ax=axes[1], cmap='coolwarm')
        axes[1].set_title('Chromagram')
        fig.colorbar(img2, ax=axes[1])
        
        # Spectral Contrast
        img3 = librosa.display.specshow(spectral_contrast, x_axis='time', 
                                         ax=axes[2], cmap='coolwarm')
        axes[2].set_title('Spectral Contrast')
        fig.colorbar(img3, ax=axes[2])
        
        plt.tight_layout()
        return fig
    except Exception as e:
        st.error(f"Error plotting audio features: {e}")
        return None

def create_comparison_chart(results_dict):
    """Membuat chart perbandingan model"""
    df = pd.DataFrame(results_dict).T
    df = df.reset_index()
    df.columns = ['Model', 'Accuracy', 'F1 Score']
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Accuracy',
        x=df['Model'],
        y=df['Accuracy'],
        marker_color='#1f77b4'
    ))
    
    fig.add_trace(go.Bar(
        name='F1 Score',
        x=df['Model'],
        y=df['F1 Score'],
        marker_color='#ff7f0e'
    ))
    
    fig.update_layout(
        title='Model Performance Comparison',
        xaxis_title='Model',
        yaxis_title='Score',
        barmode='group',
        yaxis=dict(range=[0, 1]),
        height=400
    )
    
    return fig

def plot_dataset_distribution(df):
    """Plot distribusi dataset"""
    emotion_counts = df['label'].value_counts().sort_index()
    
    colors = [EMOTION_COLORS.get(emotion, '#808080') for emotion in emotion_counts.index]
    
    fig = go.Figure(data=[
        go.Bar(
            x=emotion_counts.index,
            y=emotion_counts.values,
            marker_color=colors,
            text=emotion_counts.values,
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title='RAVDESS Dataset - Emotion Distribution',
        xaxis_title='Emotion',
        yaxis_title='Number of Samples',
        showlegend=False,
        height=400
    )
    
    return fig

def plot_sample_waveforms(df, num_samples=8):
    """Plot sample waveforms dari dataset"""
    emotions = df['label'].unique()
    n = min(len(emotions), num_samples)
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 6))
    axes = axes.flatten()
    
    for i, emo in enumerate(emotions[:n]):
        sample_row = df[df['label'] == emo].sample(1).iloc[0]
        sample_path = sample_row['path']
        
        try:
            y, sr = librosa.load(sample_path, duration=3)
            librosa.display.waveshow(y, sr=sr, ax=axes[i], color=EMOTION_COLORS.get(emo, '#808080'))
            axes[i].set_title(f"{emo.upper()} {EMOTION_EMOJIS.get(emo, '')}", fontsize=12)
            axes[i].set_xlabel("Time (s)")
            axes[i].set_ylabel("Amplitude")
        except Exception as e:
            axes[i].text(0.5, 0.5, f"Error loading\n{emo}", 
                        ha='center', va='center', transform=axes[i].transAxes)
    
    plt.suptitle("Sample Waveforms from RAVDESS Dataset", fontsize=16, y=1.02)
    plt.tight_layout()
    return fig

# Main App
def main():
    st.markdown('<div class="main-header">🎙️ Speech Emotion Recognition Dashboard</div>', 
                unsafe_allow_html=True)
    
    # Display version info
    with st.expander("🔧 System Info"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.code(f"Python: {sys.version.split()[0]}")
        with col2:
            st.code(f"PyTorch: {torch.__version__}")
        with col3:
            import transformers
            st.code(f"Transformers: {transformers.__version__}")
    
    # Sidebar
    st.sidebar.title("⚙️ Settings")
    
    # Preprocessing options
    st.sidebar.markdown("### 🔧 Preprocessing Options")
    
    # Preset selection
    preset = st.sidebar.selectbox(
        "Quick Preset",
        ["Custom", "RAVDESS (Recommended)", "TESS Compatible", "Minimal", "Aggressive"],
        help="Pilih preset preprocessing"
    )
    
    if preset == "RAVDESS (Recommended)":
        trim_silence = True
        use_fixed_length = True
        target_duration = 3.0
        use_preemphasis = False
        noise_reduce = False
        normalize_method = "peak"
    elif preset == "TESS Compatible":
        trim_silence = True
        use_fixed_length = True
        target_duration = 3.0
        use_preemphasis = True
        noise_reduce = True
        normalize_method = "rms"
    elif preset == "Minimal":
        trim_silence = False
        use_fixed_length = False
        use_preemphasis = False
        noise_reduce = False
        normalize_method = "peak"
    elif preset == "Aggressive":
        trim_silence = True
        use_fixed_length = True
        target_duration = 3.0
        use_preemphasis = True
        noise_reduce = True
        normalize_method = "rms"
    else:  # Custom
        pass
    
    # Show manual controls if Custom
    if preset == "Custom":
        trim_silence = st.sidebar.checkbox(
            "Trim Silence",
            value=True,
            help="Hapus silence di awal dan akhir audio"
        )
        
        use_fixed_length = st.sidebar.checkbox(
            "Fixed Length",
            value=False,
            help="Pad/crop audio ke panjang tetap"
        )
        
        if use_fixed_length:
            target_duration = st.sidebar.slider(
                "Target Duration (seconds)",
                min_value=1.0,
                max_value=10.0,
                value=3.0,
                step=0.5,
                help="Durasi target untuk semua audio"
            )
        
        # Advanced preprocessing
        with st.sidebar.expander("🔬 Advanced Preprocessing"):
            use_preemphasis = st.checkbox(
                "Pre-emphasis Filter",
                value=False,
                help="Enhance high-frequency components"
            )
            
            noise_reduce = st.checkbox(
                "Noise Reduction",
                value=False,
                help="Reduce background noise (experimental)"
            )
            
            normalize_method = st.selectbox(
                "Normalization Method",
                options=["peak", "rms"],
                index=0,
                help="peak: normalize to [-1,1], rms: normalize by RMS energy"
            )
    else:
        # Show current preset settings
        st.sidebar.info(f"""
        **Active Settings:**
        - Trim Silence: {'✅' if trim_silence else '❌'}
        - Fixed Length: {'✅' if use_fixed_length else '❌'}
        - Pre-emphasis: {'✅' if use_preemphasis else '❌'}
        - Noise Reduce: {'✅' if noise_reduce else '❌'}
        - Normalization: {normalize_method}
        """)
    
    if use_fixed_length:
        target_length = int(target_duration * 16000)
    else:
        target_length = None
    
    st.sidebar.markdown("---")
    
    # Model selection
    st.sidebar.markdown("### 🤖 Model Selection")
    
    compare_all_models = st.sidebar.checkbox(
        "🔥 Compare All Models",
        value=False,
        help="Bandingkan performa ketiga model secara bersamaan (kecepatan & akurasi)"
    )
    
    model_paths = {
        "Vanilla Fine-tuning": "./saved_models/vanilla",
        "TAPT": "./saved_models/tapt_finetuned",
        "Pseudo-TAPT": "./saved_models/ptapt_final"
    }
    
    if not compare_all_models:
        model_choice = st.sidebar.selectbox(
            "Select Model",
            ["Vanilla Fine-tuning", "TAPT", "Pseudo-TAPT"],
            help="Choose which model to use for prediction"
        )
        model_path = model_paths[model_choice]
    else:
        model_choice = "All Models (Comparison)"
        st.sidebar.info("💡 Mode perbandingan akan menguji ketiga model")

    dataset_path = "Dataset/"
    # Load dataset
    with st.spinner('Loading dataset...'):
        df_dataset = load_ravdess_dataset(dataset_path)
    
    if df_dataset is not None:
        st.sidebar.success(f"✅ Dataset loaded: {len(df_dataset)} samples")
    else:
        st.sidebar.warning("⚠️ Dataset not found or empty")
    
    # Load models
    if compare_all_models:
        st.sidebar.markdown("### 📦 Loading All Models...")
        models_dict = {}
        processors_dict = {}
        
        for name, path in model_paths.items():
            with st.spinner(f'Loading {name}...'):
                model, processor, error = load_model(path)
                if error:
                    st.sidebar.warning(f"⚠️ {name}: {error}")
                else:
                    models_dict[name] = model
                    processors_dict[name] = processor
                    st.sidebar.success(f"✅ {name}")
        
        if len(models_dict) == 0:
            st.sidebar.error("❌ No models loaded!")
            model, processor = None, None
        else:
            st.sidebar.success(f"✅ Loaded {len(models_dict)}/3 models")
            model, processor = None, None
    else:
        # Load selected model only
        with st.spinner(f'Loading {model_choice} model...'):
            model, processor, error = load_model(model_path)
        
        models_dict = {}
        processors_dict = {}
        
        if error:
            st.sidebar.error(f"❌ {error}")
            
            with st.sidebar.expander("📋 Troubleshooting"):
                st.markdown("""
                **Periksa:**
                1. Model path sudah benar: `./saved_models/vanilla/`
                2. File model lengkap:
                   - config.json
                   - model.safetensors (atau pytorch_model.bin)
                   - preprocessor_config.json
                   - tokenizer_config.json
                
                **Install dependencies:**
                ```bash
                pip uninstall protobuf -y
                pip install protobuf==3.20.3
                pip install transformers==4.35.0
                ```
                """)
        else:
            st.sidebar.success(f"✅ {model_choice} model loaded!")
    
    # Model performance
    model_performance = {
        "Vanilla Fine-tuning": {"Accuracy": 0.8264, "F1 Score": 0.8239},
        "TAPT": {"Accuracy": 0.7118, "F1 Score": 0.7000},
        "Pseudo-TAPT": {"Accuracy": 0.8333, "F1 Score": 0.8300}
    }
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Model Performance")
    if not compare_all_models and model_choice in model_performance:
        st.sidebar.metric("Accuracy", f"{model_performance[model_choice]['Accuracy']:.2%}")
        st.sidebar.metric("F1 Score", f"{model_performance[model_choice]['F1 Score']:.2%}")
    elif compare_all_models:
        st.sidebar.info("📊 Performance akan ditampilkan setelah prediksi")
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🎤 Prediction", "📊 Dataset Explorer", "📈 Model Comparison", "ℹ️ About"])
    
    with tab1:
        st.header("Upload Audio for Emotion Prediction")
        
        has_model = (model is not None and processor is not None) or len(models_dict) > 0
        
        if not has_model:
            st.error("⚠️ Model belum loaded. Silakan periksa model path dan troubleshooting di sidebar.")
        else:
            # Option to use uploaded file or dataset sample
            audio_source = st.radio(
                "Audio Source",
                ["Upload File", "Use Dataset Sample"],
                horizontal=True
            )
            
            audio_path = None
            true_label = None
            
            if audio_source == "Upload File":
                uploaded_file = st.file_uploader(
                    "Choose an audio file (WAV format recommended)",
                    type=['wav', 'mp3', 'ogg', 'flac']
                )
                
                if uploaded_file is not None:
                    # Save uploaded file temporarily
                    audio_path = "temp_audio.wav"
                    with open(audio_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    st.audio(uploaded_file)
            
            else:  # Use Dataset Sample
                if df_dataset is not None:
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        selected_emotion = st.selectbox(
                            "Select Emotion",
                            options=["Random"] + sorted(df_dataset['label'].unique().tolist())
                        )
                    
                    with col2:
                        if st.button("🎲 Load Sample", type="primary"):
                            if selected_emotion == "Random":
                                sample = df_dataset.sample(1).iloc[0]
                            else:
                                sample = df_dataset[df_dataset['label'] == selected_emotion].sample(1).iloc[0]
                            
                            st.session_state['selected_sample'] = sample
                    
                    if 'selected_sample' in st.session_state:
                        sample = st.session_state['selected_sample']
                        audio_path = sample['path']
                        true_label = sample['label']
                        
                        st.info(f"**True Label:** {true_label.upper()} {EMOTION_EMOJIS.get(true_label, '')}")
                        st.audio(audio_path)
                else:
                    st.warning("Dataset belum loaded. Masukkan dataset path yang benar di sidebar.")
            
            # Process audio if available
            if audio_path is not None:
                with st.spinner('Analyzing audio...'):
                    # Show preprocessing settings
                    with st.expander("🔧 Preprocessing Settings"):
                        col1, col2 = st.columns(2)
                        col1.write(f"✅ Target Sample Rate: 16000 Hz")
                        col2.write(f"✅ Trim Silence: {trim_silence}")
                        if use_fixed_length:
                            col1.write(f"✅ Fixed Length: {target_duration}s")
                    
                    audio_array, sr, error = preprocess_audio(
                        audio_path, 
                        target_sr=16000,
                        target_length=target_length,
                        trim_silence=trim_silence,
                        use_preemphasis=use_preemphasis,
                        noise_reduce=noise_reduce,
                        normalize_method=normalize_method
                    )
                    
                    if error:
                        st.error(error)
                    elif audio_array is not None:
                        # Show preprocessing info
                        with st.expander("📊 Preprocessing Details"):
                            col1, col2, col3, col4 = st.columns(4)
                            col1.metric("Sample Rate", f"{sr} Hz")
                            col2.metric("Duration", f"{len(audio_array)/sr:.2f}s")
                            col3.metric("Samples", len(audio_array))
                            col4.metric("Min/Max", f"[{audio_array.min():.2f}, {audio_array.max():.2f}]")
                        
                        # Predict with comparison or single model
                        if compare_all_models and len(models_dict) > 0:
                            st.markdown("### 🔥 Model Comparison Results")
                            st.info(f"Comparing performance of {len(models_dict)} models...")
                            
                            # Store results from all models
                            comparison_results = {}
                            
                            # Create columns for comparison
                            cols = st.columns(len(models_dict))
                            
                            for idx, (model_name, mdl) in enumerate(models_dict.items()):
                                proc = processors_dict[model_name]
                                
                                emotion, confidence, all_probs, inf_time, error = predict_emotion_with_timing(
                                    mdl, proc, audio_array, sr
                                )
                                
                                if error:
                                    with cols[idx]:
                                        st.error(f"{model_name}: {error}")
                                elif emotion is not None:
                                    comparison_results[model_name] = {
                                        'emotion': emotion,
                                        'confidence': confidence,
                                        'probs': all_probs,
                                        'time': inf_time
                                    }
                                    
                                    # Check if prediction is correct (if true label available)
                                    is_correct = (emotion == true_label) if true_label else None
                                    
                                    with cols[idx]:
                                        st.markdown(f"**{model_name}**")
                                        emoji = EMOTION_EMOJIS.get(emotion, '🎭')
                                        st.markdown(f"<h2 style='text-align: center; font-size: 3rem;'>{emoji}</h2>", 
                                                   unsafe_allow_html=True)
                                        
                                        # Show if correct/incorrect
                                        if is_correct is not None:
                                            if is_correct:
                                                st.markdown(f"<h3 style='text-align: center; color: green;'>{emotion.upper()} ✅</h3>", 
                                                           unsafe_allow_html=True)
                                            else:
                                                st.markdown(f"<h3 style='text-align: center; color: red;'>{emotion.upper()} ❌</h3>", 
                                                           unsafe_allow_html=True)
                                        else:
                                            st.markdown(f"<h3 style='text-align: center; color: {EMOTION_COLORS.get(emotion, '#808080')};'>{emotion.upper()}</h3>", 
                                                       unsafe_allow_html=True)
                                        
                                        st.metric("Confidence", f"{confidence:.2%}")
                                        st.metric("⚡ Time", f"{inf_time*1000:.0f}ms")
                            
                            # Comparison Analysis
                            if len(comparison_results) > 0:
                                st.markdown("---")
                                st.markdown("### 📊 Comparison Analysis")
                                
                                # Create comparison dataframe
                                comparison_data = []
                                for name, result in comparison_results.items():
                                    is_correct = (result['emotion'] == true_label) if true_label else None
                                    comparison_data.append({
                                        'Model': name,
                                        'Prediction': result['emotion'].upper(),
                                        'Confidence': f"{result['confidence']:.2%}",
                                        'Inference Time (ms)': f"{result['time']*1000:.1f}",
                                        'Accuracy': '✅ Correct' if is_correct else ('❌ Wrong' if is_correct is not None else 'N/A')
                                    })
                                
                                comp_df = pd.DataFrame(comparison_data)
                                st.dataframe(comp_df, use_container_width=True, hide_index=True)
                                
                                # Speed comparison chart
                                st.markdown("#### ⚡ Speed Comparison")
                                speed_fig = go.Figure(data=[
                                    go.Bar(
                                        x=list(comparison_results.keys()),
                                        y=[r['time']*1000 for r in comparison_results.values()],
                                        marker_color=['#1f77b4', '#ff7f0e', '#2ca02c'],
                                        text=[f"{r['time']*1000:.1f}ms" for r in comparison_results.values()],
                                        textposition='auto',
                                    )
                                ])
                                speed_fig.update_layout(
                                    xaxis_title='Model',
                                    yaxis_title='Inference Time (ms)',
                                    showlegend=False,
                                    height=300
                                )
                                st.plotly_chart(speed_fig, use_container_width=True)
                                
                                # Confidence comparison chart
                                st.markdown("#### 🎯 Confidence Comparison")
                                conf_fig = go.Figure(data=[
                                    go.Bar(
                                        x=list(comparison_results.keys()),
                                        y=[r['confidence'] for r in comparison_results.values()],
                                        marker_color=['#1f77b4', '#ff7f0e', '#2ca02c'],
                                        text=[f"{r['confidence']:.2%}" for r in comparison_results.values()],
                                        textposition='auto',
                                    )
                                ])
                                conf_fig.update_layout(
                                    xaxis_title='Model',
                                    yaxis_title='Confidence',
                                    yaxis=dict(range=[0, 1]),
                                    showlegend=False,
                                    height=300
                                )
                                st.plotly_chart(conf_fig, use_container_width=True)
                                
                                # Agreement analysis
                                predictions = [r['emotion'] for r in comparison_results.values()]
                                unique_predictions = set(predictions)
                                
                                if len(unique_predictions) == 1:
                                    st.success("✅ All models agree on the prediction!")
                                else:
                                    st.warning(f"⚠️ Models disagree. Predictions: {', '.join(set(predictions))}")
                                
                                # Winner determination
                                st.markdown("#### 🏆 Best Performing Model")
                                
                                if true_label:
                                    # Check which models are correct
                                    correct_models = [name for name, r in comparison_results.items() 
                                                    if r['emotion'] == true_label]
                                    
                                    if correct_models:
                                        if len(correct_models) == 1:
                                            winner = correct_models[0]
                                            winner_conf = comparison_results[winner]['confidence']
                                            st.success(f"🏆 **{winner}** - Only correct prediction with {winner_conf:.2%} confidence")
                                        else:
                                            # Multiple correct, choose highest confidence
                                            winner = max(correct_models, 
                                                       key=lambda x: comparison_results[x]['confidence'])
                                            winner_conf = comparison_results[winner]['confidence']
                                            st.success(f"🏆 **{winner}** - Highest confidence ({winner_conf:.2%}) among correct predictions")
                                    else:
                                        st.error("❌ None of the models predicted correctly")
                                else:
                                    # No true label, choose highest confidence
                                    winner = max(comparison_results.keys(), 
                                               key=lambda x: comparison_results[x]['confidence'])
                                    winner_conf = comparison_results[winner]['confidence']
                                    winner_speed = comparison_results[winner]['time']*1000
                                    st.info(f"💡 **{winner}** - Highest confidence: {winner_conf:.2%} (Time: {winner_speed:.1f}ms)")
                                
                                # Performance summary
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    fastest = min(comparison_results.keys(), 
                                                key=lambda x: comparison_results[x]['time'])
                                    fastest_time = comparison_results[fastest]['time']*1000
                                    st.metric("⚡ Fastest Model", fastest, f"{fastest_time:.1f}ms")
                                
                                with col2:
                                    most_confident = max(comparison_results.keys(), 
                                                       key=lambda x: comparison_results[x]['confidence'])
                                    highest_conf = comparison_results[most_confident]['confidence']
                                    st.metric("🎯 Most Confident", most_confident, f"{highest_conf:.2%}")
                                
                                with col3:
                                    avg_time = np.mean([r['time']*1000 for r in comparison_results.values()])
                                    st.metric("📊 Avg Time", f"{avg_time:.1f}ms")
                        
                        else:
                            # Single model prediction
                            emotion, confidence, all_probs, inf_time, error = predict_emotion_with_timing(
                                model, processor, audio_array, sr
                            )
                            
                            if error:
                                st.error(error)
                            elif emotion is not None:
                                # Check if prediction is correct
                                is_correct = (emotion == true_label) if true_label else None
                                
                                # Check if disgust is dominating
                                disgust_prob = all_probs.get('disgust', 0)
                                
                                if disgust_prob > 0.5:
                                    st.warning("""
                                    ⚠️ **High Disgust Probability Detected!**
                                    
                                    Kemungkinan penyebab:
                                    1. Preprocessing mismatch dengan training data
                                    2. Audio characteristics berbeda dari RAVDESS
                                    3. Coba aktifkan "Trim Silence" dan "Fixed Length" di sidebar
                                    4. Atau gunakan Compare All Models untuk hasil lebih robust
                                    """)
                                
                                # Display prediction result
                                col1, col2 = st.columns([1, 2])
                                
                                with col1:
                                    st.markdown("### 🎯 Prediction Result")
                                    emoji = EMOTION_EMOJIS.get(emotion, '🎭')
                                    st.markdown(f"<h1 style='text-align: center; font-size: 5rem;'>{emoji}</h1>", 
                                               unsafe_allow_html=True)
                                    
                                    # Show correctness if true label available
                                    if is_correct is not None:
                                        if is_correct:
                                            st.markdown(f"<h2 style='text-align: center; color: green;'>{emotion.upper()} ✅</h2>", 
                                                       unsafe_allow_html=True)
                                            st.success("Prediction is CORRECT!")
                                        else:
                                            st.markdown(f"<h2 style='text-align: center; color: red;'>{emotion.upper()} ❌</h2>", 
                                                       unsafe_allow_html=True)
                                            st.error(f"Prediction is WRONG! Expected: {true_label.upper()}")
                                    else:
                                        st.markdown(f"<h2 style='text-align: center; color: {EMOTION_COLORS.get(emotion, '#808080')};'>{emotion.upper()}</h2>", 
                                                   unsafe_allow_html=True)
                                    
                                    st.metric("Confidence", f"{confidence:.2%}")
                                    st.metric("⚡ Inference Time", f"{inf_time*1000:.0f}ms")
                                
                                with col2:
                                    st.markdown("### 📊 Probability Distribution")
                                    fig_probs = plot_emotion_probabilities(all_probs, EMOTION_COLORS)
                                    st.plotly_chart(fig_probs, use_container_width=True)
                            
                            # Audio visualizations
                            st.markdown("---")
                            st.markdown("### 🔊 Audio Analysis")
                            
                            viz_col1, viz_col2 = st.columns(2)
                            
                            with viz_col1:
                                st.markdown("#### Waveform")
                                fig_wave = plot_waveform(audio_array, sr)
                                if fig_wave:
                                    st.pyplot(fig_wave)
                            
                            with viz_col2:
                                st.markdown("#### Mel-Spectrogram")
                                fig_spec = plot_spectrogram(audio_array, sr)
                                if fig_spec:
                                    st.pyplot(fig_spec)
                            
                            # Additional features
                            with st.expander("📈 Show Advanced Audio Features"):
                                fig_features = plot_audio_features(audio_array, sr)
                                if fig_features:
                                    st.pyplot(fig_features)
                            
                            # Audio statistics
                            with st.expander("📋 Audio Statistics"):
                                col1, col2, col3, col4 = st.columns(4)
                                
                                duration = len(audio_array) / sr
                                rms_energy = np.sqrt(np.mean(audio_array**2))
                                zcr = librosa.feature.zero_crossing_rate(audio_array)[0]
                                spectral_centroid = librosa.feature.spectral_centroid(
                                    y=audio_array, sr=sr
                                )[0]
                                
                                col1.metric("Duration", f"{duration:.2f}s")
                                col2.metric("RMS Energy", f"{rms_energy:.4f}")
                                col3.metric("Avg ZCR", f"{np.mean(zcr):.4f}")
                                col4.metric("Avg Spectral Centroid", f"{np.mean(spectral_centroid):.0f} Hz")
            else:
                st.info("👆 Please upload an audio file or select a dataset sample")
    
    with tab2:
        st.header("📊 RAVDESS Dataset Explorer")
        
        if df_dataset is not None:
            # Dataset statistics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Samples", len(df_dataset))
            with col2:
                st.metric("Emotions", df_dataset['label'].nunique())
            with col3:
                st.metric("Actors", 24)
            with col4:
                st.metric("Duration", "~3s each")
            
            st.markdown("---")
            
            # Distribution plot
            st.markdown("### Emotion Distribution")
            fig_dist = plot_dataset_distribution(df_dataset)
            st.plotly_chart(fig_dist, use_container_width=True)
            
            # Distribution table
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown("### 📋 Detailed Distribution")
                emotion_counts = df_dataset['label'].value_counts().sort_index()
                dist_df = pd.DataFrame({
                    'Emotion': [f"{EMOTION_EMOJIS.get(e, '')} {e.upper()}" for e in emotion_counts.index],
                    'Count': emotion_counts.values,
                    'Percentage': [f"{(c/len(df_dataset)*100):.1f}%" for c in emotion_counts.values]
                })
                st.dataframe(dist_df, use_container_width=True, hide_index=True)
            
            with col2:
                st.markdown("### 🎨 Color Legend")
                for emotion in sorted(EMOTION_COLORS.keys()):
                    st.markdown(f"""
                    <div style='background-color: {EMOTION_COLORS[emotion]}22; 
                         padding: 0.5rem; border-radius: 0.25rem; 
                         border-left: 4px solid {EMOTION_COLORS[emotion]}; margin: 0.25rem 0;'>
                        {EMOTION_EMOJIS.get(emotion, '')} {emotion.upper()}
                    </div>
                    """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Sample waveforms
            st.markdown("### 🎵 Sample Waveforms")
            if st.button("🔄 Generate New Samples"):
                st.rerun()
            
            fig_samples = plot_sample_waveforms(df_dataset)
            st.pyplot(fig_samples)
            
            # Browse dataset
            with st.expander("🔍 Browse Dataset"):
                st.dataframe(
                    df_dataset[['filename', 'label']],
                    use_container_width=True,
                    height=400
                )
        else:
            st.warning("Dataset tidak ditemukan. Pastikan path dataset sudah benar di sidebar.")
            st.info("""
            **Expected structure:**
            ```
            ./Dataset/
            └── audio_speech_actors_01-24/
                ├── Actor_01/
                │   ├── 03-01-01-01-01-01-01.wav
                │   └── ...
                ├── Actor_02/
                └── ...
            ```
            """)
    
    with tab3:
        st.header("📈 Model Performance Comparison")
        
        st.markdown("""
        Perbandingan performa tiga pendekatan fine-tuning:
        - **Vanilla Fine-tuning**: Fine-tuning langsung tanpa pre-training tambahan
        - **TAPT**: Task-Adaptive Pre-Training sebelum fine-tuning
        - **Pseudo-TAPT**: Menggunakan pseudo-labeling untuk augmentasi data
        """)
        
        # Performance comparison chart
        fig_comparison = create_comparison_chart(model_performance)
        st.plotly_chart(fig_comparison, use_container_width=True)
        
        # Detailed metrics table
        st.markdown("### 📋 Detailed Metrics")
        df_performance = pd.DataFrame(model_performance).T
        df_performance['Accuracy'] = df_performance['Accuracy'].apply(lambda x: f"{x:.2%}")
        df_performance['F1 Score'] = df_performance['F1 Score'].apply(lambda x: f"{x:.2%}")
        st.dataframe(df_performance, use_container_width=True)
        
        # Insights
        st.markdown("### 💡 Key Insights")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.info("""
            **Vanilla Fine-tuning**
            - Baseline yang solid
            - Akurasi: 82.64%
            - Cepat dan efisien
            - Cocok untuk quick deployment
            """)
        
        with col2:
            st.warning("""
            **TAPT**
            - Pre-training tambahan
            - Akurasi: 71.18%
            - Butuh tuning lebih lanjut
            - Potential untuk improvement
            """)
        
        with col3:
            st.success("""
            **Pseudo-TAPT (Best)**
            - Dengan pseudo-labeling
            - Akurasi: ~83.3%
            - Memanfaatkan unlabeled data
            - Best overall performance
            """)
    
    with tab4:
        st.header("ℹ️ About This Dashboard")
        
        st.markdown("""
        ### 🎯 Tentang Proyek
        
        Dashboard ini mendemonstrasikan **Speech Emotion Recognition (SER)** menggunakan model 
        **Wav2Vec2** yang di-fine-tune pada dataset RAVDESS.
        
        ### 🔥 New Feature: Model Comparison Mode
        
        Aktifkan **"Compare All Models"** untuk:
        - ⚡ Membandingkan kecepatan inference ketiga model
        - 🎯 Melihat tingkat akurasi setiap model
        - 📊 Analisis confidence level
        - 🏆 Menentukan pendekatan fine-tuning terbaik 
        - ✅ Validasi prediksi dengan true label
        
        ### 📚 Dataset: RAVDESS
        
        **Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)** berisi:
        - 24 aktor profesional (12 pria, 12 wanita)
        - 8 emosi: neutral, calm, happy, sad, angry, fear, disgust, surprise
        - 1,440 file audio speech
        - Format: 16-bit, 48kHz WAV files
        
        ### 🤖 Model Architecture
        
        **Wav2Vec2** adalah model self-supervised learning dari Facebook AI yang:
        - Pre-trained pada ribuan jam audio tanpa label
        - Mengekstrak representasi speech yang kuat
        - Fine-tuned untuk klasifikasi emosi
        
        ### 🔬 Three Approaches
        
        1. **Vanilla Fine-tuning**
           - Langsung fine-tune model pre-trained
           - Baseline approach
           - Akurasi: 82.64%
        
        2. **TAPT (Task-Adaptive Pre-Training)**
           - Pre-training tambahan pada domain target
           - Menggunakan unlabeled audio data
           - Akurasi: 71.18%
        
        3. **Pseudo-TAPT**
           - Kombinasi TAPT dengan pseudo-labeling
           - Augmentasi data menggunakan prediksi model
           - Akurasi: 83.33% (Best!)
        
        ### 🎨 Features
        
        - **Real-time Prediction**: Upload audio dan dapatkan prediksi emosi
        - **🔥 Model Comparison**: Bandingkan kecepatan & akurasi ketiga model sekaligus
        - **⚡ Performance Metrics**: Lihat inference time dan confidence untuk setiap model
        - **🏆 Winner Detection**: Sistem otomatis menentukan model terbaik
        - **✅ Accuracy Validation**: Cek apakah prediksi benar (untuk dataset samples)
        - **🔧 Advanced Preprocessing**: 
          - Trim Silence
          - Fixed Length (Pad/Crop)
          - Pre-emphasis Filter
          - Noise Reduction
          - Multiple Normalization Methods (Peak/RMS)
          - Quick Presets (RAVDESS, TESS, Minimal, Aggressive)
        - **Interactive Visualizations**: Waveform, spectrogram, dan audio features
        - **Dataset Explorer**: Analisis distribusi dan sample data
        - **Detailed Analysis**: Probabilitas untuk semua kelas emosi
        - **Cross-Dataset Testing**: Support untuk TESS dan dataset lainnya
        
        ### 🛠️ Technology Stack
        
        - **Framework**: Streamlit
        - **Deep Learning**: PyTorch, Transformers (Hugging Face)
        - **Audio Processing**: librosa, soundfile
        - **Visualization**: Matplotlib, Plotly, Seaborn
        - **Model**: facebook/wav2vec2-base
        
        ### 📊 Performance Metrics
        
        | Model | Accuracy | F1 Score | Avg Speed |
        |-------|----------|----------|-----------|
        | Vanilla Fine-tuning | 82.64% | 82.39% | ~80ms |
        | TAPT | 71.18% | 70.00% | ~90ms |
        | Pseudo-TAPT | 83.33% | 83.00% | ~85ms |
        
        ### 👨‍💻 Usage Tips
        
        1. **Mode Single model**: Pilih satu model untuk prediksi cepat
        2. **Comparison Mode**: Aktifkan untuk analisis mendalam dan validasi
        3. **Dataset Samples**: Gunakan RAVDESS samples untuk melihat accuracy validation
        4. **Preprocessing**: Sesuaikan dengan karakteristik audio Anda
        
        ### 🏆 When to Use Comparison Mode
        
        - Testing model reliability
        - Evaluating model performance
        - Finding the best model for your use case
        - Validating predictions with ground truth
        - Research and analysis purposes
        
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

    # Footer
    st.markdown("---")
    footer = """
    <style>
    .footer {
        background-color: var(--secondary-background-color);
        width: 100%;
        text-align: center;
        font-size: 14px;
        padding: 15px 0 10px 0;
        margin-top: 50px;
        border-top: 1px solid #eaeaea;
    }
    </style>
    <div class="footer">
        Mk Praktikum unggulan sd<br>
        May 2025
    </div>
    """

    st.markdown(footer, unsafe_allow_html=True)