"""Antarmuka Streamlit untuk klasifikasi penulis tulisan tangan.

Model, label, dan preprocessing diambil dari paket `writer_id`, yang identik dengan
notebook `KlasifikasiDataCitra_Kel14.ipynb` (model dari folder `saved_models/`).
"""

from pathlib import Path

import streamlit as st
from PIL import Image

from writer_id import available_models, best_model_name, config, get_predictor

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_predictor(model_name: str):
    """Memuat model + label sekali saja (ter-cache selama aplikasi berjalan)."""
    return get_predictor(model_name)


def input_size_text(predictor) -> str:
    """Ukuran input model, sama dengan notebook: 64 × 768 (tinggi × lebar)."""
    height, width = config.CNN_IMG_SIZE if predictor.spec["kind"] == "keras" else config.GLCM_SHAPE
    return f"{height} × {width} piksel (tinggi × lebar)"


def path_label(path: Path) -> str:
    """Menghasilkan path singkat dengan pemisah / agar mudah dibaca."""
    return path.relative_to(ROOT).as_posix()


def render_status(model_error, labels_error):
    if not model_error and not labels_error:
        status_text = "Model dan label siap digunakan."
        status_class = "status-ready"
    else:
        problems = []
        if model_error:
            problems.append("model belum tersedia")
        if labels_error:
            problems.append("label belum siap")
        status_text = "Perlu diperiksa: " + " dan ".join(problems) + "."
        status_class = "status-warning"

    st.markdown(
        f'<div class="system-status {status_class}">'
        f'<span class="status-dot"></span><div><strong>Status sistem</strong>'
        f'<div>{status_text}</div></div></div>',
        unsafe_allow_html=True,
    )
    if model_error or labels_error:
        with st.expander("Lihat detail status"):
            if model_error:
                st.write(f"Model: {model_error}")
            if labels_error:
                st.write(f"Label: {labels_error}")


def main():
    st.set_page_config(page_title="Klasifikasi Penulis", page_icon=None, layout="wide")
    st.markdown(
        """
        <style>
        :root { --navy: #172554; --blue: #4f46e5; --cyan: #0891b2; --muted: #64748b; --line: #dbe4f0; --ink: #0f172a; }
        .stApp { background: radial-gradient(circle at 92% -8%, #dbeafe 0, #f8fafc 30rem, #f8fafc 100%); color: var(--ink); }
        .block-container { max-width: 1240px; padding: 1.5rem 3.2rem 4.5rem; }
        .app-header { display: flex; align-items: center; gap: 14px; background: rgba(255,255,255,.78); border: 1px solid rgba(219,228,240,.9); border-radius: 20px; padding: 14px 18px; margin-bottom: 48px; box-shadow: 0 16px 38px rgba(30, 41, 59, .08); backdrop-filter: blur(14px); }
        .brand-mark { width: 46px; height: 46px; border-radius: 15px; background: linear-gradient(135deg, var(--navy), var(--blue) 58%, var(--cyan)); color: white; display: flex; align-items: center; justify-content: center; font-size: 15px; font-weight: 800; letter-spacing: .04em; box-shadow: 0 9px 20px rgba(79,70,229,.28); }
        .brand-name { color: var(--navy); font-size: 12px; font-weight: 850; letter-spacing: .1em; text-transform: uppercase; }
        .brand-subtitle { color: var(--muted); font-size: 12px; margin-top: 4px; }
        .page-title { color: var(--navy); font-size: clamp(2rem, 4vw, 3.15rem); font-weight: 850; letter-spacing: -.05em; line-height: 1.05; margin: 0 0 12px; }
        .page-description { color: var(--muted); font-size: 1.02rem; line-height: 1.7; margin: 0 0 30px; max-width: 680px; }
        .system-status { display: flex; gap: 12px; align-items: center; border: 1px solid var(--line); border-radius: 14px; padding: 13px 16px; margin-bottom: 25px; font-size: 13px; color: #475569; background: rgba(255,255,255,.8); box-shadow: 0 7px 18px rgba(15,23,42,.035); }
        .system-status strong { display: block; color: var(--navy); font-size: 14px; margin-bottom: 2px; }
        .status-ready { background: #f8fafc; }
        .status-warning { background: #fffbeb; border-color: #f1d48a; }
        .status-dot { width: 9px; height: 9px; min-width: 9px; border-radius: 50%; background: #f59e0b; }
        .status-ready .status-dot { background: #16a34a; }
        .section-heading { color: var(--navy); font-size: 19px; font-weight: 850; letter-spacing: -.02em; margin: 32px 0 6px; }
        .section-description { color: var(--muted); font-size: 13px; margin: 0 0 14px; }
        .upload-panel { border: 1px dashed #818cf8; border-radius: 22px; background: linear-gradient(145deg, rgba(255,255,255,.96), rgba(239,246,255,.82)); padding: 30px 30px 24px; margin-bottom: 30px; box-shadow: 0 14px 30px rgba(15, 23, 42, .065); }
        .upload-panel-title { color: var(--navy); font-size: 17px; font-weight: 750; text-align: center; }
        .upload-panel-note { color: var(--muted); font-size: 13px; text-align: center; margin: 5px 0 18px; }
        .image-card, .result-card { border: 1px solid var(--line); border-radius: 20px; background: rgba(255,255,255,.94); padding: 21px; box-shadow: 0 12px 28px rgba(15, 23, 42, .06); min-height: 100%; }
        .card-heading { color: var(--navy); font-size: 16px; font-weight: 750; margin-bottom: 12px; }
        .info-line { color: #475569; font-size: 13px; padding: 9px 0; border-bottom: 1px solid #f1f5f9; }
        .info-line:last-child { border-bottom: 0; }
        [data-testid="stSidebar"] { border-right: 1px solid var(--line); background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%); }
        [data-testid="stSidebar"] h2 { color: var(--navy); }
        [data-testid="stFileUploader"] { background: rgba(248,250,255,.85); border: 1px solid #dbe4ff; border-radius: 15px; padding: 11px; transition: border-color .2s, background .2s; }
        [data-testid="stFileUploader"]:hover { background: #eef2ff; border-color: #818cf8; }
        [data-testid="stMetric"] { background: #f8faff; border: 1px solid #e0e7ff; border-radius: 13px; padding: 14px 16px; }
        [data-testid="stDataFrame"], .stTable { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
        .stTable table { font-size: .9rem; }
        .stTable thead tr { background: #eef2ff; }
        .stProgress > div > div { background: linear-gradient(90deg, var(--blue), var(--cyan)); }
        button, input, textarea, [role="tab"] { outline-color: var(--blue); }
        button:focus-visible, input:focus-visible, textarea:focus-visible, [role="tab"]:focus-visible { outline: 3px solid rgba(79,70,229,.3); outline-offset: 2px; }
        .sidebar-stat { background: #f8fafc; border: 1px solid #e7edf5; border-radius: 9px; padding: 10px 12px; margin: 8px 0; }
        .sidebar-stat-label { color: #64748b; font-size: 11px; text-transform: uppercase; letter-spacing: .06em; }
        .sidebar-stat-value { color: #14213d; font-size: 15px; font-weight: 700; margin-top: 3px; }
        .confidence-box { background: linear-gradient(135deg, #eef2ff, #ecfeff); border: 1px solid #bfdbfe; border-radius: 14px; padding: 14px; margin: 13px 0; color: #1e3a8a; }
        @media (max-width: 700px) {
            .block-container { padding: 1.25rem 1rem 3rem; }
            .app-header { margin-bottom: 28px; padding: 13px 14px; }
            .brand-subtitle { font-size: 11px; }
            .upload-panel { padding: 20px 14px 16px; }
            .image-card, .result-card { padding: 15px; }
            .section-heading { margin-top: 24px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="app-header"><div class="brand-mark">HW</div>'
        '<div><div class="brand-name">Handwriting Classification</div>'
        '<div class="brand-subtitle">Machine learning application</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="page-title">Klasifikasi Penulis Tulisan Tangan</div>', unsafe_allow_html=True)
    st.markdown('<p class="page-description">Unggah gambar tulisan tangan untuk mendapatkan prediksi penulis secara otomatis.</p>', unsafe_allow_html=True)

                                                                                               
    predictor = None
    labels = []
    model_error = None
    labels_error = None
    models = available_models()
    best_model = best_model_name()                                                      
    if not models:
        model_error = f"Belum ada model di folder {config.MODEL_DIR.name}/. Jalankan notebook terlebih dahulu."
    with st.sidebar:
        st.markdown('<div class="brand-name">INFORMASI APLIKASI</div>', unsafe_allow_html=True)
        st.markdown("### Klasifikasi Penulis")
        st.caption("Antarmuka prediksi tulisan tangan.")
        st.divider()
        model_name = None
        if models:
            names = {name: config.MODELS[name]["display_name"] for name in models}
            model_name = st.selectbox(
                "Model", models, index=models.index(best_model) if best_model in models else 0,
                format_func=lambda name: names[name] + (" (terbaik)" if name == best_model else ""))
    if model_name:
        try:
            with st.spinner("Memuat model..."):
                predictor = load_predictor(model_name)
            labels = predictor.classes
        except Exception as error:
            model_error = f"Model gagal dimuat: {error}"
    if predictor is not None and not labels:
        labels_error = "Daftar label kosong."

    with st.sidebar:
        if predictor is not None:
            accuracy = predictor.meta.get("test_accuracy", {}).get(predictor.model_name)
            st.markdown(f'<div class="sidebar-stat"><div class="sidebar-stat-label">Ukuran input</div><div class="sidebar-stat-value">{input_size_text(predictor)}</div></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="sidebar-stat"><div class="sidebar-stat-label">Jumlah kelas</div><div class="sidebar-stat-value">{len(labels)} penulis</div></div>', unsafe_allow_html=True)
            if accuracy is not None:
                st.markdown(f'<div class="sidebar-stat"><div class="sidebar-stat-label">Akurasi data uji</div><div class="sidebar-stat-value">{accuracy * 100:.2f}%</div></div>', unsafe_allow_html=True)
        st.divider()
        st.caption("Model dilatih dengan potongan **satu kalimat** tulisan tangan. Gunakan gambar satu kalimat yang jelas, bukan foto satu halaman penuh.")

    render_status(model_error, labels_error)
    st.markdown('<div class="section-heading">Input gambar</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-description">Pilih salah satu cara untuk memasukkan gambar. Prediksi akan berjalan otomatis.</div>', unsafe_allow_html=True)
    st.markdown('<div class="upload-panel"><div class="upload-panel-title">Unggah gambar tulisan tangan</div><div class="upload-panel-note">JPG, JPEG, atau PNG hingga 200 MB</div>', unsafe_allow_html=True)
    source = st.tabs(["Upload dari perangkat", "Ambil gambar dari kamera"])
    with source[0]:
        image_source = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    with source[1]:
        camera_source = st.camera_input("Ambil foto tulisan tangan", label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)
    image_source = image_source if 'image_source' in locals() and image_source is not None else camera_source

    if image_source is None:
        st.markdown('<div class="system-status status-ready"><span class="status-dot"></span><div><strong>Menunggu gambar</strong><div>Pilih file atau ambil foto untuk memulai.</div></div></div>', unsafe_allow_html=True)
        return

    try:
        image = Image.open(image_source)
    except Exception as error:
        st.error(f"Gambar tidak dapat dibaca: {error}")
        return

    st.markdown('<div class="section-heading">Pratinjau dan informasi</div>', unsafe_allow_html=True)
    preview, details = st.columns([1.2, 1], gap="large")
    with preview:
        st.markdown('<div class="image-card"><div class="card-heading">Pratinjau gambar</div>', unsafe_allow_html=True)
        st.image(image, width="stretch")
        st.markdown('</div>', unsafe_allow_html=True)
    with details:
        st.markdown('<div class="image-card"><div class="card-heading">Gambar siap diproses</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="info-line"><b>Nama file</b><br>{getattr(image_source, "name", "foto-kamera")}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="info-line"><b>Dimensi asli</b><br>{image.width} × {image.height} piksel</div>', unsafe_allow_html=True)
        if predictor is not None:
            st.markdown(f'<div class="info-line"><b>Ukuran model</b><br>{input_size_text(predictor)}</div>', unsafe_allow_html=True)
        st.markdown('<div class="info-line"><b>Status</b><br>Menunggu proses prediksi otomatis</div></div>', unsafe_allow_html=True)

    if predictor is None or not labels:
        return

    try:
        with st.spinner("Memproses gambar..."):
                                                                                                     
            result = predictor.predict(image_source.getvalue(), top_k=5)
        label = result["label"]
        confidence = result["confidence"]
        st.markdown('<div class="section-heading">Hasil prediksi</div>', unsafe_allow_html=True)
        result_left, result_right = st.columns([1, 1.8], gap="large")
        with result_left:
            st.markdown('<div class="result-card"><div class="card-heading">Prediksi utama</div>', unsafe_allow_html=True)
            st.metric("Penulis terdeteksi", label)
            st.markdown(f'<div class="confidence-box"><b>Confidence</b><br><span style="font-size: 1.7rem; font-weight: 750;">{confidence * 100:.2f}%</span></div>', unsafe_allow_html=True)
            st.progress(min(max(confidence, 0.0), 1.0))
            st.caption(f"Model: {result['model_display_name']}")
            st.markdown('</div>', unsafe_allow_html=True)
        with result_right:
            st.markdown('<div class="result-card"><div class="card-heading">Lima kemungkinan tertinggi</div>', unsafe_allow_html=True)
            rows = [{"Peringkat": rank, "Penulis": item["label"], "Confidence": f"{item['probability'] * 100:.2f}%"} for rank, item in enumerate(result["top_k"], start=1)]
            st.table(rows)
            st.markdown('</div>', unsafe_allow_html=True)
    except Exception as error:
        st.error(f"Terjadi kesalahan saat melakukan prediksi: {error}")

                                        
if __name__ == "__main__":
    main()