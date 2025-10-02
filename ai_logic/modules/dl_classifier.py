import tensorflow as tf
import numpy as np
import json
import os
import keras
from tensorflow.keras.preprocessing.image import load_img, img_to_array

import cv2
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False

# --- Daftarkan fungsi kustom ---
@keras.saving.register_keras_serializable()
def grayscale_to_rgb(x):
    return tf.image.grayscale_to_rgb(x)

# --- Konfigurasi Path yang Disesuaikan dengan Struktur Folder Anda ---
AI_LOGIC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(AI_LOGIC_DIR, 'document_classifier_model.keras')
CLASS_NAMES_PATH = os.path.join(AI_LOGIC_DIR, 'class_names.json')

# --- Variabel Global untuk menyimpan Model & Nama Kelas ---
_model = None
_class_names = None

def _load_model_and_classes():
    """Memuat model dan nama kelas ke memori, HANYA SEKALI saat aplikasi dimulai."""
    global _model, _class_names
    if _model is None:
        try:
            if not os.path.exists(MODEL_PATH):
                raise FileNotFoundError(f"File model tidak ditemukan di: {MODEL_PATH}")
            if not os.path.exists(CLASS_NAMES_PATH):
                raise FileNotFoundError(f"File class_names.json tidak ditemukan di: {CLASS_NAMES_PATH}")

            _model = tf.keras.models.load_model(MODEL_PATH) 
            with open(CLASS_NAMES_PATH, 'r') as f:
                _class_names = json.load(f)
            print(f"✅ Model '{os.path.basename(MODEL_PATH)}' dan {len(_class_names)} kelas berhasil dimuat.")
        except Exception as e:
            print(f"❌ Gagal memuat model atau kelas: {e}")
            _model = None
            _class_names = None

def _get_easyocr_reader(langs=['id', 'en']):
    global _easy_reader
    if _easy_reader is None and EASYOCR_AVAILABLE:
        _easy_reader = easyocr.Reader(langs, gpu=False, verbose=False)
        print("✅ EasyOCR reader aktif (CPU mode)")
    return _easy_reader

def _ocr_extract_keywords(image_path: str) -> str:
    if not EASYOCR_AVAILABLE:
        return ""
    try:
        reader = _get_easyocr_reader()
        img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return ""
        results = reader.readtext(img_bgr)
        return " ".join([t.strip().lower() for (_, t, conf) in results if t and conf >= 0.3])
    except Exception as e:
        print(f"❌ OCR gagal di {image_path}: {e}")
        return ""

# --- Keyword Mapping untuk fuzzy ---
KEYWORD_CLASS_MAP = {
    "Berita Acara Uji Terima (BAUT)": "BAUT",
    "Laporan Hasil Pekerjaan Selesai 100%": "LAPORAN_100%",
    "Surat Permintaan Uji Terima dari Mitra": "SURAT_PERMINTAAN",
    "SK/Penunjukan Team Uji Terima": "SK_TEAM",
    "Nota Dinas Pelaksanaan Uji Terima": "NOTA_DINAS",
    "Daftar Hadir Uji Terima": "DAFTAR_HADIR_UT",
    "BA Lapangan": "BA_LAPANGAN",
    "As-Built Drawing / Red Line Drawing": "RLD",
    "Bill of Quantity (BoQ) UT": "BOQ_UT",
    "Laporan Uji Terima": "LAPORAN_UT",
    "OTDR Report": "OTDR_REPORT",
    "Form OPM": "FORM_OPM",
    "Foto Kegiatan Uji Terima": "FOTO_KEGIATAN",
    "Foto Material terpasang sesuai BOQ": "FOTO_MATERIAL",
    "Foto Pengukuran OPM": "FOTO_PENGUKURAN_OPM",
    "Foto Roll Meter / Fault Locator": "FOTO_ROLL_METER",
    "Tanda Tangan Pejabat Berwenang": "SIGNATURE",
    "Berita Acara Test Commissioning (BACT)": "BACT",
    "Daftar Hadir Test Commissioning": "DAFTAR_HADIR_CT",
    "BOQ CT": "BOQ_CT",
    "Berita Acara Barang Tiba (BBA)": "BERITA_ACARA_BARANG_TIBA",
    "Red Line Drawing (RLD)": "RLD",
    "Foto Dokumentasi Test Comm": "FOTO_KEGIATAN",
    "Foto Capture Survey Address": "FOTO_SURVEY_ADDRESS",
    "Tanda Tangan Para Pihak": "SIGNATURE",
}

def _fuzzy_classify_from_text(text: str) -> str:
    text = text.lower()
    for keyword, class_name in KEYWORD_CLASS_MAP.items():
        if keyword in text:
            return class_name
    return "UNKNOWN"

def predict_page_class(image_path: str, conf_threshold: float = 0.75):
    global _model, _class_names
    if _model is None or _class_names is None:
        return "UNKNOWN", 0.0

    try:
        # --- Prediksi AI ---
        img = load_img(image_path, target_size=(224, 224), color_mode="grayscale")
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        prediction = _model.predict(img_array, verbose=0)
        predicted_class_index = np.argmax(prediction)
        predicted_class_name = _class_names[predicted_class_index]
        confidence = float(np.max(prediction))

        # --- Fallback Fuzzy jika confidence rendah ---
        if confidence < conf_threshold:
            ocr_text = _ocr_extract_keywords(image_path)
            fuzzy_class = _fuzzy_classify_from_text(ocr_text)
            if fuzzy_class != "UNKNOWN":
                print(f"⚠️ AI confidence rendah ({confidence:.2f}) → pakai fuzzy '{fuzzy_class}'")
                return fuzzy_class, confidence

        return predicted_class_name, confidence

    except Exception as e:
        print(f"❌ Error prediksi di {image_path}: {e}")
        return "UNKNOWN", 0.0

# Load saat import pertama kali
_load_model_and_classes()
