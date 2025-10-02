import os
import shutil
import tempfile
import fitz
import cv2
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor
import logging

# Import dari file lain di proyek Anda
from .modules.page_classifier import classify_page_by_keywords
from .modules.summarizer import generate_summary
from .modules.signature_detector import detect_signature
from .modules.dl_classifier import predict_page_class

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# --- TEMPLATE DOKUMEN ---
VERIFICATION_TEMPLATES = {
    "VERIFIKASI_BAUT": [
        {"kategori": "Administrasi Proyek", "name": "Berita Acara Uji Terima (BAUT)"},
        {"kategori": "Administrasi Proyek", "name": "Surat Permintaan Uji Terima dari Mitra"},
        {"kategori": "Administrasi Proyek", "name": "SK/Penunjukan Team Uji Terima"},
        {"kategori": "Administrasi Proyek", "name": "Nota Dinas Pelaksanaan Uji Terima"},
        {"kategori": "Administrasi Proyek", "name": "Daftar Hadir Uji Terima"},
        {"kategori": "Administrasi Proyek", "name": "Laporan Uji Terima"},
        {"kategori": "Administrasi Proyek", "name": "BA Lapangan"},
        {"kategori": "Lampiran Teknis & Pengukuran", "name": "As-Built Drawing / Red Line Drawing"},
        {"kategori": "Lampiran Teknis & Pengukuran", "name": "Bill of Quantity (BoQ) UT"},
        {"kategori": "Lampiran Teknis & Pengukuran", "name": "OTDR Report"},
        {"kategori": "Lampiran Teknis & Pengukuran", "name": "Form OPM"},
        {"kategori": "Lampiran Eviden Foto & Material", "name": "Foto Kegiatan Uji Terima"},
        {"kategori": "Lampiran Eviden Foto & Material", "name": "Foto Material terpasang sesuai BOQ"},
        {"kategori": "Lampiran Eviden Foto & Material", "name": "Foto Pengukuran OPM"},
        {"kategori": "Lampiran Eviden Foto & Material", "name": "Foto Roll Meter / Fault Locator"},
        {"kategori": "Validasi Akhir", "name": "Tanda Tangan Pejabat Berwenang"}
    ],
    "VERIFIKASI_BACT": [
        {"kategori": "Administrasi Pengujian", "name": "Berita Acara Test Commissioning (BACT)"},
        {"kategori": "Administrasi Pengujian", "name": "Daftar Hadir Test Commissioning"},
        {"kategori": "Lampiran Teknis & Pengujian", "name": "Laporan Hasil Pekerjaan Selesai 100%"},
        {"kategori": "Lampiran Teknis & Pengujian", "name": "BOQ CT"},
        {"kategori": "Lampiran Teknis & Pengujian", "name": "Berita Acara Barang Tiba (BBA)"},
        {"kategori": "Lampiran Teknis & Pengujian", "name": "OTDR Report"},
        {"kategori": "Lampiran Teknis & Pengujian", "name": "Red Line Drawing (RLD)"},
        {"kategori": "Lampiran Eviden", "name": "Foto Dokumentasi Test Comm"},
        {"kategori": "Lampiran Eviden", "name": "Foto Capture Survey Address"},
        {"kategori": "Lampiran Eviden", "name": "Foto Pengukuran OPM"},
        {"kategori": "Validasi Akhir", "name": "Tanda Tangan Para Pihak"}
    ]
}

_easy_reader = None
def get_easyocr_reader(langs: List[str] = ['id', 'en'], force_gpu: bool = None):
    if not EASYOCR_AVAILABLE:
        raise RuntimeError("EasyOCR tidak tersedia.")
    global _easy_reader
    if _easy_reader is not None:
        return _easy_reader
    use_gpu = (TORCH_AVAILABLE and torch.cuda.is_available()) if force_gpu is None else force_gpu
    _easy_reader = easyocr.Reader(langs, gpu=use_gpu, verbose=False)
    print(f"✅ EasyOCR initialized | GPU={'Aktif' if use_gpu else 'Tidak Aktif (CPU Mode)'}")
    return _easy_reader

def easyocr_extract_text(image_path: str, min_conf: float = 0.25) -> str:
    try:
        reader = get_easyocr_reader()
        img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            print(f"Peringatan: Gagal membaca file gambar: {image_path}")
            return ""
        results = reader.readtext(img_bgr)
        return " ".join([t.strip() for (_, t, conf) in results if t and conf >= min_conf])
    except Exception as e:
        print(f"Error saat menjalankan OCR pada {image_path}: {e}")
        return ""

def compare_with_template_smart(pages_data: List[Dict[str, Any]], doc_type: str) -> List[Dict[str, Any]]:
    template = VERIFICATION_TEMPLATES.get(doc_type, [])
    if not template:
        return [{"name": "Error", "status": "TIDAK OK", "keterangan": "Tipe dokumen tidak valid.", "kategori": "Error"}]

    results = []
    detected_classes = {p['class'] for p in pages_data}
    class_map = {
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

    for item in template:
        name, kategori = item.get("name", "ITEM"), item.get("kategori", "-")
        if "Tanda Tangan" in name:
            continue
        target_class = class_map.get(name)
        found = target_class in detected_classes if target_class else False
        if not found and "Foto" in name:
            if "EVIDENCE_PHOTO_UMUM" in detected_classes:
                found = True
        status, ket = ("OK", "DITEMUKAN") if found else ("TIDAK OK", "TIDAK DITEMUKAN")
        results.append({"name": name, "status": status, "keterangan": ket, "kategori": kategori})

    signature_item_name = "Tanda Tangan Pejabat Berwenang" if doc_type == "VERIFIKASI_BAUT" else "Tanda Tangan Para Pihak"
    signature_page_found = None
    relevant_classes_for_signature = ['BAUT', 'BACT', 'LAPORAN_UT']
    for page in pages_data:
        if page['class'] in relevant_classes_for_signature:
            if detect_signature(page['path']):
                signature_page_found = page['page_num']
                break
    ttd_item = {
        "name": signature_item_name,
        "kategori": "Validasi Akhir",
        "status": "OK" if signature_page_found else "TIDAK OK",
        "keterangan": f"DITEMUKAN DI HALAMAN {signature_page_found}" if signature_page_found else "TIDAK DITEMUKAN"
    }
    results.append(ttd_item)
    return results

def process_verification_stream(pdf_path: str, doc_type: str):
    if not os.path.exists(pdf_path):
        yield {"status": "error", "message": "File tidak ditemukan"}
        return

    doc, temp_dir = None, tempfile.mkdtemp()
    try:
        yield {"status": "processing", "message": "🚀 Membuka PDF...", "progress": 0}
        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            yield {"status": "error", "message": f"Gagal membuka PDF: {e}"}
            return

        total_pages = len(doc)
        yield {"status": "processing", "message": f"📄 Total halaman: {total_pages}", "progress": 5}

        temp_paths = [os.path.join(temp_dir, f"page_{i}.jpg") for i in range(total_pages)]

        for i in range(total_pages):
            page = doc.load_page(i)
            pix = page.get_pixmap(dpi=200)
            pix.save(temp_paths[i])

        doc.close(); doc = None
        yield {"status": "processing", "message": "✅ PDF selesai dikonversi.", "progress": 20}

        def _classify_fuzzy(path_and_index):
            path, index = path_and_index
            
            # --- Prediksi model AI ---
            ai_class, ai_conf = predict_page_class(path)
            
            # --- OCR + fuzzy keyword ---
            text = easyocr_extract_text(path)
            fuzzy_class = classify_page_by_keywords(text)
            
            # --- Keputusan final ---
            if ai_class != "UNKNOWN" and ai_conf >= 0.75:
                final_class = ai_class
                reason = f"AI ({ai_class}) confidence {ai_conf:.2f}"
            elif fuzzy_class != "UNKNOWN":
                final_class = fuzzy_class
                reason = f"Fuzzy ({fuzzy_class}) fallback"
            else:
                final_class = "UNCLASSIFIED"
                reason = "Tidak ditemukan"

            # --- Logging hasil per halaman ---
            print("-" * 50)
            print(f"HALAMAN {index + 1}")
            print(f"  -> Prediksi AI       : {ai_class} (confidence: {ai_conf:.2f})")
            print(f"  -> Prediksi Keyword  : {fuzzy_class}")
            print(f"  ==> KEPUTUSAN FINAL  : {final_class} ({reason})")
            print("-" * 50)

            return {"class": final_class, "path": path, "page_num": index + 1, "text": text}

        processed_count, pages_data = 0, []
        with ThreadPoolExecutor(max_workers=1) as executor:
            tasks = executor.map(_classify_fuzzy, zip(temp_paths, range(total_pages)))
            for page_info in tasks:
                pages_data.append(page_info)
                processed_count += 1
                progress = int(((processed_count / total_pages) * 70) + 20)
                message = f"🤖 Menganalisis halaman {processed_count}/{total_pages}..."
                yield {"status": "processing", "message": message, "progress": progress}

        yield {"status": "processing", "message": "🔍 Menyusun hasil akhir...", "progress": 95}
        results = compare_with_template_smart(pages_data, doc_type)
        all_texts, all_classes = [p.get('text', '') for p in pages_data], [p['class'] for p in pages_data]
        summary = generate_summary(all_texts, all_classes)
        ok, total = sum(1 for r in results if r["status"] == "OK"), len(results) or 1
        score = round(100 * ok / total, 2)
        level = "Baik" if score >= 70 else "Perlu Diperiksa"
        final_data = {"results": results, "score": score, "level": level, "summary": summary}
        yield {"status": "done", "data": final_data}

    except Exception as e:
        logging.error(f"Terjadi Error di stream: {e}", exc_info=True)
        yield {"status": "error", "message": str(e)}
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def verifikasi_dokumen_fuzzy(file_path: str):
    doc_type = "VERIFIKASI_BAUT" 
    verification_generator = process_verification_stream(file_path, doc_type)
    final_result = {}
    for result in verification_generator:
        if result.get("status") == "done":
            final_result = result.get("data", {})
            break
        elif result.get("status") == "error":
            raise Exception(result.get("message", "Terjadi error tidak diketahui saat verifikasi."))
    if not final_result:
        raise Exception("Proses verifikasi tidak menghasilkan output akhir.")
    skor = final_result.get("score", 0)
    hasil_verifikasi = "Lolos" if skor >= 70 else "Tidak Lolos"
    detail_hasil, ringkasan = final_result.get("results", []), final_result.get("summary", "Tidak ada ringkasan.")
    return hasil_verifikasi, detail_hasil, ringkasan, skor