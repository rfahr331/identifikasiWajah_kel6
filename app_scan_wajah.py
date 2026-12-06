"""
demonstrasi scan wajah kelompok 6 (computer vision/object detection)

buka kamera(atau menerima foto), mendeteksi wajah dengan model YOLO hasil latihan
tampilkan nama dan persentase kecocokan (beberapa kandidat teratas) untuk tiap wajah
cek apakah orang di depan kamera ANGGOTA KELOMPOK (ada di dataset) atau BUKAN ANGGOTA

PENGGUNAAN:
  pip install -r requirements.txt

  # Mode web (dibuka di browser, ada kamera langsung + unggah foto)
  python app_scan_wajah.py --model best.pt

  # Mode jendela kamera (OpenCV, tanpa browser)
  python app_scan_wajah.py --model best.pt --mode kamera

CATATAN:
  persentase adalah skor keyakinan YOLO untuk tiap nama, skor tiap nama bersifat independen
  jadi jumlahnya tidak harus 100%, angka bukan jaminan identitas pasti benar
"""
import argparse
import os
import sys
import time

import cv2

JUDUL = "Demonstrasi Identifikasi Wajah"
HIJAU = (0, 200, 0)
MERAH = (0, 0, 255)

# kalau model dilatih dengan kelas khusus untuk orang di luar dataset, nama kelasnya "bukan anggota"
NAMA_BUKAN_ANGGOTA = {"unknown", "bukan_anggota", "bukan anggota", "orang_lain", "tidak_dikenal"}

CATATAN = (
    "_Persentase adalah skor keyakinan model untuk tiap nama; skor tiap nama dihitung terpisah, "
    "jadi jumlahnya tidak harus 100%. Hasil ini simulasi untuk pembelajaran, bukan alat verifikasi identitas._"
)


# logika inti (tidak bergantung kamera atau model)
def persen(x):
    return f"{x * 100:.1f}%".replace(".", ",")


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    irisan = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    luas_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    luas_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    gabungan = luas_a + luas_b - irisan
    return irisan / gabungan if gabungan > 0 else 0.0


def kelompokkan(deteksi, min_deteksi=0.25, iou_min=0.5):
    """
    gabungkan kotak-kotak yang menumpuk di muka yang sama
    deteksi: daftar (x1, y1, x2, y2, conf, nama)
    satu wajah baru dibuat hanya dari kotak dengan conf >= min_deteksi; kotak berkeyakinan
    rendah cuma dipakai untuk skor tambahan jika menumpuk pada wajah yang sudah ada
    """
    urut = sorted(deteksi, key=lambda d: d[4], reverse=True)
    grup = []
    for x1, y1, x2, y2, conf, nama in urut:
        box = (x1, y1, x2, y2)
        target = next((g for g in grup if iou(g["box"], box) >= iou_min), None)
        if target is not None:
            target["skor"][nama] = max(target["skor"].get(nama, 0.0), conf)
        elif conf >= min_deteksi:
            grup.append({"box": tuple(int(v) for v in box), "skor": {nama: conf}})
    return grup


def putuskan(skor, kenal=0.60):
    """Menentukan anggota atau bukan anggota dari skor tiap nama pada satu wajah."""
    kecocokan = sorted(skor.items(), key=lambda kv: kv[1], reverse=True)
    nama, conf = kecocokan[0]
    kandidat = next(((n, c) for n, c in kecocokan if n.lower() not in NAMA_BUKAN_ANGGOTA), None)
    if nama.lower() in NAMA_BUKAN_ANGGOTA:
        anggota = False
    else:
        anggota = conf >= kenal
    return {"anggota": anggota, "nama": nama, "conf": conf,
            "kecocokan": kecocokan, "kandidat": kandidat}


def identifikasi(model, bgr, min_deteksi=0.25, kenal=0.60):
    hasil = model.predict(bgr, conf=0.05, iou=0.5, max_det=50, verbose=False)[0]
    nama_kelas = hasil.names
    deteksi = []
    for b in hasil.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        deteksi.append((x1, y1, x2, y2, float(b.conf[0]), nama_kelas[int(b.cls[0])]))
    wajah = []
    for g in kelompokkan(deteksi, min_deteksi):
        f = {"box": g["box"]}
        f.update(putuskan(g["skor"], kenal))
        wajah.append(f)
    wajah.sort(key=lambda f: f["box"][0])
    return wajah



# tampilan
def _teks(img, isi, x, y, warna, skala, tebal):
    """Menulis teks dengan latar gelap agar mudah dibaca. (x, y) = pojok kiri-atas teks."""
    h, w = img.shape[:2]
    (tw, th), dasar = cv2.getTextSize(isi, cv2.FONT_HERSHEY_SIMPLEX, skala, tebal)
    x = int(min(max(x, 0), max(0, w - tw - 6)))
    y = int(min(max(y, 0), max(0, h - th - dasar - 6)))
    cv2.rectangle(img, (x, y), (x + tw + 6, y + th + dasar + 6), (30, 30, 30), -1)
    cv2.putText(img, isi, (x + 3, y + th + 2), cv2.FONT_HERSHEY_SIMPLEX, skala, warna, tebal, cv2.LINE_AA)
    return y + th + dasar + 6


def gambar(bgr, wajah, top_k=3):
    img = bgr.copy()
    h, w = img.shape[:2]
    skala = max(0.5, w / 1000)
    tebal = max(1, int(round(w / 600)))
    garis = max(2, int(round(w / 350)))
    tinggi_baris = int(34 * skala) + 8

    for f in wajah:
        x1, y1, x2, y2 = f["box"]
        warna = HIJAU if f["anggota"] else MERAH
        cv2.rectangle(img, (x1, y1), (x2, y2), warna, garis)

        if f["anggota"]:
            judul = f"ANGGOTA: {f['nama']} {persen(f['conf'])}"
        else:
            judul = "BUKAN ANGGOTA"
        _teks(img, judul, x1, y1 - tinggi_baris, warna, skala, tebal + 1)

        y = y2 + 4
        for nama, c in f["kecocokan"][:top_k]:
            y = _teks(img, f"{nama}: {persen(c)}", x1, y, (255, 255, 255), skala * 0.8, tebal) + 2
    return img


def ringkasan(wajah, kenal):
    if not wajah:
        return "Tidak ada wajah terdeteksi."
    baris = []
    for i, f in enumerate(wajah, 1):
        if f["anggota"]:
            baris.append(f"### Wajah {i}: ANGGOTA KELOMPOK ({f['nama']}, {persen(f['conf'])})")
        else:
            if f["nama"].lower() in NAMA_BUKAN_ANGGOTA:
                alasan = f"model mengelompokkannya sebagai '{f['nama']}' ({persen(f['conf'])})"
            elif f["kandidat"]:
                alasan = (f"kecocokan tertinggi {f['kandidat'][0]} {persen(f['kandidat'][1])}, "
                          f"di bawah ambang {persen(kenal)}")
            else:
                alasan = "tidak ada kecocokan yang cukup"
            baris.append(f"### Wajah {i}: BUKAN ANGGOTA / TIDAK DIKENAL ({alasan})")
        baris.append("")
        baris.append("| Nama | Kecocokan |")
        baris.append("|---|---|")
        for nama, c in f["kecocokan"][:3]:
            baris.append(f"| {nama} | {persen(c)} |")
        baris.append("")
    baris.append(CATATAN)
    return "\n".join(baris)



# jendela kamera (OpenCV)
def jalankan_kamera(model, args):
    cap = cv2.VideoCapture(args.kamera)
    if not cap.isOpened():
        sys.exit("Kamera tidak bisa dibuka. Coba --kamera 1, atau tutup aplikasi lain yang memakai kamera.")
    os.makedirs("tangkapan", exist_ok=True)
    print("Tekan 'q' untuk keluar, 's' untuk menyimpan tangkapan layar ke folder 'tangkapan'.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        wajah = identifikasi(model, frame, args.min, args.kenal)
        tampil = gambar(frame, wajah)
        cv2.imshow(JUDUL + " (q = keluar, s = simpan)", tampil)
        tombol = cv2.waitKey(1) & 0xFF
        if tombol == ord("q"):
            break
        if tombol == ord("s"):
            nama_file = time.strftime("tangkapan/scan_%Y%m%d_%H%M%S.jpg")
            cv2.imwrite(nama_file, tampil)
            print("Tersimpan:", nama_file)

    cap.release()
    cv2.destroyAllWindows()



# mode web (pakai gradio)
def jalankan_web(model, args):
    try:
        import gradio as gr
    except ImportError:
        sys.exit("Gradio belum terpasang. Jalankan: pip install gradio")

    def proses(frame, ambang):
        if frame is None:
            return None, "Menunggu kamera atau foto..."
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        wajah = identifikasi(model, bgr, args.min, ambang)
        keluar = gambar(bgr, wajah)
        return cv2.cvtColor(keluar, cv2.COLOR_BGR2RGB), ringkasan(wajah, ambang)

    with gr.Blocks(title=JUDUL) as demo:
        gr.Markdown(
            f"# {JUDUL}\n"
            "Arahkan wajah ke kamera. Program menampilkan nama dan persentase kecocokan, "
            "serta menentukan apakah orang tersebut **anggota kelompok (ada di dataset)** atau **bukan anggota**."
        )
        ambang = gr.Slider(0.30, 0.95, value=args.kenal, step=0.05,
                           label="Ambang dikenal (di bawah nilai ini dianggap bukan anggota)")

        with gr.Tab("Kamera langsung"):
            with gr.Row():
                cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Kamera")
                hasil_cam = gr.Image(type="numpy", label="Hasil identifikasi")
            teks_cam = gr.Markdown()
            try:
                cam.stream(proses, [cam, ambang], [hasil_cam, teks_cam], stream_every=0.5)
            except TypeError:  # versi gradio yang tidak mengenal stream_every
                cam.stream(proses, [cam, ambang], [hasil_cam, teks_cam])

        with gr.Tab("Unggah foto"):
            with gr.Row():
                foto = gr.Image(sources=["upload", "clipboard"], type="numpy", label="Foto")
                hasil_foto = gr.Image(type="numpy", label="Hasil identifikasi")
            tombol = gr.Button("Identifikasi", variant="primary")
            teks_foto = gr.Markdown()
            tombol.click(proses, [foto, ambang], [hasil_foto, teks_foto])

    demo.launch(server_port=args.port, share=args.share)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="best.pt", help="path bobot model YOLO hasil latihan (default: best.pt)")
    ap.add_argument("--mode", choices=["web", "kamera"], default="web",
                    help="web = tampil di browser (default); kamera = jendela OpenCV")
    ap.add_argument("--kenal", type=float, default=0.60,
                    help="ambang dikenal; di bawah nilai ini dianggap bukan anggota (default 0.60)")
    ap.add_argument("--min", type=float, default=0.25,
                    help="keyakinan minimal agar sebuah wajah ditampilkan (default 0.25)")
    ap.add_argument("--kamera", type=int, default=0, help="indeks kamera untuk mode kamera (default 0)")
    ap.add_argument("--port", type=int, default=7860, help="port untuk mode web (default 7860)")
    ap.add_argument("--share", action="store_true", help="mode web: buat tautan publik sementara (untuk sesi google colab)")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        sys.exit(f"File model tidak ditemukan: {args.model}\n"
                 "Letakkan best.pt di folder ini atau isi --model dengan path yang benar.")

    from ultralytics import YOLO
    model = YOLO(args.model)
    print("Kelas pada model:", list(model.names.values()))

    if args.mode == "kamera":
        jalankan_kamera(model, args)
    else:
        jalankan_web(model, args)


if __name__ == "__main__":
    main()
