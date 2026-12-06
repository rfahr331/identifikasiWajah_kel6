# Identifikasi Wajah dengan Persentase (YOLO)

Program membuka kamera (atau menerima foto), mendeteksi wajah dengan model **YOLO11n** yang dilatih sendiri, lalu menampilkan:

- nama dan **persentase kecocokan** (beberapa kandidat teratas) untuk tiap wajah,
- status **anggota kelompok** (ada di dataset) atau **bukan anggota**.

> ini simulasi untuk pembelajaran, bukan alat verifikasi identitas atau keamanan.

## Cara menjalankan (lokal)

Butuh Python 3.9 atau lebih baru dan file bobot model `best.pt` (hasil pelatihan di google colab).

```bash
python -m venv venv
# Windows: venv\Scripts\activate    |    Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

Letakkan `best.pt` di folder yang sama dengan `app_scan_wajah.py`, lalu pilih salah satu mode.

**Mode web** (dibuka di browser, ada kamera langsung dan unggah foto):

```bash
python app_scan_wajah.py --model best.pt
```

Buka alamat yang tampil di terminal (biasanya http://127.0.0.1:7860) dan izinkan akses kamera.

**Mode jendela kamera** (OpenCV, tanpa browser):

```bash
python app_scan_wajah.py --model best.pt --mode kamera
```

Tombol `q` untuk keluar dan `s` untuk menyimpan tangkapan layar ke folder `tangkapan/`.

### Pengaturan

| Opsi | Fungsi | Bawaan |
|---|---|---|
| `--model` | Path bobot model | `best.pt` |
| `--kenal` | Ambang dikenal, dibawah nilai ini dianggap bukan anggota | 0.60 |
| `--min` | Keyakinan minimal agar wajah ditampilkan | 0.25 |
| `--kamera` | Indeks kamera (mode kamera) | 0 |
| `--port` | Port mode web | 7860 |
| `--share` | Buat tautan publik sementara (untuk di google colab) | mati |

## Menjalankan di Google Colab

Unggah `app_scan_wajah.py` dan `best.pt` ke Colab, lalu:

```python
!pip install -q ultralytics gradio
!python app_scan_wajah.py --model best.pt --share
```

Buka tautan `https://....gradio.live` yang muncul. Tautan hanya aktif selama sesi google colab berjalan.

## Cara kerja singkat

1. YOLO mendeteksi wajah. Setiap orang dalam dataset adalah satu kelas.
2. Kotak yang menumpuk pada wajah yang sama digabung. Skor tiap nama pada wajah itu ditampilkan sebagai kandidat kecocokan.
3. Jika skor tertinggi **lebih besar atau sama dengan ambang**, wajah dinyatakan **anggota**. Jika lebih rendah, dinyatakan **bukan anggota**.
4. Jika model punya kelas khusus bernama `unknown`, `bukan_anggota`, atau `orang_lain`, wajah yang masuk kelas itu otomatis dianggap bukan anggota.

Skor tiap nama dihitung terpisah, jadi jumlahnya tidak harus 100%.

## Keterbatasan

- Model hanya mengenal orang yang ada di dataset latih, dan jumlah fotonya sedikit.
- Tanpa kelas `unknown`, orang di luar dataset hanya ditolak lewat ambang confidence. Cara ini tidak selalu sesuai, dan orang asing kadang tetap dikenali sebagai anggota.
- Model dapat memakai latar atau baju sebagai petunjuk, sehingga akurasi turun pada kondisi yang berbeda dari foto latih (cahaya, latar, sudut).
- Tidak ada deteksi pemalsuan wajah (foto atau layar bisa mengelabui).

## Privasi dan etika

- Foto latih dipakai dengan persetujuan, dan **foto dataset tidak disertakan** di repositori.
- Program tidak menyimpan gambar kecuali tombol `s` ditekan pada mode kamera.
- Bobot `best.pt` dilatih dari wajah anggota kelompok.

## Lisensi

Program ini memakai [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) yang berlisensi AGPL-3.0. `LICENSE`.

## Struktur

```
app_scan_wajah.py   program utama
requirements.txt    daftar pustaka Python
README.md           panduan ini
.gitignore          mengecualikan dataset foto dan hasil sementara
best.pt             bobot model (tidak disertakan di sini)
```
