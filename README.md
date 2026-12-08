# Klasifikasi Tingkat Keparahan Kerusakan Layar Smartphone — SVM (4 Fitur Inti)

**Mata Kuliah:** Pengenalan Pola  
**Dosen Pengampu:** FITRI INSANI, S.T., M.Kom.  
**Penyusun:** Raja Adrian Maulana (NIM: 12450111725)  
**Instansi:** Program Studi Teknik Informatika, Fakultas Sains dan Teknologi, UIN Sultan Syarif Kasim Riau  

## Deskripsi
Proyek penelitian klasifikasi tingkat keparahan kerusakan layar smartphone ke dalam tiga kelas (**Ringan**, **Sedang**, **Berat**) menggunakan metode **Support Vector Machine (SVM)** berbasis **4 fitur inti citra digital**:
1. **Edge Density (Canny)** — proporsi piksel garis tepi terhadap total piksel (`512 x 512`).
2. **Laplacian Variance** — variansi operator Laplacian sebagai indikator ketajaman lonjakan intensitas retakan.
3. **Sobel Mean** — rata-rata magnitudo gradien tepi arah horizontal dan vertikal.
4. **Shannon Entropy** — tingkat kompleksitas/keacakan distribusi intensitas keabuan citra.

## Dataset & Pembagian Data
- **Sumber:** Broken Interface Dataset (Schaub et al., ACM CHI 2014)
- **Total Sampel:** 300 citra berlabel (100 Ringan, 100 Sedang, 100 Berat; hasil perluasan augmentasi dari 93 citra sumber)
- **Pembagian Data:** 80% Data Latih (240 citra) / 20% Data Uji (60 citra) secara *stratified* (`random_state=42`)

## Ringkasan Hasil Eksperimen
| Model / Konfigurasi | Parameter Terbaik | Akurasi CV (5-Fold) | Akurasi Data Uji |
|---|---|---:|---:|
| SVM Linear (Baseline) | `kernel='linear', C=1` | 49,58% | 61,67% |
| **SVM RBF (Model Utama)** | `kernel='rbf', C=50, gamma='auto' (0,25)` | **82,92%** | **88,33% (53/60)** |

## Struktur Repositori
```text
Klasifikasi-Layar-SVM/
├── dataset/
│   ├── ringan/                  # 100 citra kerusakan ringan
│   ├── sedang/                  # 100 citra kerusakan sedang
│   └── berat/                   # 100 citra kerusakan berat
├── program/
│   └── train_svm.py             # Pipeline ekstraksi 4 fitur, training SVM, & evaluasi
├── hasil/
│   ├── confusion_matrix.png     # Visualisasi Confusion Matrix (88,33%)
│   ├── laporan_evaluasi.txt     # Ringkasan metrik & confusion matrix
│   ├── model_svm.joblib         # Model SVM-RBF terlatih
│   └── scaler.joblib            # Parameter StandardScaler
├── requirements.txt
└── README.md
```

## Cara Menjalankan
```powershell
.\.venv\Scripts\Activate.ps1
python program/train_svm.py
```
