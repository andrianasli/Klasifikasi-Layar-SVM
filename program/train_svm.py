"""
train_svm.py
Pipeline Lengkap (Versi 4 Fitur Inti):
Ekstraksi 4 Fitur Citra, Pelatihan SVM (Linear vs RBF), dan Evaluasi Model.

Jalankan dari root proyek:
    python program/train_svm.py
"""
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATASET_DIR = Path("dataset")
HASIL_DIR = Path("hasil")
KELAS_LIST = ["ringan", "sedang", "berat"]
UKURAN_CITRA = (512, 512)


def hitung_entropi(citra_gray: np.ndarray) -> float:
    """Menghitung entropi tekstur Shannon dari histogram keabuan."""
    hist = cv2.calcHist([citra_gray], [0], None, [256], [0, 256]).ravel()
    hist = hist / (hist.sum() + 1e-7)
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log2(hist)))


def ekstraksi_fitur(citra_bgr: np.ndarray) -> list[float]:
    """
    Mengekstraksi 4 fitur inti karakteristik keretakan layar smartphone:
    1. edge_density : Kerapatan tepi Canny (proporsi piksel tepi)
    2. lap_var      : Variansi Laplacian (ketajaman lonjakan intensitas retakan)
    3. sobel_mean   : Rata-rata magnitudo gradien Sobel (kekuatan garis retak)
    4. entropi      : Entropi tekstur Shannon (tingkat kerumitan pola keabuan)
    """
    resized = cv2.resize(citra_bgr, UKURAN_CITRA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 1. Canny Edge Density
    edges = cv2.Canny(blurred, 50, 150)
    total_piksel = UKURAN_CITRA[0] * UKURAN_CITRA[1]
    edge_density = float(np.count_nonzero(edges) / total_piksel)

    # 2. Variansi Laplacian
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(laplacian.var())

    # 3. Rata-rata Magnitudo Gradien Sobel
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel_mean = float(sobel_mag.mean())

    # 4. Shannon Texture Entropy
    entropi = hitung_entropi(gray)

    return [edge_density, lap_var, sobel_mean, entropi]


def muat_dataset():
    """Membaca semua gambar dari folder dataset/ dan mengekstrak 4 fitur inti."""
    X, y, nama_file = [], [], []
    ekstensi = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    print("=" * 60)
    print("1. MEMUAT DATASET & EKSTRAKSI 4 FITUR INTI CITRA")
    print("=" * 60)

    for label_idx, kelas in enumerate(KELAS_LIST):
        folder = DATASET_DIR / kelas
        if not folder.exists():
            continue
        file_list = sorted(
            [f for f in folder.iterdir() if f.suffix.lower() in ekstensi]
        )
        print(f"  Memproses kelas '{kelas}' : {len(file_list)} gambar...")

        for f in file_list:
            citra = cv2.imread(str(f))
            if citra is None:
                continue
            fitur = ekstraksi_fitur(citra)
            X.append(fitur)
            y.append(label_idx)
            nama_file.append(f.name)

    X = np.array(X, dtype=np.float64)
    y = np.array(y, dtype=np.int64)
    print(f"\n[OK] Total data diekstraksi : {len(X)} sampel, {X.shape[1]} fitur inti.")
    print("     Fitur: ['edge_density', 'lap_var', 'sobel_mean', 'entropi']")
    return X, y, nama_file


def main():
    HASIL_DIR.mkdir(exist_ok=True)

    # 1. Ekstraksi 4 Fitur Inti
    X, y, _ = muat_dataset()
    if len(X) == 0:
        print("[!] Tidak ada data untuk dilatih.")
        return

    # 2. Pembagian Dataset: 80% Latih, 20% Uji (Stratified)
    print("\n" + "=" * 60)
    print("2. PEMBAGIAN DATASET (80% Train, 20% Test)")
    print("=" * 60)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"  - Jumlah Data Latih : {len(X_train)} sampel")
    print(f"  - Jumlah Data Uji   : {len(X_test)} sampel")

    # 3. Standarisasi Z-Score (StandardScaler)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Pelatihan & Perbandingan SVM (Linear Baseline vs RBF GridSearchCV)
    print("\n" + "=" * 60)
    print("3. PELATIHAN MODEL SUPPORT VECTOR MACHINE (SVM)")
    print("=" * 60)
    lin_grid = GridSearchCV(
        SVC(kernel="linear", random_state=42),
        {"C": [0.1, 1, 10, 50]},
        cv=5,
        scoring="accuracy",
    )
    lin_grid.fit(X_train_scaled, y_train)
    lin_test_acc = accuracy_score(y_test, lin_grid.predict(X_test_scaled))
    print(
        f"  [Info] Baseline Linear SVM   : {lin_grid.best_params_} -> "
        f"CV: {lin_grid.best_score_ * 100:.2f}%, Uji: {lin_test_acc * 100:.2f}%"
    )

    param_grid = {
        "C": [0.1, 1, 10, 50, 100],
        "kernel": ["linear", "rbf"],
        "gamma": ["scale", "auto", 0.1, 0.5],
    }
    grid = GridSearchCV(
        SVC(random_state=42),
        param_grid,
        cv=5,
        scoring="accuracy",
    )
    print("  Sedang melakukan 5-Fold Cross Validation untuk parameter terbaik...")
    grid.fit(X_train_scaled, y_train)

    best_model = grid.best_estimator_
    gamma_efektif = 1.0 / X_train_scaled.shape[1] if grid.best_params_["gamma"] == "auto" else grid.best_params_["gamma"]
    print(f"  [OK] Parameter Terbaik SVM   : {grid.best_params_} (gamma = {gamma_efektif})")
    print(f"  [OK] Akurasi CV Terbaik      : {grid.best_score_ * 100:.2f}%")
    print(f"  [OK] Jumlah Support Vectors  : {int(sum(best_model.n_support_))} ({[int(x) for x in best_model.n_support_]})")

    # 5. Evaluasi pada Data Uji (20%)
    print("\n" + "=" * 60)
    print("4. EVALUASI MODEL PADA DATA UJI (20%)")
    print("=" * 60)
    y_pred = best_model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    laporan = classification_report(y_test, y_pred, target_names=KELAS_LIST)
    cm = confusion_matrix(y_test, y_pred)

    print(f"  Akurasi Data Uji: {acc * 100:.2f}% ({int(np.trace(cm))} dari {len(y_test)} citra benar)\n")
    print("  Classification Report:")
    print(laporan)
    print("  Confusion Matrix:")
    for row in cm.tolist():
        print(f"  {row}")

    # 6. Simpan Confusion Matrix
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Ringan", "Sedang", "Berat"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(cmap=plt.cm.Blues, ax=ax, values_format="d")
    ax.set_title(f"Confusion Matrix SVM 4 Fitur (Akurasi: {acc * 100:.2f}%)")
    plt.tight_layout()

    cm_path = HASIL_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"\n  [OK] Confusion matrix disimpan ke : {cm_path}")

    # 7. Simpan Model & Scaler
    model_path = HASIL_DIR / "model_svm.joblib"
    scaler_path = HASIL_DIR / "scaler.joblib"
    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"  [OK] Model SVM tersimpan di        : {model_path}")
    print(f"  [OK] Scaler tersimpan di           : {scaler_path}")

    # 8. Simpan Laporan Evaluasi Teks
    eval_path = HASIL_DIR / "laporan_evaluasi.txt"
    eval_text = (
        "=== LAPORAN EVALUASI MODEL SVM 4 FITUR KLASIFIKASI KERUSAKAN LAYAR ===\n\n"
        "Fitur (4 Inti)      : Edge_Density, Laplacian_Variance, Sobel_Mean, Shannon_Entropy\n"
        f"Baseline Linear SVM : {lin_grid.best_params_} | CV: {lin_grid.best_score_ * 100:.2f}% | Test: {lin_test_acc * 100:.2f}%\n"
        f"Parameter Terbaik   : {grid.best_params_} (gamma_efektif = {gamma_efektif})\n"
        f"Akurasi CV Latih    : {grid.best_score_ * 100:.2f}%\n"
        f"Akurasi Data Uji    : {acc * 100:.2f}%\n\n"
        "Classification Report:\n"
        f"{laporan}\n"
        "Confusion Matrix:\n"
        f"{cm}"
    )
    eval_path.write_text(eval_text, encoding="utf-8")
    print(f"  [OK] Laporan teks tersimpan di     : {eval_path}")

    print("\n============================================================")
    print("PIPELINE PELATIHAN & EVALUASI SELESAI!")
    print("============================================================")


if __name__ == "__main__":
    main()
