"""
prediksi.py
Memprediksi tingkat keparahan kerusakan layar smartphone dari satu file gambar
menggunakan model SVM 4 fitur inti yang telah dilatih.

Jalankan dari root proyek:
    python program/prediksi.py <path_gambar>
"""
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np

KELAS_LIST = ["ringan", "sedang", "berat"]
HASIL_DIR = Path("hasil")
UKURAN_CITRA = (512, 512)


def hitung_entropi(citra_gray: np.ndarray) -> float:
    hist = cv2.calcHist([citra_gray], [0], None, [256], [0, 256]).ravel()
    hist = hist / (hist.sum() + 1e-7)
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log2(hist)))


def ekstraksi_fitur(citra_bgr: np.ndarray) -> list[float]:
    resized = cv2.resize(citra_bgr, UKURAN_CITRA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, 50, 150)
    edge_density = float(np.count_nonzero(edges) / (UKURAN_CITRA[0] * UKURAN_CITRA[1]))

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(laplacian.var())

    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mean = float(np.sqrt(sobel_x**2 + sobel_y**2).mean())

    entropi = hitung_entropi(gray)
    return [edge_density, lap_var, sobel_mean, entropi]


def main():
    if len(sys.argv) < 2:
        print("Pemakaian: python program/prediksi.py <path_gambar>")
        sys.exit(1)

    img_path = Path(sys.argv[1])
    citra = cv2.imread(str(img_path))
    if citra is None:
        print(f"Gagal membaca gambar: {img_path}")
        sys.exit(1)

    model = joblib.load(HASIL_DIR / "model_svm.joblib")
    scaler = joblib.load(HASIL_DIR / "scaler.joblib")

    fitur = np.array([ekstraksi_fitur(citra)], dtype=np.float64)
    fitur_scaled = scaler.transform(fitur)
    pred_idx = int(model.predict(fitur_scaled)[0])

    print(f"Gambar   : {img_path.name}")
    print(f"Fitur    : {np.round(fitur[0], 4).tolist()}")
    print(f"Prediksi : {KELAS_LIST[pred_idx].upper()}")


if __name__ == "__main__":
    main()
