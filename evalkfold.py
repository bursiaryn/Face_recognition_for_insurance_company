import cv2
import os
import numpy as np
from PIL import Image
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score

print("Memuat dataset...")

# --- Fungsi untuk Mendapatkan Data (Sama seperti sebelumnya) ---
def getImagesWithLabels(path):
    imagePaths = [os.path.join(path, f) for f in os.listdir(path)]
    faceSamples = []
    Ids = []
    for imagePath in imagePaths:
        try:
            pilImage = Image.open(imagePath).convert('L')
            imageNp = np.array(pilImage, 'uint8')
            Id = int(os.path.split(imagePath)[-1].split(".")[1])
            # LBPH tidak memerlukan deteksi wajah ulang jika gambar sudah di-crop
            faceSamples.append(imageNp)
            Ids.append(Id)
        except:
            continue
    return faceSamples, Ids

# Memuat seluruh data
path = 'DataSet'
faces, labels = getImagesWithLabels(path)
# Konversi ke numpy array untuk digunakan di KFold
faces = np.array(faces, dtype=object)
labels = np.array(labels)

# --- Inisialisasi K-Fold Cross-Validation ---
k = 5
kf = KFold(n_splits=k, shuffle=True, random_state=42)
fold_accuracies = []
fold_count = 1

print(f"\nMemulai {k}-Fold Cross-Validation...")
print("="*30)

# Loop untuk setiap fold
for train_index, test_index in kf.split(faces):
    # Memisahkan data training dan testing untuk fold saat ini
    X_train, X_test = faces[train_index], faces[test_index]
    y_train, y_test = labels[train_index], labels[test_index]

    # --- Penting: Latih model BARU untuk setiap fold ---
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    # Melatih model HANYA pada data training fold ini
    recognizer.train(X_train, y_train)

    # Melakukan prediksi pada data testing fold ini
    predicted_labels = []
    for face in X_test:
        id, confidence = recognizer.predict(face)
        predicted_labels.append(id)

    # Menghitung akurasi untuk fold saat ini
    accuracy = accuracy_score(y_test, predicted_labels)
    fold_accuracies.append(accuracy)
    print(f"Fold {fold_count}: Akurasi = {accuracy * 100:.2f}%")
    fold_count += 1

# --- Menampilkan Hasil Rata-rata ---
print("="*30)
mean_accuracy = np.mean(fold_accuracies)
std_accuracy = np.std(fold_accuracies)
print(f"Rata-rata Akurasi dari {k} Fold: {mean_accuracy * 100:.2f}%")
print(f"Standar Deviasi Akurasi: {std_accuracy * 100:.2f}%")