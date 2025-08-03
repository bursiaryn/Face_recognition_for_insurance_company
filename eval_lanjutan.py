import cv2
import os
import numpy as np
from PIL import Image
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# --- Inisialisasi Model (Sama seperti sebelumnya) ---
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read('training/training.xml')
detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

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
            faces = detector.detectMultiScale(imageNp)
            for (x, y, w, h) in faces:
                faceSamples.append(imageNp[y:y+h, x:x+w])
                Ids.append(Id)
        except:
            continue
    return faceSamples, Ids

# --- Evaluasi Model ---
print("Mengevaluasi model...")
path = 'DataSet'
faces, true_labels = getImagesWithLabels(path)

predicted_labels = []
for face in faces:
    # Melakukan prediksi untuk setiap wajah
    id, confidence = recognizer.predict(face)
    predicted_labels.append(id)

# Pastikan ada data untuk dievaluasi
if not true_labels:
    print("Tidak ada data label yang ditemukan untuk evaluasi.")
    exit()

# --- 1. Menampilkan Accuracy, Precision, Recall, F1-Score ---
accuracy = accuracy_score(true_labels, predicted_labels)
print(f"Overall Accuracy: {accuracy * 100:.2f}%\n")

# Menampilkan laporan klasifikasi yang detail
print("="*30)
print("Classification Report")
print("="*30)
print(classification_report(true_labels, predicted_labels))


# --- 2. Menampilkan Confusion Matrix ---
print("="*30)
print("Confusion Matrix")
print("="*30)
cm = confusion_matrix(true_labels, predicted_labels)
print(cm)

# Visualisasi Confusion Matrix menggunakan Heatmap
plt.figure(figsize=(10, 8))
# Dapatkan label kelas unik untuk ditampilkan pada sumbu
class_labels = sorted(list(set(true_labels)))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix Heatmap')
# Menyimpan gambar confusion matrix
plt.savefig('confusion_matrix.png')
print("\nHeatmap Confusion Matrix telah disimpan sebagai 'confusion_matrix.png'")


plt.show() # Tampilkan plot jika diinginkan (opsional)