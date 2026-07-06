import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.xception import preprocess_input

# ==========================
# LOAD MODEL
# ==========================

MODEL_PATH = "model/xception_coffee.keras"

model = load_model(MODEL_PATH)

# ==========================
# NAMA KELAS
# ==========================
# Sesuaikan dengan folder dataset/train

class_names = [
    "Dark",
    "Green",
    "Light",
    "Medium"
]

# ==========================
# FUNGSI PREDIKSI
# ==========================

def predict_image(img_path):

    # Load gambar
    img = image.load_img(
        img_path,
        target_size=(299, 299)
    )

    # Konversi ke array
    img_array = image.img_to_array(img)

    # Tambah dimensi
    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    # Preprocessing Xception
    img_array = preprocess_input(img_array)

    # Prediksi
    prediction = model.predict(
        img_array,
        verbose=0
    )

    # Ambil indeks kelas
    class_index = np.argmax(prediction)

    # Nama kelas
    result = class_names[class_index]

    # Confidence
    confidence = float(
        prediction[0][class_index]
    ) * 100

    return result, round(confidence, 2)


# ==========================
# TEST LANGSUNG
# ==========================

if __name__ == "__main__":

    image_path = "sample.jpg"

    try:

        result, confidence = predict_image(image_path)

        print("Jenis Kopi :", result)

        print("Confidence :", confidence, "%")

    except FileNotFoundError:

        print("sample.jpg tidak ditemukan.")