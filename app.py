import os

from flask import Flask
from flask import render_template
from flask import request
from flask import redirect
from flask import url_for
from werkzeug.utils import secure_filename

from predict import predict_image

# ==========================
# KONFIGURASI
# ==========================

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"

ALLOWED_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg"
}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ==========================
# CEK EKSTENSI FILE
# ==========================

def allowed_file(filename):

    return "." in filename and \
        filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ==========================
# HALAMAN HOME
# ==========================

@app.route("/")
def index():

    return render_template("index.html")


# ==========================
# PREDIKSI
# ==========================

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:

        return render_template(
            "index.html",
            prediction="File tidak ditemukan."
        )

    file = request.files["image"]

    if file.filename == "":

        return render_template(
            "index.html",
            prediction="Silakan pilih gambar."
        )

    if file and allowed_file(file.filename):

        filename = secure_filename(file.filename)

        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        file.save(filepath)

        result, confidence = predict_image(filepath)

        return render_template(

            "result.html",

            image_file=url_for(
                "static",
                filename="uploads/" + filename
            ),

            prediction=result,

            confidence=confidence

        )

    return render_template(

        "index.html",

        prediction="Format file harus JPG, JPEG atau PNG."

    )


# ==========================
# ABOUT
# ==========================

@app.route("/about")
def about():

    return render_template("about.html")


# ==========================
# RUN APP
# ==========================

if __name__ == "__main__":

    app.run(
        debug=True,
        host="0.0.0.0",
        port=5000
    )