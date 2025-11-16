from flask import Flask, render_template, request, redirect, url_for, send_from_directory
from werkzeug.utils import secure_filename
import os
from detect import FaceDetector

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
RESULT_FOLDER = "results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

detector = FaceDetector()

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # Nhận ảnh
        img_file = request.files["image"]
        fname = secure_filename(img_file.filename)
        input_path = os.path.join(UPLOAD_FOLDER, fname)
        result_path = os.path.join(RESULT_FOLDER, fname)
        img_file.save(input_path)
        # Detect và sinh ảnh kết quả
        detector.detect(input_path, output_path=result_path)
        return redirect(url_for("result", filename=fname))
    return render_template("index.html")

@app.route("/result/<filename>")
def result(filename):
    return render_template("result.html", filename=filename)

@app.route("/results/<filename>")
def results_file(filename):
    return send_from_directory(RESULT_FOLDER, filename)

if __name__ == "__main__":
    app.run(debug=True)
