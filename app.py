from flask import Flask, render_template, request
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

app = Flask(__name__)

# Load model
model = joblib.load("decision_tree.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    hasil_prediksi = None
    if request.method == "POST":
        umur = float(request.form["umur"])
        mtk = float(request.form["mtk"])
        bahasa = float(request.form["bahasa"])
        produktif = float(request.form["produktif"])

        prediksi = model.predict([[umur, mtk, bahasa, produktif]])[0]

        hasil_prediksi = {"Lulus": 1 if prediksi == "Lulus" else 0,
                          "Tidak Lulus": 1 if prediksi == "Tidak" else 0}

        # Simpan grafik
        plt.figure()
        plt.bar(hasil_prediksi.keys(), hasil_prediksi.values(), color=["green","red"])
        plt.title("Hasil Prediksi")
        plt.savefig("static/hasil.png")
        plt.close()

    return render_template("index.html", hasil_prediksi=hasil_prediksi)

if __name__ == "__main__":
    app.run(debug=True)
