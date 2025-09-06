import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import joblib

data = {
    "Nama": ["Andi", "Budi", "Citra","Agus","Asep","Dewi","Eka","Fajar","Gina","Hani"],
    "Umur": [20, 22, 19, 18, 17, 21, 20, 19, 18, 22],
    "Nilai_MTK": [80, 65, 90, 70, 60, 85, 78, 88, 55, 68],
    "Nilai_Bahasa": [75, 60, 85, 72, 58, 80, 77, 83, 62, 66],
    "Nilai_Produktif": [82, 63, 88, 74, 59, 86, 79, 84, 57, 69],
    "Status": ["Lulus","Tidak","Lulus","Lulus","Tidak","Lulus","Lulus","Lulus","Tidak","Tidak"]
}

df = pd.DataFrame(data)
X = df[["Umur", "Nilai_MTK", "Nilai_Bahasa", "Nilai_Produktif"]]
y = df["Status"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = DecisionTreeClassifier(random_state=42, max_depth=3)
model.fit(X_train, y_train)

# Simpan ulang model
joblib.dump(model, "decision_tree.pkl")

print("✅ Model baru berhasil disimpan!")
