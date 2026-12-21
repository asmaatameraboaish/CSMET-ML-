"""تجربة سريعة من الـ terminal:  python predict.py "نص الخبر بالإنجليزي" """
import sys
import joblib
import utils  # لازم يتعمله import عشان الموديل يعرف clean_text

model = joblib.load("model.joblib")
text = " ".join(sys.argv[1:]) or input("Enter news text: ")
proba = model.predict_proba([text])[0]
label = "Real" if proba[1] >= 0.5 else "Fake"
print(f"Predicted: {label} (confidence {max(proba)*100:.1f}%)")
print("Note: this is the model's estimate, not a confirmation of the news.")
