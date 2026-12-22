import joblib
from spam_detection import clean_text

model = joblib.load("spam_model.joblib")

while True:
    message = input("Message (Enter to exit): ")
    if not message:
        break
    print("SPAM" if model.predict([message])[0] == 1 else "HAM")