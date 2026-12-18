import pickle
import tkinter as tk
from tkinter import messagebox

# Load saved model and vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)


def check_message():
    message = text_box.get("1.0", tk.END).strip()
    if message == "":
        messagebox.showwarning("Warning", "Please enter a message first.")
        return

    message_tfidf = vectorizer.transform([message])
    prediction = model.predict(message_tfidf)[0]

    if prediction == 1:
        result_label.config(text="Result: SPAM", fg="red")
    else:
        result_label.config(text="Result: HAM (Not Spam)", fg="green")


# Create window
window = tk.Tk()
window.title("Email Spam Detection")
window.geometry("500x350")

title = tk.Label(window, text="Email Spam Detection",
                 font=("Arial", 16, "bold"))
title.pack(pady=10)

label = tk.Label(window, text="Enter your message:")
label.pack()

text_box = tk.Text(window, height=8, width=55)
text_box.pack(pady=10)

button = tk.Button(window, text="Check", command=check_message, width=20)
button.pack(pady=5)

result_label = tk.Label(window, text="", font=("Arial", 14, "bold"))
result_label.pack(pady=10)

window.mainloop()
