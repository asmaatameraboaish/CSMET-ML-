from pathlib import Path
import tkinter as tk
from tkinter import messagebox
import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "spam_classifier.joblib"


class SpamDetectorApp:
    def __init__(self, window, model):
        self.model = model
        self.window = window

        window.title("Spam Message Detector")
        window.geometry("680x570")
        window.minsize(560, 500)
        window.configure(padx=24, pady=22)

        tk.Label(window, text="Spam Message Detector",
                 font=("Arial", 21, "bold")).pack(pady=(5, 8))
        tk.Label(window,
                 text="Enter a message to analyze it using Machine Learning.",
                 font=("Arial", 10)).pack(pady=(0, 18))

        tk.Label(window, text="Your message:",
                 font=("Arial", 11, "bold")).pack(anchor="w")

        self.message_box = tk.Text(
            window, height=7, wrap="word",
            font=("Arial", 11), relief="solid"
        )
        self.message_box.pack(fill="both", expand=True, pady=10)

        buttons = tk.Frame(window)
        buttons.pack(pady=8)

        tk.Button(
            buttons, text="Classify Message", command=self.classify,
            font=("Arial", 11, "bold"), padx=18, pady=8
        ).pack(side="left", padx=6)

        tk.Button(
            buttons, text="Clear", command=self.clear,
            font=("Arial", 11), padx=18, pady=8
        ).pack(side="left", padx=6)

        self.result = tk.Label(
            window, text="Result will appear here",
            font=("Arial", 15, "bold"), pady=12
        )
        self.result.pack()

        self.spam_label = tk.Label(
            window, text="Spam Probability: --%",
            font=("Arial", 11, "bold")
        )
        self.spam_label.pack(pady=4)

        self.ham_label = tk.Label(
            window, text="Ham Probability: --%",
            font=("Arial", 11, "bold")
        )
        self.ham_label.pack(pady=4)

        tk.Label(window, text="Prediction Confidence",
                 font=("Arial", 10, "bold")).pack(pady=(10, 5))

        self.confidence_label = tk.Label(
            window, text="--%", font=("Arial", 16, "bold")
        )
        self.confidence_label.pack()

        self.bar = tk.Canvas(
            window, height=18, bg="#dddddd", highlightthickness=0
        )
        self.bar.pack(fill="x", pady=8)

    def classify(self):
        message = self.message_box.get("1.0", "end").strip()
        if not message:
            messagebox.showwarning(
                "Empty message", "Please enter a message first."
            )
            return

        try:
            prediction = self.model.predict([message])[0]
            probabilities = self.model.predict_proba([message])[0]
            classes = list(self.model.classes_)

            spam_probability = probabilities[classes.index("spam")] * 100
            ham_probability = probabilities[classes.index("ham")] * 100
            confidence = max(spam_probability, ham_probability)

            if prediction == "spam":
                self.result.config(
                    text="SPAM - Unwanted Message", fg="#b42318"
                )
                bar_color = "#b42318"
            else:
                self.result.config(
                    text="HAM - Normal Message", fg="#18794e"
                )
                bar_color = "#18794e"

            self.spam_label.config(
                text=f"Spam Probability: {spam_probability:.2f}%"
            )
            self.ham_label.config(
                text=f"Ham Probability: {ham_probability:.2f}%"
            )
            self.confidence_label.config(text=f"{confidence:.2f}%")

            self.bar.delete("all")
            self.bar.update_idletasks()
            width = max(self.bar.winfo_width(), 600)
            self.bar.create_rectangle(
                0, 0, width * confidence / 100, 18,
                fill=bar_color, outline=""
            )

        except Exception as error:
            messagebox.showerror("Error", str(error))

    def clear(self):
        self.message_box.delete("1.0", "end")
        self.result.config(text="Result will appear here", fg="black")
        self.spam_label.config(text="Spam Probability: --%")
        self.ham_label.config(text="Ham Probability: --%")
        self.confidence_label.config(text="--%")
        self.bar.delete("all")


def main():
    if not MODEL_PATH.exists():
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "Model not found", "Please run train.py first."
        )
        root.destroy()
        return

    model = joblib.load(MODEL_PATH)
    window = tk.Tk()
    SpamDetectorApp(window, model)
    window.mainloop()


if __name__ == "__main__":
    main()
