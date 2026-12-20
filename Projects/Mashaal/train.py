from model_utils import train_and_save

if __name__ == "__main__":
    _, m = train_and_save()
    print("Accuracy:", round(m["accuracy"], 4))
    print("Confusion matrix:", m["confusion_matrix"])
    print("Saved model.joblib")
