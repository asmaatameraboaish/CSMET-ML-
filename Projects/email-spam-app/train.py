from model_utils import train_and_save

if __name__ == "__main__":
    _, m = train_and_save("best")
    print("=== مقارنة جميع الخوارزميات (مرتبة من الأفضل) ===")
    for r in m["comparison"]:
        print(
            f"{r['Model']:20s} | Acc: {r['Accuracy']:.2%} | "
            f"Prec: {r['Precision']:.2%} | Rec: {r['Recall']:.2%} | F1: {r['F1-score']:.2%}"
        )
    print(f"\n>>> أفضل موديل تم اختياره وحفظه: {m['best_model']}")
    print("Confusion Matrix:", m["confusion_matrix"])
    print("Saved model.joblib")
