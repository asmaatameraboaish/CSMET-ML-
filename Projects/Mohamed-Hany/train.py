from model_utils import train_and_save

if __name__ == "__main__":
    _, m = train_and_save("best")
    print("=== Fake News Detection Models ===")
    for r in m["comparison"]:
        print(f"{r['Model']:20s} | Acc: {r['Accuracy']:.2%} | Prec: {r['Precision']:.2%} | Rec: {r['Recall']:.2%} | F1: {r['F1-score']:.2%}")
    print(f"\nSaved best model: {m['algorithm']}")
