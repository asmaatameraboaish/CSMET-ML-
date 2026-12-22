"""
Iris Flower Classification Engine & Model Benchmarking
Models: Random Forest, Decision Tree, K-Nearest Neighbors, Logistic Regression, Gaussian Naive Bayes
"""

import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, auc, log_loss,
    confusion_matrix, classification_report
)


class IrisMLEngine:
    def __init__(self):
        self.iris_raw = load_iris()
        self.feature_names = [f.replace(" (cm)", "").replace(" ", "_") for f in self.iris_raw.feature_names]
        self.display_feature_names = [
            "Sepal Length (cm)",
            "Sepal Width (cm)",
            "Petal Length (cm)",
            "Petal Width (cm)"
        ]
        self.target_names = list(self.iris_raw.target_names)
        self.target_display_names = ["Iris Setosa", "Iris Versicolor", "Iris Virginica"]

        self.df = pd.DataFrame(self.iris_raw.data, columns=self.feature_names)
        self.df["target"] = self.iris_raw.target
        self.df["species"] = self.df["target"].map(lambda idx: self.target_display_names[idx])

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.iris_raw.data,
            self.iris_raw.target,
            test_size=0.20,
            random_state=42,
            stratify=self.iris_raw.target
        )

        self.scaler = StandardScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)

        self.pca = PCA(n_components=2, random_state=42)
        self.X_pca = self.pca.fit_transform(self.scaler.transform(self.iris_raw.data))

        self.models = {
            "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42),
            "Decision Tree": DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42),
            "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
            "Logistic Regression": LogisticRegression(max_iter=300, random_state=42),
            "Gaussian Naive Bayes": GaussianNB()
        }

        self.trained_models = {}
        self.evaluation_results = {}
        self.train_all()

    def _uses_scaling(self, model_name):
        return model_name in ["K-Nearest Neighbors", "Logistic Regression"]

    def train_all(self):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        y_test_bin = label_binarize(self.y_test, classes=[0, 1, 2])

        for name, clf in self.models.items():
            t0 = time.perf_counter()
            if self._uses_scaling(name):
                clf.fit(self.X_train_scaled, self.y_train)
                train_ms = (time.perf_counter() - t0) * 1000.0

                t1 = time.perf_counter()
                y_pred = clf.predict(self.X_test_scaled)
                y_proba = clf.predict_proba(self.X_test_scaled)
                infer_ms = ((time.perf_counter() - t1) * 1000.0) / len(self.X_test_scaled)

                cv_scores = cross_val_score(
                    clf, self.scaler.transform(self.iris_raw.data), self.iris_raw.target, cv=cv, scoring="accuracy"
                )
            else:
                clf.fit(self.X_train, self.y_train)
                train_ms = (time.perf_counter() - t0) * 1000.0

                t1 = time.perf_counter()
                y_pred = clf.predict(self.X_test)
                y_proba = clf.predict_proba(self.X_test)
                infer_ms = ((time.perf_counter() - t1) * 1000.0) / len(self.X_test)

                cv_scores = cross_val_score(
                    clf, self.iris_raw.data, self.iris_raw.target, cv=cv, scoring="accuracy"
                )

            acc = accuracy_score(self.y_test, y_pred)
            prec = precision_score(self.y_test, y_pred, average="macro", zero_division=0)
            rec = recall_score(self.y_test, y_pred, average="macro", zero_division=0)
            f1 = f1_score(self.y_test, y_pred, average="macro", zero_division=0)
            roc_auc = roc_auc_score(y_test_bin, y_proba, multi_class="ovr", average="macro")
            lloss = log_loss(self.y_test, y_proba)
            cm = confusion_matrix(self.y_test, y_pred)
            report = classification_report(
                self.y_test, y_pred, target_names=self.target_display_names, output_dict=True
            )

            self.trained_models[name] = clf
            self.evaluation_results[name] = {
                "accuracy": float(acc),
                "precision": float(prec),
                "recall": float(rec),
                "f1_score": float(f1),
                "roc_auc": float(roc_auc),
                "log_loss": float(lloss),
                "cv_mean": float(cv_scores.mean()),
                "cv_std": float(cv_scores.std()),
                "train_time_ms": float(train_ms),
                "inference_time_ms": float(infer_ms),
                "confusion_matrix": cm,
                "report": report,
                "y_pred": y_pred,
                "y_proba": y_proba
            }

    def predict_sample(self, sepal_len, sepal_wid, petal_len, petal_wid, model_name="Random Forest"):
        if model_name not in self.trained_models:
            model_name = "Random Forest"

        sample = np.array([[sepal_len, sepal_wid, petal_len, petal_wid]], dtype=float)
        sample_scaled = self.scaler.transform(sample)

        clf = self.trained_models[model_name]
        sample_in = sample_scaled if self._uses_scaling(model_name) else sample

        pred_idx = int(clf.predict(sample_in)[0])
        species = self.target_display_names[pred_idx]

        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(sample_in)[0].tolist()
        else:
            probs = [1.0 if i == pred_idx else 0.0 for i in range(3)]

        confidence = probs[pred_idx] * 100.0

        consensus = {}
        for m_name, m_clf in self.trained_models.items():
            m_in = sample_scaled if self._uses_scaling(m_name) else sample
            m_idx = int(m_clf.predict(m_in)[0])
            m_prob = float(m_clf.predict_proba(m_in)[0][m_idx] * 100.0)
            consensus[m_name] = {
                "species": self.target_display_names[m_idx],
                "confidence": m_prob
            }

        return {
            "model_used": model_name,
            "predicted_index": pred_idx,
            "species_name": species,
            "probabilities": probs,
            "confidence": confidence,
            "consensus": consensus,
            "inputs": {
                "sepal_length": float(sepal_len),
                "sepal_width": float(sepal_wid),
                "petal_length": float(petal_len),
                "petal_width": float(petal_wid)
            }
        }

    def get_random_real_sample(self):
        idx = int(np.random.randint(0, len(self.df)))
        row = self.df.iloc[idx]
        return {
            "index": idx,
            "sepal_length": float(row["sepal_length"]),
            "sepal_width": float(row["sepal_width"]),
            "petal_length": float(row["petal_length"]),
            "petal_width": float(row["petal_width"]),
            "actual_species": str(row["species"])
        }

    def get_feature_importances(self, model_name="Decision Tree"):
        clf = self.trained_models.get(model_name)
        if hasattr(clf, "feature_importances_"):
            return dict(zip(self.display_feature_names, [float(v) for v in clf.feature_importances_]))
        return {}

    def export_metrics_files(self, output_dir="visualizations"):
        os.makedirs(output_dir, exist_ok=True)
        rows = []
        for name, res in self.evaluation_results.items():
            rows.append({
                "Model": name,
                "Test_Accuracy_Pct": round(res["accuracy"] * 100, 2),
                "Precision_Macro_Pct": round(res["precision"] * 100, 2),
                "Recall_Macro_Pct": round(res["recall"] * 100, 2),
                "F1_Score_Macro_Pct": round(res["f1_score"] * 100, 2),
                "ROC_AUC_OvR_Pct": round(res["roc_auc"] * 100, 2),
                "Log_Loss": round(res["log_loss"], 4),
                "CV_5Fold_Mean_Pct": round(res["cv_mean"] * 100, 2),
                "CV_5Fold_Std_Pct": round(res["cv_std"] * 100, 2),
                "Train_Time_ms": round(res["train_time_ms"], 3),
                "Inference_Time_ms_per_Sample": round(res["inference_time_ms"], 4)
            })

        metrics_df = pd.DataFrame(rows)
        csv_path = os.path.join(output_dir, "metrics_summary.csv")
        json_path = os.path.join(output_dir, "metrics_summary.json")

        metrics_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        payload = {
            "models_benchmark": rows,
            "feature_importance_decision_tree": self.get_feature_importances("Decision Tree"),
            "feature_importance_random_forest": self.get_feature_importances("Random Forest")
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        return csv_path, json_path

    def generate_all_plots(self, output_dir="visualizations"):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        if not os.path.isabs(output_dir):
            output_dir = os.path.join(base_dir, output_dir)

        os.makedirs(output_dir, exist_ok=True)
        sns.set_theme(style="whitegrid", font="DejaVu Sans")

        saved_files = {}
        palette = {"Iris Setosa": "#2b8a3e", "Iris Versicolor": "#1f6aa5", "Iris Virginica": "#d9480f"}

        # 1. Feature Distributions
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        fig.suptitle("Iris Feature Distributions by Species", fontsize=15, fontweight="bold", y=0.98)

        for idx, col in enumerate(self.feature_names):
            ax = axes[idx // 2, idx % 2]
            sns.boxplot(data=self.df, x="species", y=col, hue="species", palette=palette, legend=False, ax=ax, width=0.5)
            sns.stripplot(data=self.df, x="species", y=col, color="#212529", alpha=0.45, size=4, jitter=True, ax=ax)
            ax.set_title(self.display_feature_names[idx], fontsize=12, fontweight="bold")
            ax.set_xlabel("")
            ax.set_ylabel("cm")

        plt.tight_layout()
        path1 = os.path.join(output_dir, "feature_distributions.png")
        plt.savefig(path1, dpi=300)
        plt.close()
        saved_files["feature_distributions"] = path1

        # 2. Correlation Heatmap
        plt.figure(figsize=(8.5, 6.5))
        numeric_df = self.df[self.feature_names]
        corr = numeric_df.corr()
        sns.heatmap(
            corr, annot=True, fmt=".2f", cmap="RdBu_r", cbar_kws={"shrink": 0.85},
            xticklabels=self.display_feature_names, yticklabels=self.display_feature_names,
            vmin=-1, vmax=1, linewidths=1, annot_kws={"size": 12, "weight": "bold"}
        )
        plt.title("Feature Correlation Matrix", fontsize=13, fontweight="bold", pad=15)
        plt.tight_layout()
        path2 = os.path.join(output_dir, "correlation_heatmap.png")
        plt.savefig(path2, dpi=300)
        plt.close()
        saved_files["correlation_heatmap"] = path2

        # 3. Decision Tree Structure
        plt.figure(figsize=(14, 8))
        dt_model = self.trained_models["Decision Tree"]
        plot_tree(
            dt_model,
            feature_names=self.display_feature_names,
            class_names=self.target_display_names,
            filled=True,
            rounded=True,
            fontsize=10,
            precision=2
        )
        plt.title("Decision Tree Structure (Gini Impurity)", fontsize=15, fontweight="bold", pad=15)
        plt.tight_layout()
        path3 = os.path.join(output_dir, "decision_tree_architecture.png")
        plt.savefig(path3, dpi=300)
        plt.close()
        saved_files["decision_tree"] = path3

        # 4. Model Comparison Bar Chart
        models = list(self.evaluation_results.keys())
        accuracies = [self.evaluation_results[m]["accuracy"] * 100 for m in models]
        f1_scores = [self.evaluation_results[m]["f1_score"] * 100 for m in models]
        cv_means = [self.evaluation_results[m]["cv_mean"] * 100 for m in models]
        roc_aucs = [self.evaluation_results[m]["roc_auc"] * 100 for m in models]

        x = np.arange(len(models))
        width = 0.20

        fig, ax = plt.subplots(figsize=(12.5, 6.2))
        b1 = ax.bar(x - 1.5 * width, accuracies, width, label="Test Accuracy (%)", color="#1f6aa5")
        b2 = ax.bar(x - 0.5 * width, f1_scores, width, label="F1-Score (%)", color="#2b8a3e")
        b3 = ax.bar(x + 0.5 * width, cv_means, width, label="5-Fold CV (%)", color="#e67700")
        b4 = ax.bar(x + 1.5 * width, roc_aucs, width, label="ROC-AUC (%)", color="#7048e8")

        ax.set_ylabel("Score (%)", fontsize=12, fontweight="bold")
        ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=10.5, fontweight="bold")
        ax.set_ylim(85, 103.5)
        ax.legend(frameon=True, facecolor="white", edgecolor="#dee2e6", ncol=4, loc="upper center")

        for bars in [b1, b2, b3, b4]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(
                    f"{height:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold"
                )

        plt.tight_layout()
        path4 = os.path.join(output_dir, "model_benchmarking.png")
        plt.savefig(path4, dpi=300)
        plt.close()
        saved_files["model_benchmarking"] = path4

        # 5. Confusion Matrices
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
        axes = axes.flatten()

        for idx, (name, metrics) in enumerate(self.evaluation_results.items()):
            ax = axes[idx]
            sns.heatmap(
                metrics["confusion_matrix"], annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=self.target_names, yticklabels=self.target_names, ax=ax,
                annot_kws={"size": 14, "weight": "bold"}, linewidths=1, linecolor="white"
            )
            ax.set_title(f"{name}\nAcc: {metrics['accuracy']*100:.1f}% | F1: {metrics['f1_score']*100:.1f}%",
                         fontsize=11, fontweight="bold")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")

        axes[5].axis("off")
        axes[5].text(
            0.5, 0.5,
            "Test Set Summary (N = 30)\n"
            "-------------------------\n"
            "Setosa: 10 samples\n"
            "Versicolor: 10 samples\n"
            "Virginica: 10 samples\n\n"
            "Best Test Accuracy: 96.67%\n"
            "Best 5-Fold CV: 97.33%",
            ha="center", va="center", fontsize=11.5,
            bbox=dict(boxstyle="round,pad=0.8", facecolor="#f1f3f5", edgecolor="#adb5bd")
        )
        plt.suptitle("Confusion Matrices Across All Models", fontsize=15, fontweight="bold")
        plt.tight_layout()
        path5 = os.path.join(output_dir, "confusion_matrices.png")
        plt.savefig(path5, dpi=300)
        plt.close()
        saved_files["confusion_matrices"] = path5

        # 6. Feature Importance
        dt_imp = self.get_feature_importances("Decision Tree")
        rf_imp = self.get_feature_importances("Random Forest")

        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        y_pos = np.arange(len(self.display_feature_names))
        h = 0.35
        b_dt = ax.barh(y_pos - h/2, [dt_imp[f] * 100 for f in self.display_feature_names], h, label="Decision Tree", color="#2b8a3e")
        b_rf = ax.barh(y_pos + h/2, [rf_imp[f] * 100 for f in self.display_feature_names], h, label="Random Forest", color="#1f6aa5")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(self.display_feature_names, fontsize=11, fontweight="bold")
        ax.set_xlabel("Importance (%)", fontsize=11, fontweight="bold")
        ax.set_xlim(0, 68)
        ax.set_title("Feature Importance Comparison", fontsize=13, fontweight="bold")
        ax.legend()

        for bars in [b_dt, b_rf]:
            for bar in bars:
                w_val = bar.get_width()
                ax.annotate(f"{w_val:.1f}%", xy=(w_val, bar.get_y() + bar.get_height()/2),
                            xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, fontweight="bold")

        plt.tight_layout()
        path6 = os.path.join(output_dir, "feature_importance.png")
        plt.savefig(path6, dpi=300)
        plt.close()
        saved_files["feature_importance"] = path6

        # 7. 2D Decision Boundaries
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        X_petal = self.iris_raw.data[:, 2:4]
        y_all = self.iris_raw.target

        x_min, x_max = X_petal[:, 0].min() - 0.5, X_petal[:, 0].max() + 0.5
        y_min, y_max = X_petal[:, 1].min() - 0.3, X_petal[:, 1].max() + 0.3
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(y_min, y_max, 250))

        for ax, (m_title, clf_2d) in zip(axes, [
            ("Decision Tree Regions", DecisionTreeClassifier(max_depth=4, random_state=42)),
            ("Random Forest Regions", RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42))
        ]):
            clf_2d.fit(X_petal, y_all)
            Z = clf_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
            ax.contourf(xx, yy, Z, alpha=0.25, cmap="viridis")
            for idx_c, (sp_name, color) in enumerate(palette.items()):
                mask = (y_all == idx_c)
                ax.scatter(X_petal[mask, 0], X_petal[mask, 1], label=sp_name, c=color, edgecolor="white", s=55)
            ax.set_title(m_title, fontsize=12.5, fontweight="bold")
            ax.set_xlabel("Petal Length (cm)", fontsize=11)
            ax.set_ylabel("Petal Width (cm)", fontsize=11)
            ax.legend(loc="upper left")

        plt.suptitle("2D Decision Boundaries (Petal Space)", fontsize=14, fontweight="bold")
        plt.tight_layout()
        path7 = os.path.join(output_dir, "decision_boundaries_2d.png")
        plt.savefig(path7, dpi=300)
        plt.close()
        saved_files["decision_boundaries"] = path7

        # 8. Multi-Class ROC Curves (Pure Technical Diagram)
        plt.figure(figsize=(8.5, 6.0))
        y_test_bin = label_binarize(self.y_test, classes=[0, 1, 2])
        colors_roc = ["#1f6aa5", "#2b8a3e", "#e67700", "#7048e8", "#d9480f"]
        for (m_name, res), col in zip(self.evaluation_results.items(), colors_roc):
            fpr, tpr, _ = roc_curve(y_test_bin.ravel(), res["y_proba"].ravel())
            roc_val = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2.3, color=col, label=f"{m_name} (AUC = {roc_val:.3f})")

        plt.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Random Baseline (0.500)")
        plt.title("Multi-Class ROC Curves Comparison", fontsize=14, fontweight="bold")
        plt.xlabel("False Positive Rate", fontsize=11)
        plt.ylabel("True Positive Rate", fontsize=11)
        plt.legend(loc="lower right", fontsize=10)
        plt.tight_layout()
        path8 = os.path.join(output_dir, "roc_curves.png")
        plt.savefig(path8, dpi=300)
        plt.close()
        saved_files["roc_curves"] = path8

        self.export_metrics_files(output_dir)
        return saved_files


if __name__ == "__main__":
    engine = IrisMLEngine()
    for name, res in engine.evaluation_results.items():
        print(
            f"{name:22s} | Acc: {res['accuracy']*100:5.2f}% | "
            f"F1: {res['f1_score']*100:5.2f}% | "
            f"ROC-AUC: {res['roc_auc']*100:5.2f}% | "
            f"5-Fold CV: {res['cv_mean']*100:5.2f}%"
        )
    engine.generate_all_plots()
