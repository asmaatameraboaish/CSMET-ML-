"""
Project Report Generator (.docx)
Iris Flower Species Classification and Model Comparison
"""

import os
import sys
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
from ml_engine import IrisMLEngine


def set_cell_background(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    tcPr.append(shd)


def add_figure(doc, img_path, caption_text, width_in=6.0):
    if os.path.exists(img_path):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.add_run().add_picture(img_path, width=Inches(width_in))
        p_cap = doc.add_paragraph(caption_text)
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.runs[0].font.size = Pt(9.5)
        p_cap.runs[0].font.italic = True


def create_report():
    engine = IrisMLEngine()
    viz_dir = os.path.join(BASE_DIR, "visualizations")
    if not os.path.exists(os.path.join(viz_dir, "roc_curves.png")):
        engine.generate_all_plots(viz_dir)

    doc = Document()
    for s in doc.sections:
        s.top_margin = Inches(0.9)
        s.bottom_margin = Inches(0.9)
        s.left_margin = Inches(0.9)
        s.right_margin = Inches(0.9)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_title = p_title.add_run("IRIS FLOWER SPECIES CLASSIFICATION REPORT\n")
    r_title.font.size = Pt(20)
    r_title.font.bold = True
    r_title.font.color.rgb = RGBColor(31, 106, 165)

    p_proj = doc.add_paragraph()
    p_proj.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_proj = p_proj.add_run("Morphological Analysis and Multi-Model Evaluation\n")
    r_proj.font.size = Pt(13)
    r_proj.font.bold = True
    r_proj.font.color.rgb = RGBColor(80, 80, 80)

    # 1. Overview
    doc.add_heading("1. Project Overview", level=1)
    doc.add_paragraph(
        "This report documents an end-to-end classification system built on the UCI Iris flower dataset "
        "(150 samples across three species: Iris Setosa, Iris Versicolor, and Iris Virginica). "
        "Five classification models are trained, evaluated, and compared using stratified train-test splitting "
        "(80% training, 20% testing) and 5-fold stratified cross-validation: Random Forest, Decision Tree, "
        "K-Nearest Neighbors (KNN), Logistic Regression, and Gaussian Naive Bayes."
    )

    # 2. Exploratory Data Analysis
    doc.add_heading("2. Dataset Exploration and Feature Correlations", level=1)
    doc.add_paragraph(
        "Each flower sample includes four continuous measurements in centimeters: Sepal Length, Sepal Width, "
        "Petal Length, and Petal Width. Petal Length and Petal Width show a strong positive correlation (0.96) "
        "and provide clear class separation across the three species."
    )
    add_figure(doc, os.path.join(viz_dir, "feature_distributions.png"),
               "Figure 1: Feature distributions across the three Iris species.", 5.9)
    add_figure(doc, os.path.join(viz_dir, "correlation_heatmap.png"),
               "Figure 2: Feature correlation matrix.", 5.2)

    # 3. Decision Tree & Decision Boundaries
    doc.add_heading("3. Decision Tree Rules and 2D Decision Regions", level=1)
    doc.add_paragraph(
        "The Decision Tree classifier splits nodes by minimizing Gini Impurity, while Random Forest combines "
        "100 decision trees to improve stability and generalization."
    )
    add_figure(doc, os.path.join(viz_dir, "decision_tree_architecture.png"),
               "Figure 3: Trained Decision Tree hierarchy.", 6.1)
    add_figure(doc, os.path.join(viz_dir, "decision_boundaries_2d.png"),
               "Figure 4: 2D decision boundaries in petal feature space.", 6.1)

    # 4. Evaluation Metrics
    doc.add_heading("4. Model Evaluation Metrics", level=1)
    table = doc.add_table(rows=1, cols=7)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "5-Fold CV"]
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        hdr_cells[i].paragraphs[0].runs[0].font.bold = True
        hdr_cells[i].paragraphs[0].runs[0].font.size = Pt(9.5)
        set_cell_background(hdr_cells[i], "1F6AA5")
        hdr_cells[i].paragraphs[0].runs[0].font.color.rgb = RGBColor(255, 255, 255)

    for name, res in engine.evaluation_results.items():
        row = table.add_row().cells
        row[0].text = name
        row[1].text = f"{res['accuracy']*100:.2f}%"
        row[2].text = f"{res['precision']*100:.2f}%"
        row[3].text = f"{res['recall']*100:.2f}%"
        row[4].text = f"{res['f1_score']*100:.2f}%"
        row[5].text = f"{res['roc_auc']*100:.2f}%"
        row[6].text = f"{res['cv_mean']*100:.2f}% +/- {res['cv_std']*100:.2f}%"
        for c in row:
            c.paragraphs[0].runs[0].font.size = Pt(9)

    doc.add_paragraph()
    add_figure(doc, os.path.join(viz_dir, "model_benchmarking.png"),
               "Figure 5: Performance comparison across all five models.", 6.0)
    add_figure(doc, os.path.join(viz_dir, "confusion_matrices.png"),
               "Figure 6: Confusion matrices on the holdout test set (N=30).", 6.1)
    add_figure(doc, os.path.join(viz_dir, "roc_curves.png"),
               "Figure 7: Multi-class ROC curves comparison.", 5.6)
    add_figure(doc, os.path.join(viz_dir, "feature_importance.png"),
               "Figure 8: Feature importance comparison (Decision Tree vs. Random Forest).", 5.5)

    out_file = os.path.join(BASE_DIR, "ML_Project_Report.docx")
    doc.save(out_file)
    print(f"Saved report: {out_file}")
    return out_file


def build_academic_report():
    return create_report()


if __name__ == "__main__":
    create_report()
