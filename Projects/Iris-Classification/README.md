# Iris Flower Species Classification

تطبيق وتصنيف فصائل زهرة السوسن (**Iris Setosa**, **Iris Versicolor**, **Iris Virginica**) ومقارنة أداء 5 خوارزميات تصنيف مختلفة مع واجهة سطح مكتب تفاعلية لعرض النتائج والرسومات البيانية.

---

## فكرة المشروع

يعتمد النظام على 4 قياسات أساسية للزهرة بالسنتيمتر (`Sepal Length`, `Sepal Width`, `Petal Length`, `Petal Width`) لتحديد الفصيلة بدقة عالية، مع مقارنة شاملة بين خمسة نماذج:
- Random Forest
- Decision Tree
- K-Nearest Neighbors (KNN)
- Logistic Regression
- Gaussian Naive Bayes

---

## نتائج ومقاييس النماذج (Evaluation Metrics)

تم تقسيم البيانات بنسبة 80% للتدريب و20% للاختبار (`Stratified Split`) مع تطبيق `5-Fold Cross-Validation`:

| Model | Test Accuracy | Precision | Recall | F1-Score | ROC-AUC | Log-Loss | 5-Fold CV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 96.67% | 96.97% | 96.67% | 96.66% | 98.83% | 0.145 | 96.00% +/- 3.89% |
| **Gaussian Naive Bayes** | 96.67% | 96.97% | 96.67% | 96.66% | 99.00% | 0.114 | 94.67% +/- 4.00% |
| **K-Nearest Neighbors** | 93.33% | 94.44% | 93.33% | 93.27% | 99.33% | 0.102 | 97.33% +/- 2.49% |
| **Logistic Regression** | 93.33% | 93.33% | 93.33% | 93.33% | 99.67% | 0.168 | 95.33% +/- 4.52% |
| **Decision Tree** | 93.33% | 93.33% | 93.33% | 93.33% | 97.33% | 0.219 | 95.33% +/- 3.40% |

---

## الرسومات البيانية (Diagrams)

### مقارنة أداء النماذج
![Model Benchmarking](visualizations/model_benchmarking.png)

### حدود الفصل ثنائية الأبعاد
![Decision Boundaries](visualizations/decision_boundaries_2d.png)

### منحنيات ROC-AUC
![ROC Curves](visualizations/roc_curves.png)

### هيكل شجرة القرار
![Decision Tree Architecture](visualizations/decision_tree_architecture.png)

### مصفوفات الالتباس
![Confusion Matrices](visualizations/confusion_matrices.png)

### أهمية الخصائص ومصفوفة الارتباط
| Feature Importance | Correlation Matrix |
| :---: | :---: |
| ![Feature Importance](visualizations/feature_importance.png) | ![Correlation Heatmap](visualizations/correlation_heatmap.png) |

![Feature Distributions](visualizations/feature_distributions.png)

---

## ملفات المشروع

```text
project-machine-learning/
├── main.py                           # مشغل المشروع الرئيسي
├── ml_engine.py                      # تدريب النماذج وحساب المقاييس وتوليد الرسومات
├── ml_gui.py                         # واجهة المستخدم الرسومية التفاعلية
├── generate_ml_report.py             # إنشاء التقرير بصيغة Word
├── ML_Project_Report.docx            # التقرير الكامل
├── Iris_Classification_Project.ipynb # ملف Jupyter Notebook
├── test_ml.py                        # اختبارات فحص الكود والنماذج
├── Run_Project.bat                   # ملف التشغيل السريع على Windows
├── requirements.txt                  # المكتبات المطلوبة
└── visualizations/                   # الرسومات البيانية وملفات المقاييس (CSV/JSON)
```

---

## طريقة التشغيل

```bash
pip install -r requirements.txt

# تشغيل الواجهة الرسومية
python main.py

# عرض المقاييس في الطرفية وتحديث الرسومات
python main.py --train

# تشغيل الاختبارات
python main.py --test
```
