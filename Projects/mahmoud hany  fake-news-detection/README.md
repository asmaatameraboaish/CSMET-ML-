# كشف الأخبار المضللة | Fake News Detection

مشروع مادة تعلم الآلة: موديل يأخذ نص خبر ويصنّفه كخبر **حقيقي** أو **مضلل** باستخدام معالجة اللغة الطبيعية و TF-IDF مع Logistic Regression و Multinomial Naive Bayes، مع واجهة Streamlit عربية.

A Machine Learning course project: a text classifier that labels a news item as **real** or **fake** using TF-IDF features with Logistic Regression and Multinomial Naive Bayes, plus an Arabic Streamlit interface.

- [القسم العربي](#القسم-العربي)
- [English section](#english-section)

---

## القسم العربي

### عن المشروع

الفكرة المطلوبة في المادة: موديل يستقبل نص خبر، يحلل محتواه، ويصنفه إلى حقيقي أو مضلل بناءً على بيانات مدرّبة مسبقًا. المشروع ينفذ الخط الكامل:

1. تحميل بيانات أخبار مصنفة (حقيقية ومضللة).
2. تنظيف النص (حروف صغيرة، حذف الروابط والوسوم والأرقام وعلامات الترقيم).
3. تحويل النص إلى أرقام باستخدام TF-IDF مع كلمات مفردة وثنائية (uni-grams و bi-grams).
4. تدريب موديلين ومقارنتهما: Logistic Regression و Multinomial Naive Bayes.
5. قياس Accuracy و Precision و Recall و F1-score، ورسم مصفوفة الارباك (Confusion Matrix) وتقرير التصنيف لكل موديل.
6. حفظ أفضل موديل والـ vectorizer باستخدام joblib.
7. واجهة Streamlit عربية من اليمين لليسار: المستخدم يلصق الخبر ويضغط زر، فيظهر التصنيف مع درجة الثقة وملاحظة أن النتيجة تقدير وليست تأكيدًا.

### البيانات

المشروع يستخدم **ISOT Fake and Real News Dataset** من مختبر ISOT في جامعة فيكتوريا (كندا)، وهو نفس الداتاسِت المنشور على Kaggle باسم Fake and Real News dataset.

- `Fake.csv`: 23,481 مقالًا مضللًا.
- `True.csv`: 21,417 مقالًا حقيقيًا من وكالة رويترز.
- الإجمالي: 44,898 مقالًا. بعد حذف الصفوف الفارغة تقريبًا استُخدم 44,878 مقالًا.
- ترخيص صفحة Kaggle: CC BY-NC-SA 4.0. الاستخدام هنا أكاديمي وغير تجاري.
- روابط المصدر:
  - Kaggle: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
  - مرآة عامة على Hugging Face (نفس الملفين بدون تعديل): https://huggingface.co/datasets/genesisqu/fake-real-news

**طريقة الحصول على البيانات كاملة** (أمر واحد، بدون حساب Kaggle):

```bash
python data/download_data.py
```

السكربت ينزّل `data/Fake.csv` و `data/True.csv` ويتحقق من عدد الصفوف. البديل عبر Kaggle CLI إذا كان لديك توكن خاص بك:

```bash
kaggle datasets download -d clmentbisaillon/fake-and-real-news-dataset
unzip fake-and-real-news-dataset.zip -d data
```

المستودع يحتوي أيضًا على عينة صغيرة متوازنة (`data/sample_news.csv`، 600 مقال: 300 مضلل و300 حقيقي) حتى يعمل المشروع فورًا بدون تحميل أي شيء. الموديل المرفق في `models/` مدرّب على البيانات الكاملة، لذلك أرقام النتائج أدناه من البيانات الكاملة.

### التثبيت والتشغيل

المشروع مجرّب على Python 3.10.

```bash
# 1) نزّل المشروع ثم ادخل المجلد
cd fake-news-detection

# 2) بيئة افتراضية
python -m venv .venv

# ويندوز
.venv\Scripts\activate
# لينكس أو ماك
source .venv/bin/activate

# 3) المكتبات
pip install -r requirements.txt

# 4) شغّل التطبيق مباشرة (الموديل المدرّب موجود داخل models/)
streamlit run app.py
```

التطبيق يفتح على `http://localhost:8501`.

**إعادة تدريب الموديل:**

```bash
# على البيانات الكاملة (نزّلها أولًا بالأمر أعلاه)
python data/download_data.py
python train.py

# أو على العينة المرفقة فقط، سريع ويناسب أي جهاز
python train.py --sample
```

`train.py` يطبع كل الخطوات والمقاييس في الطرفية، ويكتب النتائج في `results/` والموديل في `models/`.

**دفتر الملاحظات:** `notebooks/train.ipynb` ينفذ نفس الخطوات خلية بخلية مع شرح، ويستورد دوال التنظيف من `text_utils.py` حتى تكون النتائج مطابقة للسكربت.

### النتائج المقاسة

عدد صفوف الاختبار: 8,976 مقالًا (20% من البيانات، تقسيم عشوائي ببذرة 42 مع الحفاظ على نسب الفئتين). الفئة الموجبة في كل المقاييس هي "مضلل".

| الموديل | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression | 99.38% | 99.66% | 99.15% | 99.40% |
| Multinomial Naive Bayes | 96.27% | 96.42% | 96.44% | 96.43% |

أفضل موديل: **Logistic Regression** بدرجة F1 = 99.40%، وهو المحفوظ في `models/model.joblib`.

**تجربة تسريب المصدر (Leakage):** كثير من مقالات رويترز تبدأ بـ `WASHINGTON (Reuters) -`، ومقالات المواقع المضللة تحمل عبارات مثل `featured image via`. أعدنا تدريب نفس الخط على 8,000 مقال بعد حذف هذه العلامات:

| الحالة | Accuracy | F1 |
|---|---|---|
| مع علامات المصدر | 98.44% | 98.44% |
| بدون علامات المصدر | 97.44% | 97.44% |

الفارق نقطة مئوية واحدة تقريبًا، أي أن معظم الدقة تأتي من أسلوب الكتابة نفسه لا من اسم الوكالة، لكن جزءًا صغيرًا من النتيجة ما زال "طريقًا مختصرًا" تعلّمه الموديل من طريقة جمع البيانات. هذه نقطة مهمة في المناقشة.

### الحدود والقيود

- **النتيجة تقدير وليست حكمًا:** الموديل لا يتحقق من الوقائع ولا يبحث عن المصدر الأصلي. هو يحسب احتمالًا بناءً على أنماط لغوية رآها في بيانات التدريب، والواجهة تكتب هذه الملاحظة للمستخدم في كل مرة.
- الموديل يتعلم أسلوب الكتابة، لا صحة المعلومات. خبر كاذب مكتوب بأسلوب رويترز قد يمر، وخبر صحيح بأسلوب غير مألوف قد يُصنّف مضللًا.
- البيانات كلها إنجليزية وأمريكية وسياسية في الأساس (2016-2017)، لذلك الأداء على نصوص عربية أو أخبار حديثة أقل بكثير.
- النصوص القصيرة جدًا (عنوان من كلمتين) أقل موثوقية من مقال كامل.
- الفئتان في هذا الداتاسِت متوازنتان تقريبًا، لذلك Accuracy مقياس مقبول هنا، لكن في بيانات غير متوازنة يجب الاعتماد على F1 و Recall للفئة المضللة.

### هيكل المشروع

```text
fake-news-detection/
├── app.py                  واجهة Streamlit العربية
├── train.py                سكربت التدريب والتقييم الكامل
├── text_utils.py           دوال تنظيف النص المشتركة
├── requirements.txt        المكتبات بإصداراتها المجرّبة
├── README.md
├── notebooks/
│   └── train.ipynb         نفس خطوات التدريب خلية بخلية
├── data/
│   ├── download_data.py    تنزيل البيانات الكاملة
│   └── sample_news.csv     عينة 600 مقال مرفقة مع المستودع
├── models/
│   ├── model.joblib        الموديل الأفضل (Logistic Regression)
│   ├── vectorizer.joblib   TF-IDF المحفوظ
│   └── model_info.json     بيانات الموديل والمقاييس
├── results/
│   ├── metrics.csv
│   ├── metrics.json
│   ├── classification_report_*.txt
│   ├── confusion_matrix_*.png
│   ├── model_comparison.png
│   └── top_features.png
├── screenshots/
│   ├── app_01_home.png
│   ├── app_02_fake.png
│   ├── app_03_real.png
│   └── app_04_details.png
└── docs/
    ├── walkthrough_ar.md   الشرح العربي الكامل
    └── walkthrough_ar.pdf
```

### صور من التطبيق

![واجهة التطبيق](screenshots/app_01_home.png)

![نتيجة خبر مضلل](screenshots/app_02_fake.png)

![نتيجة خبر حقيقي](screenshots/app_03_real.png)

![الكلمات المؤثرة في القرار](screenshots/app_04_details.png)

### الرسوم البيانية

![مقارنة الموديلين](results/model_comparison.png)

![مصفوفة الارباك لوجستيك](results/confusion_matrix_logistic_regression.png)

![مصفوفة الارباك نايف بايز](results/confusion_matrix_multinomial_naive_bayes.png)

![أهم الكلمات](results/top_features.png)

### رفع المشروع على GitHub

```bash
# من داخل مجلد المشروع
git init
git add .
git commit -m "Fake news detection with TF-IDF, Logistic Regression and Naive Bayes"
git branch -M main

# أنشئ مستودعًا فارغًا على GitHub أولًا، ثم استبدل USERNAME باسم حسابك
git remote add origin https://github.com/USERNAME/fake-news-detection.git
git push -u origin main
```

ملاحظة: ملف `.gitignore` يمنع رفع البيانات الكاملة (`data/Fake.csv` و `data/True.csv`) والبيئة الافتراضية، لكنه يسمح برفع `data/sample_news.csv` والموديل المدرّب (حوالي 1 ميجابايت) حتى يعمل التطبيق مباشرة بعد الاستنساخ.

---

## English section

### What this project is

A complete fake news detection pipeline built for a Machine Learning course:

1. Load a labelled news dataset (real and fake articles).
2. Clean the text (lowercase, strip URLs, HTML tags, digits and punctuation).
3. Convert the text into TF-IDF features (unigrams and bigrams).
4. Train and compare two models: Logistic Regression and Multinomial Naive Bayes.
5. Report Accuracy, Precision, Recall and F1-score, with a confusion matrix and a classification report for each model.
6. Save the best model and the vectoriser with joblib.
7. Serve it in an Arabic, right to left Streamlit app where a user pastes a news item and gets the predicted class, the confidence, and a clear note that the output is an estimate.

### Dataset

The project uses the **ISOT Fake and Real News Dataset** from the ISOT lab at the University of Victoria, the same dataset published on Kaggle as "Fake and Real News dataset".

- `Fake.csv`: 23,481 fake articles.
- `True.csv`: 21,417 real Reuters articles.
- Total: 44,898 rows, 44,878 used after dropping near-empty rows.
- License on the Kaggle page: CC BY-NC-SA 4.0. This project is academic and non commercial.
- Sources:
  - Kaggle: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
  - Public mirror of the same two files on Hugging Face: https://huggingface.co/datasets/genesisqu/fake-real-news

Fetch the full dataset (no Kaggle account needed):

```bash
python data/download_data.py
```

The script downloads `data/Fake.csv` and `data/True.csv` and checks the row counts. Kaggle CLI alternative if you have your own token:

```bash
kaggle datasets download -d clmentbisaillon/fake-and-real-news-dataset
unzip fake-and-real-news-dataset.zip -d data
```

The repo also ships a balanced 600 article sample (`data/sample_news.csv`) so it runs out of the box. The committed model in `models/` was trained on the full dataset, so the numbers below come from the full dataset.

### Setup and run

Tested on Python 3.10.

```bash
cd fake-news-detection
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux or macOS
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The app opens on `http://localhost:8501`.

Retrain the model:

```bash
python data/download_data.py   # full dataset
python train.py                # train, evaluate, save model and plots

python train.py --sample       # fast run on the bundled sample only
```

The notebook `notebooks/train.ipynb` walks through the same steps cell by cell and imports the cleaning functions from `text_utils.py`, so its numbers match the script.

### Measured results

Test set: 8,976 articles (20% hold-out, random split with seed 42, stratified). The positive class in every metric is "fake".

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression | 99.38% | 99.66% | 99.15% | 99.40% |
| Multinomial Naive Bayes | 96.27% | 96.42% | 96.44% | 96.43% |

Best model: **Logistic Regression**, F1 = 99.40%, saved to `models/model.joblib`.

**Source leakage experiment.** Many Reuters articles start with `WASHINGTON (Reuters) -` and scraped fake articles carry phrases such as `featured image via`. Retraining the same pipeline on an 8,000 article subsample after removing those markers gives:

| Setting | Accuracy | F1 |
|---|---|---|
| With source markers | 98.44% | 98.44% |
| Without source markers | 97.44% | 97.44% |

The drop is about one percentage point, so most of the accuracy comes from writing style rather than from the agency name, but a small part of the score is still a shortcut learned from how the dataset was collected.

### Limitations

- **An estimate, not a verdict.** The model does not check facts and does not look for the original source. It returns a probability based on writing patterns seen during training, and the app states this to the user on every prediction.
- It learns style, not truth: a false story written in wire service style can pass, and a true story in an unusual style can be flagged.
- The data is English and mostly US politics from 2016 and 2017, so performance on Arabic or current news is much lower.
- Very short inputs (a two word headline) are less reliable than a full article.
- The two classes are nearly balanced here, which is why Accuracy is meaningful; on unbalanced data, F1 and recall for the fake class matter more.

### Repository structure

See the Arabic section above; the tree is the same.

### Screenshots and plots

See the images above. They are generated from the real app and from the real training run in this repository.

### Pushing to GitHub

```bash
git init
git add .
git commit -m "Fake news detection with TF-IDF, Logistic Regression and Naive Bayes"
git branch -M main
git remote add origin https://github.com/USERNAME/fake-news-detection.git
git push -u origin main
```

`.gitignore` keeps the full dataset and the virtual environment out of the repository, and keeps `data/sample_news.csv` plus the trained model (about 1 MB) inside it, so a fresh clone runs the app immediately.

### Walkthrough

`docs/walkthrough_ar.md` and `docs/walkthrough_ar.pdf` contain the full Arabic walkthrough: every step, every function, why TF-IDF, what each metric means, why the confusion matrix matters, what overfitting means here, and the questions an instructor is likely to ask with answers.
