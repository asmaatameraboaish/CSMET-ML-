# Fake News Detection (NLP + TF-IDF + Logistic Regression / Naive Bayes)

## فكرة المشروع
موديل بياخد نص خبر، يحلل محتواه بـ NLP، ويصنّفه إلى **Real** أو **Fake** بناءً على داتا مُصنّفة مسبقًا.

## الأدوات
Python, pandas, scikit-learn (TfidfVectorizer, LogisticRegression, MultinomialNB), matplotlib, Streamlit

## الداتا
Kaggle: "Fake and Real News Dataset" (ملفين: Fake.csv و True.csv) - حطهم في فولدر `data/`

## التشغيل
```
pip install -r requirements.txt
python train.py            # تدريب + تقييم + حفظ أفضل موديل (model.joblib)
streamlit run app.py       # الواجهة
python predict.py "text"   # تجربة سريعة من الـ terminal
```

## خطوات المشروع
1. تحميل الداتا ودمجها (Fake=0, Real=1) وحذف المكرر.
2. تنظيف النص (lowercase، حذف روابط/رموز/أرقام، حذف stop words، وحذف علامة "(Reuters)" لمنع data leakage).
3. تحويل النص لتمثيل رقمي بـ TF-IDF (unigrams + bigrams).
4. تقسيم 80% تدريب / 20% اختبار (stratified).
5. تدريب Logistic Regression و Naive Bayes ومقارنتهم.
6. التقييم: Accuracy, Precision, Recall, F1-score + Confusion Matrix.
7. واجهة بسيطة تعرض التصنيف المتوقع مع توضيح إنه تقدير من الموديل وليس تأكيدًا لصحة الخبر.

## النتايج
بعد ما تشغّل `train.py` هتلاقي الجدول في `outputs/results.csv` وصور الـ Confusion Matrix في `outputs/`.

## القيود
- الموديل متدرّب على أخبار إنجليزية أمريكية في فترة معينة، فمش بيتأكد من الحقائق، بيتعلم الأسلوب اللغوي بس.
- ممكن يغلط مع أخبار من مواضيع أو مصادر مختلفة عن داتا التدريب.
