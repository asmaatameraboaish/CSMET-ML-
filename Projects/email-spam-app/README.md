# 📧 Email Spam Detection Pro

تطبيق Machine Learning كامل لاكتشاف الرسائل المزعجة (**Spam / Ham**) مع مقارنة **5 خوارزميات**:
- **Naive Bayes**
- **Logistic Regression**
- **Decision Tree**
- **Linear SVM**
- **XGBoost**

## مميزات التنظيف (Text Cleaning)
- تحويل الحروف إلى صغيرة (Lowercasing)
- إزالة الروابط وعناوين البريد الإلكتروني
- إزالة علامات الترقيم والأرقام والرموز الخاصة
- إزالة حروف الجر وكلمات التوقف (Stopwords) بالعربية والإنجليزية

## التشغيل
```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```
