# مشروع تصنيف المخلفات بالصور
### Machine Learning course project · Waste image classification

## 1. الفكرة
المشروع بياخد صورة لمخلف واحد ويحدد نوعه من 6 أصناف: كرتون، زجاج، معدن، ورق، بلاستيك، ومخلفات عامة،
ومع النتيجة بيظهر نسبة ثقة الموديل ورسمة باحتمالات كل الأصناف. الفكرة نفسها موجودة في مستند الأفكار (فكرة 10)
واللي طلبته: داتا Waste Classification، وشبكة CNN على الصور، وتقرير فيه Accuracy و F1-score.

## 2. الداتا
- **الداتا المستخدمة:** TrashNet (Gary Thung و Mindy Yang، مشروع CS229 في Stanford). 2527 صورة RGB، 6 أصناف.
- **المصدر:** https://github.com/garythung/trashnet · نسخة جاهزة للتحميل: https://huggingface.co/datasets/garythung/trashnet (ملف dataset-resized.zip، 41 ميجا)
- **ملاحظة عن Kaggle:** نفس الداتا منشورة على Kaggle باسم TrashNet / Garbage Classification. داتا Kaggle اللي اسمها
  waste classification data فيها صنفين بس (organic / recyclable)، فمش هتدي الأصناف المطلوبة (ورق، بلاستيك، زجاج)، عشان كده اتدربنا على TrashNet.
- **توزيع الصور:** 2527 صورة إجمالًا:

| الصنف | عدد الصور |
|---|---|
| كرتون (cardboard) | 403 |
| زجاج (glass) | 501 |
| معدن (metal) | 410 |
| ورق (paper) | 594 |
| بلاستيك (plastic) | 482 |
| مخلفات عامة (trash) | 137 |

- **التقسيم:** 70% تدريب (1768)، 15% تحقق (379)، 15% اختبار (380). التقسيم stratified وبذرة ثابتة 42،
  ومجموعة الاختبار متلمستش خالص أثناء التدريب أو اختيار الإعدادات.

## 3. الموديل
- **المعمارية:** EfficientNet-B0، شبكة CNN اتدربت قبل كده على ImageNet، استخدمناها كـ feature extractor بأوزانها المجمّدة
  (1280 feature لكل صورة). بعدها رأس تصنيف صغير: Linear(1280→256) + BatchNorm + ReLU + Dropout(0.3) + Linear(256→6).
  يعني CNN + transfer learning، مش Random Forest، وده المطلوب للصور.
- **التحسين (augmentation):** RandomResizedCrop بمقياس 0.7 إلى 1.0، وقلب أفقي، ونسختين لكل صورة في التدريب.
- **التدريب:** AdamW بمعدل تعلم 1e-3 وweight decay 1e-4، جدول cosine، batch 64، 46 epoch، class weights لصالح الصنف الأقل،
  وlabel smoothing 0.05. عدد الـ epochs اتاختار على مجموعة التحقق (45 أفضل من 20 و30 و60).
- **الاستدعاء (inference):** resize للضلع الأصغر 256 ثم center crop 224، وتطبيع بـ mean/std بتاعة ImageNet،
  ثم TTA: متوسط احتمال الصورة الأصلية والصورة المقلوبة أفقيًا.
- **التحويل لـ ONNX:** الموديل كله (backbone + رأس التصنيف + TTA) اتصدّر في ملف ONNX واحد، فالواجهة بتشغله بـ onnxruntime
  على CPU بدون PyTorch. الفرق بين مخرجات PyTorch و ONNX أقل من 1e-6.
- **الوقت والجهاز:** استخراج الـ features حوالي 4 دقايق، وتدريب الرأس حوالي دقيقة، على CPU بـ نواة واحدة.

## 4. النتائج على مجموعة الاختبار (380 صورة)
- **Accuracy = 90.3%**
- **Macro F1 = 0.905**
- Weighted F1 = 0.902
- Top-2 accuracy = 95.8%
- متوسط الثقة في التوقعات الصحيحة = 84.3%، وفي التوقعات الغلط = 51.9%

| الصنف | Precision | Recall | F1 | عدد الصور |
|---|---|---|---|---|
| كرتون (cardboard) | 0.900 | 0.900 | 0.900 | 60 |
| زجاج (glass) | 0.897 | 0.921 | 0.909 | 76 |
| معدن (metal) | 0.868 | 0.952 | 0.908 | 62 |
| ورق (paper) | 0.910 | 0.910 | 0.910 | 89 |
| بلاستيك (plastic) | 0.938 | 0.822 | 0.876 | 73 |
| مخلفات عامة (trash) | 0.905 | 0.950 | 0.927 | 20 |

![confusion](figures/confusion_matrix.png)
![f1](figures/per_class_f1.png)
![samples](figures/samples_grid.png)

## 5. الواجهة
واجهة Streamlit بسيطة وبالعربي: ترفع صورة من جهازك، أو تختار صورة جاهزة من الداتا، فتظهر النتيجة
باسم الصنف ونسبة الثقة ورسمة بأعلى الاحتمالات. لو الثقة أقل من 55% الواجهة بتحذر إن الصورة مش واضحة.
التشغيل: `pip install -r requirements.txt` ثم `streamlit run app.py` (التفاصيل في README).

## 6. الحدود (Limitations)
1. صور TrashNet مصورة في الاستوديو على خلفية بيضا وبجسم واحد في الصورة، فالصور من الموبايل في البيت أو الشارع
   (إضاءة ضعيفة، خلفية مليانة حاجات، أكتر من جسم) هتقل فيها الدقة.
2. صنف trash فيه 137 صورة بس، أقل بكتير من paper (594)، فالتمييز بينه وبين الأصناف التانية أضعف.
3. الـ backbone كان مجمّد، فالموديل بيتعلم من features عامة من ImageNet ومش متخصص بالكامل على شكل المخلفات.
   لو دربنا آخر طبقات في الشبكة على GPU، الدقة هتزيد.
4. الدقة على 380 صورة اختبار، فالنسبة فيها هامش خطأ تقريبًا ±3%.
5. نسب الثقة مش معايرة (calibrated) بشكل رسمي، فالأفضل تقراها كمؤشر مش كاحتمال دقيق.
6. الأصناف متوازنة تقريبًا لكن مش متساوية، ومفيش صنف "مش مخلف" فالواجهة ممكن تغلط لو رفعت صورة مش مخلف أصلًا.

## 7. تحسينات ممكنة
- fine-tuning لآخر بلوك في EfficientNet-B0 على GPU.
- داتا إضافية من صور موبايل حقيقية (مثل RealWaste) لتحسين الأداء خارج الاستوديو.
- معايرة الاحتمالات بـ temperature scaling، وإضافة صنف "غير معروف" برفض عند الثقة المنخفضة.
- تصدير نسخة quantized من الموديل لتشغيل أسرع على الموبايل.

## 8. مراجع
- Thung, G. and Yang, M. TrashNet: A Dataset of Images of Trash. Stanford CS229, 2016.
- Tan, M. and Le, Q. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML 2019.
- Streamlit documentation: https://docs.streamlit.io
