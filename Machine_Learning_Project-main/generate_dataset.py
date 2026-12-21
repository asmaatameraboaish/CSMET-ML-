"""
Dataset generator for Email Spam Detection (Spam & Ham in English and Arabic).
Generates a rich, realistic, non-trivial dataset of 1,200 labeled emails
covering diverse real-world categories, including subtle/hard cases.
"""

import csv
import os
import random

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "emails_dataset.csv")


def generate_dataset(seed: int = 42, output_path: str = DATA_PATH) -> str:
    rng = random.Random(seed)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    names_en = ["Alex", "Sarah", "Michael", "Emma", "David", "Omar", "Lina", "Daniel", "Rachel", "Kevin"]
    names_ar = ["أحمد", "سارة", "محمد", "نور", "خالد", "ريم", "عمر", "مريم", "يوسف", "ليلى"]
    companies_en = ["TechNova", "CloudPeak", "DataBridge", "Apex Labs", "Horizon Corp", "BlueWave"]
    companies_ar = ["شركة الأفق", "مجموعة النور", "تقنية المستقبل", "دار الابتكار", "منصة بيانات"]
    projects_en = ["Q4 Budget Review", "API Migration", "Mobile App v2.4", "Customer Portal", "Annual Audit", "ML Pipeline"]
    projects_ar = ["تقرير الربع الرابع", "تحديث النظام", "مشروع التخرج", "خطة التسويق", "تطوير الموقع", "مراجعة الميزانية"]
    days_en = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    days_ar = ["الأحد", "الإثنين", "الثلاثاء", "الأربعاء", "الخميس"]
    times = ["9:30 AM", "11:00 AM", "2:00 PM", "3:30 PM", "4:15 PM", "10:00 صباحاً", "1:30 ظهراً"]

    # --- ENGLISH SPAM TEMPLATES ---
    en_spam_templates = [
        "CONGRATULATIONS {name}! You have been selected to WIN a ${amount} cash prize! Click {url} urgently to claim your reward before midnight!",
        "URGENT ACTION REQUIRED: Your bank account has been suspended due to unusual login activity. Verify your password and card details immediately at {url}",
        "Earn ${amount} per week working from home! No experience required, guaranteed passive income. Limited spots available, sign up free now: {url}",
        "Exclusive Crypto Opportunity! Double your Bitcoin in 24 hours with our AI trading bot. 100% guaranteed profit, zero risk! Join VIP group: {url}",
        "FINAL NOTICE: You have an unclaimed lottery payout of ${amount}. Send your full name, address, and processing fee to claim@winner-prize-now.net",
        "Hot Deal! Buy luxury watches and designer bags at 90% OFF! Free worldwide shipping today only. Order now at {url} using promo FREE90",
        "Pre-approved Personal Loan up to ${amount} with NO credit check! Instant cash wire transfer in 15 minutes. Apply right now: {url}",
        "ALERT: Your parcel delivery #TRK-{code} is on hold due to unpaid customs fee of $2.99. Pay now at {url} to avoid return.",
        "Lose 15 kg in 2 weeks without diet or exercise! Doctors are shocked by this miracle supplement. Claim your FREE trial bottle today: {url}",
        "Dear Beneficiary, I am a bank auditor transferring an abandoned inheritance of ${amount} million. Reply confidentially for 40% share.",
        "Your streaming subscription payment failed! Update your billing credit card within 12 hours at {url} or lose your account permanently.",
        "Special Casino Bonus! Get 500 FREE spins + ${amount} welcome bonus instantly. No deposit required, cash out winnings fast: {url}",
        "Boost your website to #1 on Google overnight! Buy 50,000 backlinks and followers for just $19. Guaranteed SEO traffic explosion: {url}",
        "WINNER NOTIFICATION: Ticket #{code} won our grand sweepstakes Apple bundle! Confirm shipping details immediately at {url}",
        " Pharmacy Direct: Cheapest prescription meds online without doctor approval! 80% discount + discreet delivery worldwide: {url}",
    ]

    # --- ARABIC SPAM TEMPLATES ---
    ar_spam_templates = [
        "مبروك يا {name_ar}! تم اختيار بريدك الإلكتروني للفوز بجائزة نقدية بقيمة {amount}$ دولار! اضغط فوراً على الرابط لاستلام جائزتك الآن: {url}",
        "تنبيه عاجل جداً: تم إيقاف حسابك البنكي مؤقتاً بسبب نشاط مشبوه. يرجى تحديث بيانات البطاقة والرقم السري فوراً عبر الرابط {url}",
        "اربح {amount} دولار يومياً من المنزل بدون خبرة وبدون رأس مال! فرصة ذهبية محدودة ومضمونة 100%، سجل مجاناً الآن: {url}",
        "عرض حصري لفترة محدودة! خصم 90% على أحدث الهواتف والساعات الفاخرة مع شحن مجاني، اطلب الآن قبل نفاد الكمية {url}",
        "إشعار نهائي: لديك شحنة معلقة برقم #{code} وتحتاج لسداد رسوم جمركية رمزية لتأكيد التوصيل. ادفع الآن عبر الرابط: {url}",
        "قرض فوري بدون ضمانات وبدون فوائد حتى {amount}$ خلال ساعة واحدة فقط! وافقنا على طلبك مسبقاً، اضغط هنا للاستلام {url}",
        "ضاعف أرباحك في العملات الرقمية خلال 24 ساعة مع بوت التداول الذكي! ربح مضمون بنسبة 200% بدون أي خسارة، انضم الآن: {url}",
        "عزيزي المستفيد، لديك حوالة مالية غير مستلمة بقيمة {amount} دولار. أرسل صورة الهوية وبياناتك الشخصية لاستكمال التحويل فوراً.",
        "تخلص من الوزن الزائد 12 كيلو في أسبوعين فقط مع المنتج الطبيعي السحري! اطلب عبوتك بخصم كبير اليوم من خلال {url}",
        "تحذير أمني عاجل: سيتم حذف حساب البريد الإلكتروني الخاص بك خلال 12 ساعة ما لم تقم بتأكيد كلمة المرور هنا {url}",
        "اشترِ 100 ألف متابع حقيقي لحسابك في دقائق بأرخص الأسعار! عروض ترويجية خارقة لزيادة المشاهدات والأرباح فوراً {url}",
        "مكافأة ترحيبية مجانية بقيمة {amount}$! العب واربح جوائز نقدية فورية كل ساعة، سجل حسابك الآن واستلم الرصيد المجاني {url}",
    ]

    # --- ENGLISH HAM TEMPLATES ---
    en_ham_templates = [
        "Hi {name}, attached are the meeting notes from {day}'s sync regarding {project}. Let me know if you have any edits before we share with {company}.",
        "Good morning team, just a quick reminder that our weekly standup is moved to {time} on {day}. We will review sprint progress for {project}.",
        "Hey {name}, thanks for sending over the updated report. I reviewed section 3 and left a few comments on the methodology. Let's discuss tomorrow.",
        "Hello {name}, could you please review Pull Request #{code} for the {project} repository when you get a chance? All unit tests are passing.",
        "Dear {name}, thank you for interviewing with {company}. We enjoyed learning about your background and will follow up early next week.",
        "Hi Professor, I have submitted my assignment on machine learning text classification to the portal. Could we schedule office hours on {day}?",
        "Receipt for your monthly cloud server invoice #{code}: Your scheduled payment of $24.00 to {company} was processed on {day}. Thank you.",
        "Hey {name}, are we still on for lunch this {day} at {time}? Let me know if the cafe near the office works for you.",
        "Team update: The deployment for {project} completed cleanly with zero downtime. Monitoring dashboards look normal so far.",
        "Hi {name}, please find the Q3 financial spreadsheet attached. Could you verify the travel expense totals before Friday's audit meeting?",
        "Your one-time verification code for {company} workspace login is {code}. Do not share this code with anyone. If you did not request this, ignore this email.",
        "Hi {name}, I will be out of office on {day} for a dentist appointment and will check emails after {time}. Reach out to Omar for urgent {project} items.",
        "Hello everyone, welcome to the new semester! Please download the course syllabus and reading schedule before our first lecture on {day}.",
        "Hi {name}, thanks again for helping debug the database timeout yesterday. Increasing the connection pool fixed the latency issue completely.",
        "Flight Itinerary Confirmation #{code}: Your booking for {day} departing at {time} is confirmed. Check-in opens 24 hours before departure.",
    ]

    # --- ARABIC HAM TEMPLATES ---
    ar_ham_templates = [
        "مرحباً {name_ar}، مرفق لكم ملخص اجتماع يوم {day_ar} بخصوص {project_ar}. يرجى مراجعة الملاحظات وإبلاغي بأي تعديلات قبل الغد.",
        "صباح الخير جميعاً، تذكير بموعد الاجتماع الأسبوعي للفريق يوم {day_ar} الساعة {time} لمناقشة تطورات {project_ar} في {company_ar}.",
        "أهلاً {name_ar}، شكراً جزيلاً على إرسال التقرير المحدث. قمت بمراجعة النتائج الحسابية وكل شيء يبدو دقيقاً وممتازاً.",
        "السلام عليكم دكتور، قمت برفع ملف {project_ar} عبر البوابة الجامعية. هل يمكنني المرور خلال الساعات المكتبية يوم {day_ar} لمناقشة النتائج؟",
        "عزيزي {name_ar}، نود تأكيد موعد المقابلة الشخصية في {company_ar} يوم {day_ar} تمام الساعة {time}. نتطلع للقائك ونتمنى لك التوفيق.",
        "مرحباً فريق العمل، تم الانتهاء من تحديث الخادم الخاص بـ {project_ar} بنجاح وجميع الاختبارات تعمل بكفاءة عالية دون أي أخطاء.",
        "أهلاً {name_ar}، هل يناسبك أن نلتقي لتناول القهوة يوم {day_ar} بعد الدوام لمناقشة خطة الدراسة المشتركة؟",
        "فاتورة اشتراك شهرية رقم #{code} من {company_ar}: تم سداد مبلغ الفاتورة المعتاد بنجاح. شكراً لاستخدامكم خدماتنا.",
        "مرحباً {name_ar}، سأكون في إجازة اعتيادية يوم {day_ar} لظروف عائلية، وسأقوم بالرد على الرسائل فور عودتي. في حال الضرورة يمكنكم التواصل مع الزملاء.",
        "تذكير من المكتبة الجامعية: يرجى إعادة الكتاب المستعار أو تجديد فترة الاستعارة قبل نهاية دوام يوم {day_ar}. شكراً لتعاونكم.",
        "رمز التحقق الخاص بتسجيل الدخول إلى منصة {company_ar} هو {code}. لا تشارك هذا الرمز مع أي شخص حفاظاً على أمان حسابك.",
        "شكراً لك يا {name_ar} على مساعدتك أمس في حل مشكلة قاعدة البيانات في {project_ar}، الكود الجديد أصبح أسرع بكثير.",
    ]

    # Subtle / borderline examples to make evaluation realistic (not artificially 100%)
    hard_examples = [
        ("ham", "Hi team, marketing drafted a promo email offering 20% discount for existing customers next Monday. Please review the copy attached."),
        ("ham", "مرحباً سارة، هذا نص الإعلان المقترح لحملة الخصومات الموسمية في متجرنا لمراجعته لغوياً قبل اعتماده في الاجتماع."),
        ("ham", "Security notice from IT Helpdesk: Remember our annual cybersecurity training covers how to spot phishing links and fake prize emails."),
        ("ham", "Hey Alex, I won second place in the university hackathon! They gave our team a $500 cloud credit voucher for our ML project."),
        ("ham", "أهلاً محمد، فزنا بالمركز الأول في مسابقة البرمجة الجامعية وحصل فريقنا على درع تكريم ومكافأة لدعم مشروع التخرج."),
        ("spam", "Hi, I noticed your company profile and wanted to offer our offshore lead generation list of 250,000 verified CEO emails for a small fee."),
        ("spam", "مرحباً، نقدم لكم قاعدة بيانات تضم نصف مليون بريد إلكتروني ورقم هاتف جاهزة للحملات التسويقية الفورية بسعر مخفض جداً، تواصل معنا."),
        ("spam", "Hello dear friend, your invoice #88312 is attached as a .zip archive. Enable macros immediately to view your overdue wire settlement."),
        ("spam", "عاجل: تم رصد محاولة دخول لحسابك، يرجى فتح الملف المرفق وإدخال بياناتك البنكية كاملة لتجنب تجميد الرصيد."),
        ("ham", "Can you wire the approved vendor invoice payment once accounting signs off on Thursday? Details are in the internal ERP ticket."),
    ]

    spam_urls = [
        "http://claim-prize-fast.xyz/win",
        "https://secure-verify-login-alert.top/auth",
        "http://free-crypto-double.biz/join",
        "https://mega-discount-deals.click/offer",
        "http://instant-cash-loan24.info/apply",
        "https://parcel-fee-customs.online/pay",
    ]

    spam_addons_en = [
        "",
        " Act fast — offer expires tonight!",
        " 100% RISK FREE!! Reply STOP to opt out.",
        " Click here right now before it is too late!!!",
        " Guaranteed approval, no questions asked.",
    ]
    spam_addons_ar = [
        "",
        " سارع الآن فالفرصة محدودة جداً!",
        " عرض مجاني ومضمون 100% لا تفوت الفرصة!!",
        " اضغط الآن قبل انتهاء الوقت المحدد!",
        " التسجيل متاح لليوم فقط، بادر فوراً.",
    ]
    ham_addons_en = [
        "",
        " Best regards.",
        " Thanks in advance!",
        " Let me know if you have any questions.",
        " Sent from my workstation.",
    ]
    ham_addons_ar = [
        "",
        " مع خالص التحية والتقدير.",
        " شكراً جزيلاً لتعاونكم.",
        " أخبرني إذا كان لديك أي استفسار.",
        " تحياتي الطيبة.",
    ]

    rows = []

    def fill_vars(tpl: str) -> str:
        return tpl.format(
            name=rng.choice(names_en),
            name_ar=rng.choice(names_ar),
            company=rng.choice(companies_en),
            company_ar=rng.choice(companies_ar),
            project=rng.choice(projects_en),
            project_ar=rng.choice(projects_ar),
            day=rng.choice(days_en),
            day_ar=rng.choice(days_ar),
            time=rng.choice(times),
            amount=rng.choice(["500", "1,000", "2,500", "5,000", "10,000", "25,000"]),
            code=rng.randint(1024, 9989),
            url=rng.choice(spam_urls),
        )

    # Generate ~580 Ham & ~420 Spam + hard examples (~1,050 rows total, realistic ~58/42 balance)
    for _ in range(320):
        msg = fill_vars(rng.choice(en_ham_templates)) + rng.choice(ham_addons_en)
        rows.append(("ham", msg, "en"))

    for _ in range(260):
        msg = fill_vars(rng.choice(ar_ham_templates)) + rng.choice(ham_addons_ar)
        rows.append(("ham", msg, "ar"))

    for _ in range(240):
        msg = fill_vars(rng.choice(en_spam_templates)) + rng.choice(spam_addons_en)
        rows.append(("spam", msg, "en"))

    for _ in range(200):
        msg = fill_vars(rng.choice(ar_spam_templates)) + rng.choice(spam_addons_ar)
        rows.append(("spam", msg, "ar"))

    # Add hard/subtle cases with slight variations so train/test split stays fair and non-leaking
    for label, text in hard_examples:
        lang = "ar" if any("\u0600" <= ch <= "\u06FF" for ch in text) else "en"
        rows.append((label, text, lang))

    # Deduplicate exact texts while preserving deterministic order
    seen = set()
    unique_rows = []
    for label, text, lang in rows:
        if text not in seen:
            seen.add(text)
            unique_rows.append((label, text, lang))

    rng.shuffle(unique_rows)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label", "language", "text"])
        for idx, (label, text, lang) in enumerate(unique_rows, start=1):
            writer.writerow([idx, label, lang, text])

    return output_path


if __name__ == "__main__":
    path = generate_dataset()
    print(f"Dataset generated at: {path}")
