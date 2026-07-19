# EL3ABD AI - Vercel Deployment

## 🚀 خطوات النشر على Vercel

### 1. تجهيز الملفات

هيكل المشروع:
```
el3abd-vercel/
├── api/
│   └── index.py          # التطبيق الرئيسي (FastAPI)
├── vercel.json           # إعدادات Vercel
├── requirements.txt      # المكتبات المطلوبة
├── .gitignore           # ملفات تتجاهل
└── README.md            # دليل النشر
```

### 2. إنشاء GitHub Repo

```bash
# 1. نزل الملفات دي في فولدر
mkdir el3abd-vercel
cd el3abd-vercel

# 2. اعمل Git repo
git init

# 3. ضيف الملفات
git add .

# 4. Commit
git commit -m "EL3ABD AI - Initial commit"

# 5. ارفعه على GitHub
# اعمل repo جديد على GitHub (بدون README, .gitignore, license)
git remote add origin https://github.com/YOUR_USERNAME/el3abd-vercel.git
git branch -M main
git push -u origin main
```

### 3. النشر على Vercel

#### الطريقة 1: من الموقع (أسهل)
1. روح [vercel.com](https://vercel.com)
2. سجل دخول (ممكن بالـ GitHub)
3. اضغط "Add New Project"
4. اختار الـ repo بتاعك `el3abd-vercel`
5. Framework Preset: اختار `Other`
6. اضغط "Deploy"

#### الطريقة 2: من Terminal
```bash
# نزل Vercel CLI
npm i -g vercel

# سجل دخول
vercel login

# انشر (في فولدر المشروع)
cd el3abd-vercel
vercel

# للـ production
vercel --prod
```

### 4. إعدادات متغيرات البيئة (Environment Variables)
لو عايز تحط API key على السيرفر:
1. في Vercel Dashboard → Project Settings → Environment Variables
2. ضيف:
   - Name: `GEMINI_API_KEY`
   - Value: مفتاحك
3. Redeploy

## 📁 هيكل الملفات المفصل

### `api/index.py`
ده الملف الرئيسي اللي فيه:
- FastAPI app
- Gemini API integration
- Data processing (pandas)
- Chart generation (plotly)
- AI command parser
- HTML template (الـ UI كامل)
- API endpoints: `/`, `/upload`, `/chat`, `/export`

### `vercel.json`
إعدادات Vercel:
- Python build
- Route mapping

### `requirements.txt`
المكتبات:
- fastapi + uvicorn (web framework)
- pandas + numpy (data processing)
- plotly + kaleido (charts)
- requests (Gemini API)
- openpyxl + xlrd (Excel files)

## 🔧 ملاحظات مهمة

### Serverless Limitations:
- **Memory**: 1024 MB (كافي للبيانات الصغيرة والمتوسطة)
- **Timeout**: 10 seconds (Hobby) / 60 seconds (Pro)
- **Cold Start**: أول request ممكن ياخد 2-3 ثواني

### للبيانات الكبيرة (أكتر من 10,000 صف):
- استخدم **Railway** ($5/شهر) بدون limitations
- أو **Fly.io** (مجاني)
- أو ضيف **Redis** للـ sessions

### API Key:
- المفتاح بيتحفظ في `localStorage` (متصفح المستخدم)
- مش على السيرفر (أمان أكتر)
- المستخدم يدخله مرة واحدة بس

## 🌐 الرابط بعد النشر
```
https://el3abd-ai.vercel.app
```

## 💡 مميزات النسخة دي
✅ أسرع من Streamlit 10x  
✅ مجاني على Vercel  
✅ UI احترافية RTL بالكامل  
✅ AI chat شغال من أي تبويب  
✅ أوامر AI تعدل البيانات فعلياً  
✅ رسم بياني من المحادثة  
✅ سجل تعديلات ظاهر  
✅ تصدير CSV  
✅ Responsive (موبايل + تابلت + ديسكتوب)  

## 🆘 لو حصل مشكلة

### "Module not found"
تأكد إن `requirements.txt` فيه كل المكتبات

### "Timeout"
البيانات كبيرة → استخدم Railway أو Fly.io

### "Cold start"
طبيعي في Vercel Hobby → اول request بطيء، الباقي سريع

## 📞 دعم
لو محتاج مساعدة، افتح issue على GitHub repo.
