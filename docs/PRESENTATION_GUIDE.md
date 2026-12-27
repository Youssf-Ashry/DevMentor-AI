# DevMentor AI — دليل المناقشة

## قبل المناقشة

شغّل `cloud/Mistral_Serve.ipynb` على Kaggle GPU مع الـ Adapter الخاص بالمشروع، ما تشغّلش آخر خلية (Stop)، وخد رابط الـ HTTPS. شغّل `Start-DevMentor-Cloud.bat` واكتب الرابط ونفس الـ Access Key. افتح `http://127.0.0.1:8502` وجرب الموديلين. ماتعرضش أي Access Key أو ngrok token. لو الإنترنت أو الـ GPU مش متاحين، النسخة القديمة `Start-DevMentor.bat` تشتغل Offline باستخدام Qwen.

## ترتيب عرض المشروع (حوالي 8–10 دقايق)

1. **الفكرة:** «عملت AI Personal Tutor متخصص في Software Engineering. بدل ما أعتمد على المعلومات الموجودة في الموديل بس، خليته يرجع لمصادر محددة ويعرض الإجابة والمصدر ورقم الصفحة».
2. **التجربة:** افتح التطبيق، اختار Fine-tuned Model + RAG، واسأل `What is the difference between Agile and Waterfall?` وافتح المصدر. بعدها اسأل `What percentage of eligible users initially receive CedarGate's Lantern feature flag?` (الإجابة 5 percent). بدّل لـ Base Model + RAG واسأل نفس السؤال، وارجع للـ Fine-tuned مرة تانية. الاتنين جاوبوا صح في التجربة الفعلية.
3. **الـ RAG:** افتح `data/pdfs/` وبعدين `backend/retrieval.py`. وضّح استخراج النص بـ pypdf، تقسيمه لـ Chunks بحجم 900 حرف وOverlap 120، تحويلهم لـ Embeddings باستخدام MiniLM، وتخزينهم في FAISS IndexFlatIP باستخدام Normalized Vectors. وقت السؤال بنحوّل السؤال لـ Embedding ونرجّع أعلى 4 مقاطع (الإعداد الافتراضي). الـ Similarity مش Confidence في صحة الإجابة.
4. **التدريب:** افتح `cloud/Mistral_Train_and_Evaluate.ipynb` من غير إعادة تنفيذ. اعرض تجهيز الـ Dataset، `FastLanguageModel.from_pretrained`، `get_peft_model`، `SFTTrainer`، تدريب الـ Assistant Response وحفظ الـ Adapter. استخدمنا Mistral 7B Instruct v0.2 في 4-bit، LoRA rank 16 وalpha 16؛ 208 تدريب (160 Technical QA و48 مثال أصلي)، و44 Validation اتجهزوا منفصلين لكن ما حسبناش Validation Loss. التدريب كان Epoch واحدة و52 خطوة؛ اتدرب حوالي 0.576% من الـ Parameters فقط. متوسط Training Loss = 0.12475.
5. **الـ Prompt والـ Parser:** افتح `cloud/protocol.py` واعرض `SYSTEM` و`USER` و`TutorAnswer`. بنطلب JSON فيه `topic`, `answer`, `source_ids`. الـ PydanticOutputParser يتحقق من الشكل، وبعدين `backend/core.py` يربط أرقام المصادر بالمقاطع والصفحات الفعلية ويرفض المراجع غير الصالحة. ده مش ضمان للصحة العلمية.
6. **الـ Chain والـ Serving:** افتح `cloud/generator.py` (Prompt → Remote generation → Parser)، وبعدها خلية الـ Serving في `cloud/Mistral_Serve.ipynb`. الـ Base بيستخدم `model.disable_adapter()` والـ Fine-tuned بيستخدم نفس الموديل بالـ Adapter. الاتنين بنفس الإعدادات `max_new_tokens=192`, `do_sample=False`. مش محتاجين نحمل موديلين منفصلين. FastAPI بيستقبل الطلب عبر ngrok HTTPS بمفتاح Bearer. الـ RAG والواجهة والـ Parser على اللاب، والـ Generation على Kaggle GPU. Colab كان للتدريب والاختبار، مش لازم التدريب يتكرر وقت التشغيل.
7. **النتائج:** افتح `cloud/results/MISTRAL_COMPARISON.md`. اشرح إننا اختبرنا 10 أسئلة من CedarGate، اللي مش موجود في التدريب ولا الـ Validation. الـ Base صح بالكامل 7/10 والـ Fine-tuned 4/10. الـ JSON تحسن من 8/10 إلى 10/10، والمصادر الصحيحة فقط من 4/10 إلى 10/10. يبقى التدريب حسن الالتزام بالشكل والمصادر لكن مش كل جوانب الدقة. ما نخفيش النتيجة ولا نقول إن Overfitting مستحيل.
8. **الخاتمة:** «المشروع بيجمع Fine-tuning عشان سلوك الموديل، RAG عشان المعرفة، وOutput Parser عشان شكل الإجابة. الخطوة الجاية توسيع بيانات التدريب وتحسين الـ Reasoning وقياس Validation Loss على اختبار مستقل أكبر».

## أسئلة متوقعة في المناقشة

| السؤال | الإجابة المختصرة |
| --- | --- |
| ليه Mistral بدل Qwen؟ | Mistral 7B قريب من موديل المحاضرات وقدراته أكبر؛ Qwen 0.5B أخف وموجود كنسخة احتياطية محلية. |
| ليه RAG وFine-tuning مع بعض؟ | RAG يضيف معرفة من المراجع وقت السؤال، وFine-tuning يغيّر سلوك وطريقة إجابة الموديل. مش مطلوب Fine-tuning كل مرة نضيف PDF. |
| ليه Unsloth وQLoRA؟ | نقلل استهلاك GPU Memory بتحميل الـ Base بـ4-bit وتدريب Adapter صغير بدل كل الأوزان، بنفس أسلوب المحاضرات. |
| ليه FAISS؟ | بحث سريع عن أقرب Embeddings من قاعدة المراجع المحلية من غير خدمة Vector DB خارجية. |
| ليه Chunking وOverlap؟ | عشان نسترجع أجزاء مرتبطة بالسؤال بدل الكتاب كله، والـ Overlap يقلل فقدان السياق عند حدود المقاطع. |
| ليه MiniLM؟ | Embedding Model خفيف مناسب للبحث الدلالي على CPU. مش هو اللي بيولد الإجابة. |
| إزاي عملت مقارنة عادلة؟ | نفس Base Model ونفس الـ Context والـ Prompt والـ Parser والـ Generation Settings؛ الفرق تشغيل أو تعطيل الـ LoRA فقط. |
| ليه الـ Fine-tuned مش أحسن في كل الأسئلة؟ | التدريب كان صغير ومركّز على الـ JSON والمراجع، وبعض الإجابات كررت القواعد بدل تطبيقها. نتيجة حقيقية وليست فشل في تشغيل النظام. |
| هل أثبت إن مفيش Overfitting؟ | لا؛ عندنا تدريب وخسارة تدريب واختبار Unseen Knowledge، لكن عدد الأسئلة قليل وما حسبناش Validation Loss. نحتاج تقييم أكبر. |
| هل CedarGate حقيقي؟ | لا، حالة تعليمية خيالية بقواعد وأرقام محددة عشان نعرف إن الموديل بيرجع للمصدر الجديد. |
| ليه Cloud وngrok؟ | جهاز اللاب مش مناسب لـ 7B GPU Inference؛ بنشغل الموديل على Kaggle ونوصل الـ Local Backend بـ HTTPS مؤقت ومحمّي بمفتاح. |
| هل ngrok هو الموديل؟ | لا، مجرد Tunnel للـ API. الموديل موجود في جلسة GPU. |
| هل لازم الإنترنت؟ | النسخة الأساسية لازم Kaggle والاتصال؛ النسخة الاحتياطية Qwen تشتغل Offline بعد التجهيز. |
| هل المشروع فيه Memory؟ | فيه عرض لتاريخ المحادثة لكن كل سؤال بيتعالج مستقل. مش بنقول إننا طبقنا Conversational Memory. |
| لو الموديل رجع مصدر غلط؟ | بنفحص الـ Source IDs ونربطها بالمقاطع المسترجعة بس. لازم نقارن محتوى الإجابة بالمصدر؛ الاقتباس وحده مش دليل صحة. |
| ليه ما استخدمتش API مدفوع؟ | عشان نقدر ندرب نفس الموديل بأنفسنا ونقارن الـ Base بالـ Adapter ونستخدم GPU مجانية حسب توفرها. |

## أهم الملفات بالترتيب في VS Code

- `backend/retrieval.py` — تحميل وتقسيم وبحث.
- `cloud/Mistral_Train_and_Evaluate.ipynb` — التدريب وتقييم الموديلين.
- `cloud/protocol.py` — Prompt وJSON schema.
- `cloud/generator.py` — LangChain وربط الـ Remote API.
- `cloud/Mistral_Serve.ipynb` — GPU وLoRA switching وFastAPI/ngrok.
- `backend/core.py` — RAG orchestration والتحقق من المراجع.
- `frontend/app.py` — Streamlit واختيار الموديل.
- `cloud/results/MISTRAL_COMPARISON.md` — النتائج الفعلية.

ما تعرضش ملفات البيئة أو الـ Cache أو ملفات الـ Weights الثنائية. ركّز على مسار السؤال من المستخدم لحد الإجابة، وبعدها قارن النتائج.
