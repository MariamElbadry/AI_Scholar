"""Accept clearly in-scope questions by meaning, in any language, before the Qwen gate.

BGE-M3 compares the question with short descriptions of the collection's research
areas and of everyday topics. A question is accepted only when it is closer to a
research area by at least MARGIN. Anything less clear still goes to the Qwen gate,
so this check never rejects a question by itself.
"""

import logging
import os

from scripts import retrieval

IN_SCOPE_ANCHORS = [
    "artificial intelligence research",
    "natural language processing and large language models",
    "machine translation",
    "retrieval augmented generation",
    "computer vision, object detection and image segmentation",
    "machine learning, deep learning and reinforcement learning",
    "generative AI, diffusion models and text to image generation",
    "robotics and robot learning",
    "AI in healthcare, clinical prediction and medical imaging",
    "AI in manufacturing, industry and predictive maintenance",
    "AI for literary analysis and digital humanities",
    "AI in education, intelligent tutoring and learning analytics",
    "AI in finance, credit scoring and fraud detection",
    "AI in agriculture, precision farming and crop monitoring",
    "AI for renewable energy, smart grids and electricity demand forecasting",
    "speech recognition, speech synthesis and audio classification",
    "multimodal AI and vision language models",
    "explainable, trustworthy and fair AI",
    "Arabic NLP, Arabic dialects, sentiment analysis and named entity recognition",
    "datasets, benchmarks and evaluation of AI models",
    "research papers, methods, results, limitations and research gaps",
    "أبحاث الذكاء الاصطناعي",
    "معالجة اللغات الطبيعية والنماذج اللغوية الكبيرة",
    "الترجمة الآلية",
    "الرؤية الحاسوبية وكشف الأجسام وتقسيم الصور",
    "تعلم الآلة والتعلم العميق والتعلم المعزز",
    "الذكاء الاصطناعي التوليدي ونماذج الانتشار",
    "الروبوتات وتعلم الروبوت",
    "الذكاء الاصطناعي في الطب والصور الطبية والتشخيص",
    "الذكاء الاصطناعي في الصناعة والصيانة التنبؤية",
    "الذكاء الاصطناعي في الأدب والعلوم الإنسانية الرقمية",
    "الذكاء الاصطناعي في التعليم والتقييم الآلي",
    "الذكاء الاصطناعي في المالية وكشف الاحتيال",
    "الذكاء الاصطناعي في الزراعة ومراقبة المحاصيل",
    "الذكاء الاصطناعي في الطاقة المتجددة والتنبؤ بالأحمال الكهربائية",
    "التعرف على الكلام وتوليد الصوت",
    "الذكاء الاصطناعي متعدد الوسائط",
    "الذكاء الاصطناعي القابل للتفسير والموثوق",
    "معالجة اللغة العربية واللهجات وتحليل المشاعر والتعرف على الكيانات المسماة",
    "مجموعات البيانات وتقييم النماذج",
    "الأوراق البحثية والمنهجيات والنتائج والفجوات البحثية",
]

OUT_OF_SCOPE_ANCHORS = [
    "cooking recipes and food",
    "weather forecast today",
    "football, sports and match results",
    "movies, music and celebrities",
    "travel, flights and hotel booking",
    "personal relationships and life advice",
    "religion and prayer",
    "shopping and product prices",
    "jokes and casual chat",
    "politics and current news",
    "health symptoms and medical advice for me",
    "homework math arithmetic",
    "وصفات الطبخ والأكل",
    "حالة الطقس",
    "كرة القدم والرياضة",
    "الأفلام والأغاني والمشاهير",
    "السفر وحجز الفنادق",
    "العلاقات الشخصية ونصائح الحياة",
    "الدين والصلاة",
    "التسوق والأسعار",
    "النكت والدردشة",
    "السياسة والأخبار",
    "أعراض مرضية ونصيحة طبية شخصية",
    "حساب وواجبات مدرسية",
]

_anchors = {}


def enabled():
    return os.getenv("AI_SCHOLAR_SEMANTIC_SCOPE", "").strip().lower() in {"1", "true", "yes"}


def margin():
    return float(os.getenv("AI_SCHOLAR_SCOPE_MARGIN", "0.05"))


def scope_margin(question):
    """Best research-area similarity minus best everyday-topic similarity."""
    with retrieval.LOCK:
        model = retrieval.bge_model()
        if model not in _anchors:
            _anchors.clear()
            _anchors[model] = (
                model.encode(IN_SCOPE_ANCHORS, normalize_embeddings=True),
                model.encode(OUT_OF_SCOPE_ANCHORS, normalize_embeddings=True),
            )
        inside, outside = _anchors[model]
        query = model.encode([question], normalize_embeddings=True)[0]
    return float((inside @ query).max() - (outside @ query).max())


def clearly_in_scope(question):
    if not enabled():
        return False
    try:
        return scope_margin(question) >= margin()
    except Exception:
        logging.exception("Semantic scope check unavailable")
        return False
