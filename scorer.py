import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def clean_text(text):
    if not text:
        return ""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text

def score_qcm(student_answer, correct_answer, points):
    if str(student_answer).strip() == str(correct_answer).strip():
        return points, 1.0, "إجابة صحيحة"
    return 0.0, 0.0, "إجابة خاطئة"

def score_short_answer(student_answer, model_answer, points):
    s1 = clean_text(student_answer)
    s2 = clean_text(model_answer)

    if not s1:
        return 0.0, 0.0, "لم يتم إدخال إجابة"

    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([s1, s2])
    sim = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]

    if sim >= 0.80:
        score = points
        feedback = "إجابة ممتازة"
    elif sim >= 0.60:
        score = points * 0.7
        feedback = "إجابة جيدة جزئيًا"
    elif sim >= 0.40:
        score = points * 0.4
        feedback = "إجابة ضعيفة"
    else:
        score = 0.0
        feedback = "إجابة غير كافية"

    return round(score, 2), round(float(sim), 2), feedback