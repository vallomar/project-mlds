import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os
from src.database import get_connection
from src.scorer import score_qcm, score_short_answer_tfidf
from src.train_nn_numpy import SimpleNN

# Helper to load ML resources (Disabled caching to ensure fresh load)
def load_ml_resources():
    try:
        vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
        svd = joblib.load("models/svd_model.pkl")
        logistic_model = joblib.load("models/logisticregression_model.pkl")
        
        # Load NN
        nn = SimpleNN(input_dim=100, hidden_dim=64, output_dim=3)
        if os.path.exists("models/nn_weights.npz"):
            nn.load_weights("models/nn_weights.npz")
        
        return vectorizer, svd, logistic_model, nn
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None, None

st.title("✍️ حل الامتحان - تجربة الذكاء الاصطناعي")

conn = get_connection()
cur = conn.cursor()

# 1. Select Exam
cur.execute("SELECT id, title FROM exams")
exams = cur.fetchall()

if not exams:
    st.warning("لا توجد امتحانات متاحة حالياً.")
    st.stop()

exam_options = {f"{e[1]} (ID: {e[0]})": e[0] for e in exams}
selected_exam_label = st.selectbox("اختر الامتحان", list(exam_options.keys()))
exam_id = exam_options[selected_exam_label]

student_name = st.text_input("اسم الطالب بالكامل")

if not student_name:
    st.info("الرجاء إدخال اسمك للبدء.")
    st.stop()

# 2. Load Questions
cur.execute("SELECT id, question_text, question_type, correct_answer, points FROM questions WHERE exam_id = ?", (exam_id,))
questions = cur.fetchall()

# 3. Choose Scoring Method
st.sidebar.header("إعدادات الذكاء الاصطناعي")
grading_method = st.sidebar.selectbox(
    "طريقة التصحيح الذكي", 
    ["TF-IDF Baseline (Similarity)", "Supervised ML (Logistic Regression)", "Neural Network (Numpy From Scratch)"]
)

st.sidebar.info("""
**كيف تختبر "الذكاء"؟**
جرب كتابة إجابات ليست مطابقة للنموذج ولكنها تحمل نفس المعنى. 
مثال: 
النموذج: "at the main function"
جرب: "in the main method"
""")

# 4. Exam Form
student_answers = {}
with st.form("exam_submission"):
    for q in questions:
        q_id, q_text, q_type, correct_ans, q_points = q
        st.markdown(f"### {q_text}")
        
        if q_type == "QCM":
            cur.execute("SELECT option_text FROM options WHERE question_id = ?", (q_id,))
            options = [row[0] for row in cur.fetchall()]
            student_answers[q_id] = st.radio(f"اختر الإجابة - {q_id}", options, key=f"q_{q_id}")
        else:
            student_answers[q_id] = st.text_area(f"اكتب إجابتك هنا - {q_id}", key=f"q_{q_id}")
            
    submit_exam = st.form_submit_button("إرسال وتصحيح ذكي")

if submit_exam:
    vectorizer, svd, ml_model, nn = load_ml_resources()
    total_score = 0
    max_score = sum(q[4] for q in questions)
    graded_answers = []
    
    for q in questions:
        q_id, q_text, q_type, correct_ans, q_points = q
        ans = student_answers[q_id]
        
        if q_type == "QCM":
            score, sim, feedback = score_qcm(ans, correct_ans, q_points)
        else:
            if grading_method == "TF-IDF Baseline (Similarity)":
                score, sim, feedback = score_short_answer_tfidf(correct_ans, ans, q_points)
            
            elif grading_method == "Supervised ML (Logistic Regression)" and ml_model:
                text_pair = f"{correct_ans} [SEP] {ans}"
                features = vectorizer.transform([text_pair])
                prediction = ml_model.predict(features)[0]
                
                try:
                    probs = ml_model.predict_proba(features)[0]
                    sim = float(probs[prediction])
                except:
                    sim = 1.0 # Fallback if predict_proba fails
                
                labels = {0: "إجابة غير صحيحة", 1: "إجابة جيدة جزئياً", 2: "إجابة ممتازة"}
                score_mult = {0: 0.0, 1: 0.6, 2: 1.0}
                score = q_points * score_mult[prediction]
                feedback = f"{labels[prediction]} (ML Model)"
            
            elif grading_method == "Neural Network (Numpy From Scratch)" and nn:
                text_pair = f"{correct_ans} [SEP] {ans}"
                tfidf_feat = vectorizer.transform([text_pair])
                svd_feat = svd.transform(tfidf_feat)
                
                y_hat, _, _ = nn.forward(svd_feat)
                prediction = np.argmax(y_hat, axis=1)[0]
                sim = float(y_hat[0][prediction])
                
                labels = {0: "إجابة ضعيفة", 1: "إجابة متوسطة", 2: "إجابة صحيحة تماماً"}
                score_mult = {0: 0.0, 1: 0.5, 2: 1.0}
                score = q_points * score_mult[prediction]
                feedback = f"{labels[prediction]} (Neural Network)"
            else:
                score, sim, feedback = 0, 0, "فشل تحميل الموديل"
            
        total_score += score
        graded_answers.append((q_id, ans, score, sim, feedback))
        
        st.write(f"**سؤال:** {q_text}")
        st.write(f"**نتيجتك:** {score}/{q_points} | **التقييم:** {feedback}")
        st.progress(min(max(sim, 0.0), 1.0))
        st.divider()

    # Save to database
    try:
        cur.execute(
            "INSERT INTO submissions (exam_id, student_name, total_score, max_score) VALUES (?, ?, ?, ?)",
            (exam_id, student_name, total_score, max_score)
        )
        submission_id = cur.lastrowid
        
        for q_id, student_ans, score, sim, feedback in graded_answers:
            cur.execute(
                "INSERT INTO answers (submission_id, question_id, student_answer, score, similarity, feedback) VALUES (?, ?, ?, ?, ?, ?)",
                (submission_id, q_id, student_ans, score, sim, feedback)
            )
        conn.commit()
        st.success(f"النتيجة النهائية: {total_score:.2f} / {max_score:.2f}")
        st.success("🎉 تم تسجيل إجاباتك بنجاح في قاعدة البيانات!")
    except Exception as e:
        st.error(f"خطأ أثناء حفظ الإجابات في قاعدة البيانات: {e}")