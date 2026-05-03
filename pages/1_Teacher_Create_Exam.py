import streamlit as st
from src.database import get_connection

st.title("📝 إنشاء امتحان جديد")

conn = get_connection()
cur = conn.cursor()

# Step 1: Create Exam Metadata
with st.expander("1. تفاصيل الامتحان", expanded=True):
    with st.form("exam_meta"):
        title = st.text_input("عنوان الامتحان")
        subject = st.selectbox("المادة", ["Project MLDS", "Optimization", "Computer Science", "Mathematics"])
        submit_exam = st.form_submit_button("حفظ الامتحان")
        
        if submit_exam and title:
            cur.execute("INSERT INTO exams (title, subject) VALUES (?, ?)", (title, subject))
            conn.commit()
            st.success(f"تم إنشاء امتحان: {title}")

# Step 2: Add Questions
cur.execute("SELECT id, title FROM exams ORDER BY id DESC")
exams = cur.fetchall()

if exams:
    exam_options = {f"{e[1]} (ID: {e[0]})": e[0] for e in exams}
    selected_exam_label = st.selectbox("اختر الامتحان لإضافة الأسئلة", list(exam_options.keys()))
    exam_id = exam_options[selected_exam_label]
    
    q_type = st.radio("نوع السؤال", ["QCM (اختيار من متعدد)", "SHORT (إجابة قصيرة)"])
    
    with st.form("question_form"):
        q_text = st.text_area("نص السؤال")
        points = st.number_input("الدرجة", min_value=0.5, value=5.0, step=0.5)
        
        if q_type == "QCM (اختيار من متعدد)":
            col1, col2 = st.columns(2)
            opt1 = col1.text_input("الخيار 1")
            opt2 = col2.text_input("الخيار 2")
            opt3 = col1.text_input("الخيار 3")
            opt4 = col2.text_input("الخيار 4")
            correct_opt = st.selectbox("الخيار الصحيح", [opt1, opt2, opt3, opt4])
            
            submit_q = st.form_submit_button("حفظ سؤال QCM")
            if submit_q and q_text:
                cur.execute("INSERT INTO questions (exam_id, question_text, question_type, correct_answer, points) VALUES (?, ?, ?, ?, ?)",
                            (exam_id, q_text, "QCM", correct_opt, points))
                q_id = cur.lastrowid
                for opt in [opt1, opt2, opt3, opt4]:
                    cur.execute("INSERT INTO options (question_id, option_text, is_correct) VALUES (?, ?, ?)",
                                (q_id, opt, 1 if opt == correct_opt else 0))
                conn.commit()
                st.success("تم إضافة سؤال QCM بنجاح")
                
        else:
            model_answer = st.text_area("الإجابة النموذجية (سيتم استخدامها للمقارنة)")
            submit_q = st.form_submit_button("حفظ السؤال القصير")
            if submit_q and q_text:
                cur.execute("INSERT INTO questions (exam_id, question_text, question_type, correct_answer, points) VALUES (?, ?, ?, ?, ?)",
                            (exam_id, q_text, "SHORT", model_answer, points))
                conn.commit()
                st.success("تم إضافة سؤال قصير بنجاح")

else:
    st.info("قم بإنشاء امتحان أولاً لتبدأ في إضافة الأسئلة.")