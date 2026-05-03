import streamlit as st
import pandas as pd
from src.database import get_connection

st.title("📊 لوحة النتائج والإحصائيات")

conn = get_connection()

# 1. Overall Stats
cur = conn.cursor()
cur.execute("SELECT COUNT(*) FROM submissions")
total_subs = cur.fetchone()[0]

cur.execute("SELECT AVG(total_score) FROM submissions")
avg_score = cur.fetchone()[0] or 0

col1, col2, col3 = st.columns(3)
col1.metric("إجمالي الطلاب", total_subs)
col2.metric("متوسط الدرجات", f"{avg_score:.2f}")

# 2. Detailed Results Table
st.subheader("تفاصيل النتائج")
query = """
SELECT s.id, s.student_name, e.title AS exam_title, s.total_score, s.max_score, s.created_at
FROM submissions s
JOIN exams e ON s.exam_id = e.id
ORDER BY s.id DESC
"""
df = pd.read_sql_query(query, conn)

if not df.empty:
    st.dataframe(df, use_container_width=True)
    
    st.subheader("توزيع الدرجات")
    st.bar_chart(df.set_index("student_name")["total_score"])
else:
    st.info("لا توجد نتائج مسجلة بعد.")

# 3. Individual Student Analysis
if not df.empty:
    st.divider()
    st.subheader("تحليل إجابات طالب")
    selected_sub = st.selectbox("اختر رقم المحاولة", df["id"].tolist())
    
    sub_query = """
    SELECT q.question_text, a.student_answer, q.correct_answer, a.score, a.similarity, a.feedback
    FROM answers a
    JOIN questions q ON a.question_id = q.id
    WHERE a.submission_id = ?
    """
    sub_df = pd.read_sql_query(sub_query, conn, params=(selected_sub,))
    st.table(sub_df)