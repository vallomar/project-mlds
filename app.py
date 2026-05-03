import streamlit as st
import os
from src.database import init_db

# Page config
st.set_page_config(
    page_title="SmartCorrect-MR",
    page_icon="🎓",
    layout="wide"
)

# Initialize database
if not os.path.exists("smartcorrect.db"):
    init_db()

# Main Title
st.title("🎓 SmartCorrect-MR")
st.subheader("منصة ذكية للتصحيح والتقييم الأكاديمي")

st.markdown("""
### حول المشروع
SmartCorrect-MR هو مشروع متكامل يجمع بين **تعلم الآلة (MLDS)** و**التحسين الرياضي (Optimization)** لتطوير نظام تصحيح آلي للامتحانات.

#### الأهداف الأساسية:
1. **التصحيح التلقائي**: تصحيح أسئلة الاختيار من متعدد (QCM) والأسئلة القصيرة (Short Answers) باستخدام معالجة اللغات الطبيعية (NLP).
2. **مختبر التحسين**: مقارنة خوارزميات التحسين المختلفة (SGD, Adam, RMSProp) في تدريب الشبكات العصبية.
3. **لوحة النتائج**: توفير إحصائيات دقيقة لأداء الطلاب.

#### المسارات التعليمية:
*   **Project MLDS**: تطبيق Pipeline كامل لتعلم الآلة (Dataset -> EDA -> Features -> Models -> Eval).
*   **Optimization**: بناء شبكة عصبية من الصفر (NumPy) ودراسة تأثير الـ Optimizers و Hyperparameters.
""")

st.info("استخدم القائمة الجانبية للتنقل بين وظائف المنصة.")

# Metrics or Quick Stats could go here
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Dataset Samples", "2442")
with col2:
    st.metric("Supported Optimizers", "4")
with col3:
    st.metric("ML Models", "3")