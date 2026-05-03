import streamlit as st
import os
from PIL import Image

st.title("📈 تقييم النماذج (Model Evaluation)")

st.markdown("""
هنا نعرض نتائج أداء نماذج تعلم الآلة المختلفة التي تم تدريبها على مجموعة بيانات **Mohler**.
المهمة هي تصنيف الإجابات إلى: (صحيحة، صحيحة جزئياً، خاطئة).
""")

# 1. Classification Metrics
st.subheader("1. مصفوفة الارتباك (Confusion Matrix)")
model_choice = st.selectbox("اختر النموذج للعرض", ["LogisticRegression", "LinearSVC", "RandomForest"])

cm_path = f"reports/figures/cm_{model_choice.lower()}.png"
if os.path.exists(cm_path):
    st.image(Image.open(cm_path), caption=f"Confusion Matrix for {model_choice}")
else:
    st.info("الرسم البياني غير متوفر حالياً.")

# 2. Comparative Table
st.subheader("2. مقارنة الأداء العام")
eval_report_path = "reports/ml_models_report.txt"
if os.path.exists(eval_report_path):
    with open(eval_report_path, "r") as f:
        st.text(f.read())
else:
    st.warning("لم يتم العثور على تقرير التقييم.")

# 3. Discussion
with st.expander("تحليل النتائج"):
    st.markdown("""
    *   **Baseline**: يعتمد على التشابه السطحي (TF-IDF). لا يفهم المعنى ولكنه سريع.
    *   **ML Models**: تتحسن النتائج عند استخدام نماذج التصنيف، حيث تتعلم أنماطاً أكثر تعقيداً من الكلمات المفتاحية.
    *   **القيود**: النماذج الحالية لا تزال تعتمد على Bag-of-words. للوصول لدقة أعلى، نحتاج لاستخدام Embeddings (مثل BERT).
    """)
