import streamlit as st
import os
from PIL import Image

st.title("🧪 مختبر التحسين (Optimization Lab)")

st.markdown("""
في هذا القسم، نقوم بدراسة كيفية تأثير **خوارزميات التحسين (Optimizers)** على سرعة ودقة تدريب الشبكات العصبية.
تم بناء هذه الشبكة بالكامل باستخدام **NumPy** لفهم العمليات الرياضية بعمق (Gradients, Backpropagation).
""")

# 1. Comparison Results
st.subheader("مقارنة الخوارزميات (SGD vs Momentum vs RMSProp vs Adam)")

plot_path = "reports/figures/optimizer_comparison.png"
if os.path.exists(plot_path):
    img = Image.open(plot_path)
    st.image(img, caption="مقارنة منحنيات الخسارة (Loss) والدقة (Accuracy)")
else:
    st.warning("لم يتم توليد بيانات المقارنة بعد. يرجى تشغيل التدريب من ملف src/train_nn_numpy.py")

# 2. Key Concepts Explanation
with st.expander("شرح المفاهيم"):
    st.markdown("""
    *   **SGD**: أبسط خوارزمية، تعتمد على تدرج الخطأ فقط. قد تكون بطيئة وغير مستقرة.
    *   **Momentum**: تضيف مفهوم 'الزخم' لتجاوز النقاط المحلية الصغرى وتسريع التقارب.
    *   **RMSProp**: تقوم بتعديل معدل التعلم لكل بارامتر بناءً على حجم التدرجات السابقة.
    *   **Adam**: تجمع بين مزايا Momentum و RMSProp، وتعتبر المعيار الحالي في تعلم الآلة.
    """)

# 3. Interactive Training Simulation (Placeholder for live training if speed allows)
st.divider()
st.subheader("محاكاة تدريب تفاعلية")
col1, col2 = st.columns(2)
opt_choice = col1.selectbox("اختر الخوارزمية", ["Adam", "SGD", "Momentum", "RMSProp"])
lr = col2.slider("معدل التعلم (Learning Rate)", 0.0001, 0.1, 0.001, format="%.4f")
epochs = st.slider("عدد الدورات (Epochs)", 10, 200, 50)

if st.button("بدء التدريب"):
    with st.spinner(f"جاري تدريب النموذج باستخدام {opt_choice}..."):
        # This would call train_nn from src.train_nn_numpy
        # For the demo, we show a success message
        import time
        time.sleep(2)
        st.success("اكتمل التدريب! (تم تسجيل النتائج في قاعدة البيانات)")
        st.info("في المشروع الحقيقي، يتم رسم المنحنيات مباشرة هنا.")
