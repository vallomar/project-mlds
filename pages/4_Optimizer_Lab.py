import streamlit as st
import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from src.train_nn_numpy import train_nn
from src.database import get_connection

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

# 3. Interactive Training Simulation
st.divider()
st.subheader("محاكاة تدريب تفاعلية")
col1, col2 = st.columns(2)
opt_choice = col1.selectbox("اختر الخوارزمية", ["Adam", "SGD", "Momentum", "RMSProp"])
lr = col2.slider("معدل التعلم (Learning Rate)", 0.0001, 0.1, 0.001, format="%.4f")
epochs = st.slider("عدد الدورات (Epochs)", 10, 200, 50)

if st.button("بدء التدريب"):
    with st.spinner(f"جاري تدريب النموذج باستخدام {opt_choice}..."):
        try:
            # Call actual train_nn from train_nn_numpy
            nn, history = train_nn(optimizer_name=opt_choice, epochs=epochs, batch_size=64, lr=lr)
            
            # Extract final metrics
            final_train_loss = float(history['loss'][-1])
            final_val_loss = float(history['val_loss'][-1])
            final_train_acc = float(history['acc'][-1])
            final_val_acc = float(history['val_acc'][-1])
            
            # Save to database
            conn = get_connection()
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO experiments (optimizer_name, learning_rate, batch_size, epochs, final_train_loss, final_val_loss, final_train_acc, final_val_acc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (opt_choice, lr, 64, epochs, final_train_loss, final_val_loss, final_train_acc, final_val_acc))
            conn.commit()
            conn.close()
            
            st.success(f"🎉 اكتمل التدريب بنجاح! تم تسجيل النتائج في قاعدة البيانات.")
            
            # Display final metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("خسارة التدريب", f"{final_train_loss:.4f}")
            m2.metric("خسارة التحقق", f"{final_val_loss:.4f}")
            m3.metric("دقة التدريب", f"{final_train_acc:.2%}")
            m4.metric("دقة التحقق", f"{final_val_acc:.2%}")
            
            # Plot curves
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
            
            ax1.plot(history['loss'], label='Train Loss', color='#1f77b4', linewidth=2)
            ax1.plot(history['val_loss'], label='Val Loss', color='#ff7f0e', linewidth=2)
            ax1.set_title('Training & Validation Loss', fontsize=12)
            ax1.set_xlabel('Epoch', fontsize=10)
            ax1.set_ylabel('Loss', fontsize=10)
            ax1.grid(True, linestyle='--', alpha=0.6)
            ax1.legend()
            
            ax2.plot(history['acc'], label='Train Acc', color='#2ca02c', linewidth=2)
            ax2.plot(history['val_acc'], label='Val Acc', color='#d62728', linewidth=2)
            ax2.set_title('Training & Validation Accuracy', fontsize=12)
            ax2.set_xlabel('Epoch', fontsize=10)
            ax2.set_ylabel('Accuracy', fontsize=10)
            ax2.grid(True, linestyle='--', alpha=0.6)
            ax2.legend()
            
            plt.tight_layout()
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f"حدث خطأ أثناء التدريب: {e}")

# 4. History of Experiments
st.divider()
st.subheader("📊 سجل التجارب والتحسينات السابقة")
try:
    conn = get_connection()
    query = """
    SELECT id, optimizer_name, learning_rate, batch_size, epochs, final_train_loss, final_val_loss, final_train_acc, final_val_acc, created_at
    FROM experiments
    ORDER BY id DESC
    """
    df_exp = pd.read_sql_query(query, conn)
    conn.close()
    
    if not df_exp.empty:
        # Format columns for display
        df_exp.columns = ["ID", "Optimizer", "Learning Rate", "Batch Size", "Epochs", "Train Loss", "Val Loss", "Train Acc", "Val Acc", "Created At"]
        st.dataframe(df_exp, use_container_width=True)
    else:
        st.info("لا توجد تجارب مسجلة في قاعدة البيانات بعد. ابدأ تدريب نموذج لتسجيل تجربتك الأولى!")
except Exception as e:
    st.error(f"خطأ أثناء استعلام قاعدة البيانات: {e}")
