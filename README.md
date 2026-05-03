# SmartCorrect-MR 🎓

**SmartCorrect-MR** is an intelligent academic assessment platform that automates the grading of short answers using Natural Language Processing (NLP) and Machine Learning (ML). It also includes a specialized **Optimization Lab** to compare different optimization algorithms.

## 🚀 Features
- **Teacher Dashboard**: Create exams, add QCM and Short Answer questions.
- **Student Portal**: Take exams with real-time semantic grading.
- **MLDS Pipeline**: Complete data science workflow using the Mohler ASAG dataset.
- **Optimization Lab**: Comparative study of SGD, Momentum, RMSProp, and Adam using a custom Neural Network built with NumPy.
- **Results Analytics**: Visualization of student performance and model metrics.

## 📁 Project Structure
- `app.py`: Main entry point.
- `src/`: Core logic (preprocessing, features, models, optimizers).
- `pages/`: Streamlit pages for different user roles and research.
- `data/`: Raw and processed datasets.
- `models/`: Saved ML models and vectorizers.
- `reports/`: Figures, evaluation reports, and research notes.

## 🛠️ Installation
```bash
pip install -r requirements.txt
```

## 🏃 How to Run
1. **Initialize Data & Models**:
   ```bash
   python src/preprocessing.py
   python src/train_ml.py
   python src/train_nn_numpy.py
   ```
2. **Launch the App**:
   ```bash
   streamlit run app.py
   ```

## 🧪 Optimization Principles
The project implements a 2-layer Neural Network from scratch to demonstrate:
- **Forward Pass**: Linear transforms + ReLU + Softmax.
- **Loss Calculation**: Categorical Cross-Entropy.
- **Backpropagation**: Gradient computation using the chain rule.
- **Weight Updates**: Comparing 4 different optimizers to analyze convergence speed and stability.
