# 🎓 SmartCorrect-MR: Comprehensive Project Report

## 1. Executive Summary
**SmartCorrect-MR** is an advanced academic assessment platform designed to automate the grading of university-level exams. It specifically addresses the challenges of correcting **short-answer questions** using semantic understanding rather than simple keyword matching. 

The project is structured to satisfy two major academic requirements:
1.  **Project MLDS**: A complete Machine Learning and Data Science pipeline.
2.  **Optimization Course**: A deep dive into optimization algorithms using a custom-built Neural Network.

---

## 2. Project Architecture & Structure
The project follows a modular architecture to separate data, logic, and presentation.

```
SmartCorrect-MR/
├── app.py                      # Main landing page
├── run_pipeline.py             # Automation script for training
├── src/                        # Core Logic
│   ├── preprocessing.py        # Data cleaning & labeling
│   ├── features.py             # TF-IDF & SVD extraction
│   ├── train_ml.py             # Supervised learning scripts
│   ├── train_nn_numpy.py       # Custom NN implementation
│   ├── optimizers.py           # Gradient Descent variants
│   └── database.py             # SQLite management
├── pages/                      # Web Interface (Streamlit)
│   ├── 1_Teacher_Create_Exam.py
│   ├── 2_Student_Take_Exam.py
│   ├── 3_Results_Dashboard.py
│   ├── 4_Optimizer_Lab.py
│   └── 5_Model_Evaluation.py
├── data/                       # Dataset storage
├── models/                     # Trained brain (Weights/Classifiers)
└── reports/                    # Analytics & Figures
```

---

## 3. The Dataset: Mohler ASAG
We utilized the **Mohler Short Answer Grading Dataset**, a recognized academic benchmark.
- **Content**: ~2,442 pairs of (Model Answer, Student Answer) for Computer Science questions.
- **Labeling**: Answers are categorized into three classes:
    - `0`: Wrong
    - `1`: Partially Correct
    - `2`: Correct
- **Transformation**: Scores (0-5) are normalized to these labels to enable **Supervised Classification**.

---

## 4. Machine Learning Pipeline (MLDS)
The "Smart" part of the project relies on teaching the computer to "understand" meaning:

### A. Preprocessing
Texts are converted to lowercase, stripped of punctuation, and normalized to ensure "Exam" and "exam" are treated as the same word.

### B. Feature Extraction (TF-IDF)
**TF-IDF** (Term Frequency-Inverse Document Frequency) converts text into a mathematical matrix. It assigns higher weights to "important" words and lower weights to common filler words (like "is", "the", "a").

### C. Supervised Models
We trained three distinct algorithms:
1.  **Logistic Regression**: A fast, probabilistic baseline.
2.  **Linear SVC**: Effective for high-dimensional text data.
3.  **Random Forest**: An ensemble of decision trees for robust prediction.

---

## 5. Optimization Lab (NumPy Neural Network)
To demonstrate deep understanding of optimization, we built a **Multi-Layer Perceptron (MLP)** from scratch using only **NumPy**.

### A. Mathematical Operations
- **Forward Pass**: Linear transforms ($Z = XW + b$) followed by **ReLU** activation and **Softmax** output.
- **Loss Function**: **Categorical Cross-Entropy**, which measures the distance between the predicted probability and the true label.
- **Backpropagation**: Calculating gradients using the Chain Rule of calculus.

### B. Gradient Descent (DG) & Optimizers
The core of the Optimization subject is how we update weights to minimize loss. We implemented:
1.  **SGD (Stochastic Gradient Descent)**: Moves in the direction of the steepest descent.
2.  **Momentum**: Uses a "velocity" term to speed up convergence and avoid local minima.
3.  **RMSProp**: Adjusts learning rates per parameter based on the magnitude of recent gradients.
4.  **Adam (Adaptive Moment Estimation)**: Combines Momentum and RMSProp. It is the gold standard for speed and stability.

---

## 6. How the System Grades Students
When a student submits an answer, they can choose the "Intelligence Level":

1.  **TF-IDF Baseline**: Uses Cosine Similarity to check how many "important" words overlap.
2.  **Supervised ML**: Uses the Logistic Regression model to classify the answer based on patterns learned from the 2,442 historical samples.
3.  **Neural Network**: Uses the NumPy-trained weights to perform a deep-learning classification.

---

## 7. Educational Value
- **Integration**: The project shows how mathematical optimization (Gradients) directly powers modern AI (Grading).
- **Visualization**: Through the **Optimizer Lab**, users can see real-time plots of how different algorithms converge, making abstract concepts like "Batch Size" and "Learning Rate" visible.
- **Real-World Utility**: It moves beyond simple "if-else" logic to handle the nuances of human language in an academic setting.

---
**Author**: SmartCorrect-MR Team
**Subject**: Project MLDS & Optimization 2026
