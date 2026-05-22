# 🎓 SmartCorrect-MR: Intelligent Academic Assessment Platform

**Author:** Omar Med Vall  
**Student ID:** C22452  
**Specialization:** AI / MLDS (Artificial Intelligence / Machine Learning & Data Science)  
**Academic Level:** Master 1 (M1)  
**Coursework:** Project MLDS & Optimization Lab  

---

## 🌟 Executive Summary

**SmartCorrect-MR** is an advanced, end-to-end academic assessment platform designed to automate the grading of short answers using modern Natural Language Processing (NLP), supervised Machine Learning (ML), and a custom-built Neural Network. 

Additionally, the project includes an interactive **Optimization Lab** that benchmarks and compares four key optimization algorithms (**SGD, Momentum, RMSProp, and Adam**) using a two-layer neural network implemented **completely from scratch in NumPy**. This setup allows students and teachers to analyze loss convergence, learning dynamics, and weight updates transparently without relying on heavy deep learning libraries like PyTorch or TensorFlow.

---

## 🛠️ Key Architectural Pillars

### 1. MLDS Pipeline (Supervised Short Answer Grading)
* **Dataset:** Utilizes the raw **Mohler ASAG (Automatic Short Answer Grading)** dataset, consisting of 2,442 student answers graded on a scale of 0 to 5 by academic instructors.
* **Labeling Strategy:** Normalized scores are categorized into three logical classification targets:
  * `0`: **Incorrect / Weak Answer** (Score < 40%)
  * `1`: **Partially Correct Answer** (40% ≤ Score < 75%)
  * `2`: **Correct / Excellent Answer** (Score ≥ 75%)
* **Feature Engineering:** Combines model answers and student answers with a special `[SEP]` delimiter, performs TF-IDF vectorization (unigrams and bigrams), and optionally applies **Truncated SVD** (Dimensionality Reduction) to project text semantics into a 100-dimensional space.
* **Supervised Models:** Trains and evaluates three separate classification paradigms:
  1. **Logistic Regression** (baseline parametric model).
  2. **Linear Support Vector Classifier (LinearSVC)** (effective in high-dimensional text space).
  3. **Random Forest Classifier** (non-linear ensemble).

### 2. NumPy Neural Network (Optimization Lab)
* A custom **2-Layer Feedforward Neural Network** implemented from scratch using NumPy (`SimpleNN`).
* **Layers:**
  * **Input Layer:** Features from SVD ($100$ dimensions).
  * **Hidden Layer:** $64$ neurons with **ReLU** activation.
  * **Output Layer:** $3$ classes (representing Correct, Partially Correct, and Incorrect classes) with a **Softmax** activation function.
* **Mathematical Operations Implemented:**
  * **Forward Pass**: Multiplications, ReLU gating, and numerically stable Softmax exponentiation.
  * **Loss Function**: Categorical Cross-Entropy Loss.
  * **Backpropagation**: Explicit calculation of local gradients using the mathematical Chain Rule.
  * **Optimizer Updates**: Modifies weight and bias parameters using four distinct optimizers.

---

## 📐 Mathematical Framework of the Custom Optimizers

To demonstrate deep understanding of optimization dynamics, the four optimizers are implemented using their fundamental mathematical formulations:

### 1. Stochastic Gradient Descent (SGD)
Updates parameters in the negative direction of the gradient scaled by a constant learning rate $\alpha$:
$$\theta_{t+1} = \theta_t - \alpha \cdot g_t$$
*Where $g_t$ is the gradient of the loss at time step $t$, and $\theta$ represents weights or biases.*

### 2. SGD with Momentum
Accelerates gradients in the right direction and dampens oscillations by incorporating an exponential moving average of past gradients (momentum parameter $\beta$, typically $0.9$):
$$v_t = \beta \cdot v_{t-1} + (1 - \beta) \cdot g_t$$
$$\theta_{t+1} = \theta_t - \alpha \cdot v_t$$

### 3. RMSProp (Root Mean Squared Propagation)
Adapts the learning rate for each parameter individually by dividing the update by the running average of the magnitude of recent gradients (typical decay rate $\beta = 0.9$):
$$s_t = \beta \cdot s_{t-1} + (1 - \beta) \cdot g_t^2$$
$$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{s_t} + \epsilon} \cdot g_t$$
*Where $\epsilon = 10^{-8}$ prevents division by zero.*

### 4. Adam (Adaptive Moment Estimation)
Combines the heuristics of Momentum (first moment vector $m_t$) and RMSProp (second raw moment vector $v_t$), including bias correction to account for initialization bias at early training steps:
$$m_t = \beta_1 \cdot m_{t-1} + (1 - \beta_1) \cdot g_t$$
$$v_t = \beta_2 \cdot v_{t-1} + (1 - \beta_2) \cdot g_t^2$$
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
$$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \cdot \hat{m}_t$$
*With standard default hyper-parameters: $\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$.*

---

## 📁 Project Structure

```
smartcorrect_mr/
│
├── app.py                     # Main Streamlit web application entry point
├── seed_demo.py               # Pre-seeds a default exam and mock questions into SQLite
├── requirements.txt           # File listing Python third-party package dependencies
├── smartcorrect.db            # SQLite database tracking exams, answers, and optimization history
│
├── src/                       # Backend algorithms & core modules
│   ├── __init__.py            # Python package initializer
│   ├── database.py            # SQLite schema initialization and database connector
│   ├── preprocessing.py       # Downloads Mohler dataset, cleans corpus, and assigns class labels
│   ├── features.py            # Delivers TF-IDF tokenization and SVD dimensionality reduction
│   ├── scorer.py              # Houses custom TF-IDF semantic scoring metric logic
│   ├── train_ml.py            # Fits and saves Logistic Regression, SVM, and Random Forest models
│   ├── train_nn_numpy.py      # Implements custom 2-Layer Neural Network forward/backward routines
│   └── optimizers.py          # Object-Oriented implementations of SGD, Momentum, RMSProp, and Adam
│
├── pages/                     # Streamlit Frontend dashboards
│   ├── 1_Teacher_Create_Exam.py # Teacher module to create new exams, QCM, and Short Answer questions
│   ├── 2_Student_Take_Exam.py   # Student module for testing smart grading with real-time feedback
│   ├── 3_Results_Dashboard.py   # Analytics displaying student scores, averages, and detailed audits
│   ├── 4_Optimizer_Lab.py       # Interactive lab to run neural network experiments & plot cost curves
│   └── 5_Model_Evaluation.py    # Inspects ML models' Confusion Matrices and classification summaries
│
├── data/                      # Dataset repository
│   ├── raw/                   # Houses the downloaded raw Mohler ASAG CSV file
│   └── processed/             # Houses the processed, cleaned, and labeled answers dataset
│
├── models/                    # Saved weights, vectorizers, and serialized machine learning models
│   ├── tfidf_vectorizer.pkl   # Serialized TF-IDF vectorizer configuration
│   ├── svd_model.pkl          # Serialized Truncated SVD dimensionality reducer
│   ├── nn_weights.npz         # Saved parameters (W1, b1, W2, b2) of the custom NumPy Neural Network
│   └── logisticregression_model.pkl # Trained Scikit-Learn Logistic Regression model
│
└── reports/                   # Performance outputs
    ├── ml_models_report.txt   # Classification accuracy and F1-scores comparisons
    └── figures/               # Rendered confusion matrices and optimization learning curves
```

---

## 🚀 Step-by-Step Execution Guide (For Teachers)

To verify the functionalities of the platform, please follow these terminal steps in order:

### 1. Environment Setup & Dependency Installation
Create a clean python virtual environment and install the required dependencies:
```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 2. Run Data Pipeline & Preprocessing
This script downloads the **Mohler ASAG** dataset automatically from official sources, cleans non-alphanumeric punctuation, applies lowercase mapping, and splits the numerical scores into labels (0, 1, or 2):
```bash
python src/preprocessing.py
```
*(After execution, you will see `data/processed/answers_dataset.csv` successfully generated along with class frequencies).*

### 3. Feature Extraction & Traditional ML Training
Extract TF-IDF text representations and train the Logistic Regression, Support Vector Classifier, and Random Forest models:
```bash
python src/train_ml.py
```
*(This generates `.pkl` models inside `models/` and exports individual Confusion Matrix figures to `reports/figures/`).*

### 4. Benchmark Custom Optimizers on the NumPy Neural Network
Compare the custom implementation of the SGD, Momentum, RMSProp, and Adam optimizers by training them on SVD features derived from the student answers:
```bash
python src/train_nn_numpy.py
```
*(This script logs validation accuracies across 50 epochs and plots loss curves to `reports/figures/optimizer_comparison.png`).*

### 5. Seed Demo Data & Launch Streamlit
Pre-seed the SQLite database with a sample "Midterm Exam" containing QCM and Short Answer questions, then launch the interactive platform:
```bash
# Seed initial demo exams
python seed_demo.py

# Launch the Streamlit dashboard
streamlit run app.py
```

---

## 🧪 Interactive Platform Features

Once the Streamlit application opens in your browser, the teacher can navigate through these key dashboards:

1. **📝 Create Exam Dashboard (`1_Teacher_Create_Exam.py`)**: 
   Teachers can create a new exam title and add custom multiple-choice questions (QCMs) or short-answer questions (specifying model answers and points).
2. **✍️ Take Exam & Smart Grading (`2_Student_Take_Exam.py`)**: 
   Allows students to type their name and answer exam questions. The sidebar offers three distinct **smart grading engines**:
   * *TF-IDF Similarity*: Computes the cosine similarity between the student's text and the model's text.
   * *Supervised ML (Logistic Regression)*: Predicts whether the answer is incorrect, partially correct, or correct.
   * *Custom NumPy Neural Network*: Predicts correctness using the saved custom parameters, showing real-time feedback and calculated scores.
3. **📊 Results & Analytics (`3_Results_Dashboard.py`)**: 
   Displays overall test participation metrics, average scores, student distribution charts, and granular audits of each student's response alongside correct answers.
4. **🧪 Optimization Lab Simulator (`4_Optimizer_Lab.py`)**: 
   Allows teachers to dynamically select an Optimizer (SGD, Momentum, RMSProp, Adam), fine-tune the learning rate, change epoch depth, and train the custom NumPy Neural Network live. Loss curves, validation accuracy matrices, and historical experiment runs are saved instantly to SQLite for classroom review.
5. **📈 Model Evaluation Metrics (`5_Model_Evaluation.py`)**: 
   Provides access to Confusion Matrices and numerical metric logs, detailing the performance and behavior of each traditional machine learning technique trained on the ASAG corpus.
