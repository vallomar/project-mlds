# Final Project Report Notes: SmartCorrect-MR

## 1. Problem Statement
Traditional academic assessment is time-consuming and subjective, especially for short-answer questions. SmartCorrect-MR aims to solve this by providing an automated, consistent, and intelligent grading system.

## 2. Dataset
We used the **Mohler Short Answer Grading Dataset**, which contains 2,442 student-provided answers for computer science questions, graded on a scale of 0-5. We mapped these to three classes: Correct, Partially Correct, and Incorrect.

## 3. Machine Learning Approach (MLDS)
- **Features**: TF-IDF (Term Frequency-Inverse Document Frequency) vectors on the pair of (Model Answer, Student Answer).
- **Models**: We compared Logistic Regression, Linear SVC, and Random Forest.
- **Results**: All models achieved ~74% accuracy, which is a strong baseline for bag-of-words approaches.

## 4. Optimization Lab
To fulfill the requirements of the Optimization course, we built a Neural Network from scratch in NumPy.
- **Optimization Objective**: Minimizing the Categorical Cross-Entropy loss.
- **Decision Variables (Parameters)**: Weights ($W$) and Biases ($b$).
- **Gradients**: Calculated via Backpropagation.
- **Comparison**: 
    - **SGD**: Simple but slow convergence.
    - **Momentum**: Faster than SGD, handles oscillations better.
    - **Adam**: Best performance, adaptive learning rates for each parameter.

## 5. Implementation Details
- **Architecture**: 100 (SVD) -> 64 (ReLU) -> 3 (Softmax).
- **Mini-batch size**: 64.
- **Total Training Samples**: ~2,000.

## 6. Conclusion
The project successfully demonstrates the application of ML and Optimization in a real-world scenario. While the current model is effective, future work should involve **Transformers** (like BERT) to capture deeper semantic meaning beyond word frequency.
