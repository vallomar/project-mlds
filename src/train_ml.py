import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
from src.features import extract_features

def train_models():
    # Load processed data
    df = pd.read_csv("data/processed/answers_dataset.csv")
    
    # Feature extraction
    X_tfidf, _ = extract_features(df, train=True)
    y = df["label"]
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.2, random_state=42, stratify=y)
    
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "LinearSVC": LinearSVC(),
        "RandomForest": RandomForestClassifier(n_estimators=100)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            "model": model,
            "accuracy": acc,
            "report": report,
            "cm": cm
        }
        
        print(f"{name} Accuracy: {acc:.4f}")
        
        # Save model
        joblib.dump(model, f"models/{name.lower()}_model.pkl")
        
        # Plot Confusion Matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.savefig(f"reports/figures/cm_{name.lower()}.png")
        plt.close()

    # Save summary report
    with open("reports/ml_models_report.txt", "w") as f:
        for name, res in results.items():
            f.write(f"Model: {name}\n")
            f.write(f"Accuracy: {res['accuracy']:.4f}\n")
            f.write(f"Classification Report:\n{classification_report(y_test, res['model'].predict(X_test))}\n")
            f.write("-" * 30 + "\n")

    print("ML models trained and saved successfully.")

if __name__ == "__main__":
    train_models()
