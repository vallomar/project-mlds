import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import joblib
import os

def extract_features(df, train=True, vectorizer_path="models/tfidf_vectorizer.pkl", svd_path="models/svd_model.pkl"):
    # Combine model_answer and student_answer with a separator
    # text_pair = model_answer + " [SEP] " + student_answer
    df["text_pair"] = df["model_answer"] + " [SEP] " + df["student_answer"]
    
    if train:
        vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        X_tfidf = vectorizer.fit_transform(df["text_pair"])
        joblib.dump(vectorizer, vectorizer_path)
        
        # SVD for dimensionality reduction (useful for NN)
        svd = TruncatedSVD(n_components=100)
        X_svd = svd.fit_transform(X_tfidf)
        joblib.dump(svd, svd_path)
    else:
        vectorizer = joblib.load(vectorizer_path)
        svd = joblib.load(svd_path)
        X_tfidf = vectorizer.transform(df["text_pair"])
        X_svd = svd.transform(X_tfidf)
        
    return X_tfidf, X_svd

if __name__ == "__main__":
    # Test if dataset exists
    processed_path = "data/processed/answers_dataset.csv"
    if os.path.exists(processed_path):
        df = pd.read_csv(processed_path)
        X_tfidf, X_svd = extract_features(df)
        print(f"TF-IDF shape: {X_tfidf.shape}")
        print(f"SVD shape: {X_svd.shape}")
    else:
        print("Processed dataset not found. Run preprocessing.py first.")
