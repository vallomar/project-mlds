import pandas as pd
import requests
import os
import re
import io

def download_dataset():
    url = "https://raw.githubusercontent.com/ameyaranadee/automatic-short-answer-grading/main/data/Data.csv"
    print(f"Downloading dataset from {url}...")
    response = requests.get(url)
    if response.status_code == 200:
        with open("data/raw/mohler_dataset.csv", "wb") as f:
            f.write(response.content)
        print("Dataset downloaded successfully.")
    else:
        print(f"Failed to download dataset. Status code: {response.status_code}")

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def process_data():
    raw_path = "data/raw/mohler_dataset.csv"
    if not os.path.exists(raw_path):
        download_dataset()
    
    df = pd.read_csv(raw_path)
    
    # Mapping columns: Questions, Answers (model), Texts (student), Score
    df = df.rename(columns={
        "Questions": "question_text",
        "Answers": "model_answer",
        "Texts": "student_answer",
        "Score": "score"
    })
    
    # Remove nulls
    df = df.dropna(subset=["question_text", "model_answer", "student_answer", "score"])
    
    # Normalize text
    df["question_text"] = df["question_text"].apply(clean_text)
    df["model_answer"] = df["model_answer"].apply(clean_text)
    df["student_answer"] = df["student_answer"].apply(clean_text)
    
    # Create labels
    # 0 = wrong (< 0.4 * max_score)
    # 1 = partially_correct (0.4 <= score < 0.75 * max_score)
    # 2 = correct (>= 0.75 * max_score)
    # The Mohler dataset usually has scores from 0 to 5.
    max_score = 5.0
    
    def get_label(score):
        rel_score = score / max_score
        if rel_score < 0.4:
            return 0
        elif rel_score < 0.75:
            return 1
        else:
            return 2
            
    df["label"] = df["score"].apply(get_label)
    
    # Save processed data
    output_path = "data/processed/answers_dataset.csv"
    df.to_csv(output_path, index=False)
    print(f"Processed dataset saved to {output_path}")
    print(f"Total samples: {len(df)}")
    print(df["label"].value_counts())

if __name__ == "__main__":
    process_data()
