from src.database import get_connection

def seed():
    conn = get_connection()
    cur = conn.cursor()
    
    # 1. Create Exam
    cur.execute("INSERT INTO exams (title, subject) VALUES (?, ?)", ("Midterm Exam - CS101", "Project MLDS"))
    exam_id = cur.lastrowid
    
    # 2. Add QCM Question
    cur.execute("""
        INSERT INTO questions (exam_id, question_text, question_type, correct_answer, points)
        VALUES (?, ?, ?, ?, ?)
    """, (exam_id, "What is the capital of France?", "QCM", "Paris", 5.0))
    q1_id = cur.lastrowid
    for opt in [("Paris", 1), ("London", 0), ("Berlin", 0), ("Rome", 0)]:
        cur.execute("INSERT INTO options (question_id, option_text, is_correct) VALUES (?, ?, ?)", (q1_id, opt[0], opt[1]))
        
    # 3. Add Short Answer 1
    cur.execute("""
        INSERT INTO questions (exam_id, question_text, question_type, correct_answer, points)
        VALUES (?, ?, ?, ?, ?)
    """, (exam_id, "Define what an Algorithm means in Computer Science.", "SHORT", "An algorithm is a step-by-step procedure or set of rules to be followed in calculations or other problem-solving operations.", 10.0))
    
    # 4. Add Short Answer 2
    cur.execute("""
        INSERT INTO questions (exam_id, question_text, question_type, correct_answer, points)
        VALUES (?, ?, ?, ?, ?)
    """, (exam_id, "Explain the purpose of a Compiler.", "SHORT", "A compiler translates high-level programming language code into machine-level code that the computer's processor can execute.", 10.0))
    
    conn.commit()
    print(f"✅ Demo Exam 'Midterm Exam - CS101' created with 3 questions.")

if __name__ == "__main__":
    seed()
