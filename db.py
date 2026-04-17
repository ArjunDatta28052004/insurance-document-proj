import pyodbc
import numpy as np
import hashlib
import random
import string
from datetime import datetime, timedelta
from config import SQL_SERVER_CONN


def get_conn():
    return pyodbc.connect(SQL_SERVER_CONN)


def init_db():
    conn = get_conn()
    cursor = conn.cursor()
    try:
        # Users
        cursor.execute('''
            IF NOT EXISTS (SELECT * FROM sysobjects WHERE name='users' AND xtype='U')
            CREATE TABLE users (
                user_id        INT IDENTITY(1,1) PRIMARY KEY,
                username       NVARCHAR(100) UNIQUE NOT NULL,
                email          NVARCHAR(255) UNIQUE NOT NULL,
                password_hash  NVARCHAR(255) NOT NULL,
                is_verified    BIT DEFAULT 0,
                created_at     DATETIME DEFAULT GETDATE()
            )
        ''')

        # OTP store (used for both registration & login)
        cursor.execute('''
            IF NOT EXISTS (SELECT * FROM sysobjects WHERE name='otp_store' AND xtype='U')
            CREATE TABLE otp_store (
                otp_id      INT IDENTITY(1,1) PRIMARY KEY,
                email       NVARCHAR(255) NOT NULL,
                otp_code    NVARCHAR(10)  NOT NULL,
                purpose     NVARCHAR(20)  NOT NULL,   -- 'register' | 'login'
                expires_at  DATETIME      NOT NULL,
                used        BIT DEFAULT 0,
                created_at  DATETIME DEFAULT GETDATE()
            )
        ''')

        # Documents (private per user)
        cursor.execute('''
            IF NOT EXISTS (SELECT * FROM sysobjects WHERE name='documents' AND xtype='U')
            CREATE TABLE documents (
                doc_id            INT IDENTITY(1,1) PRIMARY KEY,
                user_id           INT NOT NULL,
                username          NVARCHAR(100),
                filename          NVARCHAR(255) NOT NULL,
                original_filename NVARCHAR(255),
                file_path         NVARCHAR(500),
                upload_date       DATETIME DEFAULT GETDATE(),
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            )
        ''')

        # Questions (private per user)
        cursor.execute('''
            IF NOT EXISTS (SELECT * FROM sysobjects WHERE name='questions' AND xtype='U')
            CREATE TABLE questions (
                question_id   INT IDENTITY(1,1) PRIMARY KEY,
                user_id       INT NOT NULL,
                username      NVARCHAR(100),
                question_text NVARCHAR(MAX) NOT NULL,
                embedding     VARBINARY(MAX),
                asked_date    DATETIME DEFAULT GETDATE(),
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            )
        ''')

        # Answers
        cursor.execute('''
            IF NOT EXISTS (SELECT * FROM sysobjects WHERE name='answers' AND xtype='U')
            CREATE TABLE answers (
                answer_id        INT IDENTITY(1,1) PRIMARY KEY,
                question_id      INT NOT NULL,
                verdict          NVARCHAR(20),
                answer_text      NVARCHAR(MAX),
                clause_reference NVARCHAR(MAX),
                source_doc       NVARCHAR(255),
                source_page      INT,
                confidence_score FLOAT,
                is_from_cache    BIT DEFAULT 0,
                created_at       DATETIME DEFAULT GETDATE(),
                FOREIGN KEY (question_id) REFERENCES questions(question_id)
            )
        ''')

        conn.commit()
        print("Database initialized successfully")
    except Exception as e:
        print(f"DB init error: {e}")
        import traceback; traceback.print_exc()
        conn.rollback()
    finally:
        conn.close()


# ── Password ──────────────────────────────────────────────────────────────────

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


# ── OTP helpers ───────────────────────────────────────────────────────────────

def generate_otp(length=6):
    return ''.join(random.choices(string.digits, k=length))


def store_otp(email, purpose):
    """Generate, store and return a fresh OTP. Invalidates any prior OTPs for this email+purpose."""
    otp = generate_otp()
    expires_at = datetime.now() + timedelta(minutes=10)
    conn = get_conn()
    cursor = conn.cursor()
    # Invalidate old OTPs
    cursor.execute(
        "UPDATE otp_store SET used=1 WHERE email=? AND purpose=? AND used=0",
        email, purpose
    )
    cursor.execute(
        "INSERT INTO otp_store (email, otp_code, purpose, expires_at) VALUES (?,?,?,?)",
        email, otp, purpose, expires_at
    )
    conn.commit()
    conn.close()
    return otp


def verify_otp(email, otp_code, purpose):
    """Return True if OTP is valid, unused and not expired. Marks it used."""
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute(
        """SELECT otp_id FROM otp_store
           WHERE email=? AND otp_code=? AND purpose=? AND used=0 AND expires_at > GETDATE()""",
        email, otp_code, purpose
    )
    row = cursor.fetchone()
    if row:
        cursor.execute("UPDATE otp_store SET used=1 WHERE otp_id=?", row[0])
        conn.commit()
    conn.close()
    return row is not None


# ── Auth ──────────────────────────────────────────────────────────────────────

def register_user(username, email, password):
    """Create user (unverified). Returns (True, msg) or (False, msg)."""
    try:
        conn = get_conn()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO users (username, email, password_hash, is_verified) VALUES (?,?,?,0)",
            username, email, hash_password(password)
        )
        conn.commit()
        conn.close()
        return True, "User created"
    except pyodbc.IntegrityError as e:
        msg = str(e)
        if 'username' in msg.lower():
            return False, "Username already taken"
        return False, "Email already registered"
    except Exception as e:
        return False, f"Registration failed: {e}"


def mark_user_verified(email):
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute("UPDATE users SET is_verified=1 WHERE email=?", email)
    conn.commit()
    conn.close()


def get_user_by_email(email):
    """Returns (user_id, username, is_verified) or None."""
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT user_id, username, is_verified FROM users WHERE email=?", email
    )
    row = cursor.fetchone()
    conn.close()
    return row  # (user_id, username, is_verified) or None


def verify_user_password(email, password):
    """Returns user_id if email+password match and account is verified, else None."""
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT user_id, is_verified FROM users WHERE email=? AND password_hash=?",
        email, hash_password(password)
    )
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None, "invalid_credentials"
    if not row[1]:
        return None, "not_verified"
    return row[0], "ok"


def get_username_by_id(user_id):
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute("SELECT username FROM users WHERE user_id=?", user_id)
    row = cursor.fetchone()
    conn.close()
    return row[0] if row else "Unknown"


# ── Documents ─────────────────────────────────────────────────────────────────

def save_document(user_id, username, filename, original_filename, filepath):
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute(
        """INSERT INTO documents (user_id, username, filename, original_filename, file_path)
           VALUES (?,?,?,?,?)""",
        user_id, username, filename, original_filename, filepath
    )
    conn.commit()
    conn.close()


def get_user_documents(user_id):
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute(
        """SELECT doc_id, filename, original_filename, upload_date
           FROM documents WHERE user_id=? ORDER BY upload_date DESC""",
        user_id
    )
    docs = [{'doc_id': r[0], 'filename': r[1],
              'original_filename': r[2], 'upload_date': str(r[3])}
            for r in cursor.fetchall()]
    conn.close()
    return docs


def check_document_exists_for_user(user_id, filename):
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT COUNT(*) FROM documents WHERE user_id=? AND filename=?",
        user_id, filename
    )
    count = cursor.fetchone()[0]
    conn.close()
    return count > 0


def delete_document(user_id, doc_id):
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute(
        "DELETE FROM documents WHERE doc_id=? AND user_id=?", doc_id, user_id
    )
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted > 0


# ── Q&A ───────────────────────────────────────────────────────────────────────

def save_question(user_id, username, question_text, embedding_array):
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute(
        """INSERT INTO questions (user_id, username, question_text, embedding)
           OUTPUT INSERTED.question_id VALUES (?,?,?,?)""",
        user_id, username, question_text, embedding_array.tobytes()
    )
    qid = cursor.fetchone()[0]
    conn.commit()
    conn.close()
    return qid


def save_answer(question_id, verdict, answer_text, clause_reference,
                source_doc, source_page, confidence, is_from_cache=False):
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute(
        """INSERT INTO answers
               (question_id, verdict, answer_text, clause_reference,
                source_doc, source_page, confidence_score, is_from_cache)
           OUTPUT INSERTED.answer_id
           VALUES (?,?,?,?,?,?,?,?)""",
        question_id, verdict, answer_text, clause_reference,
        source_doc, source_page, confidence, is_from_cache
    )
    aid = cursor.fetchone()[0]
    conn.commit()
    conn.close()
    return aid


def update_answer(answer_id, new_explanation, new_verdict):
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE answers SET answer_text=?, verdict=? WHERE answer_id=?",
        new_explanation, new_verdict, answer_id
    )
    conn.commit()
    conn.close()


def fetch_user_questions_with_answers(user_id):
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute(
        """SELECT q.question_id, q.question_text, q.embedding,
                  a.answer_text, a.verdict, a.clause_reference,
                  a.confidence_score, a.source_doc, a.source_page, a.answer_id
           FROM questions q
           LEFT JOIN answers a ON q.question_id = a.question_id
           WHERE q.user_id=?
           ORDER BY q.asked_date DESC""",
        user_id
    )
    rows = cursor.fetchall()
    conn.close()
    return rows


def get_user_history(user_id):
    rows = fetch_user_questions_with_answers(user_id)
    return [{
        'question_id':    r[0],
        'question':       r[1],
        'answer':         r[3] or 'No answer yet',
        'verdict':        r[4] or 'UNCLEAR',
        'clause_reference': r[5] or '',
        'confidence':     float(r[6]) if r[6] is not None else 0.0,
        'source_doc':     r[7] or 'N/A',
        'source_page':    r[8] or 0,
        'answer_id':      r[9]
    } for r in rows]


def get_statistics(user_id):
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM documents WHERE user_id=?", user_id)
    docs = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM questions WHERE user_id=?", user_id)
    qs = cursor.fetchone()[0]
    cursor.execute(
        """SELECT COUNT(*) FROM answers a
           JOIN questions q ON a.question_id=q.question_id
           WHERE q.user_id=?""", user_id)
    ans = cursor.fetchone()[0]
    conn.close()
    return {'total_docs': docs, 'total_questions': qs, 'total_answers': ans}