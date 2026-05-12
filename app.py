from flask import (
    Flask, render_template, request, jsonify,
    session, redirect, url_for, send_file
)
import os
import hashlib
import threading
import time
import io
import smtplib
import pandas as pd
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from werkzeug.utils import secure_filename

from config import (
    UPLOAD_FOLDER, SECRET_KEY,
    SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASS, SMTP_FROM
)
from db import (
    init_db, register_user, verify_user_password, get_user_by_email,
    mark_user_verified, get_username_by_id,
    store_otp, verify_otp,
    save_document, get_user_documents, check_document_exists_for_user, delete_document,
    save_question, save_answer, fetch_user_questions_with_answers,
    get_user_history, get_statistics, update_answer
)
from llm_utils import (
    process_pdf_to_vectorstore, check_pdf_in_user_vectorstore,
    delete_pdf_from_vectorstore, get_insurance_answer,
    compute_embedding, cosine_sim
)

app = Flask(__name__)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=False  # True only in HTTPS
)
app.secret_key = SECRET_KEY
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
init_db()

processing_status = {}
processing_lock = threading.Lock()


# ── Email helper ──────────────────────────────────────────────────────────────

def send_otp_email(to_email, otp, purpose):
    subject = "InsuranceIQ — Your OTP"
    action  = "complete registration" if purpose == "register" else "sign in"
    body = f"""
    <html><body style="font-family:Segoe UI,sans-serif;max-width:480px;margin:auto">
      <div style="background:linear-gradient(135deg,#1a3c5e,#0d6efd);padding:28px;border-radius:12px 12px 0 0;text-align:center">
        <h2 style="color:#fff;margin:0">🛡️ InsuranceIQ</h2>
      </div>
      <div style="background:#fff;padding:32px;border:1px solid #e2e8f0;border-radius:0 0 12px 12px">
        <p style="color:#334155;font-size:15px">Use the OTP below to {action}:</p>
        <div style="text-align:center;margin:24px 0">
          <span style="font-size:36px;font-weight:700;letter-spacing:10px;color:#1a3c5e">{otp}</span>
        </div>
        <p style="color:#94a3b8;font-size:13px">This OTP expires in <strong>10 minutes</strong>.<br>
        If you did not request this, please ignore this email.</p>
      </div>
    </body></html>
    """
    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"]    = SMTP_FROM
        msg["To"]      = to_email
        msg.attach(MIMEText(body, "html"))
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
            server.starttls()
            server.login(SMTP_USER, SMTP_PASS)
            server.sendmail(SMTP_FROM, to_email, msg.as_string())
        print(f"[OTP] Sent to {to_email}")
        return True
    except Exception as e:
        print(f"[OTP EMAIL ERROR] {e}")
        return False


# ── Background PDF processor ──────────────────────────────────────────────────

def _run_pdf_processing(task_id, user_id, username, filepath, filename, original_filename):
    with processing_lock:
        processing_status[task_id] = {"status": "processing", "progress": 0}
    print(f"[THREAD] Starting: {filename} for user {user_id}")
    try:
        def cb(pct):
            print(f"[THREAD] Progress: {pct}%")
            with processing_lock:
                processing_status[task_id]["progress"] = pct
        cb(5)
        if not check_pdf_in_user_vectorstore(user_id, filename):
            process_pdf_to_vectorstore(user_id, filepath, filename, progress_callback=cb)
        else:
            print("[THREAD] Already indexed.")
            cb(100)
        if not check_document_exists_for_user(user_id, filename):
            save_document(user_id, username, filename, original_filename, filepath)
        with processing_lock:
            processing_status[task_id] = {"status": "completed", "progress": 100}
        print(f"[THREAD] Done: {filename}")
    except Exception as e:
        import traceback; traceback.print_exc()
        with processing_lock:
            processing_status[task_id] = {"status": "error", "message": str(e)}


# ── Auth routes ───────────────────────────────────────────────────────────────

@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("home"))
    return redirect(url_for("login_page"))

@app.route("/login_page")
def login_page():
    if "user_id" in session:
        return redirect(url_for("home"))
    return render_template("login.html")

@app.route("/check_session")
def check_session():
    return {
        "logged_in": "user_id" in session,
        "session_data": dict(session)
    }

# ── Step 1: Send OTP for login ────────────────────────────────────────────────
@app.route("/send_login_otp", methods=["POST"])
def send_login_otp():
    data = request.get_json() or {}
    email = data.get("email", "").strip().lower()
    password = data.get("password", "")

    if not email or not password:
        return jsonify({"success": False, "message": "Email and password required"}), 400

    user_id, status = verify_user_password(email, password)

    if status == "invalid_credentials":
        return jsonify({"success": False, "message": "Invalid email or password"}), 401

    if status == "not_verified":
        return jsonify({"success": False, "message": "Account not verified"}), 403

    otp = store_otp(email, "login")
    if not send_otp_email(email, otp, "login"):
        return jsonify({"success": False, "message": "OTP send failed"}), 500

    session["pending_login_email"] = email
    return jsonify({"success": True})



# ── Step 2: Verify OTP and log in ─────────────────────────────────────────────
@app.route("/verify_login_otp", methods=["POST"])
def verify_login_otp():
    data     = request.get_json() or {}
    otp_code = data.get("otp", "").strip()
    email    = session.get("pending_login_email", "")

    if not email:
        return jsonify({"success": False, "message": "Session expired. Please try again."}), 400

    if not verify_otp(email, otp_code, "login"):
        return jsonify({"success": False, "message": "Invalid or expired OTP"}), 401

    row = get_user_by_email(email)
    if not row:
        return jsonify({"success": False, "message": "User not found"}), 404

    user_id, username, _ = row
    session.pop("pending_login_email", None)
    session["user_id"]  = user_id
    session["username"] = username
    session.permanent   = True
    return jsonify({"success": True})


# ── Step 1: Register — send OTP ───────────────────────────────────────────────
@app.route("/send_register_otp", methods=["POST"])
def send_register_otp():
    data     = request.get_json() or {}
    username = data.get("username", "").strip()
    email    = data.get("email", "").strip().lower()
    password = data.get("password", "")

    if not username or not email or not password:
        return jsonify({"success": False, "message": "All fields required"}), 400
    if len(password) < 6:
        return jsonify({"success": False, "message": "Password must be at least 6 characters"}), 400
    if "@" not in email:
        return jsonify({"success": False, "message": "Invalid email address"}), 400

    # Create account as unverified first (so we can check duplicates early)
    success, msg = register_user(username, email, password)
    if not success:
        return jsonify({"success": False, "message": msg}), 400

    otp = store_otp(email, "register")
    ok  = send_otp_email(email, otp, "register")
    if not ok:
        return jsonify({"success": False, "message": "Account created but OTP email failed. Check SMTP config."}), 500

    session["pending_register_email"] = email
    return jsonify({"success": True, "message": "OTP sent to your email"})


# ── Step 2: Verify registration OTP ──────────────────────────────────────────
@app.route("/verify_register_otp", methods=["POST"])
def verify_register_otp():
    data     = request.get_json() or {}
    otp_code = data.get("otp", "").strip()
    email    = session.get("pending_register_email", "")

    if not email:
        return jsonify({"success": False, "message": "Session expired. Please register again."}), 400

    if not verify_otp(email, otp_code, "register"):
        return jsonify({"success": False, "message": "Invalid or expired OTP"}), 401

    mark_user_verified(email)
    session.pop("pending_register_email", None)
    return jsonify({"success": True, "message": "Account verified! Please sign in."})


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login_page"))


# ── Main app ──────────────────────────────────────────────────────────────────

@app.route("/home")
def home():
    print("SESSION:", dict(session))

    if "user_id" not in session:
        return redirect("/login_page")

    return render_template("dashboard.html", username=session["username"])


# ── Document routes ───────────────────────────────────────────────────────────

@app.route("/upload", methods=["POST"])
def upload_pdf():
    if "user_id" not in session:
        return jsonify({"success": False, "message": "Not logged in"}), 401
    if "file" not in request.files:
        return jsonify({"success": False, "message": "No file provided"}), 400

    file = request.files["file"]
    if not file.filename.lower().endswith(".pdf"):
        return jsonify({"success": False, "message": "Only PDF files are allowed"}), 400

    user_id          = session["user_id"]
    username         = session["username"]
    original_filename = file.filename
    safe_name        = secure_filename(file.filename)
    stored_name      = f"u{user_id}_{safe_name}"

    if check_document_exists_for_user(user_id, stored_name):
        return jsonify({"success": False, "message": "You have already uploaded this document."}), 400

    filepath = os.path.join(UPLOAD_FOLDER, stored_name)
    file.save(filepath)

    task_id = hashlib.md5(f"{user_id}{stored_name}{time.time()}".encode()).hexdigest()
    threading.Thread(
        target=_run_pdf_processing,
        args=(task_id, user_id, username, filepath, stored_name, original_filename),
        daemon=True
    ).start()

    return jsonify({"success": True, "task_id": task_id,
                    "filename": stored_name, "original_filename": original_filename})


@app.route("/upload_status/<task_id>")
def upload_status(task_id):
    if "user_id" not in session:
        return jsonify({"success": False, "message": "Not logged in"}), 401
    with processing_lock:
        status = processing_status.get(task_id, {"status": "not_found"})
    return jsonify(status)


@app.route("/documents")
def get_documents():
    if "user_id" not in session:
        return jsonify({"success": False, "message": "Not logged in"}), 401
    return jsonify({"success": True, "documents": get_user_documents(session["user_id"])})


@app.route("/documents/<int:doc_id>", methods=["DELETE"])
def remove_document(doc_id):
    if "user_id" not in session:
        return jsonify({"success": False, "message": "Not logged in"}), 401
    user_id = session["user_id"]
    docs    = get_user_documents(user_id)
    target  = next((d for d in docs if d["doc_id"] == doc_id), None)
    if not target:
        return jsonify({"success": False, "message": "Document not found"}), 404
    if delete_document(user_id, doc_id):
        delete_pdf_from_vectorstore(user_id, target["filename"])
        fp = os.path.join(UPLOAD_FOLDER, target["filename"])
        if os.path.exists(fp):
            os.remove(fp)
        return jsonify({"success": True})
    return jsonify({"success": False, "message": "Deletion failed"}), 500


# ── Claim query ────────────────────────────────────────────────────

@app.route("/ask", methods=["POST"])
def ask_question():
    if "user_id" not in session:
        return jsonify({"success": False, "message": "Not logged in"}), 401

    data     = request.get_json() or {}
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"success": False, "message": "Question cannot be empty"}), 400

    user_id  = session["user_id"]
    username = session["username"]

    if not get_user_documents(user_id):
        return jsonify({"success": False,
                        "message": "Please upload your insurance policy PDF first."}), 400

    try:
        # Always generate a fresh answer — no semantic cache
        verdict, explanation, clause, source_doc, source_page, confidence = \
            get_insurance_answer(user_id, question)

        q_emb = compute_embedding(question)
        qid   = save_question(user_id, username, question, q_emb)
        aid   = save_answer(qid, verdict, explanation, clause,
                            source_doc, source_page, confidence, False)

        return jsonify({
            "success":         True,
            "verdict":         verdict,
            "answer":          explanation,
            "clause_reference": clause,
            "source_doc":      source_doc,
            "source_page":     source_page,
            "confidence":      confidence,
            "question_id":     qid,
            "answer_id":       aid
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"success": False, "message": str(e)}), 500


# ── Edit answer ───────────────────────────────────────────────────────────────

@app.route("/edit_answer", methods=["POST"])
def edit_answer():
    if "user_id" not in session:
        return jsonify({"success": False, "message": "Not logged in"}), 401
    data = request.get_json() or {}
    update_answer(data["answer_id"], data["explanation"], data["verdict"])
    return jsonify({"success": True})


# ── Batch processing ──────────────────────────────────────────────────────────

@app.route("/batch_process", methods=["POST"])
def batch_process():
    if "user_id" not in session:
        return jsonify({"success": False, "message": "Unauthorized"}), 401

    user_id = session["user_id"]
    file    = request.files.get("excel_file")
    if not file:
        return jsonify({"success": False, "message": "No file uploaded"}), 400

    df      = pd.read_excel(file)
    results = []
    for _, row in df.iterrows():
        q = str(row.get("Question", "")).strip()
        if not q:
            continue
        verdict, expl, clause, src, pg, conf = get_insurance_answer(user_id, q)
        results.append({"Question": q, "Verdict": verdict, "Clause": clause,
                         "Explanation": expl, "Source": f"{src} (Pg {pg})"})

    out_df = pd.DataFrame(results)
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        out_df.to_excel(writer, index=False, sheet_name="Results")
    output.seek(0)
    return send_file(output, as_attachment=True, download_name="Batch_Results.xlsx")


# ── History & export ──────────────────────────────────────────────────────────

@app.route("/history")
def history():
    if "user_id" not in session:
        return jsonify({"success": False, "message": "Not logged in"}), 401
    return jsonify({"success": True, "history": get_user_history(session["user_id"])})


@app.route("/export")
def export_qa():
    if "user_id" not in session:
        return jsonify({"success": False, "message": "Not logged in"}), 401
    h = get_user_history(session["user_id"])
    if not h:
        return "<h2>No data to export</h2><p><a href='/home'>← Back</a></p>", 404

    rows = [{"Question": i["question"], "Verdict": i["verdict"],
             "Explanation": i["answer"], "Clause Reference": i["clause_reference"],
             "Source Document": i["source_doc"], "Page": i["source_page"],
             "Confidence": f"{i['confidence']*100:.1f}%"} for i in h]

    df  = pd.DataFrame(rows)
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Claim Queries", index=False)
        ws = writer.sheets["Claim Queries"]
        for idx, col in enumerate(df.columns):
            w = min(max(df[col].astype(str).apply(len).max(), len(col)) + 2, 60)
            ws.column_dimensions[chr(65 + idx)].width = w
    out.seek(0)
    fname = f"InsuranceClaims_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    return send_file(out,
                     mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                     as_attachment=True, download_name=fname)


@app.route("/stats")
def stats():
    if "user_id" not in session:
        return jsonify({"success": False, "message": "Not logged in"}), 401
    return jsonify({"success": True, "stats": get_statistics(session["user_id"])})


if __name__ == "__main__":
    print("Starting InsuranceIQ...")
    app.run(debug=True, host="0.0.0.0", port=5000, use_reloader=False)