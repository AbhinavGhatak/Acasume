# app.py
"""
Acasume - Autonomous Flask backend
Run: python app.py
Creates local SQLite DBs (applicants.db, recruiters.db, resumes.db),
starts background training, serves static frontend and API endpoints.
"""

import os
import sqlite3
import secrets
import threading
import traceback
import datetime
import json
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
from pathlib import Path
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired

# Make sure Acasume.py (redactor) is present in same folder
try:
    from Acasume import redactor, train_model_on_startup
except Exception as e:
    print("ERROR importing Acasume.py:", e)
    raise

# ---------- Config ----------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
STATIC_FOLDER = os.path.join(BASE_DIR, "static")
os.makedirs(STATIC_FOLDER, exist_ok=True)

DB_APPLICANTS = os.path.join(BASE_DIR, "applicants.db")
DB_RECRUITERS = os.path.join(BASE_DIR, "recruiters.db")
DB_RESUMES = os.path.join(BASE_DIR, "resumes.db")

ALLOWED_EXT = {".pdf", ".docx", ".txt"}
SECRET_KEY = os.environ.get("ACASUME_SECRET") or secrets.token_hex(32)
TOKEN_SALT = "acasume-token-salt"
serializer = URLSafeTimedSerializer(SECRET_KEY)

app = Flask(__name__, static_folder=STATIC_FOLDER)
CORS(app)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 MB

# ---------- DB helpers ----------
def get_conn(path):
    # sqlite with check_same_thread False for threads
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    # enable foreign keys
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn

def init_applicants_db():
    conn = get_conn(DB_APPLICANTS)
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS applicants (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        college TEXT,
        address TEXT,
        age INTEGER,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)
    conn.commit()
    conn.close()
    print("✅ applicants.db initialized")

def init_recruiters_db():
    conn = get_conn(DB_RECRUITERS)
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS recruiters (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        company TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)
    conn.commit()
    conn.close()
    print("✅ recruiters.db initialized")

def init_resumes_db():
    conn = get_conn(DB_RESUMES)
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS resumes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        token_number TEXT UNIQUE NOT NULL,
        applicant_id INTEGER NOT NULL,
        applicant_name TEXT NOT NULL,
        applicant_email TEXT NOT NULL,
        applicant_college TEXT,
        applicant_address TEXT,
        applicant_age INTEGER,
        original_filename TEXT NOT NULL,
        file_data BLOB NOT NULL,
        redacted_text TEXT NOT NULL,
        sections_json TEXT,
        pii_detected TEXT,
        status TEXT DEFAULT 'pending',
        reviewed_by INTEGER,
        reviewed_at TIMESTAMP,
        submitted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)
    conn.commit()
    conn.close()
    print("✅ resumes.db initialized")

# safe migration: add missing columns if any (idempotent)
def migrate_db_schema():
    # we'll ensure required columns exist - if they already do, ALTER is skipped
    required_resumes_cols = {
        'token_number': "TEXT UNIQUE",
        'applicant_id': "INTEGER",
        'applicant_name': "TEXT",
        'applicant_email': "TEXT",
        'applicant_college': "TEXT",
        'applicant_address': "TEXT",
        'applicant_age': "INTEGER",
        'original_filename': "TEXT",
        'file_data': "BLOB",
        'redacted_text': "TEXT",
        'sections_json': "TEXT",
        'pii_detected': "TEXT",
        'status': "TEXT",
        'reviewed_by': "INTEGER",
        'reviewed_at': "TIMESTAMP",
        'submitted_at': "TIMESTAMP"
    }
    conn = get_conn(DB_RESUMES)
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(resumes)")
    existing = {r["name"] for r in cur.fetchall()}
    for col, typ in required_resumes_cols.items():
        if col not in existing:
            try:
                print(f"Migration: adding column {col}")
                cur.execute(f"ALTER TABLE resumes ADD COLUMN {col} {typ}")
            except Exception as e:
                print("Migration error for", col, ":", e)
    conn.commit()
    conn.close()

# ---------- Token helpers (itsdangerous) ----------
def generate_token(user_id, user_type):
    payload = {"user_id": int(user_id), "user_type": user_type}
    token = serializer.dumps(payload, salt=TOKEN_SALT)
    return token

def verify_token(token, max_age_days=7):
    if not token:
        return None
    max_age = max_age_days * 24 * 3600
    try:
        payload = serializer.loads(token, salt=TOKEN_SALT, max_age=max_age)
        return payload
    except SignatureExpired:
        return None
    except BadSignature:
        return None
    except Exception:
        return None

# ---------- Password helpers (bcrypt optional) ----------
try:
    import bcrypt
    def hash_password(pw):
        return bcrypt.hashpw(pw.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
    def verify_password(pw, hashed):
        try:
            return bcrypt.checkpw(pw.encode('utf-8'), hashed.encode('utf-8'))
        except Exception:
            return False
except Exception:
    # fallback - insecure (only for dev). Recommend installing bcrypt in production.
    import hashlib
    def hash_password(pw):
        return hashlib.sha256(pw.encode('utf-8')).hexdigest()
    def verify_password(pw, hashed):
        return hashlib.sha256(pw.encode('utf-8')).hexdigest() == hashed

# ---------- Utility ----------
def allowed_file(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXT

def generate_unique_token_string():
    while True:
        t = "#" + ''.join(str(secrets.randbelow(10)) for _ in range(6))
        conn = get_conn(DB_RESUMES)
        r = conn.execute("SELECT id FROM resumes WHERE token_number = ?", (t,)).fetchone()
        conn.close()
        if not r:
            return t

# ---------- Initialize everything ----------
def startup():
    print("\n🔁 Starting Acasume backend initialization...")
    init_applicants_db()
    init_recruiters_db()
    init_resumes_db()
    migrate_db_schema()
    # start training in background (non-blocking)
    t = threading.Thread(target=train_model_on_startup, daemon=True)
    t.start()
    print("✅ Initialization complete. Server ready.\n")

# ---------- API endpoints ----------
@app.route("/")
def index():
    html_path = os.path.join(STATIC_FOLDER, "Acasume.html")
    if os.path.exists(html_path):
        return send_from_directory(STATIC_FOLDER, "Acasume.html")
    return "<h3>Place Acasume.html in 'static' folder</h3>"

@app.route("/<path:path>")
def static_files(path):
    return send_from_directory(STATIC_FOLDER, path)

# -------- Applicant routes --------
@app.route("/api/applicant/register", methods=["POST"])
def applicant_register():
    try:
        data = request.json or {}
        if not data.get("name") or not data.get("email") or not data.get("password"):
            return jsonify({"success": False, "message": "name, email, password required"}), 400
        conn = get_conn(DB_APPLICANTS)
        try:
            conn.execute("INSERT INTO applicants (name, email, password, college, address, age) VALUES (?, ?, ?, ?, ?, ?)",
                         (data["name"], data["email"], hash_password(data["password"]),
                          data.get("college", ""), data.get("address", ""), data.get("age", None)))
            conn.commit()
            user_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        finally:
            conn.close()
        token = generate_token(user_id, "applicant")
        return jsonify({"success": True, "token": token, "user": {"id": user_id, "name": data["name"], "email": data["email"]}})
    except sqlite3.IntegrityError:
        return jsonify({"success": False, "message": "email already registered"}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/applicant/login", methods=["POST"])
def applicant_login():
    try:
        data = request.json or {}
        if not data.get("email") or not data.get("password"):
            return jsonify({"success": False, "message": "email and password required"}), 400
        conn = get_conn(DB_APPLICANTS)
        try:
            user = conn.execute("SELECT * FROM applicants WHERE email = ?", (data["email"],)).fetchone()
        finally:
            conn.close()
        if user and verify_password(data["password"], user["password"]):
            token = generate_token(user["id"], "applicant")
            return jsonify({"success": True, "token": token, "user": {"id": user["id"], "name": user["name"], "email": user["email"], "college": user["college"], "address": user["address"], "age": user["age"]}})
        return jsonify({"success": False, "message": "invalid email or password"}), 401
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/applicant/upload-resume", methods=["POST"])
def applicant_upload_resume():
    try:
        auth = request.headers.get("Authorization", "")
        token = auth.replace("Bearer ", "") if auth else ""
        payload = verify_token(token)
        if not payload or payload.get("user_type") != "applicant":
            return jsonify({"success": False, "message": "unauthorized"}), 401

        if "resume" not in request.files:
            return jsonify({"success": False, "message": "no file part named 'resume'"}), 400
        f = request.files["resume"]
        if f.filename == "":
            return jsonify({"success": False, "message": "no file selected"}), 400
        if not allowed_file(f.filename):
            return jsonify({"success": False, "message": f"only {ALLOWED_EXT} allowed"}), 400

        file_bytes = f.read()
        filename = secure_filename(f.filename)
        # process resume using Acasume redactor
        result = redactor.process_resume(file_bytes, filename)
        if not result.get("success"):
            return jsonify({"success": False, "message": result.get("error", "processing failed")}), 400

        # fetch applicant info
        conn_app = get_conn(DB_APPLICANTS)
        try:
            user = conn_app.execute("SELECT * FROM applicants WHERE id = ?", (payload["user_id"],)).fetchone()
        finally:
            conn_app.close()

        token_num = generate_unique_token_string()
        conn = get_conn(DB_RESUMES)
        try:
            conn.execute("""
            INSERT INTO resumes (token_number, applicant_id, applicant_name, applicant_email, applicant_college, applicant_address, applicant_age, original_filename, file_data, redacted_text, sections_json, pii_detected, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                token_num,
                user["id"],
                user["name"],
                user["email"],
                user["college"],
                user["address"],
                user["age"],
                filename,
                sqlite3.Binary(file_bytes),
                result["redacted_text"],
                json.dumps(result.get("sections", {})),
                json.dumps(result.get("pii_detected", {})),
                "pending"
            ))
            conn.commit()
        finally:
            conn.close()

        return jsonify({"success": True, "message": "uploaded", "token_number": token_num, "preview": {"redacted_text": result["redacted_text"], "sections": result.get("sections", {}), "pii_detected": result.get("pii_detected", {})}})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/applicant/my-resume", methods=["GET"])
def applicant_my_resume():
    try:
        auth = request.headers.get("Authorization", "")
        token = auth.replace("Bearer ", "") if auth else ""
        payload = verify_token(token)
        if not payload or payload.get("user_type") != "applicant":
            return jsonify({"success": False, "message": "unauthorized"}), 401
        conn = get_conn(DB_RESUMES)
        try:
            row = conn.execute("SELECT token_number, redacted_text, sections_json, status, submitted_at, pii_detected FROM resumes WHERE applicant_id = ? ORDER BY submitted_at DESC LIMIT 1", (payload["user_id"],)).fetchone()
        finally:
            conn.close()
        if not row:
            return jsonify({"success": False, "message": "no resume found"}), 404
        return jsonify({"success": True, "resume": {"token_number": row["token_number"], "redacted_text": row["redacted_text"], "sections": json.loads(row["sections_json"] or "{}"), "status": row["status"], "submitted_at": row["submitted_at"], "pii_detected": json.loads(row["pii_detected"] or "{}")}})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "message": str(e)}), 500

# -------- Recruiter routes --------
@app.route("/api/recruiter/register", methods=["POST"])
def recruiter_register():
    try:
        data = request.json or {}
        if not data.get("name") or not data.get("email") or not data.get("password"):
            return jsonify({"success": False, "message": "name, email, password required"}), 400
        conn = get_conn(DB_RECRUITERS)
        try:
            conn.execute("INSERT INTO recruiters (name, email, password, company) VALUES (?, ?, ?, ?)", (data["name"], data["email"], hash_password(data["password"]), data.get("company", "")))
            conn.commit()
            rid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        finally:
            conn.close()
        token = generate_token(rid, "recruiter")
        return jsonify({"success": True, "token": token, "user": {"id": rid, "name": data["name"], "email": data["email"]}})
    except sqlite3.IntegrityError:
        return jsonify({"success": False, "message": "email already registered"}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/recruiter/login", methods=["POST"])
def recruiter_login():
    try:
        data = request.json or {}
        if not data.get("email") or not data.get("password"):
            return jsonify({"success": False, "message": "email and password required"}), 400
        conn = get_conn(DB_RECRUITERS)
        try:
            user = conn.execute("SELECT * FROM recruiters WHERE email = ?", (data["email"],)).fetchone()
        finally:
            conn.close()
        if user and verify_password(data["password"], user["password"]):
            token = generate_token(user["id"], "recruiter")
            return jsonify({"success": True, "token": token, "user": {"id": user["id"], "name": user["name"], "email": user["email"], "company": user["company"]}})
        return jsonify({"success": False, "message": "invalid email or password"}), 401
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/recruiter/resumes", methods=["GET"])
def recruiter_resumes():
    try:
        auth = request.headers.get("Authorization", "")
        token = auth.replace("Bearer ", "") if auth else ""
        payload = verify_token(token)
        if not payload or payload.get("user_type") != "recruiter":
            return jsonify({"success": False, "message": "unauthorized"}), 401
        conn = get_conn(DB_RESUMES)
        try:
            rows = conn.execute("SELECT token_number, status, submitted_at, original_filename FROM resumes ORDER BY submitted_at DESC").fetchall()
        finally:
            conn.close()
        resumes = [{"token_number": r["token_number"], "status": r["status"], "submitted_at": r["submitted_at"], "filename": r["original_filename"]} for r in rows]
        return jsonify({"success": True, "total_resumes": len(resumes), "pending_count": sum(1 for r in resumes if r["status"]=="pending"), "approved_count": sum(1 for r in resumes if r["status"]=="approved"), "rejected_count": sum(1 for r in resumes if r["status"]=="rejected"), "resumes": resumes})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/recruiter/resume/<token_number>", methods=["GET"])
def recruiter_resume_by_token(token_number):
    try:
        auth = request.headers.get("Authorization", "")
        token = auth.replace("Bearer ", "") if auth else ""
        payload = verify_token(token)
        if not payload or payload.get("user_type") != "recruiter":
            return jsonify({"success": False, "message": "unauthorized"}), 401
        conn = get_conn(DB_RESUMES)
        try:
            r = conn.execute("SELECT token_number, redacted_text, sections_json, status, submitted_at, pii_detected, original_filename FROM resumes WHERE token_number = ?", (token_number,)).fetchone()
        finally:
            conn.close()
        if not r:
            return jsonify({"success": False, "message": "not found"}), 404
        return jsonify({"success": True, "resume": {"token_number": r["token_number"], "redacted_text": r["redacted_text"], "sections": json.loads(r["sections_json"] or "{}"), "status": r["status"], "submitted_at": r["submitted_at"], "pii_detected": json.loads(r["pii_detected"] or "{}"), "filename": r["original_filename"]}})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/recruiter/review/<token_number>", methods=["POST"])
def recruiter_review(token_number):
    try:
        auth = request.headers.get("Authorization", "")
        token = auth.replace("Bearer ", "") if auth else ""
        payload = verify_token(token)
        if not payload or payload.get("user_type") != "recruiter":
            return jsonify({"success": False, "message": "unauthorized"}), 401
        data = request.json or {}
        decision = data.get("decision")
        if decision not in ("approved", "rejected"):
            return jsonify({"success": False, "message": "invalid decision"}), 400
        conn = get_conn(DB_RESUMES)
        try:
            conn.execute("UPDATE resumes SET status = ?, reviewed_by = ?, reviewed_at = CURRENT_TIMESTAMP WHERE token_number = ?", (decision, payload["user_id"], token_number))
            conn.commit()
        finally:
            conn.close()
        return jsonify({"success": True, "message": f"resume {decision}"})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "message": str(e)}), 500

# ---------- Start up ----------
if __name__ == "__main__":
    startup()
    # run flask
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)
