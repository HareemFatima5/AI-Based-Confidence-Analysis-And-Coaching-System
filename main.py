import os, re, secrets, hashlib, smtplib
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response, BackgroundTasks, UploadFile, File, Form
from fastapi.responses import RedirectResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, EmailStr, Field
from pathlib import Path
from typing import Literal
import json, uuid, csv
from modules.coaching.questions import questions, lookup_question
from modules.coaching.metrics import finite, SPECS, baseline_usable
from modules.coaching.audio_practice import analyze_audio_only
from modules.coaching.report import build_report
from modules.coaching import interviewer
from modules.coaching.transcription import transcribe_answer

load_dotenv()
BASE_URL = os.getenv("BASE_URL", "https://localhost:8443")
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "true") == "true"
pool = ConnectionPool(os.environ["DATABASE_URL"], min_size=1, max_size=10, open=True,
                      kwargs={"row_factory": dict_row})
ph = PasswordHasher()
DUMMY = ph.hash("timing-equaliser")          # keeps login timing equal for unknown emails
app = FastAPI(docs_url=None, redoc_url=None)

now = lambda: datetime.now(timezone.utc)
digest = lambda t: hashlib.sha256(t.encode()).hexdigest()
GENERIC = "If this email can be registered, a verification link is on its way."

@app.middleware("http")
async def security_headers(request: Request, call_next):
    r = await call_next(request)
    r.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    r.headers["X-Content-Type-Options"] = "nosniff"
    r.headers["X-Frame-Options"] = "DENY"
    r.headers["Referrer-Policy"] = "same-origin"
    r.headers["Content-Security-Policy"] = ("default-src 'self'; style-src 'self' 'unsafe-inline' "
        "https://fonts.googleapis.com; font-src https://fonts.gstatic.com; script-src 'self'; media-src 'self' blob:; img-src 'self' data:")
    return r

class SignUp(BaseModel):
    full_name: str = Field(min_length=2, max_length=80)
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)
    practice_goal: str = Field(default="interview", pattern="^(interview|viva|presentation|public)$")

class Login(BaseModel):
    email: EmailStr
    password: str = Field(max_length=128)

MAILS = {
    "verify": ("Verify your ConfiCoach account",
               "Welcome to ConfiCoach.\n\nConfirm your email (valid 24 hours):\n{l}\n\nIf you did not sign up, ignore this message."),
    "reset": ("Reset your ConfiCoach password",
              "We received a request to reset your password.\n\nSet a new one here (valid 1 hour):\n{l}\n\n"
              "If this was not you, ignore this message. Your password stays unchanged."),
}

def send_mail(to: str, link: str, kind: str = "verify"):
    subject, body = MAILS[kind]
    host = os.getenv("SMTP_HOST", "").strip()
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = os.getenv("SMTP_PASS", "")
    if not host or not smtp_user or not smtp_pass:
        print(f"\n[DEV] {kind} link for {to}: {link}\n"); return
    m = EmailMessage()
    m["Subject"], m["From"], m["To"] = subject, os.getenv("MAIL_FROM") or smtp_user, to
    m.set_content(body.format(l=link))
    try:
        with smtplib.SMTP(host, int(os.getenv("SMTP_PORT", 587)), timeout=15) as srv:
            srv.starttls(); srv.login(smtp_user, smtp_pass); srv.send_message(m)
    except (OSError, smtplib.SMTPException) as exc:
        if BASE_URL.startswith(("http://localhost", "http://127.0.0.1")):
            print(f"\n[DEV] Email delivery failed ({type(exc).__name__}); use this {kind} link for {to}: {link}\n")
            return
        raise

@app.post("/api/signup", status_code=201)
def signup(d: SignUp):
    if not (re.search(r"[A-Za-z]", d.password) and re.search(r"\d", d.password)):
        raise HTTPException(422, "Password must contain letters and numbers.")
    email = d.email.lower()
    with pool.connection() as c:
        u = c.execute("INSERT INTO users(full_name,email,password_hash,practice_goal) VALUES(%s,%s,%s,%s) "
                      "ON CONFLICT (email) DO NOTHING RETURNING id",
                      (d.full_name.strip(), email, ph.hash(d.password), d.practice_goal)).fetchone()
        if not u:
            return {"message": GENERIC}      # same reply: no account enumeration
        tok = secrets.token_urlsafe(32)
        c.execute("INSERT INTO email_tokens VALUES(%s,%s,%s)",
                  (digest(tok), u["id"], now() + timedelta(hours=24)))
    send_mail(email, f"{BASE_URL}/api/verify?token={tok}")
    return {"message": GENERIC}

@app.get("/api/verify")
def verify(token: str):
    with pool.connection() as c:
        r = c.execute("DELETE FROM email_tokens WHERE token_hash=%s AND expires_at>now() "
                      "RETURNING user_id", (digest(token),)).fetchone()
        if r:
            c.execute("UPDATE users SET email_verified=TRUE WHERE id=%s", (r["user_id"],))
    return RedirectResponse(f"/?verified={'1' if r else '0'}")

@app.post("/api/login")
def login(d: Login, resp: Response):
    email, err, tok = d.email.lower(), None, None
    with pool.connection() as c:
        u = c.execute("SELECT * FROM users WHERE email=%s", (email,)).fetchone()
        if u and u["locked_until"] and u["locked_until"] > now():
            err = (429, "Too many attempts. Try again in 15 minutes.")
        else:
            try:
                ph.verify(u["password_hash"] if u else DUMMY, d.password); ok = bool(u)
            except VerifyMismatchError:
                ok = False
            if not ok:
                if u:
                    c.execute("UPDATE users SET "
                      "failed_attempts = CASE WHEN failed_attempts+1>=5 THEN 0 ELSE failed_attempts+1 END, "
                      "locked_until = CASE WHEN failed_attempts+1>=5 THEN now()+interval '15 minutes' "
                      "ELSE locked_until END WHERE id=%s", (u["id"],))
                err = (401, "Incorrect email or password.")
            elif not u["email_verified"]:
                err = (403, "Please verify your email first. Check your inbox.")
            else:
                c.execute("UPDATE users SET failed_attempts=0, locked_until=NULL WHERE id=%s", (u["id"],))
                tok = secrets.token_urlsafe(32)
                c.execute("INSERT INTO sessions(token_hash,user_id,expires_at) VALUES(%s,%s,%s)",
                          (digest(tok), u["id"], now() + timedelta(days=7)))
    if err: raise HTTPException(*err)
    resp.set_cookie("session", tok, httponly=True, secure=COOKIE_SECURE, samesite="lax",
                    max_age=7*86400, path="/")
    return {"full_name": u["full_name"], "email": u["email"]}

@app.get("/api/me")
def me(request: Request):
    tok = request.cookies.get("session")
    if not tok: raise HTTPException(401, "Not signed in.")
    with pool.connection() as c:
        u = c.execute("SELECT u.full_name,u.email,u.practice_goal FROM sessions s JOIN users u ON u.id=s.user_id "
                      "WHERE s.token_hash=%s AND s.expires_at>now()", (digest(tok),)).fetchone()
    if not u: raise HTTPException(401, "Session expired.")
    return u

@app.post("/api/logout")
def logout(request: Request, resp: Response):
    tok = request.cookies.get("session")
    if tok:
        with pool.connection() as c:
            c.execute("DELETE FROM sessions WHERE token_hash=%s", (digest(tok),))
    resp.delete_cookie("session", path="/")
    return {"ok": True}

class Forgot(BaseModel):
    email: EmailStr

class Reset(BaseModel):
    token: str = Field(max_length=200)
    password: str = Field(min_length=10, max_length=128)

@app.post("/api/forgot")
def forgot(d: Forgot):
    email, tok = d.email.lower(), None
    with pool.connection() as c:
        u = c.execute("SELECT id FROM users WHERE email=%s", (email,)).fetchone()
        recent = u and c.execute("SELECT 1 FROM password_resets WHERE user_id=%s "
                                 "AND created_at>now()-interval '60 seconds'", (u["id"],)).fetchone()
        if u and not recent:                      # one mail per minute per account
            tok = secrets.token_urlsafe(32)
            c.execute("DELETE FROM password_resets WHERE user_id=%s", (u["id"],))
            c.execute("INSERT INTO password_resets(token_hash,user_id,expires_at) VALUES(%s,%s,%s)",
                      (digest(tok), u["id"], now() + timedelta(hours=1)))
    if tok:
        send_mail(email, f"{BASE_URL}/?reset={tok}", "reset")
    return {"message": "If an account exists, a reset link is on its way."}   # same reply always

@app.post("/api/reset")
def reset(d: Reset):
    if not (re.search(r"[A-Za-z]", d.password) and re.search(r"\d", d.password)):
        raise HTTPException(422, "Password must contain letters and numbers.")
    with pool.connection() as c:
        r = c.execute("DELETE FROM password_resets WHERE token_hash=%s AND expires_at>now() "
                      "RETURNING user_id", (digest(d.token),)).fetchone()
        if r:
            c.execute("UPDATE users SET password_hash=%s, email_verified=TRUE, failed_attempts=0, "
                      "locked_until=NULL WHERE id=%s", (ph.hash(d.password), r["user_id"]))
            c.execute("DELETE FROM sessions WHERE user_id=%s", (r["user_id"],))   # sign out everywhere
    if not r:
        raise HTTPException(400, "This reset link is invalid or has expired.")
    return {"message": "Password updated."}


# Video practice-session API. Uploaded recordings are private and tied to account.
PROJECT_ROOT = Path(__file__).resolve().parent
UPLOAD_ROOT = PROJECT_ROOT / "private_uploads"
MAX_UPLOAD_BYTES = 300 * 1024 * 1024
ALLOWED_VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".m4v", ".avi"}
ALLOWED_AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".wma"}

@app.on_event("startup")
def ensure_analysis_tables():
    with pool.connection() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS analysis_sessions (
          id UUID PRIMARY KEY, user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
          session_type TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued',
          video_path TEXT NOT NULL, audio_path TEXT, consent BOOLEAN NOT NULL, result JSONB, error TEXT,
          created_at TIMESTAMPTZ NOT NULL DEFAULT now(), completed_at TIMESTAMPTZ)""")
        c.execute("ALTER TABLE analysis_sessions ADD COLUMN IF NOT EXISTS audio_path TEXT")
        c.execute("ALTER TABLE analysis_sessions ADD COLUMN IF NOT EXISTS baseline_session_id UUID REFERENCES analysis_sessions(id) ON DELETE SET NULL")
        c.execute("ALTER TABLE analysis_sessions ADD COLUMN IF NOT EXISTS practice_run_id UUID")
        c.execute("ALTER TABLE analysis_sessions ADD COLUMN IF NOT EXISTS question_id TEXT")
        c.execute("ALTER TABLE analysis_sessions ADD COLUMN IF NOT EXISTS question_text TEXT")
        c.execute("CREATE INDEX IF NOT EXISTS analysis_sessions_user_idx ON analysis_sessions(user_id, created_at DESC)")
        c.execute("""CREATE TABLE IF NOT EXISTS adaptive_practice_runs (
          id UUID PRIMARY KEY, user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
          mode TEXT NOT NULL, topic TEXT NOT NULL, difficulty TEXT NOT NULL,
          model TEXT NOT NULL, questions JSONB NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now())""")
        c.execute("CREATE INDEX IF NOT EXISTS adaptive_practice_runs_user_idx ON adaptive_practice_runs(user_id,created_at DESC)")

def require_user(request: Request):
    tok=request.cookies.get("session")
    if not tok: raise HTTPException(401,"Not signed in.")
    with pool.connection() as c:
        u=c.execute("SELECT u.id,u.full_name,u.email,u.practice_goal FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token_hash=%s AND s.expires_at>now()",(digest(tok),)).fetchone()
    if not u: raise HTTPException(401,"Session expired.")
    return u

class PasswordChange(BaseModel):
    password: str = Field(min_length=10, max_length=128)

class GoalUpdate(BaseModel):
    practice_goal: str = Field(pattern="^(interview|viva|presentation|public)$")

@app.get("/api/account")
def account(request: Request): return require_user(request)

@app.post("/api/account/goal")
def update_goal(d: GoalUpdate, request: Request):
    u=require_user(request)
    with pool.connection() as c: c.execute("UPDATE users SET practice_goal=%s WHERE id=%s",(d.practice_goal,u["id"]))
    return {"ok":True,"practice_goal":d.practice_goal}

@app.post("/api/password")
def change_password(d: PasswordChange, request: Request):
    if not (re.search(r"[A-Za-z]",d.password) and re.search(r"\d",d.password)): raise HTTPException(422,"Password must contain letters and numbers.")
    u=require_user(request); token_hash=digest(request.cookies.get("session",""))
    with pool.connection() as c:
        c.execute("UPDATE users SET password_hash=%s,failed_attempts=0,locked_until=NULL WHERE id=%s",(ph.hash(d.password),u["id"]))
        c.execute("DELETE FROM sessions WHERE user_id=%s AND token_hash<>%s",(u["id"],token_hash))
    return {"ok":True}

@app.get("/api/practice/questions")
def get_questions(request: Request, mode: str = "interview", track: str = "general"):
    require_user(request)
    try:
        return {"items": questions(mode, track)}
    except ValueError as exc:
        raise HTTPException(422, str(exc))



class AdaptiveRunRequest(BaseModel):
    mode: Literal["interview", "viva", "presentation"]
    topic: str = Field(min_length=3, max_length=180)
    difficulty: Literal["beginner", "intermediate", "advanced"] = "intermediate"
    count: Literal[3, 5] = 3
    consent: bool


@app.get("/api/practice/interviewer")
def interviewer_info(request: Request):
    require_user(request)
    return interviewer.info()


@app.post("/api/practice/runs", status_code=201)
def create_adaptive_run(d: AdaptiveRunRequest, request: Request):
    u = require_user(request)
    if not d.consent:
        raise HTTPException(422, "Consent to local transcription and stored content coaching is required.")
    if not interviewer.enabled():
        raise HTTPException(503, "Adaptive interviewer is disabled. Ask the server administrator to enable Ollama in .env.")
    try:
        model = interviewer.model_name()
        topic = " ".join(d.topic.split())
        items = interviewer.generate_questions(d.mode, topic, d.difficulty, d.count, model)
    except interviewer.InterviewerError as exc:
        raise HTTPException(503, str(exc))
    run_id = uuid.uuid4()
    with pool.connection() as c:
        c.execute("""INSERT INTO adaptive_practice_runs(id,user_id,mode,topic,difficulty,model,questions)
                     VALUES(%s,%s,%s,%s,%s,%s,%s)""",
                  (run_id, u["id"], d.mode, topic, d.difficulty, model, Jsonb(items)))
    return {"id": str(run_id), "items": items, "topic": topic, "difficulty": d.difficulty,
            "model": model, "provider": "Ollama (local)"}


def owned_adaptive_run(conn, run_id, user_id, lock=False):
    if not run_id:
        return None
    sql = "SELECT * FROM adaptive_practice_runs WHERE id=%s AND user_id=%s"
    return conn.execute(sql + (" FOR UPDATE" if lock else ""), (run_id, user_id)).fetchone()


def latest_usable_baseline(conn, user_id):
    return conn.execute("""SELECT * FROM analysis_sessions WHERE user_id=%s
        AND session_type='baseline' AND status='completed'
        AND result->'coaching'->>'baseline_usable'='true'
        ORDER BY completed_at DESC, created_at DESC LIMIT 1""", (user_id,)).fetchone()


@app.post("/api/sessions/analyze",status_code=202)
async def submit_video(background: BackgroundTasks, request: Request, file: UploadFile=File(...),
                       audio_file: UploadFile | None=File(None),
                       session_type: str=Form("interview"), consent: bool=Form(...),
                       practice_run_id: uuid.UUID | None=Form(None),
                       question_id: str | None=Form(None)):
    u=require_user(request)
    if not consent: raise HTTPException(422,"Consent is required before analysis.")
    if session_type not in {"baseline","interview","presentation","viva","general"}: raise HTTPException(422,"Choose a valid session type.")
    question = None
    with pool.connection() as c:
        adaptive_run = owned_adaptive_run(c, practice_run_id, u["id"])
    if adaptive_run:
        if adaptive_run["mode"] != session_type:
            raise HTTPException(422, "Question does not belong to this practice mode.")
        question = next((q for q in adaptive_run["questions"] if q["id"] == question_id), None)
        if not question:
            raise HTTPException(422, "Question does not belong to this adaptive interview.")
        if audio_file and audio_file.filename:
            raise HTTPException(422, "Adaptive interviews use the answer video soundtrack.")
    elif question_id:
        if question_id.startswith("ai-"):
            raise HTTPException(404, "Adaptive interview or question not found.")
        try:
            question = lookup_question(session_type, question_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
    if practice_run_id and not question:
        raise HTTPException(422,"A guided practice answer needs a question.")
    suffix=Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in ALLOWED_VIDEO_SUFFIXES | ALLOWED_AUDIO_SUFFIXES:
        raise HTTPException(415,"Upload a supported video (MP4, MOV, WebM, M4V, AVI) or audio (WAV, MP3, M4A, AAC, FLAC, OGG, WMA).")
    if suffix in ALLOWED_AUDIO_SUFFIXES and audio_file and audio_file.filename:
        raise HTTPException(422, "An audio-only answer cannot have a separate audio attachment.")
    sid=uuid.uuid4(); folder=UPLOAD_ROOT/str(u["id"]); folder.mkdir(parents=True,exist_ok=True); video=folder/f"{sid}{suffix}"; size=0
    audio_path=None
    if audio_file and audio_file.filename:
        audio_suffix=Path(audio_file.filename).suffix.lower()
        if audio_suffix not in ALLOWED_AUDIO_SUFFIXES:
            await audio_file.close()
            raise HTTPException(415,"Separate audio must be WAV, MP3, M4A, AAC, FLAC, OGG or WMA.")
        audio_path=folder/f"{sid}_audio{audio_suffix}"
    try:
        with video.open("wb") as out:
            while True:
                chunk=await file.read(1024*1024)
                if not chunk: break
                size+=len(chunk)
                if size>MAX_UPLOAD_BYTES: raise HTTPException(413,"Recording exceeds the 300 MB upload limit.")
                out.write(chunk)
    except Exception:
        video.unlink(missing_ok=True); raise
    finally: await file.close()
    if not size: video.unlink(missing_ok=True); raise HTTPException(422,"The uploaded recording is empty.")
    try:
        if audio_path:
            audio_size=0
            with audio_path.open("wb") as out:
                while True:
                    chunk=await audio_file.read(1024*1024)
                    if not chunk: break
                    audio_size+=len(chunk)
                    if audio_size>MAX_UPLOAD_BYTES: raise HTTPException(413,"Separate audio exceeds the 300 MB upload limit.")
                    out.write(chunk)
            if not audio_size: audio_path.unlink(missing_ok=True); audio_path=None
    except Exception:
        video.unlink(missing_ok=True)
        if audio_path: audio_path.unlink(missing_ok=True)
        raise
    finally:
        if audio_file: await audio_file.close()
    try:
        with pool.connection() as c:
            baseline = None if session_type == "baseline" else latest_usable_baseline(c, u["id"])
            c.execute("""INSERT INTO analysis_sessions(id,user_id,session_type,status,video_path,audio_path,consent,
                baseline_session_id,practice_run_id,question_id,question_text)
                VALUES(%s,%s,%s,'queued',%s,%s,TRUE,%s,%s,%s,%s)""",
                (sid,u["id"],session_type,str(video),str(audio_path) if audio_path else None,
                 baseline["id"] if baseline else None, practice_run_id, question_id, question["text"] if question else None))
    except Exception:
        video.unlink(missing_ok=True)
        if audio_path: audio_path.unlink(missing_ok=True)
        raise
    background.add_task(run_video_analysis,str(sid),str(video),str(audio_path) if audio_path else None)
    return {"id":str(sid),"session_type":session_type,"status":"queued"}

def run_video_analysis(session_id: str, video_path: str, audio_path: str | None = None):
    try:
        _run_video_analysis(session_id, video_path, audio_path)
    except Exception as exc:
        print(f"Practice analysis {session_id} failed: {type(exc).__name__}")
        with pool.connection() as c:
            c.execute("UPDATE analysis_sessions SET status='failed',error=%s,completed_at=now() WHERE id=%s",
                      ("Analysis could not finish. Check the server log and model setup, then retry.", session_id))


def _run_video_analysis(session_id: str, video_path: str, audio_path: str | None = None):
    with pool.connection() as c:
        c.execute("UPDATE analysis_sessions SET status='processing' WHERE id=%s", (session_id,))
        session = c.execute("SELECT * FROM analysis_sessions WHERE id=%s", (session_id,)).fetchone()
        if not session:
            return
        adaptive_run = owned_adaptive_run(c, session.get("practice_run_id"), session["user_id"])

    audio_only = Path(video_path).suffix.lower() in ALLOWED_AUDIO_SUFFIXES
    try:
        # The established facial/posture/audio inference remains independent of the LLM.
        if audio_only:
            # The primary path is stored in the existing video_path column for
            # compatibility. No fake video, facial/posture model, or fusion.
            result, windows = analyze_audio_only(video_path)
        else:
            from modules.fusion.multimodal_fusion import predict_video
            m = PROJECT_ROOT / "modules"
            result = dict(predict_video(Path(video_path), session_id, PROJECT_ROOT / "modules/fusion/outputs/web",
                m / "facial/models/indian_facial_model_v0.1/facial_model.joblib",
                m / "facial/models/indian_facial_model_v0.1/model_meta.json",
                m / "posture/models/posture_v0.1", 0.5, False,
                Path(audio_path) if audio_path else None))
            csv_path = Path(result.pop("window_output_csv"))
            result.pop("video", None)
            with csv_path.open(encoding="utf-8", newline="") as f:
                windows = list(csv.DictReader(f))
    except Exception as exc:
        print(f"Delivery analysis {session_id} failed: {type(exc).__name__}")
        if not adaptive_run:
            with pool.connection() as c:
                c.execute("UPDATE analysis_sessions SET status='failed',error=%s,completed_at=now() WHERE id=%s",
                          ("Analysis could not finish. Check the server log, recording quality and model setup, then retry.", session_id))
            return
        # Allow independently useful text feedback if visual inference fails.
        result = {"fusion_validated": False, "fusion_status": "unavailable",
                  "analysis_warning": "Delivery analysis is unavailable. Check the existing model setup; content coaching is separate."}
        windows = []

    with pool.connection() as c:
        baseline = c.execute("""SELECT * FROM analysis_sessions WHERE id=%s AND user_id=%s
            AND session_type='baseline' AND status='completed'""",
            (session["baseline_session_id"], session["user_id"])).fetchone() if session["baseline_session_id"] else None
    baseline_metrics = (baseline.get("result") or {}).get("behavioral_metrics") if baseline else None
    result["coaching"] = build_report(result.get("behavioral_metrics") or {}, windows, baseline_metrics,
        context=session["session_type"], separate_audio=bool(audio_path),
        audio_rows=result.get("audio_timeline") if audio_path else None)
    result["coaching"]["baseline_session_id"] = str(baseline["id"]) if baseline else None
    result["media_kind"] = "audio" if audio_only else "video"
    result["question"] = session.get("question_text")

    if adaptive_run:
        result["interview"] = {"topic": adaptive_run["topic"], "difficulty": adaptive_run["difficulty"],
                               "model": adaptive_run["model"], "provider": "Ollama (local)"}
        question = next((q for q in adaptive_run["questions"] if q["id"] == session["question_id"]), None)
        # One full recording transcript (not concatenated overlapping feature windows).
        transcript = transcribe_answer(Path(video_path))
        result["transcript"] = transcript
        if transcript.get("status") == "ok" and question:
            feedback = interviewer.answer_feedback(
                adaptive_run["mode"], adaptive_run["topic"], adaptive_run["difficulty"],
                question, transcript["text"], adaptive_run["questions"], adaptive_run["model"])
        else:
            feedback = {"status": "unavailable", "reason": transcript.get("reason", "Question unavailable.")}
        result["content_feedback"] = feedback
        follow_up = feedback.get("follow_up_question")
    else:
        follow_up = None

    # Serialize a follow-up update and the associated answer report together.
    with pool.connection() as c:
        if follow_up and adaptive_run:
            locked = owned_adaptive_run(c, adaptive_run["id"], session["user_id"], lock=True)
            if locked:
                prior = locked["questions"]
                duplicate_parent = any(q.get("parent_id") == follow_up["parent_id"] for q in prior)
                duplicate_text = any(" ".join(q["text"].casefold().split()) ==
                                     " ".join(follow_up["text"].casefold().split()) for q in prior)
                if not duplicate_parent and not duplicate_text:
                    c.execute("UPDATE adaptive_practice_runs SET questions=%s WHERE id=%s AND user_id=%s",
                              (Jsonb([*prior, follow_up]), locked["id"], session["user_id"]))
                else:
                    feedback.pop("follow_up_question", None)
                    feedback["follow_up_note"] = "A follow-up has already been generated for this planned question, or the new question repeats one."
            else:
                feedback.pop("follow_up_question", None)
        c.execute("UPDATE analysis_sessions SET status='completed',result=%s,completed_at=now() WHERE id=%s AND user_id=%s",
                  (Jsonb(result), session_id, session["user_id"]))


def session_payload(row, timeline=False):
    result = dict(row.get("result") or {})
    p = {"id": str(row["id"]), "session_type": row["session_type"], "status": row["status"],
         "media_kind": "audio" if Path(row.get("video_path") or "").suffix.lower() in ALLOWED_AUDIO_SUFFIXES else "video",
         "created_at": row["created_at"].isoformat(), "final_level": result.get("final_level"),
         "score": result.get("confidence_score"), "result": result, "error": row.get("error"),
         "question_id": row.get("question_id"), "question_text": row.get("question_text"),
         "practice_run_id": str(row["practice_run_id"]) if row.get("practice_run_id") else None,
         "baseline_session_id": str(row["baseline_session_id"]) if row.get("baseline_session_id") else None}
    if not timeline:
        result.pop("audio_timeline", None)
        # Keep the history response compact; all detail is available through the owned-session endpoint.
        result = {k: result[k] for k in ("behavioral_metrics", "fusion_status", "fusion_validated", "coaching", "interview") if k in result}
        if "coaching" in result:
            result["coaching"] = {"baseline_usable": result["coaching"].get("baseline_usable", False)}
        p["result"] = result
    if timeline and row["status"] == "completed":
        try:
            path=PROJECT_ROOT/"modules/fusion/outputs/web"/f"{row['id']}_windows.csv"
            fields = {"w_start","w_end","fusion_low","fusion_medium","fusion_high","multimodal_low","multimodal_medium","multimodal_high",
                      "facial_low","facial_medium","facial_high","posture_low","posture_medium","posture_high",
                      "audio_rating_1_to_3","audio_low","audio_medium","audio_high","facial_detection_rate","posture_detection_rate"}
            fields.update(spec[0] for mode in SPECS.values() for spec in mode.values())
            with path.open(encoding="utf-8",newline="") as f:
                p["timeline"] = [{**{k:finite(r.get(k)) for k in sorted(fields)},
                                  "prediction":r.get("prediction") or None}
                                 for r in csv.DictReader(f)]
        except (OSError,ValueError,KeyError):
            p["timeline"] = []
    return p


@app.get("/api/sessions")
def list_sessions(request: Request):
    u=require_user(request)
    with pool.connection() as c: rows=c.execute("SELECT * FROM analysis_sessions WHERE user_id=%s ORDER BY created_at DESC LIMIT 100",(u["id"],)).fetchall()
    return {"items":[session_payload(r) for r in rows]}

@app.get("/api/sessions/{session_id}")
def get_session(session_id: uuid.UUID, request: Request):
    u=require_user(request)
    with pool.connection() as c: row=c.execute("SELECT * FROM analysis_sessions WHERE id=%s AND user_id=%s",(session_id,u["id"])).fetchone()
    if not row: raise HTTPException(404,"Session not found.")
    return session_payload(row,True)

@app.get("/api/baseline")
def get_baseline(request: Request):
    u=require_user(request)
    with pool.connection() as c: row=latest_usable_baseline(c, u["id"])
    return session_payload(row) if row else None

@app.get("/api/sessions/{session_id}/media")
def session_media(session_id: uuid.UUID, request: Request, kind: str = "video"):
    u = require_user(request)
    if kind not in {"video", "audio"}:
        raise HTTPException(422, "Invalid media kind.")
    with pool.connection() as c:
        row = c.execute("SELECT video_path,audio_path FROM analysis_sessions WHERE id=%s AND user_id=%s",
                        (session_id, u["id"])).fetchone()
    if not row or not row.get(kind + "_path"):
        raise HTTPException(404, "Recording not found.")
    path = Path(row[kind + "_path"]).resolve()
    if not path.is_relative_to((UPLOAD_ROOT / str(u["id"])).resolve()) or not path.is_file():
        raise HTTPException(404, "Recording not found.")
    types = {".webm":"video/webm", ".mp4":"video/mp4", ".mov":"video/quicktime", ".m4v":"video/mp4",
             ".wav":"audio/wav", ".mp3":"audio/mpeg", ".m4a":"audio/mp4", ".ogg":"audio/ogg", ".flac":"audio/flac", ".aac":"audio/aac", ".wma":"audio/x-ms-wma"}
    return FileResponse(path, media_type=types.get(path.suffix.lower(),"application/octet-stream"),
                        headers={"Cache-Control":"private, no-store"})


@app.post("/api/account/delete")
def delete_account(request: Request, resp: Response):
    u=require_user(request)
    with pool.connection() as c:
        paths=c.execute("SELECT id,video_path,audio_path FROM analysis_sessions WHERE user_id=%s",(u["id"],)).fetchall()
        c.execute("DELETE FROM users WHERE id=%s",(u["id"],))
    for row in paths:
        for path_key in ("video_path", "audio_path"):
            try:
                if row.get(path_key): Path(row[path_key]).unlink(missing_ok=True)
            except OSError: pass
        for suffix in ("_windows.csv", "_prediction.json"):
            try: (PROJECT_ROOT / "modules/fusion/outputs/web" / (str(row["id"]) + suffix)).unlink(missing_ok=True)
            except OSError: pass
    try: (UPLOAD_ROOT/str(u["id"])).rmdir()
    except OSError: pass
    resp.delete_cookie("session",path="/")
    return {"ok":True}
app.mount("/", StaticFiles(directory="frontend/dist", html=True), name="static")




