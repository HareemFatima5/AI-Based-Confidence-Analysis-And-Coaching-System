import os, re, secrets, hashlib, smtplib
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response, BackgroundTasks, UploadFile, File, Form
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, EmailStr, Field
from pathlib import Path
import json, uuid, csv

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
        "https://fonts.googleapis.com; font-src https://fonts.gstatic.com; script-src 'self'; img-src 'self' data:")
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
        c.execute("CREATE INDEX IF NOT EXISTS analysis_sessions_user_idx ON analysis_sessions(user_id, created_at DESC)")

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

@app.post("/api/sessions/analyze",status_code=202)
async def submit_video(background: BackgroundTasks, request: Request, file: UploadFile=File(...),
                       audio_file: UploadFile | None=File(None),
                       session_type: str=Form("interview"), consent: bool=Form(...)):
    u=require_user(request)
    if not consent: raise HTTPException(422,"Consent is required before analysis.")
    if session_type not in {"baseline","interview","presentation","viva","general"}: raise HTTPException(422,"Choose a valid session type.")
    suffix=Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in ALLOWED_VIDEO_SUFFIXES: raise HTTPException(415,"Upload an MP4, MOV, WebM, M4V or AVI video.")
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
                if size>MAX_UPLOAD_BYTES: raise HTTPException(413,"Video exceeds the 300 MB upload limit.")
                out.write(chunk)
    except Exception:
        video.unlink(missing_ok=True); raise
    finally: await file.close()
    if not size: video.unlink(missing_ok=True); raise HTTPException(422,"The uploaded video is empty.")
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
    with pool.connection() as c:
        c.execute("INSERT INTO analysis_sessions(id,user_id,session_type,status,video_path,audio_path,consent) VALUES(%s,%s,%s,'queued',%s,%s,TRUE)",(sid,u["id"],session_type,str(video),str(audio_path) if audio_path else None))
    background.add_task(run_video_analysis,str(sid),str(video),str(audio_path) if audio_path else None)
    return {"id":str(sid),"session_type":session_type,"status":"queued"}

def run_video_analysis(session_id: str, video_path: str, audio_path: str | None = None):
    with pool.connection() as c: c.execute("UPDATE analysis_sessions SET status='processing' WHERE id=%s",(session_id,))
    try:
        # Calls the saved six-score facial + posture inference; this does not train fusion.
        from modules.fusion.multimodal_fusion import predict_video
        m=PROJECT_ROOT/"modules"
        result=predict_video(Path(video_path),session_id,PROJECT_ROOT/"modules/fusion/outputs/web",
          m/"facial/models/indian_facial_model_v0.1/facial_model.joblib",
          m/"facial/models/indian_facial_model_v0.1/model_meta.json",
          m/"posture/models/posture_v0.1",0.5,False,
          Path(audio_path) if audio_path else None)
        result=dict(result); result.pop("video",None); result.pop("window_output_csv",None)
        with pool.connection() as c: c.execute("UPDATE analysis_sessions SET status='completed',result=%s,completed_at=now() WHERE id=%s",(Jsonb(result),session_id))
    except Exception as exc:
        reason=f"{type(exc).__name__}: {exc}"; print(f"Analysis {session_id} failed: {reason}")
        with pool.connection() as c: c.execute("UPDATE analysis_sessions SET status='failed',error=%s,completed_at=now() WHERE id=%s",(reason[:700],session_id))

def session_payload(row, timeline=False):
    result=row.get("result") or {}
    p={"id":str(row["id"]),"session_type":row["session_type"],"status":row["status"],"created_at":row["created_at"].isoformat(),"final_level":result.get("final_level"),"score":result.get("confidence_score"),"result":result,"error":row.get("error")}
    if timeline and row["status"]=="completed":
        try:
            path=PROJECT_ROOT/"modules/fusion/outputs/web"/f"{row['id']}_windows.csv"
            fields=("w_start","w_end","prediction","fusion_low","fusion_medium","fusion_high","multimodal_low","multimodal_medium","multimodal_high","facial_low","facial_medium","facial_high","posture_low","posture_medium","posture_high","audio_rating_1_to_3","audio_low","audio_medium","audio_high")
            with path.open(encoding="utf-8",newline="") as f:
                p["timeline"]=[{k:(r.get(k) if k=="prediction" else (None if r.get(k) in (None,"","None") else float(r[k]))) for k in fields} for r in csv.DictReader(f)]
        except (OSError,ValueError,KeyError): p["timeline"]=[]
    return p

@app.get("/api/sessions")
def list_sessions(request: Request):
    u=require_user(request)
    with pool.connection() as c: rows=c.execute("SELECT * FROM analysis_sessions WHERE user_id=%s ORDER BY created_at DESC LIMIT 100",(u["id"],)).fetchall()
    return {"items":[session_payload(r) for r in rows]}

@app.get("/api/sessions/{session_id}")
def get_session(session_id: str, request: Request):
    u=require_user(request)
    with pool.connection() as c: row=c.execute("SELECT * FROM analysis_sessions WHERE id=%s AND user_id=%s",(session_id,u["id"])).fetchone()
    if not row: raise HTTPException(404,"Session not found.")
    return session_payload(row,True)

@app.get("/api/baseline")
def get_baseline(request: Request):
    u=require_user(request)
    with pool.connection() as c: row=c.execute("SELECT * FROM analysis_sessions WHERE user_id=%s AND session_type='baseline' ORDER BY created_at DESC LIMIT 1",(u["id"],)).fetchone()
    return session_payload(row) if row else None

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




