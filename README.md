# ConfiCoach - Login and Sign Up (FastAPI + PostgreSQL + React)

## Video-analysis modules

The canonical combined video feature pipeline is modules/facial/. It has
separate eye_gaze.py, facial_expressions.py, and head_pose.py files, plus
extract_features.py to produce a single facial feature table and train_model.py
to fit the low/medium/high classifier from human-labeled features.

From the project root:

    pip install -r requirements.txt
    python modules/facial/extract_features.py

Training requires a labeled, merged feature table. See modules/facial/README.md
for its format and training command. Feature extraction does not itself label
someone as confident. The standalone modules/eye_gaze, modules/facial_expression,
and modules/head_pose folders are earlier separate prototypes; modules/facial
is the combined workflow.
## What you need installed
- Python 3.11 or newer  (python.org)
- Node.js 18 or newer   (nodejs.org, LTS)
- PostgreSQL 15 or newer (postgresql.org, EDB installer; remember the password you set for user "postgres")

## Project layout
    conficoach/
      main.py            backend API (signup, verify, login, logout, forgot, reset)
      schema.sql         database tables
      requirements.txt   Python packages
      .env.example       settings template
      frontend/          React app (Vite)

## First-time setup (Windows PowerShell; Mac/Linux steps are the same except venv activation)

### 1. Create the database
Open "SQL Shell (psql)" from the Start menu, or run `psql -U postgres -h localhost`. Then type:

    CREATE USER conficoach WITH PASSWORD 'ChooseAStrongPassword1';
    CREATE DATABASE conficoach OWNER conficoach;
    \q

Create the tables (run inside the conficoach folder):

    psql -U conficoach -h localhost -d conficoach -f schema.sql

If "psql" is not recognised, add C:\\Program Files\\PostgreSQL\\16\\bin to your PATH (change 16 to your version) and reopen PowerShell.

### 2. Backend setup
    cd conficoach
    python -m venv venv
    venv\\Scripts\\activate            (Mac/Linux: source venv/bin/activate)
    python -m pip install -r requirements.txt
    copy .env.example .env           (Mac/Linux: cp .env.example .env)

If activation is blocked: `Set-ExecutionPolicy -Scope Process Bypass`, then activate again.

Open `.env` and set DATABASE_URL with your password:

    DATABASE_URL=postgresql://conficoach:ChooseAStrongPassword1@localhost:5432/conficoach

If the password contains special characters, URL-encode them (@ becomes %40, # becomes %23).
Keep BASE_URL=http://localhost:8000, COOKIE_SECURE=false and SMTP_HOST empty for the first run.

### 3. Build the frontend
    cd frontend
    npm install
    npm run build
    cd ..

### 4. Run
    uvicorn main:app --port 8000 --reload

Open http://localhost:8000

### 5. Test it
1. Click "Create an account", fill the form, choose a goal, press "Create account".
2. Look at the terminal running uvicorn. It prints a line like `[DEV] verify link for you@example.com: http://localhost:8000/api/verify?token=...`. Open that link.
3. You land on Log In with "Email verified". Log in.
4. Test "Forgot Password?": the reset link also prints in the terminal.

Check the data in PostgreSQL:

    psql -U conficoach -h localhost -d conficoach -c "SELECT id, email, email_verified, practice_goal FROM users;"

### Optional: live editing the UI
Keep uvicorn running, open a second terminal:

    cd frontend
    npm run dev

Open http://localhost:5173 (it forwards /api calls to port 8000).

## Real emails (Gmail)
1. Turn on 2-Step Verification on the Google account.
2. Create an App Password (Google Account > Security > App passwords).
3. In .env set: SMTP_HOST=smtp.gmail.com, SMTP_USER=your@gmail.com, SMTP_PASS=the app password, MAIL_FROM=ConfiCoach <your@gmail.com>.
Restart uvicorn.

## HTTPS
Local https: install mkcert, then
    mkcert -install
    mkcert localhost
    uvicorn main:app --port 8443 --ssl-keyfile localhost-key.pem --ssl-certfile localhost.pem
and set BASE_URL=https://localhost:8443, COOKIE_SECURE=true.

Production: put the app behind Caddy (automatic certificates). Caddyfile:

    yourdomain.com {
        reverse_proxy localhost:8000
    }

Run uvicorn without --reload, set BASE_URL=https://yourdomain.com and COOKIE_SECURE=true.

## Troubleshooting
- password authentication failed: wrong password in DATABASE_URL.
- connection refused: PostgreSQL service is not running (Services > postgresql).
- relation "users" does not exist: step 1 schema.sql was not run on the conficoach database.
- Directory 'frontend/dist' does not exist: run step 3 (npm run build).
- Login works but page logs you out: COOKIE_SECURE=true while using plain http. Set it to false for http.
- No email arrives: with SMTP_HOST empty, links appear in the uvicorn terminal, not in your inbox.

## Character image
The login hero uses frontend/public/coach.png (transparent PNG). Replace that file with your own licensed illustration to change the character; no code change is needed. If the file is missing, a built-in SVG character is shown instead. Confirm the licence of any image before production use.



## Guided practice and personalized coaching (feature branch)

This upgrade adds general and data-science interviews, FYP viva questions,
presentation prompts, free practice, and personal baseline recordings.
Questions are selected from a local curated bank, with optional browser
text-to-speech. There is no external chatbot, autonomous follow-up question
generation, or paid LLM API. Answers are analyzed individually.

### Upgrade an existing installation

- Use the full repository on the feature branch, keeping its trained artifacts
  and module folders. Do not replace your existing `.env` or data.
- Use a separate PostgreSQL database when evaluating this branch so that the
  database used by the original app stays untouched. Follow the setup steps
  above to create it and update your local `.env` accordingly.
- Apply the idempotent schema (`psql -U conficoach -h localhost -d conficoach -f schema.sql`),
  substituting your test database name. It adds four nullable columns and does
  not remove existing records. Old baselines need to be recorded again to
  produce the new behavioral measurements.
- Follow the root requirements' Python/scikit-learn compatibility instructions.
  Keep the existing facial and posture artifacts and MediaPipe task assets.
  Audio extraction also needs the repository's Audio module, FFmpeg (via
  imageio-ffmpeg), and the configured Whisper model; the first ASR run can
  need a model download. Existing model files are not changed.
- Run `npm ci` and `npm run build` in `frontend/`, then run
  `python -m uvicorn main:app --host 127.0.0.1 --port 8000` from the root.
  Open http://localhost:8000. Browser camera/microphone capture needs localhost
  or HTTPS. Unsupported formats/codecs should be uploaded as MP4 or WebM.

### Practice flow

1. Sign in; optionally create a 30–60 second natural-speaking personal baseline.
2. Choose a practice mode and question set. Use 3 or up to 5 questions.
3. Read/listen to the question, record or upload an answer, confirm consent,
   and analyze. Repeat for the next question.
4. Review medians of reliable speech, gaze and pose windows, differences from
   the baseline, timestamped review events, and a suggested next practice goal.
5. Open History & progress to revisit individual recordings and comparisons.

### Architecture and API

- `modules/coaching/questions.py`: curated question bank with validated IDs.
- `modules/coaching/metrics.py`: quality checks, window medians and baseline
  comparison. Unavailable features are null, not zero.
- `modules/coaching/report.py`: deterministic feedback and local review rules.
- `modules/fusion/multimodal_fusion.py`: existing multimodal inference plus
  descriptive metrics. Experimental audio scores require explicit opt-in;
  audio features can be used even without an eligible rating.
- `GET /api/practice/questions?mode=interview&track=data-science`: authenticated
  question list. Existing multipart analysis endpoint additionally accepts
  `practice_run_id` (UUID) and `question_id`.
- `GET /api/sessions/{id}`: owned session, behavioral report and timeline.
  `GET /api/sessions/{id}/media?kind=video` serves only the owner's recording.
- `GET /api/baseline`: most recent usable baseline; the baseline version/ID is
  preserved with each new answer. Separate audio uploads use an independent
  timeline and do not contribute to aligned fusion.

### Tests and interpretation

Run `python -m unittest discover -s tests -p 'test_*.py'` for the deterministic
coaching tests. Run `npm run build` in the frontend. A browser smoke test
uses simulated API responses, not the real models, to check the guided
interview workflow. To reproduce it after building the frontend, run
`python -m pip install playwright`, `python -m playwright install chromium`,
then `python tests/ui_smoke.py`. You may set CHROMIUM_PATH to an existing
Chromium executable. Set SMOKE_SCREENSHOT_DIR to an existing folder to
collect screenshots if desired. Full inference with trained artifacts and PostgreSQL
must be validated on the complete local installation before defense.

The metrics are medians across valid overlapping windows, not exact total
counts. A baseline needs at least three valid windows for a given
measurement; the current answer may have fewer and coverage is displayed.
Thresholds are configurable prototype review rules, not scientific
confidence cut-offs. Gaze and posture are estimated physical measurements,
not emotional state or ability. Current fixed-weight fusion remains
experimental and is not validated; it is collapsed separately in the report.
Do not use the software to make hiring or student grading decisions.

## Adaptive local AI interviewer (optional)

This upgrade extends the guided-practice feature. The existing curated question
bank and audio, facial, posture and experimental fusion models remain available
without any LLM. In adaptive mode, a user chooses a topic (for example, Random
Forest, SQL joins or FYP defense), difficulty and 3 or 5 planned questions.

### Enable the local LLM on Windows

1. Install [Ollama](https://ollama.com/download) and start its desktop app.
   Keep it running while ConfiCoach runs. Start `ollama serve` if the server is
   not already running.
2. In CMD, run `ollama pull llama3.2:3b`. Verify it with `ollama list`.
   Use an installed local model; avoid cloud model tags. Llama 3.2 3B is
   a compact starting configuration, not a validated best model for your FYP.
3. In the project's **existing** private `.env`, add:

   ```env
   INTERVIEW_LLM_ENABLED=1
   INTERVIEW_LLM_MODEL=llama3.2:3b
   ```

   The service calls only `http://127.0.0.1:11434/api/chat` with a
   structured JSON schema. It never uses an API key, invokes tools, follows
   redirects, or uploads audio/video to the LLM. Use only local models.
   Model quality and response speed depend on the chosen model and hardware.
4. Apply the updated `schema.sql` to your development database. It creates
   the `adaptive_practice_runs` table; startup also ensures it exists.
5. Rebuild the frontend (`npm run build` inside `frontend/`) and restart
   FastAPI. Choose Interview / Viva / Presentation, set interviewer type to
   Adaptive AI interviewer, enter topic, choose difficulty, and confirm the
   transcript consent.

### Workflow and boundaries

- `POST /api/practice/runs` saves a server-owned plan with 3 or 5 generated
  question IDs. The plan is isolated by user ID. Generated questions are
  high-yield suggestions, not predictions of actual exam or interview questions.
- Each answer is passed through the existing delivery models and scored only as
  previously permitted. An additional whole-recording Whisper pass transcribes
  the actual video soundtrack (first ten minutes, up to 12,000 characters).
  Overlapping feature-window transcripts are not concatenated.
- `modules/coaching/interviewer.py` generates content suggestions and one
  optional follow-up for a planned question. The model's verbatim evidence is
  checked against the transcript; invented or duplicate follow-ups are
  withheld. This is a basic grounding check, not validation of the technical
  truth or quality of the question. The user may take the follow-up or move
  directly to the next planned question. Follow-ups do not nest.
- The owned session detail includes the transcript, LLM content feedback,
  generated follow-up and the existing behavioral report. History keeps the
  transcript out of the compact list response. Account deletion cascades to the
  user's interview plans. Content coaching, audio/facial/posture delivery
  metrics and experimental fusion scores are shown separately.
- Transcription and LLM errors do not invent an answer or cause otherwise
  successful delivery feedback to be discarded. If delivery extraction fails
  in adaptive mode, content feedback may still be available. If the local
  model is disabled, the curated interviewer is available. The system does
  not automatically send anything to a cloud LLM.
- Turn-based: after an answered recording finishes processing, it produces
  feedback and the suggested follow-up, rather than performing live streaming
  conversation. A whole-recording transcription is an extra computation.
- Transcripts and suggestions may be inaccurate and are not grades, confidence
  labels or employment assessments. Human review remains necessary.

### Additional tests

Run `python -m unittest discover -s tests -p 'test_*.py'` and build the
frontend. With Playwright installed, run `python tests/ui_adaptive_smoke.py`.
The browser smoke test uses a mock API; the local transport test uses a
loopback stub. Full testing with actual Ollama, Whisper, PostgreSQL and saved
delivery artifacts requires the local installation.

### Live conversational interviewer (original ConfiCoach branding)

The studio uses the original sky-blue/navy palette, Urbanist typography, and
ConfiCoach audio-wave logo. It now stays in one interview room: a female
interviewer portrait, a small local self-camera preview, the current question
as a caption, and controls. The portrait is static (not lip-synced animation).

1. Choose Mock interview or Viva practice, select Adaptive AI, enter a topic,
   difficulty, and question count. The existing Ollama and Whisper services
   produce the question plan and transcript-based follow-ups.
2. Choose **Live camera and microphone** or **Upload an audio or video answer**.
   Consent once to submitting each answer automatically. In live mode, approve
   camera/microphone permission; the small self-preview stays local throughout
   the call, and the microphone track is disabled while the interviewer speaks.
3. The browser selects a recognizable English female voice (for example,
   Microsoft Zira/Aria, Samantha or Google UK English Female, if installed).
   You can select and preview it before joining. Browser voice metadata does not
   specify gender, so selection uses recognized voice names, not pitch or an
   assumed default. If no recognized voice is available, the app does not play
   an arbitrary potentially male voice; it displays the question and explains
   how to install a female voice. If autoplay is blocked, use Replay question.
4. When speech successfully ends, answer recording starts automatically. Say
   your answer, then click Finish answer (at least 10 seconds). Optional silence
   detection can finish after four seconds of quiet following detected speech;
   it is approximate, and manual Finish remains available. Each recording is
   limited to three minutes. The clip is submitted automatically after Finish,
   not live-streamed. Use Discard answer to discard before submission.
5. In upload mode, select a video or audio recording for the current question
   and it is submitted immediately under the setup consent. Audio-only
   recordings (WAV, MP3, M4A, AAC, FLAC, OGG, WMA) use the existing audio model
   and transcription. Facial/posture/fusion results are unavailable for
   audio-only media; no fake video is generated. Video answers preserve the
   established multimodal pipeline. Free practice still allows a video plus
   optional separate audio as before.
6. The room displays analysis progress and automatically asks a relevant
   follow-up or the next planned question after completion. End call is
   available; review completed answers after the call or in History & progress.

Use localhost/HTTPS for device access, with an installed English female system
voice. This upgrade does not retrain the existing models. Full inference with
your own hardware, trained artifacts, PostgreSQL, Whisper and Ollama must be
tested locally. Automated browser tests use mocked API/voice and fake devices.

### Actionable coaching and exercises

The report displays plain-language observations first, with one recommended
focus and up to two other goals. Each goal explains the measured behavior,
suggests a practical adjustment, provides a short guided exercise with a
timer, and states a realistic target for the next comparable recording.
Click a review timestamp to replay the corresponding interval. Technical
details (including existing fixed fusion weights, class scores, raw feature
measurements, baseline comparisons, and global feature importance) remain
available under **Technical measurements & feature contributions**.

The file modules/coaching/report.py contains direction-specific, transparent
review rules. They use reliable measured windows, not model feature
importance, to determine recommendations. Head yaw/pitch variability can
trigger a head-position drill; camera-relative gaze measures can trigger
a gaze drill. The system does not count repeated eye or head movements,
diagnose anxiety, or claim gaze or posture reveals confidence. Natural
movement and individual preferences are respected. Different measures
related to the same practice goal are grouped to avoid repetitive advice.

- Prefer the user's personal baseline when available, with at least three
  valid baseline windows and at least half the baseline coverage valid.
- Without a baseline, illustrative starter review triggers can still produce
  useful prompts for interpretable features. For example: speaking pace
  at least 180 or at most 95 WPM, detected fillers at 5/min or more, estimated
  camera-facing gaze ratio at 45% or less, head yaw variation at 12 degrees
  or more, or head pitch variation at 10 degrees or more. These are adjustable
  prototype thresholds, not validated norms, severity ratings or
  recommendations that everyone must meet.
- Gaze variability, relative body movement, and vocal pitch/energy variation
  are interpreted against a comparable personal baseline, not an assumed
  universal target. Current measurements require at least half their windows
  to be usable; missing data produce no negative coaching claims.
- Localized flagged windows are described as review moments, not generalized
  as persistent behaviors. Overlapping qualifying windows are merged.
- Audio-only practice receives only supported audio coaching; it is not given
  fabricated visual scores. Existing recordings retain their saved reports;
  record/analyze another answer to receive the full new coaching logic.

No model retraining, additional Python package, schema migration or external
LLM is needed solely for this coaching upgrade. The exercise timer is local
to the report and does not claim to measure exercise completion or progress.
Use a new recording under comparable conditions to assess change. Test
these editable thresholds against your FYP human-rated data before making
claims about validated coaching effectiveness.

## Light and dark appearance
Use the sun/moon button at the top right of the authentication screens or
workspace header. The app starts in its original light palette and remembers
your choice in this browser (when local storage is available). Both themes
retain the ConfiCoach logo, sky-blue actions, recording/upload flow, adaptive
interviewer and coaching/technical reports. This setting does not modify model
outputs, account data, or the database and requires no additional dependency.

## Frontend polish

The Overview now places the latest completed-answer goal, actual saved
session trends, personal baseline status and practice entry points together.
Trend bars compare recent answers from the same practice mode and show measured
values rather than synthetic confidence scores. Opening a bar shows its report.
The session review starts with usable behavioral measurements and changes from
the personal baseline (where available), followed by the prioritized coaching
goal, exercise, recording/timeline and expandable technical contributions.
Unavailable measurements are not displayed as zero. The interview remains one
room with question, answer and analysis status. Browser voice availability,
question generation, recording and analysis behave as in the previous upgrade.

The original logo, branding, light/dark settings and model pipeline are
unchanged by this frontend-only polish. No extra dependencies or schema changes
are required over the previous light/dark build. To rebuild, run
`npm install` and `npm run dev` in `frontend` (with your existing backend
running). The production bundle is built with `npm run build`.

## Choose an interviewer

In Practice studio, select the female or male interviewer before starting a
guided session. The matching original portrait and browser speech voice are
used for every planned and follow-up question. The available English voices
depend on the operating system/browser (for example Microsoft Zira or David
on Windows). Recognized names are filtered by the selected profile because
the Web Speech API does not expose voice gender metadata. If no recognized
matching voice is available, questions remain readable and recording/upload
continues; the app never silently chooses the opposite voice. Preview a voice
or install a compatible voice before starting. No new backend dependency or
model is required.

## Supportive confidence outlook

The ordinary session review translates the existing experimental model class
into a non-judgmental practice label: Low = Building confidence,
Medium = Developing confidence, High = Steady delivery. Every label is shown
with the same neutral blue style and supportive next-step wording. The
original class and numerical scores remain unchanged and available under
expandable Model details. A missing/unsupported result is reported as
unavailable, never as Low. The summary clearly identifies the result as an
experimental estimate of observed delivery rather than a validated assessment
of internal confidence. No new thresholds, model training, or score changes
are introduced by this UI translation.

## Pakistani student external evaluation

For a separate, local evaluation of the existing confidence models using your
Pakistani English-speaking student recordings, see
[docs/PAKISTANI_STUDENT_EVALUATION.md](docs/PAKISTANI_STUDENT_EVALUATION.md).
The offline `python -m modules.evaluation` pipeline checks participant splits,
runs saved inference, and reports class metrics, continuous audio rating
error, word error rate, behavior-specific coaching agreement and missing
prediction coverage. It does not retrain the models or alter the app, and
stores private inputs/reports in ignored local folders.

### Actual paired Pakistani student protocol

Use [the paired protocol guide](docs/PAIRED_PAKISTANI_PROTOCOL.md) for the
two-minute unrated baseline, five-minute interview, four fixed questions
and three overall 1–3 human raters. The existing general evaluation mode is
retained. Select strict mode using `--protocol paired-interview`.
