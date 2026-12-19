CREATE TABLE IF NOT EXISTS users (
  id BIGSERIAL PRIMARY KEY,
  full_name TEXT NOT NULL,
  email TEXT NOT NULL UNIQUE,            -- always stored lowercase
  password_hash TEXT NOT NULL,
  practice_goal TEXT NOT NULL DEFAULT 'interview',
  email_verified BOOLEAN NOT NULL DEFAULT FALSE,
  failed_attempts INT NOT NULL DEFAULT 0,
  locked_until TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS email_tokens (
  token_hash TEXT PRIMARY KEY,
  user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  expires_at TIMESTAMPTZ NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
  token_hash TEXT PRIMARY KEY,
  user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  expires_at TIMESTAMPTZ NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS sessions_user_idx ON sessions(user_id);

ALTER TABLE users ADD COLUMN IF NOT EXISTS practice_goal TEXT NOT NULL DEFAULT 'interview';

CREATE TABLE IF NOT EXISTS password_resets (
  token_hash TEXT PRIMARY KEY,
  user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  expires_at TIMESTAMPTZ NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS analysis_sessions (
 id UUID PRIMARY KEY,
 user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
 session_type TEXT NOT NULL CHECK (session_type IN ('baseline','interview','presentation','viva','general')),
 status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued','processing','completed','failed')),
 video_path TEXT NOT NULL,
 audio_path TEXT,
 consent BOOLEAN NOT NULL,
 result JSONB,
 error TEXT,
 created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 completed_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS analysis_sessions_user_idx ON analysis_sessions(user_id,created_at DESC);

-- Idempotent guided-practice and baseline linkage migration.
ALTER TABLE analysis_sessions ADD COLUMN IF NOT EXISTS baseline_session_id UUID REFERENCES analysis_sessions(id) ON DELETE SET NULL;
ALTER TABLE analysis_sessions ADD COLUMN IF NOT EXISTS practice_run_id UUID;
ALTER TABLE analysis_sessions ADD COLUMN IF NOT EXISTS question_id TEXT;
ALTER TABLE analysis_sessions ADD COLUMN IF NOT EXISTS question_text TEXT;


-- Local adaptive interview plans and server-validated generated questions.
CREATE TABLE IF NOT EXISTS adaptive_practice_runs (
 id UUID PRIMARY KEY,
 user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
 mode TEXT NOT NULL,
 topic TEXT NOT NULL,
 difficulty TEXT NOT NULL,
 model TEXT NOT NULL,
 questions JSONB NOT NULL,
 created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS adaptive_practice_runs_user_idx ON adaptive_practice_runs(user_id,created_at DESC);
