-- Tripwire schema, copied verbatim from CONTRACTS.md section 4 (a test keeps them identical).
-- Applied once by the scorer on startup (db.apply_migrations, tracked in schema_migrations).
CREATE TABLE scores (
  id              bigserial PRIMARY KEY,
  event_id        uuid NOT NULL,
  transaction_id  bigint NOT NULL,
  model_version   text NOT NULL,
  role            text NOT NULL CHECK (role IN ('champion', 'challenger')),
  score_raw       double precision NOT NULL,
  score_cal       double precision NOT NULL,
  decision        text NOT NULL CHECK (decision IN ('clear', 'review')),
  inference_ms    double precision NOT NULL,   -- model only
  e2e_ms          double precision,            -- replayer POST -> score row
  scored_at       timestamptz NOT NULL DEFAULT now(),
  UNIQUE (event_id, model_version)             -- ML-side idempotency
);

CREATE TABLE labels (
  transaction_id bigint PRIMARY KEY,
  label          smallint NOT NULL CHECK (label IN (0, 1)),
  matured_at     timestamptz NOT NULL          -- simulated delay
);

CREATE TABLE score_failures (
  event_id    uuid PRIMARY KEY,
  attempts    int NOT NULL,
  last_error  text NOT NULL,
  failed_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE drift_reports (
  id          bigserial PRIMARY KEY,
  window_end  timestamptz NOT NULL,
  feature     text NOT NULL,
  psi         double precision NOT NULL
);

CREATE TABLE decisions_log (
  id          bigserial PRIMARY KEY,
  rule        text NOT NULL,          -- psi_review | recall_review | rollback | promote
  detail      jsonb NOT NULL,
  created_at  timestamptz NOT NULL DEFAULT now()
);
