-- Runs once on first Postgres start. The upstream DB "events" is created by POSTGRES_DB.
-- Tripwire schema itself lives in scoring-service/migrations and is applied by the scorer on startup.
CREATE DATABASE tripwire;
