# Build context is the repo root (docker-compose.yml): the scorer imports tripwire_features/
# and training/ (the calibrator is pickled as training.models.Calibrator).
# .dockerignore keeps data/ and artifacts/ out of the context; only named dirs are copied.
FROM python:3.13-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY scoring-service/requirements.txt scoring-service/requirements.txt
RUN pip install --no-cache-dir -r scoring-service/requirements.txt

COPY tripwire_features/ tripwire_features/
COPY training/ training/
COPY monitoring/ monitoring/
COPY fixtures/ fixtures/
COPY scoring-service/ scoring-service/
ENV PYTHONPATH=/app:/app/scoring-service PYTHONUNBUFFERED=1

# Fixture model from synthetic data only (not IEEE-CIS): a clean clone can start without artifacts/.
RUN python -m training.fixture_model --out /opt/tripwire/fixture-model \
    && python -m training.fixture_model --out /opt/tripwire/fixture-challenger --drop-identity && rm -rf fixtures

# Host files may be 0600 and COPY keeps the mode: make code + model readable for the non-root user.
RUN chmod -R a+rX /app /opt/tripwire && useradd --system --uid 10001 tripwire
USER tripwire
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
