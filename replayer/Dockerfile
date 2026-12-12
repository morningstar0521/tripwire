# Build context is the repo root: the replayer imports tripwire_features/ (and training.prep
# to build the fixture data). .dockerignore keeps data/ and artifacts/ out of the context.
# Real IEEE-CIS data is mounted read-only at runtime (./data:/data:ro), never baked in.
FROM python:3.13-slim

WORKDIR /app
COPY replayer/requirements.txt replayer/requirements.txt
RUN pip install --no-cache-dir -r replayer/requirements.txt

COPY tripwire_features/ tripwire_features/
COPY training/ training/
COPY fixtures/ fixtures/
COPY replayer/replay.py replayer/replay.py
ENV PYTHONPATH=/app:/app/replayer PYTHONUNBUFFERED=1

# Synthetic fixture windows (not IEEE-CIS): a clean clone can replay without data/.
RUN python -m training.prep --raw fixtures/ieee_like --out /opt/tripwire/fixture-data && rm -rf fixtures

# Host files may be 0600 and COPY keeps the mode: make them readable for the non-root user.
RUN chmod -R a+rX /app /opt/tripwire && useradd --system --uid 10001 tripwire
USER tripwire
CMD ["python", "-m", "replay"]
