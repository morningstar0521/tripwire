# Reads the tripwire DB (+ group lag from Redis); imports no shared code, so the build context is ./dashboard.
FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py queries.py panels.py snapshot.py compat.py ./
# Host files may be 0600 and COPY keeps the mode: make them readable for the non-root user.
RUN chmod -R a+rX /app && useradd --system --uid 10001 tripwire
USER tripwire
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
