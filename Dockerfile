FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 STORAGE_DIR=/data/storage COOKIE_SECURE=true
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY alembic.ini .
COPY app app
COPY migrations migrations
COPY entrypoint.sh .
RUN useradd -m -u 10001 app && mkdir -p /data/storage && chown -R app /data /app && chmod +x /app/entrypoint.sh
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import os,urllib.request as u; u.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT','8000'))"
# migrations run on start (fine for ONE instance; run them as a separate release step before scaling out)
CMD ["/app/entrypoint.sh"]
