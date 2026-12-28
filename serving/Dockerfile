# --- Base image -------------------------------------------------------------
# Same Python version as the venv the model was trained in (3.14). "slim" = a small
# Debian image without compilers and docs: smaller download, fewer security issues.
FROM python:3.14-slim

# Don't write .pyc files; print logs immediately instead of buffering them
# (otherwise `docker logs` can look empty while the app is running).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# --- Dependencies first, code second ---------------------------------------
# Docker builds in layers and reuses (caches) every layer whose inputs didn't change.
# Dependencies change rarely, code often. Copying requirements.txt alone first means
# editing app.py only rebuilds the last layers, not the slow `pip install`.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py serving/app.py

# --- Run as a normal user, not root -----------------------------------------
# If someone ever exploited the app, they'd get an unprivileged user, not root.
RUN useradd --create-home appuser
USER appuser

# Documentation of the port the app listens on (doesn't publish it by itself).
EXPOSE 8000

# 0.0.0.0 = listen on all network interfaces of the container. With 127.0.0.1 the
# app would only accept connections from INSIDE the container, so even with the port
# published, your Mac couldn't reach it.
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
