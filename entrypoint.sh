#!/bin/sh
# Hosts mount persistent disks owned by root. Fix ownership, then drop to the unprivileged user.
set -e
STORAGE="${STORAGE_DIR:-/data/storage}"
mkdir -p "$STORAGE"
RUN='python -m alembic upgrade head && exec uvicorn app.main:create_app --factory --host 0.0.0.0 --port ${PORT:-8000}'
if [ "$(id -u)" = "0" ]; then
  chown -R app:app "$STORAGE"
  exec runuser -u app -- sh -c "$RUN"
fi
exec sh -c "$RUN"
