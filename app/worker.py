"""Standalone worker:  python -m app.worker   (use with JOB_RUNNER=external on the API process)"""
import threading

from . import jobs
from .main import create_app

if __name__ == "__main__":
    jobs.worker_loop(create_app(), threading.Event())
