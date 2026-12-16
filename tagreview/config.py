"""Paths and dates shared by the tools, the agent and the measurement scripts."""

from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / 'data' / 'companies.db'
PROFILES_PATH = ROOT / 'data' / 'live_profiles.json'
QUEUE_PATH = ROOT / 'review_queue.jsonl'
RUNS_DIR = ROOT / 'runs' / 'demo2'

# The day the data describes (data/build.py REF_DATE). The agent is told it is today, so "older than 12 months"
# means the same thing on every run.
SNAPSHOT_DATE = date(2026, 12, 1)
