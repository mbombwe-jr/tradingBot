"""Docker healthcheck: the engine loop must have written its heartbeat recently."""
import os
import sys
import time

path = os.getenv("HEARTBEAT_FILE", "/tmp/bot.heartbeat")
try:
    sys.exit(0 if time.time() - os.path.getmtime(path) < 60 else 1)
except OSError:
    sys.exit(1)
