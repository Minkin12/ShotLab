"""python -m tracker.web [--host 0.0.0.0] [--port 8000]"""
import argparse
import logging

import uvicorn

ap = argparse.ArgumentParser(prog="python -m tracker.web", description="ShotLab web app")
ap.add_argument("--host", default="0.0.0.0")
ap.add_argument("--port", type=int, default=8000)
args = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
uvicorn.run("tracker.web:create_app", factory=True, host=args.host, port=args.port, log_level="info")
