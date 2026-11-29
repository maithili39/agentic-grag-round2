"""Block until TigerGraph answers (used by build.sh after starting the container)."""
from __future__ import annotations

import sys
import time

import requests

from agentic.config import TigerGraphSettings


def main(timeout_s: float = 600) -> None:
    s = TigerGraphSettings.from_env()
    url = f"{s.host}:{s.port}/api/ping" if not s.secret else f"{s.host}/api/ping"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if requests.get(url, timeout=5).ok:
                print("TigerGraph is up")
                return
        except requests.RequestException:
            pass
        time.sleep(5)
    sys.exit(f"TigerGraph did not answer at {url} within {timeout_s:.0f}s")


if __name__ == "__main__":
    main()
