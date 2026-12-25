"""Local client for the experiment service; call over SSH on the NUC."""
import argparse
import json
import os
from pathlib import Path
import socket
import time


def request(sock, op, session=None):
    sock.send(json.dumps({"op": op, "session": session, "sent": time.monotonic()}).encode())
    result = json.loads(sock.recv(4096))
    if not result["ok"]:
        raise SystemExit(result["reason"])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=("status", "start", "cancel"))
    args = parser.parse_args()
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.settimeout(1.0)
            sock.bind("")  # Linux assigns a unique abstract reply address.
            sock.connect(str(runtime / "hnuter-sysid" / "scene.sock"))
            result = request(sock, "status")
            if args.op != "status":
                result = request(sock, args.op, result["session"])
            print(json.dumps(result, indent=2))
    except OSError as exc:
        raise SystemExit(f"Scene service unavailable or response lost: {exc}. Query status.") from None


if __name__ == "__main__":
    main()
