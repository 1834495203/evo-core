"""Lightweight auto-reconnecting SSH port-forwarder using Paramiko."""

from __future__ import annotations

import argparse
from pathlib import Path
import select
import socketserver
import threading
import time

import paramiko


def _forward(local_port: int, ssh_host: str, ssh_port: int, user: str, password: str, remote_host: str, remote_port: int) -> None:
    lock = threading.Lock()
    client_box: list[paramiko.SSHClient | None] = [None]

    def _get_transport() -> paramiko.Transport:
        with lock:
            c = client_box[0]
            tr = c.get_transport() if c else None
            if tr is not None and tr.is_active():
                return tr
            if c is not None:
                try:
                    c.close()
                except Exception:
                    pass
            nc = paramiko.SSHClient()
            nc.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            nc.connect(ssh_host, port=ssh_port, username=user, password=password, timeout=20)
            tr = nc.get_transport()
            assert tr is not None
            tr.set_keepalive(30)
            client_box[0] = nc
            return tr

    _get_transport()

    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            try:
                tr = _get_transport()
                chan = tr.open_channel("direct-tcpip", (remote_host, remote_port), self.request.getpeername())
            except Exception:
                return
            try:
                while True:
                    r, _, _ = select.select([self.request, chan], [], [], 30.0)
                    if self.request in r:
                        data = self.request.recv(32768)
                        if not data:
                            break
                        chan.sendall(data)
                    if chan in r:
                        data = chan.recv(32768)
                        if not data:
                            break
                        self.request.sendall(data)
            finally:
                chan.close()

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    with Server(("127.0.0.1", local_port), Handler) as srv:
        print(f"SSH tunnel listening on 127.0.0.1:{local_port} -> {ssh_host}:{ssh_port} ({remote_host}:{remote_port})", flush=True)
        srv.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, default=22)
    ap.add_argument("--user", default="root")
    ap.add_argument("--password-file", required=True)
    ap.add_argument("--local-port", type=int, default=9000)
    ap.add_argument("--remote-port", type=int, default=9000)
    args = ap.parse_args()
    pwd = Path(args.password_file).read_text(encoding="utf-8-sig").strip()
    while True:
        try:
            _forward(args.local_port, args.host, args.port, args.user, pwd, "127.0.0.1", args.remote_port)
        except Exception as exc:
            print(f"Tunnel error: {exc}; reconnecting in 3s...", flush=True)
            time.sleep(3)


if __name__ == "__main__":
    main()
