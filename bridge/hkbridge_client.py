"""Python side of the HKBridge mod (bridge/HKBridge): receive the game state every rendered frame, send held buttons.

    from hkbridge_client import Bridge
    br = Bridge().connect()             # game must be running with the HKBridge mod
    st = br.wait_frame()                # newest state dict (see HKBridge.cs for fields)
    br.hold("R")                        # hold right (letters: L R U D J A S=dash C F Q)
    br.hold("")                         # release everything

Held buttons must be re-sent at least every 0.25 s (the mod releases stale commands); hold() keeps a sender thread
re-sending the current set every 50 ms, so a crashed agent lets go of the controls.
"""
from __future__ import annotations

import json
import socket
import threading
import time


class Bridge:
    def __init__(self, host="127.0.0.1", port=47228):
        self.addr = (host, port)
        self.sock = None
        self.latest = None
        self.latest_recv = 0.0
        self.nframes = 0
        self.scene = None
        self.events = []
        self.cond = threading.Condition()
        self._buttons = ""
        self._seq = 0
        self._alive = False
        self._lock = threading.Lock()

    def connect(self, timeout=10.0):
        t0 = time.time()
        while True:
            try:
                self.sock = socket.create_connection(self.addr, timeout=2.0)
                break
            except OSError:
                if time.time() - t0 > timeout:
                    raise
                time.sleep(0.2)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(None)
        self._alive = True
        threading.Thread(target=self._reader, daemon=True).start()
        threading.Thread(target=self._sender, daemon=True).start()
        return self

    def close(self):
        self.hold("")
        time.sleep(0.06)
        self._alive = False
        try:
            self.sock.close()
        except OSError:
            pass

    # ------------------------------------------------------------------------------------------------------------
    def _reader(self):
        f = self.sock.makefile("r", encoding="utf-8", newline="\n")
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            with self.cond:
                if "scene" in d and "f" not in d:
                    self.scene = d
                elif "f" in d:
                    self.latest = d
                    self.latest_recv = time.perf_counter()
                    self.nframes += 1
                    if "ev" in d:
                        self.events.extend(d["ev"])
                self.cond.notify_all()
        self._alive = False

    def _sender(self):
        while self._alive:
            self._send_current()
            time.sleep(0.05)

    def _send_current(self):
        with self._lock:
            self._seq += 1
            msg = f"B {self._seq} {self._buttons}\n".encode()
        try:
            self.sock.sendall(msg)
        except OSError:
            self._alive = False

    def hold(self, buttons: str):
        """Hold exactly these buttons (sent immediately, then refreshed every 50 ms)."""
        with self._lock:
            self._buttons = "".join(sorted(set(buttons.upper())))
        self._send_current()

    def wait_frame(self, after: int | None = None, timeout=1.0):
        """Block until a frame newer than `after` (frame number) arrives; return the newest state."""
        with self.cond:
            ok = self.cond.wait_for(lambda: self.latest is not None and (after is None or self.latest["f"] > after),
                                    timeout=timeout)
            return self.latest if ok else None
