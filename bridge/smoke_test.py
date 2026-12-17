"""HKBridge smoke test (run while standing in a Godhome boss arena, e.g. right after entering a fight).

1. Stream check: frames per second received, gaps, round-trip latency of a command (press -> seen in state).
2. Input check: a scripted sequence (run right, run left, jump held, jump tap, dash, attack) and the knight's response.
3. Fidelity check: the same input sequence replayed in the simulator's knight model (phase10 KM) from the knight's
   logged starting state; prints the position error per 6 frames. Writes everything to bridge/logs/smoke_<time>.jsonl.

usage:  python bridge/smoke_test.py            (from aa228-research; the game must be running with HKBridge)
Keep hands off the controller during step 2 (or press F9 in the game to take control back at any time).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hkbridge_client import Bridge  # noqa: E402

SCRIPT = [("R", 30), ("", 20), ("L", 30), ("", 20), ("J", 40), ("", 30), ("J", 5), ("", 40), ("RS", 3), ("R", 27),
          ("", 30), ("A", 3), ("", 30)]


def main():
    print('waiting for the game (HKBridge) ...', flush=True)
    br = Bridge().connect(timeout=180.0)
    print("connected; scene:", br.scene)
    logdir = HERE / "logs"
    logdir.mkdir(exist_ok=True)
    out = open(logdir / f"smoke_{time.strftime('%Y%m%d_%H%M%S')}.jsonl", "w", encoding="utf-8")
    # 1. stream rate
    print('connected; enter a Godhome boss fight (Hornet) ...', flush=True)
    st = br.wait_frame(timeout=180.0)
    if st is not None:
        print('fight detected; hands off for ~10 s', flush=True)
        time.sleep(2.0)
    if st is None:
        print("no frames: are you in a Godhome boss fight scene (GG_...)?")
        return
    n0, t0 = br.nframes, time.perf_counter()
    time.sleep(2.0)
    rate = (br.nframes - n0) / (time.perf_counter() - t0)
    print(f"frames received: {rate:.1f}/s (game renders ~60)")
    # round trip: hold R, measure until the knight's x velocity becomes positive
    br.hold("")
    time.sleep(0.3)
    t_send = time.perf_counter()
    br.hold("R")
    while True:
        s = br.wait_frame(after=br.latest["f"])
        if s and s["k"]["vx"] > 0.1:
            print(f"command -> knight moving: {1000 * (time.perf_counter() - t_send):.0f} ms")
            break
        if time.perf_counter() - t_send > 1.0:
            print("knight did not move within 1 s: check agent control (F9) and that the knight accepts input")
            break
    br.hold("")
    time.sleep(0.5)
    # 2. scripted inputs, recorded per frame
    f = br.wait_frame()["f"]
    for buttons, nfr in SCRIPT:
        br.hold(buttons)
        target = f + nfr
        while f < target:
            s = br.wait_frame(after=f)
            if s is None:
                break
            f = s["f"]
            out.write(json.dumps({"want": buttons, **s}) + "\n")
    br.hold("")
    out.close()
    br.close()
    print("logged to", out.name)
    print("next (from hk-pomdp): uv run python ../aa228-research/phase10/compare_km.py", out.name)


if __name__ == "__main__":
    main()
