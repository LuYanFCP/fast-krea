import json
import os
import subprocess
import sys
import time

EXE = r"C:\Users\PC\repos\fast-krea\build\fast-krea.exe"
CWD = r"C:\Users\PC\repos\fast-krea"
PREFIX = "@@FK@@"

p = subprocess.Popen(
    [EXE, "--serve", "--model-dir", "models", "--fp8-attn"],
    cwd=CWD,
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    encoding="utf-8",
    errors="replace",
    bufsize=1,
)

def read_until(pred, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError("process exited: rc=%s" % p.poll())
        line = line.rstrip("\n")
        if line.startswith(PREFIX):
            msg = json.loads(line[len(PREFIX):])
            if pred(msg):
                return msg
        else:
            print("[log]", line)
    raise TimeoutError("timeout")

def send(obj):
    p.stdin.write(json.dumps(obj) + "\n")
    p.stdin.flush()

ready = read_until(lambda m: m.get("event") == "ready", timeout=180)
print("[ready]", ready)

send({"id": 1, "cmd": "ping"})
print("[ping]", read_until(lambda m: m.get("id") == 1, timeout=30))

send({"id": 2, "prompt": "a red fox sitting in fresh snow, golden hour", "out": "build/serve_a.png",
      "width": 512, "height": 512, "steps": 4, "seed": 7})
r = read_until(lambda m: m.get("id") == 2, timeout=300)
print("[gen1]", r)
assert r["ok"], r
assert os.path.isfile(os.path.join(CWD, "build/serve_a.png"))

send({"id": 3, "prompt": "a cat,  Japanese illustration", "out": "build/serve_b.png",
      "width": 640, "height": 480, "steps": 4, "seed": 99, "fp4_mode": "mixed"})
r = read_until(lambda m: m.get("id") == 3, timeout=300)
print("[gen2]", r)
assert r["ok"], r

send({"id": 4, "prompt": "", "out": "build/serve_c.png"})
r = read_until(lambda m: m.get("id") == 4, timeout=60)
print("[bad prompt]", r)
assert not r["ok"]

p.stdin.write("not json\n")
p.stdin.flush()
r = read_until(lambda m: m.get("id") is None, timeout=60)
print("[bad json]", r)

send({"id": 5, "cmd": "quit"})
print("[quit]", read_until(lambda m: m.get("id") == 5, timeout=30))
p.wait(timeout=60)
print("exit code:", p.returncode)
print("OK")
