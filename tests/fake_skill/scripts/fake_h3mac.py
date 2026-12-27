"""Test double of the skill's h3mac.py: `caps`, `check` and `run manifest.json [--confirmed] [--profile P]` with
the real files (out/<id>.<ext>, out/results.json) and the real progress line format, but no engine. Media come
from $H3_FAKE_MEDIA (clip.mp4, line.wav, pic.png). Standard library only.

Prompt words switch behaviour: SKIPME (skipped with a reason), FAILME (engine error), WARNME (a warning),
SLOW (runs until SIGTERM, then writes results.json the way h3mac does), NORESULT (exits 3 without results.json),
HALT (dies like a SIGKILL after marking the job running).
$H3_FAKE_RUNS: each `run` appends a line to that file (to count spawns).
$H3_FAKE_BUSY: while that file exists, `run` exits like h3mac does when another batch holds run.lock.
$H3_FAKE_OFF: comma-separated types that caps reports off.
"""
import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path

EXT = {"video": ".mp4", "tts": ".wav", "image": ".png"}
MEDIA = {"video": "clip.mp4", "tts": "line.wav", "image": "pic.png"}
# the skill's h3run.FIELDS: it refuses a manifest with any other field in a job
FIELDS = ("id", "type", "prompt", "inputs", "aspect", "size", "mode", "first", "last", "from_clip", "extend", "extend_from",
          "drive_audio", "seconds", "resolution", "intensity", "fast", "quick", "model_set", "voices", "lead_in", "pronounce",
          "seed", "timeout")


def caps():
    off = {t for t in os.environ.get("H3_FAKE_OFF", "").split(",") if t}
    types = {}
    for t in ("video", "image", "tts", "drive_audio"):
        types[t] = {"ok": t not in off}
        if t in off:
            types[t]["reason"] = f"fake: {t} is off"
    print(json.dumps({"skill": "fake", "engine": "fake-engine", "engine_pin": "fake-engine", "fast_path": True,
                      "types": types, "job_fields": FIELDS}, indent=1))


def run(manifest, profile):
    if os.environ.get("H3_FAKE_RUNS"):
        with open(os.environ["H3_FAKE_RUNS"], "a") as f:
            f.write("run\n")
    busy = os.environ.get("H3_FAKE_BUSY")
    if busy and Path(busy).exists():
        sys.exit("❌ 這台 Mac 已經有一批在跑（run.lock）：24 GB 一次只能跑一段，等它做完")
    base = Path(manifest).parent
    m = json.loads(Path(manifest).read_text(encoding="utf-8"))
    strange = [f"{j['id']}：不認得欄位 {k}" for j in m["jobs"] for k in j if k not in FIELDS]
    if strange:
        sys.exit("manifest 有問題，沒有開機：\n- " + "\n- ".join(strange))
    out = base / "out"
    out.mkdir(exist_ok=True)
    res = {}
    seen = {"profile": profile, "jobs": m["jobs"], "pythonpath": os.environ.get("PYTHONPATH"),
            "virtual_env": os.environ.get("VIRTUAL_ENV")}
    (out / "received.json").write_text(json.dumps(seen, ensure_ascii=False, indent=1), encoding="utf-8")

    def save():
        (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    for j in m["jobs"]:
        jid, t, prompt = j["id"], j["type"], j.get("prompt", "")
        files = list(j.get("inputs") or []) + list(j.get("voices") or [])
        files += [j[k] for k in ("first", "last", "drive_audio") if j.get(k)]
        missing = [f for f in files if not (base / f).is_file()]
        if missing:
            res[jid] = {"type": t, "status": "skipped", "reason": f"inputs：{missing[0]} 找不到"}
            continue
        if "SKIPME" in prompt:
            res[jid] = {"type": t, "status": "skipped", "reason": "fake skip reason"}
            continue
        if "NORESULT" in prompt:
            print("engine crashed before results", flush=True)
            sys.exit(3)
        print(f"▶ {jid}：fake {t}、seed {j.get('seed')}，估計 1 分鐘", flush=True)
        res[jid] = {"type": t, "status": "running"}
        save()
        if "HALT" in prompt:
            os._exit(9)
        if "SLOW" in prompt:
            def stop(signum, frame):
                res[jid] = {"type": t, "status": "error", "error": "中斷（SIGTERM）：引擎已停止，這一段沒有完成"}
                save()
                print("⏹ 中止（SIGTERM）", flush=True)
                sys.exit(130)
            signal.signal(signal.SIGTERM, stop)
            k = 0
            while True:
                k += 1
                print(f"…0.0 分鐘　正在做：{jid}（step {k % 5 + 1}/5  0.1s）", flush=True)
                time.sleep(0.1)
        for k in (1, 2, 3):
            print(f"…0.0 分鐘　正在做：{jid}（step {k}/3  0.0{k}s  eta 1s）", flush=True)
        if "FAILME" in prompt:
            res[jid] = {"type": t, "status": "error", "error": "引擎結束碼 1：fake engine failure"}
            continue
        dst = out / f"{jid}{EXT[t]}"
        shutil.copyfile(Path(os.environ["H3_FAKE_MEDIA"]) / MEDIA[t], dst)
        work = base / ".h3mac"                       # the real runner leaves the engine's raw output and log here
        work.mkdir(exist_ok=True)
        shutil.copyfile(dst, work / dst.name)
        (work / f"{jid}.log").write_text("engine log\n")
        res[jid] = {"type": t, "status": "done", "file": dst.name, "seed": j.get("seed"), "seconds_used": 0.1,
                    "engine": "minimax-h3-mac@fake"}
        if t == "video":
            res[jid]["path"] = "quick" if j.get("quick") else "fast" if j.get("mode") == "text" else "standard"
        if "WARNME" in prompt:
            res[jid]["warning"] = "fake warning"
    save()
    print("這一批做完了", flush=True)


def main():
    cmd = sys.argv[1]
    if cmd == "caps":
        caps()
    elif cmd == "check":
        print("✅ fake skill check")
    elif cmd == "run":
        profile = sys.argv[sys.argv.index("--profile") + 1] if "--profile" in sys.argv else "preview"
        try:
            run(sys.argv[2], profile)
        except KeyboardInterrupt:
            sys.exit(130)
    else:
        sys.exit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
