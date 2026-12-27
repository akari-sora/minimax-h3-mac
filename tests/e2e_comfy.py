"""End-to-end check in a real ComfyUI (frontend + server) with the fake skill: every example workflow is loaded
the way a user opens it, queued from the frontend, and must finish with the pack's outputs; then one failing job
must surface the skill's reason, and an interrupt must stop a running job.

    PYTHON=<ComfyUI's python> sh tests/boot_fake_comfy.sh <ComfyUI checkout> <work dir> 8199 &
    python tests/e2e_comfy.py http://127.0.0.1:8199              (needs playwright)
"""
import json
import os
import sys
import time
import urllib.request
import uuid
from pathlib import Path

WF = Path(__file__).resolve().parent.parent / "example_workflows"


def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def wait_new(base, before, timeout=120):
    t_end = time.time() + timeout
    while time.time() < t_end:
        hist = get(f"{base}/history")
        new = [k for k in hist if k not in before and hist[k].get("status", {}).get("completed") is not None]
        done = [k for k in new if hist[k]["status"].get("status_str") in ("success", "error")]
        if done:
            return hist[done[0]]
        time.sleep(0.5)
    raise TimeoutError("no finished prompt")


def queue_from_frontend(page, graph):
    graph = dict(graph, id=str(uuid.uuid4()))   # the frontend reopens an already-open workflow id unchanged
    page.evaluate("async (g) => { await window.app.loadGraphData(g); await window.app.queuePrompt(0, 1); }", graph)


T2V_WIDGETS = ["prompt", "seconds", "resolution", "aspect", "profile", "seed", "control_after_generate", "recipe"]


def set_widget(node, name, value):
    """The frontend loads widgets_values_named when present (newer files), widgets_values otherwise."""
    node["widgets_values"][T2V_WIDGETS.index(name)] = value
    if "widgets_values_named" in node:
        node["widgets_values_named"][name] = value


def set_prompt(node, text):
    set_widget(node, "prompt", text)


def main():
    from playwright.sync_api import sync_playwright
    base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8199"
    failures = []
    with sync_playwright() as p:
        exe = os.environ.get("PLAYWRIGHT_CHROMIUM")
        b = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        page = b.new_page(viewport={"width": 1400, "height": 900})
        page.goto(base)
        page.wait_for_function("window.app && window.app.graph", timeout=60000)
        for f in sorted(WF.glob("*.json")):
            graph = json.loads(f.read_text(encoding="utf-8"))
            before = set(get(f"{base}/history"))
            t0 = time.time()
            queue_from_frontend(page, graph)
            h = wait_new(base, before)
            st = h["status"]["status_str"]
            outs = {nid: sorted(o) for nid, o in h.get("outputs", {}).items()}
            ok = st == "success" and outs
            print(f"{'OK ' if ok else 'BAD'} {f.name}: {st} in {time.time() - t0:.1f} s, outputs {outs}")
            if not ok:
                failures.append(f.name)
                print(json.dumps(h["status"], ensure_ascii=False)[:1500])

        # the skill's skip reason reaches the user as the node error
        graph = json.loads((WF / "h3_text_to_video.json").read_text(encoding="utf-8"))
        node = next(n for n in graph["nodes"] if n["type"] == "H3MacTextToVideo")
        set_prompt(node, "SKIPME please")
        before = set(get(f"{base}/history"))
        queue_from_frontend(page, graph)
        h = wait_new(base, before)
        msgs = json.dumps(h["status"].get("messages"), ensure_ascii=False)
        ok = h["status"]["status_str"] == "error" and "fake skip reason" in msgs
        print(f"{'OK ' if ok else 'BAD'} skipped job shows the skill's reason")
        if not ok:
            failures.append("skip reason")
            print(msgs[:1500])

        # pictures must be connected from picture_1 up: picture_2 alone is refused before anything runs
        igraph = json.loads((WF / "h3_image.json").read_text(encoding="utf-8"))
        edit = [n for n in igraph["nodes"] if n["type"] == "H3MacImage"][1]
        names = [i["name"] for i in edit["inputs"]]
        p1, p2 = names.index("picture_1"), names.index("picture_2")
        link_id = edit["inputs"][p1]["link"]
        edit["inputs"][p1]["link"], edit["inputs"][p2]["link"] = None, link_id
        for link in igraph["links"]:
            if link[0] == link_id:
                link[4] = p2
        before = set(get(f"{base}/history"))
        queue_from_frontend(page, igraph)
        h = wait_new(base, before)
        msgs = json.dumps(h["status"].get("messages"), ensure_ascii=False)
        ok = h["status"]["status_str"] == "error" and "from picture_1 up" in msgs
        print(f"{'OK ' if ok else 'BAD'} a picture gap is refused")
        if not ok:
            failures.append("picture gap")
            print(msgs[:1500])

        # a canvas over the Mac limit is refused in English before anything runs
        wide = json.loads((WF / "h3_text_to_video.json").read_text(encoding="utf-8"))
        wnode = next(n for n in wide["nodes"] if n["type"] == "H3MacTextToVideo")
        set_widget(wnode, "resolution", "720P")
        set_widget(wnode, "aspect", "21:9")
        before = set(get(f"{base}/history"))
        queue_from_frontend(page, wide)
        h = wait_new(base, before)
        msgs = json.dumps(h["status"].get("messages"), ensure_ascii=False)
        ok = h["status"]["status_str"] == "error" and "canvas limit" in msgs
        print(f"{'OK ' if ok else 'BAD'} 720P at 21:9 is refused")
        if not ok:
            failures.append("canvas")
            print(msgs[:1500])

        # the recipe reaches the skill, a clip it does not make is refused, and a workflow saved without the input still runs
        def t2v_run(seed, change, saved_before=False):
            g = json.loads((WF / "h3_text_to_video.json").read_text(encoding="utf-8"))
            n = next(n for n in g["nodes"] if n["type"] == "H3MacTextToVideo")
            for name, value in dict(change, seed=seed).items():   # a new seed: ComfyUI does not run the same job again
                set_widget(n, name, value)
            if saved_before:
                n["inputs"] = [i for i in n["inputs"] if i["name"] != "recipe"]
                n["widgets_values"].pop(T2V_WIDGETS.index("recipe"))
                n.get("widgets_values_named", {}).pop("recipe", None)
            before = set(get(f"{base}/history"))
            queue_from_frontend(page, g)
            h = wait_new(base, before)
            if h["status"]["status_str"] == "error":
                return json.dumps(h["status"].get("messages"), ensure_ascii=False)
            clip = next(o["images"][0] for o in h["outputs"].values() if "images" in o)
            jobs = get(f"{base}/view?type=output&filename=received.json&subfolder={clip['subfolder']}")["jobs"]
            return get(f"{base}/view?type=output&filename=results.json&subfolder={clip['subfolder']}")["clip"]["path"], jobs[0]

        for what, got, ok in (
                ("quick reaches the skill", t2v_run(101, {"recipe": "quick"}),
                 lambda r: r[0] == "quick" and r[1].get("quick") is True),
                ("clean faces sends no quick", t2v_run(102, {}), lambda r: r[0] == "fast" and "quick" not in r[1]),
                ("a workflow saved without the recipe runs", t2v_run(103, {}, saved_before=True),
                 lambda r: r[0] == "fast" and "quick" not in r[1]),
                ("quick for 10 s is refused", t2v_run(104, {"recipe": "quick", "seconds": 10}),
                 lambda r: "quick makes 5 s" in r)):
            good = ok(got)
            print(f"{'OK ' if good else 'BAD'} {what}")
            if not good:
                failures.append(what)
                print(str(got)[:1500])

        # an interrupt stops a running job (the fake runs until SIGTERM)
        set_prompt(node, "SLOW run")
        before = set(get(f"{base}/history"))
        queue_from_frontend(page, graph)
        time.sleep(2.0)
        t0 = time.time()
        post(f"{base}/interrupt", {})
        h = wait_new(base, before, timeout=90)
        msgs = json.dumps(h["status"].get("messages"), ensure_ascii=False)
        ok = h["status"]["status_str"] == "error" and "interrupted" in msgs.lower()
        print(f"{'OK ' if ok else 'BAD'} interrupt stopped the job in {time.time() - t0:.1f} s")
        if not ok:
            failures.append("interrupt")
            print(msgs[:1500])
        b.close()
    if failures:
        sys.exit(f"FAILED: {', '.join(failures)}")
    print("all passed")


if __name__ == "__main__":
    main()
