"""Build example_workflows/*.json in the real ComfyUI frontend, so the files are exactly what the frontend saves.

    python tools/make_workflows.py http://127.0.0.1:8188     (a ComfyUI with this pack loaded; needs playwright)

Each workflow is a spec below: nodes (type, position, widget values by name) and links (from node, output slot ->
to node, input name). The frontend creates the nodes, sets the widgets, connects them and serializes the graph.
"""
import json
import os
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "example_workflows"

NOTE = ("MiniMax-H3 on this Mac (MLX). First run: queue the H3 Mac Check node; it prints the one command that "
        "installs the engine and models (about 205 GB of downloads). Prompt guide: references/prompt-guide.md in the skill.")

# Upstream's fox prompt with seed 43: the clip the engine's first-video page times (864x480, 5 s).
FOX = ("A luminous silver-white fox runs gracefully through an ancient enchanted autumn forest at blue hour, glowing "
       "fireflies spiral between moss-covered trees, golden leaves drift slowly through soft volumetric moonlight, "
       "cinematic low-angle tracking shot, shallow depth of field, exquisite detailed fur, magical realism, rich teal "
       "and amber color grading, smooth coherent natural motion, atmospheric and elegant, no text, no watermark")
FOX_PICTURE = ("A cinematic wide photograph of a luminous silver-white fox standing on a leaf-covered path in an "
               "ancient autumn forest at blue hour. The fox faces the camera at a three-quarter angle, ears up, bushy "
               "tail low. Moss-covered trees and ferns frame the path, golden leaves drift through shafts of soft "
               "moonlight, and a few fireflies glow between the trunks. Low camera angle, shallow depth of field, rich "
               "teal and amber colors.")
# The engine's I2VA example (examples/m6-24gb-fox/prompt-i2va.txt) without its first line, which the skill writes.
FOX_I2VA = ("integrated_multimodal_description: [Shot 1] Live-action, cinematic, from the opening frame: a luminous "
            "silver-white fox in an ancient autumn forest at blue hour, shafts of moonlight between mossy trees, golden "
            "leaves drifting. The fox walks forward, slows down, stops and lifts its head to watch a swirl of glowing "
            "fireflies, its ears turning; it sniffs the air, then trots off to the right of the frame. The camera "
            "tracks slowly at a low angle with shallow depth of field.\n\n"
            "overall_soundscape: Soft wind in the canopy, dry leaves crunching under light paws, a distant owl, faint "
            "crickets.\n\nnon_diegetic_music: A quiet, airy ambient pad.")
HOST = "a young woman in her mid-twenties with shoulder-length black hair and a cream knit sweater"
LIP_SYNC = ("subject_definitions:\n<Subject 1> is " + HOST + ".\n@音訊1 is the recorded speech of <Subject 1>.\n\n"
            "summary:\nA static head-and-shoulders shot: <Subject 1> sits facing the camera and says one line.\n\n"
            "detailed_description:\nThe target video is a static medium close-up in soft window light in a small "
            "studio; the camera does not move.\n[Shot 1] <Subject 1> sits centered in the frame, seen from the chest "
            "up; her head stays still and level and she looks straight into the camera the whole time. She speaks the "
            "line of @音訊1 warmly and clearly, \"大家好，歡迎收看今天的節目。\", her lips moving with every syllable, "
            "then she smiles.\n\noverall_soundscape:\nOnly the speech of @音訊1, a quiet room.\n\n"
            "non_diegetic_music:\nNone.")
NOOK = ("A photograph of a cozy reading nook beside a tall rainy window in the evening. A ginger cat sleeps curled on "
        "a knitted cream blanket in a low armchair; a stack of old books and a steaming mug of tea sit on a small "
        "wooden side table. Warm light from a brass floor lamp, rain streaks and blurred city lights outside the "
        "glass, soft shadows, natural colors.")
NOOK_EDIT = ("Make the scene in @圖片1 a snowy winter night: snow falling outside the window, frost on the edges of "
             "the glass, and the cat awake and looking at the camera. Keep the armchair, blanket, books, mug, the lamp "
             "light and the camera angle.")

WORKFLOWS = {
    "h3_mac_check": {"nodes": [("H3MacCheck", (40, 40), {})], "links": []},
    "h3_text_to_video": {
        "nodes": [("H3MacTextToVideo", (40, 40), {"prompt": FOX, "seconds": 5, "resolution": "480P",
                                                  "aspect": "16:9", "profile": "preview", "seed": 43,
                                                  "recipe": "clean faces"})],
        "links": []},
    "h3_keyframes_to_video": {
        "nodes": [
            ("H3MacImage", (40, 40), {"prompt": FOX_PICTURE, "size": "1K", "aspect": "16:9", "seed": 7}),
            ("H3MacKeyframesToVideo", (520, 40), {"prompt": FOX_I2VA, "seconds": 5, "resolution": "480P",
                                                  "aspect": "auto", "profile": "preview", "seed": 42}),
        ],
        "links": [(0, 0, 1, "first_frame")]},
    "h3_voice_line": {
        "nodes": [("H3MacVoiceLine", (40, 40), {
            "text": "S1: 早安，今天天氣真好。\nS2 (laughing softly): 是啊，我們去散步吧。",
            "input_mode": "dialogue lines", "language": "Mandarin",
            "speaker_1": "a young woman in her mid-twenties", "speaker_2": "a middle-aged man in his mid-forties",
            "scene": "a sunny kitchen", "seconds": 0, "lead_in": True, "seed": 5}),
            ("PreviewAudio", (520, 40), {})],   # the frontend gives only its own audio nodes a player
        "links": [(0, 0, 1, "audio")]},
    "h3_lip_sync": {
        "nodes": [
            ("H3MacVoiceLine", (40, 40), {"text": "S1: 大家好，歡迎收看今天的節目。", "input_mode": "dialogue lines",
                                          "language": "Mandarin", "speaker_1": HOST, "scene": "a small studio",
                                          "seconds": 0, "lead_in": True, "seed": 5}),
            ("H3MacLipSync", (520, 40), {"prompt": LIP_SYNC, "mode": "text", "resolution": "480P", "aspect": "9:16",
                                         "profile": "preview", "seed": 4}),
        ],
        "links": [(0, 0, 1, "drive_audio")]},
    "h3_image": {
        "nodes": [
            ("H3MacImage", (40, 40), {"prompt": NOOK, "size": "2K", "aspect": "1:1", "seed": 1}),
            ("H3MacImage", (520, 40), {"prompt": NOOK_EDIT, "size": "2K", "aspect": "auto", "seed": 2}),
        ],
        "links": [(0, 0, 1, "picture_1")]},
}

BUILD_JS = """
(spec) => {
  const app = window.app, LG = window.LiteGraph;
  app.graph.clear();
  const made = [];
  const note = LG.createNode("Note");
  note.pos = [40, -160]; note.size = [460, 110];
  note.widgets[0].value = spec.note;
  app.graph.add(note);
  for (const [type, pos, values] of spec.nodes) {
    const n = LG.createNode(type);
    if (!n) throw new Error("unknown node " + type);
    n.pos = pos;
    app.graph.add(n);
    for (const [name, v] of Object.entries(values)) {
      const w = n.widgets.find(w => w.name === name);
      if (!w) throw new Error(type + " has no widget " + name);
      w.value = v;
    }
    const control = n.widgets.find(w => w.name === "control_after_generate");
    if (control) control.value = "fixed";   // re-queueing reruns nothing and keeps the documented seed
    made.push(n);
  }
  for (const [a, slot, b, input] of spec.links) {
    const idx = made[b].findInputSlot(input);
    if (idx < 0) throw new Error("no input " + input);
    made[a].connect(slot, made[b], idx);
  }
  app.graph.setDirtyCanvas(true, true);
  return app.graph.serialize();
}
"""


def main():
    from playwright.sync_api import sync_playwright
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8188"
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        exe = os.environ.get("PLAYWRIGHT_CHROMIUM")   # an already-downloaded browser, if playwright's own is missing
        b = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        page = b.new_page(viewport={"width": 1400, "height": 900})
        page.goto(url)
        page.wait_for_function("window.app && window.app.graph && window.LiteGraph", timeout=60000)
        for name, spec in WORKFLOWS.items():
            graph = page.evaluate(BUILD_JS, dict(spec, note=NOTE))
            (OUT / f"{name}.json").write_text(json.dumps(graph, ensure_ascii=False, indent=1) + "\n",
                                             encoding="utf-8")
            print(f"{name}.json: {len(graph['nodes'])} nodes, {len(graph['links'])} links")
        b.close()


if __name__ == "__main__":
    main()
