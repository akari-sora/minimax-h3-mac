# ComfyUI-MiniMax-H3-Mac

English · [繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md)

MiniMax-H3 on an Apple Silicon Mac, in ComfyUI. This pack adds nodes for text to video with sound, keyframes to video,
voice lines, lip-sync to a recording and P-Image-OSS images. They run on the GPU with MLX, and the engine uses no
PyTorch.

The nodes are thin. Each one writes a job for the [h3-colab-skill](https://github.com/akari-sora/h3-colab-skill)
Mac runner (`h3mac.sh`) and returns its output as a ComfyUI VIDEO, AUDIO or IMAGE. The skill does all the planning.
That covers task choice, sizes, the two-step fast path and every engine switch, so the nodes get the same speed as
the skill's command line. This pack pins [engine v0.4.0](https://github.com/akari-sora/minimax-h3-mac/tree/v0.4.0) through the skill.

## What is new

- **Cleaner faces and sound.** Text clips take a new two-step recipe with the preview profile. The old one can leave small
  black dots, like moles, or dark strokes on a face. The bright close-up that showed the dots most has none at 480P now, and
  of twelve later clips with people one had a single small dot. The low rumble under the sound is gone. A clip of 5 s at
  480P takes longer for it: 132 s on the 24 GB M6, 85 s before. The old recipe is still there as `recipe` = quick.
- **Spoken lines no longer come up as subtitles** in preview clips of 5 s: 0 of 14 text clips, 9 of the same 14 before.
- **Clips from a first picture** take three steps up to 5 s instead of four, which is faster, and the face stays about as
  close to the picture. Longer clips, and clips with a last picture, take four.
- **Lip-sync no longer slides sideways** when the camera is asked to stand still. In the lip-sync clip we compared the
  subject moved 1.8 pixels instead of 411.
- **Coming from an earlier version, run the setup command again.** It updates the engine and downloads two more LoRAs
  (3.9 GB). Until then H3 Mac Check shows every job type as not ready.

## Nodes

| Node | Inputs | Outputs |
|---|---|---|
| **H3 Text to Video (Mac)** | prompt, seconds (2-15), resolution, aspect, profile, seed, recipe (clean faces or quick) | VIDEO, AUDIO, info |
| **H3 Keyframes to Video (Mac)** | first frame and/or last frame (IMAGE), prompt, seconds, resolution, aspect (auto follows the first frame), profile, seed | VIDEO, AUDIO, info |
| **H3 Voice Line (Mac)** | dialogue lines (`S1: ...`, `S2 (whispering): ...`) or a full prompt, language, speaker descriptions, up to 3 voice references (AUDIO), seconds (0 = from the lines), lead-in, seed | AUDIO, info |
| **H3 Lip-sync to Audio (Mac)** | recording (AUDIO, at most 15 s), prompt, mode (text, or ref with up to 3 pictures), resolution, aspect, profile, seed | VIDEO, info |
| **H3 Image (P-Image-OSS, Mac)** | prompt, size (1K-2.7K), aspect, up to 8 pictures (the first one the prompt names is edited) | IMAGE, info |
| **H3 Mac Check** | (full check toggle) | report: skill and engine versions, which job types run, the setup command |

- **Previews.** Every generation node previews its result in the graph and saves it under
  `output/h3mac/<kind>-<time>-<random>/out/`, next to the job's inputs and `manifest.json`.
- **The info output.** It is the skill's result for the job as JSON: seed, time, size, any warning, and for video
  `path` (`fast`, `quick` or `standard`), the output file and `picture_prompt`, if the picture was made from another prompt.
- **Fast path.** With the preview profile, text to video of 5 to 10 s takes the two-step fast path at 480P and 720P. Clips
  with only a first picture take three steps up to 5 s; longer ones, and clips with a last picture, take four. All are
  lossy: they make another clip than the stock 4-step command. Setup prepares the weights. The skill picks the recipe on
  its own.
- **Quick.** `recipe` = quick makes text to video with the two-step recipe of the earlier version, for a first look at a
  scene in about a third less time: 5 s at 480P in 16:9 or 9:16 with the preview profile. Faces can have small dark dots,
  the sound a low rumble, and spoken lines can come up as subtitles.
- **Spoken lines in a video.** Write them as `<d>[English] We open at nine.</d>`. H3 likes to write them into the
  picture. So for a text clip of 5 s, or a clip of up to 5 s with only a first picture, the skill makes the sound from your
  whole prompt and the picture from the prompt without the words. This is for the preview profile.
  Text that should be seen, such as a shop sign, stays in. If the prompt asks for subtitles, nothing is taken out. In
  other clips subtitles can still appear.
- **Sizes.** Video is 480P or 720P. The Mac canvas limit is 768x1344 pixels, so 720P at 21:9 (or a keyframe that
  wide) is refused before anything runs.
- **Voice lines.** The lines are spoken verbatim. The skill adds a short lead-in and cuts it off again, so the first
  word is not swallowed. It also sizes the clip from the text. Leave seconds at 0: extra time turns into mumbling.
- **Lip-sync.** The clip uses your recording. The frame grid can extend the clip and add silence at the end. In ref mode, name each
  picture in the prompt (`<Picture 1>` or `@圖片1`); pictures the prompt does not name are not used.
- **Prompts.** Write prompts the way the skill's prompt guide shows (`skill/references/prompt-guide.md`, also
  [on GitHub at the pinned commit](https://github.com/akari-sora/h3-colab-skill/blob/e540203429cf3feb5286c7dd2a7d6da5c28d139d/h3-multimodal-colab/references/prompt-guide.md)).
  Pictures are named `<Picture 1>` or `@圖片1` (one style per prompt), and the recording `<Audio 1>`. The image
  node edits the first picture the prompt names.

Example workflows (in `example_workflows/`, also listed in ComfyUI's template browser under this pack):

| File | What it does |
|---|---|
| `h3_mac_check.json` | Runs H3 Mac Check |
| `h3_text_to_video.json` | Text to video on the fast path: upstream's fox prompt with seed 43, the clip the engine's guide times |
| `h3_keyframes_to_video.json` | Makes a picture, then a clip that starts on it |
| `h3_voice_line.json` | A two-speaker voice line |
| `h3_lip_sync.json` | Makes a voice line, then a clip lip-synced to it |
| `h3_image.json` | Text to image, then an edit of that image |

The example seeds are fixed, so queueing a workflow again reruns nothing.

## Requirements

- An Apple Silicon Mac with 24 GB of memory or more. The engine and skill are measured on an M6 with 24 GB and on an
  M5 Ultra.
- About 290 GB of free disk for the engine and every job type: about 205 GB of downloads (120 GB for video, 70 GB for the
  reference path that voice lines and lip-sync use, 15 GB for pictures), and the weights that setup converts on this Mac.
- A ComfyUI recent enough to have the V3 node API (`comfy_api.latest`). Tested on ComfyUI 0.49.0.

## Install

If you already use another engine version, set a separate absolute `H3MAC_HOME` in ComfyUI's launch environment
before starting it. Setup replaces a mismatched `$H3MAC_HOME/minimax-h3-mac` directory (default
`~/h3/minimax-h3-mac`). Leave `H3_SKILL_DIR` unset to verify the pinned skill.

1. From the parent directory of ComfyUI, clone the [node branch](https://github.com/akari-sora/minimax-h3-mac/tree/comfyui-mac).

   ```sh
   git clone --branch comfyui-mac --single-branch --depth 1 https://github.com/akari-sora/minimax-h3-mac.git ComfyUI/custom_nodes/ComfyUI-MiniMax-H3-Mac
   ```

   Or extract `ComfyUI-MiniMax-H3-Mac.zip` or the [branch ZIP](https://github.com/akari-sora/minimax-h3-mac/archive/refs/heads/comfyui-mac.zip). Move the extracted folder into
   `ComfyUI/custom_nodes/` and name it `ComfyUI-MiniMax-H3-Mac`. Its top level should contain `__init__.py`.
2. Restart ComfyUI, open `example_workflows/h3_mac_check.json` from that folder and queue it. The first run
   fetches the skill (about 5 MB), checks every file against `skill-manifest.sha256` and installs it in
   `skill/`. It may also fetch uv and Python 3.12.
3. Read the [model license and use policy](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)
   and go on only if you accept them ([your obligations in short](#model-license)); setup downloads the weights. Run the setup command printed by **H3 Mac Check** in a terminal.
   For the default location, from the parent directory of ComfyUI, run

   ```
   sh ComfyUI/custom_nodes/ComfyUI-MiniMax-H3-Mac/skill/scripts/h3mac.sh setup
   ```

   - The command brings a pinned `uv` (sha256-checked) if you have none.
   - It fetches the engine at the commit the skill pins, applies the skill's patches and checks every engine file.
   - It runs `uv sync --frozen` and downloads the models at pinned revisions.
   - The engine and models go under `~/h3` (set `H3MAC_HOME` to change that). The nodes never start this download themselves.

Queue H3 Mac Check again afterwards: every job type should read OK.

## How a node runs

```
node inputs ──► output/h3mac/<kind>-<time>-<random>/
                  inputs/*.png, *.wav      (IMAGE → PNG, AUDIO → 16-bit WAV)
                  manifest.json            (one job, the skill's manifest format)
             ──► sh skill/scripts/h3mac.sh run manifest.json --confirmed --profile <preview|quality>
                  (planner → engine argv → MLX engine; progress lines → ComfyUI's progress bar)
             ──► out/results.json + out/<id>.mp4 / .wav / .png
             ──► VIDEO (from the file), AUDIO, IMAGE, info
```

- **Memory.** The engine needs most of the Mac's unified memory. ComfyUI's own unloading frees little on a Mac: it
  moves its models to the CPU side, which is the same memory. So when a large ComfyUI model is loaded, run ComfyUI's
  **Free model and node cache** (or `POST /free`) before H3 jobs. Each node still unloads ComfyUI's models and empties
  its GPU cache first; `H3MAC_COMFY_KEEP_MODELS=1` skips that.
- **Interrupt.** ComfyUI's interrupt stops the runner, which stops the engine cleanly.
- **One job at a time.** The skill holds a GPU lock (`H3MAC_HOME/run.lock`). If another H3 job runs on the Mac, the
  node waits for it, checking the lock every 1-2 s.
- **Quitting ComfyUI** stops a running job the same way an interrupt does.
- **Errors.** A job the skill refuses or skips becomes a node error with the skill's own reason. The skill's messages
  (reasons, errors, progress lines in the console) are in Chinese.
- **Cold start.** Each node run is one `h3mac.sh run`, so the engine loads its weights for every job. The skill's
  multi-job workers (voice lines in a row, picture batches) do not carry over between node runs.

### Environment variables

| Variable | Default | Effect |
|---|---|---|
| `H3MAC_HOME` | `~/h3` | Where the skill keeps the engine, models, caches and its GPU lock |
| `H3_SKILL_DIR` | `<pack>/skill` | Use a skill folder you already have, as it is (no pin check) |
| `H3MAC_COMFY_KEEP_MODELS` | unset | `1` keeps ComfyUI's models loaded while H3 runs |

The skill's own switches also work from ComfyUI's launch environment: `H3MAC_FAST_PATH=0` for the four steps of before,
`H3MAC_REF_TURBO=v0.1` for the earlier lip-sync adapter.

Use a separate `H3MAC_HOME` for each engine version. The setup command printed by the node includes this variable
when it is set.

## Speed

Engine time per job. The first two rows are engine v0.4.0 with the profiler off, from loading the model to the finished
MP4: medians of three runs taken in turn, after a warm-up each. The others are from the engine's and the skill's own guides, most of the video ones
from a single run. A node run adds the skill's own work.

| Job | Apple M6, 24 GB | Apple M5 Ultra, 256 GB |
|---|---|---|
| Text to video, 864x480, 5.17 s, fast path | 131.8 s (the stock 4-step command: 427.8 s) | 27.7 s (stock 118.9 s) |
| The same clip, quick | 84.5 s | 19.1 s |
| Text to video, 864x480, 10 s, fast path | 346 s | 70 s |
| Text to video, 1280x704, 5.17 s, fast path | 427 s | 85 s |
| First frame, 864x480, 5.17 s, three steps | 154 s (174 s when someone speaks) | 35 s (41 s) |
| First frame, 864x480, 10 s, four steps | 544 s | 107 s |
| Voice line, 5.1 s (4-bit reference DiT, blocks resident) | 15.45 s | 6.1 s |
| Lip-sync, 480x864, 5 s (W8A8 reference DiT, v0.1 adapter) | 276.8 s | 53.7-56.7 s |
| Image, 1024x1024 | 27.4 s | 6.1 s |
| Image, 2048x2048 | 79.8 s | 17.4 s |

The first two rows are the fox clip: [both recipes](https://github.com/akari-sora/minimax-h3-mac/blob/mac-m6/docs/first-video.md#clips-with-faces), and
[the stock command](https://github.com/akari-sora/minimax-h3-mac/blob/mac-m6/docs/fox-benchmark.md), timed earlier with engine v0.3.0. The
v1.0 lip-sync adapter runs the same number of steps; on the M5 Ultra a reference clip took 56.1 s with it and 56.8 s with v0.1.

## Known limits

- Lip-sync: with the v1.0 adapter faces are a little softer in dim scenes. Prompts that ask for camera moves and clips of
  15 s have not been compared.
- A 720P text clip of 10 s needs up to 18.9 GB of memory: on a 24 GB Mac close other large programs first. Text clips above 10 s and clips of less than
  5 s do not take the fast path.

## Pins

`pin.json` pins the skill: its repository, one commit, and the sha256 of every file (`skill-manifest.sha256`). The
skill in turn pins the engine (its `mac/engine.json`) and the model revisions. To move to a newer skill commit:

```
python tools/pin_skill.py <full commit sha>
```

That downloads the tarball, rewrites `pin.json` and `skill-manifest.sha256`, records the engine commit the skill
pins, and moves the pinned-commit links in the READMEs. After that, run the tests and a real job of each kind before
releasing.

## Tests

```
python -m unittest discover -s tests        # runner, skill install and pin checks, voice-line prompts, media
H3_NET_TESTS=1 python -m unittest discover -s tests   # also downloads the pinned skill and verifies it
```

The tests use a stand-in for the skill (`tests/fake_skill`). It has the same commands, files and progress lines,
but no engine. `tests/e2e_comfy.py` runs the example workflows in a real ComfyUI with that stand-in, through the
real frontend. It checks every workflow, an error carrying the skill's reason, and an interrupt; see the file's
docstring for how to start ComfyUI for it. `tools/make_workflows.py` rebuilds `example_workflows/` in the real
frontend.

## License

GPL-3.0 (see `LICENSE`); the pack runs inside ComfyUI and uses its GPL-3.0 node API. The skill (MIT), the engine
(Apache-2.0) and the model weights are not part of this pack; they are fetched at install or setup time under their
own licenses (see `NOTICE`).

### Model license

The weights are under the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE).
This is a summary; the full text governs. The license grants rights only inside its Applicable Territory: worldwide
except the European Union, the United Kingdom, the Republic of Korea and the United States of America. It does not
license use inside those territories. Whoever runs the weights or shares what they make agrees to:

- **Territory and outputs (§I.3, §V.4):** no use, reproduction, modification, distribution or display of the
  MiniMax H3 Works or their Outputs outside the Applicable Territory.
- **"MiniMax H3" on a commercial product (§IV.2); revenue above US$20 million (§IV.1):** a commercial product or
  service that uses MiniMax H3 or the MiniMax H3 Works (Model Derivatives included) shows "MiniMax H3" prominently
  in its user interface. "You shall obtain a separate, prior written authorization from MiniMax by contacting
  api@minimax.io […] if your commercial products and services generate more than 20 million US dollars (or
  equivalent in other currencies) in yearly revenue."
- **People you give access to (§III.1, §V.2):** before giving anyone access to the Works or to a product or
  service that includes them, bind each recipient or user to enforceable terms at least as protective as §V and
  Exhibit A, and tell them those restrictions apply. "You must provide a copy of this Agreement to all such Third
  Parties who receive the MiniMax H3 Works or use your products or services related thereto."
- **A product or service others generate with (§V.5):** "If you provide or make available to any Third Party a
  product, service, or Hosted Service that permits the generation of Outputs using MiniMax H3 or any Model
  Derivative, you must, before making that product or service available and throughout its operation, implement,
  maintain, test, and periodically review reasonable and proportionate technical and organizational safeguards
  designed to prevent and mitigate access, uses, and Outputs that violate this Section V or Exhibit A". "You must
  not knowingly disable, materially weaken, or permit the circumvention of those safeguards. You must maintain a
  reasonably accessible mechanism for reporting suspected violations." After a good-faith report or actual
  knowledge of a violation, "you must promptly investigate and take reasonable steps within your control to stop
  or mitigate the violation".
- **Files you pass on (§III.2, §III.4):** "You must cause any modified files to carry prominent notices stating
  that you have modified such files", and "All distributions to Third Parties (other than through Hosted Services)
  must be accompanied by a 'NOTICE' text file containing the following notice: 'MiniMax H3 is licensed under the
  MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved.'"
- **No improving other models (§V.3):** the Works and their Outputs may not be used to improve any other AI model
  (other than MiniMax H3 or its Model Derivatives).
- **AI-generated label (Acceptable Use Policy item 12):** content shared in any public environment is clearly and
  prominently disclosed as machine-generated.
- **No impersonation (Acceptable Use Policy item 13):** do not impersonate another person without that person's
  consent, authorization or lawful right. For voice references, voice lines and lip-sync, use only faces and voices
  you have the right to use.
