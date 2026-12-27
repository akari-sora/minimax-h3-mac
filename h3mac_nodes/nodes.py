"""The ComfyUI nodes (V3 node API). Each node turns its inputs into files and one skill manifest job, runs it
through runner.run_job and wraps the output file as a ComfyUI value. The skill does all the planning, so a node
gets the same task choice, fast path and engine switches as `h3mac.sh run`.
"""
import json
import logging
import os
import secrets
import subprocess
import time
from pathlib import Path

from comfy_api.latest import ComfyExtension, io, ui

from . import media, runner, sizes, skill, tts

CATEGORY = "MiniMax H3 (Mac)"
RESOLUTIONS = ["480P", "720P"]   # 1080P is over the Mac canvas limit (768x1344 pixels)
ASPECTS = ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"]
PROFILES = ["preview", "quality"]
RECIPES = ["clean faces", "quick"]
IMAGE_SIZES = ["1K", "1.3K", "1.6K", "2K", "2.7K"]
SEED_MAX = 2 ** 48
DRIVE_MAX_SECONDS = 15.0
MAX_PICTURES = 8
LOG = logging.getLogger("H3 Mac")


def _say(msg):
    LOG.info(msg)


def _job_dir(kind):
    """output/h3mac/<kind>-<time>-<random>: the inputs, manifest.json and out/ of one run stay together and the
    output files are served by ComfyUI (VIDEO and AUDIO values keep pointing at them)."""
    import folder_paths
    name = f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
    path = Path(folder_paths.get_output_directory()) / "h3mac" / name
    (path / "inputs").mkdir(parents=True, exist_ok=True)
    return path, f"h3mac/{name}"


def _free_comfy_memory():
    """Unload ComfyUI's models and empty its MPS cache, unless H3MAC_COMFY_KEEP_MODELS=1. On a Mac this frees little:
    ComfyUI's offload device is the CPU, the same unified memory, so the README tells users to run ComfyUI's
    "Free model and node cache" before H3 jobs when a large model is loaded."""
    if os.environ.get("H3MAC_COMFY_KEEP_MODELS") == "1":
        return
    import comfy.model_management as mm
    mm.unload_all_models()
    mm.soft_empty_cache()


def _run(job, kind_dir, profile="preview"):
    import comfy.model_management as mm
    import comfy.utils
    try:
        root = skill.install(log=_say)
    except skill.SkillError as e:
        raise RuntimeError(f"H3 skill install failed: {e}") from None
    _free_comfy_memory()
    bar = comfy.utils.ProgressBar(100)
    try:
        entry = runner.run_job(kind_dir, job, runner=skill.runner(root), profile=profile, log=_say,
                               on_progress=lambda k, n: bar.update_absolute(k, n),
                               interrupted=mm.processing_interrupted)
    except runner.Interrupted:
        mm.throw_exception_if_processing_interrupted()
        raise
    except runner.H3Error as e:
        raise RuntimeError(str(e)) from None
    if entry.get("warning"):
        LOG.warning("H3: %s", entry["warning"])
    return entry


def _info(entry):
    """The skill's result as JSON. The output file is given relative to ComfyUI's output folder, so a workflow that
    shows or saves this text does not carry the user's home path."""
    import folder_paths
    keep = ("type", "status", "seed", "seconds_used", "seconds", "duration", "width", "height", "frames", "task",
            "path", "output", "profile", "size", "warning", "lead_cut", "audio_source", "engine", "weights",
            "final_prompt", "picture_prompt")
    info = {k: entry[k] for k in keep if k in entry}
    if "output" in info:
        try:
            info["output"] = str(Path(info["output"]).relative_to(Path(folder_paths.get_output_directory()).resolve()))
        except ValueError:
            info["output"] = Path(info["output"]).name
    return json.dumps(info, ensure_ascii=False, indent=1)


def _pictures(d, kw, names):
    """Connected IMAGE inputs as inputs/<name>.png (the first picture of each batch). They must be connected from
    the first input up: the skill numbers pictures by position, so a gap would renumber the prompt's references."""
    connected = [kw.get(n) is not None for n in names]
    if connected != sorted(connected, reverse=True):
        raise ValueError(f"connect pictures from {names[0]} up, without gaps: the prompt names them by position")
    out = []
    for name in names:
        img = kw.get(name)
        if img is not None:
            media.save_image(img, d / "inputs" / f"{name}.png")
            out.append(f"inputs/{name}.png")
    return out


def _seed():
    return io.Int.Input("seed", default=0, min=0, max=SEED_MAX, control_after_generate=True,
                        tooltip="Same seed and inputs give the same output.")


def _video_common(seconds_tip, aspects=ASPECTS, default_aspect="16:9"):
    return [
        io.Int.Input("seconds", default=5, min=2, max=15, tooltip=f"Clip length. {seconds_tip}"),
        io.Combo.Input("resolution", options=RESOLUTIONS, default="480P"),
        io.Combo.Input("aspect", options=aspects, default=default_aspect),
        io.Combo.Input("profile", options=PROFILES, default="preview",
                       tooltip="preview: fewer steps (and the fast path when the clip qualifies); quality: more steps."),
        _seed(),
    ]


def _video_out(entry, subfolder, with_audio=True):
    path = Path(entry["output"])
    video = media.load_video(path)
    preview = ui.PreviewVideo([ui.SavedResult(path.name, f"{subfolder}/out", io.FolderType.output)])
    if not with_audio:
        return io.NodeOutput(video, _info(entry), ui=preview)
    try:
        audio = media.load_audio(path)
    except Exception as e:   # the clip is made: keep it and its preview, hand on silence for the audio output
        LOG.warning("H3: could not read the clip's audio (%s); the audio output is silent", e)
        entry = dict(entry, warning="; ".join(filter(None, [entry.get("warning"), f"audio not readable: {e}"])))
        audio = media.silence(float(entry.get("seconds") or entry.get("frames", 24) / 24))
    return io.NodeOutput(video, audio, _info(entry), ui=preview)


class H3TextToVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3MacTextToVideo", display_name="H3 Text to Video (Mac)", category=CATEGORY,
            description="Video with sound from a prompt, on this Mac (MLX). 5 to 10 s with the preview profile takes "
                        "the two-step fast path; the skill picks it on its own. Write spoken lines as "
                        "<d>[English] ...</d>: in a preview clip of 5 s the picture is made without them, so that "
                        "they do not come up as subtitles.",
            inputs=[io.String.Input("prompt", multiline=True, default="")]
                   + _video_common("The two-step fast path makes 5 to 10 s with the preview profile.")
                   # last and optional: workflows saved before this input keep working
                   + [io.Combo.Input("recipe", options=RECIPES, default=RECIPES[0], optional=True,
                                     tooltip="quick: a first look at a scene in about a third less time. Faces can have "
                                             "small dark dots, the sound a low rumble, and spoken lines can come up as "
                                             "subtitles. Only 5 s at 480P in 16:9 or 9:16 with the preview profile.")],
            outputs=[io.Video.Output(display_name="video"), io.Audio.Output(display_name="audio"),
                     io.String.Output(display_name="info")],
            is_output_node=True)

    @classmethod
    def execute(cls, prompt, seconds, resolution, aspect, profile, seed, recipe=RECIPES[0]):
        if not prompt.strip():
            raise ValueError("write a prompt")
        sizes.check_canvas(aspect, resolution)
        job = {"id": "clip", "type": "video", "mode": "text", "prompt": prompt, "seconds": seconds,
               "resolution": resolution, "aspect": aspect, "seed": seed}
        if recipe == "quick":
            sizes.check_quick(seconds, resolution, aspect, profile)
            job["quick"] = True
        d, sub = _job_dir("t2v")
        return _video_out(_run(job, d, profile), sub)


class H3KeyframesToVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3MacKeyframesToVideo", display_name="H3 Keyframes to Video (Mac)", category=CATEGORY,
            description="Video with sound that starts on the first frame and/or ends on the last frame (I2VA, "
                        "FL2VA, L2VA). aspect auto follows the first frame. With the preview profile a clip of up to "
                        "5 s with only a first frame takes three steps, a longer one or one with a last frame four. "
                        "Write spoken lines as <d>[English] ...</d>: in the three-step clips the picture is made "
                        "without them, so that they do not come up as subtitles.",
            inputs=[io.Image.Input("first_frame", optional=True), io.Image.Input("last_frame", optional=True),
                    io.String.Input("prompt", multiline=True, default="")]
                   + _video_common("With the preview profile: up to 5 s three steps; longer, or with a last frame, four.",
                                   ["auto"] + ASPECTS, "auto"),
            outputs=[io.Video.Output(display_name="video"), io.Audio.Output(display_name="audio"),
                     io.String.Output(display_name="info")],
            is_output_node=True)

    @classmethod
    def execute(cls, prompt, seconds, resolution, aspect, profile, seed, first_frame=None, last_frame=None):
        if first_frame is None and last_frame is None:
            raise ValueError("connect a first_frame, a last_frame or both")
        if not prompt.strip():
            raise ValueError("write a prompt")
        frame = first_frame if first_frame is not None else last_frame
        sizes.check_canvas(aspect, resolution, (int(frame.shape[2]), int(frame.shape[1])))
        d, sub = _job_dir("keyframes")
        job = {"id": "clip", "type": "video", "mode": "frames", "prompt": prompt, "seconds": seconds,
               "resolution": resolution, "aspect": aspect, "seed": seed}
        if first_frame is not None:
            job["first"] = str(media.save_image(first_frame, d / "inputs" / "first.png").relative_to(d))
        if last_frame is not None:
            job["last"] = str(media.save_image(last_frame, d / "inputs" / "last.png").relative_to(d))
        return _video_out(_run(job, d, profile), sub)


class H3VoiceLine(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3MacVoiceLine", display_name="H3 Voice Line (Mac)", category=CATEGORY,
            description="Speech from dialogue lines (sound only, the voice-line path of H3). Lines are spoken "
                        "verbatim; up to 3 speakers, each with an optional voice reference.",
            inputs=[
                io.String.Input("text", multiline=True, default="S1: 早安，今天天氣真好。",
                                tooltip="dialogue lines: one per row, `S1: words`, `S2 (whispering): words`. "
                                        "full prompt: the six-section prompt with lines as <d>[Mandarin] ...</d>."),
                io.Combo.Input("input_mode", options=["dialogue lines", "full prompt"], default="dialogue lines"),
                io.Combo.Input("language", options=list(tts.LANGUAGES), default="Mandarin",
                               tooltip="Language of the dialogue lines (dialogue lines mode)."),
                io.String.Input("speaker_1", default="a young woman in her mid-twenties",
                                tooltip="English, with gender and age: the voice is guessed from it."),
                io.String.Input("speaker_2", default="a middle-aged man in his mid-forties"),
                io.String.Input("speaker_3", default="an elderly woman in her seventies"),
                io.String.Input("scene", default="a quiet room", tooltip="English."),
                io.Int.Input("seconds", default=0, min=0, max=15,
                             tooltip="0 = sized from the lines (recommended: spare time turns into mumbling)."),
                io.Boolean.Input("lead_in", default=True,
                                 tooltip="The skill speaks a short lead-in first and cuts it off, so the first word "
                                         "is not swallowed."),
                _seed(),
                io.Audio.Input("voice_1", optional=True, tooltip="Voice reference for S1 (<Audio 1> in a full prompt)."),
                io.Audio.Input("voice_2", optional=True),
                io.Audio.Input("voice_3", optional=True),
            ],
            outputs=[io.Audio.Output(display_name="audio"), io.String.Output(display_name="info")],
            is_output_node=True)

    @classmethod
    def execute(cls, text, input_mode, language, speaker_1, speaker_2, speaker_3, scene, seconds, lead_in, seed,
                voice_1=None, voice_2=None, voice_3=None):
        if 0 < seconds < 2:
            raise ValueError("seconds is 0 (sized from the lines) or 2-15")
        given = [voice_1, voice_2, voice_3]
        try:
            if input_mode == "full prompt":
                prompt = tts.check_prompt(text)
                gap = next((i for i, v in enumerate(given) if v is None), len(given))
                if any(v is not None for v in given[gap:]):
                    raise tts.PromptError("connect voices from voice_1 up: they are <Audio 1>, <Audio 2>, ...")
                voiced = [k for k, v in enumerate(given, 1) if v is not None]
            else:
                lines = tts.parse_lines(text)
                used = {ln["speaker"] for ln in lines}
                voiced = [k for k, v in enumerate(given, 1) if v is not None and k in used]
                prompt = tts.lines_prompt(lines, [speaker_1, speaker_2, speaker_3], voiced, language, scene)
        except tts.PromptError as e:
            raise ValueError(str(e)) from None
        d, sub = _job_dir("tts")
        voices = []
        for k in voiced:
            voices.append(str(media.save_audio(given[k - 1], d / "inputs" / f"voice_{k}.wav").relative_to(d)))
        job = {"id": "line", "type": "tts", "prompt": prompt, "lead_in": bool(lead_in), "seed": seed}
        if voices:
            job["voices"] = voices
        if seconds:
            job["seconds"] = seconds
        entry = _run(job, d)
        path = Path(entry["output"])
        preview = ui.SavedAudios([ui.SavedResult(path.name, f"{sub}/out", io.FolderType.output)])
        return io.NodeOutput(media.load_audio(path), _info(entry), ui=preview)


class H3LipSync(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3MacLipSync", display_name="H3 Lip-sync to Audio (Mac)", category=CATEGORY,
            description="Video locked to a recording (speech or singing, at most 15 s): the clip uses the recording "
                        "and can add silence at the end to match the video frame count. ref mode can start from pictures (the "
                        "prompt names them @圖片1..); the prompt's <Audio 1> is the recording.",
            inputs=[
                io.Audio.Input("drive_audio", tooltip="The recording, at most 15 s. Cut longer songs into phrases."),
                io.String.Input("prompt", multiline=True, default=""),
                io.Combo.Input("mode", options=["ref", "text"], default="text",
                               tooltip="text: from the prompt only. ref: also from the connected pictures."),
                io.Combo.Input("resolution", options=RESOLUTIONS, default="480P"),
                io.Combo.Input("aspect", options=["auto"] + ASPECTS, default="9:16"),
                io.Combo.Input("profile", options=PROFILES, default="preview"),
                _seed(),
                *[io.Image.Input(f"picture_{i}", optional=True,
                                 tooltip=f"ref mode: name it in the prompt as <Picture {i}> or @圖片{i}; pictures the "
                                         "prompt does not name are not used.") for i in (1, 2, 3)],
            ],
            outputs=[io.Video.Output(display_name="video"), io.String.Output(display_name="info")],
            is_output_node=True)

    @classmethod
    def execute(cls, drive_audio, prompt, mode, resolution, aspect, profile, seed, picture_1=None, picture_2=None,
                picture_3=None):
        secs = media.audio_seconds(drive_audio)
        if secs > DRIVE_MAX_SECONDS + 0.05:
            raise ValueError(f"the recording is {secs:.1f} s; lip-sync takes at most {DRIVE_MAX_SECONDS:g} s per "
                             "clip: cut it into phrases")
        if not prompt.strip():
            raise ValueError("write a prompt")
        kw = {"picture_1": picture_1, "picture_2": picture_2, "picture_3": picture_3}
        if mode == "text" and any(v is not None for v in kw.values()):
            raise ValueError("pictures are used in ref mode only: set mode to ref, or disconnect them")
        sizes.check_canvas(aspect, resolution)   # auto: 16:9 (the skill takes no shape from ref pictures)
        d, sub = _job_dir("lipsync")
        drive = media.save_audio(drive_audio, d / "inputs" / "drive.wav")
        job = {"id": "clip", "type": "video", "mode": mode, "prompt": prompt, "drive_audio": str(drive.relative_to(d)),
               "resolution": resolution, "aspect": aspect, "seed": seed}
        pics = _pictures(d, kw, list(kw))
        if pics:
            job["inputs"] = pics
        return _video_out(_run(job, d, profile), sub, with_audio=False)


class H3Image(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        names = [f"picture_{i}" for i in range(1, MAX_PICTURES + 1)]
        return io.Schema(
            node_id="H3MacImage", display_name="H3 Image (P-Image-OSS, Mac)", category=CATEGORY,
            description="P-Image-OSS on this Mac: text to image, or an edit of up to 8 pictures. The prompt names "
                        "them @圖片1.. (picture_1, picture_2, ..) or <Picture 1>..; use one style per prompt. The "
                        "first picture the prompt names is the one edited, and aspect auto follows it (1:1 "
                        "without pictures).",
            inputs=[io.String.Input("prompt", multiline=True, default=""),
                    io.Combo.Input("size", options=IMAGE_SIZES, default="2K", tooltip="The long side."),
                    io.Combo.Input("aspect", options=["auto"] + ASPECTS, default="auto"),
                    _seed()]
                   + [io.Image.Input(n, optional=True) for n in names],
            outputs=[io.Image.Output(display_name="image"), io.String.Output(display_name="info")],
            is_output_node=True)

    @classmethod
    def execute(cls, prompt, size, aspect, seed, **pictures):
        if not prompt.strip():
            raise ValueError("write a prompt")
        d, sub = _job_dir("image")
        job = {"id": "pic", "type": "image", "prompt": prompt, "size": size, "aspect": aspect, "seed": seed}
        pics = _pictures(d, pictures, [f"picture_{i}" for i in range(1, MAX_PICTURES + 1)])
        if pics:
            job["inputs"] = pics
        entry = _run(job, d)
        path = Path(entry["output"])
        preview = ui.SavedImages([ui.SavedResult(path.name, f"{sub}/out", io.FolderType.output)])
        return io.NodeOutput(media.load_image(path), _info(entry), ui=preview)


class H3MacCheck(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3MacCheck", display_name="H3 Mac Check", category=CATEGORY,
            description="What this Mac can run now: the skill and engine versions, each job type with the reason "
                        "when it is off, and the one command that installs the engine and models. Never "
                        "downloads models.",
            inputs=[io.Boolean.Input("full_check", default=False,
                                     tooltip="Also run the skill's full install check (every engine file's sha256 "
                                             "and every model file; slower).")],
            outputs=[io.String.Output(display_name="report")],
            is_output_node=True)

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return time.time()   # always re-run: the answer changes when setup finishes

    @classmethod
    def execute(cls, full_check):
        report = check_report(full_check)
        return io.NodeOutput(report, ui=ui.PreviewText(report))


def check_report(full_check=False):
    lines = []
    try:
        root = skill.install(log=_say)
    except skill.SkillError as e:
        return f"!! H3 skill not installed: {e}\nQueue H3 Mac Check again to retry."
    ok, text = skill.status(root)
    lines.append(("OK " if ok else "!! ") + text)
    try:
        c = runner.caps(skill.runner(root))
    except subprocess.TimeoutExpired:
        lines.append("!! the skill did not answer in time. The first run downloads uv and its Python 3.12: "
                     "queue H3 Mac Check again in a minute.")
        c = None
    except (runner.H3Error, OSError, ValueError) as e:
        lines.append(f"!! caps failed: {e}")
        c = None
    if c:
        pin, have = (c.get("engine_pin") or "")[:12], (c.get("engine") or "not installed")[:12]
        lines.append(f"{'OK' if pin and pin == have else '!!'} engine: pinned {pin}, installed {have}; fast path "
                     f"{'ready' if c.get('fast_path') else 'not ready'}")
        names = {"video": "text / keyframes video", "tts": "voice line", "drive_audio": "lip-sync",
                 "image": "image (P-Image-OSS)"}
        for t, v in (c.get("types") or {}).items():
            lines.append(f"{'OK' if v.get('ok') else '--'} {names.get(t, t)}"
                         + ("" if v.get("ok") else f": {v.get('reason', '')}"))
    if full_check:
        try:
            ok, text = runner.check(skill.runner(root))
        except subprocess.TimeoutExpired:
            text = "!! the full check did not finish in 10 minutes"
        lines += ["", "skill check:", text]
    lines += ["", "Before setup, read the MiniMax H3 Community License and go on only if you accept it:",
              f"  {skill.LICENSE_PAGE}",
              "", "Install or update the engine and models (about 205 GB of downloads the first time; run it in a terminal):",
              f"  {skill.setup_command(root)}",
              f"Everything goes under {os.environ.get('H3MAC_HOME', '~/h3')} (H3MAC_HOME)."]
    return "\n".join(lines)


class H3MacExtension(ComfyExtension):
    async def get_node_list(self):
        return [H3TextToVideo, H3KeyframesToVideo, H3VoiceLine, H3LipSync, H3Image, H3MacCheck]


async def comfy_entrypoint():
    return H3MacExtension()
