"""The skill's rules for a video canvas and for quick clips, checked before a run so the user gets an English reason up
front instead of a skip after the model unload and the planner, or a slower clip than asked for. Mirrors h3graph.dims,
h3mac.MAX_PIXELS and h3mac.QUICK_ONLY in the pinned skill."""

MAX_PIXELS = 768 * 1344          # H3's canvas limit on the Mac (the engine refuses more)
ASPECTS = {"16:9": (16, 9), "9:16": (9, 16), "1:1": (1, 1), "4:3": (4, 3), "3:4": (3, 4), "21:9": (21, 9)}


def round32(x):
    return max(32, int(round(x / 32)) * 32)


def video_size(aspect, resolution, auto_size=None):
    """(width, height) of a clip. aspect "auto" follows auto_size (the first keyframe) and falls back to 16:9."""
    short = int(str(resolution).rstrip("pP"))
    if aspect == "auto" and auto_size and auto_size[0] and auto_size[1]:
        a, b = auto_size
    else:
        a, b = ASPECTS.get(aspect, (16, 9))
    w, h = (short * a / b, short) if a >= b else (short, short * b / a)
    return round32(w), round32(h)


def check_canvas(aspect, resolution, auto_size=None):
    w, h = video_size(aspect, resolution, auto_size)
    if w * h > MAX_PIXELS:
        what = f"aspect {aspect}" if aspect != "auto" else f"the frame's shape ({auto_size[0]}x{auto_size[1]})"
        raise ValueError(f"{resolution} with {what} is {w}x{h}, over the Mac canvas limit (768x1344 pixels): "
                         "use 480P or a less wide aspect")
    return w, h


def check_quick(seconds, resolution, aspect, profile):
    if (seconds, resolution, profile) != (5, "480P", "preview") or aspect not in ("16:9", "9:16"):
        raise ValueError(f"quick makes 5 s at 480P in 16:9 or 9:16 with the preview profile, not {seconds} s at "
                         f"{resolution} in {aspect} with {profile}: set recipe to clean faces")
