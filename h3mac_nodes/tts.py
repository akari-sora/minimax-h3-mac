"""Voice-line prompts. The skill wants the six-section reference prompt with every spoken line inside
<d>[language] ...</d> and everything else in English (its prompt guide, TTS section). The H3 Voice Line node builds
that prompt from plain dialogue lines, or takes a full prompt as written.

Dialogue lines, one per row:
    S1: Good morning.
    S2 (whispering): Not so loud.
    Still the second speaker, because a row without a label keeps the previous speaker.
The words go into <d> verbatim (tags typed into a line are dropped). The skill adds the lead-in, converts Mandarin
lines to Simplified Chinese and sizes the clip from them.
"""
import re

LANGUAGES = ("Mandarin", "Cantonese", "Taiwanese", "English", "Japanese")
MAX_SPEAKERS = 3
D_RE = re.compile(r"<d>\s*\[([^\]]+)\]\s*(.*?)</d>", re.S)
STRAY_D = re.compile(r"<\s*/?\s*d\b", re.I)
LINE_RE = re.compile(r"^\s*S([1-9])\s*(?:\(([^()]*)\))?\s*[:：]\s*(.*)$")
CJK_RE = re.compile(r"[\u3000-\u9fff\uff00-\uffef\u3040-\u30ff\uac00-\ud7af]")
DEFAULT_TONE = "in a clear, natural voice"
END_PUNCT = "。？！?!.…」』"


class PromptError(ValueError):
    pass


def plain_words(text):
    """The words of a line only: <tags> and a leading [language] are the program's to write."""
    text = re.sub(r"<[^<>]*>", "", text or "")
    text = re.sub(r"^\s*\[[^\]]{1,30}\]\s*", "", text)
    return re.sub(r"[<>]", "", text).strip()


def parse_lines(text):
    """Rows -> [{"speaker": k, "tone": str, "text": str}]; empty rows are skipped."""
    out, speaker = [], 1
    for row in (text or "").splitlines():
        if not row.strip():
            continue
        m = LINE_RE.match(row)
        tone = ""
        if m:
            speaker, tone, words = int(m.group(1)), (m.group(2) or "").strip(), m.group(3)
        else:
            words = row
        if speaker > MAX_SPEAKERS:
            raise PromptError(f"at most {MAX_SPEAKERS} speakers (S1-S{MAX_SPEAKERS}): {row.strip()[:40]}")
        words = plain_words(words)
        if not words:
            continue
        out.append({"speaker": speaker, "tone": tone, "text": words})
    if not out:
        raise PromptError("no dialogue: write one line per row, e.g. `S1: Good morning.`")
    return out


def english_only(label, text):
    if CJK_RE.search(text or ""):
        raise PromptError(f"{label} must be English (only the dialogue itself may be in another language): "
                          f"{text.strip()[:40]}")
    return (text or "").strip()


def lines_prompt(lines, speakers, voiced, language="Mandarin", scene=""):
    """The six-section prompt. speakers: descriptions of S1..S3 (English, with gender and age: the voice is guessed
    from them); voiced: the speaker numbers that have a voice reference, in <Audio n> order."""
    if language not in LANGUAGES:
        raise PromptError(f"language must be one of {', '.join(LANGUAGES)}")
    used = sorted({ln["speaker"] for ln in lines})
    defs, keep, said = [], [], []
    for k in used:
        who = english_only(f"speaker_{k}", speakers[k - 1] if k <= len(speakers) else "")
        if not who:
            raise PromptError(f"S{k} speaks but speaker_{k} is empty: describe them in English, with gender and age")
        defs.append(f"<Subject {k}> is {who.rstrip('.')}.")
        keep.append(f"<Subject {k}> (appears in [Shot 1]): fully_preserved - "
                    + ("their voice timbre and delivery stay consistent." if k in voiced
                       else "their voice stays consistent."))
    for n, k in enumerate(voiced, 1):
        defs.append(f"<Audio {n}> is the voice-timbre reference for <Subject {k}> (S{k}).")
        keep.append(f"<Audio {n}>: reference - its vocal timbre guides the dialogue delivery of <Subject {k}> "
                    "without copying the original signal.")
    prev = None
    for ln in lines:
        k = ln["speaker"]
        words = ln["text"]
        if words[-1] not in END_PUNCT:
            words += "." if language == "English" else "。"
        tone = english_only(f"the tone of S{k}", ln["tone"]) or DEFAULT_TONE
        verb = "says" if prev is None else "continues" if k == prev else "then answers"
        said.append(f"<Subject {k}> (S{k}), {tone}, {verb}, <d>[{language}] {words}</d>")
        prev = k
    scene = english_only("scene", scene) or "a quiet room"
    tag = "[reference generation + audio reference]" if voiced else "[reference generation]"
    return "\n".join(["subject_definitions:", *defs, "", "summary:", f"{tag} Voice lines spoken in {scene}.", "",
                      "retention_analysis:", *keep, "", "detailed_description:",
                      f"The target video is a calm, static shot of {scene}.", "[Shot 1] " + " ".join(said), "",
                      "overall_soundscape:", f"Quiet ambience of {scene}; no music.", "", "non_diegetic_music:",
                      "N/A"])


def check_prompt(prompt):
    """A full prompt written by hand: it must carry its lines as <d>[language] ...</d>, and no broken <d> tags."""
    spans = list(D_RE.finditer(prompt or ""))
    if not spans:
        raise PromptError("the prompt has no spoken line: write each line as <d>[Mandarin] ...</d>")
    if any(not m.group(2).strip() for m in spans):
        raise PromptError("an empty <d>[...]</d> line")
    rest = D_RE.sub("", prompt)
    if STRAY_D.search(rest):
        raise PromptError("a <d> tag without [language] or without </d>")
    return prompt.strip()

