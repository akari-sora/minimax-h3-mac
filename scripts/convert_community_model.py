#!/usr/bin/env python3
"""Convert community weights for MiniMax H3 into the folders this engine reads: a video model, its text encoder, the
text encoder for pictures.

    python scripts/convert_community_model.py --list                  the models this script knows
    python scripts/convert_community_model.py v3 --dry-run            download, result and free disk; writes nothing
    python scripts/convert_community_model.py v3                      fetch, check and convert what is missing
    python scripts/convert_community_model.py mine --dit my_h3_bf16.safetensors

The result is a set: ``<models>/community/<name>/`` with ``transformer/`` and ``w8a8/`` (the video model, for
--transformer and --w8a8-weights), ``text_encoder/`` (--text-encoder), ``p-image/`` (--p-image) and ``set.json``, which
says which parts the set has; a part it does not have stays the official one. Every folder has a ``SOURCE.json`` with
the repository, revision, file and sha256 it was made from. A set that is there already is left alone, so the same
command again only finishes what is missing.

--dit, --text-encoder and --image-encoder take a name from --list, ``official``, a local .safetensors file or a folder of
them, or ``hf:OWNER/NAME@COMMIT/FILE.safetensors`` (a full commit hash, not a branch; FILE may contain ``*``). The files
are the BF16, FP16 or FP32 ones made for ComfyUI, not the INT8, FP8 or GGUF ones. A download goes straight through the
conversion and is not kept (--keep-original DIR keeps it); its size and sha256 must be the ones Hugging Face records,
for the known models the ones written here. On a slow line fetch the file with ``hf download``, which can resume, and
give its path.

What happens to the weights:
* video model: ComfyUI keeps the attention rows as [q_all; k_all; v_all], the engine per head; the order is put back.
  The four big projections of every block become the W8A8 store (as scripts/convert_int8_w8a8.py makes it), everything
  else stays as it is. --keep-projections also keeps those four in BF16 (about 40 GB more), for running without the store.
* text encoder: the 50 language layers H3 reads, in 4 bit (as scripts/quantize_text_encoder.py makes it). The vision
  tower for first and last pictures stays the official one.
* text encoder for pictures: P-Image-OSS has its own, trained further from Qwen3-VL-4B. The folder keeps it, by links to
  P-Image-OSS, and adds what the community model changed in Qwen's: P-Image's + (changed - Qwen's), as BF16.

Runs on the CPU. Making the set v3 took 13 GB of memory at the peak (M5 Ultra, 256 GB, one run).
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import fnmatch
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from itertools import islice
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_comfy_lora_to_mlx import qkv_rows_to_interleaved  # noqa: E402
from convert_int8_w8a8 import git_version, sha256_file  # noqa: E402

from minimax_h3_mlx import license_gate  # noqa: E402
from minimax_h3_mlx.config import DiTConfig  # noqa: E402
from minimax_h3_mlx.w8a8 import FORMAT, LAYERS, MANIFEST_NAME, convert_weight  # noqa: E402

TOOL = "scripts/convert_community_model.py"
SET_FORMAT = "minimax-h3-model-set-1"
OFFICIAL = "official"
H3_LICENSE = "MiniMax H3 Community License"
APACHE = "Apache-2.0"

# Published files, pinned: (bytes, sha256). A later version of one of them is another entry, never a silent change.
KNOWN = {
    "singularity-v3": {
        "part": "transformer", "title": "MiniMax-H3 Singularity V3", "by": "DataifyResearch", "licence": H3_LICENSE,
        "repo": "DataifyResearch/Minimax-h3_Singularity_V3", "revision": "6a071b1cab44c5ace5b611644673683005d42653",
        "files": {"Minimax-h3_Singularity_ref2va_v3_bf16.safetensors":
                  (66280502560, "e518adb99f77b51317bc97a39c96f521b270d873712c0c060bc7e423a03466fa")}},
    "qwen3-vl-32b-heretic": {
        "part": "text_encoder", "title": "Qwen3-VL-32B Ultra Heretic for H3", "by": "ethanfel, from llmfan46's model",
        "licence": APACHE,
        "repo": "ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot",
        "revision": "e8967f6a39ea5b4939a1aff81be3e8706490c0e8",
        "files": {"qwen3vl_32b_h3_ultra_uncensored_heretic_bf16.safetensors":
                  (51506295440, "bbcd92a732e911cfafd86960e0e26aacc6efe949e02f16a9641f201c62984860")}},
    "qwen3-vl-4b-heretic": {
        "part": "p-image", "title": "Qwen3-VL-4B Heretic", "by": "DreamFast", "licence": APACHE,
        "repo": "DreamFast/Qwen3-VL-4b-Heretic", "revision": "d8af0c92971d54d90fde7d44180b807b99cef5c5",
        "files": {"model-00001-of-00002.safetensors":
                  (4990497880, "963f9e94c2b6c13b70cf9855eea157452f4833a76702d0ae1c525d510a0041bf"),
                  "model-00002-of-00002.safetensors":
                  (3885221448, "c35c433492ef4dc0c1c7c7621fa205ed51adc4fc0e7d3824bbb45942e4e7375f")}},
}
# What the text encoders for pictures were made from: only the difference to it is carried over.
IMAGE_BASE = {
    "part": "p-image", "title": "Qwen3-VL-4B-Instruct", "by": "Qwen", "licence": APACHE,
    "repo": "Qwen/Qwen3-VL-4B-Instruct", "revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
    "files": {"model-00001-of-00002.safetensors":
              (4967229296, "30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9"),
              "model-00002-of-00002.safetensors":
              (3908490048, "046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6")}}
SETS = {"v3": {"title": "Singularity V3 with the Heretic text encoders", "transformer": "singularity-v3",
               "text_encoder": "qwen3-vl-32b-heretic", "p-image": "qwen3-vl-4b-heretic"}}
PARTS = {"transformer": "--dit", "text_encoder": "--text-encoder", "p-image": "--image-encoder"}

DIT_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "")
# The released checkpoint keeps these in float32, everything else in bfloat16.
DIT_FLOAT32 = ("audio_patch_proj.", "video_patch_proj.", "time_embedder.", "final_layer.audio_out.",
               "final_layer.video_out.", "rope.")
DIT_OPTIONAL = {"rope.inv_freq"}  # computed by the engine, not in every file
H3_LAYERS = 50  # H3 reads Qwen3-VL after this many language layers
TE_BITS, TE_GROUP = 4, 64
TE_NORM = "model.language_model.norm.weight"  # never applied by H3; the loader wants the key
IMAGE_EDITED = (".self_attn.o_proj.weight", ".mlp.down_proj.weight")  # the two weights such edits write to
IMAGE_SHARD = "model-edited.safetensors"  # the engine reads the shards in name order: this one has to come last

CHUNK, CONNECTIONS = 32 << 20, 16
DTYPES = {"BF16": ("<u2", 2), "F16": ("<f2", 2), "F32": ("<f4", 4)}
QUANTIZED_KEYS = (".comfy_quant", ".weight_scale", ".scale_weight", "scaled_fp8")


def stop(message: str):
    raise SystemExit(f"error: {message}")


def gb(size: float) -> str:
    return f"{size / 1e9:.1f} GB"


# ---------------------------------------------------------------- where the weights come from
@dataclass
class File:
    """One .safetensors file, local (``path``) or on Hugging Face (``url``). ``sha256``: what it has to be, None for a
    local file nobody recorded; ``found``: what it was."""

    name: str
    size: int
    sha256: str | None = None
    path: Path | None = None
    url: str | None = None
    found: str | None = None

    def read(self, start: int, end: int) -> bytes:
        """Bytes start..end-1; a short answer is an error, never a silent gap."""
        if self.path is not None:
            with self.path.open("rb") as handle:
                handle.seek(start)
                data = handle.read(end - start)
            if len(data) != end - start:
                stop(f"{self.path} ends early: {len(data)} of {end - start} bytes at {start}")
            return data
        why: object = ""
        for attempt in range(10):  # about five minutes of a dead line
            try:
                request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}",
                                                                    "User-Agent": "minimax-h3-mlx"})
                with urllib.request.urlopen(request, timeout=60) as answer:
                    if answer.status != 206:  # else the whole file would come, every time
                        stop(f"{self.url}: this server does not send parts of a file. Download the file and give its path")
                    data = answer.read()
                if len(data) == end - start:
                    return data
                why = f"{len(data)} of {end - start} bytes"
            except (OSError, http.client.HTTPException) as exc:  # IncompleteRead is not an OSError
                if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403, 404):
                    stop(f"{self.url}: {exc}. For a gated or private repository, `hf download` the file and give its path")
                why = exc
            time.sleep(min(60, 2 ** attempt))
        stop(f"download of {self.name} failed at byte {start}: {why}")


@dataclass
class Source:
    """What one part of a set is made from."""

    part: str
    files: list[File]
    title: str
    repo: str | None = None
    revision: str | None = None
    licence: str = "see the model's own page"
    by: str = ""
    heads: list[tuple[dict, int]] = field(default_factory=list)  # per file: its tensors, where their bytes start

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)

    def open(self) -> "Source":
        """Read the headers: the names, types, shapes and places of all tensors."""
        for f in self.files:
            if f.size < 8:
                stop(f"{f.name} is not a safetensors file")
            length = struct.unpack("<Q", f.read(0, 8))[0]
            if not 2 <= length <= min(f.size - 8, 100 << 20):
                stop(f"{f.name} is not a safetensors file (a header of {length} bytes)")
            try:
                head = json.loads(f.read(8, 8 + length))
            except ValueError:
                stop(f"{f.name} is not a safetensors file (its header is not JSON)")
            head.pop("__metadata__", None)
            end = 8 + length + max((v["data_offsets"][1] for v in head.values()), default=0)
            if end != f.size:
                stop(f"{f.path or f.name} is not whole: {f.size} bytes, {end} by its own header. Download or copy it again")
            self.heads.append((head, 8 + length))
        self.refuse_quantized()
        for f, (head, _) in zip(self.files, self.heads):  # no gaps and no overlaps, every tensor as long as its shape says
            at = 0
            for name, meta in sorted(head.items(), key=lambda kv: kv[1]["data_offsets"]):
                begin, end = meta["data_offsets"]
                if begin != at or end - begin != math.prod(meta["shape"]) * DTYPES[meta["dtype"]][1]:
                    stop(f"{f.path or f.name}: its header is damaged at {name}. Download or copy it again")
                at = end
        return self

    def refuse_quantized(self) -> None:
        for f, (head, _) in zip(self.files, self.heads):
            marks = sorted({v["dtype"] for v in head.values()} - set(DTYPES))
            if marks or any(k.endswith(QUANTIZED_KEYS) for k in head):
                stop(f"{f.name} is a quantized file ({', '.join(marks) or 'with weight scales'}). This script needs the "
                     "BF16, FP16 or FP32 file of the same model; look for one with bf16 in its name")

    def tensors(self) -> dict[str, tuple[int, dict]]:
        """name -> (number of its file, header entry)."""
        return {name: (n, meta) for n, (head, _) in enumerate(self.heads) for name, meta in head.items()}

    def record(self) -> dict:
        """What SOURCE.json keeps. ``sha256`` is the file's own, for several files that of their list."""
        files = [{"file": f.name, "bytes": f.size, "sha256": f.found or f.sha256} for f in self.files]
        one = files[0]["sha256"] if len(files) == 1 else hashlib.sha256(
            "".join(f"{f['file']} {f['sha256']}\n" for f in files).encode()).hexdigest()
        out = {"title": self.title, "repo": self.repo, "revision": self.revision, "file": files[0]["file"],
               "sha256": one, "licence": self.licence, "by": self.by}
        if len(files) > 1:
            out["file"], out["files"] = ", ".join(f["file"] for f in files), files
        return {k: v for k, v in out.items() if v}


def known_source(entry: dict) -> Source:
    base = f"https://huggingface.co/{entry['repo']}/resolve/{entry['revision']}/"
    return Source(entry["part"], [File(n, size, sha, url=base + n) for n, (size, sha) in entry["files"].items()],
                  entry["title"], entry["repo"], entry["revision"], entry["licence"], entry["by"])


def hub_source(part: str, spec: str) -> Source:
    m = re.fullmatch(r"hf:([\w.-]+/[\w.-]+)@([0-9a-f]{40})/(.+\.safetensors)", spec)
    if not m:
        stop(f"{spec}: write hf:OWNER/NAME@COMMIT/FILE.safetensors with the full 40-digit commit (on the model's page: "
             "Files, History), so that the same command always gives the same weights")
    repo, revision, pattern = m.groups()
    request = urllib.request.Request(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true",
                                     headers={"User-Agent": "minimax-h3-mlx"})
    try:
        with urllib.request.urlopen(request, timeout=30) as answer:
            info = json.load(answer)
    except OSError as exc:
        stop(f"cannot read the file list of {repo}@{revision[:7]}: {exc}")
    files = [File(s["rfilename"], s["size"], s["lfs"]["sha256"],
                  url=f"https://huggingface.co/{repo}/resolve/{revision}/{s['rfilename']}")
             for s in info["siblings"] if s.get("lfs") and fnmatch.fnmatchcase(s["rfilename"], pattern)]
    if not files:
        have = [s["rfilename"] for s in info["siblings"] if s["rfilename"].endswith(".safetensors")]
        stop(f"{repo}@{revision[:7]} has no {pattern}; it has {', '.join(have) or 'no .safetensors file'}")
    card = info.get("cardData") or {}
    return Source(part, files, files[0].name.removesuffix(".safetensors") if len(files) == 1 else repo, repo, revision,
                  card.get("license_name") or card.get("license") or "see the model's own page", repo.split("/")[0])


def local_source(part: str, path: Path) -> Source:
    paths = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    if not paths or not all(p.is_file() for p in paths):
        stop(f"{path}: no such .safetensors file" if not path.is_dir() else f"{path} has no .safetensors file")
    files = [File(p.name, p.stat().st_size, path=p) for p in paths]
    for entry in KNOWN.values():  # a copy of files this script knows: held to their sha256 and named after them
        if entry["part"] == part and {f.name: f.size for f in files} == {n: size for n, (size, _) in entry["files"].items()}:
            source = known_source(entry)
            for f in source.files:
                f.path = next(p for p in paths if p.name == f.name)
            return source
    return Source(part, files, paths[0].stem if len(paths) == 1 else path.name)


def find_source(part: str, spec: str) -> Source | None:
    """The source a --dit, --text-encoder or --image-encoder value names; None for the official part."""
    if spec == OFFICIAL:
        return None
    if spec in KNOWN:
        if KNOWN[spec]["part"] != part:
            stop(f"{spec} is not for {PARTS[part]} but for {PARTS[KNOWN[spec]['part']]}")
        return known_source(KNOWN[spec])
    if spec.startswith("hf:"):
        return hub_source(part, spec)
    path = Path(spec).expanduser()
    if not path.exists():
        stop(f"{PARTS[part]} {spec}: no such file, and not a name from --list")
    return local_source(part, path)


def stream(source: Source, wanted: set[str], keep: Path | None = None):
    """Yield (name, bytes) of the wanted tensors, file by file in file order. Every byte is hashed on the way, and a file
    whose sha256 is not the recorded one stops everything after its last tensor: nothing is put in place before that."""
    for f, (head, base) in zip(source.files, source.heads):
        order = sorted((k for k in head if k in wanted), key=lambda k: head[k]["data_offsets"][0])
        digest, buf, at, got, begun, told = hashlib.sha256(), bytearray(), 0, 0, time.time(), time.time()
        starts = iter(range(0, f.size, CHUNK))
        kept = keep / source.repo.replace("/", "--") / Path(f.name).name if keep and f.path is None else None
        if kept:
            kept.parent.mkdir(parents=True, exist_ok=True)
        copy = kept.with_name(kept.name + ".part").open("wb") if kept else contextlib.nullcontext()
        readers = CONNECTIONS if f.path is None else 2
        with ThreadPoolExecutor(readers) as pool, copy as out:
            waiting = [pool.submit(f.read, s, min(f.size, s + CHUNK)) for s in islice(starts, readers * 2)]
            n = 0
            while waiting:
                data = waiting.pop(0).result()
                s = next(starts, None)
                if s is not None:
                    waiting.append(pool.submit(f.read, s, min(f.size, s + CHUNK)))
                digest.update(data)
                if out:
                    out.write(data)
                buf += data
                got += len(data)
                while n < len(order):
                    a, b = (base + o for o in head[order[n]]["data_offsets"])
                    if b > at + len(buf):
                        break
                    yield order[n], bytes(buf[a - at:b - at])
                    n += 1
                end = at + len(buf)  # bytes before the next wanted tensor are not needed any more
                start = min(end, base + head[order[n]]["data_offsets"][0]) if n < len(order) else end
                if start > at:
                    del buf[:start - at]
                    at = start
                if time.time() - told > 15:
                    told = time.time()
                    print(f"   {gb(got)} of {gb(f.size)}  {got / (told - begun) / 1e6:.0f} MB/s", flush=True)
        f.found = digest.hexdigest()
        if f.sha256 and f.found != f.sha256:
            if kept:
                kept.with_name(kept.name + ".part").unlink()
            stop(f"{f.name}: sha256 {f.found[:16]}…, expected {f.sha256[:16]}…: not the published file; nothing was changed")
        if kept:
            kept.with_name(kept.name + ".part").rename(kept)
        print(f"   {f.name}: sha256 {f.found[:16]}… " + ("as published" if f.sha256 else "(no published one to compare)"),
              flush=True)


def as_array(raw: bytes, meta: dict) -> mx.array:
    kind, _ = DTYPES[meta["dtype"]]
    a = mx.array(np.frombuffer(raw, dtype=kind).reshape(meta["shape"]))
    return a.view(mx.bfloat16) if meta["dtype"] == "BF16" else a


# ---------------------------------------------------------------- the video model
def dit_layout(c: DiTConfig) -> dict[str, tuple[int, ...]]:
    """Every tensor of the DiT in the engine's names, with its shape."""
    hidden, inner, ffn = c.hidden_size, c.inner_dim, c.ffn_hidden_size
    block = {"attn.k_norm.weight": (c.attention_head_dim,), "attn.q_norm.weight": (c.attention_head_dim,),
             "attn.qkv_proj.weight": (3 * inner, hidden), "attn.out_proj.weight": (hidden, inner),
             "mlp.fc1.weight": (2 * ffn, hidden), "mlp.fc2.weight": (hidden, ffn),
             "norm1.weight": (hidden,), "norm2.weight": (hidden,)}
    adaln = {"adaln_proj.linear.weight": (c.adaln_out_features, c.time_embed_dim),
             "adaln_proj.linear.bias": (c.adaln_out_features,)}
    out = {f"blocks.{i}.{k}": v for i in range(c.num_layers) for k, v in {**block, **adaln}.items()}
    out.update({f"token_refiner.blocks.{i}.{k}": v for i in range(c.token_refiner_num_layers) for k, v in block.items()})
    for name, rows, cols in (("audio_patch_proj", hidden, c.audio_latents_dim), ("video_patch_proj", hidden, c.video_patch_dim),
                             ("condition_proj", hidden, c.text_dim), ("final_layer.audio_out", c.audio_latents_dim, hidden),
                             ("final_layer.video_out", c.video_patch_dim, hidden),
                             ("final_layer.adaln_proj.linear", c.final_adaln_out_features, c.time_embed_dim),
                             ("time_embedder.proj_in", c.time_embed_hidden_size, c.timestep_input_dim),
                             ("time_embedder.proj_out", c.time_embed_dim, c.time_embed_hidden_size)):
        out[f"{name}.weight"], out[f"{name}.bias"] = (rows, cols), (rows,)
    out.update({"final_layer.norm.weight": (hidden,), "token_refiner.final_norm.weight": (hidden,),
                "rope.inv_freq": (c.rope_inv_freq_len,)})
    return out


def dit_names(source: Source, config: DiTConfig) -> dict[str, str]:
    """The file's tensor names -> the engine's; stops when the file is not a whole H3 video model."""
    have, want = source.tensors(), dit_layout(config)
    prefix = next((p for p in DIT_PREFIXES if any(k.startswith(p + "blocks.0.") for k in have)), None)
    if prefix is None:
        stop(f"{source.files[0].name} is not an H3 video model: no blocks.0 in it (it starts with {', '.join(list(have)[:3])})")
    names = {k: k[len(prefix):] for k in have if k.startswith(prefix)}
    check_fit(source, {v: tuple(have[k][1]["shape"]) for k, v in names.items()}, want, "an H3 video model", DIT_OPTIONAL)
    return names


def check_fit(source: Source, have: dict, want: dict, what: str, optional=frozenset()) -> None:
    lost, more = sorted(set(want) - set(have) - set(optional)), sorted(set(have) - set(want))
    other = [f"{k} {have[k]} instead of {want[k]}" for k in sorted(set(want) & set(have)) if tuple(have[k]) != tuple(want[k])]
    if lost or more or other:
        parts = [f"{len(x)} {label} (e.g. {', '.join(x[:3])})" for x, label in
                 ((lost, "tensors missing"), (more, "unknown tensors"), (other, "with another shape")) if x]
        stop(f"{source.title} does not fit {what}: {'; '.join(parts)}. A pruned model or one of another size cannot be "
             "converted")


def dit_dtype(key: str):
    return mx.float32 if key.startswith(DIT_FLOAT32) else mx.bfloat16


def stem_of(key: str) -> str:
    return f"block_{int(key.split('.')[1]):03d}" if key.startswith("blocks.") else "static"


def is_projection(key: str) -> bool:
    return key.startswith("blocks.") and key.split(".", 2)[2].removesuffix(".weight") in LAYERS


def held_at_most(source: Source, names: dict[str, str]) -> int:
    """Bytes of unfinished blocks in memory at the worst moment, from the order of the tensors in the file."""
    left: dict[str, int] = {}
    for key in names.values():
        left[stem_of(key)] = left.get(stem_of(key), 0) + 1
    held, most = {}, 0
    for head, _ in source.heads:
        for name in sorted((k for k in head if k in names), key=lambda k: head[k]["data_offsets"][0]):
            stem = stem_of(names[name])
            a, b = head[name]["data_offsets"]
            held[stem] = held.get(stem, 0) + b - a
            most = max(most, sum(held.values()))
            left[stem] -= 1
            if not left[stem]:
                held.pop(stem)
    return most


def official_rows(models: Path, key: str, start: int, end: int) -> mx.array | None:
    """Some rows of an official DiT on this Mac (the BF16 Ref2VA one or the INT8 one), None without one."""
    for folder in (models / "MiniMax-H3" / "Ref2VA" / "transformer", models / "MiniMax-H3-MLX-Argus-Calibrated-INT8"):
        try:
            index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
            part = {n: mx.load(str(folder / index[f"{key}.{n}"]))[f"{key}.{n}"][start:end]
                    for n in ("weight", "scales", "biases") if f"{key}.{n}" in index}
            if "scales" not in part:
                return part["weight"].astype(mx.float32)
            quant = json.loads((folder / "quant_config.json").read_text())
            return mx.dequantize(part["weight"], part["scales"], part["biases"], group_size=int(quant["group_size"]),
                                 bits=int(quant["bits"])).astype(mx.float32)
        except (OSError, ValueError, KeyError, RuntimeError):
            continue
    return None


def check_row_order(source: Source, names: dict[str, str], config: DiTConfig, models: Path) -> str:
    """The attention rows really are in ComfyUI's order: head 0's keys lie after all queries, not after head 0's. Compared
    with the official model where there is one, before anything is downloaded."""
    key, n = "blocks.0.attn.qkv_proj", config.attention_head_dim
    official = official_rows(models, key, n, 2 * n)
    if official is None:
        return "row order not compared (no official video model here)"
    name = next(k for k, v in names.items() if v == f"{key}.weight")
    number, meta = source.tensors()[name]
    begin = source.heads[number][1] + meta["data_offsets"][0]
    row = meta["shape"][1] * DTYPES[meta["dtype"]][1]

    def likeness(first: int) -> float:
        raw = source.files[number].read(begin + first * row, begin + (first + n) * row)
        w = as_array(raw, dict(meta, shape=[n, meta["shape"][1]])).astype(mx.float32)
        return float((w * official).sum() / (mx.linalg.norm(w) * mx.linalg.norm(official) + 1e-12))

    comfy, raw_order = likeness(config.inner_dim), likeness(n)
    if raw_order > comfy:
        stop(f"{source.title}: its attention rows are not in ComfyUI's order (likeness to the official model {comfy:.2f}, "
             f"{raw_order:.2f} as they are). It is not a ComfyUI file")
    if comfy < 0.5:
        stop(f"{source.title}: its first attention weight is not related to MiniMax H3's (likeness {comfy:.2f})")
    return f"row order checked against the official model (likeness {comfy:.3f}, {raw_order:.3f} in the other order)"


def to_engine(key: str, w: mx.array, config: DiTConfig) -> mx.array:
    """One tensor of the file as the engine keeps it, before any quantization."""
    if key.endswith("attn.qkv_proj.weight"):
        return qkv_rows_to_interleaved(w, w.shape[0] // (3 * config.attention_head_dim), config.attention_head_dim)
    return w


def convert_dit(source: Source, out: Path, store: Path, config: DiTConfig, names: dict[str, str], *,
                keep_projections: bool = False, keep: Path | None = None) -> None:
    left: dict[str, int] = {}
    for key in names.values():
        left[stem_of(key)] = left.get(stem_of(key), 0) + 1
    heads = {name: meta for name, (_, meta) in source.tensors().items()}
    held: dict[str, dict] = {}
    weight_map, blocks = {}, {}
    for name, raw in stream(source, set(names), keep):
        key = names[name]
        stem = stem_of(key)
        held.setdefault(stem, {})[key] = to_engine(key, as_array(raw, heads[name]), config)
        left[stem] -= 1
        if left[stem]:
            continue
        tensors = held.pop(stem)
        if stem != "static":
            index, codes, layers = int(stem[6:]), {}, {}
            for path in LAYERS:
                full = f"blocks.{index}.{path}.weight"
                q, scale, hb = convert_weight(tensors[full] if keep_projections else tensors.pop(full))
                mx.eval(q, scale)
                codes[f"{path}.codes"], codes[f"{path}.scale"] = q, scale
                layers[path] = {"hb": int(hb), "shape": [int(v) for v in q.shape], "source_quantized": False}
            file = store / f"{stem}.safetensors"
            mx.save_safetensors(str(file), codes)
            blocks[str(index)] = {"file": file.name, "sha256": sha256_file(file), "bytes": file.stat().st_size,
                                  "layers": layers}
            del codes
        tensors = {k: v.astype(dit_dtype(k)) for k, v in tensors.items()}
        mx.save_safetensors(str(out / f"{stem}.safetensors"), tensors, metadata={"format": "mlx"})
        weight_map.update({k: f"{stem}.safetensors" for k in tensors})
        del tensors
        mx.clear_cache()
    (out / "config.json").write_text(json.dumps({"_class_name": "MiniMaxH3DiTModel", **asdict(config)}, indent=2) + "\n")
    write_index(out, weight_map)
    record = {**source.record(), "tool": TOOL}
    (store / MANIFEST_NAME).write_text(json.dumps({
        "format": FORMAT,
        "recipe": {"rotation": "block-diagonal orthonormal Hadamard along K", "max_hadamard_block": 256,
                   "weights": "symmetric int8 per output channel, scale = absmax / 127",
                   "activations": "symmetric int8 per token after the same rotation (at run time)"},
        "source": {**record, "num_layers": config.num_layers},
        "tool": {"script": TOOL, "git": git_version(), "mlx": mx.__version__, "device": "cpu"},
        "blocks": blocks}, indent=1, sort_keys=True))
    write_source(out, record, "attention rows put in the engine's order; the four big projections of every block are in "
                 "the W8A8 store beside this folder" + (" and also here" if keep_projections else ", not here"),
                 projections=bool(keep_projections))


# ---------------------------------------------------------------- the text encoder
def encoder_key(name: str) -> str | None:
    """The engine's name of a Qwen3-VL tensor; None for one of neither naming."""
    if name.startswith(("model.language_model.", "model.visual.", "lm_head.")):
        return name
    if name.startswith("visual."):
        return "model." + name
    return "model.language_model." + name[len("model."):] if name.startswith("model.") else None


def encoder_layout(text: dict, layers: int) -> dict[str, tuple[int, ...]]:
    hidden, ffn, dim = text["hidden_size"], text["intermediate_size"], text["head_dim"]
    q, kv = text["num_attention_heads"] * dim, text["num_key_value_heads"] * dim
    layer = {"input_layernorm.weight": (hidden,), "post_attention_layernorm.weight": (hidden,),
             "mlp.down_proj.weight": (hidden, ffn), "mlp.gate_proj.weight": (ffn, hidden), "mlp.up_proj.weight": (ffn, hidden),
             "self_attn.k_norm.weight": (dim,), "self_attn.q_norm.weight": (dim,),
             "self_attn.q_proj.weight": (q, hidden), "self_attn.k_proj.weight": (kv, hidden),
             "self_attn.v_proj.weight": (kv, hidden), "self_attn.o_proj.weight": (hidden, q)}
    out = {f"model.language_model.layers.{i}.{k}": v for i in range(layers) for k, v in layer.items()}
    out["model.language_model.embed_tokens.weight"] = (text["vocab_size"], hidden)
    return out


def official_encoder(models: Path) -> Path:
    """An official text encoder on this Mac, the BF16 or the 4-bit one: its config.json and final norm are used."""
    for folder in (models / "MiniMax-H3" / "FL2VA" / "text_encoder", models / "MiniMax-H3-MLX-TextEncoder-4bit"):
        with contextlib.suppress(OSError, ValueError, KeyError):
            shard = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"][TE_NORM]
            if (folder / shard).is_file() and (folder / "config.json").is_file():
                return folder
    stop(f"no official text encoder in {models}: MiniMax-H3/FL2VA/text_encoder or MiniMax-H3-MLX-TextEncoder-4bit has to "
         "be there first (docs/install.md); its config.json and vision tower are used")


def encoder_names(source: Source, text: dict, layers: int) -> dict[str, str]:
    """The tensors H3 needs, the file's names -> the engine's. Later layers, the final norm, the output head and the vision
    tower are left out."""
    have, want = source.tensors(), encoder_layout(text, layers)
    names = {}
    for k in have:
        key = encoder_key(k)
        if key is None:
            stop(f"{source.files[0].name} is not a Qwen3-VL text encoder: {k}")
        m = re.match(r"model\.language_model\.layers\.(\d+)\.", key)
        if m and int(m[1]) < layers or key == "model.language_model.embed_tokens.weight":
            names[k] = key
    check_fit(source, {v: tuple(have[k][1]["shape"]) for k, v in names.items()}, want, f"H3's text encoder ({layers} layers)")
    return names


def quantize_encoder(key: str, w: mx.array) -> dict[str, mx.array]:
    """One tensor in 4 bit, or as it is where its rows do not divide into groups (the norms)."""
    if w.ndim != 2 or w.shape[-1] % TE_GROUP:
        return {key: w}
    q, scales, biases = mx.quantize(w, group_size=TE_GROUP, bits=TE_BITS)
    root = key[:-len("weight")]
    return {key: q, root + "scales": scales, root + "biases": biases}


def convert_encoder(source: Source, out: Path, official: Path, names: dict[str, str], layers: int, *,
                    keep: Path | None = None) -> None:
    def stem(key: str) -> str:
        m = re.match(r"model\.language_model\.layers\.(\d+)\.", key)
        return f"layer_{int(m[1]):03d}" if m else "static"

    left: dict[str, int] = {}
    for key in names.values():
        left[stem(key)] = left.get(stem(key), 0) + 1
    heads = {name: meta for name, (_, meta) in source.tensors().items()}
    held: dict[str, dict] = {}
    weight_map, count = {}, {"quantized_tensors": 0, "source_bytes": 0, "output_bytes": 0}

    def write(name: str, tensors: dict[str, mx.array]) -> None:
        done: dict[str, mx.array] = {}
        for key, w in tensors.items():
            made = quantize_encoder(key, w)
            count["quantized_tensors"] += len(made) == 3
            count["source_bytes"] += w.nbytes
            done.update(made)
        count["output_bytes"] += sum(v.nbytes for v in done.values())
        mx.save_safetensors(str(out / f"{name}.safetensors"), done, metadata={"format": "mlx"})
        weight_map.update({k: f"{name}.safetensors" for k in done})
        mx.clear_cache()

    norm = json.loads((official / "model.safetensors.index.json").read_text())["weight_map"][TE_NORM]
    left["static"] += 1  # the norm is the last one: the community files leave it out
    for name, raw in stream(source, set(names), keep):
        key = names[name]
        held.setdefault(stem(key), {})[key] = as_array(raw, heads[name]).astype(mx.bfloat16)
        left[stem(key)] -= 1
        if not left[stem(key)]:
            write(stem(key), held.pop(stem(key)))
    write("static", {**held.pop("static"), TE_NORM: mx.load(str(official / norm))[TE_NORM].astype(mx.bfloat16)})
    write_index(out, weight_map)
    shutil.copy(official / "config.json", out / "config.json")
    (out / "quant_config.json").write_text(json.dumps(
        {"bits": TE_BITS, "group_size": TE_GROUP, "num_layers": layers, **count}, indent=2, sort_keys=True) + "\n")
    write_source(out, {**source.record(), "tool": TOOL}, f"the first {layers} language layers in {TE_BITS} bit, groups of "
                 f"{TE_GROUP}; without the vision tower")


# ---------------------------------------------------------------- the text encoder for pictures
def carry_over(ours: mx.array, base: mx.array, edited: mx.array) -> mx.array | None:
    """ours + (edited - base) as BF16; None where nothing was edited."""
    delta = edited.astype(mx.float32) - base.astype(mx.float32)
    if not float(mx.abs(delta).max()):
        return None
    return (ours.astype(mx.float32) + delta).astype(mx.bfloat16)


def image_names(source: Source, own: dict[str, str]) -> dict[str, str]:
    """All language tensors of a Qwen3-VL-4B file that P-Image's encoder has too, the file's names -> the engine's."""
    names = {k: encoder_key(k) for k in source.tensors()}
    names = {k: v for k, v in names.items() if v and v.startswith("model.language_model.") and v in own}
    lost = sorted({k for k in own if k.endswith(IMAGE_EDITED)} - set(names.values()))
    if lost:
        stop(f"{source.title} does not fit P-Image's text encoder (Qwen3-VL-4B): {len(lost)} tensors missing (e.g. {lost[0]})")
    return names


def convert_image_encoder(source: Source, base: Source, out: Path, p_image: Path, *, keep: Path | None = None) -> None:
    own = json.loads((p_image / "text_encoder" / "model.safetensors.index.json").read_text())["weight_map"]
    plain, other, changed, elsewhere = {}, {}, {}, []
    for origin in (base, source):
        names, heads = image_names(origin, own), {n: meta for n, (_, meta) in origin.tensors().items()}
        for name, raw in stream(origin, set(names), keep):
            key = names[name]
            if not key.endswith(IMAGE_EDITED):  # only looked at: is it the same in both?
                if origin is base:
                    other[key] = hashlib.sha256(raw).digest()
                elif other.pop(key, None) != hashlib.sha256(raw).digest():
                    elsewhere.append(key)
                continue
            w = as_array(raw, heads[name])
            if origin is base:
                plain[key] = w
                continue
            ours = mx.load(str(p_image / "text_encoder" / own[key]))[key]
            if not ours.shape == w.shape == plain[key].shape:
                stop(f"{source.title}: {key} is {w.shape}, P-Image's {ours.shape}")
            new = carry_over(ours, plain.pop(key), w)
            if new is not None:
                mx.eval(new)
                changed[key] = new
    if not changed:
        stop(f"{source.title} has the same weights as {base.title}: nothing to carry over")
    if elsewhere:
        print(f"   note: {len(elsewhere)} other tensors differ too and are not carried over (e.g. {elsewhere[0]})", flush=True)
    for item in p_image.iterdir():
        if item.name not in ("text_encoder", "SOURCE.json") and not item.name.startswith("."):
            link(out / item.name, item)
    folder = out / "text_encoder"
    folder.mkdir()
    for item in (p_image / "text_encoder").iterdir():
        if item.name != "model.safetensors.index.json" and not item.name.startswith("."):
            link(folder / item.name, item)
    mx.save_safetensors(str(folder / IMAGE_SHARD), changed, metadata={"format": "mlx"})
    write_index(folder, {**own, **{k: IMAGE_SHARD for k in changed}})
    write_source(out, {**source.record(), "tool": TOOL}, f"P-Image-OSS's own text encoder plus the difference between "
                 f"this model and {base.repo or base.title} in {len(changed)} weights; the rest are links to P-Image-OSS",
                 base=base.record(), tensors=len(changed))


def link(path: Path, target: Path) -> None:
    """A relative link, so the models folder can move as a whole. The set's folder is renamed once, on the same level."""
    path.symlink_to(os.path.relpath(target.resolve(), path.parent.resolve()))


# ---------------------------------------------------------------- the set
def write_index(folder: Path, weight_map: dict[str, str]) -> None:
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=1, sort_keys=True))


def write_source(folder: Path, record: dict, changes: str, **more) -> None:
    """The note beside converted weights: where they are from and that they were changed. Written last: a folder without
    it is not finished."""
    (folder / "SOURCE.json").write_text(json.dumps({**record, "changes": changes, **more}, indent=1, ensure_ascii=False))


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def made_from(folder: Path, source: Source) -> bool:
    """Whether a finished folder was made from this source. The sha256 or the commit decides, never the repository's
    name: that one can change."""
    note = read_json(folder / "SOURCE.json")
    if not note:
        return False
    for f in source.files:
        if f.sha256 is None and f.path is not None:  # a local file nobody recorded: read it once to know
            f.sha256 = sha256_file(f.path)
    record = source.record()
    if note.get("sha256") and note["sha256"] == record.get("sha256"):
        return True
    same_file = note.get("file", record["file"]) == record["file"]
    return bool(source.revision) and note.get("revision") == source.revision and same_file


def store_fits(folder: Path, store: Path) -> bool:
    """The W8A8 store beside a video model is whole and from the same file."""
    manifest = read_json(store / MANIFEST_NAME)
    blocks = manifest.get("blocks") or {}
    return (bool(blocks) and (manifest.get("source") or {}).get("sha256") == read_json(folder / "SOURCE.json").get("sha256")
            and all((store / e["file"]).is_file() and (store / e["file"]).stat().st_size == e["bytes"] for e in blocks.values()))


def made_by_us(folder: Path) -> str | None:
    """What a part's folder was made from; "" where nothing would be lost (no folder, an empty one, a link), None for a folder
    without our note."""
    if folder.is_symlink() or not folder.is_dir() or not any(folder.iterdir()):
        return ""
    note = read_json(folder / "SOURCE.json") or read_json(folder / MANIFEST_NAME).get("source")
    return (note.get("title") or note.get("file") or "unknown") if isinstance(note, dict) and note else None


def beside(folder: Path, what: str) -> Path:
    """Our own folder for the time of the work, "new" or "old". Nobody types this name, so the next run may delete what a
    killed one left; a ``transformer.old`` that somebody keeps there stays."""
    return folder.with_name(f".{folder.name}.convert-community-model-{what}")


@contextlib.contextmanager
def building(*folders: Path):
    """Work beside the folders; all of them take their places together at the end, none after an error."""
    partial = [beside(f, "new") for f in folders]
    for p in partial:
        shutil.rmtree(p, ignore_errors=True)
        p.mkdir(parents=True)
    try:
        yield partial
        for p, folder in zip(partial, folders):
            old = beside(folder, "old")
            shutil.rmtree(old, ignore_errors=True)
            if folder.is_symlink():
                folder.unlink()
            elif folder.exists():
                folder.rename(old)
            p.rename(folder)
            shutil.rmtree(old, ignore_errors=True)
    finally:
        for p in partial:
            shutil.rmtree(p, ignore_errors=True)


@contextlib.contextmanager
def one_at_a_time(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    handle = os.open(folder, os.O_RDONLY)
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            stop(f"another run is working on {folder}")
        yield
    finally:
        os.close(handle)


def result_size(part: str, source: Source, names: dict[str, str], keep_projections: bool = False) -> int:
    """Bytes the finished part takes, from the header alone."""
    have, total = source.tensors(), 0
    for name, key in names.items():
        shape = have[name][1]["shape"]
        count = int(np.prod(shape))
        if part == "transformer" and is_projection(key):
            total += count + 4 * shape[0] + (2 * count if keep_projections else 0)
        elif part == "transformer":
            total += count * (4 if dit_dtype(key) == mx.float32 else 2)
        elif part == "text_encoder" and len(shape) == 2 and shape[1] % TE_GROUP == 0:
            total += count * TE_BITS // 8 + 2 * 2 * shape[0] * (shape[1] // TE_GROUP)
        elif part == "text_encoder" or key.endswith(IMAGE_EDITED):
            total += 2 * count
    return total


class ListModels(argparse.Action):
    """--list, like --help: print and leave while the arguments are read."""

    def __call__(self, *_):
        for name, entry in SETS.items():
            print(f"{name}: {entry['title']}")
            for part, flag in PARTS.items():
                k = KNOWN[entry[part]]
                size = sum(s for s, _ in k["files"].values())
                print(f"  {flag:16} {entry[part]:22} {k['title']}, by {k['by']}; {k['licence']}\n"
                      f"  {'':16} {'':22} https://huggingface.co/{k['repo']} at {k['revision'][:7]}, {gb(size)}")
        raise SystemExit(0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="?", help=f"the set: {', '.join(SETS)}, or a name of your own with at least one of the "
                    "three options below")
    for part, flag in PARTS.items():
        ap.add_argument(flag, metavar="MODEL", dest=part, help={
            "transformer": "the video model", "text_encoder": "the text encoder of clips",
            "p-image": "the text encoder of pictures (P-Image-OSS)"}[part] + ": a name from --list, official, a file or "
            "folder, or hf:OWNER/NAME@COMMIT/FILE.safetensors")
    ap.add_argument("--models", type=Path, default=Path("models"), help="the models folder (default: models)")
    ap.add_argument("--keep-projections", action="store_true", help="keep the video model's four big projections in BF16 "
                    "too, about 40 GB more: for running without --w8a8-weights, or for build_stream_quant.py")
    ap.add_argument("--keep-original", type=Path, metavar="DIR", help="also save the downloaded files in DIR, "
                    "one folder per repository")
    ap.add_argument("--dry-run", action="store_true", help="fetch the headers only, print the sizes and write nothing")
    ap.add_argument("--list", action=ListModels, nargs=0, help="the models this script knows, and exit")
    license_gate.add_argument(ap)
    args = ap.parse_args(argv)
    license_gate.gate(args, "converting a community model", args.models.expanduser())
    if not args.name or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,40}", args.name) or args.name == OFFICIAL:
        ap.error(f"give a set: {', '.join(SETS)}, or a name of your own (small letters, digits, . _ -)")
    preset = SETS.get(args.name, {})
    wanted = {part: getattr(args, part) or preset.get(part, OFFICIAL) for part in PARTS}
    if all(v == OFFICIAL for v in wanted.values()):
        ap.error(f"{args.name}: every part would be the official one; give --dit, --text-encoder or --image-encoder")
    mx.set_default_device(mx.cpu)
    models = args.models.expanduser()
    root = models / "community" / args.name
    sources = {part: find_source(part, spec) for part, spec in wanted.items()}

    config, p_image = DiTConfig(), models / "P-Image-OSS"
    todo, names, need = [], {}, 0
    there = next(p for p in (models, *models.resolve().parents) if p.exists())
    keep = args.keep_original
    if keep and next(p for p in (keep, *keep.resolve().parents) if p.exists()).stat().st_dev != there.stat().st_dev:
        keep = None  # the downloads go to another disk
    for part, source in sources.items():
        if source is None:
            print(f"{part:13} official")
            continue
        folder = root / part
        done = made_from(folder, source)
        if part == "transformer":
            whole = not args.keep_projections or read_json(folder / "SOURCE.json").get("projections")
            done = done and whole and store_fits(folder, root / "w8a8")
        if done:
            print(f"{part:13} {source.title}: there already")
            continue
        source.open()
        fetched, notes = sum(f.size for f in source.files if f.path is None), []
        for old in (folder, *([root / "w8a8"] if part == "transformer" else [])):
            made = made_by_us(old)
            if made is None:
                stop(f"{old} is there, but it was not made by this script. Move it away or take another name for the set")
            if made:
                notes.append(f"replaces {old.name}: {made}")
        if part == "transformer":
            names[part] = dit_names(source, config)
            held = held_at_most(source, names[part])
            memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            if held > memory / 2:
                stop(f"{source.title}: its tensors lie so mixed in the file that {gb(held)} would be held in memory at once")
            notes.append(check_row_order(source, names[part], config, models))
        elif part == "text_encoder":
            official = official_encoder(models)
            text = json.loads((official / "config.json").read_text())["text_config"]
            names[part] = encoder_names(source, text, H3_LAYERS)
        else:
            index = p_image / "text_encoder" / "model.safetensors.index.json"
            if not index.is_file():
                stop(f"{p_image} is not there: --image-encoder changes P-Image-OSS's own text encoder, so fetch that first "
                     "(docs/image.md), or leave this part out with --image-encoder official")
            base = known_source(IMAGE_BASE).open()
            fetched += sum(f.size for f in base.files)
            notes.append(f"with {base.repo}, {gb(base.size)}, to find the changes")
            names[part] = image_names(source, json.loads(index.read_text())["weight_map"])
        size = result_size(part, source, names[part], args.keep_projections)
        need += size + (fetched if keep else 0)
        todo.append(part)
        most = "at most " if part == "p-image" else ""  # how many weights were changed shows only when they are read
        print(f"{part:13} {source.title} ({source.licence}): download {gb(fetched)}, result {most}{gb(size)}"
              + "".join(f"\n{'':13} {n}" for n in notes))
    print(f"needs {gb(need)} of disk, {gb(shutil.disk_usage(there).free)} free in {models}")
    if args.dry_run:
        return 0

    parts = {part: source.title if source else None for part, source in sources.items()}
    title = preset["title"] if preset and all(wanted[p] == preset[p] for p in PARTS) else " + ".join(filter(None, parts.values()))
    with one_at_a_time(root):
        for part in (*PARTS, "w8a8"):  # what a run that was killed left behind
            shutil.rmtree(beside(root / part, "new"), ignore_errors=True)
            if (root / part).exists():
                shutil.rmtree(beside(root / part, "old"), ignore_errors=True)
        free = shutil.disk_usage(there).free
        if need > free - 2e9:
            stop(f"not enough disk: {gb(need)} needed, {gb(free)} free")
        (root / "set.json").write_text(json.dumps(  # before the work: a set with a part that is not there yet is not whole
            {"format": SET_FORMAT, "name": args.name, "title": title, "parts": parts}, indent=1, ensure_ascii=False) + "\n")
        for part in todo:
            source, folder, begun = sources[part], root / part, time.time()
            print(f"{part}: {source.title}", flush=True)
            if part == "transformer":
                with building(root / "w8a8", folder) as (store, out):
                    convert_dit(source, out, store, config, names[part], keep_projections=args.keep_projections,
                                keep=args.keep_original)
            elif part == "text_encoder":
                with building(folder) as (out,):
                    convert_encoder(source, out, official, names[part], H3_LAYERS, keep=args.keep_original)
            else:
                with building(folder) as (out,):
                    convert_image_encoder(source, base, out, p_image, keep=args.keep_original)
            print(f"   done in {time.time() - begun:.0f} s: {folder}", flush=True)
    print(f"the set {args.name} is ready: {root}")
    flags = [f"--transformer {root / 'transformer'} --w8a8-weights {root / 'w8a8'}" if sources["transformer"] else "",
             f"--text-encoder {root / 'text_encoder'}" if sources["text_encoder"] else ""]
    if any(flags):
        print("clips:    " + " ".join(f for f in flags if f))
    if sources["p-image"]:
        print(f"pictures: --p-image {root / 'p-image'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
