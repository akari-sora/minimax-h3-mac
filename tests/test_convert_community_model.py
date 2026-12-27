"""scripts/convert_community_model.py on tiny synthetic models: the same weights as the engine's own builders make, the
engine loads them, and a file that does not fit or is not the published one changes nothing. CPU only, no network.

    ./.venv/bin/python -m pytest -q tests/test_convert_community_model.py
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")]
MLX_DEFAULT_DEVICE = "cpu"

import build_stream_quant  # noqa: E402
import convert_community_model as ccm  # noqa: E402
import convert_int8_w8a8  # noqa: E402
import quantize_text_encoder  # noqa: E402
from mlx_vlm.models.qwen3_vl.language import Qwen3VLModel  # noqa: E402
from test_quantized_text_loader import config as text_config  # noqa: E402
from test_quantized_text_loader import write_source as write_official_encoder  # noqa: E402
from test_streaming_block import config, inputs, write_checkpoint  # noqa: E402

from minimax_h3_mlx.adaln import ModulationCache  # noqa: E402
from minimax_h3_mlx.dit import MiniMaxH3DiT  # noqa: E402
from minimax_h3_mlx.generate_cli import main as generate_main  # noqa: E402
from minimax_h3_mlx.image_cli import main as image_main  # noqa: E402
from minimax_h3_mlx.load import is_fp32_key  # noqa: E402
from minimax_h3_mlx.streaming import load_streaming_dit  # noqa: E402
from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder  # noqa: E402
from minimax_h3_mlx.w8a8 import refuse_mixed_models  # noqa: E402

PREFIX = "model.diffusion_model."
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def comfy_rows(w: mx.array, dim: int) -> mx.array:
    """Per-head rows -> [q_all; k_all; v_all], written out by hand so it does not lean on the script's own reshape."""
    heads = w.shape[0] // (3 * dim)
    return mx.concatenate([w[(h * 3 + part) * dim:(h * 3 + part + 1) * dim] for part in range(3) for h in range(heads)])


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A models folder, a tiny DiT in the engine's own layout and the same one as a ComfyUI file."""
    mx.random.seed(3)
    cfg = config()
    monkeypatch.setattr(ccm, "DiTConfig", lambda: cfg)
    monkeypatch.setattr(ccm, "H3_LAYERS", 1)
    models = tmp_path / "models"
    models.mkdir()
    model = MiniMaxH3DiT(cfg)
    model.update_modules({})
    state = {k: v.astype(mx.float32 if is_fp32_key(k) else mx.bfloat16) for k, v in tree_flatten(model.parameters())}
    model.load_weights(list(state.items()))
    mx.eval(model.parameters())
    native = tmp_path / "native"
    native.mkdir()
    write_checkpoint(native, model, cfg, quantized=False)
    state["rope.inv_freq"] = mx.arange(cfg.rope_inv_freq_len).astype(mx.float32)
    comfy = {PREFIX + k: comfy_rows(v, cfg.attention_head_dim) if k.endswith("qkv_proj.weight") else v for k, v in state.items()}
    file = tmp_path / "tiny_bf16.safetensors"
    mx.save_safetensors(str(file), comfy)
    return type("World", (), dict(tmp=tmp_path, cfg=cfg, models=models, native=native, comfy=comfy, file=file, state=state,
                                  out=models / "community" / "mine"))


def run(world, *args) -> int:
    return ccm.main(["mine", *map(str, args), "--models", str(world.models)])


def error(world, *args) -> str:
    with pytest.raises(SystemExit) as e:
        run(world, *args)
    return str(e.value)


def tensors(folder: Path) -> dict[str, mx.array]:
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for name in set(index.values()):
        out.update(mx.load(str(folder / name)))
    assert set(out) == set(index)
    return out


def same(a: mx.array, b: mx.array) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and mx.array_equal(a, b).item()


class Answer(io.BytesIO):
    status = 206


class Hub:
    """Hugging Face without a network: files by their address, byte ranges, and the file list of a repository."""

    def __init__(self, monkeypatch):
        self.files, self.api, self.asked = {}, {}, []
        monkeypatch.setattr(ccm.urllib.request, "urlopen", self.open)
        monkeypatch.setattr(ccm.time, "sleep", lambda s: None)

    def open(self, request, timeout=None):
        url, ask = request.full_url, request.get_header("Range")
        self.asked.append(url)
        if url in self.api:
            return io.BytesIO(json.dumps(self.api[url]).encode())
        if url not in self.files:
            raise ccm.urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        a, b = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", ask).groups())
        return Answer(self.files[url].read_bytes()[a:b + 1])

    def entry(self, part, paths, repo="someone/model", title="Tiny", **changed):
        for p in paths:
            self.files[f"https://huggingface.co/{repo}/resolve/{COMMIT}/{p.name}"] = p
        return {"part": part, "title": title, "by": "someone", "licence": "Apache-2.0", "repo": repo, "revision": COMMIT,
                "files": {p.name: (p.stat().st_size, changed.get("sha256") or sha(p)) for p in paths}}


@pytest.fixture
def hub(monkeypatch):
    return Hub(monkeypatch)


# ---------------------------------------------------------------- the video model
def test_video_model_gives_the_same_output(world):
    """Converted with its projections and loaded by the engine: the output of the model the ComfyUI file was made from."""
    assert run(world, "--dit", world.file, "--keep-projections") == 0
    args = inputs(world.cfg)
    outs = []
    for folder in (world.native, world.out / "transformer"):
        model, provider = load_streaming_dit(folder)
        cache = ModulationCache.build_streaming(model, provider, args[3], dtype=mx.float32)
        outs.append(model(*args, modulation_cache=cache, block_provider=provider))
        mx.eval(outs[-1])
    assert same(outs[0][0], outs[1][0]) and same(outs[0][1], outs[1][1])


def test_store_is_the_one_the_engine_builder_makes(world):
    assert run(world, "--dit", world.file) == 0
    ours, theirs = world.out / "w8a8", world.tmp / "theirs"
    assert convert_int8_w8a8.main(["--transformer", str(world.native), "--out", str(theirs)]) == 0
    a, b = (json.loads((d / ccm.MANIFEST_NAME).read_text()) for d in (ours, theirs))
    assert a["format"] == b["format"] and set(a["blocks"]) == set(b["blocks"]) == {"0", "1"}
    assert a["source"]["num_layers"] == world.cfg.num_layers == b["source"]["num_layers"]
    for i in a["blocks"]:
        assert a["blocks"][i]["sha256"] == sha(ours / a["blocks"][i]["file"])
        x, y = (mx.load(str(d / m["blocks"][i]["file"])) for d, m in ((ours, a), (theirs, b)))
        assert set(x) == set(y) and all(same(x[k], y[k]) for k in x)
        for path, layer in a["blocks"][i]["layers"].items():
            assert {k: layer[k] for k in ("hb", "shape")} == {k: b["blocks"][i]["layers"][path][k] for k in ("hb", "shape")}


def test_everything_but_the_projections_stays_as_it_is(world):
    assert run(world, "--dit", world.file) == 0
    made = tensors(world.out / "transformer")
    assert set(made) == {k for k in world.state if not ccm.is_projection(k)}
    assert all(same(made[k], world.state[k]) for k in made)
    note = json.loads((world.out / "transformer" / "SOURCE.json").read_text())
    manifest = json.loads((world.out / "w8a8" / ccm.MANIFEST_NAME).read_text())
    assert note["sha256"] == manifest["source"]["sha256"] == sha(world.file) and note["file"] == world.file.name
    assert json.loads((world.out / "set.json").read_text()) == {
        "format": ccm.SET_FORMAT, "name": "mine", "title": "tiny_bf16",
        "parts": {"transformer": "tiny_bf16", "text_encoder": None, "p-image": None}}
    assert sorted(p.name for p in world.out.iterdir()) == ["set.json", "transformer", "w8a8"]


def test_the_engine_refuses_a_store_of_another_model(world):
    run(world, "--dit", world.file)
    theirs = world.tmp / "official-store"
    convert_int8_w8a8.main(["--transformer", str(world.native), "--out", str(theirs)])
    ours, store = world.out / "transformer", world.out / "w8a8"
    assert refuse_mixed_models(ours, store) is None and refuse_mixed_models(world.native, theirs) is None
    assert refuse_mixed_models(world.native, None) is None  # the official model runs without a store, this one does not
    assert f"add --w8a8-weights {store}" in refuse_mixed_models(ours, None)
    run(world, "--dit", world.file, "--keep-projections")
    assert refuse_mixed_models(ours, None) is None
    again = world.tmp / "again"  # the engine's other builder on that folder: the store says where it is from as well
    convert_int8_w8a8.main(["--transformer", str(ours), "--out", str(again)])
    assert refuse_mixed_models(ours, again) is None and "is made from tiny_bf16" in refuse_mixed_models(world.native, again)
    assert "is made from the official model" in refuse_mixed_models(ours, theirs)
    assert "is made from tiny_bf16" in refuse_mixed_models(world.native, store)
    assert refuse_mixed_models(ours, world.tmp / "nothing") is None  # W8A8Store says that there is no store
    small = world.tmp / "4bit"  # and so does the 4-bit model made from it
    build_stream_quant.main(["--src", str(ours), "--out", str(small), "--bits", "4"])
    assert refuse_mixed_models(small, store) is None and refuse_mixed_models(small, None) is None
    assert "are from different models" in refuse_mixed_models(small, theirs)
    for note in ("[1]", '{"source": 3}', '{"source": {}}'):  # a note nobody of us writes is no reason to stop
        (theirs / ccm.MANIFEST_NAME).write_text(note)
        assert refuse_mixed_models(world.native, theirs) is None


def test_the_command_line_refuses_it_before_loading_anything(world, monkeypatch):
    run(world, "--dit", world.file)
    monkeypatch.setattr("minimax_h3_mlx.pipeline.MiniMaxH3Pipeline.from_pretrained", lambda *a, **k: pytest.fail("loaded"))
    base = ["a cat", "--checkpoint", str(world.tmp), "--low-memory", "--duration", "1", "--steps", "2", "--height", "256",
            "--width", "256", "--output", str(world.tmp / "a.mp4")]
    for transformer, store, says in ((world.out / "transformer", None, "add --w8a8-weights"),
                                     (world.native, world.out / "w8a8", "are from different models")):
        with pytest.raises(SystemExit) as e:
            generate_main([*base, "--transformer", str(transformer), *(["--w8a8-weights", str(store)] if store else [])])
        assert says in str(e.value)
        with pytest.raises(SystemExit) as e:  # pictures
            image_main(["--prompt", "a cat", "--p-image", str(world.tmp), "--checkpoint", str(world.tmp), "--out",
                        str(world.tmp / "a.png"), "--transformer", str(transformer),
                        *(["--w8a8-weights", str(store)] if store else [])])
        assert says in str(e.value)


def test_a_finished_set_is_left_alone(world, capsys):
    run(world, "--dit", world.file)
    stamp = (world.out / "transformer" / "static.safetensors").stat().st_ino
    run(world, "--dit", world.file)
    assert "there already" in capsys.readouterr().out
    assert (world.out / "transformer" / "static.safetensors").stat().st_ino == stamp
    run(world, "--dit", world.file, "--keep-projections")  # asks for more than there is
    assert "blocks.0.mlp.fc1.weight" in tensors(world.out / "transformer")
    os.truncate(world.out / "w8a8" / "block_001.safetensors", 100)  # a damaged store is made again
    run(world, "--dit", world.file)
    assert ccm.store_fits(world.out / "transformer", world.out / "w8a8")


@pytest.mark.parametrize("part", ["transformer", "w8a8"])
def test_a_folder_somebody_put_there_is_not_touched(world, part):
    own = world.out / part / "my.safetensors"
    own.parent.mkdir(parents=True)
    own.write_bytes(b"mine")
    said = error(world, "--dit", world.file)
    assert str(own.parent) in said and "was not made by this script" in said
    assert own.read_bytes() == b"mine" and [p.name for p in world.out.iterdir()] == [part]


def test_a_folder_that_was_moved_away_on_the_same_level_stays(world):
    """What "Move it away" leads to: the next names one thinks of, beside the set's own folders."""
    own = [world.out / f"{part}.{end}" / "my.safetensors" for part in ("transformer", "w8a8") for end in ("old", "partial", "bak")]
    for file in own:
        file.parent.mkdir(parents=True)
        file.write_bytes(b"mine")
    other = world.tmp / "other_bf16.safetensors"
    mx.save_safetensors(str(other), {k: v + 1 if k.endswith("k_norm.weight") else v for k, v in world.comfy.items()})
    for file in (world.file, world.file, other):  # made, there already, replaced
        assert run(world, "--dit", file) == 0
        assert all(f.read_bytes() == b"mine" for f in own)


def test_a_set_made_from_another_file_is_replaced_and_said_so(world, capsys):
    assert run(world, "--dit", world.file) == 0
    other = world.tmp / "other_bf16.safetensors"
    mx.save_safetensors(str(other), {k: v + 1 if k.endswith("k_norm.weight") else v for k, v in world.comfy.items()})
    capsys.readouterr()
    assert run(world, "--dit", other) == 0
    out = capsys.readouterr().out
    assert "replaces transformer: tiny_bf16" in out and "replaces w8a8: tiny_bf16" in out
    assert json.loads((world.out / "transformer" / "SOURCE.json").read_text())["title"] == "other_bf16"
    assert sorted(p.name for p in world.out.iterdir()) == ["set.json", "transformer", "w8a8"]  # up to 47 GB would stay, unseen


def test_folders_with_a_shorter_note_are_taken_over(world, hub, monkeypatch, capsys):
    """Folders put there by hand or by an earlier tool: repository, commit and sha256 are enough, nothing is fetched."""
    monkeypatch.setitem(ccm.KNOWN, "tiny", hub.entry("transformer", [world.file]))
    run(world, "--dit", "tiny")
    note = {"repo": "an/older-name", "revision": COMMIT, "sha256": sha(world.file)}
    (world.out / "transformer" / "SOURCE.json").write_text(json.dumps(note))
    manifest = json.loads((world.out / "w8a8" / ccm.MANIFEST_NAME).read_text())
    (world.out / "w8a8" / ccm.MANIFEST_NAME).write_text(json.dumps({**manifest, "source": note}))
    (world.out / "set.json").unlink()
    hub.asked.clear()
    assert run(world, "--dit", "tiny") == 0 and not hub.asked
    assert "there already" in capsys.readouterr().out and (world.out / "set.json").is_file()


@pytest.mark.parametrize("change,says", [
    (lambda t: t.pop(PREFIX + "blocks.1.mlp.fc2.weight"), "1 tensors missing (e.g. blocks.1.mlp.fc2.weight)"),
    (lambda t: t.update({PREFIX + "blocks.0.extra.weight": mx.zeros((2,))}), "1 unknown tensors (e.g. blocks.0.extra.weight)"),
    (lambda t: t.update({PREFIX + "blocks.0.norm1.weight": mx.zeros((9,))}), "with another shape (e.g. blocks.0.norm1.weight (9,)"),
    (lambda t: t.update({PREFIX + "blocks.0.mlp.fc1.weight": mx.zeros((4, 4), mx.int8)}), "is a quantized file (I8)"),
    (lambda t: t.update({PREFIX + "blocks.0.mlp.fc1.comfy_quant": mx.zeros((4,))}), "is a quantized file (with weight scales)"),
    (lambda t: [t.pop(k) for k in list(t) if ".blocks.0." in k or ".blocks.1." in k], "is not an H3 video model"),
])
def test_a_file_that_does_not_fit_says_why(world, change, says):
    change(world.comfy)
    mx.save_safetensors(str(world.file), world.comfy)
    assert says in error(world, "--dit", world.file)
    assert not world.out.exists()


def test_not_a_model_file(world):
    world.file.write_bytes(b"<html>not found</html>" * 4)
    assert "is not a safetensors file" in error(world, "--dit", world.file)
    assert "no such file, and not a name from --list" in error(world, "--dit", world.tmp / "nothing.safetensors")


def test_attention_rows_in_the_engines_order_are_refused(world, capsys):
    """The one mistake that converts without an error and gives noise: found by comparing with the official model."""
    official = world.models / "MiniMax-H3" / "Ref2VA" / "transformer"
    official.parent.mkdir(parents=True)
    official.symlink_to(world.native)
    run(world, "--dit", world.file, "--dry-run")
    assert "row order checked against the official model (likeness 1.000" in capsys.readouterr().out
    mx.save_safetensors(str(world.file), {PREFIX + k: v for k, v in world.state.items()})
    assert "not in ComfyUI's order" in error(world, "--dit", world.file)


def test_dry_run_writes_nothing_and_knows_the_size(world, capsys):
    before = sorted(world.models.rglob("*"))
    assert run(world, "--dit", world.file, "--dry-run") == 0
    assert sorted(world.models.rglob("*")) == before
    source = ccm.local_source("transformer", world.file).open()
    size = ccm.result_size("transformer", source, ccm.dit_names(source, world.cfg))
    run(world, "--dit", world.file)
    made = sum(v.nbytes for v in tensors(world.out / "transformer").values()) + sum(
        v.nbytes for f in (world.out / "w8a8").glob("*.safetensors") for v in mx.load(str(f)).values())
    assert made == size


def test_not_enough_disk(world, monkeypatch):
    monkeypatch.setattr(ccm.shutil, "disk_usage", lambda p: type("U", (), {"free": 1_000_000}))
    assert "not enough disk" in error(world, "--dit", world.file)
    assert not list(world.out.iterdir())


def test_downloads_that_go_to_another_disk_do_not_count(world, hub, monkeypatch):
    """The disk has room for the result and half of the download."""
    monkeypatch.setitem(ccm.KNOWN, "tiny", hub.entry("transformer", [world.file]))
    source = ccm.local_source("transformer", world.file).open()
    room = 2e9 + ccm.result_size("transformer", source, ccm.dit_names(source, world.cfg)) + world.file.stat().st_size / 2
    monkeypatch.setattr(ccm.shutil, "disk_usage", lambda p: type("U", (), {"free": room}))
    kept, stat = world.tmp / "kept", Path.stat
    kept.mkdir()
    assert "not enough disk" in error(world, "--dit", "tiny", "--keep-original", kept)
    monkeypatch.setattr(ccm.Path, "stat", lambda self, **kw: type("S", (), {"st_dev": -1, "st_mode": 0o40755})
                        if self == kept else stat(self, **kw))
    assert run(world, "--dit", "tiny", "--keep-original", kept) == 0
    assert [p.name for p in kept.rglob("*.safetensors")] == [world.file.name]


def test_a_killed_run_does_not_take_the_space_of_the_next_one(world, monkeypatch):
    left = ccm.beside(world.out / "transformer", "new") / "block.safetensors"
    left.parent.mkdir(parents=True)
    left.write_bytes(b"x")
    monkeypatch.setattr(ccm.shutil, "disk_usage", lambda p: type("U", (), {"free": 1 if left.exists() else 10 ** 12}))
    assert run(world, "--dit", world.file, "--dry-run") == 0 and left.exists()
    assert run(world, "--dit", world.file) == 0
    old = ccm.beside(world.out / "w8a8", "old")  # killed after the new folder took its place, before the old one was gone
    old.mkdir()
    assert run(world, "--dit", world.file) == 0 and not old.exists()


def test_the_licence_comes_first(world, monkeypatch, tmp_path):
    monkeypatch.setenv(ccm.license_gate.RECORD_ENV_VAR, str(tmp_path / "none.json"))
    monkeypatch.setattr(ccm, "find_source", lambda *a: pytest.fail("looked at the model before the licence"))
    with pytest.raises(SystemExit):
        run(world, "--dit", world.file)
    assert not world.out.exists()


# ---------------------------------------------------------------- downloads
def test_a_known_model_is_streamed_and_checked(world, hub, monkeypatch):
    monkeypatch.setattr(ccm, "CHUNK", 5000)
    monkeypatch.setitem(ccm.KNOWN, "tiny", hub.entry("transformer", [world.file]))
    assert run(world, "--dit", "tiny", "--keep-original", world.tmp / "kept") == 0
    note = json.loads((world.out / "transformer" / "SOURCE.json").read_text())
    assert (note["repo"], note["revision"], note["sha256"]) == ("someone/model", COMMIT, sha(world.file))
    assert (world.tmp / "kept" / "someone--model" / world.file.name).read_bytes() == world.file.read_bytes()
    assert all(same(v, world.state[k]) for k, v in tensors(world.out / "transformer").items())
    hub.asked.clear()
    assert run(world, "--dit", "tiny") == 0 and not hub.asked  # there already: nothing is asked


def test_another_file_than_the_published_one_changes_nothing(world, hub, monkeypatch):
    run(world, "--dit", world.file)
    before = {p: p.stat().st_ino for p in world.out.rglob("*") if p.is_file() and p.name != "set.json"}
    monkeypatch.setitem(ccm.KNOWN, "tiny", hub.entry("transformer", [world.file], sha256="0" * 64))
    assert "not the published file; nothing was changed" in error(world, "--dit", "tiny", "--keep-original", world.tmp / "kept")
    assert {p: p.stat().st_ino for p in world.out.rglob("*") if p.is_file() and p.name != "set.json"} == before
    assert not [p for p in (world.tmp / "kept").rglob("*") if p.is_file()]


def test_a_dead_line_is_an_error_not_a_gap(world, hub, monkeypatch):
    monkeypatch.setitem(ccm.KNOWN, "tiny", hub.entry("transformer", [world.file]))
    whole = hub.open

    def short(request, timeout=None):
        answer = whole(request, timeout)
        a, b = map(int, re.findall(r"\d+", request.get_header("Range")))
        return answer if b < 100_000 else Answer(answer.read()[:-1])

    monkeypatch.setattr(ccm.urllib.request, "urlopen", short)
    assert "download of tiny_bf16.safetensors failed" in error(world, "--dit", "tiny")
    assert [p.name for p in world.out.iterdir()] == ["set.json"]


def test_a_server_that_sends_whole_files_is_refused(world, hub, monkeypatch):
    monkeypatch.setitem(ccm.KNOWN, "tiny", hub.entry("transformer", [world.file]))
    monkeypatch.setattr(Answer, "status", 200)
    assert "does not send parts of a file" in error(world, "--dit", "tiny")
    assert len(hub.asked) == 1


def test_a_local_copy_of_a_known_file_is_held_to_its_sha256(world, hub, monkeypatch):
    monkeypatch.setitem(ccm.KNOWN, "tiny", hub.entry("transformer", [world.file]))
    data = bytearray(world.file.read_bytes())
    data[-1] ^= 1
    world.file.write_bytes(data)
    assert "not the published file" in error(world, "--dit", world.file)


def test_any_repository_at_a_commit(world, hub):
    entry = hub.entry("transformer", [world.file])
    hub.api[f"https://huggingface.co/api/models/someone/model/revision/{COMMIT}?blobs=true"] = {
        "cardData": {"license": "apache-2.0"},
        "siblings": [{"rfilename": "README.md", "size": 3},
                     {"rfilename": world.file.name, "size": world.file.stat().st_size, "lfs": {"sha256": sha(world.file)}}]}
    assert run(world, "--dit", f"hf:someone/model@{COMMIT}/tiny_*.safetensors") == 0
    note = json.loads((world.out / "transformer" / "SOURCE.json").read_text())
    assert note["sha256"] == entry["files"][world.file.name][1] and note["licence"] == "apache-2.0"
    assert "it has tiny_bf16.safetensors" in error(world, "--dit", f"hf:someone/model@{COMMIT}/other.safetensors")
    assert "full 40-digit commit" in error(world, "--dit", "hf:someone/model@main/tiny_bf16.safetensors")


# ---------------------------------------------------------------- the text encoder
def encoder_file(world, model, *, norm=False) -> Path:
    """The community file: the language layers under ComfyUI's names, one layer more than H3 reads, no final norm."""
    state = {f"model.{k}": v.astype(mx.bfloat16) for k, v in tree_flatten(model.parameters()) if norm or k != "norm.weight"}
    state.update({k.replace("layers.0.", "layers.1."): v + 1 for k, v in state.items() if ".layers.0." in k})
    state["visual.blocks.0.attn.proj.weight"] = mx.ones((4, 4))
    path = world.tmp / "tiny_text_bf16.safetensors"
    mx.save_safetensors(str(path), state)
    return path


def test_text_encoder_is_the_one_the_engine_builder_makes(world):
    model = Qwen3VLModel(text_config())
    official = world.models / "MiniMax-H3" / "FL2VA" / "text_encoder"
    official.mkdir(parents=True)
    write_official_encoder(official, model)
    edited = Qwen3VLModel(text_config())
    edited.update({"norm": model.parameters()["norm"]})  # the community file has no norm: the official one is used
    assert run(world, "--text-encoder", encoder_file(world, edited)) == 0
    made = world.out / "text_encoder"
    native = world.tmp / "edited"
    native.mkdir()
    edited.set_dtype(mx.bfloat16)
    write_official_encoder(native, edited)
    quantize_text_encoder.convert(native, world.tmp / "theirs", num_layers=1)
    a, b = tensors(made), tensors(world.tmp / "theirs")
    assert set(a) == set(b) and all(same(a[k].astype(b[k].dtype), b[k]) for k in a)
    ours, theirs = (json.loads((d / "quant_config.json").read_text()) for d in (made, world.tmp / "theirs"))
    assert {k: theirs[k] for k in ours} == ours
    loaded = MiniMaxH3TextEncoder(made, num_layers=1, load_vision=False)
    assert loaded.quantized and mx.isfinite(loaded.language(mx.array([[1, 2, 3]]))).all().item()


def test_text_encoder_errors(world):
    path = encoder_file(world, Qwen3VLModel(text_config()))
    assert "no official text encoder in" in error(world, "--text-encoder", path)
    official = world.models / "MiniMax-H3" / "FL2VA" / "text_encoder"
    official.mkdir(parents=True)
    write_official_encoder(official, Qwen3VLModel(text_config()))
    state = mx.load(str(path))
    state.pop("model.layers.0.mlp.up_proj.weight")
    mx.save_safetensors(str(path), state)
    assert "does not fit H3's text encoder (1 layers): 1 tensors missing" in error(world, "--text-encoder", path)
    assert "tiny_bf16 does not fit H3's text encoder" in error(world, "--text-encoder", world.file)
    mx.save_safetensors(str(path), {"blocks.0.weight": mx.zeros((2,))})
    assert "is not a Qwen3-VL text encoder: blocks.0.weight" in error(world, "--text-encoder", path)


# ---------------------------------------------------------------- the text encoder for pictures
@pytest.fixture
def picture(world, hub, monkeypatch):
    """P-Image-OSS with an encoder of its own, the model it came from, and an edited copy of that model."""
    L = "model.language_model.layers."
    keys = [f"{L}{i}.{p}.weight" for i in range(2) for p in ("self_attn.o_proj", "mlp.down_proj", "self_attn.q_proj")]
    base = {k: mx.random.normal((8, 8)).astype(mx.bfloat16) for k in keys}
    own = {k: (v.astype(mx.float32) + 0.25 * mx.random.normal((8, 8))).astype(mx.bfloat16) for k, v in base.items()}
    edited = dict(base)
    edited[keys[0]] = (base[keys[0]].astype(mx.float32) * 0.5).astype(mx.bfloat16)
    p_image = world.models / "P-Image-OSS"
    (p_image / "text_encoder").mkdir(parents=True)
    (p_image / "transformer").mkdir()
    (p_image / "model_index.json").write_text("{}")
    (p_image / "text_encoder" / "config.json").write_text("{}")
    mx.save_safetensors(str(p_image / "text_encoder" / "model-00001-of-00001.safetensors"), own)
    ccm.write_index(p_image / "text_encoder", {k: "model-00001-of-00001.safetensors" for k in own})
    qwen, file = world.tmp / "qwen.safetensors", world.tmp / "edited.safetensors"
    mx.save_safetensors(str(qwen), base)
    mx.save_safetensors(str(file), edited)
    monkeypatch.setattr(ccm, "IMAGE_BASE", hub.entry("p-image", [qwen], repo="base/model", title="Base"))
    return type("Picture", (), dict(p_image=p_image, own=own, base=base, edited=edited, key=keys[0], file=file, keys=keys))


def test_picture_encoder_keeps_p_images_own_training(world, picture):
    assert run(world, "--image-encoder", picture.file) == 0
    out = world.out / "p-image"
    folder = out / "text_encoder"
    made = {}
    for shard in sorted(folder.glob("*.safetensors")):  # as the engine reads them: the last one wins
        made.update(mx.load(str(shard)))
    want = (picture.own[picture.key].astype(mx.float32) + picture.edited[picture.key].astype(mx.float32)
            - picture.base[picture.key].astype(mx.float32)).astype(mx.bfloat16)
    assert same(made[picture.key], want) and not same(made[picture.key], picture.own[picture.key])
    assert all(same(made[k], picture.own[k]) for k in picture.keys if k != picture.key)
    assert set(mx.load(str(folder / ccm.IMAGE_SHARD))) == {picture.key}
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    assert index[picture.key] == ccm.IMAGE_SHARD and set(index) == set(picture.keys)
    assert (out / "transformer").is_symlink() and (out / "transformer").resolve() == (picture.p_image / "transformer").resolve()
    assert not os.path.isabs(os.readlink(out / "transformer")) and (out / "model_index.json").read_text() == "{}"
    moved = world.tmp / "elsewhere"
    world.models.rename(moved)  # the models folder moves as a whole
    assert (moved / "community" / "mine" / "p-image" / "text_encoder" / "model-00001-of-00001.safetensors").is_file()


def test_picture_encoder_errors(world, picture):
    mx.save_safetensors(str(picture.file), picture.base)
    assert "has the same weights as Base" in error(world, "--image-encoder", picture.file)
    mx.save_safetensors(str(picture.file), {k: v for k, v in picture.edited.items() if ".1.mlp" not in k})
    assert "does not fit P-Image's text encoder" in error(world, "--image-encoder", picture.file)
    picture.p_image.rename(world.models / "gone")
    said = error(world, "--image-encoder", picture.file)
    assert "is not there: --image-encoder changes P-Image-OSS's own" in said and "--image-encoder official" in said


def test_both_downloads_are_kept_when_their_files_have_the_same_name(world, picture, hub, monkeypatch):
    twin = world.tmp / "twin" / "qwen.safetensors"
    twin.parent.mkdir()
    twin.write_bytes(picture.file.read_bytes())
    monkeypatch.setitem(ccm.KNOWN, "edited", hub.entry("p-image", [twin], repo="edited/model"))
    assert run(world, "--image-encoder", "edited", "--keep-original", world.tmp / "kept") == 0
    assert (world.tmp / "kept" / "edited--model" / twin.name).read_bytes() == twin.read_bytes()
    assert (world.tmp / "kept" / "base--model" / twin.name).read_bytes() == (world.tmp / "qwen.safetensors").read_bytes()


def test_changes_in_other_weights_are_named(world, picture, capsys):
    other = picture.keys[2]
    mx.save_safetensors(str(picture.file), {**picture.edited, other: picture.edited[other] * 2})
    assert run(world, "--image-encoder", picture.file) == 0
    assert f"1 other tensors differ too and are not carried over (e.g. {other})" in capsys.readouterr().out


# ---------------------------------------------------------------- files that are not whole
@pytest.fixture(params=ccm.PARTS)
def each_part(request, world, picture):
    """(option, file) of a community model for one of the three parts, with everything official it needs in place."""
    official = world.models / "MiniMax-H3" / "FL2VA" / "text_encoder"
    official.mkdir(parents=True)
    write_official_encoder(official, Qwen3VLModel(text_config()))
    flag, file = {"transformer": ("--dit", world.file), "p-image": ("--image-encoder", picture.file),
                  "text_encoder": ("--text-encoder", encoder_file(world, Qwen3VLModel(text_config())))}[request.param]
    assert run(world, flag, file, "--dry-run") == 0
    return flag, file


@pytest.mark.parametrize("change,size", [(lambda b: b[:-1], -1), (lambda b: b[:-len(b) // 4], None), (lambda b: b + b"x", 1)])
def test_a_file_that_was_cut_short_is_refused(world, each_part, change, size):
    """A copy that broke off, for each of the three parts: its header is whole, the last tensors are not there."""
    flag, file = each_part
    whole = file.read_bytes()
    file.write_bytes(change(whole))
    said = error(world, flag, file)
    assert "is not whole" in said and f"{len(whole)} by its own header" in said and str(file) in said
    assert size is None or f"{len(whole) + size} bytes" in said
    assert not world.out.exists()


@pytest.mark.parametrize("change", ["the bytes of another tensor", "a shape that is too small"])
def test_a_damaged_header_is_refused(world, each_part, change):
    """The file has its full length, but one tensor would get wrong numbers."""
    flag, file = each_part
    raw = file.read_bytes()
    length = int.from_bytes(raw[:8], "little")
    head = json.loads(raw[8:8 + length])
    names = sorted((k for k in head if k != "__metadata__"), key=lambda k: head[k]["data_offsets"])
    first, second = next((a, b) for a in names for b in names[:-1] if a < b and len(head[a]["shape"]) == 2
                         and [head[a][k] for k in ("shape", "dtype")] == [head[b][k] for k in ("shape", "dtype")])
    if change == "the bytes of another tensor":
        head[second]["data_offsets"] = head[first]["data_offsets"]
    else:
        head[second]["shape"] = [head[second]["shape"][0] - 1, head[second]["shape"][1]]
    text = json.dumps(head).encode()
    file.write_bytes(len(text).to_bytes(8, "little") + text + raw[8 + length:])
    said = error(world, flag, file)
    assert "its header is damaged at" in said and str(file) in said
    assert not world.out.exists()


# ---------------------------------------------------------------- the command
def test_known_sets_are_complete(capsys):
    with pytest.raises(SystemExit) as e:
        ccm.main(["--list"])
    assert e.value.code == 0
    listed = capsys.readouterr().out
    for name, entry in ccm.SETS.items():
        assert name in listed
        for part in ccm.PARTS:
            assert ccm.KNOWN[entry[part]]["part"] == part
    for entry in [*ccm.KNOWN.values(), ccm.IMAGE_BASE]:
        assert re.fullmatch(r"[0-9a-f]{40}", entry["revision"])
        assert all(size > 0 and re.fullmatch(r"[0-9a-f]{64}", s) for size, s in entry["files"].values())
        assert f"huggingface.co/{entry['repo']}" in listed or entry is ccm.IMAGE_BASE


@pytest.mark.parametrize("args", [["Bad Name", "--dit", "x"], ["official", "--dit", "x"], ["mine"], []])
def test_a_set_needs_a_name_and_a_part(args, capsys):
    with pytest.raises(SystemExit) as e:
        ccm.main(args)
    assert e.value.code == 2


def test_a_model_for_another_part(world):
    assert "qwen3-vl-32b-heretic is not for --dit but for --text-encoder" in error(world, "--dit", "qwen3-vl-32b-heretic")


def test_two_runs_on_one_set(world):
    with ccm.one_at_a_time(world.out):
        assert "another run is working on" in error(world, "--dit", world.file)


def test_numbers_of_every_type(tmp_path):
    for kind, w in (("BF16", mx.array([1.5, -2.0], mx.bfloat16)), ("F16", mx.array([1.5, -2.0], mx.float16)),
                    ("F32", mx.array([1.5, -2.0]))):
        raw = np.array(w.view(mx.uint16) if kind == "BF16" else w).tobytes()
        assert same(ccm.as_array(raw, {"dtype": kind, "shape": [2]}), w)
