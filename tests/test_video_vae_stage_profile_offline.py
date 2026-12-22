"""Exercise the decoder profiling branch without importing MLX or running a model."""
import ast
import importlib.util
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace


def test_decoder_stage_opt_in_preserves_block_result():
    tree = ast.parse(Path("minimax_h3_mlx/video_vae.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ViTDecoder3d")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    branch = next(n for n in method.body if isinstance(n, ast.If) and isinstance(n.test, ast.BoolOp))
    # the branch reads ``w8a8_active``, computed just before it in __call__; pass it in as an argument
    fn = ast.FunctionDef(name="run", args=ast.arguments(posonlyargs=[], args=[ast.arg(arg=x) for x in ("self", "tokens", "rotary", "profiler", "mx", "w8a8_active")], kwonlyargs=[], kw_defaults=[], defaults=[]), body=[branch, ast.Return(value=ast.Name(id="tokens", ctx=ast.Load()))], decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    # module globals the branch reads (the default of --video-vae-no-block-eval: evaluate per block)
    scope = {"_DECODER_BLOCK_EVAL": True}; exec(compile(module, "<decoder branch>", "exec"), scope)

    class Value:
        dtype = "fake"
        def __init__(self, x): self.x = x
        def astype(self, dtype): return self
        def __add__(self, other): return Value(self.x + other.x)
        def __mul__(self, other): return Value(self.x * other)
    class Block:
        scale1, scale2 = 2, 3
        norm1 = norm2 = staticmethod(lambda x: x)
        attn = staticmethod(lambda x, rotary: Value(x.x + 1))
        ff = staticmethod(lambda x: Value(x.x + 2))
        def __call__(self, x, rotary):
            x = x + self.attn(self.norm1(x), rotary) * self.scale1
            return x + self.ff(self.norm2(x)) * self.scale2
    evals = []; syncs = []
    mx = types.ModuleType("mlx.core")
    mx.array = Value; mx.float32 = "float32"
    mx.eval = lambda *xs: evals.append(tuple(x.x for x in xs))
    mx.synchronize = lambda: syncs.append(True)
    package = types.ModuleType("mlx"); package.core = mx
    old = {name: sys.modules.get(name) for name in ("mlx", "mlx.core")}
    try:
        sys.modules.update({"mlx": package, "mlx.core": mx})
        spec = importlib.util.spec_from_file_location("_fake_vae_profiler", "minimax_h3_mlx/forward_profile.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        decoder = SimpleNamespace(transformer_blocks=[Block(), Block()])
        rotary = (Value(7), Value(8))
        off = scope["run"](decoder, Value(1), rotary, None, mx, False)
        assert len(evals) == 2 and not syncs
        evals.clear(); profiler = module.ForwardPassProfiler(); profiler.video_vae_stage_profile = True
        # under W8A8 the stage diagnostic is skipped: plain blocks, no events
        w8a8 = scope["run"](decoder, Value(1), rotary, profiler, mx, True)
        assert w8a8.x == off.x and len(evals) == 2 and not profiler.events and not syncs
        evals.clear()
        on = scope["run"](decoder, Value(1), rotary, profiler, mx, False)
        assert on.x == off.x
        assert evals[0] == (1, 7, 8)
        assert len(profiler.events) == 13 and len(syncs) == 26
        assert [e["label"] for e in profiler.events[:3]] == ["video_vae.embed_rotary_setup", "video_vae.norm1", "video_vae.attention"]
        assert all(e["metadata"]["not_headline_timing"] for e in profiler.events)
        assert "video_vae_stage_diagnostic" in module.OVERLAPPING_CATEGORIES
    finally:
        sys.modules.pop("_fake_vae_profiler", None)
        for name, value in old.items():
            if value is None: sys.modules.pop(name, None)
            else: sys.modules[name] = value

def test_cli_rejects_dependency_before_runtime_import():
    script = """import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.startswith(('mlx', 'minimax_h3_mlx.dit', 'minimax_h3_mlx.pipeline')):
        raise AssertionError('runtime import before argument rejection: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from minimax_h3_mlx.generate_cli import main
main(['test prompt', '--video-vae-stage-profile'])
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 2, result.stderr
    assert "--video-vae-stage-profile requires --forward-profile-json" in result.stderr
    assert "runtime import before argument rejection" not in result.stderr
