from importlib import import_module
from .files import ROOT, WEIGHTS


def load_predictor(method, checkpoint_dir=ROOT / "checkpoints"):
    path = checkpoint_dir / WEIGHTS[method]
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu {path.name}. Hãy chạy notebook tương ứng hoặc đặt file trọng số vào checkpoints/.")
    module = import_module(f"src.methods.{method}.predict")
    return module.load_predictor(path)
