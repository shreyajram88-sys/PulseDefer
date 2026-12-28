"""Export the three frozen networks as one ONNX file. This is the only serving step using PyTorch."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn
from torch.overrides import TorchFunctionMode

from pulsedefer.data.download import data_root
from pulsedefer.models.resnet1d import BeatNet

from .engine import MODEL

FROZEN = Path(__file__).parents[3] / "manifests" / "frozen.json"


class FloatLimits(TorchFunctionMode):
    """Turn clamp(0.1, 4) into clamp(0.1, 4.0).

    The values are the same, but the exporter rejects the mix, and the network code is frozen.
    """

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.clamp:
            args = (args[0], *(float(limit) for limit in args[1:]))
        return func(*args, **(kwargs or {}))


class Ensemble(nn.Module):
    """Average the networks' probabilities and carry each one's memory between beats."""

    def __init__(self, models: list[BeatNet]):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(
        self, window: torch.Tensor, rr: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One beat: window (1, 2, 306), rr (1, 4) and state (models, 128)."""
        logits, states = [], []
        for k, model in enumerate(self.models):
            with FloatLimits():
                out, after = model(window[None], rr[None], state[k][None, None])
            logits.append(out[0])
            states.append(after[0, 0])
        stacked = torch.stack(logits)
        return stacked.softmax(-1).mean(0), stacked, torch.stack(states)


def frozen_networks() -> tuple[list[BeatNet], dict[str, str]]:
    """Load the frozen networks, refusing any file that does not match its fingerprint."""
    expected = json.loads(FROZEN.read_text(encoding="utf-8"))["models_sha256"]
    models, used = [], {}
    for name, digest in expected.items():
        if not name.endswith(".pt"):
            continue
        path = data_root() / "models" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name} does not match manifests/frozen.json.")
        model = BeatNet(memory=True, typical=True)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models.append(model.eval())
        used[name] = digest
    return models, used


def export(models: list[BeatNet], path: Path, metadata: dict[str, str]) -> None:
    program = torch.onnx.export(
        Ensemble(models).eval(),
        (torch.randn(1, 2, 306), torch.ones(1, 4), torch.zeros(len(models), 128)),
        input_names=["window", "rr", "state"],
        output_names=["prob", "logits", "next_state"],
        dynamo=True,
        verbose=False,
    )
    model = program.model_proto
    # The exporter stores stack traces, which contain folder names from this computer.
    graph = model.graph
    for item in (graph, *graph.node, *graph.initializer, *graph.input, *graph.output):
        item.ClearField("metadata_props")
        item.ClearField("doc_string")
    graph.ClearField("value_info")
    onnx.helper.set_model_props(model, metadata)
    onnx.checker.check_model(model, full_check=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, path)


def largest_difference(
    models: list[BeatNet], path: Path, window: np.ndarray, rr: np.ndarray
) -> float:
    """Largest logit difference between PyTorch and the exported file over one patient's beats.

    PyTorch sees the whole recording at once, as in the tests; the file runs beat by beat.
    """
    import onnxruntime as ort

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    state, exported = np.zeros((len(models), 128), np.float32), []
    for k in range(len(window)):
        inputs = {"window": window[k : k + 1], "rr": rr[k : k + 1], "state": state}
        logits, state = session.run(["logits", "next_state"], inputs)
        exported.append(logits[:, 0])
    with torch.no_grad():
        whole = [m(torch.from_numpy(window)[None], torch.from_numpy(rr)[None])[0] for m in models]
    return float(np.abs(np.stack(exported, 1) - torch.cat(whole).numpy()).max())


def main() -> None:
    models, used = frozen_networks()
    export(models, MODEL, {"sources": json.dumps(used)})
    rng = np.random.default_rng(0)
    gap = largest_difference(
        models,
        MODEL,
        rng.normal(size=(500, 2, 306)).astype(np.float32),
        rng.uniform(0.3, 1.5, (500, 4)).astype(np.float32),
    )
    print(f"{MODEL.name}: {MODEL.stat().st_size / 1e6:.1f} MB, largest logit difference {gap:.1e}")


if __name__ == "__main__":
    main()
