# stensgate

Tensor-level middleware gate for PyTorch models backed by `safetensors`.

`stensgate` lets you attach a non-invasive middleware gate between layers of any multi-layer PyTorch `nn.Module` (optionally loaded from a `.safetensors` checkpoint) to **watch**, **edit**, or **block** intermediate activations at runtime.

## Installation

```bash
pip install stensgate
```

For local development:

```bash
git clone https://github.com/laggingbaconvn-sudo/stensgate.git
cd stensgate
pip install -e ".[dev]"
```

## Quick Start

### 1. Wrap a model or load from `.safetensors`

```python
import torch
import stensgate

# Wrap an existing PyTorch model
gate = stensgate.wrap(model)

# Or load weights + metadata directly from a safetensors file
# gate = stensgate.load(model, "model.safetensors")
```

### 2. Three Gate Modes: `watch`, `block`, `edit`

```python
x = torch.randn(1, 64)
gate.feed(x)

# WATCH: inspect intermediate activation entering layer 2 without stopping forward pass
act = gate.take(2, mode="watch")

# BLOCK: capture activation at layer 2 and halt all downstream layers immediately
act = gate.take(2, mode="block")

# EDIT: capture, modify, and push the tensor back into the forward pass
with gate.edit(2) as ctx:
    tensor = ctx.take(format="tensor")
    ctx.push_back(tensor * 0.5)
```

### 3. Tensor Toolkit Helpers

```python
from stensgate import force_range, remove_nan, replace, stats

clean = remove_nan(act, value=0.0)
clamped = force_range(clean, min_val=-1.0, max_val=1.0)
patched = replace(clamped, index=(0, 0), value=1.0)
summary = stats(patched)
```

## Running Tests

```bash
pytest
```

## License

MIT — see [LICENSE](LICENSE).
