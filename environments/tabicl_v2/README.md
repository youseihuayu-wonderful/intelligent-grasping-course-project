# TabICLv2 — Step 1 setup

This directory provides the isolated environment for [the experiment protocol](../../protocols/tabicl_v2_comparison_v1.json). It does not implement the classifier runner, fit preprocessing/context, run cross-validation, or score predictions. Those are subsequent PR steps.

Run the commands below from the repository root. Keep the root `pyproject.toml`, root `uv.lock`, and frozen `data/v1` unchanged.

## 1. Reproduce the environment

```sh
uv sync --locked --project environments/tabicl_v2
```

The environment uses Python 3.12, the shared numerical-stack versions, TabICL source revision `5cbfd7911897f727e858bafab0ebc4eca513a97c` (version `2.2.1`), and PyTorch `2.9.1`. The method-specific `.venv` is separate from the course environment.

The lock supports Apple Silicon macOS, Linux x86-64, and Windows AMD64. Linux/Windows resolve PyTorch from its explicit CPU wheel index to avoid CUDA dependencies. macOS uses its PyPI wheel; the experiment still explicitly sets `device="cpu"`, not automatic MPS selection. Lock support is not a claim that execution was tested on all three platforms. Actual verification platforms and installed versions are recorded in the setup evidence below.

## 2. Download the exact checkpoint

```sh
uv run --locked --project environments/tabicl_v2 hf download \
  jingang/TabICL tabicl-classifier-v2-20260212.ckpt \
  --revision 4dcd344ece2c00be9e831fdd35bed57b5ad83e19 \
  --local-dir environments/tabicl_v2/checkpoints
```

The checkpoint and Hub metadata stay in the Git-ignored `checkpoints/` directory. Do not commit weights or the virtual environment. Upstream code and model-card licensing for this classification route is BSD-3-Clause; retain the applicable notices when redistributing artifacts.

Verify the actual file against the protocol, using a streaming hash rather than loading a second full copy into memory:

```sh
uv run --locked --project environments/tabicl_v2 python -c "import hashlib,json; from pathlib import Path; m=json.loads(Path('protocols/tabicl_v2_comparison_v1.json').read_text())['foundation_model']; p=Path(m['local_checkpoint']); f=p.open('rb'); digest=hashlib.file_digest(f,'sha256').hexdigest(); f.close(); assert p.stat().st_size==m['checkpoint_size_bytes']; assert digest==m['checkpoint_sha256']; print('Checkpoint size and SHA-256 verified:',digest)"
```

Expected size: **110,368,038 bytes**. Expected SHA-256: `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0`.

Later runner code must resolve the protocol's `model_path` relative to the repository root and use `allow_auto_download=False`. Setup download is permitted; automatic downloads during fitting, prediction, or replay are not.

## 3. Check imports and frozen inputs without training

```sh
uv run --locked --project environments/tabicl_v2 python -c "from importlib.metadata import version; from tabicl import TabICLClassifier; import torch; print({name:version(name) for name in ('tabicl','torch','numpy','scipy','scikit-learn','joblib')}); assert torch.__version__.split('+')[0]=='2.9.1'"
uv run --locked --project environments/tabicl_v2 python baseline.py --validate-only
```

These commands do not fit a model or predict. The frozen-package validator structurally reads the already-public v1 package; it does not score historical-test rows or access the private final test.

The [Step 1 verification record](../../records/tabicl_v2_setup_v1.json) captures actual environment/source/checkpoint identities, protocol/fold checks, and the limits of the performed checks. Import and constructor compatibility are **not** evidence that inference works correctly; the real-checkpoint predictive smoke belongs to Step 3 after the runner exists.

## Declared settings for later implementation

- Twelve candidates: ensemble sizes `[8,16,32]` crossed with temperatures `[0.7,0.9,1.1,1.3]`. The fixed configuration is candidate index **1**. Reuse its records rather than adding three duplicate fold runs.
- Consecutive query chunks of at most **128** rows; the separate model `batch_size=8` refers to ensemble members.
- Same-environment probability replay/query-equivalence tolerances: absolute `1e-6`, relative `1e-5`; IDs and threshold decisions must agree exactly.
- The future TRAIN-only smoke uses **320 context rows / 20 complete groups** and **5 held-out query rows** from the first existing TRAIN-CV fold, selected without consulting labels. It is not run during Step 1.
- Proposed CPU execution caps: **8 GiB** peak process RSS, **120 seconds** for the smoke, and **600 seconds** for each candidate/fold or full-TRAIN-adaptation-plus-validation run. These are preregistered limits, not measured timings. Runner enforcement is not implemented by this setup.

Review the protocol before fitting. Exceeding a limit does not authorize silent context reduction, device switching, a smaller search, or new checkpoint selection. Preserve evidence and version any necessary change first.
