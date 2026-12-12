# TabICLv2 — setup and runner

This directory provides the isolated environment for [the experiment protocol](../../protocols/tabicl_v2_comparison_v1.json). Step 2 adds the fold-local pipeline and protocol runner in `models/tabicl_v2/`. Implementation and software tests are not completed CV, validation, or feasibility experiments.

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

The runner resolves `model_path` relative to the repository root and uses `allow_auto_download=False`. Setup download is permitted; automatic downloads during fitting, prediction, or replay are not.

## 3. Check imports and frozen inputs without training

```sh
uv run --locked --project environments/tabicl_v2 python -c "from importlib.metadata import version; from tabicl import TabICLClassifier; import torch; print({name:version(name) for name in ('tabicl','torch','numpy','scipy','scikit-learn','joblib')}); assert torch.__version__.split('+')[0]=='2.9.1'"
uv run --locked --project environments/tabicl_v2 python baseline.py --validate-only
```

These commands do not fit a model or predict. The frozen-package validator structurally reads the already-public v1 package; it does not score historical-test rows or access the private final test.

The [Step 1 verification record](../../records/tabicl_v2_setup_v1.json) captures actual environment/source/checkpoint identities, protocol/fold checks, and the limits of the performed checks. Import and constructor compatibility are **not** evidence that inference works correctly; the real-checkpoint predictive smoke belongs to Step 3 after the runner exists.

## 4. Validate and test the implementation

```sh
uv run --offline --locked --project environments/tabicl_v2 python -m models.tabicl_v2.train --validate-only
TABICL_REAL_CHECKPOINT_TESTS=1 uv run --offline --locked --project environments/tabicl_v2 python -m unittest discover -s tests -p 'test_tabicl_*.py' -v
```

The first command verifies the protocol, dependency/source pins, checkpoint, frozen inputs, and source identities without fitting. The tests cover feature/label isolation, class mapping, batching/order, CSV identities/ties, incomplete/failed CV selection, artifact integrity, and real subprocess failure/timeout/memory cleanup. The opt-in checkpoint test uses **32-row and 8-row synthetic contexts**, an empty offline Hub cache, and an unavailable serialized checkpoint path. It tests software correctness and self-contained replay—not the registered TRAIN smoke, grasping quality, or resource feasibility.

Recorded Step 2 checks: [verification evidence](../../records/tabicl_v2_step2_v1.json) and [command output](../../records/tabicl_v2_step2_v1.log).

Only `python -m models.tabicl_v2.train` is the supported runner entry point. Commit implementation changes before a fitted course-data run; the runner requires clean, tracked source. Read-only validation and isolated software tests do not require a clean worktree.

## 5. Run the registered TRAIN-only smoke (Step 3)

After reviewing the Step 2 implementation:

```sh
uv run --offline --locked --project environments/tabicl_v2 python -m models.tabicl_v2.train \
  --smoke --output results/tabicl_v2_smoke_v1
```

This uses the fixed configuration and the protocol's **320 TRAIN context rows / 20 groups**, plus **5 held-out TRAIN queries**. It checks singleton/reordered/batched probabilities and threshold decisions, and records first/warm/singleton timings. It does not score those labels, tune, or evaluate validation. Inspect `status.json`, `smoke/result.json`, `smoke/execution.json`, and worker logs. A timeout, memory violation, warning/error, or query-equivalence failure aborts; preserve the failed directory and review a protocol revision rather than changing settings in place.

## 6. Run the full registered experiment (Steps 4–5)

Do not start this as part of the software-test command:

```sh
uv run --offline --locked --project environments/tabicl_v2 python -m models.tabicl_v2.train \
  --output results/tabicl_v2_comparison_v1
```

The full command first repeats the registered smoke as a gate, then executes the 36 candidate/fold jobs sequentially. It selects by unweighted mean CV log loss, with exact ties to the smallest candidate index. Fresh full-TRAIN refits produce the fixed and selected outputs; identical configurations share one artifact and both experiment roles.

New output directories only; existing results, frozen inputs, and source directories are never overwritten. Each job has its own process, log, warning record, and execution evidence. Partial runs are retained but cannot become completed comparisons.

Outputs include `cv_results.json`, per-fold held-out TRAIN predictions, and `models/<model_id>/report.json`, `validation_predictions.csv`, and `model.zip`. Bundle weights are embedded, not downloaded during replay. Source/helper/lock/data/checkpoint identities and resolved estimator parameters are recorded. Package completed model outputs using the existing `evaluation_submission.py`; keep submission manifests outside run directories, as its validator requires. The runner neither changes the generic evaluator nor accesses the private final test.

**Trusted artifacts only:** `load_bundle(path, expected_sha256=...)` executes pickle code. A matching hash establishes integrity, not trust. Do not use it to inspect untrusted submissions. The generic evaluator can hash artifacts without loading them.

**Resource and offline boundaries:** workers use explicit CPU/thread settings and disable Hub downloads. Python socket connection/DNS attempts are rejected; this is not an OS network sandbox. The supervisor samples summed process-tree RSS every 50 ms, and workers additionally reject excessive OS peak RSS where available. Sampling is not a hard OS memory limit; short peaks can be missed before worker completion. POSIX process groups support cleanup; non-POSIX detached descendants are not contained by a Windows Job Object. The model worker intentionally starts no child processes.

## Declared execution settings

- Twelve candidates: ensemble sizes `[8,16,32]` crossed with temperatures `[0.7,0.9,1.1,1.3]`. The fixed configuration is candidate index **1**. Reuse its records rather than adding three duplicate fold runs.
- Consecutive query chunks of at most **128** rows; the separate model `batch_size=8` refers to ensemble members.
- Same-environment probability replay/query-equivalence tolerances: absolute `1e-6`, relative `1e-5`; IDs and threshold decisions must agree exactly.
- The registered TRAIN-only smoke uses **320 context rows / 20 complete groups** and **5 held-out query rows** from the first existing TRAIN-CV fold, selected without consulting labels. Setup and tiny synthetic tests do not execute it.
- CPU execution caps: **8 GiB** RSS, **120 seconds** for the smoke, and **600 seconds** for each candidate/fold or full-TRAIN-adaptation-plus-validation worker. Wall time includes startup and artifact/replay work; bounded cleanup may extend beyond the deadline. These are limits, not measured inference costs.

Review the protocol before fitting. Exceeding a limit does not authorize silent context reduction, device switching, a smaller search, or new checkpoint selection. Preserve evidence and version any necessary change first.
