# TabICLv2 — setup and runner

This directory provides the isolated environment for [the experiment protocol](../../protocols/tabicl_v2_comparison_v1.json). Steps 1–5 are complete: the registered smoke, all 36 CV jobs, both full-TRAIN refits, validation predictions, offline self-replay, and strict submission checks passed. Step 6 now has an audited seven-route comparison; full-team acceptance remains blocked by the L1/XGBoost handoffs. See Section 8 below.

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

The [Step 1 verification record](../../records/tabicl_v2_setup_v1.json) captures actual environment/source/checkpoint identities, protocol/fold checks, and the limits of the performed checks. Imports and constructors alone do not establish predictive correctness; the separate Step 3 evidence below covers the registered smoke fixture.

## 4. Validate and test the implementation

```sh
uv run --offline --locked --project environments/tabicl_v2 python -m models.tabicl_v2.train --validate-only
TABICL_REAL_CHECKPOINT_TESTS=1 uv run --offline --locked --project environments/tabicl_v2 python -m unittest discover -s tests -p 'test_tabicl_*.py' -v
```

The first command verifies the protocol, dependency/source pins, checkpoint, frozen inputs, and source identities without fitting. It requires the exact platform-specific Torch build: the pinned public version on macOS and its `+cpu` build on Linux/Windows, not a CUDA build with the same public version. The tests cover feature/label isolation, class mapping, batching/order, CSV identities/ties, incomplete/failed CV selection, artifact integrity, and real subprocess failure/timeout/memory cleanup. The opt-in checkpoint test uses **32-row and 8-row synthetic contexts**, an empty offline Hub cache, and an unavailable serialized checkpoint path. Setting `TABICL_REAL_CHECKPOINT_TESTS=1` makes missing package/checkpoint prerequisites a failure, never a successful skip. It tests software correctness and self-contained replay—not the registered TRAIN smoke, grasping quality, or resource feasibility.

Recorded Step 2 checks: [verification evidence](../../records/tabicl_v2_step2_v1.json) and [command output](../../records/tabicl_v2_step2_v1.log).

Only `python -m models.tabicl_v2.train` is the supported runner entry point. Commit implementation changes before a fitted course-data run; the runner requires clean, tracked source. Read-only validation and isolated software tests do not require a clean worktree.

## 5. Registered TRAIN-only smoke (Step 3 complete)

Reproduce from a clean checkout using a **new** output directory:

```sh
uv run --offline --locked --project environments/tabicl_v2 python -m models.tabicl_v2.train \
  --smoke --output results/tabicl_v2_smoke_reproduction
```

This uses the fixed configuration and the protocol's **320 TRAIN context rows / 20 groups**, plus **5 held-out TRAIN queries**. It checks singleton/reordered/batched probabilities and exact threshold decisions without scoring labels, tuning, or evaluating validation.

The [accepted run](../../results/tabicl_v2_smoke_v1_loader_order/status.json) used committed source `c3efaa79513a0fd305e56b47f06451a491fbd748`, Apple M5 Pro CPU, and one compute thread. The [Step 3 verification record](../../records/tabicl_v2_step3_v1.json) binds all raw artifacts and checks; [command output](../../records/tabicl_v2_step3_v1.log) includes the eight passing runner regression tests.

| Resource | Observed | Registered limit |
| --- | --- | --- |
| Worker wall time | 17.213 s | 120 s |
| Worker OS peak RSS | 804.844 MiB | 8,192 MiB |

Context fitting took 0.166 s, including 0.133 s checkpoint loading. First five-row prediction took 1.277 s; three-repeat warm-batch median was 1.198 s and singleton median was 1.180 s. Full repeat arrays/ranges remain in the record. Maximum singleton/reordered probability differences were `9.239e-7` / `8.643e-7`, within the original tolerances; threshold decisions agreed exactly. No warnings were recorded.

The [initial attempt](../../results/tabicl_v2_smoke_v1/status.json) completed its numerical/resource checks but is **not accepted**: its selected queries were emitted in alphabetical family order instead of loader order. The correction retains the same five trials and changes no protocol, context membership, checkpoint, or model settings. Both attempts are preserved; do not overwrite or treat the first attempt as the accepted gate.

These measurements establish compatibility only for this small uncached fixture—not full-search feasibility, classifier quality, or robot-control latency. Full runs repeat the smoke gate. Inspect `status.json`, `smoke/result.json`, `smoke/execution.json`, and worker logs; preserve any failure and review a protocol revision before changing declared settings.

## 6. TRAIN-only CV (Step 4 complete)

The registered experiment below has completed. For reproduction, choose a new output directory; do not overwrite it or repeat the search for Step 5:

```sh
uv run --offline --locked --project environments/tabicl_v2 python -m models.tabicl_v2.train \
  --cv-only --output results/tabicl_v2_cv_v1
```

The command repeats the registered smoke gate, then executes the 36 candidate/fold jobs sequentially. It selects by unweighted mean CV log loss, with exact ties to the smallest candidate index, and **stops before full-TRAIN refitting or validation scoring**. The fixed configuration reuses its three grid records.

Outputs include `cv_results.json`, per-fold held-out TRAIN predictions, and `cv_evidence.json`, which binds the configuration and every smoke/fold artifact by hash. A successful `status.json` records zero full-TRAIN adaptations and zero validation inspections. Partial or failed runs are preserved but cannot supply a selected model.

### Accepted CV result

The [completed run](../../results/tabicl_v2_cv_v1/status.json) used source `85525606ecfbc02a1509b7605d96e9445e95a8e9` on Apple M5 Pro CPU with one compute thread. All 12 configurations completed all three frozen TRAIN folds; [complete fold scores](../../results/tabicl_v2_cv_v1/cv_results.json) retain full precision.

| Role | Candidate index | n_estimators | Temperature | Mean TRAIN-CV log loss |
| --- | --- | --- | --- | --- |
| Fixed diagnostic | 1 | 8 | 0.9 | 0.468739780049 |
| Selected tuned route | 9 | 32 | 0.9 | 0.467666330025 |

CV wall time was **79.290 minutes**. The longest fold worker took **234.605 s** against its 600 s cap. Maximum worker OS peak RSS was **3,966.188 MiB** against 8,192 MiB. The 36 folds recorded no warnings.

The [Step 4 record](../../records/tabicl_v2_step4_v1.json) contains the read-only audit and its reproducible source: 30,720 prediction rows, complete per-candidate coverage, correct identities/order/thresholds, exact recomputed fold log losses, recomputed selection, 227 artifacts, and an accepted CV-to-refit handoff. All ten protected inputs remain unchanged. [Command output](../../records/tabicl_v2_step4_v1.log) and the [17 passing phase-control tests](../../records/tabicl_v2_step4_controls_v1.json) are retained.

This is configuration-selection evidence, not proof of improvement over other classifiers. Step 4 performed no full-TRAIN adaptation or validation scoring; the separate Step 5 results below cover those operations.

## 7. Refit and score from completed CV (Step 5 complete)

The historical command below completed with the original training source. **The corrected runner cannot consume that old CV run**, because its source hashes changed; the strict compatibility guard is intentionally retained. To reproduce the original v1 experiment, use a separate checkout of `8b4b106fb71de713f025fbca71bf299fca78db58` with line-ending conversion disabled, the pinned environment/checkpoint and the recorded hardware. On the corrected branch, a new fitted experiment needs a fresh CV run and subsequent refit from the same committed source. Do not rerun the historical search merely to verify the existing predictions.

The originally recorded command was:

```sh
uv run --offline --locked --project environments/tabicl_v2 python -m models.tabicl_v2.train \
  --refit-from results/tabicl_v2_cv_v1 --output results/tabicl_v2_refit_v1
```

The handoff verifies all bound artifacts, complete fold records, and recomputed selection. Source content, protocol, data, checkpoint bytes, environment, thread settings, and hardware must match. Documentation/result-only Git commits do not invalidate identical source content. Missing, modified, incompatible, already-refitted, or incomplete source runs are rejected before fitting.

This mode **does not rerun CV or its smoke**. It creates fresh full-TRAIN refits for the fixed and selected roles; identical configurations share one artifact. The source CV directory remains unchanged, and reports retain its provenance. Hashes establish file integrity, not trust in an arbitrary producer.

### Accepted refits and validation predictions

Both pipelines used all **2,560 TRAIN rows / 160 groups** and predicted all **640 validation rows / 40 disjoint groups**, from source `30b0b98533758cf8f06d8400fcf513cf7378679f`. No additional search or smoke was run; all 227 source-CV artifacts remain unchanged.

| Role | Validation log loss | Brier score | ROC-AUC | Worker wall time (s) | Peak observed RSS (MiB) |
| --- | --- | --- | --- | --- | --- |
| Fixed diagnostic, 8 estimators | 0.399614353127 | 0.127951353517 | 0.894533072115 | 139.743 | 2,925.797 |
| Primary tuned route, 32 estimators | 0.399969298611 | 0.127240254047 | 0.894844046397 | 557.977 | 5,403.453 |

Both temperatures remain 0.9. Peak observed RSS is the larger of worker OS peak and sampled process-tree peak. Both executions, including serialization and replay, stayed below **600 s / 8 GiB** without warnings. First validation prediction took 69.325 s / 273.210 s; fitting alone is not the inference cost.

The fixed diagnostic has slightly lower validation log loss. **The tuned route remains the prespecified primary route:** do not reselect using validation. The available-route comparison and paired group uncertainty are recorded in Step 6; full-team acceptance remains incomplete.

Each bundle's producer offline self-replay reproduced all 640 probabilities exactly (maximum difference **0.0**). The separate read-only audit checked raw/encoded TRAIN-context fingerprints, all 1,280 prediction rows, exact recomputed common metrics, bundle component hashes, unchanged CV/protected inputs, and both strict submission manifests. See the [Step 5 record](../../records/tabicl_v2_step5_v1.json), [execution log](../../records/tabicl_v2_step5_v1.log), and [packaging log](../../records/tabicl_v2_step5_submission_v1.log). No private final test was accessed.

### Historical source and current delivery manifests

The premerge fixes change environment verification and output-path protection, not the fitted models or their predictions. The [training-source archive](../../results/tabicl_v2_training_source_v1/source_manifest.json) preserves all 18 original source/dependency files, byte-for-byte against the recorded training hashes.

Use the **v2 delivery manifests** below on the corrected branch. They retain the same model IDs, model/report/prediction files and hashes; only the training-code location changes to the archived original source. They do not describe new training or new experimental results. The original v1 manifests, CV records, model reports and Step 6 comparison remain untouched as historical evidence at their recorded revisions. In particular, do not update their expected training-source hashes to pretend that corrected code generated those older results.

### Download the fitted bundles

The two approximately 111 MB bundles are **release assets, not Git blobs**. Keep the [classification license notice](TABICL_LICENSE.txt) with redistributed artifacts. The [prerelease](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/releases/tag/tabicl-v2-step5-v1) targets the exact training-source commit; reports and manifests were added afterward on this PR branch.

In a fresh checkout of `plan/tabicl-v2-comparison`, download missing bundles to the paths bound by the submissions. These commands refuse to overwrite existing files:

```sh
for role in fixed tuned; do
  gh release download tabicl-v2-step5-v1 \
    --repo youseihuayu-wonderful/intelligent-grasping-course-project \
    --pattern "tabicl_v2_${role}_v1_model.zip" \
    --output "results/tabicl_v2_refit_v1/models/tabicl_v2_${role}/model.zip"
done
```

The [fixed delivery manifest](../../submissions/tabicl_v2_fixed_v2.json) and [tuned delivery manifest](../../submissions/tabicl_v2_tuned_v2.json) bind the actual model, predictions, report, and archived original training entry source. The Step 5 record includes download URLs, exact sizes and SHA-256 values; GitHub's uploaded-asset digests matched the audited local bundles. Hashes establish integrity, not permission to unpickle arbitrary files. All referenced files must be present before the shared evaluator can accept a submission.

For an intentionally combined Steps 4–5 execution, the original command remains available with a fresh training-output directory:

```sh
uv run --offline --locked --project environments/tabicl_v2 python -m models.tabicl_v2.train \
  --output results/tabicl_v2_combined_local
```

New output directories only; existing results, frozen inputs, and source directories are never overwritten. A refit output must also be outside its resolved source CV directory, including for external runs outside this repository. Each job has its own process, log, warning record, and execution evidence. The phase guard prevents refit workers in CV-only mode and prevents new search workers when consuming a completed CV run.

Refit outputs include `models/<model_id>/report.json`, `validation_predictions.csv`, and `model.zip`. Bundle weights are embedded, not downloaded during replay. Source/helper/lock/data/checkpoint identities and resolved estimator parameters are recorded. Package completed model outputs using the existing `evaluation_submission.py`; keep submission manifests outside run directories, as its validator requires. The runner neither changes the generic evaluator nor accesses the private final test.

**Trusted artifacts only:** `load_bundle(path, expected_sha256=...)` executes pickle code. A matching hash establishes integrity, not trust. Do not use it to inspect untrusted submissions. The generic evaluator can hash artifacts without loading them.

**Resource and offline boundaries:** workers use explicit CPU/thread settings and disable Hub downloads. Python socket connection/DNS attempts are rejected; this is not an OS network sandbox. The supervisor samples summed process-tree RSS every 50 ms, and workers additionally reject excessive OS peak RSS where available. Sampling is not a hard OS memory limit; short peaks can be missed before worker completion. POSIX process groups support cleanup; non-POSIX detached descendants are not contained by a Windows Job Object. The model worker intentionally starts no child processes.

## 8. Compare frozen submissions (Step 6 partial)

The [available-route comparison](../../results/tabicl_v2_comparison_v1/analysis.md) uses six strict submissions plus the TRAIN-prior constant: the original Logistic reference, LASSO-selector + L2 Logistic, archived Random Forest, physical proxy, and fixed/tuned TabICL. It retains the original `logistic` reference, 2,000 paired family-stratified whole-group draws, all errors, family metrics, reliability bins, and declared costs. No model is retrained.

The [pre-run roster](../../records/tabicl_v2_step6_roster_v1.json), [input audit](../../records/tabicl_v2_step6_inputs_v1.json), [command log](../../records/tabicl_v2_step6_run_v1.log), and [output audit](../../records/tabicl_v2_step6_v1.json) bind the evidence. The original RF package is copied under `results/tabicl_v2_comparator_inputs_v1/random_forest/` from archived revision `367c03383fc2edb7ec9222bc7b18c52ee1b8f8cb`; it is not the later rerun. Its exact hashes, full-TRAIN fit count, frozen folds and separate trusted replay passed.

After downloading the TabICL bundles in Section 7, reproduce the shared scoring with a **new output directory**:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
uv run --offline --locked --project environments/tabicl_v2 python evaluate_models.py \
  --submission submissions/logistic_baseline_v1.json \
  --submission submissions/lasso_logistic_v1.json \
  --submission submissions/rule_proxy_v1.json \
  --submission results/tabicl_v2_comparator_inputs_v1/random_forest/submissions/random_forest.json \
  --submission submissions/tabicl_v2_fixed_v2.json \
  --submission submissions/tabicl_v2_tuned_v2.json \
  --reference logistic \
  --output results/tabicl_v2_comparison_local
```

The [resource context](../../results/tabicl_v2_comparison_v1/comparison_context.json) reuses actual historical measurements. The three-repeat warm/singleton timing fixture has only 320 TRAIN context rows and eight estimators; do not report it as latency of the full-TRAIN or tuned model. Missing timings/memory stay unrecorded, and differing hardware prevents a controlled speed comparison.

**Still blocked:** PR #5 saves the raw model twice, omits fitted raw-input transformations and exports rounded, noncanonical predictions. PR #3 has no published fitted pipelines and lacks the required portable exports/provenance. Both need complete accepted handoffs and fresh-process replay. Do not substitute their producer summary numbers, weaken the validator, overwrite this comparison, or proceed to Step 7/final collection. Once accepted, run a new complete-roster comparison while preserving this partial analysis.

## Declared execution settings

- Twelve candidates: ensemble sizes `[8,16,32]` crossed with temperatures `[0.7,0.9,1.1,1.3]`. The fixed configuration is candidate index **1**. Reuse its records rather than adding three duplicate fold runs.
- Consecutive query chunks of at most **128** rows; the separate model `batch_size=8` refers to ensemble members.
- Same-environment probability replay/query-equivalence tolerances: absolute `1e-6`, relative `1e-5`; IDs and threshold decisions must agree exactly.
- Smoke membership is selected from the first existing TRAIN-CV fold without consulting labels; selected context and queries retain loader order. Setup and tiny synthetic tests are distinct from the accepted course-data smoke.
- CPU execution caps: **8 GiB** RSS, **120 seconds** for the smoke, and **600 seconds** for each candidate/fold or full-TRAIN-adaptation-plus-validation worker. Wall time includes startup and artifact/replay work; bounded cleanup may extend beyond the deadline. These are limits, not measured inference costs.

Review the protocol before fitting. Exceeding a limit does not authorize silent context reduction, device switching, a smaller search, or new checkpoint selection. Preserve evidence and version any necessary change first.
