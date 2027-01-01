<div align="center">

# Learning Footprints: Understanding and Controlling the Learning Process of Large Language Models

**Jianhui Chen, Liangming Pan**

[![Project Page](https://img.shields.io/badge/Project-Page-208078)](https://chenjianhuii.github.io/LearningFootprints/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

## Overview

How does a language model learn from an individual training token? We introduce the **learning footprint** of a token: the pattern of prediction changes across contexts induced by its gradient update.

Learning footprints exhibit a shared low-dimensional structure. A limited set of observed effects is sufficient to predict a much larger set of unobserved effects. Decomposing footprints reveals recurring directions with interpretable functions, which we call **learning units**. An encoder–decoder view connects these directions to parameter-space updates and enables targeted training interventions, including when the training data are unrelated to the target behavior.

The repository follows the three stages of the paper:

1. **Learning footprints:** measure token-level effects and predict unseen effects from reference footprints.
2. **Learning units:** discover low-dimensional structure, assess stability and cross-domain transfer, and generate functional interpretation evidence.
3. **Training intervention:** reconstruct unseen single-token and batch updates and modulate individual learning units during training.

## Installation

Python 3.10 or newer is required. We recommend a CUDA-enabled PyTorch installation appropriate for your GPU driver.

```bash
conda create -n footprints python=3.11 -y
conda activate footprints
pip install -e '.[paper]'
```

The numerical analysis library is also installable without PyTorch:

```bash
pip install -e .
learning-footprints smoke
python -m unittest discover -s tests -v
```

The smoke test uses synthetic low-rank data, not language-model results. It checks the reference predictor, ICA reconstruction, and reference-span identity.

## Data and models

The data builder downloads public datasets at the recorded revisions: GSM8K, NuminaMath-CoT, AIME 2026, Stanford Alpaca, WikiText-2 and MBPP. The sampled math responses are generated from Qwen2.5-Math-1.5B. We generate the reference, observed and held-out panels from these data; no original response files, footprint matrices, trained axes or historical result caches are required.

Model IDs, revisions where recorded, all measurement budgets, seeds, update scales and decomposition ranks are configured in [configs/paper.json](configs/paper.json). Copy this file if you need to customize a run.

```bash
cp configs/paper.json configs/local.json
export HF_HOME=/path/to/hf-cache
# Authenticate with Hugging Face if required to access gated models.
# hf auth login
learning-footprints --config configs/local.json data
```

A checkpoint can instead be supplied locally by setting its `path` entry in the configuration. For checkpoints whose revision was not recorded, use a verified revision or a local copy of the appropriate released checkpoint. In particular, OLMo-3 intermediate SFT checkpoints require their actual revision or path; do not substitute the final checkpoint for an intermediate one.

## Reproduce the paper

All commands below start from public model checkpoints and newly generated data. Each stage writes its own outputs under `runs/paper/` (or the specified output directory). Intermediate files generated in the same run are reused; nothing needs to be recovered from a previous experiment.

> **Compute requirements.** Full-scale footprint measurement performs many full-parameter gradient and probe-forward evaluations. The 53,260 × 132,770 native panel contains over seven billion entries per component. Each FP32 matrix is about 28 GB; log-odds/loss × total/representation requires about 113 GB per model, before other outputs and shard copies. Start with the smoke test and a small custom configuration. The general-purpose measurement implementation favors clarity over the original production-specific accelerators; the full runs require substantial multi-GPU compute, disk and host memory.

### 1. Learning footprints

```bash
# Fig. 1: prediction changes from a single token update
learning-footprints reproduce fig1

# Table 1 / Fig. 3(a): six models, seven domains
learning-footprints reproduce table1

# Fig. 3(b): reference, observation and target budgets
learning-footprints reproduce fig3b

# Render the resulting plots
learning-footprints plot fig3
```

Use `--model qwen_math`, for example, to run one model. Each score and update convention gets a separate predictor. The main six-model results use actual parameter updates and gold-token log-odds. The scaling experiment uses model-relative equal-norm updates.

### 2. Learning units

```bash
# Fig. 4(a–e): low rank, stability, and cross-domain transfer
learning-footprints reproduce fig4

# Fig. 5 and Fig. 4(f): generate signed interpretation evidence
learning-footprints reproduce fig5
```

The interpretation workflow exports evidence and a documented judge prompt. Supply a fresh judgment for every fitted axis, e.g. using the following format:

```json
[
  {"unit": 1, "description": "A description supported by the evidence", "confidence": "medium"}
]
```

The array must contain one object for every axis of the current dictionary. Record the judge model/version and sampling settings alongside your annotations. The original qualitative review was not fully specified, so the exact reported confidence counts cannot be regenerated automatically.

```bash
learning-footprints annotate path/to/your_labels.json
learning-footprints plot fig4
learning-footprints plot fig5
```

Fresh ICA fits can permute or reverse the signs of axes. Unit IDs in the paper must not be treated as fixed identities in a newly fitted dictionary.

### 3. Parameter-space encoder and training intervention

```bash
# Table 2: unseen single-token and joint-batch updates
learning-footprints reproduce table2

# Fig. 6: unscreened WikiText training, fixed-direction and signed controls
learning-footprints reproduce fig6
learning-footprints plot fig6
```

The intervention selects and orients newly fitted directions on separate selection prompts by default. Alternatively, use the `intervention.units` configuration to supply fresh, evidence-based assignments for the six target behaviors:

```json
{"numerical_space": {"unit": 1, "sign": 1}}
```

This is an example entry only, not an assignment to a known paper unit; supply all six behavior keys with distinct unit IDs. The parameter encoder and decoder stay frozen at the base checkpoint. The ordinary update is computed from each branch's current parameters. The random branches use norm-matched directions orthogonal to the selected direction.

### Additional paper analyses

| Experiment | Command |
|---|---|
| Fixed-rate SGD, matched plausibility scores, equal-norm rescaling (Apps. A–C) | `learning-footprints reproduce table1` |
| Warmed AdamW comparison (App. C) | `learning-footprints reproduce optimizer --model qwen_math` |
| Qwen Math SFT and error/response drift (App. D) | `learning-footprints reproduce temporal --model qwen_math` |
| Released OLMo-3 training checkpoints (App. D) | `learning-footprints reproduce temporal --model olmo3_00000` |
| PCA, ICA, varimax and sparse learning; recurring span coverage (Apps. E–F) | `learning-footprints reproduce fig4` |
| Shared/independent reference-bank sensitivity (App. F) | `learning-footprints reproduce bank-sensitivity` |
| Math/mixed basis overlap on common probes (App. F) | `learning-footprints reproduce mixed-overlap` |
| Update-scale stability (App. F) | `learning-footprints reproduce norm-stability` |
| Frozen math basis, fixed-rate first-order control (App. F) | `learning-footprints reproduce domain-first-order` |
| All-domain native sources (App. F) | `learning-footprints reproduce mixed` |
| Matched 7,000 sources, Qwen3 and OLMo 2 (App. F) | `learning-footprints reproduce matched` |
| Joint updates, first-order vs. finite (App. H) | `learning-footprints reproduce table2` |
| Learning-rate, signed and specificity controls (App. I) | `learning-footprints reproduce fig6` |

See [Reproduction notes](reproduction/REPRODUCTION.md) for the experimental protocols, known differences from the original runs, resource estimates and output locations.

## Running on multiple GPUs

The measurement stage supports independent contiguous source-row shards. Prepare a single shared panel before launching workers, and ensure each worker writes a different row range. Example for the 1,540-source aligned panel:

```bash
learning-footprints prepare aligned
CUDA_VISIBLE_DEVICES=0 learning-footprints measure aligned --model qwen_math --rows 0 770 &
CUDA_VISIBLE_DEVICES=1 learning-footprints measure aligned --model qwen_math --rows 770 1540 &
wait
learning-footprints assemble aligned --model qwen_math
learning-footprints analyze aligned --model qwen_math
```

Use the source count in the generated panel for other experiments. Every shard saves committed rows, and assembly checks coverage, parameters and probe order. Use a fresh output directory when changing experimental settings. Optimizer comparisons should be run without source sharding because they fit a shared warmed optimizer state.

## Repository structure

```text
LearningFootprints/
├── configs/paper.json              # Model and paper experiment settings
├── learning_footprints/
│   ├── data.py                     # Public datasets and rollout generation
│   ├── panels.py                   # Native and tokenizer-aligned panels
│   ├── measurement.py              # Finite effects, update rules, row stores
│   ├── predictors.py               # Reference ridge and prediction metrics
│   ├── decomposition.py            # PCA/ICA/varimax/sparse axes and matching
│   ├── parameter_space.py          # Parameter encoder, decoder and JVPs
│   ├── intervention.py             # Paired training branches and controls
│   ├── training.py                 # SFT trajectory and stage comparison
│   ├── error_exchange.py           # Receiver drift control
│   ├── analysis.py                 # Experiment-level analyses
│   ├── intro.py                    # Single-token demonstration
│   ├── reports.py                  # Plots and interpretation summaries
│   └── cli.py                     # Experiment entry points
├── tests/                         # Numerical and optional tiny-model tests
└── reproduction/REPRODUCTION.md            # Protocols and reproduction boundaries
```

## Extending the framework

The prediction and decomposition modules accept ordinary NumPy arrays or memory-mapped matrices. A custom dataset can supply `problem_id`, `context_id`, `domain`, `prompt` and `solution` records to the panel builders. Additional public checkpoints can be added to `models` and the appropriate model lists. The measurement backend is designed for Hugging Face causal LMs exposing a decoder body through `model.model` and an output-embedding module; other architectures may require an adapter.

For example, infer target effects from observed effects without loading a language model:

```python
from learning_footprints.predictors import ProfileRidge

predictor = ProfileRidge.fit(reference_observed)
alpha = predictor.encode(held_out_observed)
estimated_targets = predictor.decode(alpha, reference_targets)
```

The measure, predict, decompose and intervene stages are separate so experiments can independently change the update convention, plausibility score, reference budget, basis method or training correction.

## Citation

If you use this code, please cite the paper:

```bibtex
@misc{chen2026learningfootprints,
  title={Learning Footprints: Understanding and Controlling the Learning Process of Large Language Models},
  author={Chen, Jianhui and Pan, Liangming},
  year={2026}
}
```

## License

This code is released under the [MIT License](LICENSE). The third-party datasets and model checkpoints remain subject to their respective licenses and access terms; they are downloaded rather than redistributed in this repository.
