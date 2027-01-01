# Reproduction protocol

This repository is a from-scratch implementation of the paper's experimental framework. It is not a result archive. Public checkpoints and datasets are the initial inputs. All panels, measured profiles, linear predictors, bases and training trajectories are produced by new runs.

## Measurement conventions

| Result | Update | Readout |
|---|---|---|
| Fig. 1 | Fixed-rate SGD | Finite probability change (percentage points) |
| Table 1 and Fig. 3(a) | Equal-norm SGD, absolute radius 0.022184060549 | Finite gold log-odds; Total, Representation, Head |
| Fig. 3(b) | Equal-norm SGD, radius 1e-5 × checkpoint parameter norm | Finite gold log-odds; parallel loss-decrease control |
| Fig. 4(a,b,f) | Equal-norm SGD | Finite representation log-odds |
| Fig. 4(c–e) | Equal-norm SGD | Finite representation log-odds; first-order fixed-rate control available separately |
| Fig. 5 | Equal-norm source increments, decoded directions | Local first-order activations and representation responses |
| Table 2 | Equal-norm input, decoded update not renormalized | Independently written finite updates; separate JVP control |
| Fig. 6 | Fixed-rate SGD + fixed/sign-aware unit correction | Actual parameter writes; gold log-odds or specified log probability ratio |

Every finite measurement resets to the initial checkpoint before the next source. The three readout states are baseline (m0), updated head on baseline hidden states (m1), and fully updated model (m2). Their differences are Total=m2−m0, Head=m1−m0 and Rep=m2−m1. The same split is used for cross-entropy decrease. Tied input/output weights are updated once. Aligned probes sum the per-native-token differences over their shared character spans.

The parameter encoder uses the linear response of the frozen hidden-state path. The dual is computed from the nonorthogonal ICA directions. The decoder combines equal-norm reference increments using zero-sum reference coefficients. Neither the decoder nor the control step assumes that the encoder and decoder are exact inverses.

## Initial inputs

- Public model IDs and recorded full revisions are specified in `configs/paper.json`. The recorded Qwen Math and Llama revisions are pinned. OLMo 2 and Gemma had only abbreviated local revision records (a1847dff3500 and 299a8560bedf respectively); their default repositories resolve the available release unless you set a verified revision. Qwen3-4B likewise lacks a verified original revision. OLMo-3 stage3-step11921 is the recorded base checkpoint name, which must be resolved against the public release or supplied locally. The intermediate SFT checkpoints have explicit path/revision requirements.
- Data revisions live in `learning_footprints/data.py`. Do not redistribute third-party checkpoints or source datasets with the repository.
- Sampled math responses use BF16 generation on CUDA, temperature 1, top-p 1, top-k 0 and up to 512 new tokens. The primary math panel generates 8 responses for each of 24 GSM8K problems. The seven-domain pool is generated separately and shared across models. The fresh source pool is larger than the original sampled pool to supply enough disjoint positions for the aligned and large native panels. The number of source tokens in the primary 192-response math experiment is determined by actual rollout lengths; it is not forced to 53,260 by duplicating or padding positions.
- Problem identities normalize Unicode NFKC, case and whitespace. Whole problems are assigned before positions are used. The six-model panel allocates 176 reference and 44 held-out source positions per domain, 7,775 observations and 2,699 target spans, with tokenizable shared boundaries. Native scaling sets the four original fold sizes and nested target budgets. A fresh panel does not have the same exact problem keys as the paper.
- The primary math panel assigns 18/3/3 source problems to discovery, validation and test, and measures 43,154 probes. A 3,696-position candidate observation block is separated by problem from 39,458 target probes. We select 2,000 observations passing the baseline error-mass filter, leaving 1,696 strict held-out positions. This preserves the probe counts and position-level strict holdout without requiring an old split file.

## Prediction and decomposition

- Reference-only centering, RMS scale with positive median/5 floor, regularization 0.01 times mean Gram diagonal, FP64 Cholesky solve. Decomposition uses centered RMS and the shared reference span; other prediction experiments use raw RMS.
- Table 1 macro-averages the 42 ordered off-diagonal domain scores. The representation share is a signed inner product with total effects, not a parameter norm.
- The native scaling panel uses 53,260 sources and 132,770 probes, with 126/252/504/1,008 references, 500/2,000/8,000/32,770 observations and six nested target budgets between 10,384 and 100,000. Scores use equal-weight fold aggregation.
- PCA whitening and symmetric FastICA discover directions in the span of centered reference footprints. The reference coefficients are derived from this compact span and enforce zero sum. Fits use the predicted discovery rows; held-out variance is calculated against actual measured test rows, either with observed-input estimates or oracle-target coefficients.
- Matching maximizes total absolute cosine with a one-to-one assignment, then computes sign-aligned activation Pearson correlations on common measured validation rows. Thresholds are 0.70 and 0.60. The eight main seeds are 42–49; retention uses the preceding rank as denominator. A nonconvergent pair receives zero matches.
- The seven-domain panel uses ten positions from each of 100 responses/domain, with a 900/100 finite train/test split and problem-disjoint 80/20 evidence split. Independent domain fits use 400 sources, 32,770 fit probes and 10,384 target probes. Matched 7,000-source and large native analyses are available separately. The matched panel uses common tokenizer boundaries; source and probe group IDs are generated anew.

## Intervention

The paper uses six annotated behavior directions. In a fresh fit the axis ordering and sign are arbitrary. The default release workflow selects distinct axes on separate behavior selection prefixes and orients each direction by its selection effect. This deterministic selection is a **new replacement for the original qualitative selection**, not a claim to recover the same six units. For a closer methodological reproduction, generate interpretation evidence first, select units using the descriptions and provide the six unit/sign assignments in the configuration. Evaluation prompts are not used to choose the units by the default procedure.

Intervention uses previously unused WikiText-2 articles relative to the seven-domain source panel, with 64 context tokens and 256 supervised tokens per response, two responses per training batch, 20 steps and three seeds. Training data are not screened by activation. All paired branches see the same ordered batches for the seed; each computes its own gradient. Amplify/ablate use ±|a_k|d_k, and the separately labeled signed conditions use ±a_k d_k. Random unit combinations are orthogonalized against the selected direction and norm-matched to the correction. Rate multipliers are 1, 10, 30 and 100. Differences are paired to ordinary SGD in millinats.

The public behavior templates follow the paper's six primary proxy groups and contextual controls, including standalone whitespace, comment/hashtag markers, digits, quantity questions and addition operators. The original exact instantiated 004/006 prompts were not in the source package, so the templates are regenerated; tokenizer-incompatible candidate strings are rejected and counts are recorded.

## Output layout

| Stage | Output under configured run directory |
|---|---|
| Generated data | `corpus.json`, `downloads/` |
| Source/probe panel | `panels/<panel>[/<model>]/panel.json`, encodings and contexts |
| Measured effects | `measurements/<panel>/<model>/<condition>/` |
| Table 1, Fig. 3(a), metric/update comparisons | `analysis/aligned/<model>/base/` |
| Fig. 3(b) | `analysis/scaling/<model>/fold_scores.csv`, `scaling.csv` |
| Fig. 4(a,b), decomposition comparisons | `analysis/units/math/qwen_math/base/equal_norm/` |
| Fig. 4(c–e) | `analysis/domains/` |
| Fig. 4(f), Fig. 5 | `analysis/interpretation/` |
| Table 2 | `analysis/table2/` |
| Fig. 6 | `analysis/intervention/` |
| Temporal controls | `checkpoints/`, `analysis/temporal/`, `error-exchange-qwen_math/` |
| Generated plots | `figures/` |

The row store writes a Boolean commit journal only after every requested profile and the gradient norm have been flushed. A partial run can continue within its own directory. Independent source shards must be nonoverlapping and cover the panel exactly; the assembly command rejects protocol mismatches.

## Validation and boundaries

The clean implementation preserves the original finite readout, reference predictor and main mathematical procedures, while replacing the archived-input runners with freshly generated panels. The original specialized CUDA/Triton fused readout and packed native measurement engine are not included. The released implementation uses a straightforward Hugging Face/PyTorch measurement backend; its full-scale runtime and GPU memory consumption have not been benchmarked.

The archived original rollout text, per-problem assignments, exact original confidence annotations and unit identities are intentionally not inputs. Newly generated data, newly fitted ICA axes, and newly instantiated evaluation prompts can change numerical results. The aim is methodological reproduction, not bitwise equality or recovery of published rows.

This release includes the principal experiment paths and the current controls enumerated in the README. The release recomputes the recurring/activation-predictable subsets, rank-256 shared/independent reference-bank sensitivity, math/mixed loading matches on a common probe set, the coupling matrix and competing-vocabulary evidence. These counts and identities will differ from the original runs. The coupling check uses the newly selected intervention units if available, otherwise the first six freshly fitted axes; it is a diagnostic rather than an exact recovery of the published six-column result. The historical budget and screened-source/generation pilots are excluded by design. The empirical Fisher discussion is analytical and needs no experiment script. These boundaries should be resolved or reported if an exact appendix-wide reproduction claim is required.

Validation performed in the release workspace: six CPU numerical tests passed, including the ridge equation, dense/chunked score agreement, span extension and zero-sum identity, PCA/ICA/varimax equivalence at equal rank, problem disjointness and balanced references. The synthetic smoke run passed. Full GPU execution, public dataset downloads and the optional tiny-model PyTorch test were not run in the release workspace, which did not have PyTorch or Transformers installed. Before publication, run the optional test and a scaled-down public-data round through each GPU stage, followed by the paper-scale runs.
