# Changelog

## 0.7.1 — unreleased

### Fixed

- **Robot images are drawn as in the paper again.** pero 0.32 (released 2026-11-01) draws the robots slightly differently (11–20% of the pixels of a 32 px image), so a fresh `pip install` since then, of this or any earlier release, gave robots that differ from the paper's and the Hugging Face images; concepts and labels were unchanged. pero is now capped below 0.32 (`pero>=0.18.0,<0.32`), and `tests/test_robot_drawing.py` checks the pixels of six robots against the paper's. The 0.7.0 finding (images identical across numpy 2.0.2–2.5.5 and torch 2.6–2.15) holds for a fixed pero. Sudoku boards are unaffected.

## 0.7.0 — 2026-11-30

numpy, torch and torchvision are no longer pinned, so the package installs next to other libraries.

### Changed

- **Dependencies:** `numpy>=2.0`, `torch>=2.6`, `torchvision>=0.21` instead of `numpy==2.2.6`, `torch==2.8.0`, `torchvision==0.23.0`. The paper's robot images (both concept sets) and Sudoku boards (50 px and 10 px) are byte-identical from numpy 2.0.2 / torch 2.6.0 to numpy 2.5.5 / torch 2.15.0: their generation uses numpy's random numbers only. Trained models, including the digit reader of the Sudoku pipeline's `ocr` stage, can change with the torch version, so the new `paper` extra (`pip install "concept-benchmark[paper]"`, Python 3.10–3.13) pins the versions the paper's models were trained with; `uv sync` in the repository still installs them (`[tool.uv] constraint-dependencies`).
- **CI:** the wheel job also runs with the lowest supported versions (numpy 2.0.2, torch 2.6.0, torchvision 0.21.0).

## 0.6.0 — 2026-11-24

The paper's default automated concept labels and intervention answers now come with the package, so `pip install` covers the automated concept sets and interveners of the paper without CLIP, an LLM, or the repository.

### Added

- **`robots.load_ai_concepts(dataset, source)`**: labels of the paper's automated concept sets for any split of the image robots of the default catalog: `machine_labeled` (the discovered concepts labeled by CLIP), `llm_written` (concepts written by Gemini 2.5 Pro) and `clip_words` (single words ranked by CLIP), from the paper's seed-1014 label-free models applied to every robot image.
- **`robots.load_ai_concept_scores(dataset, source)`**: the scores the automated labels were cut from (a label is 1 when its score is at least 0.5, the single cutoff the paper used to train CEM, ProbCBM, and ECBM on the same labels; the CBM is the label-free model and uses the scores), to apply another cutoff.
- **`robots.load_intervention_answers(dataset, source)`**: answers of the paper's interveners, shaped like the concepts: `perfect` (true labels), `expert` (true labels, each wrong with probability 1 − `accuracy`, 0.2 by default; the same robot and concept always get the same answer for a given seed) and `llm` (Gemini 2.5 Flash-Lite on 224 px images). The LLM answers cover every robot image and the true, discovered, `llm_written` and `clip_words` concepts: for each image the first answer of the paper's runs (seeds 1014–1023), and a new query for the 573 images that were never in a test set.
- `scripts/paper/build_pip_defaults.py` builds both files (`concept_benchmark/data/defaults/`).

Your own concept lists, other LLMs or prompts, the concept selection policy and the models stay in the repository.

## 0.5.1 — 2026-11-20

New Sudoku board options; the paper's boards, images, fingerprints and paths are unchanged at the defaults, and the paper's results are those of `v0.5.0` (`paper-results.zip` of that release).

### Added

- **Sudoku board options** in `sudoku.DatasetGenerator` / `SudokuBenchmarkConfig` and `scripts/sudoku_pipeline.py`: `pencil_mark_ratio` (0.22) and `pencil_mark_sizes` ((2,)) for pencil marks, `printed_digit_ratio` (0.35) for printed givens, `blank_cell_ratio` and `symbol_cell_ratio` (0) for blank cells and letters (A–Z) on invalid boards, and `render_options` for any other `image_transform` argument. Blank cells and letters break every row, column and block they are in, appear only on invalid boards (the share of valid boards is unchanged), and are read as 0 ("other") in tabular data and by the digit recognizer. Options away from their defaults get their own fingerprint and `_bo<hash>` paths.

### Fixed

- **Printed Sudoku boards draw every digit.** With `font_style="printed"`, every non-given digit was left blank, so a board showed only its printed givens while its labels described the full board. Printed boards now draw them in print; their fingerprint changes, so cached printed boards are regenerated. Handwritten boards, including the paper's, are unchanged.

## 0.5.0 — 2026-11-06

The camera-ready release of the paper. **`automation_table` gives different numbers than 0.4.x for the same model**, because it verifies concepts in a new order and stops early (first item below); the paper's main selective-accuracy target is now 0.99 (0.90 and 0.95 in the appendix).

### Changed

- **Sudoku interventions follow conceptual safeguards.** `automation_table` verifies the concepts of a deferred board one at a time, in order of the expected change in the label probability per unit of cost (Joren et al., 2024), and stops once the board leaves the abstention band, when no concept can change the label probability, or after the budget. It used to verify the first `b` concepts in index order on every deferred board. `automation_table` takes `concept_costs`. The paper's Sudoku results were re-scored from the stored models with this policy, at the selective-accuracy target 0.99 in the main text; the earlier cells are archived in `results/paper/sudoku/archive/index_order/`.
- The robot text corpus capitalizes the first letter of every sentence, the hard corpus states antennas, knees, and elbows in one clause each, and the semi-structured templates no longer name a color (it was drawn at random, unrelated to the robot).

### Added

- Croissant metadata with the Responsible AI fields for the three Hugging Face datasets (`docs/hf/croissant/`).
- `paper-results.zip` of this release holds the re-scored Sudoku cells (`sudoku/cells/`, with `__cost-*` cells at τ = 0.95 and 0.99), the budget sweep, the deferred boards with every concept verified (`sudoku/ceiling/`), and the cells of 0.4.x (`sudoku/archive/index_order/`).
- `scripts/paper/reevaluate_sudoku_checks.py` (re-score the stored Sudoku models), `measure_intervention_ceiling.py` and `make_sudoku_ceiling_table.py` (deferred boards with every concept verified), `make_robot_text_table.py`.

## 0.4.1 — 2026-10-14

### Fixed

- **Sudoku board images no longer reveal the label through their layout.** The cells drawn in the printed font were chosen with a seed equal to the weighted digit sum of the board, which is the same number for every valid board (each row and column sums to 45), so all valid boards shared one printed/handwritten layout and invalid boards did not; a logistic regression on the layout alone told them apart with 97% accuracy without reading a digit (reported by a user who trained an image model on the Hub dataset). The seed is now a hash of the board, so every board gets its own layout and the same board still gets the same one. Present in the images of every release before 0.4.1. No result in the paper reads pixels: every model is trained on the true digits and evaluated on the digits the recognizer reads cell by cell, so the layout could not reach them. The paper's boards are those of `v0.4.0` (`git checkout v0.4.0`); `RENDER_VERSION` is 3, image dataset folders carry it (`…_seed171_r3`), and the Hub dataset `juliannski/sudoku` was regenerated (the 0.4.0 images remain at revision `e0a31cfb`).

## 0.4.0 — 2026-10-07

### Changed

- **The default robot label rule is now `balanced`.** No single concept decides the label and both classes are equally likely. The previous rule is `label_rule="sparse"` (CLI: `--label-rule sparse`). Datasets generated with default settings differ from 0.3.x; a config saved by 0.3.x needs `label_rule: sparse`.
- `plot_alignment_comparison` takes a table with one row per run (`concepts`, `model`, `accuracy_before`, optional `accuracy_after`) instead of a dict of gains.
- `plot_intervention_curve` averages several runs, draws a standard-error band and takes `group=` to draw one line per model or concept set.
- ECBM follows the authors' code; the settings `ecbm_emb_size`, `ecbm_inference_steps` and `ecbm_inference_lr` are gone and must be deleted from a config saved by 0.3.x.
- `set_deterministic_seed` also turns on PyTorch's deterministic algorithms (with warnings instead of errors).

### Added

- `DatasetGenerator.generate_splits()`: the train/validation/test split of the paper.
- `ROBOT_LABEL_RULES`, `label_rule`: the two label rules and the training foot subtypes that go with each.
- Plots: `plot_intervention_heatmap`, `plot_automation`, `plot_concept_report`, `plot_answer_reliance`, `plot_confidence`.
- Metrics: `abstention_threshold`, `decision_threshold`, `selective_at` (the paper's selective-classification protocol), `classwise_thresholds`, `intervention_metrics`.
- `experiments.evaluate`: `train_cbm`, `train_dnn`, `intervention_table`, `automation_table`, `coverage_at_target`, `predict_labels`, `predict_proba_positive`; the pipelines and the examples are built from these blocks.
- `plot_intervention_curve` and `plot_automation` draw the paper's two panels.
- Robot pipeline: `--label-rule`, `--intervention-encoding`, `--intervention-sources self`, `--dump-interventions`, the `noisy_human_concepts` concept source, and all four architectures on every concept source.
- Sudoku pipeline: ECBM, the optional `diagnose` stage, and abstention thresholds fitted with the rule that applies them.
- `experiments/real_data.py`: interventions on Derm7pt and CUB.
- `scripts/paper/`: the scripts behind every table, figure and test of the paper. They read one results folder (`--results-root`): the paper's results, a separate download on the releases page, or your own runs copied with `collect_pipeline_runs.py`.
- `LICENSE`, `concept_benchmark.__version__`.

### Fixed

- Sudoku automation follows conceptual safeguards as published: the label probability is Platt-scaled on validation (`PlattScaling`, `calibrate` in the sudoku config, `calibrate=` in `automation_table` and `coverage_at_target`), the model predicts a valid board above 0.5 and abstains on `[t, 1 - t]` with `t` fitted once on validation. The tuned decision cut that the pipeline refit at every budget is gone. Uncalibrated, the propagated probability of a valid board is about 0.3 (27 concepts at 0.96 each), and the safeguard deferred every valid board at 18 px.
- Every sudoku board is written in its own handwriting (the board index seeds the glyphs; before, a digit in a cell was drawn the same way on every board, 729 glyphs in all), and the digit recognizer is trained on the training boards only, so the validation boards (where the thresholds are fitted) and the test boards carry handwriting it has never seen. Detection errors are now real: about a fifth of the 50 px boards carry a misread digit.
- Sudoku boards at any `cell_px` are the 50 px board resampled: printed starters, candidate bubbles and lines keep their proportions (at 18 px the starters used to overflow their cells and the bubbles covered the digits). The drawing at 50 px is unchanged; the handwriting (next entry) changes every board.
- The impaired-detection condition of the sudoku benchmark is 10 px per cell (the paper's second resolution; `--cell-px 10`). Rendered correctly, 18 px does not impair detection: the recognizer reads 99.5% of the cells at 50, 18 and 12 px alike, and only at 10 px does it fall (99.3% per cell, a misread digit on half the boards instead of a fifth).
- `opencv-python-headless` is a declared dependency: the sudoku image generator and the digit recognizer import `cv2`, which `uv sync` did not install.
- The sudoku digit recognizer's best epoch is saved as a copy. It used to be saved as `state_dict()` tensors moved with `.cpu()`, which on a CPU- or MPS-trained model are the live weights, so the last epoch was saved under the best epoch's accuracy; when the last epoch diverged (one run in a fresh clone on macOS went from 99.95% to 80% cell accuracy at epoch 5), the recognizer misread a fifth of the digits and the CBM evaluated on them predicted at chance. CUDA runs, including the paper's, copy on `.cpu()` and were not affected.
- The robot text pipeline runs again: it read a config field removed with the render-space revert (`group_split_by_semantic_id`; the split groups by robot row as in the paper), and its concept detector has a `predict_proba` for the model API that `ConceptBasedModel` now calls.
- The sudoku digit recognizer trains until its validation cell accuracy stops improving (up to `ocr_epochs` = 5, stopping after `ocr_patience` = 3 epochs without improvement, in the sudoku config) and keeps the best epoch. It used to train for two epochs with no check: on one seed in ten it stopped at 97.6% cell accuracy (the others 99.6–99.9%), which put a misread digit on 84% of that seed's boards and halved the coverage of every model on it.
- Sudoku: corruptions that cancelled out left about 1% of the "invalid" boards valid; the generator now redraws until a concept is violated. Datasets regenerated with 0.4.0 differ from 0.3.x in those boards.
- Abstention follows one rule, `min(p, 1 - p) >= t` (`abstention_mask`), in the threshold fit, `selective_at` and the intervention strategies (`coverage` and `selective_accuracy` take a confidence and keep `confidence >= threshold`; `selective_kept` keeps `min(p, 1 - p) <= threshold`); the two inequalities used before could disagree by one floating-point ulp.
- `decision_threshold` returns a threshold inside a run of tied best thresholds and the accuracy at that threshold.
- A concept probability of exactly 0.5 counts as present everywhere, and a label logit of exactly 0 predicts the negative class, as `LogisticRegression.predict` does.

### Removed

- `concept_benchmark.metrics.compute_selective_metric` and `experiments.metrics` (use `selective_at`, which applies the same abstention band).
- `experiments.utils` keeps only `run_alignment`: `determine_device`, `get_loader_config`, `compute_accuracy` and `patch_macos_dataloader` live in `concept_benchmark.utils`, and `experiments.utils.train_dnn` is replaced by `experiments.evaluate.train_dnn`, which returns the trained model instead of a test accuracy.

- `plot_regime_comparison` (use `plot_intervention_heatmap`).
