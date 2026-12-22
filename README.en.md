<a name="top"></a>
<h1 align="center">
  <img src="docs/assets/path2cell-banner.png" width="100%" alt="Path2Cell">
</h1>

<p align="center"><strong>Predict cell population levels from whole-slide images and compare where the two models focus</strong></p>

<p align="center">
  <a href="README.md">简体中文</a> · <strong>English</strong>
</p>
<p align="center">
  <a href="#install">Install</a> · <a href="#data">Prepare data</a> · <a href="#train">Train</a> · <a href="#predict">Predict</a> · <a href="#results">Interpret results</a> · <a href="#targets">Change targets</a> · <a href="#settings">Settings &amp; help</a>
</p>

**Path2Cell** trains two independent classifiers from two labels per whole-slide image. It extracts features from tissue patches once, then uses those shared features to predict whether each cell population is high or low. Each prediction comes with an attention map and a measure of how much the two maps overlap. Slide-level labels are sufficient for training. You do not need to outline individual cells.

| What do you have? | Where to start |
| --- | --- |
| Slides with two labels each | Fill in the [CSV template](examples/labels.en.csv), [prepare the data](#data) and [train the models](#train) |
| A model directory from an earlier Path2Cell run | [Predict new slides](#predict) without providing labels for them |
| A different pair of cell populations | Follow the [CAF and TAM example](#targets) and retrain using their labels |

The tutorial uses **POSTN and SPP1** as examples. Both can be high, both can be low, or the two predictions can differ.

<a name="install"></a>
## 01　Install

Use **Python 3.10 or later**. [Download the source](https://github.com/Hao-Zou-lab/Path2Cell/archive/refs/heads/main.zip), extract the archive and open a terminal in the directory containing `pyproject.toml`. Run the following command and use the same directory for the examples below.

```bash
python -m pip install .
```

The repository contains no research slides or model weights. On the first training run, Path2Cell downloads and verifies a general-purpose [ResNet50 image encoder](https://huggingface.co/timm/resnet50.a1_in1k) and caches it locally. You train both classifiers on your own labeled slides.

<details>
<summary>How do I prepare the encoder for offline training?</summary>

On a computer with internet access, download the [pinned encoder file](https://huggingface.co/timm/resnet50.a1_in1k/blob/767268603ca0cb0bfe326fa87277f19c419566ef/model.safetensors) and rename it to `resnet50_a1_in1k.safetensors`. Create a fresh `models/` directory on the training machine and place the file there. Run the same training command shown below.

</details>

<a name="data"></a>
## 02　Prepare slides and labels

Copy the [English template](examples/labels.en.csv) or [Chinese template](examples/labels.csv) to the project root as `labels.csv`. Save the file in UTF-8. Use the layout below or update the paths in the CSV to point to your slides.

```text
Path2Cell/
├── labels.csv
├── slides/
│   ├── 001.svs
│   ├── 002.svs
│   ├── …
│   └── 006.svs
└── new_slides/
    └── 007.svs
```

**Use one row per slide.** For example, if you measured the abundance of both populations independently, apply the predefined cutoff for each population. The first row assigns patient P001's slide to training, with high POSTN and low SPP1. The six rows illustrate the format and split only. They do not establish a recommended sample size.

```csv
slide,patient_id,split,POSTN,SPP1
slides/001.svs,P001,train,High,Low
slides/002.svs,P002,train,Low,High
slides/003.svs,P003,train,Low,Low
slides/004.svs,P004,train,High,High
slides/005.svs,P005,val,High,Low
slides/006.svs,P006,val,Low,High
```

| Column | What to enter |
| --- | --- |
| `slide` | A unique slide path. Relative paths start in the directory containing `labels.csv` |
| `patient_id` | A de-identified patient ID. Keep all slides from each patient in the same split |
| `split` | Use `train` for fitting and `val` for model selection. Each split needs both high and low examples for each target |
| `POSTN`, `SPP1` | The measured or annotated category for each target. Enter `High` / `Low` in any letter case, or `高` / `低` |

> **Before splitting the data**　Define high and low for each target as part of your study design. Training requires both sets of labels. To evaluate generalization, reserve an independent group of patients for evaluation and keep them out of training and model selection.

<a name="train"></a>
## 03　Train both models

```python
import Path2Cell as p2c

predictor = p2c.train("labels.csv", model_dir="models", progress=print)
```

Path2Cell identifies tissue and samples 256 × 256 pixel patches at full resolution with a stride of 256 pixels by default. Each patch is resized to 224 × 224 pixels. A frozen ResNet50 encoder then extracts 1,024 features per patch.

Two CLAM classifiers independently learn how to combine patch features into slide-level predictions. Training runs for 200 epochs by default. Each classifier keeps the epoch with its highest validation ROC AUC, a measure of how well it distinguishes high from low. The selected epochs can differ.

| Files in `models/` | Purpose |
| --- | --- |
| `config.yaml` | Target names and all settings used for training |
| `postn.pt`, `spp1.pt` | Trained classifiers |
| `resnet50_a1_in1k.safetensors` | Shared image encoder |
| `history.csv` | Training loss (`train_loss`) and validation ROC AUC (`val_auc`) for each target and epoch |
| `cache/` | Cached features from the training slides. You can leave these behind when moving a model |

**To predict on another machine**, copy the configuration, both classifiers and the encoder into one directory when using the defaults. **For another training run**, choose a fresh `model_dir`. Path2Cell will stop if it would overwrite an existing model or configuration.

<a name="predict"></a>
## 04　Predict new slides

### One slide

In a new Python session, point to the trained model directory. Path2Cell reads its `config.yaml` automatically. Use a separate output directory for each slide.

```python
import Path2Cell as p2c

result = p2c.predict(
    "new_slides/007.svs",
    model_dir="models",
    out_dir="results/007",
)

print(result.scores.to_string(index=False))
print(result.patch_scores.head())
```

`result.scores` contains one row for the slide. `result.patch_scores` contains coordinates and attention scores for each patch. If you just finished training, you can use the returned object directly with `predictor.predict("new_slides/007.svs", out_dir="results/007")`.

### A batch of slides

```python
import Path2Cell as p2c

batch = p2c.predict_batch(
    "new_slides/",
    model_dir="models",
    out_dir="results/batch",
    progress=print,
)

print(batch["summary"])
print(batch["failures"])
```

Pass a directory or a list of slide paths. Directory input scans only the top level for `.svs`, `.tif`, `.tiff`, `.ndpi` and `.mrxs` files. OpenSlide must be able to read the images. Keep file names unique within the batch, even after removing extensions.

Look in `results/batch/` for `batch_summary.csv` with successful predictions, `failed_slides.csv` with paths and errors, and `batch_summary.json` with total and successful counts plus failure details. Each successful slide gets its own subdirectory, such as `results/batch/007/`.

<details>
<summary>Reuse models across calls or skip image rendering</summary>

Reuse one predictor to avoid loading models repeatedly. The example below skips both types of plots while keeping scores, overlap statistics, tables and cached features.

```python
import Path2Cell as p2c

predictor = p2c.Path2CellPredictor(
    model_dir="models",
    save_heatmaps=False,
    save_colocation=False,
)
batch = predictor.predict_batch("new_slides/", out_dir="results/tables")
```

</details>

<details>
<summary>Run the examples from a terminal</summary>

Choose a fresh model directory if you run the training script. If you already have trained models, run just the last two commands.

```bash
python examples/train.py labels.csv --model-dir models
python examples/predict_single.py new_slides/007.svs --model-dir models --out results/007
python examples/predict_batch.py new_slides/ --model-dir models --out results/batch
```

</details>

<a name="results"></a>
## 05　Interpret the results

Start with `results/007/slide_level_scores.csv` for the slide-level predictions. Use the heatmaps and coordinate tables to locate the patches that drew the models’ attention. The numbers below are illustrative.

### How strongly does each model favor the high group?

Suppose `POSTN_p_positive` is **0.81** and `SPP1_p_positive` is **0.64**. The models assign probabilities of 81% and 64% to their respective high groups. The first value does not mean that 81% of the cells belong to the POSTN population.

**The combined score** (`Coordination`) is the geometric mean of the two probabilities. Here **√(0.81 × 0.64) = 0.72**. This summarizes the strength of both predictions. It does not estimate the probability that both populations are high.

### How much do the two regions of attention overlap?

For each model, compute the 75th percentile of patch attention scores on this slide. By default, each model selects patches **strictly above** its own threshold. Tied scores can leave fewer than a quarter of patches selected.

<img src="docs/assets/overlap.svg" width="100%" alt="Of 16 patches, each model selects four. Two are shared, six are selected by at least one model, and the overlap is 0.333.">

Each grid shows the same 16 patch positions. Coral marks the first model’s selections and blue marks the second model’s. The two purple squares with white dots belong to both sets. Each model selects four patches, covering 4 + 4 − 2 = 6 distinct positions in total.

**Spatial overlap** (`colocation`) divides the number of shared patches by the number selected by either model. Here **2 ÷ 6 ≈ 0.333**. If neither model selects any patches, the union is empty. The result is `NaN` and the CSV field is blank.

> Both classifiers can predict low and still focus on the same tissue. Attention describes the relative importance of patches to a model. Heatmaps and overlap alone cannot establish that two cell populations physically co-localize.

<details>
<summary>Slide and patch table reference</summary>

| `slide_level_scores.csv` | Meaning |
| --- | --- |
| `slide_id`, `n_patches` | File name without the extension and number of patches analyzed |
| `POSTN_label`, `SPP1_label` | Predicted class for each population, `High` or `Low` by default |
| `POSTN_p_positive`, `SPP1_p_positive` | Predicted probability of the high group for each target |
| `POSTN_high_count`, `SPP1_high_count` | Number of high-attention patches selected by each model |
| `Coordination` | Geometric mean of the two high-group probabilities |
| `colocation_count`, `colocation_union_count` | Numbers of patches selected by both models and by at least one model, respectively |
| `colocation` | Intersection over union of the high-attention patch sets (Jaccard index) |

Each row of `patch_scores_coords.csv` represents one patch. `x` and `y` give its upper-left corner in full-resolution pixels. `POSTN_score` and `SPP1_score` are raw attention scores. They can be negative and should not be interpreted as probabilities. `POSTN_high` and `SPP1_high` flag the patches selected by each model. `colocation_high` marks patches selected by both.

</details>

<details>
<summary>Heatmaps, overlap images and coordinate files</summary>

| File | Contents |
| --- | --- |
| `007_blockmap_POSTN.png`, `007_blockmap_SPP1.png` | Attention maps colored by each model’s within-slide ranks |
| `007_colocation_overlay.png` | Selected regions overlaid on a slide thumbnail |
| `007_colocation_pure.png` | Selection map. Gray means neither model, coral means the first only, blue the second only, purple both, and white unsampled |
| `postn_coords.csv`, `spp1_coords.csv`, `colocation_coords.csv` | Coordinates selected by the first model, the second model and both models, respectively |
| `metadata/007_run.json` | Settings, slide path, model checksums, rendered images and plotting errors. Review local paths before sharing |

</details>

<details>
<summary>Recalculate overlap at another threshold or change the heatmap colors</summary>

Use `result` from the single-slide example. This calculates overlap at the 90th percentile without rerunning prediction or modifying the original tables. Redrawing images requires the original slide and replaces files with the same names. The redrawn overlap image still uses the original prediction threshold.

```python
overlap = p2c.build_colocation_table(result.patch_scores, quantile=0.90)
print(overlap[["slide_id", "intersection_count", "union_count", "colocation"]])

result.plot_heatmap(tag="POSTN", cmap="viridis", alpha=0.5)
result.plot_colocation()
```

</details>

<a name="targets"></a>
## 06　Train on a different pair of cell populations

For example, suppose you want to study **CAF and TAM**. The training and prediction functions stay the same. Supply the new labels and a matching target configuration.

1. Prepare high and low labels for each new target in `caf_tam.csv`. Use the header `slide,patient_id,split,CAF,TAM`. Renaming the old columns alone will not teach the classifiers to predict the new populations.
2. List both names in the [configuration file](examples/custom_targets.yaml). Each `name` must match its CSV column exactly.
3. Train in a new directory. For prediction, point to that directory to load the new target names automatically.

```yaml
targets:
  - name: CAF
  - name: TAM
```

```python
import Path2Cell as p2c

p2c.train(
    "caf_tam.csv",
    config_path="examples/custom_targets.yaml",
    model_dir="models_caf_tam",
    progress=print,
)
result = p2c.predict(
    "new_slides/007.svs",
    model_dir="models_caf_tam",
    out_dir="results/caf_tam",
)
print(result.scores[["CAF_label", "TAM_label", "Coordination", "colocation"]])
```

Output columns and heatmap names follow the new targets. For long column names, set a short, distinct `tag` for each target to use in outputs. The `name` still identifies the column in the label table.

<a name="settings"></a>
## 07　Settings and troubleshooting

The [full default configuration](src/Path2Cell/configs/default.yaml) covers patch sampling, tissue segmentation, training, metrics and plotting. Keep both `targets` in a custom file and specify only the other values you want to change. For example, save the following as `experiment.yaml` and pass `config_path="experiment.yaml"` when training.

```yaml
targets:
  - name: POSTN
  - name: SPP1
patching:
  batch_size: 16
training:
  epochs: 50
```

| Problem | What to check |
| --- | --- |
| GPU runs out of memory | Reduce `patching.batch_size` from 64 to 16 for feature extraction. Path2Cell selects CUDA when available. Pass `device="cpu"` to train or predict on the CPU |
| No valid tissue patches | Check staining, scan resolution and tissue area. Small tissue regions may fall below the default area threshold. Inspect the tissue before adjusting `segmentation.a_t` |
| A class is missing | Check both high and low counts for each target in both `train` and `val`. Reassign patients as needed |
| Model files cannot be found | Point `model_dir` to the completed run containing the configuration, encoder and both classifiers |
| Tables are present but plots are missing | Check `plot_errors` and the plotting options in `metadata/007_run.json`. Successfully computed scores are retained |

A patch of a given pixel size can cover different physical areas across scanners. Compare microns per pixel and sampling scale between the training and prediction slides.

## Citation and licensing

Path2Cell uses the [CLAM models and slide processing methods from Mahmood Lab](https://github.com/mahmoodlab/CLAM). Please cite the original work in publications that use these methods.

> Lu, M. Y. et al. [Data-efficient and weakly supervised computational pathology on whole-slide images](https://doi.org/10.1038/s41551-020-00682-w). *Nature Biomedical Engineering* **5**, 555–570 (2021).

Original Path2Cell code is covered by the [MIT license](LICENSE). Distribution of the combined program containing CLAM-derived code is subject to [GPLv3](LICENSE-CLAM.md). See the [third-party notices](LICENSE-THIRD-PARTY) for sources, modifications and upstream usage statements.

---

<p align="center">
  <a href="#top"><img src="docs/assets/path2cell-logo.png" width="60" alt="Path2Cell"></a><br>
  <a href="#top">Back to top</a> · <a href="README.md">简体中文</a> · <a href="https://github.com/Hao-Zou-lab/Path2Cell/issues">Report an issue</a>
</p>
