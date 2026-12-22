<a name="top"></a>
<h1 align="center">
  <img src="docs/assets/path2cell-banner.png" width="100%" alt="Path2Cell">
</h1>

<p align="center"><strong>从病理全切片预测两种细胞亚群的高低水平，比较模型关注的组织区域</strong></p>

<p align="center">
  <strong>简体中文</strong> · <a href="README.en.md">English</a>
</p>
<p align="center">
  <a href="#install">安装</a>　·　<a href="#data">准备数据</a>　·　<a href="#train">训练</a>　·　<a href="#predict">预测</a>　·　<a href="#results">解读结果</a>　·　<a href="#targets">更换亚群</a>　·　<a href="#settings">参数与排错</a>
</p>

**Path2Cell** 用每张切片的两列标注训练两个独立的分类模型。它把组织区域切成图块，只提取一次图像特征，再分别给出两个亚群的预测、注意力热图和关注区域的重合度。训练只需要切片级标注，无需逐个勾画细胞。

| 你手头有什么 | 从哪里开始 |
| --- | --- |
| 有切片和两列高低标注，想第一次训练 | 下载[标注表模板](examples/labels.csv)，按[数据准备](#data)填写，再[训练模型](#train) |
| 已有用 Path2Cell 训练好的模型目录 | 直接[预测新切片](#predict)，无需为新切片提供标注 |
| 想研究另外两个亚群 | 参考 [CAF 和 TAM 示例](#targets)，用新标注重新训练 |

教程用 **POSTN 和 SPP1** 举例。两个模型各自判断高低，同一张切片可以同时为高、同时为低，也可以一高一低。

<a name="install"></a>
## 01　安装

准备 **Python 3.10 或更高版本**。[下载源码](https://github.com/Hao-Zou-lab/Path2Cell/archive/refs/heads/main.zip)并解压，在包含 `pyproject.toml` 的目录打开终端，执行以下命令。后续示例都从这个目录运行。

```bash
python -m pip install .
```

仓库不含研究切片或模型权重。首次训练会自动下载并校验通用的 [ResNet50 图像编码器](https://huggingface.co/timm/resnet50.a1_in1k)，以后可复用本地缓存。两个亚群的分类器由你自己的标注数据训练得到。

<details>
<summary>训练环境无法联网时，如何准备编码器？</summary>

在可联网的电脑上下载[指定版本的模型文件](https://huggingface.co/timm/resnet50.a1_in1k/blob/767268603ca0cb0bfe326fa87277f19c419566ef/model.safetensors)，重命名为 `resnet50_a1_in1k.safetensors`。在训练电脑上新建 `models/`，把文件放进去。使用下文相同的训练命令即可。

</details>

<a name="data"></a>
## 02　准备切片和标注

把[中文模板](examples/labels.csv)或[英文模板](examples/labels.en.csv)复制到项目根目录，命名为 `labels.csv`，保存为 UTF-8 编码。按下列方式放置文件，或把表中的路径改成你的实际位置。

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

**每张切片一行。** 假设研究中已经测得两个亚群的丰度，按预先确定的标准分别划分高低。第一行表示患者 P001 的切片用于训练，POSTN 为高，SPP1 为低。以下六行仅演示格式和分组，不代表推荐样本量。

```csv
slide,patient_id,split,POSTN,SPP1
slides/001.svs,P001,train,高,低
slides/002.svs,P002,train,低,高
slides/003.svs,P003,train,低,低
slides/004.svs,P004,train,高,高
slides/005.svs,P005,val,高,低
slides/006.svs,P006,val,低,高
```

| 列名 | 填写方法 |
| --- | --- |
| `slide` | 每张切片只填一次。相对路径从 `labels.csv` 所在目录算起 |
| `patient_id` | 使用去标识化的患者编号。同一患者的所有切片放在同一组 |
| `split` | `train` 用于学习，`val` 用于挑选模型。两组中每个亚群都要有高、低两类样本 |
| `POSTN`、`SPP1` | 按各自的真实标注填写 `高` / `低` 或 `High` / `Low`。英文不区分大小写 |

> **分组前请确认**　高低的判定标准由研究设计决定。只有切片、缺少对应标注时，无法训练这两个分类器。若要评估泛化能力，请另留一批独立患者的切片，不参与训练和模型选择。

<a name="train"></a>
## 03　训练两个模型

```python
import Path2Cell as p2c

predictor = p2c.train("labels.csv", model_dir="models", progress=print)
```

程序先识别组织区域，默认在原始分辨率下按 256 像素步长切取 256 × 256 像素的图块。每个图块缩放到 224 × 224 像素后，由固定的 ResNet50 编码器提取 1,024 维特征。

两个 CLAM 分类器分别学习怎样汇总这些图块特征来判断整张切片。默认训练 200 轮，各自保留验证集 ROC AUC 最高的一轮。这个指标衡量模型区分高低两组的能力，两个模型选中的轮次可以不同。

| `models/` 中的文件 | 用途 |
| --- | --- |
| `config.yaml` | 记录亚群名称和本次训练使用的完整参数 |
| `postn.pt`、`spp1.pt` | 两个训练好的分类器 |
| `resnet50_a1_in1k.safetensors` | 两个分类器共用的图像编码器 |
| `history.csv` | 每个亚群每轮的训练损失 `train_loss` 和验证指标 `val_auc` |
| `cache/` | 训练切片的特征缓存，预测新切片时无需携带 |

**换电脑预测**时，默认配置下只需将配置文件、两个分类器和编码器放在同一个目录。**再次训练**时请指定新的 `model_dir`，程序会保留已有模型并拒绝覆盖。

<a name="predict"></a>
## 04　预测新切片

### 单张切片

在新的 Python 会话中指定已训练的模型目录，程序会读取其中的 `config.yaml`。每张切片建议使用独立的结果目录。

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

`result.scores` 是一行整片结果，`result.patch_scores` 是每个图块的坐标和注意力。训练刚结束时，也可以直接用上一步返回的 `predictor.predict("new_slides/007.svs", out_dir="results/007")`。

### 批量预测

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

可传入目录或切片路径列表。目录模式只扫描当前层的 `.svs`、`.tif`、`.tiff`、`.ndpi` 和 `.mrxs` 文件，实际文件需能被 OpenSlide 读取。请确保同批次文件去掉扩展名后的名称互不重复。

在 `results/batch/` 中，`batch_summary.csv` 汇总成功的切片，`failed_slides.csv` 记录失败路径和原因，`batch_summary.json` 记录总数、成功数和失败详情。每张成功的切片都有独立子目录，例如 `results/batch/007/`。

<details>
<summary>复用模型或关闭绘图</summary>

复用同一个预测器可以避免反复加载模型。下例关闭两类图片，仍会计算重合度并保存表格和缓存。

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
<summary>使用命令行运行示例脚本</summary>

如果选择用脚本完成同一流程，请为训练指定全新的模型目录。已有训练结果时，直接执行后两条命令。

```bash
python examples/train.py labels.csv --model-dir models
python examples/predict_single.py new_slides/007.svs --model-dir models --out results/007
python examples/predict_batch.py new_slides/ --model-dir models --out results/batch
```

</details>

<a name="results"></a>
## 05　解读预测结果

先打开 `results/007/slide_level_scores.csv` 看整片预测，再用热图和坐标表查看模型关注的位置。下面的数字均为教学示例。

### 模型判断两个亚群为高的概率分别是多少？

假设 `POSTN_p_positive` 为 **0.81**，`SPP1_p_positive` 为 **0.64**。模型分别给出 81% 和 64% 的高组概率。这里的 81% 不能解读为 POSTN 亚群占全部细胞的 81%。

**联合评分** `Coordination` 取两个高组概率的几何平均，本例为 **√(0.81 × 0.64) = 0.72**。它概括两项预测的整体水平，不能直接当作两个亚群同时为高的概率。

### 两个模型关注的位置有多大重合？

在同一张切片上，分别计算每个模型的图块注意力第 75 百分位数。默认只选取**严格高于**各自阈值的图块。若有并列分数，入选图块可能少于四分之一。

<img src="docs/assets/overlap.svg" width="100%" alt="16 个图块中，POSTN 和 SPP1 各选中 4 个，重合 2 个，合计覆盖 6 个，重合度为 0.333">

图中每格代表同一位置的图块。珊瑚红和蓝色分别代表两个模型选中的区域，紫色带白点的两格是共同选中的位置。两个模型各选 4 格，去掉重复后共有 4 + 4 − 2 = 6 格。

**空间重合度** `colocation` 按交集数除以并集数计算，本例为 **2 ÷ 6 ≈ 0.333**。若两个模型都没有选中图块，并集为空，结果为 `NaN`，在 CSV 中留空。

> 即使两个模型都预测为低，也可能关注相同区域。注意力反映模型对图块的相对关注程度。单凭热图或重合度，无法确认两类细胞在组织中的真实共定位关系。

<details>
<summary>查看整片表和图块表的字段说明</summary>

| `slide_level_scores.csv` | 含义 |
| --- | --- |
| `slide_id`、`n_patches` | 切片文件名去掉扩展名后的编号、参与分析的图块数 |
| `POSTN_label`、`SPP1_label` | 每个亚群各自的预测结果，默认为 `High` 或 `Low` |
| `POSTN_p_positive`、`SPP1_p_positive` | 各自属于高组的预测概率 |
| `POSTN_high_count`、`SPP1_high_count` | 各自选中的高注意力图块数 |
| `Coordination` | 两个高组概率的几何平均 |
| `colocation_count`、`colocation_union_count` | 两者都选中的图块数、至少一方选中的图块数 |
| `colocation` | 高注意力图块集合的交并比（Jaccard 指数） |

`patch_scores_coords.csv` 每行对应一个图块。`x`、`y` 是图块左上角在原始分辨率下的像素坐标。`POSTN_score` 和 `SPP1_score` 是原始注意力分数，允许为负值，不能当作概率。`POSTN_high`、`SPP1_high` 标记各自是否选中，`colocation_high` 标记是否同时选中。

</details>

<details>
<summary>查找热图、重合图和坐标文件</summary>

| 文件 | 用途 |
| --- | --- |
| `007_blockmap_POSTN.png`、`007_blockmap_SPP1.png` | 用各自在本张切片内的注意力排名着色，适合查看相对关注区域 |
| `007_colocation_overlay.png` | 将关注区域叠加到切片缩略图上 |
| `007_colocation_pure.png` | 仅显示区域分类。红色为仅 POSTN 选中，蓝色为仅 SPP1 选中，紫色为共同选中，灰色为均未选中，白色为未采样区域 |
| `postn_coords.csv`、`spp1_coords.csv`、`colocation_coords.csv` | 分别提取两个模型选中和共同选中的图块坐标 |
| `metadata/007_run.json` | 记录配置、切片路径、模型校验值、图片清单及绘图错误。分享前请检查本地路径信息 |

</details>

<details>
<summary>用其他阈值复算重合度，或调整热图配色</summary>

沿用单张预测得到的 `result`。下面按第 90 百分位重新计算重合度，无需再次预测，也不会修改原表。重绘图片需要原切片，并会覆盖原目录中的同名图片。重绘重合图仍使用原预测的阈值。

```python
overlap = p2c.build_colocation_table(result.patch_scores, quantile=0.90)
print(overlap[["slide_id", "intersection_count", "union_count", "colocation"]])

result.plot_heatmap(tag="POSTN", cmap="viridis", alpha=0.5)
result.plot_colocation()
```

</details>

<a name="targets"></a>
## 06　更换为自己的两个亚群

以 **CAF 和 TAM** 为例。使用同一套训练和预测接口，需要更新的是标注数据和目标配置。

1. 准备这两个亚群各自的高低标注，将新表保存为 `caf_tam.csv`。表头为 `slide,patient_id,split,CAF,TAM`。只改原表列名无法训练出有意义的新模型。
2. 在[配置文件](examples/custom_targets.yaml)中写入两个名称。每个 `name` 必须和标注表中的列名完全一致。
3. 指定新目录训练。预测时只需指向该目录，程序自动读取新的亚群名称。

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

输出列名和热图文件名会跟随亚群名称变化。若标注表的列名较长，可为每个目标额外指定简短、互不重复的 `tag` 作为输出标识。`name` 仍用于读取标注。

<a name="settings"></a>
## 07　参数与常见问题

[完整默认配置](src/Path2Cell/configs/default.yaml)包含切图、组织分割、训练、评分和绘图参数。自定义文件需要保留两个 `targets`，其他部分只写要改的值。例如，将以下内容保存为 `experiment.yaml`，训练时传入 `config_path="experiment.yaml"`。

```yaml
targets:
  - name: POSTN
  - name: SPP1
patching:
  batch_size: 16
training:
  epochs: 50
```

| 遇到的情况 | 建议检查 |
| --- | --- |
| 显存不足 | 提取特征时可把 `patching.batch_size` 从默认 64 调低到 16。程序优先使用可用的 CUDA 显卡，也可以在训练或预测时传入 `device="cpu"` |
| 找不到有效组织图块 | 核对组织染色、扫描分辨率和切片尺寸。很小的组织可能被默认面积阈值过滤，可检查 `segmentation.a_t` 并在核对组织区域后调整 |
| 训练集或验证集缺少类别 | 分别检查两个亚群在 `train` 和 `val` 中的高低样本数，按患者重新分组 |
| 预测时找不到模型 | 确认 `model_dir` 指向训练完成的目录，且包含配置、编码器和两个分类器 |
| 有表格但缺图片 | 查看 `metadata/007_run.json` 中的 `plot_errors` 和绘图开关。成功生成的评分仍会保留 |

不同扫描仪下，相同像素大小可能覆盖不同的实际组织面积。训练和预测前请核对每像素微米数和取样尺度。

## 引用与许可

Path2Cell 使用 [Mahmood Lab 的 CLAM](https://github.com/mahmoodlab/CLAM) 模型和切片处理方法。相关研究请引用原始论文。

> Lu, M. Y. et al. [Data-efficient and weakly supervised computational pathology on whole-slide images](https://doi.org/10.1038/s41551-020-00682-w). *Nature Biomedical Engineering* **5**, 555–570 (2021).

原创部分沿用 [MIT 许可](LICENSE)。分发包含 CLAM 衍生代码的组合程序时须遵守 [GPLv3](LICENSE-CLAM.md) 的要求。组件来源、修改记录和上游使用声明见[第三方说明](LICENSE-THIRD-PARTY)。

---

<p align="center">
  <a href="#top"><img src="docs/assets/path2cell-logo.png" width="60" alt="Path2Cell"></a><br>
  <a href="#top">回到顶部</a> · <a href="README.en.md">English</a> · <a href="https://github.com/Hao-Zou-lab/Path2Cell/issues">反馈问题</a>
</p>
