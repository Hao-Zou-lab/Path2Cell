# Path2Cell

Path2Cell 用带标注的病理全切片训练两个亚群模型，再用它们预测新切片。每张切片只提取一次图像特征，两个模型分别判断各自亚群的水平，并输出各自关注的组织区域。

以下用 POSTN 和 SPP1 演示。换亚群时，准备相应的标注并重新训练，预测接口保持一致。

## 1. 安装

使用 Python 3.10 或更高版本。下载并解压本仓库的源代码，进入包含 `pyproject.toml` 的目录，运行一次安装命令。

```bash
python -m pip install .
```

安装包只包含代码和默认配置。首次训练时，程序会自动下载[通用 ResNet50 图像编码器](https://huggingface.co/timm/resnet50.a1_in1k)并校验文件。它负责从图块中提取特征。两个亚群的分类模型由下面的训练步骤生成。

## 2. 准备切片和标注

复制 [标注表示例](examples/labels.csv) 为 `labels.csv`，换成自己的切片路径、患者编号和真实标注。每张切片一行。以下数据只用于说明格式。

```csv
slide,patient_id,split,POSTN,SPP1
slides/001.svs,P001,train,高,低
slides/002.svs,P002,train,低,高
slides/003.svs,P003,train,低,低
slides/004.svs,P004,train,高,高
slides/005.svs,P005,val,高,低
slides/006.svs,P006,val,低,高
```

第一行样本表示患者 P001 的切片用于训练，已有标注显示 POSTN 水平高、SPP1 水平低。两个亚群可以同时高，也可以同时低。

- `slide` 是切片路径，相对路径从标注表所在文件夹算起。
- `patient_id` 是患者编号。请把同一患者的所有切片放在同一组。
- `split` 指定用途。`train` 用于学习，`val` 用于挑选表现较好的模型。每个亚群在这两组中都要有高、低两类样本。最终评估请另留独立数据。
- 最后两列分别填“高”或“低”。例如，研究中已测得两种亚群的丰度，就按各自预先确定的分组标准填写。程序不替研究者设定丰度阈值。只有切片、缺少两个亚群各自的标注时，无法训练这两个模型。

## 3. 训练

```python
import Path2Cell as p2c

p2c.train("labels.csv", model_dir="models", progress=print)
```

程序固定图像编码器，分别训练两个 CLAM 分类器。每个分类器都保留验证集上区分高低两组能力最好的轮次。训练完成后，`models/` 中会有两个模型文件 `postn.pt` 和 `spp1.pt`、训练配置 `config.yaml` 和每轮记录 `history.csv`。再次训练请使用新目录，避免覆盖已有结果。

## 4. 预测新切片

以后打开 Python，直接指定训练好的模型目录即可。预测新切片时无需再提供标注。

```python
import Path2Cell as p2c

result = p2c.predict("new.svs", model_dir="models", out_dir="results/new")
print(result.scores)

batch = p2c.predict_batch("new_slides/", model_dir="models", out_dir="results/batch")
print(batch["summary"])
```

单张切片的结果在 `slide_level_scores.csv`，批量汇总在 `batch_summary.csv`。批量运行时每张切片有独立目录，失败记录在 `failed_slides.csv`。

| 输出 | 含义 |
| --- | --- |
| `POSTN_label`、`SPP1_label` | 两个模型分别判断为高（High）或低（Low） |
| `POSTN_p_positive`、`SPP1_p_positive` | 模型判断该亚群属于高组的概率。例如 0.8 表示模型给高组的概率为 80%，不能解读为该亚群占细胞总数的 80% |
| `Coordination` | 两个高组概率的几何平均，用于联合评分 |
| `colocation` | 两个模型高注意力图块的交集数除以并集数。并集为空时留空 |

`patch_scores_coords.csv` 记录每个图块的位置和原始注意力。默认在每张切片内分别选出注意力严格高于第 75 百分位的图块。即使两个模型都判断为低，关注区域也可能重叠。热图和重合度描述模型关注的位置，不能单独证明两种细胞在组织中共定位。

## 换成自己的两个亚群

例如要研究 CAF 和 TAM，需要重新准备这两个亚群的高低标注。将新表保存为 `caf_tam.csv`，表头写成 `slide,patient_id,split,CAF,TAM`。在 [配置文件](examples/custom_targets.yaml) 中写入与这两列一致的名称。

```yaml
targets:
  - name: CAF
  - name: TAM
```

```python
import Path2Cell as p2c

p2c.train("caf_tam.csv", config_path="examples/custom_targets.yaml", model_dir="models_caf_tam")
result = p2c.predict("new.svs", model_dir="models_caf_tam", out_dir="results/caf_tam")
print(result.scores)
```

模型目录会保存这次训练的亚群名称和参数，预测结果自动使用 `CAF` 和 `TAM` 列名。单改旧标注表的表头无法获得新亚群的模型。

默认在原始分辨率切取 256 × 256 像素的图块。训练和预测前，请核对扫描分辨率和取样尺度是否一致。图块大小、组织分割、训练轮数与重合度阈值等可在[完整配置](src/Path2Cell/configs/default.yaml)中查看，自定义配置只需写要改的部分。

## 引用与许可

Path2Cell 使用了 [Mahmood Lab 的 CLAM](https://github.com/mahmoodlab/CLAM) 模型和切片处理方法。使用这些方法发表研究时，请参考 [Lu 等人的原始论文](https://doi.org/10.1038/s41551-020-00682-w)。

本仓库的原创部分沿用 [MIT 许可](LICENSE)。分发包含 CLAM 衍生代码的组合程序时须遵守 [GPLv3](LICENSE-CLAM.md) 的要求。组件来源、修改记录和上游使用声明见[第三方说明](LICENSE-THIRD-PARTY)。
