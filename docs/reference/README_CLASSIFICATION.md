> 历史实验说明：具体数量、五物种限制和旧命令仅对应原始实验；新入口见根目录 README。

# 本地五物种分类基线

## 新增25托盘数据（2026-10-14）

新增数据沿用 `<MFWD_ROOT>\data`，原 `config.py` 和旧实验路径不变。`outputs/classification_v1/protocol.json` 与 `candidate_manifest.csv` 是先前冻结的候选计划，保留原内容。实际下载情况查看同目录的 `download_receipt.json`；最终准备和验证结果查看 `prepared/REPORT.md`、`prepared/audit.json`、`prepared/verification.json`，仅在相应检查通过后才能视为就绪。

- 原始归档与解压图：`<MFWD_ROOT>\data\jpegs\<物种>\<托盘>.zip` 和同名托盘文件夹，延续现有解压层级。
- 新增分类裁剪：`<MFWD_ROOT>\data\classification_v1\crops\<物种>\<托盘>\<样本ID>.png`，保留原生bbox尺寸，不重复JPEG压缩。
- 新清单、协议和报告：`outputs/classification_v1/prepared`。后续训练需显式使用 `--data .\outputs\classification_v1\prepared`，默认的旧分类实验不会被覆盖。
- 每个物种5个托盘：3个训练、1个验证、1个测试。同托盘所有植株/时期一起分配，禁止按裁剪图随机重新划分。
- bbox重叠保留并标记；这些新托盘没有随附的真实分割mask，因此不把它们当作原有的干净mask裁剪，也不声称邻株已去除。
- 冻结时期取完整CSV观察跨度三等分；质量检查后不重新移动时期边界。
- 分类的224等比例缩放补边、ImageNet归一化和训练时翻转仍在 `SpeciesDataset` 读取时执行。
- 新协议默认 `validation_only=true`，训练阶段不评价测试集。数据技术质检会检查测试文件的完整性，但不生成模型预测。

准备步骤（项目根目录PowerShell；重复执行会核验已有文件，不覆盖不同内容）：

```powershell
& ".\.venv\Scripts\python.exe" -X utf8 -B -u .\scripts\download_classification_data.py
& ".\.venv\Scripts\python.exe" -X utf8 -B -u .\scripts\build_classification_crops.py
& ".\.venv\Scripts\python.exe" -X utf8 -B -u .\scripts\verify_classification_preparation.py
```

新增RGB没有新增真实mask，因此全目录RGB与mask总数将不再相等，这是分类扩充的预期结果。现有分割实验继续使用自己的冻结清单；不要将所有新RGB直接加入原始分割配对测试或分割训练。

## 原有同托盘探索性实验

这是既有单株裁剪上的物种识别实验，和植物/背景二值分割分别训练。新25托盘分类候选清单保留在 `outputs/classification_v1`；本轮实验写入 `outputs/classification_local_v1`。

类别为 ARTVU、POROL、PULDY、SOLNI、VIOAR。监督标签来自原CSV的植株记录；本轮没有新增人工像素标注。沿用已冻结分割主队列中的五类、植株划分和相对时期：训练8株/291图，验证5株/204图，测试5株/237图。

## 工程文件

- `scripts/prepare_local_classification.py`：核对现有RGB/mask、标签、植株隔离、完全重复裁剪，冻结本轮清单和协议。
- `mfwd/classification/dataset.py`：RGB等比例缩放补边到224，ImageNet归一化；仅训练启用水平/垂直翻转，不向网络传入mask。
- `scripts/train_classification.py`：官方ImageNet ResNet18、随机五类输出层，分类层训练5轮，再最多微调20轮，验证按植株加权宏F1选模。
- `mfwd/classification/metrics.py`：固定五类指标、混淆矩阵、按植株等权指标与分时期汇总。
- `scripts/report_classification.py`：核对完整测试预测，重算指标，生成报告、图件和逐图预测CSV。
- `scripts/predict_species.py`：对一个定位后的单株裁剪预测物种。也支持原图加 `--bbox xmin ymin xmax ymax`，不自动检测植物。

## 固定训练设置

输入224，batch8，seed67，AdamW，分类层lr0.001、微调lr0.0001，weight decay0.0001，类别权重只来自训练集。BatchNorm统计量固定，微调阶段权重可更新。CPU2线程、每个训练/评价批次暂停0.2秒，CUDA AMP。最多25轮；微调阶段验证指标连续6轮无改善时停止，最佳模型可能来自分类层阶段。

## 查看结果

正式运行的 `resnet18_All` 目录包含 `best.pt`、`last.pt`、`config.json`、`history.json`、`status.json`。完成后产生 `results.json`、完整测试预测、`REPORT.md`、混淆矩阵、分时期分数和正确/错误样例。`training.log` 位于实验根目录。

在项目代码目录的PowerShell运行单株推理示例，将路径替换为你要识别的裁剪图：

```powershell
& ".\.venv\Scripts\python.exe" -X utf8 -B .\scripts\predict_species.py --image "E:\你的单株裁剪图.png"
```

默认CPU只预测一张图。输出预测物种、五类概率及使用的模型轮次；概率未经校准，不等同于正确率，不提供未知类别拒识。

生成报告：

```powershell
& ".\.venv\Scripts\python.exe" -X utf8 -B .\scripts\report_classification.py
```

运行训练只用于新实验目录；当前脚本拒绝覆盖既有运行，防止误覆盖结果。不应依据本轮测试分数反复调参再把同一测试集当成未见评价。

## 数据与验证集诊断

`scripts/diagnose_classification.py` 核验冻结清单、训练/验证 RGB 的哈希与尺寸，以及已保存的验证预测，生成原始尺寸覆盖、分物种/时期表现与置信度诊断。本步骤不训练、不重新推理；测试集仅统计清单元数据，不读取测试预测。结果输出到 `outputs/classification_diagnosis_v1/REPORT.md`，并附 CSV 明细和四组 PNG/PDF 图件。

```powershell
& ".\.venv\Scripts\python.exe" -X utf8 -B .\scripts\diagnose_classification.py
```

尺寸分组是描述性统计，不是剔除样本的阈值。验证集曾用于选择模型且每类仅一株，因此本次诊断不能作为独立泛化或因果证据。

## 分割辅助分类对照

实验目录为 `outputs/classification_segmented_v1`。`scripts/prepare_segmented_classification.py` 使用 `outputs/unet_baseline_v1` 保存的 U-Net、模型代码及预处理代码，对291张训练图片、204张验证图片生成预测掩膜，将原始RGB背景置黑。尺寸、裁剪范围及前景颜色保持不变，不读取真实mask；测试图片不处理。

已核对 U-Net 训练植株与分类验证/测试植株无交集。U-Net本身使用912张/17株的额外分割监督，且训练输入的掩膜来自见过这些植株的分割模型；应将此实验表述为“分割辅助流程对照”，而非等监督量的纯预处理对照。

训练保留RGB分类基线的seed、样本顺序、初始化、增强、优化器和早停设置。新增 `--validation-only` 选项；分割辅助目录的协议还强制开启此选项，避免误评价未处理的测试图片。

```powershell
# 仅对尚不存在的实验目录执行准备和训练；已完成的目录不会覆盖。
& ".\.venv\Scripts\python.exe" -X utf8 -B .\scripts\prepare_segmented_classification.py
& ".\.venv\Scripts\python.exe" -X utf8 -B .\scripts\train_classification.py --data .\outputs\classification_segmented_v1 --validation-only
& ".\.venv\Scripts\python.exe" -X utf8 -B .\scripts\report_segmented_classification.py
```

结果报告在 `outputs/classification_segmented_v1/comparison/REPORT.md`，含验证集时期、物种和逐图配对比较；未进行新的测试评价。验证集同时用于两个阶段的模型选择，本轮属于方案开发结果。

## 解释范围

每类只有一个托盘、训练8株、测试5株。物种与托盘背景混杂；同株不跨集合，但原图与背景可能跨集合共享。该结果属于同托盘条件下的探索性分类，不能认证田间或未见托盘泛化。时期是完整观察跨度三等分，不是BBCH。识别对象是由真实标注辅助定位后的干净单株；分类尚未与检测/分割联合为完整托盘自动系统。
