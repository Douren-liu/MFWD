> 历史实验说明：具体数量、五物种限制和旧命令仅对应原始实验；新入口见根目录 README。

# MFWD 数据裁剪与时间—面积分析

本阶段只做数据读取、原始 bbox 裁剪、输出核验和绘图。**不训练网络、不划分训练/验证/测试、不生成 Early/Middle/Late。**现有 `config.py`、`dataset.py`、`metadata.py`、`transforms.py` 和个人检查脚本保留不动。

## 文件职责

| 文件 | 职责 |
|---|---|
| `mfwd/data/annotations.py` | CSV 字段、文件名时间、图片关联、完整 CSV 的 track/托盘时间索引 |
| `mfwd/mask/instance_match.py` | 逐帧将 bbox 与 panoptic 实例关联；保留歧义状态 |
| `mfwd/rgb/crop.py` | 原尺寸 bbox 同步裁剪；计算框重叠；不剔除重叠框 |
| `mfwd/data/prepare.py` | 组织读取、保存 crop、建立测量清单与轨迹统计 |
| `scripts/prepare_bbox_data.py` | 数据准备命令入口 |
| `scripts/verify_bbox_data.py` | 从原始图像重新读取，逐像素核验保存的 crop 与面积 |
| `scripts/plot_time_area.py` | 从已核验的测量清单作图；不从 resize 后图像推算面积 |
| `tests/test_bbox_pipeline.py` | 合成数据的几何、匹配、裁剪、时间原点与输出损坏检测测试 |

正式模块不会导入测试脚本。上述模块不需要 PyTorch，也不占 GPU。绘图依赖 Matplotlib。

## 已确定的处理规则

1. 原数据只读。输出写入项目 `outputs` 下的新目录；拒绝覆盖已有输出目录。
2. bbox 使用 `[xmin, xmax)`、`[ymin, ymax)`，与 `<MFWD_ROOT>/prepare_data.py` 的 NumPy 切片一致。无效/越界框记录为异常，不静默裁掉越界部分。
3. bbox 相交不构成删除理由。每条有效记录保存一个原尺寸 RGB PNG 和一个全植物前景的二值 PNG。
4. RGB 从 JPEG 解码后无损保存为 PNG；不 resize、不补边、不标准化。mask 保存真实类别值 0/1，普通图片查看器中可能看起来全黑；展示时才乘 255。
5. semantic crop 保留窗口内**所有**植物，包括邻株。目标实例的二值 crop 另存到 `target_diagnostic`，仅作身份和面积核验，不默认作训练标签。
6. 单株面积取原始 panoptic 中该实例的**完整可见投影像素数**，不是 bbox 面积，也不是 bbox 内的目标面积，更不是总 semantic 前景。
7. 轨迹时间原点取当前完整 CSV 中该托盘/track 的首次观测；测量点仅来自本地有 mask 的图。不是播种时间，不假定记录结束就是人为移除。
8. 不做生长阶段判定；不归一化到每株最大面积或末次时间；不外推缺失点。

## 名称关联与匹配可靠性

优先按目录+原始文件名精确关联。失败时按托盘和时间查找唯一候选，仅当候选文件名前缀属于**作者已有品种归并规则**且目录一致，才接受 `documented_variety_alias`。

本地作者代码 `<MFWD_ROOT>/prepare_data.py` 的 `merge_varieties()` 明确包含 `ZEAKJ/ZEALP → ZEAMX` 及若干高粱代码归并。因此以前 36 张玉米图片的前缀问题有代码依据，不再只靠猜测；`label_id_raw` 和 `csv_filename` 均原样保存。其他未经证实的候选不会自动接受。参见原仓库：https://github.com/grimmlab/MFWD/blob/main/prepare_data.py 。

每个 bbox 选择框内像素最多的非零实例，默认要求：

- `purity >= 0.8`：该候选占 bbox 内所有植物像素的比例。
- `coverage >= 0.9`：候选实例的完整像素有多少位于 bbox 内。
- 无并列第一、无多个 bbox 争用同一实例、无同帧重复 track。

阈值是**保守的工程匹配规则，不是人工确认的身份真值**。拒绝的匹配写入清单并不进入单株曲线；只要 bbox 有效，其 RGB/semantic crop 仍保留。需要在论文方法中披露筛选条件、通过率和缺失分布，不能隐藏失败记录。后续可用新的输出目录修改阈值做敏感性检查，不能依据期望曲线随意挑阈值。

## 运行方法

在 PyCharm 的 Terminal 中切换到项目根目录（包含 `config.py` 的目录）：

```powershell
cd "path/to/mfwd-weed-recognition"
```

1. 合成测试，无需真实数据或 GPU：

```powershell
& .\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

2. 准备新的输出目录。第一次结果已经保存在 `outputs/bbox_time_area_v1`，重跑请换名：

```powershell
& .\.venv\Scripts\python.exe -B scripts/prepare_bbox_data.py --output outputs/bbox_time_area_v2
```

数据默认取 `config.MFWD_ROOT / 'data'`。可用 `--data-root '<MFWD_ROOT>\data'` 指定；可用 `--min-purity`、`--min-coverage` 配置匹配阈值。

3. 核验保存的图像和记录：

```powershell
& .\.venv\Scripts\python.exe -B scripts/verify_bbox_data.py --input outputs/bbox_time_area_v2
```

4. 绘制图表（只有核验通过后才能运行）：

```powershell
& .\.venv\Scripts\python.exe -B scripts/plot_time_area.py --input outputs/bbox_time_area_v2 --gap-days 3
```

依赖只有 NumPy、Pillow、Matplotlib，当前项目环境已经具备；无需重装 torch 或 CUDA。

## 输出说明

```text
outputs/bbox_time_area_v1/
├─ rgb/                       原尺寸 bbox RGB PNG
├─ semantic/                  同区域全植物 0/1 标签
├─ target_diagnostic/         已通过实例匹配的目标 0/1 标签，供核验
├─ observations.csv          每个 bbox 的来源、时间、身份、面积、质量状态
├─ images.csv                每张图的关联、实例数、框重叠、读取检查
├─ tracks.csv                所选托盘完整 CSV 的轨迹跨度、缺口、局部测量覆盖
├─ csv_frame_counts.csv      所选托盘每个 CSV 时间点的标注植物数
├─ issues.csv                未通过匹配及其他异常，绝不静默丢弃
├─ csv_parse_errors.csv      全 CSV 的解析异常（即使不在分割子集中也报告）
├─ summary.json              运行参数、统计、CSV 哈希与处理定义
├─ verification.json         保存结果与原始文件的独立核验
├─ track_area_statistics.csv 每株面积范围、观测跨度、描述性 Spearman 相关
└─ figures/
   ├─ time_area_tray_time.*  托盘共同时间轴，14 个分面，PNG/PDF/SVG
   ├─ time_area_track_time.* 单株首次观测时间轴，14 个分面，PNG/PDF/SVG
   ├─ tray_*.png/pdf         各托盘的单株曲线与 CSV 标注植物数量
   ├─ crop_examples.png      每托盘一个固定规则选取的输出预览
   └─ plot_metadata.json     绘图参数、版本和输入清单哈希
```

## 图表解释边界

- 横轴是距首次 **CSV 记录**的天数，不是生物学年龄；纵轴是原图可见投影像素数，不是实际叶面积或生物量。
- 每个点是一条通过工程匹配规则的实际观测。折线只辅助阅读，不平滑、不补齐；相邻点间隔超过 `--gap-days` 时断线。
- 同一托盘同色代表同一 track；不同分面的颜色编号可重复。分面采用各自坐标范围，不凭视觉高度跨物种比较。
- 曲线终止表示后续无可用测量，不能直接标注为“掐除”；图像中缺失与 CSV 中轨迹终止要分开看。
- Spearman 仅描述同株时间与面积的秩关联，不报告把连续帧当独立重复的 p 值；高相关也不能证明三个生理阶段或训练模型效果。
- 图表是数据分析初稿；正式论文需结合异常审核、采集尺度与观察期定义解释，不自动生成阶段阈值。
