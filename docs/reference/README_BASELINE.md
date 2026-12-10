> 历史实验说明：具体数量、五物种限制和旧命令仅对应原始实验；新入口见根目录 README。

# 单株 U-Net 基线

新增模块独立于旧的 dataset.py、metadata.py 和 main.py；原文件及旧裁剪结果保留。

## 模块与流程

1. `mfwd/mask/clean_crop.py`：按 panoptic 实例检查邻株，保持所有目标像素，收缩矩形边界。无邻株保持原 bbox；最小目标包围矩形内仍有邻株时无法处理。原 bbox 已截断目标也不接受。
2. `scripts/prepare_baseline.py`：核对已验证清单，生成单株 RGB/0-1 mask，逐像素复核保存结果。筛选 CSV 观测跨度 >20 天且各时间三分段至少 3 条合格记录的植株。
3. 同物种至少 3 株时固定随机种子 67，分配一株验证、一株测试、其余训练；不足 3 株的物种仅参与训练。这是探索性同托盘留出植株协议，不是随机图片划分。
4. 大小分组按同物种训练样本的原图实例面积极值等宽三分；验证/测试阈值固定，超出范围归入 Small/Large。时间与大小标签独立，模型不预测这些标签。
5. `mfwd/mask/baseline_dataset.py`：缓存等比例缩放补边后的 RGB/标签，有效区域 mask 排除补边。训练只用水平和垂直翻转。
6. `mfwd/mask/unet.py`：从头训练的紧凑 U-Net，四次下采样，基础宽度 16，GroupNorm，双线性上采样。它是 U-Net 拓扑变体，不冒充原论文全部配置。
7. `mfwd/mask/engine.py`：有效像素 BCE + soft Dice；还原到原始 crop 分辨率计算前景 IoU/Dice。报告逐图、逐株等权和总体像素指标。
8. `scripts/train_baseline.py`：GPU 训练、验证选模、早停、恢复训练、最终独立测试。测试集只在选模后评估。
9. `scripts/report_baseline.py`：报告、学习曲线、固定时间中位样本预测展示。

## 在项目根目录运行

```powershell
& .\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
& .\.venv\Scripts\python.exe -B scripts/prepare_baseline.py --source outputs/bbox_time_area_v1 --output outputs/clean_baseline_v1
& .\.venv\Scripts\python.exe -B scripts/verify_clean_baseline.py --data outputs/clean_baseline_v1
& .\.venv\Scripts\python.exe -B scripts/train_baseline.py --data outputs/clean_baseline_v1 --output outputs/unet_smoke_v1 --epochs 1 --smoke
& .\.venv\Scripts\python.exe -B scripts/train_baseline.py --data outputs/clean_baseline_v1 --output outputs/unet_baseline_v1
& .\.venv\Scripts\python.exe -B scripts/report_baseline.py --data outputs/clean_baseline_v1 --run outputs/unet_baseline_v1
```

已存在的输出不可直接覆盖，重跑请更换目录名。训练中断后可用原参数添加 `--resume`；从 last.pt 恢复优化器、AMP 和随机数状态。一次训练默认最多 40 轮，验证 track-macro Dice 连续 8 轮无改善停止。短试跑不评估测试集。

## 必须保留的解释限制

同一植株不会跨集合，但同托盘背景和源图可能共享；每个物种只有一个本地托盘，无法同时保证同物种测试和独立托盘测试。本轮结果限于同托盘内新植株。筛选后数据量、排除分布和共享源图数量写入输出清单。

时间标签是已记录区间的相对位置，不是萌发年龄、成熟程度或 BBCH。记录时间跨度长不等于覆盖完整生命周期；时间缺口沿用 track_selection.csv 的原 CSV max_gap_days，不能视为连续观测。每段至少 3 次记录是工程最低门槛，不是统计充分性的保证。

独立 bbox 缩放会削弱原始像素尺度差异；本轮结果也不能回答保持绝对尺度时的性能。无修图、无合成背景、无补画遮挡叶片。20 天与面积阈值都是本研究操作定义，未宣称为学术标准。
