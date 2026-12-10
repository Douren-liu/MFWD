"""Generate reproducible baseline figures and a concise Chinese report."""
from pathlib import Path
import argparse
from collections import Counter, defaultdict
import json
import sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mfwd.data.prepare import read_csv, write_csv


def main(data, run):
    data, run = Path(data).resolve(), Path(run).resolve()
    summary = json.loads((data / "summary.json").read_text(encoding="utf-8"))
    verification = json.loads((data / "verification.json").read_text(encoding="utf-8"))
    if verification["failures"] or verification["manifest_sha256"] != summary["manifest_sha256"]:
        raise ValueError("Independent clean-data verification must pass")
    results = json.loads((run / "results.json").read_text(encoding="utf-8"))
    manifest = read_csv(data / "manifest.csv")
    history = read_csv(run / "history.csv")
    metrics = {r["sample_id"]: r for r in read_csv(run / "test_per_image.csv")}
    figures = run / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    epochs = [int(r["epoch"]) for r in history]
    axes[0].plot(epochs, [float(r["train_loss"]) for r in history])
    axes[0].set(xlabel="Epoch", ylabel="BCE + soft Dice loss", title="Training")
    axes[1].plot(epochs, [float(r["val_track_dice"]) for r in history], label="Dice")
    axes[1].plot(epochs, [float(r["val_track_iou"]) for r in history], label="IoU")
    axes[1].axvline(results["best_epoch"], ls="--", color="gray", label="Selected epoch")
    axes[1].set(xlabel="Epoch", ylabel="Track-macro score", ylim=(0, 1), title="Validation (native resolution)")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    for ext in ("png", "pdf"):
        fig.savefig(figures / f"learning_curves.{ext}", dpi=180)
    plt.close(fig)
    # Deterministic time-median example for every test track and period; no
    # selecting visually good predictions or best-scoring examples.
    grouped = defaultdict(list)
    for row in manifest:
        if row["split"] == "test":
            grouped[(row["tray_id"], row["track_id"], row["period"])].append(row)
    examples = []
    period_order = {"Early": 0, "Middle": 1, "Late": 2}
    for key, rows in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1], period_order[item[0][2]])):
        rows.sort(key=lambda r: r["capture_time"])
        examples.append(rows[len(rows)//2])
    for page in range((len(examples)+5)//6):
        subset = examples[page*6:(page+1)*6]
        fig, axes = plt.subplots(len(subset), 3, figsize=(9, 2.5*len(subset)), squeeze=False, constrained_layout=True)
        for i, row in enumerate(subset):
            with Image.open(data / row["clean_rgb"]) as im:
                rgb = np.array(im)
            with Image.open(data / row["clean_mask"]) as im:
                truth = np.array(im)
            with Image.open(run / "test_predictions" / (row["sample_id"]+".png")) as im:
                pred = np.array(im)
            for ax, arr, title in zip(axes[i], (rgb, truth, pred), (f"{row['folder_species']} / {row['track_id']} / {row['period']}", "Ground truth", f"Prediction / Dice {float(metrics[row['sample_id']]['dice']):.3f}")):
                ax.imshow(arr, cmap="gray" if arr.ndim == 2 else None)
                ax.set_title(title, fontsize=9)
                ax.axis("off")
        fig.savefig(figures / f"test_examples_{page+1}.png", dpi=150)
        plt.close(fig)
    cross = defaultdict(list)
    for r in manifest:
        cross[(r["split"], r["folder_species"], r["period"], r["size_group"])].append(r)
    write_csv(run / "period_size_counts.csv", [{"split": k[0], "species": k[1], "period": k[2], "size_group": k[3], "images": len(v), "tracks": len({r['track_id'] for r in v})} for k, v in sorted(cross.items())])
    clean_gaps = read_csv(data / "split_track_audit.csv")
    max_gap = max(float(r["clean_max_gap_days"]) for r in clean_gaps)
    lines = ["# U-Net 单株全时期基线", "", "这是共享托盘条件下、留出独立植株的探索性基线；不是未见托盘或跨时期留出实验。", "", "## 数据与处理", "",
             f"- 合格长期植株：{summary['eligible_tracks']}；各时期至少 {summary['min_observations_per_period']} 次合格观测。",
             f"- 植株划分：{summary['split_tracks']}；图片划分：{summary['split_samples']}。",
             f"- 裁剪处理统计：{summary['crop_counts']}。",
             f"- 独立重新读取原图核验 {verification['verified_samples']} 个基线样本，失败数 {verification['failures']}。清理后最大相邻观测间隔 {max_gap:.2f} 天，未插值补齐。",
             "- 保留完整可见实例，裁掉邻株；无法矩形分离、原 bbox 截断实例或匹配不可靠的样本不进入基线。",
             "- Early/Middle/Late 是每株 CSV 观测时间的三等分，不是 BBCH 发育阶段。超过 20 天是本研究筛选阈值。",
             "- 大小阈值仅从同物种训练样本的面积极值确定；测试超出范围时归入两端组。",
             f"- 测试物种：{', '.join(summary['test_species'])}。图片不足以替代独立植株重复。", "", "## 训练", "",
             "- 320×320 等比例缩放补边，RGB /255，补边不计损失；水平和垂直随机翻转。",
             "- 紧凑 U-Net，起始宽度 16，GroupNorm，无预训练；AdamW，学习率 0.001，batch=4，AMP。",
             "- BCE + soft Dice，最多 40 轮，验证 track-macro Dice 连续 8 轮无改善则停止。",
             f"- 实际完成 {results['epochs_completed']} 轮，最佳模型第 {results['best_epoch']} 轮。",
             f"- 累计 epoch 时间 {results['training_epoch_seconds_total']/60:.1f} 分钟；PyTorch 峰值张量显存 {results['peak_allocated_mb']:.0f} MiB（不含全部驱动和其他程序开销）。", "", "## 测试结果", "",
             "预测先去除补边并恢复原始 crop 尺寸，再以 0.5 阈值计算前景指标；每株先平均，再对植株等权平均。", "",
             "| 时期 | 图片 | 植株 | Track-macro IoU | Track-macro Dice |", "|---|---:|---:|---:|---:|"]
    for period, stats in [("Overall", results["test"]), *results["test_by_period"].items()]:
        lines.append(f"| {period} | {stats['images']} | {stats['tracks']} | {stats['track_macro_iou']:.4f} | {stats['track_macro_dice']:.4f} |")
    lines += ["", "## 解释边界", "",
              "- 训练与测试 track 无交叉，但部分来自同一托盘、同一原图。共享背景可能使指标偏乐观。",
              f"- 共享原图计数：{summary['shared_sources']}。",
              "- 每个物种仅一个本地托盘，托盘与物种混杂；不能据此声称对未见托盘或未见物种泛化。",
              "- 原图叶片可见面积变化与裁剪后的输入尺寸不同；逐框缩放会削弱绝对大小差异。",
              "- 长跨度和可完整裁剪筛选可能偏向特定植株与时期，排除记录保留在 crop_audit.csv / track_selection.csv。",
              "- 单个随机种子、少量测试植株，仅为基线；时期差异不是时间的因果效应，也未给出跨种子不确定性。",
              "- 原始 panoptic 身份通过工程规则关联，像素核验不能代替生物身份真值。",
              "- 下一步应查看失败实例、审查筛选分布，再设计固定划分下的跨时期训练；不要根据测试集调参。", "",
              "## 文件", "", "- best.pt：验证集选择的模型；last.pt：可恢复训练状态。", "- history.csv：每轮训练和验证。", "- test_per_image.csv / test_per_track_period.csv：逐图及逐株分时期指标。", "- test_predictions/：测试预测 mask（显示用 0/255）。", "- figures/：学习曲线和每株每时期时间中位样本展示，未按效果挑图。"]
    (run / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(run / "REPORT.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--run", required=True)
    args = p.parse_args()
    main(args.data, args.run)
