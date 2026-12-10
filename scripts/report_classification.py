"""Create classification figures, prediction CSV and a Chinese baseline report.

Defaults to the configured clean-crop experiment. This script evaluates
no model and changes no source data. It checks that saved predictions cover
the frozen test manifest exactly before producing presentation artifacts.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mfwd.classification.metrics import classification_metrics, summarize_by_period


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score(value):
    return "—" if value is None else f"{value:.4f}"


def verify_predictions(results, predictions, manifest, split="test"):
    """Reject incomplete/duplicate predictions and inconsistent saved metrics."""
    classes = results["classes"]
    if not classes or len(set(classes)) != len(classes):
        raise ValueError("Classes must be a nonempty ordered list with unique names")
    manifest_ids = [row["sample_id"] for row in manifest]
    if len(set(manifest_ids)) != len(manifest_ids):
        raise ValueError("Duplicate sample_id in manifest")
    if split not in ("val", "test"):
        raise ValueError("Only val or test prediction verification is supported")
    test_rows = {row["sample_id"]: row for row in manifest if row["split"] == split}
    prediction_ids = [row["sample_id"] for row in predictions]
    if len(set(prediction_ids)) != len(prediction_ids):
        raise ValueError("Duplicate saved test prediction")
    if set(prediction_ids) != set(test_rows):
        raise ValueError("Saved predictions do not cover the entire test manifest exactly")
    for row in predictions:
        source = test_rows[row["sample_id"]]
        for name in ("tray_id", "track_id", "period", "species"):
            if str(row[name]) != str(source[name]):
                raise ValueError(f"Prediction/manifest mismatch: {row['sample_id']} / {name}")
        truth, prediction = row["true_class"], row["pred_class"]
        if truth != int(source["class_id"]) or classes[truth] != source["species"]:
            raise ValueError(f"True class mismatch: {row['sample_id']}")
        probabilities = row["probabilities"]
        if len(probabilities) != len(classes):
            raise ValueError("Probability vector has wrong number of classes")
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities):
            raise ValueError("Invalid class probabilities")
        if not math.isclose(sum(probabilities), 1, abs_tol=1e-5):
            raise ValueError("Class probabilities do not sum to one")
        if prediction != max(range(len(classes)), key=lambda index: probabilities[index]):
            raise ValueError("Saved prediction is not the maximum-probability class")
        if not math.isclose(row["probability"], probabilities[prediction], abs_tol=1e-6):
            raise ValueError("Saved prediction probability mismatch")
    calculated = summarize_by_period(predictions, len(classes))
    for period, metrics in calculated.items():
        saved = results[split] if period == "All" else results[split+"_by_period"][period]
        for name in ("images", "tracks", "confusion_matrix"):
            if saved[name] != metrics[name]:
                raise ValueError(f"Saved/recalculated metric mismatch: {period} / {name}")
        for name in ("accuracy", "macro_f1", "balanced_accuracy", "track_balanced_accuracy", "track_weighted_macro_f1"):
            a, b = saved[name], metrics[name]
            if a is None or b is None:
                equal = a is b
            else:
                equal = math.isclose(a, b, abs_tol=1e-10)
            if not equal:
                raise ValueError(f"Saved/recalculated metric mismatch: {period} / {name}")
    if "All" in results[split+"_by_period"] and results[split+"_by_period"]["All"] != results[split]:
        raise ValueError("All-period saved test summaries differ")
    return calculated, test_rows


def save_figure(fig, run, stem):
    for extension in ("png", "pdf"):
        fig.savefig(run / f"{stem}.{extension}", dpi=180)
    plt.close(fig)


def plot_confusion(metrics, classes, run):
    matrix = np.asarray(metrics["confusion_matrix"], dtype=int)
    support = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, support, out=np.zeros_like(matrix, dtype=float), where=support != 0)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), constrained_layout=True)
    for ax, values, title, is_normalized in zip(
            axes, (matrix, normalized), ("Test image counts", "Recall-normalized by true class"), (False, True)):
        maximum = 1 if is_normalized else max(int(matrix.max()), 1)
        chart = ax.imshow(values, cmap="Blues", vmin=0, vmax=maximum)
        for i in range(len(classes)):
            for j in range(len(classes)):
                label = f"{values[i, j]:.2f}" if is_normalized else str(values[i, j])
                ax.text(j, i, label, ha="center", va="center", color="white" if values[i, j] > maximum / 2 else "black", fontsize=10)
        ax.set_xticks(range(len(classes)), labels=classes, rotation=35, ha="right")
        ax.set_yticks(range(len(classes)), labels=classes)
        ax.set(xlabel="Predicted species", ylabel="True species", title=title)
        fig.colorbar(chart, ax=ax, shrink=.8)
    fig.suptitle("ResNet18: exploratory same-tray species classification", fontsize=12)
    save_figure(fig, run, "confusion_matrix")


def plot_periods(summaries, run):
    periods = ("All", "Early", "Middle", "Late")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), constrained_layout=True)
    settings = (("Image-level scores", (("accuracy", "Accuracy"), ("macro_f1", "Macro F1"))),
                ("Equal-weight plant scores", (("track_balanced_accuracy", "Plant-mean accuracy"), ("track_weighted_macro_f1", "Plant-weighted macro F1"))))
    x = np.arange(len(periods))
    for ax, (title, metrics) in zip(axes, settings):
        for index, (key, label) in enumerate(metrics):
            values = [np.nan if summaries[period][key] is None else summaries[period][key] for period in periods]
            bars = ax.bar(x + (index - .5) * .36, values, width=.36, label=label)
            for bar, value in zip(bars, values):
                if math.isfinite(value):
                    ax.annotate(f"{value:.3f}", (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
        labels = [f"{period}\n{summaries[period]['images']} images\n{summaries[period]['tracks']} plants" for period in periods]
        ax.set_xticks(x, labels=labels, fontsize=8)
        ax.set(title=title, ylabel="Score", ylim=(0, 1.09))
        ax.set_yticks(np.arange(0, 1.01, .2))
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("Relative observation periods; configured species; single seed", fontsize=12)
    save_figure(fig, run, "period_scores")


def plot_examples(predictions, test_rows, classes, run, data):
    """Pick the time-median correct/error example per true class, deterministically."""
    fig, axes = plt.subplots(len(classes), 2, figsize=(9, 2.9 * len(classes)), squeeze=False, constrained_layout=True)
    selected = []
    for index, species in enumerate(classes):
        for column, correct in enumerate((True, False)):
            ax = axes[index, column]
            candidates = [row for row in predictions if row["true_class"] == index and (row["true_class"] == row["pred_class"]) == correct]
            candidates.sort(key=lambda row: (test_rows[row["sample_id"]]["capture_time"], row["sample_id"]))
            outcome = "Correct" if correct else "Incorrect"
            if not candidates:
                ax.text(.5, .5, f"No {outcome.lower()} predictions\nfor {species}", transform=ax.transAxes, ha="center", va="center")
                ax.set_title(f"True: {species} / {outcome}", fontsize=10)
            else:
                row = candidates[len(candidates) // 2]
                path = Path(test_rows[row["sample_id"]]["image_path"])
                if not path.is_absolute():
                    path = data / path
                with Image.open(path) as image:
                    ax.imshow(np.asarray(image.convert("RGB")))
                ax.set_title(f"True: {species} / Pred: {classes[row['pred_class']]}\n{row['period']} / plant {row['track_id']} / p={row['probability']:.3f}", fontsize=9)
                selected.append((species, outcome, row["sample_id"]))
            ax.axis("off")
    fig.suptitle("Time-median examples within correct/error groups (display only)", fontsize=12)
    fig.savefig(run / "test_examples.png", dpi=150)
    plt.close(fig)
    return selected


def export_predictions(predictions, classes, run):
    columns = ["sample_id", "tray_id", "track_id", "capture_time", "period", "species", "true_class", "true_species", "pred_class", "predicted_species", "correct", "probability", "probabilities"]
    columns += [f"prob_{species}" for species in classes]
    with (run / "test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for record in sorted(predictions, key=lambda row: row["sample_id"]):
            row = {name: record.get(name, "") for name in columns}
            row.update(true_species=classes[record["true_class"]], predicted_species=classes[record["pred_class"]],
                       correct=int(record["true_class"] == record["pred_class"]),
                       probabilities=json.dumps(record["probabilities"], separators=(",", ":")))
            row.update({f"prob_{species}": probability for species, probability in zip(classes, record["probabilities"])})
            writer.writerow(row)


def write_report(results, summaries, protocol, examples, run):
    classes = results["classes"]
    elapsed = results["elapsed_seconds"] / 60
    peak = results["peak_gpu_allocated_bytes"] / 1024 ** 2
    lines = ["# 五物种分类本地探索性基线", "",
             "模型输入为已有单株 RGB 裁剪，输出五个物种的预测概率；像素掩膜不是分类输入。当前每个物种仅有一个托盘，因此物种与托盘背景混杂。这一轮用于验证分类流程、训练成本和相对时期表现，不能作为新托盘或田间泛化的证据。", "",
             "## 数据与划分", "", f"- 固定类别顺序：{', '.join(classes)}。",
             "- 沿用已有清洁分割数据的植株身份划分，同株所有时期留在同一个集合。各时期是每株完整观测时间的三等分，不是 BBCH 生物发育阶段。",
             "", "| 集合 | 图片 | 独立植株 |", "|---|---:|---:|"]
    for split, label in (("train", "训练"), ("val", "验证"), ("test", "测试")):
        stats = protocol["summary"][split]
        lines.append(f"| {label} | {stats['images']} | {stats['tracks']} |")
    lines += ["", "## 训练", "", f"- 模型：{protocol['model']}", f"- 输入：{protocol['input']}",
              f"- 数据增强：{protocol['augmentation']}", f"- 优化器：{protocol['optimizer']}",
              f"- 随机种子 {protocol['seed']}；batch={protocol['batch_size']}；CPU线程={protocol['cpu_threads']}；每批暂停 {protocol['batch_pause_seconds']} 秒。",
              "- 先冻结预训练骨干训练输出层，再微调；按验证集植株加权宏平均 F1 选择最佳模型。测试集只在训练及选择完成后评价。",
              f"- 实际完成 {results['epochs_completed']} 轮；最佳模型第 {results['best_epoch']} 轮。累计训练及最终评价时间 {elapsed:.1f} 分钟。",
              f"- PyTorch峰值张量显存 {peak:.0f} MiB；不包含驱动、桌面及其他程序占用。", "",
              "## 分类结果", "",
              "| 集合／时期 | 图片 | 植株 | 图片准确率 | 宏F1 | 类别平衡准确率 | 植株平均准确率 | 植株加权宏F1 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, stats in [("验证 All", results["val"]), *[(f"测试 {period}", summaries[period]) for period in ("All", "Early", "Middle", "Late")]]:
        lines.append(f"| {label} | {stats['images']} | {stats['tracks']} | {score(stats['accuracy'])} | {score(stats['macro_f1'])} | {score(stats['balanced_accuracy'])} | {score(stats['track_balanced_accuracy'])} | {score(stats['track_weighted_macro_f1'])} |")
    lines += ["", "普通宏F1对五个类别的F1等权平均，但类内仍按图片计数；类别平衡准确率为五类召回率的平均。植株平均准确率先计算每株正确率，再对植株等权平均。植株加权宏F1先给每张图片赋予1／该株观测数的权重，再由加权混淆矩阵计算宏F1；不同株的总权重相同。每个时期单独计算权重。缺失类别在非空集合的宏指标中计0；空集合指标为未定义。", "",
              "| 测试物种 | 图片 | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|"]
    for species, stats in zip(classes, summaries["All"]["per_class"]):
        lines.append(f"| {species} | {stats['support']} | {score(stats['precision'])} | {score(stats['recall'])} | {score(stats['f1'])} |")
    lines += ["", "## 解释边界", "",
              f"- 测试只有 {summaries['All']['tracks']} 株植物；连续照片是重复观测，不能当作同样数量的独立植物。未计算可靠的群体置信区间。",
              "- 每个物种只有一个托盘，训练、验证、测试虽不共享同株，仍可共享托盘条件和原图背景。高分可能包含背景线索。",
              f"- 共享源图计数：{json.dumps(protocol.get('shared_source_images', {}), ensure_ascii=False)}。",
              "- 单随机种子探索性结果；时期差异不是时间的因果效应。植物大小、裁剪缩放、纹理细节和筛选条件均可能影响识别。",
              "- 输入使用已定位的清洁单株裁剪，不包含整图检测；预测概率尚未做校准，不代表经过验证的可信度。",
              "- 后续重点是在独立托盘上评价，并对关键比较补重复实验；不能根据本次测试集反复调参。", "",
              "## 导出与核验", "",
              "- 已逐项检查测试预测覆盖冻结清单、类别与物种对应、概率向量及预测标签，并由全部保存预测重新计算指标。",
              "- test_predictions.csv：全部测试样本的真实／预测物种、各物种概率及正确标记，未删除测试样本。",
              "- confusion_matrix.png / .pdf：全部测试图像的计数及按真值类别归一化矩阵。",
              "- period_scores.png / .pdf：All、Early、Middle、Late的图片与植株加权指标。",
              "- test_examples.png：每个真值物种分别显示正确与错误组内按时间、sample_id排序的中位样本；只用于展示，不以置信度选图，指标仍使用全部测试样本。",
              "", "| 真值物种 | 展示组 | sample_id |", "|---|---|---|"]
    for species, outcome, sample_id in examples:
        lines.append(f"| {species} | {outcome} | {sample_id} |")
    (run / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(data, run=None):
    data = Path(data).resolve()
    run = Path(run).resolve() if run else data / "resnet18_All"
    results = read_json(run / "results.json")
    predictions = read_json(run / "test_predictions.json")
    protocol = read_json(data / "protocol.json")
    with (data / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    if protocol["classes"] != results["classes"]:
        raise ValueError("Protocol/result class order differs")
    summaries, test_rows = verify_predictions(results, predictions, manifest)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    export_predictions(predictions, results["classes"], run)
    plot_confusion(summaries["All"], results["classes"], run)
    plot_periods(summaries, run)
    examples = plot_examples(predictions, test_rows, results["classes"], run, data)
    write_report(results, summaries, protocol, examples, run)
    print(run / "REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "outputs/classification_local_v1")
    parser.add_argument("--run", type=Path, help="Default: DATA/resnet18_All")
    args = parser.parse_args()
    main(args.data, args.run)
