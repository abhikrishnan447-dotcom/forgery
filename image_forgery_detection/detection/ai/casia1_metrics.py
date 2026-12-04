"""Binary and subgroup metrics for held-out CASIA 1.0 evaluation."""

from collections import Counter

import torch

from .mobilenetv2 import CLASS_NAMES


@torch.inference_mode()
def evaluate_loader(model, loader, device):
    model.eval()
    actual, predicted, subgroups = [], [], []
    forged_scores = []
    total_loss, total = 0.0, 0
    criterion = torch.nn.CrossEntropyLoss()
    for images, labels, batch_subgroups in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += float(criterion(logits, labels)) * len(labels)
        total += len(labels)
        scores = torch.softmax(logits, dim=1)[:, 1]
        actual.extend(labels.cpu().tolist())
        forged_scores.extend(scores.cpu().tolist())
        predicted.extend(scores.ge(0.5).long().cpu().tolist())
        subgroups.extend(batch_subgroups)

    matrix = [[0, 0], [0, 0]]  # rows: actual; columns: predicted; Genuine then Forged.
    for truth, guess in zip(actual, predicted):
        matrix[truth][guess] += 1
    per_class = {}
    for index, name in enumerate(CLASS_NAMES):
        tp = matrix[index][index]
        fp = sum(matrix[row][index] for row in range(2) if row != index)
        fn = sum(matrix[index][column] for column in range(2) if column != index)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        per_class[name] = {
            "support": sum(matrix[index]),
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        }

    subtype = {}
    for subgroup in ("copy_move", "splicing"):
        selected = [i for i, name in enumerate(subgroups) if name == subgroup]
        true_forged = sum(actual[i] == 1 for i in selected)
        detected_forged = sum(actual[i] == 1 and predicted[i] == 1 for i in selected)
        subtype[subgroup] = {
            "support": len(selected),
            "predicted_forged": sum(predicted[i] == 1 for i in selected),
            "forged_recall": detected_forged / max(true_forged, 1),
        }

    actual_tensor = torch.tensor(actual)
    score_tensor = torch.tensor(forged_scores)

    def score_distribution(selected):
        values = score_tensor[selected]
        if not len(values):
            return {"count": 0}
        quantiles = torch.quantile(values, torch.tensor([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]))
        return {
            "count": len(values),
            "min": float(quantiles[0]),
            "p10": float(quantiles[1]),
            "p25": float(quantiles[2]),
            "median": float(quantiles[3]),
            "p75": float(quantiles[4]),
            "p90": float(quantiles[5]),
            "max": float(quantiles[6]),
        }

    score_distributions = {
        "all": score_distribution(torch.ones(len(actual), dtype=torch.bool)),
        "actual_genuine": score_distribution(actual_tensor == 0),
        "actual_forged": score_distribution(actual_tensor == 1),
        "copy_move": score_distribution(torch.tensor([name == "copy_move" for name in subgroups])),
        "splicing": score_distribution(torch.tensor([name == "splicing" for name in subgroups])),
    }

    return {
        "count": total,
        "loss": total_loss / max(total, 1),
        "accuracy": sum(a == p for a, p in zip(actual, predicted)) / max(total, 1),
        "precision_forged": per_class["forged"]["precision"],
        "recall_forged": per_class["forged"]["recall"],
        "f1_forged": per_class["forged"]["f1"],
        "macro_f1": sum(value["f1"] for value in per_class.values()) / len(per_class),
        "class_names": list(CLASS_NAMES),
        "confusion_matrix": matrix,
        "per_class": per_class,
        "forged_subgroup_metrics": subtype,
        "forged_score_distribution": score_distributions,
        "decision_threshold": 0.5,
        "confidence_note": "Softmax top-class score; not calibrated and not a guarantee of correctness.",
        "localization": "Not trained: CASIA 1.0 Gt ground-truth masks were unavailable.",
    }


def class_weights(rows, split="train"):
    counts = Counter(row["label"] for row in rows if row["split"] == split)
    if any(counts[name] == 0 for name in CLASS_NAMES):
        raise ValueError(f"Both classes are required in the {split} split.")
    total = sum(counts.values())
    return torch.tensor([total / (len(CLASS_NAMES) * counts[name]) for name in CLASS_NAMES], dtype=torch.float32)
