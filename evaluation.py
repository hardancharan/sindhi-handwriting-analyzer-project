import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, auc,
    classification_report, ConfusionMatrixDisplay
)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings("ignore")
os.makedirs("Results/figures", exist_ok=True)


def compute_metrics(y_true, y_pred, y_prob=None, classes=None,
                    average="weighted") -> dict:
    """
    Compute all classification metrics.
    y_prob: probability matrix (N, C); None if unavailable.
    """
    metrics = {
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred,
                           average=average, zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred,
                           average=average, zero_division=0), 4),
        "f1":        round(f1_score(y_true, y_pred,
                           average=average, zero_division=0), 4),
    }

    if y_prob is not None and classes is not None:
        try:
            y_bin = label_binarize(y_true, classes=classes)
            if y_bin.shape[1] > 1:
                roc = roc_auc_score(y_bin, y_prob, multi_class="ovr",
                                    average=average)
            else:
                roc = roc_auc_score(y_true, y_prob[:, 1])
            metrics["roc_auc"] = round(float(roc), 4)
        except Exception:
            metrics["roc_auc"] = "N/A"
    else:
        metrics["roc_auc"] = "N/A"

    return metrics



def plot_confusion_matrix(y_true, y_pred, label_names,
                          model_name: str = "Model"):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(max(8, len(label_names)), max(6, len(label_names))))
    disp = ConfusionMatrixDisplay(cm, display_labels=label_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, xticks_rotation=45)
    ax.set_title(f"Confusion Matrix – {model_name}", fontsize=13)
    path = f"Results/figures/cm_{model_name.lower().replace(' ', '_')}.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Eval] Confusion matrix saved → {path}")
    return cm



def plot_roc_curves(y_true, y_prob, classes, model_name: str = "Model"):
    """Plot per-class ROC curves (one-vs-rest)."""
    y_bin = label_binarize(y_true, classes=classes)
    n_cls = len(classes)
    if n_cls == 1:
        return

    fpr_all, tpr_all, roc_auc_all = {}, {}, {}
    for i, cls in enumerate(classes[:min(n_cls, 10)]):   # plot max 10 classes
        fpr_all[i], tpr_all[i], _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc_all[i] = auc(fpr_all[i], tpr_all[i])

    plt.figure(figsize=(9, 6))
    for i, cls in enumerate(classes[:min(n_cls, 10)]):
        plt.plot(fpr_all[i], tpr_all[i],
                 label=f"Class {cls} (AUC={roc_auc_all[i]:.2f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curves – {model_name}")
    plt.legend(loc="lower right", fontsize=7)
    plt.tight_layout()
    path = f"Results/figures/roc_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Eval] ROC curves saved → {path}")



def plot_loss_curves(history: dict, model_name: str = "LSTM"):
    """Plot train/val loss and val accuracy from a history dict."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="royalblue")
    axes[0].plot(epochs, history["val_loss"],   label="Val Loss",   color="tomato")
    axes[0].set_title(f"{model_name} – Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["val_acc"], label="Val Accuracy", color="seagreen")
    axes[1].set_title(f"{model_name} – Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = f"Results/figures/loss_{model_name.lower()}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Eval] Loss curves saved → {path}")


def build_comparison_table(all_results: dict) -> pd.DataFrame:
    """
    all_results: { model_name: metrics_dict }
    Returns a nicely formatted DataFrame.
    """
    rows = []
    for model_name, m in all_results.items():
        rows.append({
            "Model":     model_name,
            "Accuracy":  m.get("accuracy",  "—"),
            "Precision": m.get("precision", "—"),
            "Recall":    m.get("recall",    "—"),
            "F1-Score":  m.get("f1",        "—"),
            "ROC-AUC":   m.get("roc_auc",   "—"),
        })
    df = pd.DataFrame(rows).sort_values("F1-Score", ascending=False)
    return df


def plot_comparison_bar(comparison_df: pd.DataFrame):
    """Bar chart comparing all models across metrics."""
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    df_plot = comparison_df.copy()

    for col in metrics:
        df_plot[col] = pd.to_numeric(df_plot[col], errors="coerce").fillna(0)

    x      = np.arange(len(df_plot))
    width  = 0.18
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        ax.bar(x + i * width, df_plot[metric], width, label=metric, color=color)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(df_plot["Model"], rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison – All Metrics")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = "Results/figures/model_comparison.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Eval] Model comparison chart saved → {path}")



def evaluate_all(ml_trainer, lstm_trainer, bilstm_trainer,
                 features, le, X_test_texts):
    """
    Run evaluation for all models on the test set.
    Returns comparison DataFrame.
    """
    all_results = {}
    label_names = list(le.classes_)
    classes     = list(range(len(label_names)))

    y_test_int = features["tfidf"]["y_test"]   


    for name, clf in ml_trainer.trained.items():
        print(f"\n[Eval] Evaluating: {name}")
        X_tst = features["tfidf"]["X_test"]
        y_pred = clf.predict(X_tst)

        y_prob = None
        if hasattr(clf, "predict_proba"):
            try:
                y_prob = clf.predict_proba(X_tst)
            except Exception:
                pass

        m = compute_metrics(y_test_int, y_pred, y_prob, classes)
        all_results[name] = m

        plot_confusion_matrix(y_test_int, y_pred, label_names, name)
        if y_prob is not None:
            plot_roc_curves(y_test_int, y_prob, classes, name)
        print(f"  {m}")

    if lstm_trainer is not None:
        print("\n[Eval] Evaluating: LSTM")
        y_pred = lstm_trainer.predict(features["w2v_cbow"]["X_test"])
        m = compute_metrics(features["w2v_cbow"]["y_test"], y_pred)
        all_results["LSTM"] = m
        plot_confusion_matrix(features["w2v_cbow"]["y_test"], y_pred, label_names, "LSTM")
        print(f"  {m}")

        if os.path.exists("Results/dl_histories.json"):
            with open("Results/dl_histories.json") as f:
                histories = json.load(f)
            if "LSTM" in histories:
                plot_loss_curves(histories["LSTM"], "LSTM")


    if bilstm_trainer is not None:
        print("\n[Eval] Evaluating: BiLSTM")
        y_pred = bilstm_trainer.predict(features["w2v_sg"]["X_test"])
        m = compute_metrics(features["w2v_sg"]["y_test"], y_pred)
        all_results["BiLSTM"] = m
        plot_confusion_matrix(features["w2v_sg"]["y_test"], y_pred, label_names, "BiLSTM")
        print(f"  {m}")

        if os.path.exists("Results/dl_histories.json"):
            with open("Results/dl_histories.json") as f:
                histories = json.load(f)
            if "BiLSTM" in histories:
                plot_loss_curves(histories["BiLSTM"], "BiLSTM")


    df_comp = build_comparison_table(all_results)
    plot_comparison_bar(df_comp)
    df_comp.to_csv("Results/evaluation_report.csv", index=False)
    print("\n" + "="*60)
    print("  EVALUATION RESULTS")
    print("="*60)
    print(df_comp.to_string(index=False))
    print("\n[Eval] ✓ evaluation_report.csv saved.")
    return df_comp



if __name__ == "__main__":
    
    if os.path.exists("Results/dl_histories.json"):
        with open("Results/dl_histories.json") as f:
            histories = json.load(f)
        for model_name, hist in histories.items():
            plot_loss_curves(hist, model_name)
    else:
        demo_hist = {
            "train_loss": [1.8, 1.4, 1.1, 0.9, 0.75, 0.65, 0.57, 0.51, 0.46, 0.43],
            "val_loss":   [2.0, 1.6, 1.3, 1.1, 0.95, 0.88, 0.82, 0.80, 0.79, 0.78],
            "val_acc":    [0.30, 0.45, 0.57, 0.63, 0.68, 0.71, 0.73, 0.74, 0.74, 0.75],
        }
        for name in ["LSTM", "BiLSTM"]:
            plot_loss_curves(demo_hist, name)

    demo_results = {
        "Logistic Regression": {"accuracy":0.82,"precision":0.81,"recall":0.80,"f1":0.80,"roc_auc":0.95},
        "KNN":                 {"accuracy":0.74,"precision":0.73,"recall":0.72,"f1":0.72,"roc_auc":0.88},
        "Naive Bayes":         {"accuracy":0.76,"precision":0.75,"recall":0.74,"f1":0.74,"roc_auc":0.90},
        "Random Forest":       {"accuracy":0.85,"precision":0.84,"recall":0.83,"f1":0.83,"roc_auc":0.96},
        "SVM":                 {"accuracy":0.87,"precision":0.86,"recall":0.85,"f1":0.86,"roc_auc":0.97},
        "LSTM":                {"accuracy":0.88,"precision":0.87,"recall":0.86,"f1":0.87,"roc_auc":"N/A"},
        "BiLSTM":              {"accuracy":0.90,"precision":0.89,"recall":0.88,"f1":0.89,"roc_auc":"N/A"},
        "Fine-Tuned BERT":     {"accuracy":0.93,"precision":0.92,"recall":0.92,"f1":0.92,"roc_auc":0.99},
    }
    df_comp = build_comparison_table(demo_results)
    plot_comparison_bar(df_comp)
    df_comp.to_csv("Results/evaluation_report.csv", index=False)
    print(df_comp.to_string(index=False))
    print("\n[Done] evaluation.py complete.")
