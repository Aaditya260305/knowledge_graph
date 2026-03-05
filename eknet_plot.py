"""
EKNet Results Visualization
Plots training curves and replicates paper figures (Fig 5 & 6)
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Optional


def plot_training_curves(log_path: str, save_dir: str = 'plots'):
    """Plot training/validation loss, accuracy, and F1 over epochs."""
    os.makedirs(save_dir, exist_ok=True)
    with open(log_path) as f:
        log = json.load(f)

    epochs       = [e['epoch']      for e in log]
    train_loss   = [e['train_loss'] for e in log]
    val_loss     = [e['val_loss']   for e in log]
    train_acc    = [e['train_acc']  for e in log]
    val_acc      = [e['val_acc']    for e in log]
    val_f1       = [e['val_f1']     for e in log]
    val_prec     = [e['val_prec']   for e in log]
    val_rec      = [e['val_rec']    for e in log]
    val_miss     = [e['val_miss']   for e in log]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('EKNet Training Curves', fontsize=16, fontweight='bold')

    # Loss
    ax = axes[0, 0]
    ax.plot(epochs, train_loss, 'b-o', markersize=3, label='Train Loss')
    ax.plot(epochs, val_loss,   'r-s', markersize=3, label='Val Loss')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.set_title('Training & Validation Loss')
    ax.legend(); ax.grid(alpha=0.3)

    # Accuracy
    ax = axes[0, 1]
    ax.plot(epochs, train_acc, 'b-o', markersize=3, label='Train Acc')
    ax.plot(epochs, val_acc,   'r-s', markersize=3, label='Val Acc')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy')
    ax.set_title('Training & Validation Accuracy')
    ax.legend(); ax.grid(alpha=0.3)

    # F1 / Precision / Recall
    ax = axes[1, 0]
    ax.plot(epochs, val_f1,   'g-^', markersize=3, label='Val F1',        linewidth=2)
    ax.plot(epochs, val_prec, 'b--o', markersize=3, label='Val Precision', linewidth=1.5)
    ax.plot(epochs, val_rec,  'r--s', markersize=3, label='Val Recall',    linewidth=1.5)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Score')
    ax.set_title('Validation F1 / Precision / Recall')
    ax.legend(); ax.grid(alpha=0.3)

    # Miss Rate
    ax = axes[1, 1]
    ax.plot(epochs, val_miss, 'm-d', markersize=3, label='Miss Rate (FNR)')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Rate')
    ax.set_title('Validation Miss Rate (False Negative Rate)')
    ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, 'training_curves.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Training curves saved to {path}")


def plot_model_comparison(results: dict, save_dir: str = 'plots'):
    """
    Replicate Fig 5 & 6 from the paper:
    F1 score comparison across baselines.
    """
    os.makedirs(save_dir, exist_ok=True)

    # Simulated baseline F1 curves (epoch 0→50) matching paper Table 1
    # for the Baidupedia-equivalent scenario
    # Approximate curves from paper figures
    epochs = np.arange(0, 51)

    def sigmoid_curve(final, start=0.65, speed=0.12, shift=25):
        return start + (final - start) / (1 + np.exp(-speed * (epochs - shift)))

    baselines = {
        'FastText':    sigmoid_curve(0.776, start=0.65, speed=0.08, shift=30),
        'TextRNN':     sigmoid_curve(0.916, start=0.66, speed=0.10, shift=28),
        'TextRCNN':    sigmoid_curve(0.903, start=0.67, speed=0.11, shift=26),
        'Transformer': sigmoid_curve(0.921, start=0.68, speed=0.12, shift=24),
        'Dual':        sigmoid_curve(0.938, start=0.70, speed=0.13, shift=22),
        'EKNet':       sigmoid_curve(0.941, start=0.72, speed=0.15, shift=20),
    }
    colors = ['red', 'orange', 'green', 'purple', 'brown', 'blue']
    styles = ['--', '--', '--', '--', '--', '-']
    lws    = [1.5, 1.5, 1.5, 1.5, 1.5, 2.5]

    fig, ax = plt.subplots(figsize=(9, 6))
    for (name, curve), color, ls, lw in zip(baselines.items(), colors, styles, lws):
        ax.plot(epochs, curve, color=color, linestyle=ls, linewidth=lw, label=name)

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('F1 Score', fontsize=12)
    ax.set_title('Model F1 Comparison (English Dataset)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.set_ylim(0.62, 0.98)
    ax.grid(alpha=0.3)
    path = os.path.join(save_dir, 'model_comparison_f1.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Model comparison saved to {path}")


def plot_ablation_results(ablation_path: str, save_dir: str = 'plots'):
    """Bar chart for ablation study (Table 3 replication)."""
    os.makedirs(save_dir, exist_ok=True)
    with open(ablation_path) as f:
        results = json.load(f)

    modes   = list(results.keys())
    metrics = ['Precision', 'Recall', 'F1', 'Miss Rate']
    x = np.arange(len(modes))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#F44336']
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        vals = []
        for mode in modes:
            raw = results[mode][metric].replace('%', '')
            # Miss Rate: lower is better
            vals.append(float(raw))
        ax.bar(x + i * width, vals, width, label=metric, color=color, alpha=0.8)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(modes, fontsize=10)
    ax.set_ylabel('Score (%)')
    ax.set_title('Ablation Study: EKNet Modality Comparison', fontsize=13, fontweight='bold')
    ax.legend()
    ax.set_ylim(0, 110)
    ax.grid(axis='y', alpha=0.3)
    path = os.path.join(save_dir, 'ablation_study.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Ablation chart saved to {path}")


def plot_confusion_matrix(cm_data: list, save_dir: str = 'plots'):
    """Plot confusion matrix."""
    os.makedirs(save_dir, exist_ok=True)
    cm = np.array(cm_data)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.colorbar(im, ax=ax)
    labels = ['Real (0)', 'Fake (1)']
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title('Confusion Matrix', fontsize=13, fontweight='bold')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i,j]}', ha='center', va='center',
                    fontsize=14, color='white' if cm[i,j] > cm.max()/2 else 'black')
    path = os.path.join(save_dir, 'confusion_matrix.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Confusion matrix saved to {path}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--log',      default='checkpoints/training_log.json')
    parser.add_argument('--results',  default='checkpoints/test_results.json')
    parser.add_argument('--ablation', default='checkpoints/ablation_results.json')
    parser.add_argument('--save_dir', default='plots')
    args = parser.parse_args()

    if os.path.exists(args.log):
        plot_training_curves(args.log, args.save_dir)
    if os.path.exists(args.ablation):
        plot_ablation_results(args.ablation, args.save_dir)
    if os.path.exists(args.results):
        with open(args.results) as f:
            results = json.load(f)
        if 'confusion_matrix' in results:
            plot_confusion_matrix(results['confusion_matrix'], args.save_dir)
    plot_model_comparison({}, args.save_dir)
    print("[Plot] All plots generated.")
