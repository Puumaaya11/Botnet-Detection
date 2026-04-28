"""
baseline_models.py
Train and evaluate Logistic Regression and Random Forest baselines.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_score, recall_score, confusion_matrix,
    roc_curve, precision_recall_curve,
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


FEATURE_COLS = [
    'out_degree', 'in_degree',
    'src_bytes_sent', 'bytes_received',
    'src_pkts_sent', 'pkts_received',
    'unique_dst', 'unique_src',
    'src_flow_dur',
]


def get_Xy(node_df: pd.DataFrame):
    X = node_df[FEATURE_COLS].values.astype(np.float32)
    y = node_df['label'].values.astype(int)
    return X, y


def train_baselines(X_train, y_train):
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_train)

    lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    lr.fit(X_tr_scaled, y_train)

    rf = RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                 n_jobs=-1, random_state=42)
    rf.fit(X_train, y_train)

    return lr, rf, scaler


def evaluate_model(name, model, X_test, y_test, scaler=None, results_dir='../results'):
    if scaler is not None:
        X_eval = scaler.transform(X_test)
    else:
        X_eval = X_test

    y_prob = model.predict_proba(X_eval)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n[{name}]")
    print(f"  ROC-AUC:  {roc_auc:.4f}")
    print(f"  PR-AUC:   {pr_auc:.4f}")
    print(f"  Precision:{prec:.4f}")
    print(f"  Recall:   {rec:.4f}")
    print(f"  Confusion Matrix:\n{cm}")

    results_dir = Path(results_dir)
    results_dir.mkdir(exist_ok=True)

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Benign', 'Botnet'],
                yticklabels=['Benign', 'Botnet'], ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f'{name} – Confusion Matrix')
    plt.tight_layout()
    plt.savefig(results_dir / f'{name.lower().replace(" ", "_")}_cm.png', dpi=150)
    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f'AUC={roc_auc:.3f}')
    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
    ax.set_title(f'{name} – ROC Curve')
    ax.legend()
    plt.tight_layout()
    plt.savefig(results_dir / f'{name.lower().replace(" ", "_")}_roc.png', dpi=150)
    plt.close()

    # PR curve
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rec_curve, prec_curve, label=f'AP={pr_auc:.3f}')
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
    ax.set_title(f'{name} – Precision-Recall Curve')
    ax.legend()
    plt.tight_layout()
    plt.savefig(results_dir / f'{name.lower().replace(" ", "_")}_pr.png', dpi=150)
    plt.close()

    return {
        'model': name,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'precision': prec,
        'recall': rec,
        'cm': cm,
        'fpr': fpr,
        'tpr': tpr,
        'prec_curve': prec_curve,
        'rec_curve': rec_curve,
        'y_prob': y_prob,
    }
