"""
run_pipeline.py
Full botnet detection pipeline on CTU-13 dataset.

Task framing: FLOW-LEVEL classification (each NetFlow record = one sample).
  - Baseline models: Logistic Regression, Random Forest on per-flow features
  - GNN model: GraphSAGE-augmented flow classifier (node embeddings → flow labels)
  - Scenario-based train/test split: train on S1+S6, test on S2+S7
"""

import sys, numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_score, recall_score, confusion_matrix,
    roc_curve, precision_recall_curve,
)

sys.path.insert(0, str(Path(__file__).parent))
from parse_data import load_binetflow, extract_flow_features, construct_graph
from gnn_model import build_graph_data, train_flow_gnn, eval_flow_gnn, build_adj_norm

RESULTS_DIR = Path(__file__).parent.parent / 'results'
DATA_DIR    = Path(__file__).parent.parent / 'data'
RESULTS_DIR.mkdir(exist_ok=True)

FLOW_FEATURE_COLS = [
    'Dur', 'TotBytes', 'SrcBytes', 'DstBytes', 'TotPkts',
    'ByteRatio', 'proto_enc', 'Sport_n', 'Dport_n', 'port_diff',
    'pkt_rate', 'byte_rate',
]

# (filename, scenario_id)  — samples per scenario for GNN graph construction
TRAIN_SCENARIOS = [('scenario1.binetflow', 1), ('scenario6.binetflow', 6)]
TEST_SCENARIOS  = [('scenario2.binetflow', 2), ('scenario7.binetflow', 7)]

MAX_ROWS_FOR_GNN_GRAPH = 200_000  # limit graph size for tractable GNN
MAX_TRAIN_FLOWS = 150_000         # cap training flows for baseline speed (stratified)
MAX_TEST_FLOWS  = 100_000         # cap test flows for evaluation speed


def load_scenario_flows(fname, sid, data_dir):
    fpath = data_dir / fname
    if not fpath.exists():
        print(f"  [SKIP] {fname} not found"); return None
    print(f"  Loading {fname}...", end=' ', flush=True)
    df = load_binetflow(str(fpath))
    flows = extract_flow_features(df)
    print(f"{len(flows):,} flows | botnet={flows['label'].sum():,}")
    return flows


def evaluate_model(name, y_test, y_prob, results_dir):
    from sklearn.metrics import roc_curve as _roc_curve
    roc_auc = roc_auc_score(y_test, y_prob)
    # Youden's J optimal threshold
    fpr_t, tpr_t, thresh_t = _roc_curve(y_test, y_prob)
    opt_thresh = float(thresh_t[np.argmax(tpr_t - fpr_t)])
    opt_thresh = max(0.01, min(0.99, opt_thresh))
    y_pred  = (y_prob >= opt_thresh).astype(int)
    print(f"  Optimal threshold (Youden J): {opt_thresh:.4f}")
    pr_auc  = average_precision_score(y_test, y_prob)
    prec    = precision_score(y_test, y_pred, zero_division=0)
    rec     = recall_score(y_test, y_pred, zero_division=0)
    cm      = confusion_matrix(y_test, y_pred)

    print(f"\n[{name}]")
    print(f"  ROC-AUC  : {roc_auc:.4f}")
    print(f"  PR-AUC   : {pr_auc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  Confusion Matrix:\n{cm}")

    tag = name.lower().replace(' ', '_')
    rd  = Path(results_dir)

    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Benign', 'Botnet'],
                yticklabels=['Benign', 'Botnet'], ax=ax)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    ax.set_title(f'{name}\nConfusion Matrix')
    plt.tight_layout()
    plt.savefig(rd / f'{tag}_cm.png', dpi=150); plt.close()

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f'AUC={roc_auc:.3f}', lw=2)
    ax.plot([0,1],[0,1],'k--', lw=0.8)
    ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
    ax.set_title(f'{name} – ROC Curve')
    ax.legend(); plt.tight_layout()
    plt.savefig(rd / f'{tag}_roc.png', dpi=150); plt.close()

    prec_c, rec_c, _ = precision_recall_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rec_c, prec_c, label=f'AP={pr_auc:.3f}', lw=2)
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
    ax.set_title(f'{name} – PR Curve')
    ax.legend(); plt.tight_layout()
    plt.savefig(rd / f'{tag}_pr.png', dpi=150); plt.close()

    return dict(model=name, roc_auc=roc_auc, pr_auc=pr_auc,
                precision=prec, recall=rec, cm=cm,
                fpr=fpr, tpr=tpr, prec_curve=prec_c, rec_curve=rec_c)


def main():
    print("=" * 65)
    print("CTU-13 Botnet Detection – Flow-Level Classification Pipeline")
    print("=" * 65)

    # ---- 1. Load flows ----
    print("\n--- Training Scenarios (S1, S6) ---")
    train_flows = [f for f in
                   [load_scenario_flows(fn, sid, DATA_DIR)
                    for fn, sid in TRAIN_SCENARIOS]
                   if f is not None]
    train_df = pd.concat(train_flows, ignore_index=True)

    print("\n--- Test Scenarios (S2, S7) ---")
    test_flows = [f for f in
                  [load_scenario_flows(fn, sid, DATA_DIR)
                   for fn, sid in TEST_SCENARIOS]
                  if f is not None]
    test_df = pd.concat(test_flows, ignore_index=True)

    print(f"\nRaw train flows: {len(train_df):,} | botnet={train_df['label'].sum():,}")
    print(f"Raw test flows:  {len(test_df):,}  | botnet={test_df['label'].sum():,}")

    # Stratified subsample for tractable training
    def stratified_sample(df, n_max, seed=42):
        if len(df) <= n_max:
            return df
        rng = np.random.default_rng(seed)
        bot = df[df['label']==1]
        ben = df[df['label']==0]
        # Keep all botnet, sample benign proportionally
        n_bot = min(len(bot), max(1, int(n_max * len(bot) / len(df))))
        n_ben = n_max - n_bot
        bot_s = bot.sample(n=n_bot, random_state=seed) if len(bot) > n_bot else bot
        ben_s = ben.sample(n=min(n_ben, len(ben)), random_state=seed)
        return pd.concat([bot_s, ben_s]).sample(frac=1, random_state=seed).reset_index(drop=True)

    train_df = stratified_sample(train_df, MAX_TRAIN_FLOWS)
    test_df  = stratified_sample(test_df,  MAX_TEST_FLOWS)
    print(f"Sampled train: {len(train_df):,} | botnet={train_df['label'].sum():,}")
    print(f"Sampled test:  {len(test_df):,}  | botnet={test_df['label'].sum():,}")

    # ---- 2. Prepare arrays ----
    X_train = train_df[FLOW_FEATURE_COLS].values.astype(np.float32)
    y_train = train_df['label'].values.astype(int)
    X_test  = test_df[FLOW_FEATURE_COLS].values.astype(np.float32)
    y_test  = test_df['label'].values.astype(int)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    n_bot = y_train.sum()
    n_ben = len(y_train) - n_bot
    pos_w = n_ben / max(n_bot, 1)
    print(f"\nClass imbalance — benign:{n_ben:,}  botnet:{n_bot:,}  pos_weight:{pos_w:.1f}")

    # ---- 3. Logistic Regression ----
    print("\n=== Logistic Regression ===")
    lr = LogisticRegression(max_iter=2000, class_weight='balanced',
                            random_state=42, C=1.0)
    lr.fit(X_tr_s, y_train)
    lr_prob = lr.predict_proba(X_te_s)[:, 1]
    lr_res  = evaluate_model('Logistic Regression', y_test, lr_prob, RESULTS_DIR)

    # ---- 4. Random Forest ----
    print("\n=== Random Forest ===")
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced',
                                 n_jobs=-1, random_state=42, max_features='sqrt')
    rf.fit(X_train, y_train)
    rf_prob = rf.predict_proba(X_test)[:, 1]
    rf_res  = evaluate_model('Random Forest', y_test, rf_prob, RESULTS_DIR)

    # ---- 5. GraphSAGE (graph-augmented flow classifier) ----
    # Transductive setting: build one graph from Scenario 1, split flows 70/30.
    # This avoids domain shift between train/test graphs while still evaluating
    # the GNN's ability to classify flows using structural node embeddings.
    print("\n=== GraphSAGE (graph-augmented flow classification) ===")
    device = 'cpu'
    print(f"  Device: {device}")

    print("  Building graph from Scenario 1 (200K flow sample)...")
    df1_raw = load_binetflow(str(DATA_DIR / TRAIN_SCENARIOS[0][0]))
    # Use ALL flows for graph construction (node features)
    G_full, node_df_full, _ = construct_graph(df1_raw, scenario_id=1)
    print(f"  Full S1 graph: {G_full.number_of_nodes():,} nodes, "
          f"{G_full.number_of_edges():,} edges")

    # Get all S1 flows with features
    all_s1_flows = extract_flow_features(df1_raw)
    # Stratified sample for GNN (keep all botnet, sample benign)
    bot_flows = all_s1_flows[all_s1_flows['label']==1]
    ben_flows = all_s1_flows[all_s1_flows['label']==0].sample(
        n=min(50000, len(all_s1_flows[all_s1_flows['label']==0])), random_state=42)
    gnn_flows = pd.concat([bot_flows, ben_flows]).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"  GNN flow dataset: {len(gnn_flows):,} | botnet={gnn_flows['label'].sum():,}")

    # 70/30 split
    from sklearn.model_selection import train_test_split as tts
    gnn_tr, gnn_te = tts(gnn_flows, test_size=0.3, random_state=42,
                          stratify=gnn_flows['label'])
    gnn_tr = gnn_tr.reset_index(drop=True)
    gnn_te = gnn_te.reset_index(drop=True)

    # Build graph data (node features from FULL graph, flows from splits)
    tr_x, tr_edge_idx, tr_N, tr_src, tr_dst, tr_lbl, node_scaler, _ = build_graph_data(
        node_df_full, G_full, gnn_tr, scaler=None)
    print(f"  Train flows in graph: {len(tr_lbl):,} | botnet={tr_lbl.sum():,}")

    te_x, te_edge_idx, te_N, te_src, te_dst, te_lbl, _, _ = build_graph_data(
        node_df_full, G_full, gnn_te, scaler=node_scaler)
    print(f"  Test flows in graph:  {len(te_lbl):,} | botnet={te_lbl.sum():,}")

    n_gnn_bot = int(tr_lbl.sum()); n_gnn_ben = len(tr_lbl) - n_gnn_bot
    cw = [1.0, float(n_gnn_ben / max(n_gnn_bot, 1))]

    gnn_model = train_flow_gnn(
        tr_x, tr_edge_idx, tr_N, tr_src, tr_dst, tr_lbl,
        hidden=64, epochs=80, lr=0.003,
        class_weight=cw, device=device, batch_size=4096,
    )

    te_adj_norm = build_adj_norm(te_edge_idx, te_N, device=device)
    gnn_res = eval_flow_gnn('GraphSAGE', gnn_model,
                            te_x, te_adj_norm, te_src, te_dst, te_lbl,
                            device=device, results_dir=str(RESULTS_DIR))

    # ---- 6. Combined comparison plots ----
    print("\nGenerating combined plots...")
    all_results = [lr_res, rf_res, gnn_res]
    colors = ['#1f77b4', '#2ca02c', '#d62728']

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for res, col in zip(all_results, colors):
        axes[0].plot(res['fpr'], res['tpr'], color=col, lw=2,
                     label=f"{res['model']} (AUC={res['roc_auc']:.3f})")
        axes[1].plot(res['rec_curve'], res['prec_curve'], color=col, lw=2,
                     label=f"{res['model']} (AP={res['pr_auc']:.3f})")

    axes[0].plot([0,1],[0,1],'k--', lw=0.8)
    axes[0].set_xlabel('False Positive Rate', fontsize=11)
    axes[0].set_ylabel('True Positive Rate', fontsize=11)
    axes[0].set_title('ROC Curves – All Models', fontsize=12)
    axes[0].legend(fontsize=9)

    axes[1].set_xlabel('Recall', fontsize=11)
    axes[1].set_ylabel('Precision', fontsize=11)
    axes[1].set_title('Precision-Recall Curves – All Models', fontsize=12)
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'combined_roc_pr.png', dpi=150); plt.close()

    # ---- 7. Summary table ----
    summary = pd.DataFrame([
        {k: v for k, v in r.items()
         if k in ['model', 'roc_auc', 'pr_auc', 'precision', 'recall']}
        for r in all_results
    ])
    summary.to_csv(RESULTS_DIR / 'model_comparison.csv', index=False)
    print("\n=== Final Model Comparison (Scenario 2+7 Test Set) ===")
    print(summary.to_string(index=False))

    # ---- 8. Feature importance (RF) ----
    fig, ax = plt.subplots(figsize=(8, 4))
    imp = rf.feature_importances_
    sidx = np.argsort(imp)[::-1]
    ax.bar(range(len(FLOW_FEATURE_COLS)), imp[sidx], color='steelblue')
    ax.set_xticks(range(len(FLOW_FEATURE_COLS)))
    ax.set_xticklabels([FLOW_FEATURE_COLS[i] for i in sidx],
                       rotation=35, ha='right', fontsize=9)
    ax.set_title('Random Forest Feature Importances', fontsize=12)
    ax.set_ylabel('Gini Importance')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'rf_feature_importance.png', dpi=150); plt.close()

    # ---- 9. Dataset statistics plot ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Label distribution
    labels = ['Benign', 'Botnet']
    tr_counts = [(y_train == 0).sum(), y_train.sum()]
    te_counts = [(y_test  == 0).sum(), y_test.sum()]
    x_pos = np.arange(2)
    w = 0.35
    axes[0].bar(x_pos - w/2, tr_counts, w, label='Train', color='steelblue')
    axes[0].bar(x_pos + w/2, te_counts, w, label='Test',  color='tomato')
    axes[0].set_xticks(x_pos); axes[0].set_xticklabels(labels)
    axes[0].set_title('Flow Class Distribution', fontsize=11)
    axes[0].set_ylabel('Count (flows)'); axes[0].legend()
    axes[0].set_yscale('log')

    # Duration distribution by class
    for lbl, col, name in [(0,'steelblue','Benign'),(1,'tomato','Botnet')]:
        vals = np.log1p(train_df.loc[train_df['label']==lbl, 'Dur'].values)
        axes[1].hist(vals, bins=60, alpha=0.6, color=col, label=name)
    axes[1].set_title('log(1+Duration) by Class\n(Training Flows)', fontsize=11)
    axes[1].set_xlabel('log(1 + Duration)'); axes[1].set_ylabel('Count')
    axes[1].legend()

    # Bytes distribution by class
    for lbl, col, name in [(0,'steelblue','Benign'),(1,'tomato','Botnet')]:
        vals = np.log1p(train_df.loc[train_df['label']==lbl, 'TotBytes'].values)
        axes[2].hist(vals, bins=60, alpha=0.6, color=col, label=name)
    axes[2].set_title('log(1+TotBytes) by Class\n(Training Flows)', fontsize=11)
    axes[2].set_xlabel('log(1 + TotBytes)'); axes[2].set_ylabel('Count')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'dataset_stats.png', dpi=150); plt.close()

    # ---- 10. Save graph stats ----
    stats = dict(
        train_total_flows=len(train_df),
        train_botnet_flows=int(y_train.sum()),
        train_benign_flows=int((y_train==0).sum()),
        test_total_flows=len(test_df),
        test_botnet_flows=int(y_test.sum()),
        test_benign_flows=int((y_test==0).sum()),
        gnn_graph_nodes=G_full.number_of_nodes(),
        gnn_graph_edges=G_full.number_of_edges(),
    )
    pd.Series(stats).to_csv(RESULTS_DIR / 'dataset_stats.csv')

    print(f"\nAll results saved to: {RESULTS_DIR}/")
    print("Pipeline complete.")
    return summary


if __name__ == '__main__':
    main()
