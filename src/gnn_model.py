"""
gnn_model.py
Graph-augmented flow classifier using a custom GraphSAGE implementation.

torch_scatter / torch_sparse are avoided due to version incompatibility.
GraphSAGE mean aggregation is implemented using dense scatter operations.

Architecture:
  1. Build an IP communication graph from training flows
  2. Run GraphSAGE (2-layer) message passing → node embeddings
  3. For each flow, concatenate SrcIP and DstIP embeddings
  4. Linear classifier on concatenated embedding → botnet / benign
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
import pandas as pd
from sklearn.preprocessing import StandardScaler


NODE_FEATURE_COLS = [
    'out_degree', 'in_degree',
    'src_bytes_sent', 'bytes_received',
    'src_pkts_sent', 'pkts_received',
    'unique_dst', 'unique_src',
    'src_flow_dur',
]


# ------------------------------------------------------------------ #
# Custom GraphSAGE without torch_scatter                              #
# ------------------------------------------------------------------ #

class SAGEConvManual(nn.Module):
    """
    GraphSAGE convolution (mean aggregation).
    h_v = W * CONCAT(h_v, MEAN_{u in N(v)} h_u)
    Implemented without torch_scatter by using sparse matrix multiplication.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.lin = nn.Linear(in_channels * 2, out_channels, bias=True)

    def forward(self, x, adj_norm):
        """
        x        : [N, in_channels]  node features
        adj_norm : [N, N] sparse or dense row-normalized adjacency (mean agg)
        """
        # Neighbor mean aggregation via sparse mat-mul
        agg = torch.sparse.mm(adj_norm, x)   # [N, in_channels]
        out = self.lin(torch.cat([x, agg], dim=1))
        return out


class GraphSAGENet(nn.Module):
    def __init__(self, in_channels, hidden_channels, dropout=0.3):
        super().__init__()
        self.conv1 = SAGEConvManual(in_channels, hidden_channels)
        self.conv2 = SAGEConvManual(hidden_channels, hidden_channels)
        self.dropout = dropout

    def forward(self, x, adj_norm):
        x = self.conv1(x, adj_norm)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, adj_norm)
        x = F.relu(x)
        return x


class FlowClassifier(nn.Module):
    """GraphSAGE encoder + flow-level MLP classifier."""
    def __init__(self, in_channels, hidden_channels, dropout=0.3):
        super().__init__()
        self.encoder = GraphSAGENet(in_channels, hidden_channels, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 2),
        )

    def forward(self, x, adj_norm, flow_src_idx, flow_dst_idx):
        node_emb = self.encoder(x, adj_norm)
        src_emb  = node_emb[flow_src_idx]
        dst_emb  = node_emb[flow_dst_idx]
        flow_emb = torch.cat([src_emb, dst_emb], dim=1)
        return self.classifier(flow_emb)


def build_adj_norm(edge_index: torch.Tensor, n_nodes: int,
                   device='cpu') -> torch.sparse.Tensor:
    """
    Build row-normalized sparse adjacency matrix for mean aggregation.
    A_norm[i,j] = 1 / deg(i)  if edge j->i exists, else 0.
    """
    if edge_index.shape[1] == 0:
        # No edges: return identity-like diagonal (self-loop)
        indices = torch.arange(n_nodes, device=device).unsqueeze(0).repeat(2, 1)
        values  = torch.ones(n_nodes, device=device)
        return torch.sparse_coo_tensor(indices, values, (n_nodes, n_nodes)).coalesce()

    row = edge_index[1]  # destination (aggregating from neighbors)
    col = edge_index[0]  # source

    # Count in-degree per destination
    deg = torch.zeros(n_nodes, device=device)
    deg.scatter_add_(0, row, torch.ones(len(row), device=device))
    deg_inv = 1.0 / deg.clamp(min=1.0)

    # Weight each entry by 1/deg(dst)
    values = deg_inv[row]

    adj = torch.sparse_coo_tensor(
        torch.stack([row, col]), values, (n_nodes, n_nodes)
    ).coalesce()
    return adj


def build_graph_data(node_df: pd.DataFrame, G,
                     flow_df: pd.DataFrame,
                     scaler: StandardScaler = None):
    """
    Build tensors for GNN training/evaluation.

    Returns:
        x          : node feature tensor [N, F]
        adj_norm   : sparse adjacency [N, N]
        flow_src   : LongTensor [M] source node index per flow
        flow_dst   : LongTensor [M] dest node index per flow
        flow_labels: LongTensor [M]
        scaler     : fitted StandardScaler
        node_to_idx: dict IP → int
    """
    nodes = list(node_df.index)
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    N = len(nodes)

    # Node features
    X = node_df[NODE_FEATURE_COLS].values.astype(np.float32)
    if scaler is None:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    else:
        X = scaler.transform(X)
    x = torch.tensor(X, dtype=torch.float)

    # Edge index
    edge_src, edge_dst = [], []
    for u, v in G.edges():
        if u in node_to_idx and v in node_to_idx:
            edge_src.append(node_to_idx[u])
            edge_dst.append(node_to_idx[v])

    if edge_src:
        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)

    # Flow tensors
    valid_mask = (flow_df['SrcAddr'].isin(node_to_idx) &
                  flow_df['DstAddr'].isin(node_to_idx))
    valid_flows = flow_df[valid_mask].reset_index(drop=True)

    flow_src_idx = torch.tensor(
        [node_to_idx[ip] for ip in valid_flows['SrcAddr']], dtype=torch.long)
    flow_dst_idx = torch.tensor(
        [node_to_idx[ip] for ip in valid_flows['DstAddr']], dtype=torch.long)
    flow_labels = torch.tensor(valid_flows['label'].values, dtype=torch.long)

    return x, edge_index, N, flow_src_idx, flow_dst_idx, flow_labels, scaler, node_to_idx


def train_flow_gnn(x, edge_index, n_nodes,
                   flow_src, flow_dst, flow_labels,
                   hidden=64, epochs=80, lr=0.003,
                   class_weight=None, device='cpu', batch_size=4096):
    """Train FlowClassifier."""
    adj_norm = build_adj_norm(edge_index, n_nodes, device=device)
    x = x.to(device)
    flow_src   = flow_src.to(device)
    flow_dst   = flow_dst.to(device)
    flow_labels = flow_labels.to(device)

    model = FlowClassifier(
        in_channels=x.shape[1],
        hidden_channels=hidden,
        dropout=0.3,
    ).to(device)

    if class_weight is not None:
        w = torch.tensor(class_weight, dtype=torch.float).to(device)
    else:
        w = None
    criterion = nn.CrossEntropyLoss(weight=w)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    n_flows  = len(flow_labels)
    n_batches = max(1, n_flows // batch_size)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_flows, device=device)
        total_loss = 0.0
        for b in range(n_batches):
            idx = perm[b * batch_size: (b + 1) * batch_size]
            optimizer.zero_grad()
            logits = model(x, adj_norm, flow_src[idx], flow_dst[idx])
            loss   = criterion(logits, flow_labels[idx])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if epoch % 20 == 0:
            print(f"  Epoch {epoch:3d}/{epochs} | loss={total_loss/n_batches:.4f}")

    return model


def eval_flow_gnn(name, model, x, adj_norm, flow_src, flow_dst, flow_labels,
                  device='cpu', results_dir='../results'):
    model.eval()
    x     = x.to(device)
    adj_norm = adj_norm.to(device)
    flow_src = flow_src.to(device)
    flow_dst = flow_dst.to(device)

    batch_size = 8192
    n = len(flow_src)
    all_probs = []

    with torch.no_grad():
        for i in range(0, n, batch_size):
            logits = model(x, adj_norm,
                           flow_src[i:i+batch_size],
                           flow_dst[i:i+batch_size])
            probs = torch.softmax(logits, dim=1)[:, 1]
            all_probs.append(probs.cpu())

    y_prob = torch.cat(all_probs).numpy()
    y_test = flow_labels.numpy()

    # Use Youden's J optimal threshold (maximizes TPR - FPR)
    fpr_tmp, tpr_tmp, thresh_tmp = roc_curve(y_test, y_prob)
    j_scores = tpr_tmp - fpr_tmp
    opt_thresh = float(thresh_tmp[np.argmax(j_scores)])
    opt_thresh = max(0.01, min(0.99, opt_thresh))  # clamp to reasonable range
    y_pred = (y_prob >= opt_thresh).astype(int)
    print(f"  Optimal threshold (Youden J): {opt_thresh:.4f}")

    roc_auc = roc_auc_score(y_test, y_prob)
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

    rd  = Path(results_dir)
    rd.mkdir(exist_ok=True)
    tag = name.lower().replace(' ', '_')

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
                fpr=fpr, tpr=tpr, prec_curve=prec_c, rec_curve=rec_c, y_prob=y_prob)
