"""
parse_data.py
Parse CTU-13 .binetflow files.
Provides:
  - Flow-level feature extraction for ML baselines
  - Graph construction (node features + adjacency) for GNN
"""

import pandas as pd
import numpy as np
import networkx as nx

# Protocol encoding
PROTO_MAP = {'tcp': 0, 'udp': 1, 'icmp': 2, 'igmp': 3, 'arp': 4}


def load_binetflow(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, low_memory=False)
    df.columns = df.columns.str.strip()
    return df


def parse_label(s) -> int:
    return 1 if (not pd.isna(s) and 'Botnet' in str(s)) else 0


def extract_flow_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract per-flow features for ML baseline classifiers.
    Returns a clean DataFrame with numeric features + binary label.
    """
    df = df.dropna(subset=['SrcAddr', 'DstAddr']).copy()
    df['label'] = df['Label'].apply(parse_label)

    for col in ['TotBytes', 'SrcBytes', 'TotPkts', 'Dur']:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    df['DstBytes']  = (df['TotBytes'] - df['SrcBytes']).clip(lower=0)
    df['ByteRatio'] = df['SrcBytes'] / (df['TotBytes'] + 1e-9)
    df['proto_enc'] = df['Proto'].str.lower().map(PROTO_MAP).fillna(5).astype(int)

    # Source/Dest port numeric
    df['Sport_n'] = pd.to_numeric(df['Sport'], errors='coerce').fillna(0)
    df['Dport_n'] = pd.to_numeric(df['Dport'], errors='coerce').fillna(0)
    df['port_diff'] = (df['Sport_n'] - df['Dport_n']).abs()

    # Packets per second
    df['pkt_rate'] = df['TotPkts'] / (df['Dur'] + 1e-9)
    df['byte_rate'] = df['TotBytes'] / (df['Dur'] + 1e-9)

    FLOW_FEATURES = [
        'Dur', 'TotBytes', 'SrcBytes', 'DstBytes', 'TotPkts',
        'ByteRatio', 'proto_enc', 'Sport_n', 'Dport_n', 'port_diff',
        'pkt_rate', 'byte_rate',
    ]
    out = df[FLOW_FEATURES + ['label', 'SrcAddr', 'DstAddr']].copy()
    return out.reset_index(drop=True)


def construct_graph(df: pd.DataFrame, scenario_id: int = 0):
    """
    Build a directed communication graph + node features from NetFlow.
    Returns:
        G        : networkx DiGraph
        node_df  : per-node feature DataFrame indexed by IP
        botnet_ips: set of IPs that are sources of botnet flows
    """
    df = df.dropna(subset=['SrcAddr', 'DstAddr']).copy()
    df['is_botnet'] = df['Label'].apply(parse_label)

    for col in ['TotBytes', 'SrcBytes', 'TotPkts', 'Dur']:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    df['DstBytes'] = (df['TotBytes'] - df['SrcBytes']).clip(lower=0)

    botnet_ips = set(df.loc[df['is_botnet'] == 1, 'SrcAddr'].unique())

    src_stats = df.groupby('SrcAddr').agg(
        out_degree=('DstAddr', 'count'),
        src_bytes_sent=('SrcBytes', 'sum'),
        src_pkts_sent=('TotPkts', 'sum'),
        unique_dst=('DstAddr', 'nunique'),
        src_flow_dur=('Dur', 'sum'),
    ).rename_axis('ip')

    dst_stats = df.groupby('DstAddr').agg(
        in_degree=('SrcAddr', 'count'),
        bytes_received=('DstBytes', 'sum'),
        pkts_received=('TotPkts', 'sum'),
        unique_src=('SrcAddr', 'nunique'),
    ).rename_axis('ip')

    node_df = src_stats.join(dst_stats, how='outer').fillna(0)
    node_df['label'] = node_df.index.map(lambda ip: 1 if ip in botnet_ips else 0)
    node_df['scenario'] = scenario_id

    G = nx.DiGraph()
    G.add_nodes_from(node_df.index.tolist())
    for src, dst, tb, tp, dur in zip(df['SrcAddr'], df['DstAddr'],
                                      df['TotBytes'], df['TotPkts'], df['Dur']):
        G.add_edge(src, dst, weight=tb, pkts=tp, dur=dur)

    return G, node_df, botnet_ips
