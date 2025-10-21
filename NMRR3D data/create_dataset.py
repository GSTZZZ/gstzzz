import torch
import json
import numpy as np
from pathlib import Path
from Bio.PDB import PDBParser
import sys

try:
    from torch_geometric.data import Data
    USE_PYG = True
except ImportError:
    print("未检测到 torch_geometric")
    USE_PYG = False

try:
    sys.path.append('/root/csmotif-RNA-main')
    from tools.bctab import BCTab
    HAVE_BCTAB = True
except Exception as e:
    print(f" 无法导入 BCTab: {e}")
    HAVE_BCTAB = False



def onehot_base(b):
    """将碱基转为 one-hot"""
    b = b.upper()
    if b == 'A':
        return [1, 0, 0, 0]
    elif b == 'U':
        return [0, 1, 0, 0]
    elif b == 'G':
        return [0, 0, 1, 0]
    elif b == 'C':
        return [0, 0, 0, 1]
    else:
        return [0, 0, 0, 0]


def get_C1_coord(residue):
    for name in ["C1'", "C1*", "C1"]:
        if name in residue:
            return residue[name].get_coord()
    return None



def load_nh_cs_dataset(nh_cs_path='/root/csmotif-RNA-main/tools/NH.cs'):
    print("\n[1/4] 加载并展开 NH.cs 数据...")
    nh_path = Path(nh_cs_path)
    if not nh_path.exists():
        raise FileNotFoundError(f"NH.cs 文件不存在: {nh_path}")

    if HAVE_BCTAB:
        CS_db = BCTab(str(nh_path))
        nh_patterns = CS_db.NH
    else:
        nh_patterns = {}
        with open(nh_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                pattern, n_shift, h_shift = parts[0], float(parts[1]), float(parts[2])
                nh_patterns[pattern] = (n_shift, h_shift)

    dataset = []

    for pattern, (N_shift, H_shift) in nh_patterns.items():
        pairs = pattern.split('-')
        if len(pairs) != 3:
            continue

        # 展开成单碱基序列，如 "UA-UG-GU" → ['U','A','U','G','G','U']
        bases = []
        for bp in pairs:
            bases.extend(list(bp))
        n = len(bases)
        if n == 0:
            continue

        # 节点特征
        x_list = []
        for i, b in enumerate(bases):
            pos = i / (n - 1) if n > 1 else 0.0
            x_list.append(onehot_base(b) + [pos])
        x = torch.tensor(x_list, dtype=torch.float)

        # 边（序列连接）
        edges = [[i, i + 1] for i in range(n - 1)] + [[i + 1, i] for i in range(n - 1)]
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor([[1.0, 0.0]] * len(edges), dtype=torch.float)

        # 标签（中间节点）
        mid = n // 2
        y = torch.zeros(n, dtype=torch.float)
        y_mask = torch.zeros(n, dtype=torch.bool)
        y[mid] = float(H_shift)
        y_mask[mid] = True

        data = dict(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, y_mask=y_mask,
                    source='NH.cs', pattern=pattern)
        if USE_PYG:
            data = Data(**data)

        dataset.append(data)

    print(f" NH.cs 样本: {len(dataset)}")
    return dataset



def build_graph_from_pdb(pdb_path, shifts_data):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('RNA', pdb_path)

    residues = []
    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.id[0] == ' ':
                    resname = residue.resname.strip().upper()
                    if resname in ['A', 'U', 'G', 'C']:
                        residues.append({'residue': residue, 'resnum': residue.id[1],
                                         'base': resname, 'chain': chain.id})

    n_residues = len(residues)
    if n_residues == 0:
        return None

    # 节点特征
    node_features = []
    for i, res in enumerate(residues):
        base_enc = onehot_base(res['base'])
        pos = i / max(1, n_residues - 1)
        node_features.append(base_enc + [pos])

    # 边：序列连接 + 空间邻近
    edges, attrs = [], []
    for i in range(n_residues - 1):
        edges += [[i, i + 1], [i + 1, i]]
        attrs += [[1.0, 0.0], [1.0, 0.0]]

    for i in range(n_residues):
        for j in range(i + 1, n_residues):
            c1_1, c1_2 = get_C1_coord(residues[i]['residue']), get_C1_coord(residues[j]['residue'])
            if c1_1 is None or c1_2 is None:
                continue
            dist = np.linalg.norm(c1_1 - c1_2)
            if dist < 8.0: 
                edges += [[i, j], [j, i]]
                attrs += [[0.0, 1.0], [0.0, 1.0]]

    x = torch.tensor(node_features, dtype=torch.float)
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(attrs, dtype=torch.float)

    # 标签
    y = torch.zeros(n_residues, dtype=torch.float)
    y_mask = torch.zeros(n_residues, dtype=torch.bool)
    resnum_to_idx = {r['resnum']: idx for idx, r in enumerate(residues)}

    for resnum_str, shift in shifts_data.items():
        try:
            resnum = int(resnum_str)
            if resnum in resnum_to_idx:
                idx = resnum_to_idx[resnum]
                if residues[idx]['base'] == shift['base']:
                    y[idx] = shift['H']
                    y_mask[idx] = True
        except:
            continue

    data = dict(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, y_mask=y_mask,
                source='PDB', pdb_name=Path(pdb_path).stem)
    return Data(**data) if USE_PYG else data



def load_pdb_dataset(pdb_dir='pdbs_processed_new'):
    print("\n[2/4] 加载 PDB 数据集...")
    pdb_dir = Path(pdb_dir)
    shifts_files = sorted(pdb_dir.glob('*.shifts.json'))
    print(f"找到 {len(shifts_files)} 个 .json 文件")

    dataset, total_labels = [], 0

    for i, fpath in enumerate(shifts_files, 1):
        pdb_name = fpath.name.split('.shifts')[0]
        pdb_file = Path('pdbs') / f"{pdb_name}.pdb"
        if not pdb_file.exists():
            pdb_file = Path('pdbs_processed_new') / f"{pdb_name}.pdb"
        if not pdb_file.exists():
            continue
        with open(fpath, 'r') as f:
            shifts = json.load(f)
        if not shifts:
            continue

        try:
            data = build_graph_from_pdb(str(pdb_file), shifts)
            if data:
                dataset.append(data)
                total_labels += int(data['y_mask'].sum()) if not USE_PYG else int(data.y_mask.sum())
        except Exception as e:
            print(f"  {pdb_name}: {e}")

        if i % 50 == 0:
            print(f"  进度: {i}/{len(shifts_files)}")

    print(f" PDB 样本: {len(dataset)} (标签总数 {total_labels})")
    return dataset

# 特征对齐

def align_features(dataset, node_dim=5, edge_dim=2):
    print("\n[3/4] 对齐特征维度...")
    aligned = []
    for data in dataset:
        x = data.x if USE_PYG else data['x']
        edge_attr = data.edge_attr if USE_PYG else data['edge_attr']

        # 节点维度
        if x.shape[1] < node_dim:
            pad = torch.zeros((x.shape[0], node_dim - x.shape[1]))
            x = torch.cat([x, pad], 1)
        elif x.shape[1] > node_dim:
            x = x[:, :node_dim]

        # 边维度
        if edge_attr.shape[1] < edge_dim:
            pad = torch.zeros((edge_attr.shape[0], edge_dim - edge_attr.shape[1]))
            edge_attr = torch.cat([edge_attr, pad], 1)
        elif edge_attr.shape[1] > edge_dim:
            edge_attr = edge_attr[:, :edge_dim]

        if USE_PYG:
            data.x, data.edge_attr = x, edge_attr
            aligned.append(data)
        else:
            data['x'], data['edge_attr'] = x, edge_attr
            aligned.append(data)

    print(f" 对齐完成，共 {len(aligned)} 个样本")
    return aligned

# 主函数

def main():
    print("=" * 80)
    print("创建最终融合数据集：NH.cs + PDB")
    print("=" * 80)

    nh_data = load_nh_cs_dataset()
    pdb_data = load_pdb_dataset()
    merged = nh_data + pdb_data

    final_dataset = align_features(merged, node_dim=5, edge_dim=2)

    # 统计标签分布
    all_labels = []
    for d in final_dataset:
        y = d.y if USE_PYG else d['y']
        y_mask = d.y_mask if USE_PYG else d['y_mask']
        all_labels.extend(y[y_mask].numpy())
    all_labels = np.array(all_labels)
    label_min, label_max = float(all_labels.min()), float(all_labels.max())
    label_mean, label_std = float(all_labels.mean()), float(all_labels.std())

    # 保存
    torch.save(final_dataset, 'final_merged_dataset_rnafold.pt')
    meta = dict(
        total_samples=len(final_dataset),
        nh_samples=len(nh_data),
        pdb_samples=len(pdb_data),
        label_range=[label_min, label_max],
        label_mean=label_mean,
        label_std=label_std,
        node_dim=5,
        edge_dim=2,
        use_pyg=USE_PYG,
        data_source='RNAfold_predicted_structures'
    )
    with open('final_dataset_rnafold_metadata.json', 'w') as f:
        json.dump(meta, f, indent=2)

    print("\n✓ 数据集已保存：final_merged_dataset_rnafold.pt")
    print("✓ 元数据已保存：final_dataset_rnafold_metadata.json")
    print(f"标签范围: {label_min:.2f} - {label_max:.2f} ppm, 均值 {label_mean:.2f} ± {label_std:.2f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
