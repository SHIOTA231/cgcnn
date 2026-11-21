"""Train an atom-score CGCNN from crystal-level property labels."""

import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset, random_split

from my_contribution import CGCNNContribution
from my_dataset import CIFDataset
from my_device import get_device


def read_ids(path):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.reader(stream))
    if not rows:
        return set()
    start = 1 if rows[0] and rows[0][0].strip().lower() in {"material_id", "id"} else 0
    return {row[0].strip() for row in rows[start:] if row and row[0].strip()}


class WithMaterialId(Dataset):
    def __init__(self, base, selected_rows):
        self.base = base
        self.selected_rows = selected_rows

    def __len__(self):
        return len(self.selected_rows)

    def __getitem__(self, index):
        row = self.selected_rows[index]
        graph, target = self.base[row]
        return graph, target, self.base.id_prop_data[row][0]


def collate_with_ids(items):
    atom_parts, distance_parts, edge_parts, crystal_atom_idx = [], [], [], []
    targets, ids = [], []
    base = 0
    for (atom_fea, u_fea, edge_idx), target, material_id in items:
        count = atom_fea.shape[0]
        atom_parts.append(atom_fea)
        distance_parts.append(u_fea)
        edge_parts.append(edge_idx + base)
        crystal_atom_idx.append(torch.arange(base, base + count))
        targets.append(target)
        ids.append(material_id)
        base += count
    return (
        torch.cat(atom_parts), torch.cat(distance_parts), torch.cat(edge_parts, dim=1),
        crystal_atom_idx, torch.stack(targets), ids,
    )


def main():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Train a CGCNN whose crystal output is the mean atom score"
    )
    parser.add_argument("--data_dir", required=True, help="例: data/regression/bulk_modulus")
    parser.add_argument("--property", default=None, help="物性名（省略時はdata_dirの末尾）")
    parser.add_argument("--train_ids", default=None,
                        help="任意の材料ID CSV。特定構造族だけで学習する場合に指定")
    parser.add_argument("--target_transform", choices=["auto", "none", "ln"], default="auto")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir).expanduser()
    if not data_dir.is_absolute():
        data_dir = project_dir / data_dir
    property_name = args.property or data_dir.name
    transform = args.target_transform
    if transform == "auto":
        transform = "ln" if property_name in {"bulk_modulus", "shear_modulus"} else "none"
    use_ln = transform == "ln"
    device = get_device(args.device)
    dataset = CIFDataset(str(data_dir))

    selected_ids = None
    if args.train_ids:
        ids_path = Path(args.train_ids).expanduser()
        if not ids_path.is_absolute():
            ids_path = project_dir / ids_path
        selected_ids = read_ids(ids_path)
    selected_rows = []
    for row_index, row in enumerate(dataset.id_prop_data):
        material_id, raw_value = row
        value = float(raw_value)
        if selected_ids is not None and material_id not in selected_ids:
            continue
        if use_ln and value <= 0:
            continue
        selected_rows.append(row_index)
    if len(selected_rows) < 3:
        raise ValueError("学習・検証・テストに分割できる有効なデータが3件未満です。")

    train_n = int(0.8 * len(selected_rows))
    val_n = int(0.1 * len(selected_rows))
    test_n = len(selected_rows) - train_n - val_n
    if min(train_n, val_n, test_n) < 1:
        raise ValueError("各分割に少なくとも1件必要です。")
    split = random_split(
        range(len(selected_rows)), [train_n, val_n, test_n],
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_rows = [selected_rows[i] for i in split[0].indices]
    train_values = torch.tensor(
        [float(dataset.id_prop_data[i][1]) for i in train_rows], dtype=torch.float32
    )
    if use_ln:
        train_values = torch.log(train_values)
    target_mean = train_values.mean().item()
    target_std = train_values.std(unbiased=False).item()
    if not torch.isfinite(torch.tensor(target_std)) or target_std == 0:
        raise ValueError("訓練ターゲットの標準偏差が不正です。")

    wrapped = WithMaterialId(dataset, selected_rows)
    loaders = [
        DataLoader(Subset(wrapped, part.indices), batch_size=args.batch_size,
                   shuffle=(i == 0), collate_fn=collate_with_ids)
        for i, part in enumerate(split)
    ]
    train_loader, val_loader, test_loader = loaders
    model = CGCNNContribution().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    save_dir = data_dir / "contribution_model"
    save_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = save_dir / "model_best.pth"
    best_val = float("inf")

    def transform_target(target):
        target = torch.log(target) if use_ln else target
        return (target - target_mean) / target_std

    print(f"物性: {property_name} | target transform: {transform} | device: {device}")
    print(f"対象: {len(selected_rows)} (train {train_n}, val {val_n}, test {test_n})")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_total = 0.0
        for atom_fea, u_fea, edge_idx, atom_idx, target, _ids in train_loader:
            atom_fea, u_fea, edge_idx = atom_fea.to(device), u_fea.to(device), edge_idx.to(device)
            atom_idx = [idx.to(device) for idx in atom_idx]
            target = transform_target(target.to(device))
            optimizer.zero_grad()
            prediction, _ = model(atom_fea, u_fea, edge_idx, atom_idx)
            loss = criterion(prediction, target)
            loss.backward()
            optimizer.step()
            train_total += loss.item() * len(target)

        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for atom_fea, u_fea, edge_idx, atom_idx, target, _ids in val_loader:
                atom_fea, u_fea, edge_idx = atom_fea.to(device), u_fea.to(device), edge_idx.to(device)
                atom_idx = [idx.to(device) for idx in atom_idx]
                prediction, _ = model(atom_fea, u_fea, edge_idx, atom_idx)
                val_total += criterion(prediction, transform_target(target.to(device))).item() * len(target)
        train_loss, val_loss = train_total / train_n, val_total / val_n
        print(f"Epoch [{epoch:03d}/{args.epochs}] | Train MSE: {train_loss:.5f} | Val MSE: {val_loss:.5f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "state_dict": model.state_dict(), "property_name": property_name,
                "target_transform": transform, "target_mean": target_mean,
                "target_std": target_std, "orig_D_v": 92, "D_u": 41,
                "D_v": 64, "t_conv": 3, "seed": args.seed,
            }, checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    test_sq, test_abs, test_count = 0.0, 0.0, 0
    with torch.no_grad():
        for atom_fea, u_fea, edge_idx, atom_idx, target, _ids in test_loader:
            atom_fea, u_fea, edge_idx = atom_fea.to(device), u_fea.to(device), edge_idx.to(device)
            atom_idx = [idx.to(device) for idx in atom_idx]
            raw = target.to(device)
            prediction_z, _ = model(atom_fea, u_fea, edge_idx, atom_idx)
            target_z = transform_target(raw)
            prediction_t = prediction_z * target_std + target_mean
            target_t = torch.log(raw) if use_ln else raw
            if use_ln:
                prediction_t, target_t = torch.exp(prediction_t), raw
            test_sq += torch.sum((prediction_z - target_z) ** 2).item()
            test_abs += torch.sum(torch.abs(prediction_t - target_t)).item()
            test_count += len(raw)
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Test standardized MSE: {test_sq / test_count:.5f}")
    print(f"Test MAE in original units: {test_abs / test_count:.5f}")


if __name__ == "__main__":
    main()
