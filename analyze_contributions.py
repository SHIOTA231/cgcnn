"""Export per-atom and optional per-site scores from a contribution CGCNN."""

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from pymatgen.core import Structure

from my_contribution import CGCNNContribution
from my_dataset import CIFStructureDataset, collate_cif_fn
from my_device import get_device


def read_material_ids(path):
    """Read IDs from either id_prop.csv or a one-column candidate-ID CSV."""
    if path is None:
        return None
    with open(path, newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.reader(stream))
    if not rows:
        return []
    first = rows[0][0].strip().lower() if rows[0] else ""
    start = 1 if first in {"material_id", "id"} else 0
    return list(dict.fromkeys(
        row[0].strip()
        for row in rows[start:]
        if row and row[0].strip()
    ))


def read_site_labels(path):
    if path is None:
        return {}
    labels = {}
    with open(path, newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            material_id = row["material_id"].strip()
            site_index = int(row["site_index"])
            site_label = row["site_label"].strip()
            if not material_id or not site_label:
                raise ValueError("site_labelsには material_id/site_index/site_label が必要です。")
            key = (material_id, site_index)
            if key in labels:
                raise ValueError(f"サイトラベルが重複しています: {key}")
            labels[key] = site_label
    return labels


def main():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Export atom scores and site aggregates")
    parser.add_argument("--model", required=True, help="model_best.pth")
    parser.add_argument("--cif_dir", required=True, help="分析するCIFフォルダ")
    parser.add_argument("--material_ids", default=None,
                        help="対象ID CSV。id_prop.csvまたは候補ID CSV。省略時はCIFフォルダ内の全CIF")
    parser.add_argument("--site_labels", default=None,
                        help="任意CSV: material_id,site_index,site_label（site_indexはCIF内0始まり）")
    parser.add_argument("--output_dir", default="results/contributions")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    def resolve(value):
        path = Path(value).expanduser()
        return path if path.is_absolute() else project_dir / path

    model_path, cif_dir = resolve(args.model), resolve(args.cif_dir)
    output_dir = resolve(args.output_dir)
    if not model_path.is_file():
        raise FileNotFoundError(f"モデルがありません: {model_path}")
    device = get_device(args.device)
    checkpoint = torch.load(model_path, map_location=device)
    model = CGCNNContribution(
        orig_D_v=checkpoint["orig_D_v"], D_u=checkpoint["D_u"],
        D_v=checkpoint["D_v"], t_conv=checkpoint["t_conv"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    material_ids_path = resolve(args.material_ids) if args.material_ids else None
    material_ids = read_material_ids(material_ids_path)
    if material_ids is not None and not material_ids:
        raise ValueError(f"対象IDがありません: {material_ids_path}")
    dataset = CIFStructureDataset(cif_dir=cif_dir, material_ids=material_ids)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        collate_fn=collate_cif_fn)
    labels_path = resolve(args.site_labels) if args.site_labels else None
    labels = read_site_labels(labels_path)
    atom_rows, aggregate = [], {}

    with torch.no_grad():
        for atom_fea, u_fea, edge_idx, atom_idx, ids in loader:
            atom_fea, u_fea, edge_idx = atom_fea.to(device), u_fea.to(device), edge_idx.to(device)
            atom_idx = [idx.to(device) for idx in atom_idx]
            prediction_z, atom_scores = model(atom_fea, u_fea, edge_idx, atom_idx)
            for batch_index, (material_id, indices) in enumerate(zip(ids, atom_idx)):
                structure = Structure.from_file(str(cif_dir / f"{material_id}.cif"))
                scores = atom_scores[indices].cpu().tolist()
                pred_t = prediction_z[batch_index, 0].item() * checkpoint["target_std"] + checkpoint["target_mean"]
                pred_value = float(torch.exp(torch.tensor(pred_t)).item()) if checkpoint["target_transform"] == "ln" else pred_t
                if len(structure) != len(scores):
                    raise ValueError(f"CIF atom count does not match graph for {material_id}")
                for site_index, (site, score) in enumerate(zip(structure, scores)):
                    role = labels.get((material_id, site_index), "unlabeled")
                    atom_rows.append((material_id, site_index, site.specie.symbol, role,
                                      f"{score:.9g}", f"{pred_value:.9g}"))
                    if role != "unlabeled":
                        aggregate.setdefault((material_id, role), []).append(score)

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "atom_contributions.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["material_id", "site_index", "element", "site_label",
                         "atom_score_standardized", "predicted_property_original_scale"])
        writer.writerows(atom_rows)
    with open(output_dir / "site_contributions.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["material_id", "site_label", "mean_atom_score_standardized", "atom_count"])
        for (material_id, role), scores in sorted(aggregate.items()):
            writer.writerow([material_id, role, sum(scores) / len(scores), len(scores)])
    print(f"物性: {checkpoint['property_name']} | device: {device}")
    print(f"分析対象: {len(dataset)} 件")
    print(f"原子スコア: {output_dir / 'atom_contributions.csv'}")
    print(f"サイト集計: {output_dir / 'site_contributions.csv'}")
    if not labels:
        print("サイトラベルCSVが未指定のため、サイト別集計はありません。原子ごとのスコアを出力しました。")


if __name__ == "__main__":
    main()
