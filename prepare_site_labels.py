"""Create per-material A/B/X labels by matching CIF sites to a reference CIF.

The current implementation deliberately requires the reference and target CIFs
to use the same number of sites in their cells. This prevents silently assigning
incorrect labels when a target is a supercell or uses a different conventional
cell. Such structures are written to the unmatched report for review.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

from pymatgen.analysis.structure_matcher import FrameworkComparator, StructureMatcher
from pymatgen.core import Structure


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate A/B/X site labels for structures in an extracted dataset"
    )
    parser.add_argument("--data-dir", default="data/regression/perovskite/bulk_modulus",
                        help="Directory containing the extracted id_prop.csv")
    parser.add_argument("--cifs-dir", default="data/cifs",
                        help="Directory containing <material_id>.cif files")
    parser.add_argument("--reference-cif", default="data/reference_structures/perovskite.cif",
                        help="Reference perovskite CIF whose site ordering is described by --reference-sites")
    parser.add_argument("--reference-sites", default="data/reference_structures/perovskite_sites.csv",
                        help="CSV with columns site_index,site_label; labels must be A, B, or X")
    parser.add_argument("--output", default="data/site_labels/perovskite/bulk_modulus_site_labels.csv",
                        help="Output CSV joined to atom scores using material_id and site_index")
    parser.add_argument("--unmatched-output", default="data/site_labels/perovskite/unmatched_materials.csv",
                        help="CSV report for missing CIFs or structures that could not be matched safely")
    parser.add_argument("--ltol", type=float, default=0.2)
    parser.add_argument("--stol", type=float, default=0.3)
    parser.add_argument("--angle-tol", type=float, default=5.0)
    return parser.parse_args()


def resolve(project_dir: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else project_dir / path


def read_material_ids(id_prop_path: Path) -> list[str]:
    ids = []
    with id_prop_path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.reader(stream):
            if not row or not row[0].strip():
                continue
            material_id = row[0].strip()
            if material_id.lower() in {"material_id", "id"}:
                continue
            ids.append(material_id)
    return ids


def read_reference_labels(path: Path, site_count: int) -> dict[int, str]:
    labels = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"site_index", "site_label"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} must have columns site_index,site_label")
        for row in reader:
            if not row.get("site_index", "").strip():
                continue
            index = int(row["site_index"])
            label = row["site_label"].strip().upper()
            if label not in {"A", "B", "X"}:
                raise ValueError(f"Invalid label {label!r} at reference site {index}; use A/B/X")
            if index in labels:
                raise ValueError(f"Reference site_index {index} appears more than once in {path}")
            labels[index] = label

    expected = set(range(site_count))
    if set(labels) != expected:
        missing = sorted(expected - set(labels))
        extra = sorted(set(labels) - expected)
        raise ValueError(
            f"Reference labels must cover indices 0..{site_count - 1}; "
            f"missing={missing}, out_of_range={extra}"
        )
    counts = Counter(labels.values())
    if not counts["A"] or counts["A"] != counts["B"] or counts["X"] != 3 * counts["A"]:
        raise ValueError(
            "Reference labels must have the perovskite A:B:X site ratio 1:1:3; "
            f"got A={counts['A']}, B={counts['B']}, X={counts['X']}"
        )
    return labels


def main():
    args = parse_args()
    project_dir = Path(__file__).resolve().parent
    data_dir = resolve(project_dir, args.data_dir)
    cif_dir = resolve(project_dir, args.cifs_dir)
    reference_cif = resolve(project_dir, args.reference_cif)
    reference_sites = resolve(project_dir, args.reference_sites)
    output_path = resolve(project_dir, args.output)
    unmatched_path = resolve(project_dir, args.unmatched_output)
    id_prop_path = data_dir / "id_prop.csv"

    for path in (id_prop_path, reference_cif, reference_sites):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file not found: {path}")

    reference = Structure.from_file(str(reference_cif))
    reference_labels = read_reference_labels(reference_sites, len(reference))
    material_ids = read_material_ids(id_prop_path)
    matcher = StructureMatcher(
        ltol=args.ltol,
        stol=args.stol,
        angle_tol=args.angle_tol,
        primitive_cell=False,
        scale=True,
        attempt_supercell=False,
        comparator=FrameworkComparator(),
    )

    output_rows = []
    unmatched_rows = []
    for material_id in material_ids:
        cif_path = cif_dir / f"{material_id}.cif"
        if not cif_path.is_file():
            unmatched_rows.append({"material_id": material_id, "reason": f"CIF not found: {cif_path}"})
            continue
        try:
            candidate = Structure.from_file(str(cif_path))
            if len(candidate) != len(reference):
                unmatched_rows.append({
                    "material_id": material_id,
                    "reason": (
                        f"site count differs (reference={len(reference)}, candidate={len(candidate)}); "
                        "check cell setting/supercell before assigning labels"
                    ),
                })
                continue
            transformation = matcher.get_transformation(reference, candidate)
            if transformation is None:
                unmatched_rows.append({
                    "material_id": material_id,
                    "reason": "structure did not match the reference within the selected tolerances",
                })
                continue
            _supercell_matrix, _translation, mapping = transformation
            if len(mapping) != len(reference) or any(index is None for index in mapping):
                unmatched_rows.append({
                    "material_id": material_id,
                    "reason": "matcher returned an incomplete site mapping",
                })
                continue
            if sorted(mapping) != list(range(len(candidate))):
                unmatched_rows.append({
                    "material_id": material_id,
                    "reason": "matcher mapping was not a one-to-one mapping of candidate sites",
                })
                continue

            # mapping[i] is the candidate CIF site corresponding to reference site i.
            for reference_index, candidate_index in enumerate(mapping):
                site = candidate[int(candidate_index)]
                output_rows.append({
                    "material_id": material_id,
                    "site_index": int(candidate_index),
                    "site_label": reference_labels[reference_index],
                    "element": site.species_string,
                    "frac_x": float(site.frac_coords[0]),
                    "frac_y": float(site.frac_coords[1]),
                    "frac_z": float(site.frac_coords[2]),
                    "reference_site_index": reference_index,
                })
        except Exception as exc:
            unmatched_rows.append({"material_id": material_id, "reason": f"{type(exc).__name__}: {exc}"})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    unmatched_path.parent.mkdir(parents=True, exist_ok=True)
    output_fields = [
        "material_id", "site_index", "site_label", "element",
        "frac_x", "frac_y", "frac_z", "reference_site_index",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(output_rows)
    with unmatched_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["material_id", "reason"])
        writer.writeheader()
        writer.writerows(unmatched_rows)

    matched_ids = len({row["material_id"] for row in output_rows})
    print(f"Extracted materials: {len(material_ids)}")
    print(f"Labeled materials: {matched_ids}")
    print(f"Unmatched materials: {len(unmatched_rows)}")
    print(f"Site labels: {output_path}")
    print(f"Unmatched report: {unmatched_path}")


if __name__ == "__main__":
    main()
