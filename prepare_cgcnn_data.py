# coding: utf-8
"""Prepare CGCNN property tables, optionally selecting structures by a reference CIF."""

import argparse
import csv
import json
import re
from pathlib import Path

import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure


TARGET_PROPERTIES = {
    "K_VRH": "bulk_modulus",
    "formation_energy_per_atom": "formation_energy",
    "band_gap": "band_gap",
    "energy_per_atom": "absolute_energy",
    "efermi": "fermi_energy",
    "G_VRH": "shear_modulus",
    "poisson_ratio": "poisson_ratio",
}

# K_VRH is in GPa. Zero and negative values are excluded.
K_VRH_MIN_GPA = 0.0
K_VRH_MAX_GPA = 1000.0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create CGCNN id_prop.csv files, optionally filtered by structure"      #python prepare_cgcnndata.py --helpで表示される説明文
    )
    parser.add_argument(
        "--csv", default="~/machine-learning.org/codes/pymatgen/df-all.csv",
        help="Materials and properties CSV (must include material_id and structure)",
    )
    parser.add_argument(
        "--id-list", default=None,
        help="Optional CSV containing material_id values to select from --csv",
    )
    parser.add_argument(
        "--structure-reference", default=None,
        help="Reference CIF; candidates are selected with anonymous StructureMatcher matching",
    )
    parser.add_argument(
        "--structure-name", default=None,
        help="Output folder label (defaults to the reference CIF filename)",
    )
    parser.add_argument(
        "--regression-dir", "--structure-output-dir", dest="regression_dir",
        default="data/regression",
        help="Root for property datasets (default: data/regression)",
    )
    parser.add_argument(
        "--candidate-dir", default="data/candidate_ids",                                    #構造が一致し、物性値が欠けている材料のID一覧を保存する場所
        help="Directory for IDs whose structure is present but property is missing",
    )
    parser.add_argument(
        "--cifs-dir", default="data/cifs",                                                  #CIFファイルの保存先ディレクトリ
        help="Shared directory for CIF files used by the training datasets",
    )
    parser.add_argument(
        "--candidates-only", action="store_true",                                           #候補ID一覧とCIFだけを作り、`id_prop.csv` は作成・更新しない。
        help="Write candidate ID lists and CIFs without changing id_prop.csv files",
    )
    parser.add_argument("--ltol", type=float, default=0.2,                                  #格子の長さの違いをどこまで許すか
                        help="StructureMatcher fractional lattice tolerance")
    parser.add_argument("--stol", type=float, default=0.3,                                  #格子内の原子位置の違いをどこまで許すか
                        help="StructureMatcher site tolerance")
    parser.add_argument("--angle-tol", type=float, default=5.0,                             #格子の角度の違いをどこまで許すか
                        help="StructureMatcher angle tolerance in degrees")
    return parser.parse_args()


def resolve_from_project(project_dir, value):                                               #プロジェクトディレクトリからの相対パスを解決する関数
    path = Path(value).expanduser()
    return path if path.is_absolute() else project_dir / path


def read_id_list(path):
    """Read IDs from either a material_id column or the first CSV column."""
    ids = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.reader(stream))
    if not rows:
        return ids
    first_value = rows[0][0].strip().lower() if rows[0] else ""
    start = 1 if first_value in {"material_id", "materialid", "id"} else 0
    for row in rows[start:]:
        if row and row[0].strip():
            ids.add(row[0].strip())
    return ids


def load_structure(row, cif_path):                                                          #cif_pathのファイルのrow行のmaterial_idの構造を読み込む関数
    # Prefer the CIF that CGCNN will consume so matching and training use the same structure.
    if cif_path.is_file():                                                                  #ファイルが存在するか
        return Structure.from_file(str(cif_path))                                           #structureを返す
    structure_data = row.get("structure")                                                   #ない場合は、rowの"structure"列の値を取得する
    if structure_data is not None and pd.notna(structure_data):
        try:
            return Structure.from_dict(json.loads(structure_data))                          #structure_dataはただのstrで、json.loads()でdictに変換して、Structure(pymatgen).from_dict()でstructureを返す。pymatgenで操作をできるようにする。
        except (TypeError, ValueError, json.JSONDecodeError):                               #型、値、JSONのデコードエラーが発生した場合は、構造を読み込めなかったことを示す。
            # No usable serialized structure is available.
            pass
    return None

#名前を整理している
def safe_name(name):
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())                                #A-Z, a-z, 0-9, _, ., -以外の文字を_に置換する。strip()で前後の空白を削除する。
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError("構造名に使える文字がありません。--structure-nameを指定してください。")
    return cleaned


def main():
    #コマンドライン引数を読み取って、今回使うファイルやフォルダのパスを準備する
    args = parse_args()
    project_dir = Path(__file__).resolve().parent                                           #resolveで絶対パス、.parentでそのファイルの親ディレクトリを返す
    csv_path = resolve_from_project(project_dir, args.csv)
    id_list_path = resolve_from_project(project_dir, args.id_list) if args.id_list else None
    cif_dir = resolve_from_project(project_dir, args.cifs_dir)
    candidate_dir = resolve_from_project(project_dir, args.candidate_dir)
    output_root = resolve_from_project(project_dir, args.regression_dir)
    cif_dir.mkdir(parents=True, exist_ok=True)                                              #ディレクトリ作成

    matcher = None
    structure_name = None
    if args.structure_reference:                                                            
        reference_path = resolve_from_project(project_dir, args.structure_reference)        
        if not reference_path.is_file():
            raise FileNotFoundError(f"基準構造ファイルがありません: {reference_path}")
        reference_structure = Structure.from_file(str(reference_path))
        matcher = StructureMatcher(
            ltol=args.ltol,
            stol=args.stol,
            angle_tol=args.angle_tol,
            primitive_cell=True,
            scale=True,
        )
        structure_name = safe_name(args.structure_name or reference_path.stem)
    elif args.structure_name:
        raise ValueError("--structure-name は --structure-reference と一緒に指定してください。")

    if not csv_path.is_file():
        raise FileNotFoundError(f"入力CSVがありません: {csv_path}")
    if id_list_path is not None and not id_list_path.is_file():
        raise FileNotFoundError(f"材料ID一覧CSVがありません: {id_list_path}")
    print(f"'{csv_path}' を読み込み中...")
    df = pd.read_csv(csv_path)
    required = {"material_id", "structure"}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(f"入力CSVに必要な列がありません: {', '.join(sorted(missing_columns))}")

    source_ids = df["material_id"].dropna().astype(str).str.strip()
    requested_ids = read_id_list(id_list_path) if id_list_path is not None else None
    missing_from_source = set()
    if requested_ids is not None:
        source_id_set = set(source_ids)
        missing_from_source = requested_ids - source_id_set
        df = df.loc[source_ids.isin(requested_ids)].copy()
        print(
            f"ID一覧: {len(requested_ids)}件 | マスターCSV内: {len(requested_ids) - len(missing_from_source)}件"
            f" | マスターCSVにないID: {len(missing_from_source)}件"
        )

    id_prop_dict = {prop: [] for prop in TARGET_PROPERTIES}
    candidate_id_dict = {prop: set(missing_from_source) for prop in TARGET_PROPERTIES}
    matched_ids = []
    structure_filter_enabled = matcher is not None
    print("構造の抽出と物性データの整理を開始します..." if structure_filter_enabled else
          "CIFファイルの抽出と物性データの整理を開始します...")

    for _, row in df.iterrows():                        #親.csvの材料を1行ずつ処理
        if pd.isna(row["material_id"]):
            continue
        material_id = str(row["material_id"]).strip()
        cif_path = cif_dir / f"{material_id}.cif"
        structure = load_structure(row, cif_path)           #構造を読み込む
        if structure is None:
            continue

        # Keep the project's shared CIF library available to both full and
        # structure-filtered CGCNN datasets.
        if not cif_path.exists():
            structure.to(fmt="cif", filename=str(cif_path))

        if matcher and not matcher.fit_anonymous(reference_structure, structure):       #基準構造と一致しなければcontinue
            continue            
        matched_ids.append(material_id)                                                 #一致すれば抽出対象

        for property_key in TARGET_PROPERTIES:
            if property_key not in df.columns:
                candidate_id_dict[property_key].add(material_id)
                continue
            value = row[property_key]
            if pd.isna(value):
                candidate_id_dict[property_key].add(material_id)
                continue
            if property_key == "K_VRH":
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                if not K_VRH_MIN_GPA < value <= K_VRH_MAX_GPA:
                    continue
            id_prop_dict[property_key].append([material_id, value])

    if structure_filter_enabled:
        if args.structure_reference:
            print(f"基準構造: {args.structure_reference}")
        print(f"構造名: {structure_name} | 一致した材料数: {len(matched_ids)}")

    if structure_filter_enabled and not matched_ids:
        raise ValueError(
            "対象CSVから有効な構造を1件も読み込めなかったため、出力ファイルを更新しませんでした。"
            "CSVのstructure列またはdata/cifs内のCIFを確認してください。"
        )
    output_scope = structure_name
    candidate_output = candidate_dir / output_scope if output_scope else candidate_dir
    candidate_output.mkdir(parents=True, exist_ok=True)
    for property_key, folder_name in TARGET_PROPERTIES.items():
        candidate_path = candidate_output / f"{folder_name}.csv"
        with open(candidate_path, "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["material_id"])
            writer.writerows([[material_id] for material_id in sorted(candidate_id_dict[property_key])])
        print(f"[{folder_name}] 候補ID: {len(candidate_id_dict[property_key])} -> {candidate_path}")

    if missing_from_source:
        missing_path = candidate_output / "ids_not_found_in_source.csv"
        with missing_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["material_id", "cif_exists"])
            writer.writerows([
                [material_id, (cif_dir / f"{material_id}.cif").is_file()]
                for material_id in sorted(missing_from_source)
            ])
        print(f"マスターCSVにないID一覧: {missing_path}")

    if args.candidates_only:
        print("候補IDとCIFを作成しました。id_prop.csv は変更していません。")
        return

    for property_key, folder_name in TARGET_PROPERTIES.items():
        output_dir = output_root / output_scope / folder_name if output_scope else output_root / folder_name
        output_dir.mkdir(parents=True, exist_ok=True)
        id_prop_path = output_dir / "id_prop.csv"
        with open(id_prop_path, "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerows(id_prop_dict[property_key])
        print(f"[{folder_name}] id_prop.csv: {len(id_prop_dict[property_key])} -> {id_prop_path}")

    print("データの準備が完了しました。")


if __name__ == "__main__":
    main()
