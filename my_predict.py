import argparse
import csv
import math
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from my_cgcnn import CGConvNet
from my_dataset import CIFDataset, collate_fn
from my_device import get_device

def predict():
    parser = argparse.ArgumentParser(description='CGCNN prediction')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--data_dir', default='data/regression/bulk_modulus')
    parser.add_argument(
        '--model', default=None,
        help='モデルファイル。省略時は data_dir/best.pth、なければ my_best_model.pth',
    )
    parser.add_argument(
        '--config', default=None,
        help='調整結果の best_params.csv。未指定ならbulk_modulusの最新調整結果を探す',
    )
    parser.add_argument('--max-neighbors', type=int, default=None)
    parser.add_argument('--radius', type=float, default=None)
    parser.add_argument('--gaussian-step', type=float, default=None)
    args = parser.parse_args()
    device = get_device(args.device)
    project_dir = Path(__file__).resolve().parent

    data_dir = Path(args.data_dir).expanduser()
    if not data_dir.is_absolute():
        data_dir = project_dir / data_dir
    data_dir = data_dir.resolve()

    if args.model:
        model_path = Path(args.model).expanduser()
        if not model_path.is_absolute():
            model_path = project_dir / model_path
    else:
        model_path = data_dir / 'best.pth'
        if not model_path.is_file():
            model_path = data_dir / 'my_best_model.pth'
    model_path = model_path.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f'モデルファイルがありません: {model_path}')

    # 学習時のグラフ設定は現在のチェックポイントに保存されていないため、
    # best_params.csv またはコマンドライン引数から復元する。
    saved_config = {}
    if args.config:
        config_path = Path(args.config).expanduser()
        if not config_path.is_absolute():
            config_path = project_dir / config_path
        if not config_path.is_file():
            raise FileNotFoundError(f'設定CSVがありません: {config_path}')
    else:
        config_path = None
        if model_path.name == 'best.pth':
            history_dir = project_dir / 'history'
            candidates = sorted(
                history_dir.glob('bulk_modulus_tuning_*/best_params.csv'),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            ) if history_dir.is_dir() else []
            if candidates:
                config_path = candidates[0]

    if config_path is not None:
        with open(config_path, newline='', encoding='utf-8') as csv_file:
            rows = list(csv.DictReader(csv_file))
        if len(rows) != 1:
            raise ValueError(f'best_params.csv は1行の設定を想定しています: {config_path}')
        saved_config = rows[0]

    def config_int(name, explicit_value, default_value):
        value = explicit_value if explicit_value is not None else saved_config.get(name)
        return int(value) if value not in (None, '') else default_value

    def config_float(name, explicit_value, default_value):
        value = explicit_value if explicit_value is not None else saved_config.get(name)
        return float(value) if value not in (None, '') else default_value

    max_neighbors = config_int('max_neighbors', args.max_neighbors, 12)
    radius = config_float('radius', args.radius, 8.0)
    gaussian_step = config_float('gaussian_step', args.gaussian_step, 0.2)

    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
        target_mean = checkpoint.get('target_mean')
        target_std = checkpoint.get('target_std')
        target_transform = checkpoint.get('target_transform', 'none')
        task = checkpoint.get('task', 'regression')
        graph_config = checkpoint.get('graph_config', {})
    else:
        # 標準化情報のない旧形式の state_dict にも対応する。
        state_dict = checkpoint
        target_mean = None
        target_std = None
        target_transform = 'none'
        task = 'regression'
        graph_config = {}

    # Linear重みのshapeから、チェックポイントに記録されていないモデル寸法を復元する。
    try:
        embedding_weight = state_dict['embedding.weight']
        conv_to_fc_weight = state_dict['conv_to_fc.weight']
        fc_out_weight = state_dict['fc_out.weight']
    except (KeyError, TypeError) as error:
        raise ValueError('CGCNNのstate_dictに必要な重みがありません。') from error

    orig_D_v = int(embedding_weight.shape[1])
    D_v = int(embedding_weight.shape[0])
    hidden_fea_len = int(conv_to_fc_weight.shape[0])
    out_dim = int(fc_out_weight.shape[0])
    conv_indices = {
        int(key.split('.')[1])
        for key in state_dict
        if key.startswith('convs.') and len(key.split('.')) > 2 and key.split('.')[1].isdigit()
    }
    if not conv_indices:
        raise ValueError('畳み込み層の重みが見つかりません。')
    t_conv = max(conv_indices) + 1
    if 'convs.0.fc_f.weight' in state_dict:
        version = 'v5'
        D_u = int(state_dict['convs.0.fc_f.weight'].shape[1]) - 2 * D_v
    elif 'convs.0.fc_c.weight' in state_dict:
        version = 'v4'
        D_u = int(state_dict['convs.0.fc_c.weight'].shape[1]) - D_v
    else:
        raise ValueError('畳み込み方式を重みから判別できません。')
    hidden_indices = {
        int(key.split('.')[1])
        for key in state_dict
        if key.startswith('fcs.') and len(key.split('.')) > 2 and key.split('.')[1].isdigit()
    }
    L_hidden = max(hidden_indices) + 2 if hidden_indices else 1
    classification = task == 'classification' or out_dim > 1
    if classification:
        raise ValueError('この my_predict.py は回帰予測用です。分類モデルには使用できません。')
    if D_u <= 0:
        raise ValueError(f'距離特徴量の次元 D_u を復元できません: {D_u}')

    # 明示設定、checkpoint内設定、調整CSV、従来の標準値の順で採用する。
    max_neighbors = int(graph_config.get('max_neighbors', max_neighbors))
    radius = float(graph_config.get('radius', radius))
    gaussian_step = float(graph_config.get('gaussian_step', gaussian_step))
    if args.max_neighbors is not None:
        max_neighbors = args.max_neighbors
    if args.radius is not None:
        radius = args.radius
    if args.gaussian_step is not None:
        gaussian_step = args.gaussian_step

    expected_D_u = round(radius / gaussian_step) + 1
    if expected_D_u != D_u:
        raise ValueError(
            f'学習時と距離特徴量の設定が合いません: checkpoint D_u={D_u}, '
            f'現在の radius={radius}, gaussian_step={gaussian_step} からは '
            f'D_u={expected_D_u} になります。正しい best_params.csv を --config で指定してください。'
        )

    print(
        f'モデル構成: orig_D_v={orig_D_v}, D_u={D_u}, D_v={D_v}, '
        f't_conv={t_conv}, hidden_fea_len={hidden_fea_len}, '
        f'L_hidden={L_hidden}, out_dim={out_dim}, version={version}'
    )
    print(
        f'グラフ設定: max_neighbors={max_neighbors}, radius={radius}, '
        f'gaussian_step={gaussian_step}'
    )

    # 予測対象の結晶グラフを、学習時と同じ近傍・距離設定で構築する。
    dataset = CIFDataset(
        data_dir=str(data_dir),
        max_num_nbr=max_neighbors,
        radius=radius,
        step=gaussian_step,
    )
    test_loader = DataLoader(
        dataset, batch_size=1, shuffle=False, collate_fn=collate_fn
    )

    # 復元した構成でモデルを作り、チェックポイントの重みを読み込む。
    model = CGConvNet(
        orig_D_v=orig_D_v,
        D_u=D_u,
        D_v=D_v,
        t_conv=t_conv,
        hidden_fea_len=hidden_fea_len,
        L_hidden=L_hidden,
        out_dim=out_dim,
        classification=False,
        version=version,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    print("=== CGCNN 物性予測（推論）開始 ===\n")

    # 3. 評価モード（勾配不要）で予測を実行
    with torch.no_grad():
        for i, (
            atom_fea,
            u_fea,
            edge_idx,
            crystal_atom_idx,
            target,
        ) in enumerate(test_loader):
            atom_fea = atom_fea.to(device)
            u_fea = u_fea.to(device)
            edge_idx = edge_idx.to(device)
            crystal_atom_idx = [idx.to(device) for idx in crystal_atom_idx]

            # 順伝播（手動計算した重みを用いた予測）
            pred = model(atom_fea, u_fea, edge_idx, crystal_atom_idx)

            # 結果の抽出
            crys_id = dataset.id_prop_data[i][0]
            pred_val = pred.item()
            if target_mean is not None and target_std is not None:
                pred_val = pred_val * target_std + target_mean
                if target_transform == 'ln':
                    pred_val = math.exp(pred_val)
            true_val = target.item()
            error = abs(pred_val - true_val)

            print(
                f"[{i+1:02d}] CIF ID: {crys_id:<10} | 予測物性値: {pred_val:8.4f} | 実測値: {true_val:8.4f} | 誤差: {error:8.4f}"
            )

    print("\n推論処理が完了しました！")


if __name__ == '__main__':
    predict()
