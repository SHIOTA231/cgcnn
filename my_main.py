import argparse
import csv
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split
# 自作モジュールから読み込む
from my_cgcnn import CGConvNet
from my_dataset import CIFDataset, collate_fn
from my_device import get_device
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

def train_model():
    parser = argparse.ArgumentParser(description='CGCNN Training')
    parser.add_argument('--task',default='regression',choices=['regression', 'classification'],help='タスクの種類',)
    parser.add_argument('--data-dir', default=None, help='データセットのパス')
    parser.add_argument('--batch-size', '--batch_size', dest='batch_size', type=int, default=2,
                        help='ミニバッチ内の結晶数 (default: 2)')
    parser.add_argument('--epochs', type=int, default=20,
                        help='学習エポック数 (default: 20)')
    parser.add_argument('--lr', type=float, default=0.005,
                        help='手動SGDの学習率 (default: 0.005)')
    parser.add_argument('--atom-feature-dim', '--D_v', dest='atom_feature_dim', type=int, default=64,
                        help='CGConv層の原子特徴量次元 D_v (default: 64)')
    parser.add_argument('--conv-layers', '--t-conv', dest='conv_layers', type=int, default=3,
                        help='CGConv層の数 (default: 3)')
    parser.add_argument('--hidden-dim', '--hidden-fea-len', dest='hidden_dim', type=int, default=128,
                        help='結晶全体を処理する隠れ層の幅 (default: 128)')
    parser.add_argument('--hidden-layers', '--L-hidden', dest='hidden_layers', type=int, default=1,
                        help='全結合隠れ層の数 (default: 1)')
    parser.add_argument('--version', choices=['v4', 'v5'], default='v5',
                        help='CGConvの方式 (default: v5)')
    parser.add_argument('--max-neighbors', '--max-num-nbr', dest='max_neighbors', type=int, default=12,
                        help='各原子に使う最大近傍数 (default: 12)')
    parser.add_argument('--radius', type=float, default=8.0,
                        help='近傍探索のカットオフ距離 Å (default: 8.0)')
    parser.add_argument('--gaussian-step', '--step', dest='gaussian_step', type=float, default=0.2,
                        help='距離ガウス展開の刻み Å (default: 0.2)')
    parser.add_argument('--grad-clip', type=float, default=1.0,
                        help='手動勾配の要素ごとの上限値。0以下なら無効 (default: 1.0)')
    parser.add_argument('--train-ratio', type=float, default=0.8,
                        help='訓練データの割合 (default: 0.8)')
    parser.add_argument('--val-ratio', type=float, default=0.1,
                        help='検証データの割合。残りをテストに使用 (default: 0.1)')
    parser.add_argument('--seed', type=int, default=42,
                        help='データ分割と学習順の乱数seed (default: 42)')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto',help='実行デバイス（autoはCUDAが使えればGPU、そうでなければCPU）',)
    parser.add_argument('--target-transform', choices=['auto', 'none', 'ln'], default='auto',help='回帰ターゲットの変換。autoはbulk_modulusで自然対数を使用',)
    parser.add_argument('--no-graph-cache', action='store_true',
                        help='CIFから作ったグラフのディスクキャッシュを無効にする')
    args = parser.parse_args()

    if args.batch_size < 1 or args.epochs < 1:
        parser.error('--batch-size と --epochs は1以上にしてください。')
    if args.lr <= 0:
        parser.error('--lr は0より大きい値にしてください。')
    if min(args.atom_feature_dim, args.conv_layers, args.hidden_dim, args.hidden_layers,
           args.max_neighbors) < 1:
        parser.error('特徴量次元、層数、近傍数は1以上にしてください。')
    if args.radius <= 0 or args.gaussian_step <= 0:
        parser.error('--radius と --gaussian-step は0より大きい値にしてください。')
    if args.train_ratio <= 0 or args.val_ratio <= 0 or args.train_ratio + args.val_ratio >= 1:
        parser.error('--train-ratio と --val-ratio は正の値で、合計が1未満になるようにしてください。')

    if args.task == 'regression':
        data_dir = (args.data_dir if args.data_dir else 'data/sample-regression')
        out_dim = 1  # 予測値は1つの連続数値
        #criterion = nn.L1Loss()  # 損失関数: MAE
        criterion = nn.MSELoss()  # 損失関数: MSE
    else:  # classification
        data_dir = (args.data_dir if args.data_dir else 'data/sample-classification')
        out_dim = 2  # 2クラス分類（例: 0 または 1）
        criterion = nn.NLLLoss()  # 損失関数: モデルが返す対数確率を使う負の対数尤度

    # 相対パスは、このスクリプトが置かれたフォルダ（srv〇〇）を基準にする
    if not os.path.isabs(data_dir):
        data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), data_dir)
    #
    if args.task == 'regression':
        if args.target_transform == 'auto':
            property_name = os.path.basename(os.path.normpath(data_dir))
            target_transform = (
                'ln'
                if property_name in ('bulk_modulus', 'shear_modulus')
                else 'none'
            )
        else:
            target_transform = args.target_transform
    else:
        target_transform = 'none'
    use_log_target = target_transform == 'ln'

    batch_size = args.batch_size
    epochs = args.epochs
    learning_rate = args.lr

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # GPUが使える場合はGPU、なければCPUを使用
    device = get_device(args.device)
    print(
        f"device: {device} | task: {args.task} | data_path: {data_dir} | "
        f"batch_size: {args.batch_size} | epochs: {args.epochs} | lr: {args.lr}"
    )
    #データセットの準備 (atom_fea, u_fea, edge_idx), torch.Tensor([float(target)])が帰ってくる。
    full_dataset = CIFDataset(
        data_dir=data_dir,
        max_num_nbr=args.max_neighbors,
        radius=args.radius,
        step=args.gaussian_step,
        cache_graphs=not args.no_graph_cache,
    )
    total_len = len(full_dataset)

    # ln(K_VRH) を使う場合、0以下には自然対数を定義できないため除外する。
    valid_indices = list(range(total_len))
    if use_log_target:                                  #use_log_targetがTrueの場合、valid_indicesを更新して、full_dataset.id_prop_dataの2列目の値が正のものだけ(順番1~n)を残す。
        valid_indices = [
            i for i, row in enumerate(full_dataset.id_prop_data)
            if float(row[1]) > 0
        ]
        if not valid_indices:
            raise ValueError('自然対数変換できる正のターゲット値がありません。')
    eligible_dataset = Subset(full_dataset, valid_indices)                  #subseet(元のデータセット,使いたいインデックスのリスト)
    effective_len = len(eligible_dataset)                                   #対数を取るときに有効なデータ数

    # データを 8:1:1（学習用:検証用:未使用テスト用）にランダム分割
    train_size = int(args.train_ratio * effective_len)
    val_size = int(args.val_ratio * effective_len)
    test_size = effective_len - train_size - val_size
    if min(train_size, val_size, test_size) < 1:
        raise ValueError(
            '訓練・検証・テストの各データが1件以上になるよう、データ数または割合を調整してください。'
        )
    train_dataset, val_dataset, _test_dataset = random_split(
        eligible_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(args.seed),
    )


    # 回帰ターゲットの平均・標準偏差は訓練データだけから計算する。
    target_mean = None
    target_std = None
    if args.task == 'regression':
        train_targets = torch.tensor(
            [
                float(full_dataset.id_prop_data[valid_indices[i]][1])       #data_dir/id_prop.csvの2列目の値をfloatに変換してリスト化する。valid_indices[i]は、train_dataset.indicesのインデックスを使って、full_dataset.id_prop_dataの行番号を取得する。
                for i in train_dataset.indices                              #分割した学習データ内のインデックスでループ処理。train_dataset.indicesは、eligible_datasetのインデックスを保持しているので、full_dataset.id_prop_dataの行番号を取得するために使う。
            ],
            dtype=torch.float32,
        )
        if use_log_target:
            train_targets = torch.log(train_targets)
        target_mean = train_targets.mean().item()                           #平均
        target_std = train_targets.std().item()                             #標準偏差
        if not torch.isfinite(torch.tensor(target_std)) or target_std == 0: #標準偏差が有限でないか、0の場合はエラーを出す。
            raise ValueError('訓練データのターゲット標準偏差が0または不正です。')
        print(
            f"ターゲット変換: "
            f"{'自然対数 ln' if use_log_target else 'なし'} | "
            f"変換後の平均={target_mean:.6g}, "
            f"標準偏差={target_std:.6g}"
        )

    train_loader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True,collate_fn=collate_fn,)
    val_loader = DataLoader(val_dataset,batch_size=batch_size,shuffle=False,collate_fn=collate_fn,)
    test_loader = DataLoader(_test_dataset,batch_size=batch_size,shuffle=False,collate_fn=collate_fn,)

    print(
        f"number of samples: {total_len} "
        f"(available: {effective_len}, excluded: {total_len - effective_len}; "
        f"training: {train_size}, validation: {val_size}, testing: {test_size})"
    )
    orig_D_v = len(next(iter(full_dataset.atom_features.values())))
    D_u = len(full_dataset.gdf.r_ij)
    print(
        f"model: atom_feature_dim={args.atom_feature_dim} | conv_layers={args.conv_layers} | "
        f"hidden_dim={args.hidden_dim} | hidden_layers={args.hidden_layers} | "
        f"version={args.version} | max_neighbors={args.max_neighbors} | "
        f"radius={args.radius} Å | gaussian_step={args.gaussian_step} Å | "
        f"grad_clip={args.grad_clip} | split={args.train_ratio:.2f}/"
        f"{args.val_ratio:.2f}/{1 - args.train_ratio - args.val_ratio:.2f} | seed={args.seed}"
    )

    #ループ初期化
    model = CGConvNet(
        orig_D_v=orig_D_v,
        D_u=D_u,
        D_v=args.atom_feature_dim,
        t_conv=args.conv_layers,
        hidden_fea_len=args.hidden_dim,
        L_hidden=args.hidden_layers,
        out_dim=out_dim,  # 引数に応じて 1 または 2 に変化
        classification=(args.task == 'classification'),
        version=args.version,
    ).to(device)
    #学習ループ
    best_val_loss = float('inf')

    # エポックごとの学習・検証損失を記録する。
    history_dir = os.path.join(data_dir, 'history')
    os.makedirs(history_dir, exist_ok=True)
    epoch_history_path = os.path.join(history_dir, 'epoch_history.csv')
    epoch_history_columns = ['epoch', 'train_loss', 'val_loss']
    if args.task == 'regression':
        epoch_history_columns.append('val_mae')
    with open(epoch_history_path, 'w', newline='', encoding='utf-8') as history_file:
        csv.writer(history_file).writerow(epoch_history_columns)

    for epoch in range(1, epochs + 1):  #エポックループ 
        # --- 学習フェーズ ---
        model.train()
        train_loss = 0.0

        for (atom_fea,u_fea,edge_idx,crystal_atom_idx,target,) in train_loader:              #to(device)でGPUに転送する。crystal_atom_idxはリストの中にテンソルが入っているので、リスト内包表記で各テンソルをGPUに転送する。
            atom_fea = atom_fea.to(device)
            u_fea = u_fea.to(device)
            edge_idx = edge_idx.to(device)
            crystal_atom_idx = [idx.to(device) for idx in crystal_atom_idx]

            # 分類問題の場合は target を LongTensor(整数型) に変換し、形状を (B,) に調整
            if args.task == 'classification':
                target = target.to(device).squeeze(1).long()
            else:                                           
                target_raw = target.to(device)
                target = torch.log(target_raw) if use_log_target else target_raw
                target = (target - target_mean) / target_std                            #standardization

            out = model(atom_fea, u_fea, edge_idx, crystal_atom_idx)    
            loss = criterion(out, target)
            B = out.shape[0]
            if args.task == 'classification':
                # NLLLoss(mean) の log-probability 出力に対する勾配
                d_out = torch.zeros_like(out)
                d_out[torch.arange(B, device=device), target] = -1.0 / B
            else:
                d_out = 2.0 * (out.detach() - target) / B

            # 手動逆伝播を実行して勾配辞書を取得
            manual_grads = model.manual_backward(d_out)

            # 重みの更新 (θ_new = θ_old - lr * grad)
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in manual_grads:
                        # 指定された上限値で勾配の各要素を制限する（0以下なら制限しない）
                        if args.grad_clip > 0:
                            grad_clipped = torch.clamp(
                                manual_grads[name], -args.grad_clip, args.grad_clip
                            )
                        else:
                            grad_clipped = manual_grads[name]
                        param.data -= learning_rate * grad_clipped

            # 勾配辞書のクリア
            model.grads.clear()
            train_loss += loss.item() * len(target)             #1サンプルの平均誤差×サンプル数で、バッチ内の全誤差を計算する。len(target)はバッチ内のサンプル数Bを表す。

        train_loss /= train_size

        # --- 検証フェーズ ---
        model.eval()
        val_loss = 0.0
        val_mae = 0.0

        with torch.no_grad():           #評価用なので勾配の更新はしない。no_grad()でこのブロックの中では勾配計算や保存を行わないでください
            for (atom_fea,u_fea,edge_idx,crystal_atom_idx,target,) in val_loader:
                atom_fea = atom_fea.to(device)
                u_fea = u_fea.to(device)
                edge_idx = edge_idx.to(device)
                crystal_atom_idx = [idx.to(device) for idx in crystal_atom_idx]

                if args.task == 'classification':
                    target = target.to(device).squeeze(1).long()        #分類の教師データは0,1の整数型。形状を(B,1)から(B,)にする。
                else:
                    target = target.to(device)
                    target_raw = target
                    target = torch.log(target) if use_log_target else target
                    target = (target - target_mean) / target_std

                out = model(atom_fea, u_fea, edge_idx, crystal_atom_idx)
                loss = criterion(out, target)
                val_loss += loss.item() * len(target)
                if args.task == 'regression':
                    pred_transformed = out * target_std + target_mean
                    pred_raw = (
                        torch.exp(pred_transformed)                                 #ここで対数化
                        if use_log_target else pred_transformed
                    )
                    val_mae += torch.sum(torch.abs(pred_raw - target_raw)).item()

        val_loss /= val_size
        if args.task == 'regression':
            val_mae /= val_size

        epoch_row = [epoch, train_loss, val_loss]
        if args.task == 'regression':
            epoch_row.append(val_mae)
        with open(epoch_history_path, 'a', newline='', encoding='utf-8') as history_file:
            csv.writer(history_file).writerow(epoch_row)

        if args.task == 'regression':
            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] | "
                f"Train Loss (標準化MSE): {train_loss:.4f} | "
                f"Val Loss (標準化MSE): {val_loss:.4f} | "
                f"Val MAE (元の単位): {val_mae:.4f}"
            )
        else:
            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] | Train Loss: {train_loss:.4f}"
                f" | Val Loss: {val_loss:.4f}"
            )
        save_path = os.path.join(data_dir, 'my_best_model.pth')
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({'state_dict': model.state_dict(),'target_mean': target_mean,'target_std': target_std,'target_transform': target_transform,'task': args.task,'property_name': os.path.basename(os.path.normpath(data_dir)),},save_path,)

    print("\n学習が完了しました！ベストモデルを my_best_model.pth に保存しました。")

    # --- テストフェーズ：検証損失が最小だったモデルで未使用データを評価 ---
    save_path = os.path.join(data_dir, 'my_best_model.pth')
    checkpoint = torch.load(save_path, map_location=device)                         #checkpointは保存された情報
    model.load_state_dict(checkpoint['state_dict'])
    target_mean = checkpoint['target_mean']
    target_std = checkpoint['target_std']
    target_transform = checkpoint.get('target_transform', 'none')
    use_log_target = target_transform == 'ln'
    model.eval()
    # 検証損失が最小だったチェックポイントで、検証データの予測と正解を保存する。
    val_prediction_path = os.path.join(history_dir, 'val_predictions.csv')
    with open(val_prediction_path, 'w', newline='', encoding='utf-8') as val_file:
        val_writer = csv.writer(val_file)
        val_writer.writerow(['actual', 'predicted', 'material_id'])
        with torch.no_grad():
            for batch_number, (atom_fea, u_fea, edge_idx, crystal_atom_idx, target) in enumerate(val_loader):
                atom_fea = atom_fea.to(device)
                u_fea = u_fea.to(device)
                edge_idx = edge_idx.to(device)
                crystal_atom_idx = [idx.to(device) for idx in crystal_atom_idx]
                if args.task == 'classification':
                    actual_values = target.squeeze(1).long()
                    predicted_values = model(atom_fea, u_fea, edge_idx, crystal_atom_idx).argmax(dim=1)
                    actual_values = actual_values.cpu().tolist()
                    predicted_values = predicted_values.cpu().tolist()
                else:
                    actual_values = target.reshape(-1).tolist()
                    target = target.to(device)
                    out = model(atom_fea, u_fea, edge_idx, crystal_atom_idx)
                    predicted = out * target_std + target_mean
                    if use_log_target:
                        predicted = torch.exp(predicted)
                    predicted_values = predicted.detach().cpu().reshape(-1).tolist()
                batch_start = batch_number * batch_size
                batch_ids = [
                    full_dataset.id_prop_data[valid_indices[i]][0]
                    for i in val_dataset.indices[batch_start:batch_start + len(actual_values)]
                ]
                val_writer.writerows(zip(actual_values, predicted_values, batch_ids))
    print(f"検証予測CSV: {val_prediction_path}")

    test_loss = 0.0
    test_mae = 0.0
    test_correct = 0
    prediction_csv_path = os.path.join(history_dir, 'test_predictions.csv')
    prediction_file = None
    prediction_writer = None
    if args.task == 'regression':
        prediction_file = open(prediction_csv_path, 'w', newline='', encoding='utf-8')
        prediction_writer = csv.writer(prediction_file)
        prediction_writer.writerow(['actual', 'predicted'])

    with torch.no_grad():
        for (
            atom_fea,
            u_fea,
            edge_idx,
            crystal_atom_idx,
            target,
        ) in test_loader:
            atom_fea = atom_fea.to(device)
            u_fea = u_fea.to(device)
            edge_idx = edge_idx.to(device)
            crystal_atom_idx = [idx.to(device) for idx in crystal_atom_idx]

            if args.task == 'classification':
                target = target.to(device).squeeze(1).long()
            else:
                target = target.to(device)
                target_raw = target
                target = torch.log(target) if use_log_target else target
                target = (target - target_mean) / target_std

            out = model(atom_fea, u_fea, edge_idx, crystal_atom_idx)
            loss = criterion(out, target)
            test_loss += loss.item() * len(target)

            if args.task == 'regression':
                pred_transformed = out * target_std + target_mean
                pred_raw = (
                    torch.exp(pred_transformed)
                    if use_log_target else pred_transformed
                )
                test_mae += torch.sum(torch.abs(pred_raw - target_raw)).item()
                prediction_writer.writerows(
                    zip(target_raw.detach().cpu().reshape(-1).tolist(),
                        pred_raw.detach().cpu().reshape(-1).tolist())
                )
            else:
                test_correct += (out.argmax(dim=1) == target).sum().item()          #outが(B,2)の形状で、argmax(dim=1)で各サンプルで大きい方が予測クラスを取得する。targetは(B,)の形状で、各サンプルの正解クラスを保持している。比較結果はTrue/Falseのテンソルになるので、sum()で正解数をカウントする。

    if prediction_file is not None:
        prediction_file.close()

    test_loss /= test_size
    if args.task == 'regression':
        test_mae /= test_size
        print(f"テスト予測CSV: {prediction_csv_path}")
        print(
            f"Test Loss (標準化MSE): {test_loss:.4f} | "
            f"Test MAE (元の単位): {test_mae:.4f}"
        )
    else:
        test_accuracy = test_correct / test_size
        print(
            f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_accuracy:.4%}"
        )

def test_gradient():
    """手動逆伝播 (manual_backward) と PyTorch Autograd の一致検証関数"""
    print("=== 勾配チェック（Gradient Check）を開始します ===")

    # 1. 検証用のダミーデータを作成（または DataLoader から 1 バッチ取得）
    # 例: 3つの原子、4つのエッジ、2つの結晶
    D_v, D_u = 64, 10
    N_total, E_total = 3, 4

    v_fea = torch.randn(N_total, D_v, requires_grad=True)
    u_fea = torch.randn(E_total, D_u)
    edge_idx = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    B_idx = [torch.tensor([0, 1]), torch.tensor([2])]  # 2つの結晶
    target = torch.randn(2, 1)

    # 2. モデルと損失関数の準備
    model = CGConvNet(D_v, D_u, D_v, t_conv=1)

    criterion = nn.MSELoss()

    # 3. 順伝播
    out = model(v_fea, u_fea, edge_idx, B_idx)
    loss = criterion(out, target)

    # 4. A. PyTorch 標準の自動微分 (Autograd)
    model.zero_grad()
    loss.backward()

    # 5. B. 自作した手動逆伝播 (d_out = 2 * (out - target) / B)
    # MSE Loss (L = 1/B * sum((out - target)^2)) の微分
    d_out = 2.0 * (out.detach() - target) / out.shape[0]
    manual_grads = model.manual_backward(d_out)

    # 6. C. 両者の勾配の差分を比較
    print("\n--- パラメータごとの勾配差分 ---")
    all_passed = True
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        auto_grad = param.grad
        manual_grad = manual_grads[name]

        max_diff = torch.max(torch.abs(auto_grad - manual_grad)).item()
        print(f"{name:30s} | 最大差分: {max_diff:.8e}")

        if max_diff > 1e-4:
            all_passed = False

    if all_passed:
        print("\n✅ すべてのパラメータで勾配が一致しました！")
    else:
        print("\n❌ 勾配にズレがあるパラメータが存在します。確認が必要です。")


if __name__ == '__main__':
    # 勾配の検証だけを行いたい場合:
    #test_gradient()

    # 通常の学習を行いたい場合は上をコメントアウトして以下を実行:
     train_model()
