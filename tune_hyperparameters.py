"""Bulk-modulus hyperparameter search that leaves my_main.py unchanged.

Each search trial records training/validation metrics only. The test phase is
run once, after the best configuration has been selected using validation MSE.
"""

from __future__ import annotations

import builtins
import csv
import itertools
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
MAIN_SCRIPT = PROJECT_DIR / "my_main.py"
TRAIN_FINISHED_TEXT = "学習が完了しました！ベストモデルを my_best_model.pth に保存しました。"

# Candidate values are limited to options already exposed by my_main.py.
# D_v values follow the learned atom-vector sizes explored in the paper.
SEARCH_SPACE = {
    "batch_size": [2, 16, 32, 50, 64],
    "lr": [1e-4, 3e-4, 1e-3, 3e-3, 5e-3, 1e-2],
    "atom_feature_dim": [10, 20, 50, 100, 200],
    "conv_layers": [1, 2, 3, 4, 5],
    "hidden_dim": [32, 64, 128, 200, 256],
    "hidden_layers": [1, 2, 3, 4],
    "version": ["v4", "v5"],
    "max_neighbors": [8, 12, 16],
    "radius": [6.0, 8.0, 10.0],
    "gaussian_step": [0.1, 0.2, 0.4],
}

EPOCH_PATTERN = re.compile(
    r"Epoch\s+\[(\d+)/(\d+)\].*?Train Loss(?: \([^)]*\))?:\s*"
    r"([-+\deE.]+).*?Val Loss(?: \([^)]*\))?:\s*([-+\deE.]+)"
    r"(?:.*?Val MAE(?: \([^)]*\))?:\s*([-+\deE.]+))?"
)
TEST_PATTERN = re.compile(
    r"Test Loss(?: \([^)]*\))?:\s*([-+\deE.]+)"
    r"(?:.*?Test MAE(?: \([^)]*\))?:\s*([-+\deE.]+))?"
)


class _TrainingFinished(Exception):
    """Internal signal used to leave my_main.py before its test loop."""


def _run_worker() -> int:
    """Run my_main training and intercept its completion message before test."""
    main_args = sys.argv[2:]
    sys.argv = [str(MAIN_SCRIPT), *main_args]

    import my_main  # Imported only in the child process.

    original_print = builtins.print

    def print_until_training_finishes(*args, **kwargs):
        kwargs.setdefault("flush", True)
        original_print(*args, **kwargs)
        message = kwargs.get("sep", " ").join(str(value) for value in args)
        if TRAIN_FINISHED_TEXT in message:
            # The save in my_main.py occurs before this message. Raising here
            # exits train_model() before any test examples are evaluated.
            raise _TrainingFinished

    builtins.print = print_until_training_finishes
    try:
        my_main.train_model()
    except _TrainingFinished:
        return 0
    finally:
        builtins.print = original_print
    raise RuntimeError("学習完了メッセージを検出できませんでした。my_main.pyの出力を確認してください。")


def _parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description="検証誤差だけでbulk modulusのハイパーパラメータを調整します。"
    )
    parser.add_argument(
        "--data-dir",
        default="data/regression/bulk_modulus",
        help="bulk_modulusのデータフォルダ (default: data/regression/bulk_modulus)",
    )
    parser.add_argument("--trials", type=int, default=30, help="試行数 (default: 30)")
    parser.add_argument("--epochs", type=int, default=80, help="各試行の最大epoch数 (default: 80)")
    parser.add_argument(
        "--patience", type=int, default=15,
        help="検証誤差が改善しないepoch数で試行を打ち切る (default: 15)",
    )
    parser.add_argument(
        "--min-epochs", type=int, default=20,
        help="打ち切り判定を始める最小epoch数 (default: 20)",
    )
    parser.add_argument("--seed", type=int, default=42, help="全試行で固定するデータ分割seed")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--search-seed", type=int, default=2026, help="候補設定を選ぶseed")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--run-name", default=None, help="history内の記録フォルダ名")
    args = parser.parse_args()

    if min(args.trials, args.epochs, args.patience, args.min_epochs) < 1:
        parser.error("trials, epochs, patience, min-epochs は1以上にしてください。")
    if args.min_epochs > args.epochs:
        parser.error("min-epochs は epochs 以下にしてください。")
    if args.train_ratio <= 0 or args.val_ratio <= 0 or args.train_ratio + args.val_ratio >= 1:
        parser.error("train-ratio と val-ratio は正の値で、合計を1未満にしてください。")
    return args


def _sample_configs(count: int, seed: int):
    rng = random.Random(seed)
    names = list(SEARCH_SPACE)
    all_count = 1
    for values in SEARCH_SPACE.values():
        all_count *= len(values)
    if count > all_count:
        raise ValueError(f"試行数が候補設定数を超えています (最大 {all_count})")

    configs = []
    seen = set()
    while len(configs) < count:
        config = {name: rng.choice(SEARCH_SPACE[name]) for name in names}
        key = tuple(config[name] for name in names)
        if key not in seen:
            seen.add(key)
            configs.append(config)
    return configs


def _main_args(config, data_dir, args):
    return [
        "--task", "regression",
        "--data_dir", str(data_dir),
        "--batch-size", str(config["batch_size"]),
        "--epochs", str(args.epochs),
        "--lr", str(config["lr"]),
        "--atom-feature-dim", str(config["atom_feature_dim"]),
        "--conv-layers", str(config["conv_layers"]),
        "--hidden-dim", str(config["hidden_dim"]),
        "--hidden-layers", str(config["hidden_layers"]),
        "--version", config["version"],
        "--max-neighbors", str(config["max_neighbors"]),
        "--radius", str(config["radius"]),
        "--gaussian-step", str(config["gaussian_step"]),
        "--seed", str(args.seed),
        "--device", args.device,
        "--train-ratio", str(args.train_ratio),
        "--val-ratio", str(args.val_ratio),
        "--target_transform", "ln",
    ]


def _run_process(command, log_path, on_line=None):
    rows = []
    with open(log_path, "w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log_file.write(line)
            log_file.flush()
            print(line, end="", flush=True)
            match = EPOCH_PATTERN.search(line)
            if match:
                row = {
                    "epoch": int(match.group(1)),
                    "epochs": int(match.group(2)),
                    "train_loss": float(match.group(3)),
                    "val_loss": float(match.group(4)),
                    "val_mae": float(match.group(5)) if match.group(5) else "",
                }
                rows.append(row)
                if on_line is not None and on_line(row):
                    process.terminate()
                    break
        process.wait()
    return process.returncode, rows


def _write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _run_tuning():
    args = _parse_args()
    data_dir = Path(args.data_dir).expanduser()
    if not data_dir.is_absolute():
        data_dir = PROJECT_DIR / data_dir
    data_dir = data_dir.resolve()
    if data_dir.name != "bulk_modulus":
        raise ValueError("この調整スクリプトは bulk_modulus 専用です。--data-dir末尾をbulk_modulusにしてください。")
    if not (data_dir / "id_prop.csv").is_file():
        raise FileNotFoundError(f"id_prop.csv がありません: {data_dir / 'id_prop.csv'}")
    if not MAIN_SCRIPT.is_file():
        raise FileNotFoundError(f"学習ファイルがありません: {MAIN_SCRIPT}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"bulk_modulus_tuning_{timestamp}"
    run_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_name).strip("._")
    history_dir = PROJECT_DIR / "history" / run_name
    history_dir.mkdir(parents=True, exist_ok=False)

    configs = _sample_configs(args.trials, args.search_seed)
    epoch_rows = []
    summary_rows = []
    best_trial = None
    best_score = float("inf")
    checkpoint_path = data_dir / "my_best_model.pth"

    # Preserve a pre-existing checkpoint. Trial checkpoints are temporary;
    # only the final selected model is published as data/.../best.pth.
    with tempfile.TemporaryDirectory(prefix="cgcnn_tuning_") as temp_dir:
        old_checkpoint = Path(temp_dir) / "previous_my_best_model.pth"
        had_old_checkpoint = checkpoint_path.exists()
        if had_old_checkpoint:
            shutil.copy2(checkpoint_path, old_checkpoint)

        try:
            for trial_num, config in enumerate(configs, start=1):
                print(f"\n===== 試行 {trial_num}/{len(configs)} =====")
                print("設定:", config)
                trial_args = _main_args(config, data_dir, args)
                best_epoch = 0
                trial_best_loss = float("inf")
                trial_best_mae = ""
                stop_epoch = None

                def should_prune(row):
                    nonlocal best_epoch, trial_best_loss, trial_best_mae, stop_epoch
                    if row["val_loss"] < trial_best_loss:
                        trial_best_loss = row["val_loss"]
                        trial_best_mae = row["val_mae"]
                        best_epoch = row["epoch"]
                    epoch_rows.append({
                        "phase": "tuning",
                        "trial": trial_num,
                        **row,
                    })
                    no_improvement = row["epoch"] - best_epoch
                    if row["epoch"] >= args.min_epochs and no_improvement >= args.patience:
                        stop_epoch = row["epoch"]
                        print(
                            f"検証誤差が{args.patience} epoch改善しなかったため、"
                            f"試行{trial_num}をepoch {row['epoch']}で打ち切ります。"
                        )
                        return True
                    return False

                command = [sys.executable, "-u", str(__file__), "--_worker", *trial_args]
                return_code, rows = _run_process(
                    command,
                    history_dir / f"trial_{trial_num:03d}.log",
                    on_line=should_prune,
                )
                if not rows:
                    status = "failed"
                elif stop_epoch is not None:
                    status = "stopped_by_validation"
                elif return_code == 0:
                    status = "completed"
                else:
                    status = "failed"

                summary = {
                    "trial": trial_num,
                    "status": status,
                    "best_epoch": best_epoch or "",
                    "best_val_loss": trial_best_loss if best_epoch else "",
                    "val_mae_at_best_val_loss": trial_best_mae,
                    **config,
                }
                summary_rows.append(summary)
                if best_epoch and trial_best_loss < best_score:
                    best_score = trial_best_loss
                    best_trial = {"trial": trial_num, "config": config, "score": best_score}
                _write_csv(
                    history_dir / "epoch_history.csv",
                    ["phase", "trial", "epoch", "epochs", "train_loss", "val_loss", "val_mae"],
                    epoch_rows,
                )
                _write_csv(
                    history_dir / "trial_summary.csv",
                    ["trial", "status", "best_epoch", "best_val_loss", "val_mae_at_best_val_loss", *SEARCH_SPACE],
                    summary_rows,
                )
                print(f"試行結果: {status} | 最小 Val Loss: {summary['best_val_loss']}")

            if best_trial is None:
                raise RuntimeError("有効な検証結果がありませんでした。各trialのログを確認してください。")

            best_params_row = {
                "selected_trial": best_trial["trial"],
                "best_val_loss": best_trial["score"],
                **best_trial["config"],
            }
            _write_csv(
                history_dir / "best_params.csv",
                list(best_params_row),
                [best_params_row],
            )
            print(
                f"\n選択設定: 試行{best_trial['trial']} | "
                f"Val Loss={best_trial['score']:.6g} | {best_trial['config']}"
            )

            # One final, ordinary my_main.py run performs the single test
            # evaluation. Its test metrics are recorded but never used to
            # select or alter hyperparameters.
            print("\n===== 最終学習とテスト評価 (この1回だけテストを実行) =====")
            final_args = _main_args(best_trial["config"], data_dir, args)
            command = [sys.executable, "-u", str(MAIN_SCRIPT), *final_args]
            return_code, final_rows = _run_process(
                command,
                history_dir / "final_selected_run.log",
                on_line=lambda row: epoch_rows.append({
                    "phase": "final_selected_run",
                    "trial": best_trial["trial"],
                    **row,
                }) or False,
            )
            _write_csv(
                history_dir / "epoch_history.csv",
                ["phase", "trial", "epoch", "epochs", "train_loss", "val_loss", "val_mae"],
                epoch_rows,
            )
            if return_code != 0:
                raise RuntimeError(
                    "最終学習またはテスト評価に失敗しました。final_selected_run.logを確認してください。"
                )

            final_log = (history_dir / "final_selected_run.log").read_text(encoding="utf-8", errors="replace")
            test_match = TEST_PATTERN.search(final_log)
            if not test_match:
                raise RuntimeError("最終テストの結果をログから読み取れませんでした。")
            test_row = {
                "selected_trial": best_trial["trial"],
                "test_loss": float(test_match.group(1)),
                "test_mae": float(test_match.group(2)) if test_match.group(2) else "",
                **best_trial["config"],
            }
            _write_csv(history_dir / "final_test.csv", list(test_row), [test_row])

            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"最終モデルが保存されていません: {checkpoint_path}")
            best_model_path = data_dir / "best.pth"
            shutil.copy2(checkpoint_path, best_model_path)
            print(f"\n最終モデルを保存しました: {best_model_path}")
            print(f"記録CSVとログ: {history_dir}")
            print("最終テスト結果は final_test.csv に記録しました。")
        finally:
            if had_old_checkpoint:
                shutil.copy2(old_checkpoint, checkpoint_path)
            elif checkpoint_path.exists():
                checkpoint_path.unlink()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--_worker":
        try:
            raise SystemExit(_run_worker())
        except Exception as error:
            print(f"調整workerでエラー: {error}", file=sys.stderr, flush=True)
            raise
    _run_tuning()
