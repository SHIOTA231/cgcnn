"""Regression hyperparameter search that leaves my_main.py unchanged.

Each search trial records training/validation metrics only. The test phase is
run once, after the best configuration has been selected using validation MSE.
"""

from __future__ import annotations

import builtins
import csv
import itertools
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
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
        description="検証誤差で回帰モデルのハイパーパラメータを調整します。"
    )
    parser.add_argument(
        "--data-dir",
        default="data/regression/bulk_modulus",
        help="id_prop.csv を含む回帰データフォルダ (default: data/regression/bulk_modulus)",
    )
    parser.add_argument("--trials", type=int, default=30, help="試行数 (default: 30)")
    parser.add_argument(
        "--startup-trials", type=int, default=5,
        help="適応探索の前に集める有効なランダム試行の数 (default: 5)",
    )
    parser.add_argument("--epochs", type=int, default=30, help="各試行の最大epoch数 (default: 80)")
    parser.add_argument(
        "--patience", type=int, default=7,
        help="検証誤差が改善しないepoch数で試行を打ち切る (default: 15)",
    )
    parser.add_argument(
        "--min-epochs", type=int, default=10,
        help="打ち切り判定を始める最小epoch数 (default: 20)",
    )
    parser.add_argument("--seed", type=int, default=42, help="全試行で固定するデータ分割seed")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--search-seed", type=int, default=2026, help="候補設定を選ぶseed")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--run-name", default=None, help="history内の記録フォルダ名")
    parser.add_argument("--ignore-history", action="store_true", help="過去の探索結果を使わない")
    args = parser.parse_args()

    if min(args.trials, args.epochs, args.patience, args.min_epochs) < 1:
        parser.error("trials, epochs, patience, min-epochs は1以上にしてください。")
    if args.startup_trials < 1:
        parser.error("startup-trials は1以上にしてください。")
    if args.trials > math.prod(len(values) for values in SEARCH_SPACE.values()):
        parser.error("trials が候補設定の組み合わせ総数を超えています。")
    if args.min_epochs > args.epochs:
        parser.error("min-epochs は epochs 以下にしてください。")
    if args.train_ratio <= 0 or args.val_ratio <= 0 or args.train_ratio + args.val_ratio >= 1:
        parser.error("train-ratio と val-ratio は正の値で、合計を1未満にしてください。")
    return args


def _config_key(config):
    return tuple(config[name] for name in SEARCH_SPACE)


def _load_history(history_root, run_context):
    """Rank each run separately because its training budget may differ."""
    ranked_runs = []
    tried = set()
    for path in sorted(history_root.glob("*/trial_summary.csv"), reverse=True):
        by_config = {}
        try:
            context_path = path.parent / "run_context.json"
            if not context_path.is_file():
                continue
            if json.loads(context_path.read_text(encoding="utf-8")) != run_context:
                continue
            with path.open(encoding="utf-8-sig", newline="") as csv_file:
                rows = list(csv.DictReader(csv_file))
        except (OSError, ValueError, csv.Error) as error:
            print(f"履歴を読み込めません: {path} ({error})")
            continue
        for row in rows:
            if row.get("status") not in ("completed", "stopped_by_validation"):
                continue
            try:
                score = float(row["best_val_loss"])
                config = {
                    name: type(values[0])(row[name])
                    for name, values in SEARCH_SPACE.items()
                }
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(score) or score < 0:
                continue
            if any(config[name] not in values for name, values in SEARCH_SPACE.items()):
                continue
            key = _config_key(config)
            if key not in by_config or score < by_config[key][0]:
                by_config[key] = (score, config)
        tried.update(by_config)
        ranked = sorted(by_config.values(), key=lambda trial: trial[0])
        elite_size = max(1, (len(ranked) + 3) // 4)
        ranked_runs.append([(config, path.parent.name) for _, config in ranked[:elite_size]])
        print(f"履歴 {path.parent.name}: 有効な設定 {len(ranked)} 件")

    # Interleave each run's leaders, giving recent runs priority at equal rank.
    leaders = {}
    for group in itertools.zip_longest(*ranked_runs):
        for entry in group:
            if entry is not None:
                leaders.setdefault(_config_key(entry[0]), entry)
    return list(leaders.values()), tried


def _suggest_config(rng, seen, scored_trials, startup_trials, historical_elite):
    """Explore globally or vary a few settings from a strong validation trial."""
    ranked = sorted(scored_trials, key=lambda result: result[0])
    elite = ranked[:max(1, (len(ranked) + 3) // 4)]
    current_ready = len(ranked) >= startup_trials
    use_elite = (current_ready or historical_elite) and rng.random() >= 0.25
    use_history = use_elite and historical_elite and (not current_ready or rng.random() < 0.5)
    strategy = "history_adaptive" if use_history else "adaptive" if use_elite else "random"

    for _ in range(100):
        source = ""
        if use_elite:
            if use_history:
                parent, source = rng.choice(historical_elite)
            else:
                _, parent = rng.choice(elite)
            config = parent.copy()
            mutable = [name for name, values in SEARCH_SPACE.items() if len(values) > 1]
            for name in rng.sample(mutable, rng.randint(1, min(3, len(mutable)))):
                config[name] = rng.choice([v for v in SEARCH_SPACE[name] if v != parent[name]])
        else:
            config = {name: rng.choice(values) for name, values in SEARCH_SPACE.items()}
        key = _config_key(config)
        if key not in seen:
            seen.add(key)
            return config, strategy, source

    # Fall back to an unused combination if random proposals keep repeating.
    for key in itertools.product(*SEARCH_SPACE.values()):
        if key not in seen:
            seen.add(key)
            return dict(zip(SEARCH_SPACE, key)), "fallback", ""
    raise RuntimeError("未試行の候補設定がありません。")


def _main_args(config, data_dir, args, target_transform):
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
        "--target_transform", target_transform,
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
    if not (data_dir / "id_prop.csv").is_file():
        raise FileNotFoundError(f"id_prop.csv がありません: {data_dir / 'id_prop.csv'}")
    if not MAIN_SCRIPT.is_file():
        raise FileNotFoundError(f"学習ファイルがありません: {MAIN_SCRIPT}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Match the automatic target transformation in my_main.py.
    target_transform = "ln" if data_dir.name in {"bulk_modulus", "shear_modulus"} else "none"
    run_name = args.run_name or f"{data_dir.name}_tuning_{timestamp}"
    run_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_name).strip("._")
    history_root = PROJECT_DIR / "history"
    run_context = {
        "data_dir": str(data_dir),
        "target_transform": target_transform,
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
    }
    historical_elite, tried = ([], set())
    if not args.ignore_history:
        historical_elite, tried = _load_history(history_root, run_context)
    rechecks = historical_elite[:min(3, max(1, args.trials // 4))]
    history_dir = history_root / run_name
    history_dir.mkdir(parents=True, exist_ok=False)
    (history_dir / "run_context.json").write_text(
        json.dumps(run_context, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    rng = random.Random(args.search_seed)
    available = math.prod(map(len, SEARCH_SPACE.values())) - len(tried)
    seen = tried.copy() if args.trials - len(rechecks) <= available else set()
    scored_trials = []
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
            for trial_num in range(1, args.trials + 1):
                if trial_num <= len(rechecks):
                    config, source = rechecks[trial_num - 1]
                    strategy = "history_recheck"
                    seen.add(_config_key(config))
                else:
                    config, strategy, source = _suggest_config(
                        rng, seen, scored_trials, args.startup_trials, historical_elite,
                    )
                print(f"\n===== 試行 {trial_num}/{args.trials} =====")
                print(f"候補の選び方: {strategy}" + (f" ({source})" if source else ""))
                print("設定:", config)
                trial_args = _main_args(config, data_dir, args, target_transform)
                step_history = history_dir / f"trial_{trial_num:03d}_steps.csv"
                trial_args.extend(["--step-history", str(step_history)])
                best_epoch = 0
                trial_best_loss = float("inf")
                trial_best_mae = ""
                stop_epoch = None

                def should_prune(row):
                    nonlocal best_epoch, trial_best_loss, trial_best_mae, stop_epoch
                    if math.isfinite(row["val_loss"]) and row["val_loss"] < trial_best_loss:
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
                return_code, _ = _run_process(
                    command,
                    history_dir / f"trial_{trial_num:03d}.log",
                    on_line=should_prune,
                )
                if not best_epoch:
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
                    "strategy": strategy,
                    "history_source": source,
                    "best_epoch": best_epoch or "",
                    "best_val_loss": trial_best_loss if best_epoch else "",
                    "val_mae_at_best_val_loss": trial_best_mae,
                    **config,
                }
                summary_rows.append(summary)
                if status in ("completed", "stopped_by_validation"):
                    scored_trials.append((trial_best_loss, config))
                    if trial_best_loss < best_score:
                        best_score = trial_best_loss
                        best_trial = {"trial": trial_num, "config": config, "score": best_score}
                _write_csv(
                    history_dir / "epoch_history.csv",
                    ["phase", "trial", "epoch", "epochs", "train_loss", "val_loss", "val_mae"],
                    epoch_rows,
                )
                _write_csv(
                    history_dir / "trial_summary.csv",
                    ["trial", "status", "strategy", "history_source", "best_epoch", "best_val_loss", "val_mae_at_best_val_loss", *SEARCH_SPACE],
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
            final_args = _main_args(best_trial["config"], data_dir, args, target_transform)
            final_args.extend(["--step-history", str(history_dir / "final_selected_run_steps.csv")])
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
