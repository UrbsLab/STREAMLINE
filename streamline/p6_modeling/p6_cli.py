import argparse
from streamline.p6_modeling.p6_runner import P6Runner
from streamline.p6_modeling.utils.categorical import NATIVE_CATEGORICAL_MODELS_DEFAULT
from streamline.p6_modeling.utils.loader import list_models, list_all_models, normalize_modeling_type
from streamline.utils.run_commands import (
    add_run_command_args,
    apply_saved_run_command,
    parse_boolean,
    require_args,
    save_run_command_from_args,
    snapshot_args,
)

def _print_models(entries, title: str):
    print(f"\n{title}")
    if not entries:
        print("  (none found)")
        return
    # neat, one-per-line: <type>  <id>  (<alt_id>)  -  <name>  [module]
    for e in entries:
        alt = f" ({e['alt_id']})" if e.get("alt_id") else ""
        mod = f"  [{e['module']}]" if e.get("module") else ""
        print(f"  {e['model_type']:<24} {e['small_name']:<12} {e['model_name']}")
    print("")

def main():
    ap = argparse.ArgumentParser("STREAMLINE Phase 6 (Modeling) CLI",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--output_path", required=True)
    ap.add_argument("--experiment_name", required=True)

    ap.add_argument("--outcome_label", default="Class")
    ap.add_argument("--outcome_type", default=None,
                    help="Binary | Multiclass | Continuous")
    ap.add_argument("--model_type", default=None,
                    help="Deprecated alias for --outcome_type. Binary | Multiclass | Regression")
    ap.add_argument("--instance_label", default=None)
    ap.add_argument("--n_splits", type=int, default=None)
    ap.add_argument("--models", default=None,
                    help="CSV of model ids (small_name or underscored model_name). Omit to auto-discover default models; eLCS is not included by default.")
    # NEW: per-model JSON overrides
    ap.add_argument(
        "--model_params_json",
        default=None,
        help="JSON or Python-literal string mapping model ids to constructor/model overrides.",
    )

    # calibration
    ap.add_argument("--calibrate", type=int, default=0, help="1 to enable probability calibration")
    ap.add_argument("--calibrate_method", default="sigmoid", help="sigmoid | isotonic")
    ap.add_argument("--calibrate_cv", type=int, default=5)

    # ModelJob controls
    ap.add_argument("--scoring_metric", default="balanced_accuracy")
    ap.add_argument("--metric_direction", default="maximize")
    ap.add_argument("--n_trials", type=int, default=200)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--training_subsample", type=int, default=0)
    ap.add_argument("--uniform_fi", type=parse_boolean, default=True)
    ap.add_argument("--save_plot", type=int, default=0)
    ap.add_argument("--random_state", default=None)
    ap.add_argument(
        "--skip_completed_models",
        type=int,
        default=0,
        help="1 to skip completed Phase 6 model/CV jobs and run only failed or missing jobs.",
    )
    ap.add_argument(
        "--bypass_one_hot_for_native_models",
        type=int,
        default=1,
        help="1 allows native categorical models to consume raw categoricals when P1 one_hot_encoding is false.",
    )
    ap.add_argument(
        "--native_categorical_models",
        default=NATIVE_CATEGORICAL_MODELS_DEFAULT,
        help="CSV of model ids allowed to run when P1 one_hot_encoding is false.",
    )

    # execution
    ap.add_argument("--run_cluster", default="Serial",
                    help="Serial | Local | Parallel | BashSLURM | BashLSF | <dask-cluster-name>")
    ap.add_argument("--queue", default="defq")
    ap.add_argument("--reserved_memory", type=int, default=4)
    
    ap.add_argument("--list_models_all", action="store_true")
    ap.add_argument("--list_models", action="store_true")
    add_run_command_args(ap)

    args = ap.parse_args()
    args = apply_saved_run_command(ap, args, "p6_modeling")
    run_command_args = snapshot_args(args)

    # ---- NEW: handle listing and exit ----
    if args.list_models_all:
        entries = list_all_models()
        _print_models(entries, title="Available models (ALL types):")
        return

    if args.list_models:
        modeling_type = normalize_modeling_type(outcome_type=args.outcome_type, model_type=args.model_type)
        entries = list_models(modeling_type)
        _print_models(entries, title=f"Available models ({modeling_type}):")
        return

    require_args(ap, args, ["n_splits"])

    # ---- normal run ----
    runner = P6Runner(
        output_path=args.output_path,
        experiment_name=args.experiment_name,
        outcome_label=args.outcome_label,
        outcome_type=args.outcome_type,
        model_type=args.model_type,
        instance_label=args.instance_label,
        n_splits=args.n_splits,
        models=args.models,
        model_params_json=args.model_params_json,

        calibrate=bool(args.calibrate),
        calibrate_method=args.calibrate_method,
        calibrate_cv=args.calibrate_cv,

        scoring_metric=args.scoring_metric,
        metric_direction=args.metric_direction,
        n_trials=args.n_trials,
        timeout=args.timeout,
        training_subsample=args.training_subsample,
        uniform_fi=bool(args.uniform_fi),
        save_plot=bool(args.save_plot),
        random_state=(int(args.random_state) if (args.random_state not in (None, "", "None")) else None),
        skip_completed_models=bool(args.skip_completed_models),
        bypass_one_hot_for_native_models=bool(args.bypass_one_hot_for_native_models),
        native_categorical_models=args.native_categorical_models,

        run_cluster=args.run_cluster,
        queue=args.queue,
        reserved_memory=args.reserved_memory,
    )
    runner.run()
    save_run_command_from_args(args, "p6_modeling", run_command_args, runner=runner)

if __name__ == "__main__":
    main()
