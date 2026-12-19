import argparse
import contextlib
import json
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.telco import load_telco

RESULTS = Path("results/churn")
SPLITS = RESULTS / "splits.json"
SEED = 0
CPU_THREADS = 8

MODELS = [
    "logistic-regression",
    "lgbm-default",
    "lgbm-10",
    "lgbm-100",
    "kumo-l",
    "causilo",
]

TUNED_PARAMETERS = [
    "learning_rate",
    "num_leaves",
    "min_child_samples",
    "feature_fraction",
    "bagging_fraction",
    "lambda_l2",
    "n_estimators",
]
INTEGER_PARAMETERS = {"num_leaves", "min_child_samples", "n_estimators"}

torch.set_num_threads(CPU_THREADS)


def tuned_parameters(name):
    accuracy = pd.read_csv(RESULTS / f"accuracy_{name}.csv")
    best = accuracy.set_index("seed").loc[SEED, "best_trial"]

    trials = pd.read_csv(RESULTS / "tuning_trials.csv")
    trial = trials.query("seed == @SEED and trial == @best").iloc[0]

    params = {}
    for key in TUNED_PARAMETERS:
        params[key] = (
            int(trial[key]) if key in INTEGER_PARAMETERS else float(trial[key])
        )
    return params


def make_lgbm(name):
    import lightgbm as lgb

    params = {}
    if name != "lgbm-default":
        params = tuned_parameters(name)
        params["bagging_freq"] = 1

    model = lgb.LGBMClassifier(
        **params,
        random_state=SEED,
        n_jobs=CPU_THREADS,
        verbose=-1,
    )

    def predict(X):
        return model.predict_proba(X)[:, 1]

    return model.fit, predict


def make_logistic_regression():
    from sklearn.compose import make_column_selector, make_column_transformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    preprocessing = make_column_transformer(
        (
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
            make_column_selector(dtype_include="number"),
        ),
        (
            OneHotEncoder(handle_unknown="ignore"),
            make_column_selector(dtype_include="category"),
        ),
    )

    model = make_pipeline(
        preprocessing,
        LogisticRegression(max_iter=1000, random_state=SEED),
    )

    def predict(X):
        return model.predict_proba(X)[:, 1]

    return model.fit, predict


def make_kumo_l(device_name, estimator_batch_size):
    import sdm

    device = torch.device(device_name)
    model = sdm.models.KumoTabular(size="large", device=device)
    stypes = None

    def precision():
        # Match the precision used in the accuracy runs.
        if device.type == "cuda":
            return torch.amp.autocast("cuda", torch.float16)
        return contextlib.nullcontext()

    def fit(X_train, y_train):
        nonlocal stypes

        generator = torch.Generator(device=device).manual_seed(SEED)
        stypes = sdm.infer_stypes(X_train)

        context = sdm.TableTensor.from_pandas(df=X_train, stypes=stypes, device=device)
        target = sdm.TableTensor.from_pandas(
            df=y_train.rename("Churn").to_frame(),
            stypes={"Churn": "categorical"},
            device=device,
        )

        with precision():
            model.fit(
                x=context,
                y=target,
                num_estimators=16,
                estimator_batch_size=estimator_batch_size,
                generator=generator,
            )

    def predict(X):
        query = sdm.TableTensor.from_pandas(df=X, stypes=stypes, device=device)

        with torch.inference_mode(), precision():
            output = model.predict(query)

        columns = [int(c) for c in output.numerical_columns]
        return output.numerical.float().cpu().numpy()[:, columns.index(1)]

    return fit, predict


def make_causilo(device_name):
    from causilo import CausiloClassifier

    model = CausiloClassifier(
        n_estimators=4,
        device=device_name,
        use_kv_cache=True,
        random_state=SEED,
    )

    def predict(X):
        idx = list(model.classes_).index(
            1
        )  # pyright: ignore[reportAttributeAccessIssue]
        return model.predict_proba(X)[:, idx]

    return model.fit, predict


def make_model(name, device, estimator_batch_size=1):
    if name == "kumo-l":
        return make_kumo_l(device, estimator_batch_size)
    if name == "causilo":
        return make_causilo(device)

    if device != "cpu":
        raise ValueError(f"{name} runs on CPU only.")

    if name == "logistic-regression":
        return make_logistic_regression()
    if name.startswith("lgbm-"):
        return make_lgbm(name)

    raise ValueError(f"Unknown model: {name}")


def gpu_memory_in_use_mb():
    # Device-wide usage, not just this process.
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return int(output.split()[0])


def peak_ram_mb():
    # ru_maxrss is in KB on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def peak_gpu_mb(device):
    if device != "cuda":
        return 0.0

    peak = torch.cuda.max_memory_allocated() / 2**20
    torch.cuda.reset_peak_memory_stats()
    return peak


def timed(fn, synchronize):
    synchronize()
    start = time.perf_counter()
    result = fn()
    synchronize()
    return result, time.perf_counter() - start


def time_batch(predict, X, repeats, synchronize):
    probabilities = predict(X)  # Warm up this batch size.

    seconds = []
    for _ in range(repeats):
        _, elapsed = timed(lambda: predict(X), synchronize)
        seconds.append(elapsed)

    return probabilities, seconds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--calls", type=int, default=1000)
    parser.add_argument("--warmup-calls", type=int, default=50)
    parser.add_argument("--batch-repeats", type=int, default=5)
    parser.add_argument("--large-batch-rows", type=int, default=10000)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--estimator-batch-size", type=int, default=1)
    args = parser.parse_args()

    output = RESULTS / "serving"
    if args.smoke:
        args.calls = 20
        args.warmup_calls = 5
        args.batch_repeats = 1
        args.large_batch_rows = 0
        output = RESULTS / "serving_smoke"

    output.mkdir(parents=True, exist_ok=True)

    on_gpu = args.device == "cuda"
    synchronize = torch.cuda.synchronize if on_gpu else lambda: None
    gpu_before = gpu_memory_in_use_mb()

    X, y = load_telco()
    split = json.loads(SPLITS.read_text())[str(SEED)]
    train, test = split["train"], split["test"]

    X_train, X_test = X.iloc[train], X.iloc[test]
    y_train, y_test = y.iloc[train], y.iloc[test]

    with threadpool_limits(limits=CPU_THREADS):
        print(f"Loading and fitting {args.model} on {args.device}", flush=True)

        # Include model loading in startup time.
        start = time.perf_counter()
        fit, predict = make_model(args.model, args.device, args.estimator_batch_size)
        fit(X_train, y_train)
        synchronize()
        startup_s = time.perf_counter() - start

        gpu_after_fit = torch.cuda.memory_allocated() / 2**20 if on_gpu else 0.0
        gpu_peak_startup = peak_gpu_mb(args.device)
        ram_after_fit = peak_ram_mb()

        print(f"Startup: {startup_s:.2f}s", flush=True)

        # Warm up on the last few test rows.
        for i in range(args.warmup_calls):
            predict(X_test.iloc[[-(i + 1)]])

        single_seconds = []
        single_probabilities = []

        for i in range(args.calls):
            row = X_test.iloc[[i]]
            proba, elapsed = timed(lambda: predict(row), synchronize)

            single_seconds.append(elapsed)
            single_probabilities.append(float(proba[0]))

            if (i + 1) % 100 == 0:
                print(f"Single-row calls: {i + 1}/{args.calls}", flush=True)

        gpu_peak_single = peak_gpu_mb(args.device)

        print(f"Batch size: {len(X_test)}", flush=True)

        test_probabilities, seconds = time_batch(
            predict, X_test, args.batch_repeats, synchronize
        )
        batch_seconds = {str(len(X_test)): seconds}

        if args.large_batch_rows:
            X_large = X_test.sample(
                n=args.large_batch_rows,
                replace=True,
                random_state=SEED,
            )

            print(f"Batch size: {len(X_large)}", flush=True)

            _, seconds = time_batch(predict, X_large, args.batch_repeats, synchronize)
            batch_seconds[str(len(X_large))] = seconds

        gpu_peak_batch = peak_gpu_mb(args.device)

    single_ms = np.array(single_seconds) * 1000
    single_probabilities = np.array(single_probabilities)

    difference = np.abs(single_probabilities - test_probabilities[: args.calls])

    model_name = args.model
    if args.estimator_batch_size != 1:
        model_name = f"{args.model}-batch{args.estimator_batch_size}"
    result = {
        "model": model_name,
        "device": args.device,
        "run": args.run,
        "cpu_threads": CPU_THREADS,
        "calls": args.calls,
        "startup_s": startup_s,
        "single_median_ms": float(np.median(single_ms)),
        "single_p95_ms": float(np.percentile(single_ms, 95)),
        "single_max_ms": float(single_ms.max()),
        "batch_seconds": batch_seconds,
        "auc": float(roc_auc_score(y_test, test_probabilities)),
        "max_single_vs_batch_difference": float(difference.max()),
        "gpu_used_before_mb": gpu_before,
        "gpu_used_after_mb": gpu_memory_in_use_mb(),
        "gpu_allocated_after_fit_mb": gpu_after_fit,
        "gpu_peak_startup_mb": gpu_peak_startup,
        "gpu_peak_single_mb": gpu_peak_single,
        "gpu_peak_batch_mb": gpu_peak_batch,
        "ram_peak_after_fit_mb": ram_after_fit,
        "ram_peak_mb": peak_ram_mb(),
    }

    name = f"{model_name}_{args.device}_run{args.run}"
    (output / f"{name}.json").write_text(json.dumps(result, indent=2))

    latency = pd.DataFrame(
        {
            "seconds": single_seconds,
            "probability": single_probabilities,
        }
    )
    latency.index.name = "call"
    latency.to_csv(output / f"{name}_latency.csv")

    print(json.dumps(result))


if __name__ == "__main__":
    main()
