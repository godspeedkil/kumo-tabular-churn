import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from src.telco import load_telco

RESULTS = Path("results/churn")
SPLITS = RESULTS / "splits.json"
CPU_THREADS = 8

torch.set_num_threads(CPU_THREADS)


def sync():
    # CUDA calls are asynchronous, so make sure the work is finished
    # before recording elapsed time.
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def lgbm_default(X_train, y_train, X_test, seed):
    import lightgbm as lgb

    def run(X_context, y_context, X_query):
        model = lgb.LGBMClassifier(random_state=seed, n_jobs=CPU_THREADS, verbose=-1)

        start = time.perf_counter()
        model.fit(X_context, y_context)
        fit_s = time.perf_counter() - start

        start = time.perf_counter()
        proba = np.asarray(model.predict_proba(X_query))[:, 1]
        predict_s = time.perf_counter() - start

        return proba, fit_s, predict_s

    # Warm up on resampled training rows: same shape as the timed run,
    # different content, so no model can reuse work done on the timed data.
    warmup = X_train.sample(n=len(X_train), replace=True, random_state=seed)
    run(warmup, y_train.loc[warmup.index], X_train.iloc[: len(X_test)])
    return run(X_train, y_train, X_test)


def logistic_regression(X_train, y_train, X_test, seed):
    from sklearn.compose import make_column_selector, make_column_transformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    def run(X_context, y_context, X_query):
        # Imputation, scaling and encoding are fitted on the training
        # split only, inside fit(), like the other models' preprocessing.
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
            preprocessing, LogisticRegression(max_iter=1000, random_state=seed)
        )

        start = time.perf_counter()
        model.fit(X_context, y_context)
        fit_s = time.perf_counter() - start

        start = time.perf_counter()
        proba = np.asarray(model.predict_proba(X_query))[:, 1]
        predict_s = time.perf_counter() - start

        return proba, fit_s, predict_s

    warmup = X_train.sample(n=len(X_train), replace=True, random_state=seed)
    run(warmup, y_train.loc[warmup.index], X_train.iloc[: len(X_test)])
    return run(X_train, y_train, X_test)


def kumo_l(X_train, y_train, X_test, seed):
    import sdm

    if not torch.cuda.is_available():
        raise RuntimeError("Kumo-L requires CUDA.")

    device = torch.device("cuda")
    model = sdm.models.KumoTabular(size="large", device=device)

    def run(X_context, y_context, X_query):
        generator = torch.Generator(device=device).manual_seed(seed)

        try:
            sync()
            start = time.perf_counter()

            # Type inference and conversion are part of the benchmark:
            # LightGBM does its equivalent internally during fit(),
            # whereas Kumo exposes them.
            stypes = sdm.infer_stypes(X_context)
            context_table = sdm.TableTensor.from_pandas(
                df=X_context, stypes=stypes, device=device
            )
            target_table = sdm.TableTensor.from_pandas(
                df=y_context.rename("Churn").to_frame(),
                stypes={"Churn": "categorical"},
                device=device,
            )
            with torch.amp.autocast("cuda", torch.float16):
                model.fit(
                    x=context_table,
                    y=target_table,
                    num_estimators=16,
                    generator=generator,
                )

            sync()
            fit_s = time.perf_counter() - start

            start = time.perf_counter()
            query_table = sdm.TableTensor.from_pandas(
                df=X_query, stypes=stypes, device=device
            )
            with torch.inference_mode(), torch.amp.autocast("cuda", torch.float16):
                output = model.predict(query_table)

            # Include the GPU-to-CPU copy and probability extraction in
            # prediction time, as we do for the other models.
            columns = [int(c) for c in output.numerical_columns]
            positive_index = columns.index(1)
            proba = output.numerical.float().cpu().numpy()[:, positive_index]

            sync()
            predict_s = time.perf_counter() - start

            return proba, fit_s, predict_s
        finally:
            model.clear()

    warmup = X_train.sample(n=len(X_train), replace=True, random_state=seed)
    run(warmup, y_train.loc[warmup.index], X_train.iloc[: len(X_test)])
    return run(X_train, y_train, X_test)


def causilo(X_train, y_train, X_test, seed):
    from causilo import CausiloClassifier

    # One object for both runs: the warm-up fit loads the weights, and
    # refitting the same object reuses them, as Kumo's model does.
    model = CausiloClassifier(
        n_estimators=4,
        device="cuda",
        use_kv_cache=True,
        random_state=seed,
    )

    def run(X_context, y_context, X_query):
        sync()
        start = time.perf_counter()
        model.fit(X_context, y_context)
        sync()
        fit_s = time.perf_counter() - start

        start = time.perf_counter()
        positive_index = list(model.classes_).index(
            1
        )  # pyright: ignore[reportAttributeAccessIssue]
        proba = model.predict_proba(X_query)[:, positive_index]
        sync()
        predict_s = time.perf_counter() - start

        return proba, fit_s, predict_s

    warmup = X_train.sample(n=len(X_train), replace=True, random_state=seed)
    run(warmup, y_train.loc[warmup.index], X_train.iloc[: len(X_test)])
    return run(X_train, y_train, X_test)


MODELS = {
    "lgbm-default": lgbm_default,
    "logistic-regression": logistic_regression,
    "kumo-l": kumo_l,
    "causilo": causilo,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    args = parser.parse_args()

    X, y = load_telco()
    splits = json.loads(SPLITS.read_text())

    predictions_dir = RESULTS / "preds"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    with threadpool_limits(limits=CPU_THREADS):
        for seed, split in splits.items():
            train, test = split["train"], split["test"]

            X_train, X_test = X.iloc[train], X.iloc[test]
            y_train, y_test = y.iloc[train], y.iloc[test]

            proba, fit_s, predict_s = MODELS[args.model](
                X_train, y_train, X_test, int(seed)
            )

            np.save(predictions_dir / f"{args.model}_seed{seed}.npy", proba)

            row = {
                "model": args.model,
                "seed": int(seed),
                "auc": roc_auc_score(y_test, proba),
                "log_loss": log_loss(y_test, proba),
                "fit_s": fit_s,
                "predict_s": predict_s,
                "n_train": len(train),
                "n_test": len(test),
                "cpu_threads": CPU_THREADS,
            }
            rows.append(row)
            print(row)

    pd.DataFrame(rows).to_csv(
        RESULTS / f"accuracy_{args.model}.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
