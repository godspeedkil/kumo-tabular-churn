import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score

from src.telco import load_telco

RESULTS = Path("results/churn")
SPLITS = RESULTS / "splits.json"


def sync():
    # CUDA calls are asynchronous, so make sure the work is finished
    # before recording elapsed time.
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def lgbm_default(X_train, y_train, X_test, seed):
    import lightgbm as lgb

    model = lgb.LGBMClassifier(random_state=seed, verbose=-1)

    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_s = time.perf_counter() - start

    start = time.perf_counter()
    proba = np.asarray(model.predict_proba(X_test))[:, 1]
    predict_s = time.perf_counter() - start

    return proba, fit_s, predict_s


def kumo_l(X_train, y_train, X_test, seed):
    import sdm

    if not torch.cuda.is_available():
        raise RuntimeError("Kumo-L requires CUDA.")

    device = torch.device("cuda")
    stypes = sdm.infer_stypes(X_train)
    model = sdm.models.KumoTabular(size="large", device=device)

    def run(X_context, y_context, X_query):
        generator = torch.Generator(device=device).manual_seed(seed)

        try:
            sync()
            start = time.perf_counter()

            # Conversion is part of the benchmark: LightGBM does its
            # equivalent internally during fit(), whereas Kumo exposes it.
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

    # Warm up with the same shapes used in the measured run. This also
    # gives Triton a chance to compile kernels before timing.
    run(X_train, y_train, X_train.iloc[: len(X_test)])

    return run(X_train, y_train, X_test)


def causilo(X_train, y_train, X_test, seed):
    from causilo import CausiloClassifier

    def run(X_context, y_context, X_query):
        model = CausiloClassifier(random_state=seed)

        sync()
        start = time.perf_counter()
        model.fit(X_context, y_context)
        sync()
        fit_s = time.perf_counter() - start

        start = time.perf_counter()
        proba = model.predict_proba(X_query)[:, list(model.classes_).index(1)]
        sync()
        predict_s = time.perf_counter() - start

        return proba, fit_s, predict_s

    # Causilo loads its weights on the first fit, so warm up with the
    # same shapes before timing.
    run(X_train, y_train, X_train.iloc[: len(X_test)])

    return run(X_train, y_train, X_test)


MODELS = {
    "lgbm-default": lgbm_default,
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
        }
        rows.append(row)
        print(row)

    pd.DataFrame(rows).to_csv(
        RESULTS / f"accuracy_{args.model}.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
