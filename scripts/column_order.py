import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.telco import load_telco

RESULTS = Path("results/churn")
SPLITS = RESULTS / "splits.json"
OUTPUT = RESULTS / "column_order"
SEED = 0
REPEATS = 3
SHUFFLES = 8


def make_kumo_l():
    import sdm

    device = torch.device("cuda")
    model = sdm.models.KumoTabular(size="large", device=device)

    def predict(X_train, y_train, X_test):
        generator = torch.Generator(device=device).manual_seed(SEED)
        stypes = sdm.infer_stypes(X_train)

        context = sdm.TableTensor.from_pandas(df=X_train, stypes=stypes, device=device)
        target = sdm.TableTensor.from_pandas(
            df=y_train.rename("Churn").to_frame(),
            stypes={"Churn": "categorical"},
            device=device,
        )
        query = sdm.TableTensor.from_pandas(df=X_test, stypes=stypes, device=device)

        try:
            with torch.amp.autocast("cuda", torch.float16):
                model.fit(
                    x=context,
                    y=target,
                    num_estimators=16,
                    generator=generator,
                )

            with torch.inference_mode(), torch.amp.autocast("cuda", torch.float16):
                output = model.predict(query)

            columns = [int(c) for c in output.numerical_columns]
            return output.numerical.float().cpu().numpy()[:, columns.index(1)]
        finally:
            model.clear()

    return predict


def make_causilo():
    from causilo import CausiloClassifier

    model = CausiloClassifier(
        n_estimators=8,
        device="cuda",
        use_kv_cache=True,
        random_state=SEED,
    )

    def predict(X_train, y_train, X_test):
        model.fit(X_train, y_train)
        idx = list(model.classes_).index(1)
        return model.predict_proba(X_test)[:, idx]

    return predict


def summarize(model_name, probabilities, y_test):
    reference = probabilities["original_0"].to_numpy()
    repeats = probabilities.iloc[:, 1:REPEATS].to_numpy()
    shuffles = probabilities.iloc[:, REPEATS:].to_numpy()

    # Count customers that flip at least once against the reference.
    labels = reference[:, None] >= 0.5
    repeat_flips = ((repeats >= 0.5) != labels).any(axis=1)
    shuffle_flips = ((shuffles >= 0.5) != labels).any(axis=1)

    repeat_change = np.abs(repeats - reference[:, None])
    shuffle_change = np.abs(shuffles - reference[:, None])

    base_error = 1 - roc_auc_score(y_test, reference)
    errors = [base_error]
    for proba in shuffles.T:
        errors.append(1 - roc_auc_score(y_test, proba))

    distance = np.abs(reference[shuffle_flips] - 0.5)

    return {
        "model": model_name,
        "test_customers": len(reference),
        "flipped_in_repeats": int(repeat_flips.sum()),
        "flipped_in_shuffles": int(shuffle_flips.sum()),
        "flipped_in_shuffles_only": int((shuffle_flips & ~repeat_flips).sum()),
        "flip_rate_shuffles": shuffle_flips.mean(),
        "relative_error_range": (max(errors) - min(errors)) / base_error,
        "mean_change_shuffles": shuffle_change.mean(),
        "max_change_shuffles": shuffle_change.max(),
        "max_change_repeats": repeat_change.max(),
        "furthest_flip_from_half": distance.max() if len(distance) else np.nan,
    }


def main():
    X, y = load_telco()
    split = json.loads(SPLITS.read_text())[str(SEED)]

    X_train, X_test = X.iloc[split["train"]], X.iloc[split["test"]]
    y_train, y_test = y.iloc[split["train"]], y.iloc[split["test"]]

    rng = np.random.default_rng(SEED)
    columns = list(X.columns)

    orders = {f"original_{i}": columns for i in range(REPEATS)}
    for i in range(SHUFFLES):
        orders[f"shuffle_{i}"] = list(rng.permutation(columns))

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "orders.json").write_text(json.dumps(orders, indent=2))

    models = {
        "kumo-l": make_kumo_l,
        "causilo": make_causilo,
    }

    rows = []
    for model_name, make_model in models.items():
        predict = make_model()
        predictions = {}

        for name, order in orders.items():
            print(f"{model_name}: {name}", flush=True)
            predictions[name] = predict(X_train[order], y_train, X_test[order])

        probabilities = pd.DataFrame(predictions)
        probabilities.to_csv(OUTPUT / f"probabilities_{model_name}.csv", index=False)
        rows.append(summarize(model_name, probabilities, y_test))

    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    print(summary.T.to_string(header=False))


if __name__ == "__main__":
    main()
