#!/usr/bin/env python3
"""Train, cross-validate, and export a $0-inference Long-Stay Risk model for PetFinder.my.

Pure NumPy + stdlib: zero dependency drift, deterministic 5-fold stratified CV,
exact Newton-IRLS L2 Logistic Regression exported directly to client-side JSON (<5 KB).
Target: long_stay = 1 if AdoptionSpeed == 4 (>100 days / not adopted within 100 days).
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
from typing import Dict, List, Tuple

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "web"
OUT.mkdir(parents=True, exist_ok=True)


def safe_float(val: str, default: float = 0.0) -> float:
    try:
        return float(val) if val not in ("", None) else default
    except ValueError:
        return default


def load_lookup(path: pathlib.Path, key_col: str, val_col: str) -> Dict[int, str]:
    out: Dict[int, str] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            try:
                out[int(r[key_col])] = r[val_col].strip()
            except (KeyError, ValueError):
                continue
    return out


def extract_features(row: dict) -> List[float]:
    pet_type = safe_float(row.get("Type"))
    is_cat = 1.0 if pet_type == 2 else 0.0
    age = max(0.0, safe_float(row.get("Age")))
    log_age = math.log1p(age)
    is_puppy_kitten = 1.0 if age <= 3 else 0.0
    is_senior = 1.0 if age >= 36 else 0.0

    breed1 = int(safe_float(row.get("Breed1")))
    breed2 = int(safe_float(row.get("Breed2")))
    is_mixed = 1.0 if (breed1 in (307, 266, 265, 299) or (breed2 not in (0, breed1))) else 0.0

    gender = int(safe_float(row.get("Gender")))
    is_female = 1.0 if gender == 2 else 0.0
    is_group = 1.0 if gender == 3 else 0.0

    mat_size = safe_float(row.get("MaturitySize"), 2.0)
    fur_len = safe_float(row.get("FurLength"), 1.0)
    is_long_fur = 1.0 if fur_len >= 3 else 0.0

    vacc = int(safe_float(row.get("Vaccinated"), 3))
    deworm = int(safe_float(row.get("Dewormed"), 3))
    steril = int(safe_float(row.get("Sterilized"), 3))
    health = int(safe_float(row.get("Health"), 1))

    vaccinated_yes = 1.0 if vacc == 1 else 0.0
    dewormed_yes = 1.0 if deworm == 1 else 0.0
    sterilized_yes = 1.0 if steril == 1 else 0.0
    medical_unknown = 1.0 if (vacc == 3 or deworm == 3 or steril == 3) else 0.0
    has_injury = 1.0 if health >= 2 else 0.0

    qty = max(1.0, safe_float(row.get("Quantity"), 1.0))
    log_qty = math.log1p(qty - 1.0)
    fee = max(0.0, safe_float(row.get("Fee")))
    has_fee = 1.0 if fee > 0 else 0.0
    log_fee = math.log1p(fee)

    photo_amt = max(0.0, safe_float(row.get("PhotoAmt")))
    log_photos = math.log1p(photo_amt)
    zero_photos = 1.0 if photo_amt == 0 else 0.0
    video_amt = max(0.0, safe_float(row.get("VideoAmt")))
    has_video = 1.0 if video_amt > 0 else 0.0

    name = (row.get("Name") or "").strip().lower()
    has_name = 1.0 if (len(name) >= 2 and name not in ("no name", "noname", "none", "n/a", "unnamed")) else 0.0

    desc = (row.get("Description") or "").strip()
    log_desc_len = math.log1p(len(desc))
    no_desc = 1.0 if len(desc) < 20 else 0.0

    # Interaction: healthy young pet vs older/unknown medical
    return [
        is_cat,
        log_age,
        is_puppy_kitten,
        is_senior,
        is_mixed,
        is_female,
        is_group,
        mat_size,
        is_long_fur,
        vaccinated_yes,
        dewormed_yes,
        sterilized_yes,
        medical_unknown,
        has_injury,
        log_qty,
        has_fee,
        log_fee,
        log_photos,
        zero_photos,
        has_video,
        has_name,
        log_desc_len,
        no_desc,
    ]


FEATURE_NAMES = [
    "is_cat",
    "log_age",
    "is_puppy_kitten",
    "is_senior",
    "is_mixed",
    "is_female",
    "is_group",
    "maturity_size",
    "is_long_fur",
    "vaccinated_yes",
    "dewormed_yes",
    "sterilized_yes",
    "medical_unknown",
    "has_injury",
    "log_qty",
    "has_fee",
    "log_fee",
    "log_photos",
    "zero_photos",
    "has_video",
    "has_name",
    "log_desc_len",
    "no_desc",
]


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic_irls(X: np.ndarray, y: np.ndarray, l2: float = 2.0, iters: int = 25) -> Tuple[np.ndarray, float]:
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(d + 1)
    reg = np.eye(d + 1) * l2
    reg[0, 0] = 0.0  # do not regularize intercept
    for _ in range(iters):
        p = sigmoid(Xb @ w)
        W = np.clip(p * (1.0 - p), 1e-6, 0.25)
        grad = Xb.T @ (p - y) + reg @ w
        H = (Xb.T * W) @ Xb + reg + np.eye(d + 1) * 1e-6
        step = np.linalg.solve(H, grad)
        w -= step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return w[1:], float(w[0])


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = y_score[order]
    n = len(y_true)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    pos = y_true == 1
    n_pos = int(np.sum(pos))
    n_neg = n - n_pos
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score)
    y = y_true[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(float(np.sum(y)), 1.0)
    # Step integral
    prev_rec = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - prev_rec) * prec))


def stratified_kfold(y: np.ndarray, k: int = 5, seed: int = 42) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        for i, v in enumerate(idx):
            folds[i % k].append(int(v))
    return [np.array(sorted(f), dtype=int) for f in folds]


def main() -> None:
    train_path = DATA / "train.csv"
    assert train_path.exists(), f"Missing {train_path}"

    rows = []
    with train_path.open(encoding="utf-8", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            if "AdoptionSpeed" not in r or r["AdoptionSpeed"] == "":
                continue
            rows.append(r)

    n = len(rows)
    assert n > 10000, f"Unexpectedly small train.csv: {n}"
    speeds = np.array([int(float(r["AdoptionSpeed"])) for r in rows], dtype=int)
    y = (speeds == 4).astype(np.float64)
    X_raw = np.array([extract_features(r) for r in rows], dtype=np.float64)

    # Class distribution + descriptive insights
    class_counts = {str(c): int(np.sum(speeds == c)) for c in range(5)}
    base_rate = float(np.mean(y))
    dog_rate = float(np.mean(y[X_raw[:, 0] == 0]))
    cat_rate = float(np.mean(y[X_raw[:, 0] == 1]))
    zero_photo_rate = float(np.mean(y[X_raw[:, 18] == 1]))
    multi_photo_rate = float(np.mean(y[X_raw[:, 17] >= math.log1p(4)]))
    no_desc_rate = float(np.mean(y[X_raw[:, 22] == 1]))
    named_rate = float(np.mean(y[X_raw[:, 20] == 1]))
    unnamed_rate = float(np.mean(y[X_raw[:, 20] == 0]))
    steril_rate = float(np.mean(y[X_raw[:, 11] == 1]))
    non_steril_rate = float(np.mean(y[X_raw[:, 11] == 0]))

    # 5-fold stratified CV with leakage-free per-fold standardization
    folds = stratified_kfold(y, k=5, seed=42)
    oof = np.zeros(n, dtype=np.float64)
    fold_aucs = []
    for k in range(5):
        val_idx = folds[k]
        trn_idx = np.setdiff1d(np.arange(n), val_idx)
        mu = X_raw[trn_idx].mean(axis=0)
        sd = np.where(X_raw[trn_idx].std(axis=0) < 1e-8, 1.0, X_raw[trn_idx].std(axis=0))
        X_trn = (X_raw[trn_idx] - mu) / sd
        X_val = (X_raw[val_idx] - mu) / sd
        w, b = fit_logistic_irls(X_trn, y[trn_idx], l2=4.0)
        preds = sigmoid(X_val @ w + b)
        oof[val_idx] = preds
        fold_aucs.append(roc_auc(y[val_idx], preds))

    overall_auc = roc_auc(y, oof)
    overall_pr = pr_auc(y, oof)
    brier = float(np.mean((oof - y) ** 2))
    brier_const = float(np.mean((base_rate - y) ** 2))
    brier_skill = 1.0 - brier / brier_const

    # Decile capture / lift
    top10_cut = np.quantile(oof, 0.90)
    top20_cut = np.quantile(oof, 0.80)
    top10_rate = float(np.mean(y[oof >= top10_cut]))
    top20_rate = float(np.mean(y[oof >= top20_cut]))
    top10_lift = top10_rate / base_rate
    top20_capture = float(np.sum(y[oof >= top20_cut]) / np.sum(y))

    # Full fit for client-side $0 inference export
    mu_full = X_raw.mean(axis=0)
    sd_full = np.where(X_raw.std(axis=0) < 1e-8, 1.0, X_raw.std(axis=0))
    w_full, b_full = fit_logistic_irls((X_raw - mu_full) / sd_full, y, l2=4.0)

    # Unstandardize weights so JS computes raw linear dot product directly
    w_raw = w_full / sd_full
    b_raw = b_full - float(np.sum(w_full * mu_full / sd_full))

    # Verify raw-weight parity (fail-closed gate R8)
    p_std = sigmoid(((X_raw - mu_full) / sd_full) @ w_full + b_full)
    p_raw = sigmoid(X_raw @ w_raw + b_raw)
    max_diff = float(np.max(np.abs(p_std - p_raw)))
    assert max_diff < 1e-10, f"Unstandardized parity failed: {max_diff}"
    assert overall_auc > 0.65, f"AUC unexpectedly weak: {overall_auc}"

    # Sample anonymized real profiles for interactive demo (using IDs only, no external scraping)
    breeds = load_lookup(DATA / "PetFinder-BreedLabels.csv", "BreedID", "BreedName")
    states = load_lookup(DATA / "PetFinder-StateLabels.csv", "StateID", "StateName")
    order_risk = np.argsort(-oof)
    sample_indices = list(order_risk[:4]) + list(order_risk[len(order_risk) // 2 : len(order_risk) // 2 + 2]) + list(order_risk[-2:])
    demo_cases = []
    for idx in sample_indices:
        r = rows[int(idx)]
        b_id = int(safe_float(r.get("Breed1")))
        s_id = int(safe_float(r.get("State")))
        demo_cases.append({
            "pet_id": r["PetID"],
            "name": (r.get("Name") or "Unnamed").strip() or "Unnamed",
            "species": "Cat" if int(safe_float(r.get("Type"))) == 2 else "Dog",
            "breed": breeds.get(b_id, f"Breed #{b_id}"),
            "state": states.get(s_id, f"State #{s_id}"),
            "age_months": int(safe_float(r.get("Age"))),
            "photos": int(safe_float(r.get("PhotoAmt"))),
            "desc_len": len((r.get("Description") or "").strip()),
            "fee": int(safe_float(r.get("Fee"))),
            "vaccinated": int(safe_float(r.get("Vaccinated"), 3)),
            "dewormed": int(safe_float(r.get("Dewormed"), 3)),
            "sterilized": int(safe_float(r.get("Sterilized"), 3)),
            "gender": int(safe_float(r.get("Gender"), 1)),
            "maturity_size": int(safe_float(r.get("MaturitySize"), 2)),
            "fur_length": int(safe_float(r.get("FurLength"), 1)),
            "health": int(safe_float(r.get("Health"), 1)),
            "quantity": int(safe_float(r.get("Quantity"), 1)),
            "video_amt": int(safe_float(r.get("VideoAmt"))),
            "is_mixed": int(X_raw[idx, 4]),
            "oof_risk": round(float(oof[idx]), 4),
            "actual_speed": int(speeds[idx]),
        })

    # Compute top standardized risk drivers
    drivers = sorted(
        [{"feature": FEATURE_NAMES[i], "std_coef": round(float(w_full[i]), 4), "raw_coef": round(float(w_raw[i]), 6)}
         for i in range(len(FEATURE_NAMES))],
        key=lambda d: abs(d["std_coef"]),
        reverse=True,
    )

    # Export client-side model payload
    artifact = {
        "model": "L2-Logistic-IRLS (5-fold stratified CV)",
        "target": "AdoptionSpeed == 4 (>100 days / high long-stay risk)",
        "dataset": "PetFinder.my Adoption Prediction starter train.csv (permitted historic data)",
        "n_rows": n,
        "base_rate": round(base_rate, 5),
        "class_counts": class_counts,
        "cv_metrics": {
            "oof_roc_auc": round(overall_auc, 4),
            "fold_aucs": [round(x, 4) for x in fold_aucs],
            "oof_pr_auc": round(overall_pr, 4),
            "brier": round(brier, 4),
            "brier_skill_score": round(brier_skill, 4),
            "top_10pct_long_stay_rate": round(top10_rate, 4),
            "top_10pct_lift": round(top10_lift, 3),
            "top_20pct_capture_rate": round(top20_capture, 4),
            "parity_max_abs_diff": max_diff,
        },
        "descriptive_rates": {
            "dog_long_stay": round(dog_rate, 4),
            "cat_long_stay": round(cat_rate, 4),
            "zero_photo_long_stay": round(zero_photo_rate, 4),
            "four_plus_photo_long_stay": round(multi_photo_rate, 4),
            "no_desc_long_stay": round(no_desc_rate, 4),
            "named_long_stay": round(named_rate, 4),
            "unnamed_long_stay": round(unnamed_rate, 4),
            "sterilized_long_stay": round(steril_rate, 4),
            "non_sterilized_long_stay": round(non_steril_rate, 4),
        },
        "features": FEATURE_NAMES,
        "intercept": round(b_raw, 8),
        "weights": [round(float(x), 8) for x in w_raw],
        "top_drivers": drivers[:10],
        "demo_cases": demo_cases,
    }
    out_path = OUT / "model_weights.json"
    out_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")

    # Save concise audit summary
    print(f"N_ROWS={n} | BASE_RATE={base_rate:.4f} | CLASSES={class_counts}")
    print(f"OOF_ROC_AUC={overall_auc:.4f} | FOLDS={[round(x, 4) for x in fold_aucs]}")
    print(f"OOF_PR_AUC={overall_pr:.4f} | BRIER={brier:.4f} | BSS={brier_skill:.4f}")
    print(f"TOP10_RATE={top10_rate:.4f} ({top10_lift:.2f}x lift) | TOP20_CAPTURE={top20_capture:.4f}")
    print(f"ZERO_PHOTO={zero_photo_rate:.4f} vs 4+_PHOTO={multi_photo_rate:.4f}")
    print(f"STERILIZED={steril_rate:.4f} vs NOT={non_steril_rate:.4f}")
    print(f"NAMED={named_rate:.4f} vs UNNAMED={unnamed_rate:.4f} | NO_DESC={no_desc_rate:.4f}")
    print(f"RAW_PARITY_MAX_DIFF={max_diff:.2e} | EXPORT={out_path} ({out_path.stat().st_size} B)")
    print("TOP_DRIVERS:")
    for d in drivers[:8]:
        print(f"  {d['feature']:<18} std_coef={d['std_coef']:+.4f}")


if __name__ == "__main__":
    main()
