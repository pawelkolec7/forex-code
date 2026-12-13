from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from time import perf_counter

from sklearn.ensemble import RandomForestClassifier

from mlp_features import (
    df_swieczki,
    full_ZZ,
    prepare_features,
    scores_to_metrics,
    SEED,
    data_dir,
)

ZZ_MIN_ZP     = 0.006976203413811969  
ZZ_ILE_ZZ     = 30                    
ZZ_LICZBA_SW  = 13                    
ZZ_DL_ZZ      = 8                      
ZZ_BACKSTEP   = 3                     


RF_OHLC_WINDOW = 10 

RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": None,
    "random_state": SEED,
    "n_jobs": -1,
}

np.random.seed(SEED)


def prepare_zigzag_dataset(
    od: int = 60000,
    do: int = 72000,
    start_val: int = 68000,
    start_test: int = 70000,
):

    df_ZZ = full_ZZ(ZZ_ILE_ZZ, ZZ_MIN_ZP, backstep=ZZ_BACKSTEP)

    df_in_ceny, df_out, pierwsza_sw = prepare_features(
        df_ZZ,
        od,
        do,
        ZZ_DL_ZZ,
        ZZ_LICZBA_SW,
        ZZ_ILE_ZZ,
        ZZ_MIN_ZP,
        backstep=ZZ_BACKSTEP,
    )

    sw_index = np.arange(pierwsza_sw, do + 1)
    df_out.index = sw_index

    train_start = pierwsza_sw
    train_end   = start_val - 1
    val_start   = start_val
    val_end     = start_test - 1
    test_start  = start_test
    test_end    = do

    y_train_df = df_out.loc[train_start:train_end].copy() if train_end >= train_start else df_out.iloc[:0].copy()
    y_val_df   = df_out.loc[val_start:val_end].copy()   if val_end   >= val_start   else df_out.iloc[:0].copy()
    y_test_df  = df_out.loc[test_start:test_end].copy() if test_end  >= test_start  else df_out.iloc[:0].copy()

    if len(y_train_df) > 0:
        m_train = (y_train_df["pivot_bar"] <= train_end)
        y_train_df = y_train_df.loc[m_train]
    if len(y_val_df) > 0:
        m_val = (y_val_df["pivot_bar"] <= val_end)
        y_val_df = y_val_df.loc[m_val]

    train_sw_idx = y_train_df.index.to_numpy(dtype=np.int64)
    val_sw_idx   = y_val_df.index.to_numpy(dtype=np.int64)
    test_sw_idx  = y_test_df.index.to_numpy(dtype=np.int64)

    y_tr = y_train_df["label"].values.astype(np.float32).ravel()
    y_val = y_val_df["label"].values.astype(np.float32).ravel()
    y_te = y_test_df["label"].values.astype(np.float32).ravel()

    borders = (train_start, train_end, val_start, val_end, test_start, test_end)
    return train_sw_idx, y_tr, val_sw_idx, y_val, test_sw_idx, y_te, borders



def build_ohlc_window_features(
    sw_indices: np.ndarray,
    y: np.ndarray,
    window: int = RF_OHLC_WINDOW,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = []
    y_out = []
    sw_out = []

    for sw, target in zip(sw_indices, y):
        if sw - window + 1 < 1:
            continue

        feats = []
        for j in range(window - 1, -1, -1):
            idx = sw - j
            row = df_swieczki.loc[idx]
            feats.extend([row["O"], row["H"], row["L"], row["C"]])

        rows.append(feats)
        y_out.append(target)
        sw_out.append(sw)

    X_out = np.array(rows, dtype=np.float32)
    y_out = np.array(y_out, dtype=np.float32)
    sw_out = np.array(sw_out, dtype=np.int64)

    return X_out, y_out, sw_out



def train_rf_and_eval_val(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    rf_params: dict = RF_PARAMS,
):

    rf = RandomForestClassifier(
        n_estimators=rf_params["n_estimators"],
        max_depth=rf_params["max_depth"],
        random_state=rf_params["random_state"],
        n_jobs=rf_params["n_jobs"],
    )
    rf.fit(X_train, y_train.astype(int))

    val_metrics = {}
    if len(X_val) > 0:
        probs = rf.predict_proba(X_val)[:, 1]
        val_metrics = scores_to_metrics(y_val, probs, thr=0.5, where="val")

    return rf, val_metrics


def refit_trainval_and_eval_test_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    rf_params: dict = RF_PARAMS,
):

    X_trv = np.concatenate([X_train, X_val], axis=0)
    y_trv = np.concatenate([y_train, y_val], axis=0)

    rf = RandomForestClassifier(
        n_estimators=rf_params["n_estimators"],
        max_depth=rf_params["max_depth"],
        random_state=rf_params["random_state"],
        n_jobs=rf_params["n_jobs"],
    )
    rf.fit(X_trv, y_trv.astype(int))

    if len(X_test) == 0:
        return rf, {}

    probs = rf.predict_proba(X_test)[:, 1]
    test_metrics = scores_to_metrics(y_test, probs, thr=0.5, where="test")
    return rf, test_metrics


if __name__ == "__main__":
    od = 60000
    do = 72000
    start_val = 68000
    start_test = 70000

    print(f"Zakres: od={od}, do={do}")
    print(f"Split: train=[{od}, {start_val-1}], val=[{start_val}, {start_test-1}], test=[{start_test}, {do}]")
    print("=== RandomForestClassifier na cechach OHLC ===")

    t0 = perf_counter()

    (
        train_sw_idx,
        y_tr,
        val_sw_idx,
        y_val,
        test_sw_idx,
        y_te,
        borders,
    ) = prepare_zigzag_dataset(
        od=od,
        do=do,
        start_val=start_val,
        start_test=start_test,
    )
    train_start, train_end, val_start, val_end, test_start, test_end = borders

    X_tr, y_tr_rf, train_sw_rf = build_ohlc_window_features(
        train_sw_idx,
        y_tr,
        window=RF_OHLC_WINDOW,
    )
    X_val, y_val_rf, val_sw_rf = build_ohlc_window_features(
        val_sw_idx,
        y_val,
        window=RF_OHLC_WINDOW,
    )
    X_te, y_te_rf, test_sw_rf = build_ohlc_window_features(
        test_sw_idx,
        y_te,
        window=RF_OHLC_WINDOW,
    )

    print(f"train_len={len(X_tr)}, val_len={len(X_val)}, test_len={len(X_te)}")

    _, val_metrics = train_rf_and_eval_val(
        X_tr,
        y_tr_rf,
        X_val,
        y_val_rf,
        RF_PARAMS,
    )

    _, test_metrics = refit_trainval_and_eval_test_rf(
        X_tr,
        y_tr_rf,
        X_val,
        y_val_rf,
        X_te,
        y_te_rf,
        RF_PARAMS,
    )

    elapsed = perf_counter() - t0

    row = {
        "model_type": "rf_ohlc",
        "train_len": len(X_tr),
        "val_len": len(X_val),
        "test_len": len(X_te),
        "train_range": f"{train_start}-{train_end}",
        "val_range": f"{val_start}-{val_end}",
        "test_range": f"{test_start}-{test_end}",
        "time_s": elapsed,
        "rf_n_estimators": RF_PARAMS["n_estimators"],
        "rf_max_depth": RF_PARAMS["max_depth"],
        "rf_window": RF_OHLC_WINDOW,
    }
    if val_metrics:
        row.update(val_metrics)
    if test_metrics:
        row.update(test_metrics)

    print("\n=== PODSUMOWANIE ===")
    for k, v in row.items():
        if isinstance(v, float):
            try:
                print(f"{k}: {v:.6f}")
            except Exception:
                print(f"{k}: {v}")
        else:
            print(f"{k}: {v}")

    out_csv = data_dir / "rf_ohlc_Kier16.csv"
    pd.DataFrame([row]).to_csv(out_csv, index=False)
    print(f"\nZapisano wyniki do: {out_csv}")
