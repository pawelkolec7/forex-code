from __future__ import annotations
import numpy as np
import pandas as pd
import torch
import optuna
from pathlib import Path
from time import perf_counter

from mlp_features import (
    df_swieczki,
    full_ZZ,
    label_next_pivot,
    MLP,
    train_select_by_val_MCC,
    refit_trainval_and_eval_test,
    scores_to_metrics,
    HYPERPARAMS,
    SEED,
    data_dir,
)

MLP_OHLC_WINDOW = 10 

ZZ_MIN_ZP     = 0.006976203413811969  
ZZ_ILE_ZZ     = 30                    
ZZ_LICZBA_SW  = 13                    
ZZ_DL_ZZ      = 8                      
ZZ_BACKSTEP   = 3   

def build_normalized_ohlc_features(sw_indices: np.ndarray, y: np.ndarray, window: int = MLP_OHLC_WINDOW):
    rows, y_out = [], []
    for sw, target in zip(sw_indices, y):
        if sw - window + 1 < 1:
            continue
        
        current_open = df_swieczki.loc[sw + 1, "O"]
        
        feats = []
        for j in range(window - 1, -1, -1):
            row = df_swieczki.loc[sw - j]
            feats.extend([
                (row["O"] - current_open) * 100.0,
                (row["H"] - current_open) * 100.0,
                (row["L"] - current_open) * 100.0,
                (row["C"] - current_open) * 100.0
            ])
        
        rows.append(feats)
        y_out.append(target)
        
    return np.array(rows, dtype=np.float32), np.array(y_out, dtype=np.float32)

def prepare_hybrid_indices(od, do, start_val, start_test):
    df_ZZ = full_ZZ(ZZ_ILE_ZZ, ZZ_MIN_ZP, backstep=ZZ_BACKSTEP)
    
    res = []
    for sw in range(od, do + 1):
        lab, piv_bar = label_next_pivot(sw, df_ZZ, df_swieczki["O"])
        res.append([lab, piv_bar])
    
    df_out = pd.DataFrame(res, index=range(od, do + 1), columns=["label", "pivot_bar"])
    
    y_tr = df_out.loc[od:start_val-1].dropna()
    y_tr = y_tr.loc[y_tr["pivot_bar"] < start_val]
    
    y_val = df_out.loc[start_val:start_test-1].dropna()
    y_val = y_val.loc[y_val["pivot_bar"] < start_test]
    
    y_te = df_out.loc[start_test:do].dropna()
    
    return y_tr, y_val, y_te

def objective(trial):
    h1 = trial.suggest_categorical("h1", [48, 64, 80, 96])
    h2 = trial.suggest_categorical("h2", [16, 32, 48])
    learning_rate = trial.suggest_float("learning_rate", 3e-5, 7e-5, log=True)
    batch_size = trial.suggest_categorical("batch_size", [32, 64])
    dropout_p = trial.suggest_float("dropout_p", 0.5, 0.7)

    hyper = HYPERPARAMS.copy()
    hyper.update({
        "hidden_sizes": [h1, h2],
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "dropout_p": dropout_p
    })

    od = 60000
    do = 72000
    start_val = 68000
    start_test = 70000
    y_tr_df, y_val_df, _ = prepare_hybrid_indices(od, do, start_val, start_test)
    
    X_tr, y_tr = build_normalized_ohlc_features(y_tr_df.index.to_numpy(), y_tr_df["label"].values)
    X_val, y_val = build_normalized_ohlc_features(y_val_df.index.to_numpy(), y_val_df["label"].values)

    _, val_metrics = train_select_by_val_MCC(X_tr, y_tr, X_val, y_val, hyper)
    return val_metrics.get("val_MCC", float("nan"))

if __name__ == "__main__":
    od = 60000
    do = 72000
    start_val = 68000
    start_test = 70000
    print(f"=== Hybryda 2: MLP + surowe OHLC + OPTUNA ===")
    
    study = optuna.create_study(
        study_name="mlp_raw_ohlc_optuna",
        direction="maximize",
        storage="sqlite:///optuna_mlp_ohlc_Kier16.db",
        load_if_exists=True
    )
    
    study.optimize(objective, n_trials=50)

    print("\nNajlepsze parametry dla hybrydy OHLC:")
    print(study.best_params)

    best = study.best_params
    best_hyper = HYPERPARAMS.copy()
    best_hyper.update({
        "hidden_sizes": [best["h1"], best["h2"]],
        "learning_rate": best["learning_rate"],
        "batch_size": best["batch_size"],
        "dropout_p": best["dropout_p"]
    })

    y_tr_df, y_val_df, y_te_df = prepare_hybrid_indices(od, do, start_val, start_test)
    X_tr, y_tr = build_normalized_ohlc_features(y_tr_df.index.to_numpy(), y_tr_df["label"].values)
    X_val, y_val = build_normalized_ohlc_features(y_val_df.index.to_numpy(), y_val_df["label"].values)
    X_te, y_te = build_normalized_ohlc_features(y_te_df.index.to_numpy(), y_te_df["label"].values)

    _, test_metrics = refit_trainval_and_eval_test(X_tr, y_tr, X_val, y_val, X_te, y_te, best_hyper)

    row = {**best, **test_metrics, "model": "mlp_ohlc"}
    out_csv = data_dir / "mlp_ohlc_Kier16.csv"
    pd.DataFrame([row]).to_csv(out_csv, index=False)
    
    print("\n=== FINALNE WYNIKI TESTOWE ===")
    for k, v in test_metrics.items():
        print(f"{k}: {v}")