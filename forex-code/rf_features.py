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
    calculate_technical_indicators,
    combine_features,
    create_dataset,
    scores_to_metrics,
    SEED,
    data_dir,
)

ZZ_MIN_ZP     = 0.006976203413811969  
ZZ_ILE_ZZ     = 30                    
ZZ_LICZBA_SW  = 13                    
ZZ_DL_ZZ      = 8                      
ZZ_BACKSTEP   = 3                     

RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": None,
    "random_state": SEED,
    "n_jobs": -1,
}

if __name__ == "__main__":
    od = 60000
    do = 72000
    start_val = 68000
    start_test = 70000

    print(f"=== Random Forest + ZigZag ===")
    t0 = perf_counter()

    df_ZZ = full_ZZ(ZZ_ILE_ZZ, ZZ_MIN_ZP, backstep=ZZ_BACKSTEP)

    df_in_ceny, df_out, pierwsza_sw = prepare_features(
        df_ZZ, od, do, ZZ_DL_ZZ, ZZ_LICZBA_SW, ZZ_ILE_ZZ, ZZ_MIN_ZP, backstep=ZZ_BACKSTEP
    )

    df_ind = calculate_technical_indicators(od, do, len(df_in_ceny))

    df_wej_cale = combine_features(df_in_ceny, df_ind)

    X_tr, y_tr, X_val, y_val, X_te, y_te, borders = create_dataset(
        df_wej_cale, df_out, od, do, pierwsza_sw, ZZ_DL_ZZ, ZZ_LICZBA_SW,
        start_val=start_val, start_test=start_test
    )
    train_start, train_end, val_start, val_end, test_start, test_end = borders

    print(f"Dane gotowe. Train: {len(X_tr)}, Val: {len(X_val)}, Test: {len(X_te)}")

    rf = RandomForestClassifier(**RF_PARAMS)
    rf.fit(X_tr, y_tr.astype(int))

    val_probs = rf.predict_proba(X_val)[:, 1]
    val_metrics = scores_to_metrics(y_val, val_probs, thr=0.5, where="val")

    X_trv = np.concatenate([X_tr, X_val], axis=0)
    y_trv = np.concatenate([y_tr, y_val], axis=0)
    
    rf_final = RandomForestClassifier(**RF_PARAMS)
    rf_final.fit(X_trv, y_trv.astype(int))

    test_probs = rf_final.predict_proba(X_te)[:, 1]
    test_metrics = scores_to_metrics(y_te, test_probs, thr=0.5, where="test")

    elapsed = perf_counter() - t0

    row = {
        "model_type": "rf_custom_fe",
        "train_len": len(X_tr),
        "val_len": len(X_val),
        "test_len": len(X_te),
        "time_s": elapsed,
    }
    row.update(val_metrics)
    row.update(test_metrics)

    print("\n=== PODSUMOWANIE ===")
    for k, v in row.items():
        print(f"{k}: {v}")

    out_csv = data_dir / "rf_features_Kier16.csv"
    pd.DataFrame([row]).to_csv(out_csv, index=False)
    print(f"\nWyniki zapisano do: {out_csv}")