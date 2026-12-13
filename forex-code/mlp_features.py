from __future__ import annotations
import numpy as np
import pandas as pd
from collections import deque
from pathlib import Path
from time import perf_counter
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss,
)
import optuna


# -- Hiperparametry -- 
HYPERPARAMS = {
    "hidden_sizes": [64, 32],
    "output_dim": 1,
    "learning_rate": 0.00004,
    "batch_size": 32,
    "epochs": 100,
    "dropout_p": 0.6,
    "weight_decay": 0.0002,
}

SEED = 42

data_dir = Path(r"C:\Users\pawel\inzynierkaAI")
data_dir.mkdir(parents=True, exist_ok=True)
notowania = Path(r"C:\Users\pawel\inzynierkaAI\Notowania")
filename = "EURUSD_H1_01.01.2010-31.12.2024_Duk.csv"

df_swieczki = pd.read_csv(
    notowania / filename, header=None, usecols=[1, 2, 3, 4], names=["O", "H", "L", "C"]
)
df_swieczki.index = range(1, len(df_swieczki.index) + 1)

# -- ZigZag / etykiety --
def full_ZZ(ileZZ, minzmnpkt, backstep):
    H = df_swieczki["H"].values
    L = df_swieczki["L"].values
    prevH, prevL = deque(), deque()
    pivots = []
    last_pivot = None
    last_n = 0
    for i, (h, l) in enumerate(zip(H, L)):
        bar = i + 1
        if len(prevH) == ileZZ:
            local_max = max(prevH)
            local_min = min(prevL)
            isPeak = (h >= local_max)
            isTrough = (l <= local_min)
            if isPeak ^ isTrough:
                typ = 1 if isPeak else -1
                price = h if isPeak else l
                if last_n == 0:
                    pivots.append((bar, price, typ))
                    last_pivot = (bar, price, typ)
                    last_n = 1
                else:
                    lb, lp_price, lp_typ = last_pivot
                    if lp_typ * typ == -1:
                        if abs(price - lp_price) > minzmnpkt and (bar - lb) >= backstep:
                            pivots.append((bar, price, typ))
                            last_pivot = (bar, price, typ)
                            last_n += 1
                    else:
                        if (price - lp_price) * typ > 0:
                            pivots[-1] = (bar, price, typ)
                            last_pivot = (bar, price, typ)
        prevH.append(h)
        prevL.append(l)
        if len(prevH) > ileZZ:
            prevH.popleft()
            prevL.popleft()
    return pd.DataFrame(pivots, columns=["bar", "price", "type"])

def update_zigzag(bar:int, last_row:tuple, last_count:int,
                 H:np.ndarray, L:np.ndarray, ileZZ:int, minzp:float, backstep:int) -> tuple:
    idx = bar - 1
    start = max(0, idx - ileZZ)
    segH, segL = H[start:idx+1], L[start:idx+1]
    is_peak   = int(H[idx] >= segH.max())
    is_trough = int(L[idx] <= segL.min())
    if is_peak + is_trough != 1:
        return last_row, last_count, 0
    typ   = 1 if is_peak else -1
    price = H[idx] if is_peak else L[idx]
    new_row = (bar, price, typ)
    if last_count == 0:
        return new_row, 1, 1
    prev_bar, prev_price, prev_typ = last_row
    if prev_typ * typ == -1:
        if abs(price - prev_price) > minzp and (bar - prev_bar) >= backstep:
            return new_row, last_count + 1, 1
        else:
            return last_row, last_count, 0
    else:
        if (price - prev_price) * typ > 0:
            return last_row, last_count, 0
        else:
            return last_row, last_count, 0


def label_next_pivot(sw:int, df_zz_all:pd.DataFrame, O:pd.Series) -> tuple[float, float]:
    try:
        next_open = O.loc[sw + 1]
    except KeyError:
        return np.nan, np.nan
    mask = df_zz_all["bar"] > sw
    if not mask.any():
        return np.nan, np.nan
    piv = df_zz_all.loc[mask, :].iloc[0]
    pivot_bar = float(piv["bar"])
    pivot_price = float(piv["price"])
    label = 1.0 if pivot_price > next_open else 0.0
    return label, pivot_bar

# -- Budowa cech --
def prepare_features(df_zz_all, od, do, dl_zz, liczba_sw, ile_zz, min_zp, backstep):
    H = df_swieczki["H"].values
    L = df_swieczki["L"].values
    C = df_swieczki["C"]

    rows_input, rows_output = [], []
    piv_deque = deque(maxlen=dl_zz + 1)
    last_row = None
    last_count = 0

    for sw in tqdm(range(od, do + 1), desc="Budowa datasetów", unit="świeca"):
        new_row, new_count, flag = update_zigzag(sw, last_row, last_count, H, L, ile_zz, min_zp, backstep)
        if flag == 1 and last_row is not None:
            piv_deque.append(last_row)
        last_row, last_count = new_row, new_count

        all_dyn = list(piv_deque)
        if last_row is not None:
            all_dyn.append(last_row)

        needed = dl_zz + 1
        slice_piv = all_dyn[-needed:] if len(all_dyn) >= needed else all_dyn
        prices = [p[1] for p in slice_piv]
        if len(prices) < needed:
            prices = [np.nan] * (needed - len(prices)) + prices

        closes = []
        for j in range(liczba_sw - 1, -1, -1):
            idx = sw - j
            closes.append(C.loc[idx] if idx >= 1 else np.nan)

        rows_input.append(prices + closes)
        lab, piv_bar = label_next_pivot(sw, df_zz_all, df_swieczki["O"])
        rows_output.append([lab, piv_bar])

    cols_input = [f"ZZ_price_{k+1}" for k in range(dl_zz + 1)] + [f"C_close_{k+1}" for k in range(liczba_sw)]
    df_input  = pd.DataFrame(rows_input,  index=range(od, do + 1), columns=cols_input)
    df_output = pd.DataFrame(rows_output, index=range(od, do + 1), columns=["label", "pivot_bar"])

    valid = df_input.notna().all(axis=1) & df_output["label"].notna()
    df_wej_f = df_input.loc[valid].reset_index(drop=True)
    df_wyj_f = df_output.loc[valid].reset_index(drop=True)

    pierwsza_sw = od + (len(df_input) - len(df_wej_f))
    return df_wej_f, df_wyj_f, pierwsza_sw

# -- Wskaźniki --
def calculate_technical_indicators(od, do, m):
    sma_short, sma_mid, sma_long = 5, 20, 50
    ema_periods = [5, 20, 50]
    macd_fast, macd_slow, macd_sig = 12, 26, 9
    rsi_period = 14
    stoch_k, stoch_d = 14, 3
    atr_period = 14
    cci_period = 20
    mom_period = 10

    df_range = df_swieczki.loc[od:do].copy()
    Close = df_range["C"].to_numpy()
    High  = df_range["H"].to_numpy()
    Low   = df_range["L"].to_numpy()
    N = len(df_range)

    SMA5  = pd.Series(Close).rolling(window=sma_short, min_periods=sma_short).mean().to_numpy()
    SMA20 = pd.Series(Close).rolling(window=sma_mid  , min_periods=sma_mid  ).mean().to_numpy()
    SMA50 = pd.Series(Close).rolling(window=sma_long , min_periods=sma_long ).mean().to_numpy()

    def ema(arr, period):
        a = 2 / (period + 1)
        out = np.full_like(arr, np.nan, dtype=float)
        if len(arr) >= period:
            out[period - 1] = arr[:period].mean()
            for t in range(period, len(arr)):
                out[t] = a * arr[t] + (1 - a) * out[t - 1]
        return out

    EMA5, EMA20, EMA50 = ema(Close, ema_periods[0]), ema(Close, ema_periods[1]), ema(Close, ema_periods[2])
    EMA12, EMA26 = ema(Close, macd_fast), ema(Close, macd_slow)
    MACD = EMA12 - EMA26

    Signal = np.full_like(Close, np.nan, dtype=float)
    valid = ~np.isnan(MACD)
    if valid.sum() >= macd_sig:
        idxs = np.flatnonzero(valid)
        start = idxs[0] + macd_sig - 1
        Signal[start] = MACD[idxs[0]:idxs[0] + macd_sig].mean()
        for t in range(start + 1, len(MACD)):
            Signal[t] = 2/(macd_sig+1)*MACD[t] + (1-2/(macd_sig+1))*Signal[t-1]

    rolling20 = pd.Series(Close).rolling(window=sma_mid, min_periods=sma_mid)
    BB_mid   = rolling20.mean().to_numpy()
    BB_std20 = rolling20.std().to_numpy()
    BB_up    = BB_mid + 2 * BB_std20
    BB_low   = BB_mid - 2 * BB_std20

    delta = np.diff(Close, prepend=np.nan)
    gain  = np.where(delta > 0, delta, 0)
    loss  = np.where(delta < 0, -delta, 0)

    RSI = np.full_like(Close, np.nan, dtype=float)
    if N > rsi_period:
        avg_gain = gain[1:rsi_period + 1].mean()
        avg_loss = loss[1:rsi_period + 1].mean()
        RS = avg_gain / avg_loss if avg_loss != 0 else np.inf
        RSI[rsi_period] = 100 - 100 / (1 + RS)
        for t in range(rsi_period + 1, N):
            avg_gain = (avg_gain * (rsi_period - 1) + gain[t]) / rsi_period
            avg_loss = (avg_loss * (rsi_period - 1) + loss[t]) / rsi_period
            RS = avg_gain / avg_loss if avg_loss != 0 else np.inf
            RSI[t] = 100 - 100 / (1 + RS)

    StochK = np.full_like(Close, np.nan, dtype=float)
    StochD = np.full_like(Close, np.nan, dtype=float)
    if N >= stoch_k:
        low_min  = pd.Series(Low).rolling(window=stoch_k, min_periods=stoch_k).min().to_numpy()
        high_max = pd.Series(High).rolling(window=stoch_k, min_periods=stoch_k).max().to_numpy()
        Ktmp = 100 * (Close - low_min) / (high_max - low_min)
        StochK[stoch_k - 1:] = Ktmp[stoch_k - 1:]
        StochD = pd.Series(StochK).rolling(window=stoch_d, min_periods=stoch_d).mean().to_numpy()

    TR = np.maximum.reduce([
        High - Low,
        np.abs(High - np.concatenate([[np.nan], Close[:-1]])),
        np.abs(Low  - np.concatenate([[np.nan], Close[:-1]])),
    ])
    ATR = pd.Series(TR).rolling(window=atr_period, min_periods=1).mean().to_numpy()

    TP = (High + Low + Close) / 3.0
    SMA_TP = pd.Series(TP).rolling(window=cci_period, min_periods=1).mean().to_numpy()
    MD = pd.Series(np.abs(TP - SMA_TP)).rolling(window=cci_period, min_periods=1).mean().to_numpy()
    Den = 0.015 * MD
    CCI = np.divide(TP - SMA_TP, Den, out=np.zeros_like(TP, dtype=float), where=Den != 0)

    Momentum = np.full_like(Close, np.nan, dtype=float)
    if N > mom_period:
        Momentum[mom_period:] = Close[mom_period:] - Close[:-mom_period]

    Indicators = np.column_stack([
        SMA5, SMA20, SMA50,
        EMA5, EMA20, EMA50,
        BB_mid, BB_up, BB_low,
        MACD, Signal,
        RSI,
        StochK, StochD,
        ATR,
        CCI,
        Momentum
    ])
    df_ind = pd.DataFrame(
        Indicators,
        index=df_range.index,
        columns=[
            "SMA5", "SMA20", "SMA50",
            "EMA5", "EMA20", "EMA50",
            "BB_mid", "BB_up", "BB_low",
            "MACD", "Signal", "RSI",
            "StochK", "StochD", "ATR", "CCI", "Momentum"
        ]
    )
    return df_ind.tail(m).reset_index(drop=True).fillna(0.0)

def combine_features(df_ceny, df_wskazniki):
    if len(df_ceny) != len(df_wskazniki):
        raise ValueError(
            f"Liczba wierszy nie zgadza się: DaneWej={len(df_ceny)}, Indicators={len(df_wskazniki)}"
        )
    return pd.concat([df_ceny, df_wskazniki], axis=1, ignore_index=True)

# -- Normalizacja -- 
def normalize_features(W:pd.DataFrame, O:pd.Series, dl_zz:int, liczba_sw:int, stats:dict|None=None):
    W = W.copy().reset_index(drop=True).astype(float)
    O = O.reset_index(drop=True).astype(float)

    wsp = 100.0
    n_base = dl_zz + liczba_sw + 10  

    piv = [f"ZZ_price_{i+1}" for i in range(dl_zz + 1)]
    clo = [f"C_close_{i+1}"  for i in range(liczba_sw)]
    ind = [
        "SMA5","SMA20","SMA50",
        "EMA5","EMA20","EMA50",
        "BB_mid","BB_up","BB_low",
        "MACD","Signal","RSI",
        "StochK","StochD","ATR","CCI","Momentum"
    ]
    W.columns = piv + clo + ind

    W.iloc[:, :n_base] = (W.iloc[:, :n_base].values - O.values.reshape(-1, 1)) * wsp

    if stats is None:
        stats = {}
        for col in ["MACD", "Signal", "Momentum"]:
            mu, sd = W[col].mean(), W[col].std(ddof=0) or 1.0
            stats[col] = (mu, sd)
        mu, sd = (W["ATR"]/O).mean(), (W["ATR"]/O).std(ddof=0) or 1.0
        stats["ATR_ratio"] = (mu, sd)

    W["MACD"]     = (W["MACD"]   - stats["MACD"][0])    / stats["MACD"][1]
    W["Signal"]   = (W["Signal"] - stats["Signal"][0])  / stats["Signal"][1]
    W["Momentum"] = (W["Momentum"]- stats["Momentum"][0])/ stats["Momentum"][1]

    W["RSI"] = W["RSI"] / 100.0
    for col in ["StochK", "StochD"]:
        W[col] = (W[col] - 50.0) / 100.0

    W["ATR"] = ((W["ATR"]/O) - stats["ATR_ratio"][0]) / stats["ATR_ratio"][1]
    W["CCI"] = W["CCI"] / 100.0

    return W, stats


def create_dataset(df_wej, df_wyj, od, do, pierwsza_sw, dl_zz, liczba_sw,
                      start_val:int, start_test:int):
    sw_index = np.arange(pierwsza_sw, do + 1)
    df_wej.index = sw_index
    df_wyj.index = sw_index

    train_start = pierwsza_sw
    train_end   = start_val - 1
    val_start   = start_val
    val_end     = start_test - 1
    test_start  = start_test
    test_end    = do

    X_train_raw = df_wej.loc[train_start:train_end].copy() if train_end >= train_start else df_wej.iloc[:0].copy()
    y_train_df  = df_wyj.loc[train_start:train_end].copy() if train_end >= train_start else df_wyj.iloc[:0].copy()

    X_val_raw = df_wej.loc[val_start:val_end].copy() if val_end >= val_start else df_wej.iloc[:0].copy()
    y_val_df  = df_wyj.loc[val_start:val_end].copy() if val_end >= val_start else df_wyj.iloc[:0].copy()

    X_test_raw = df_wej.loc[test_start:test_end].copy() if test_end >= test_start else df_wej.iloc[:0].copy()
    y_test_df  = df_wyj.loc[test_start:test_end].copy() if test_end >= test_start else df_wyj.iloc[:0].copy()

    if len(y_train_df) > 0:
        m_train = (y_train_df["pivot_bar"] <= train_end)
        X_train_raw = X_train_raw.loc[m_train]
        y_train_df  = y_train_df.loc[m_train]
    if len(y_val_df) > 0:
        m_val = (y_val_df["pivot_bar"] <= val_end)
        X_val_raw = X_val_raw.loc[m_val]
        y_val_df  = y_val_df.loc[m_val]

    O_train = df_swieczki.loc[X_train_raw.index + 1, "O"] if len(X_train_raw) > 0 else pd.Series([], dtype=float)
    O_val   = df_swieczki.loc[X_val_raw.index   + 1, "O"] if len(X_val_raw)   > 0 else pd.Series([], dtype=float)
    O_test  = df_swieczki.loc[X_test_raw.index  + 1, "O"] if len(X_test_raw)  > 0 else pd.Series([], dtype=float)

    if len(X_train_raw) == 0:
        raise ValueError("Zbiór treningowy pusty po purgingu.")

    X_train_norm, stats = normalize_features(X_train_raw, O_train, dl_zz, liczba_sw, stats=None)
    X_val_norm,   _     = normalize_features(X_val_raw,   O_val,   dl_zz, liczba_sw, stats=stats) if len(X_val_raw)  > 0 else (pd.DataFrame(columns=X_train_norm.columns), stats)
    X_test_norm,  _     = normalize_features(X_test_raw,  O_test,  dl_zz, liczba_sw, stats=stats) if len(X_test_raw) > 0 else (pd.DataFrame(columns=X_train_norm.columns), stats)

    X_train = X_train_norm.round(5).to_numpy(np.float32)
    X_val   = X_val_norm  .round(5).to_numpy(np.float32)
    X_test  = X_test_norm .round(5).to_numpy(np.float32)

    y_train = y_train_df["label"].values.astype(np.float32).ravel()
    y_val   = y_val_df["label"].values.astype(np.float32).ravel()
    y_test  = y_test_df["label"].values.astype(np.float32).ravel()

    borders = (train_start, train_end, val_start, val_end, test_start, test_end)
    return X_train, y_train, X_val, y_val, X_test, y_test, borders


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_sizes, output_dim, dropout_p=0.5):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_sizes:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout_p)])
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)


def scores_to_metrics(y_true:np.ndarray, scores:np.ndarray, thr:float=0.5, where:str="val") -> dict:
    y_pred = (scores >= thr).astype(np.float32)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0,1], zero_division=0)

    out = {
        f"{where}_acc": accuracy_score(y_true, y_pred),
        f"{where}_balanced_acc": balanced_accuracy_score(y_true, y_pred),
        f"{where}_MCC": matthews_corrcoef(y_true, y_pred) if (tp+tn+fp+fn)>0 else np.nan,
        f"{where}_F1_macro": float(f1.mean()),
        f"{where}_F1_0": float(f1[0]),
        f"{where}_F1_1": float(f1[1]),
        f"{where}_Precision_0": float(prec[0]),
        f"{where}_Precision_1": float(prec[1]),
        f"{where}_Recall_0": float(rec[0]),
        f"{where}_Recall_1": float(rec[1]),
        f"{where}_AUROC": roc_auc_score(y_true, scores) if len(np.unique(y_true))==2 else np.nan,
        f"{where}_AUC_PR": average_precision_score(y_true, scores),
        f"{where}_Brier": brier_score_loss(y_true, scores),
        f"{where}_TP": int(tp), f"{where}_FP": int(fp), f"{where}_TN": int(tn), f"{where}_FN": int(fn),
        f"{where}_True1_pct": float(np.mean(y_true))*100.0,
        f"{where}_Pred1_pct": float(np.mean(y_pred))*100.0,
        f"{where}_Thr": float(thr),
    }
    return out


def train_select_by_val_MCC(X_train, y_train, X_val, y_val, hyper):
    torch.manual_seed(SEED); np.random.seed(SEED)

    model = MLP(input_dim=X_train.shape[1], hidden_sizes=hyper["hidden_sizes"],
                output_dim=hyper["output_dim"], dropout_p=hyper["dropout_p"])
    crit = nn.BCEWithLogitsLoss()
    opt  = optim.Adam(model.parameters(), lr=hyper["learning_rate"], weight_decay=hyper["weight_decay"])

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).unsqueeze(1))
    train_loader = DataLoader(train_ds, batch_size=hyper["batch_size"], shuffle=True)

    best_state = None
    best_val_mcc = -np.inf
    best_val_metrics = None

    for _ in range(hyper["epochs"]):
        model.train()
        for xb, yb in train_loader:
            opt.zero_grad()
            out = model(xb)
            loss = crit(out, yb)
            loss.backward()
            opt.step()
        if len(X_val)>0:
            model.eval()
            with torch.no_grad():
                vs = torch.sigmoid(model(torch.from_numpy(X_val)).squeeze(1)).cpu().numpy()
            val_metrics = scores_to_metrics(y_val, vs, thr=0.5, where="val")
            if val_metrics["val_MCC"] > best_val_mcc:
                best_val_mcc = val_metrics["val_MCC"]
                best_state = {k: v.clone() for k,v in model.state_dict().items()}
                best_val_metrics = val_metrics

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best_val_metrics


def refit_trainval_and_eval_test(X_train, y_train, X_val, y_val, X_test, y_test, hyper):
    X_trv = np.concatenate([X_train, X_val], axis=0)
    y_trv = np.concatenate([y_train, y_val], axis=0)

    torch.manual_seed(SEED); np.random.seed(SEED)
    model = MLP(input_dim=X_trv.shape[1], hidden_sizes=hyper["hidden_sizes"],
                output_dim=hyper["output_dim"], dropout_p=hyper["dropout_p"])
    crit = nn.BCEWithLogitsLoss()
    opt  = optim.Adam(model.parameters(), lr=hyper["learning_rate"], weight_decay=hyper["weight_decay"])

    trv_ds = TensorDataset(torch.from_numpy(X_trv), torch.from_numpy(y_trv).unsqueeze(1))
    trv_loader = DataLoader(trv_ds, batch_size=hyper["batch_size"], shuffle=True)

    for _ in range(hyper["epochs"]):
        model.train()
        for xb, yb in trv_loader:
            opt.zero_grad(); out = model(xb); loss = crit(out, yb); loss.backward(); opt.step()

    if len(X_test)==0:
        return model, {}
    model.eval()
    with torch.no_grad():
        ts = torch.sigmoid(model(torch.from_numpy(X_test)).squeeze(1)).cpu().numpy()
    test_metrics = scores_to_metrics(y_test, ts, thr=0.5, where="test")
    return model, test_metrics


def run_one(min_zp, ile_zz, liczba_sw, dl_zz, od, do, start_val, start_test, hyper=None, do_test: bool = True):

    torch.manual_seed(SEED); np.random.seed(SEED)
    t0 = perf_counter()

    if hyper is None:
        hyper = HYPERPARAMS

    df_ZZ = full_ZZ(ile_zz, min_zp, backstep=3)
    df_in_ceny, df_out, pierwsza_sw = prepare_features(df_ZZ, od, do, dl_zz, liczba_sw, ile_zz, min_zp, backstep=3)
    df_ind = calculate_technical_indicators(od, do, len(df_in_ceny))
    df_wej_cale = combine_features(df_in_ceny, df_ind)

    X_tr, y_tr, X_val, y_val, X_te, y_te, borders = create_dataset(
        df_wej_cale, df_out, od, do, pierwsza_sw, dl_zz, liczba_sw,
        start_val=start_val, start_test=start_test
    )
    train_start, train_end, val_start, val_end, test_start, test_end = borders

    _, val_metrics = train_select_by_val_MCC(X_tr, y_tr, X_val, y_val, hyper)

    test_metrics = {}
    if do_test:
        _, test_metrics = refit_trainval_and_eval_test(X_tr, y_tr, X_val, y_val, X_te, y_te, hyper)

    elapsed = perf_counter() - t0

    row = {
        "min_zp": min_zp,
        "ile_zz": ile_zz,
        "liczba_sw": liczba_sw,
        "dl_zz": dl_zz,
        "train_len": len(X_tr),
        "val_len": len(X_val),
        "test_len": len(X_te),
        "train_range": f"{train_start}-{train_end}",
        "val_range": f"{val_start}-{val_end}",
        "test_range": f"{test_start}-{test_end}",
        "time_s": elapsed,
    }
    if val_metrics:
        row.update(val_metrics)
    if test_metrics:
        row.update(test_metrics)
    return row


def objective(trial):
    min_zp = trial.suggest_float("min_zp", 0.0010, 0.0100)
    ile_zz = trial.suggest_int("ile_zz", 5, 40)
    liczba_sw = trial.suggest_int("liczba_sw", 5, 20)
    dl_zz = trial.suggest_int("dl_zz", 5, 20)

    h1 = trial.suggest_categorical("h1", [48, 64, 80, 96])
    h2 = trial.suggest_categorical("h2", [16, 32, 48])
    hidden_sizes = [h1, h2]

    learning_rate = trial.suggest_float("learning_rate", 3e-5, 7e-5, log=True)

    batch_size = trial.suggest_categorical("batch_size", [32, 64])

    dropout_p = trial.suggest_float("dropout_p", 0.5, 0.7)

    hyper = HYPERPARAMS.copy()
    hyper["hidden_sizes"] = hidden_sizes
    hyper["learning_rate"] = learning_rate
    hyper["batch_size"] = batch_size
    hyper["dropout_p"] = dropout_p

    # Zakres okna
    od = 60000
    do = 72000
    start_val = 68000
    start_test = 70000

    row = run_one(
        min_zp=min_zp,
        ile_zz=ile_zz,
        liczba_sw=liczba_sw,
        dl_zz=dl_zz,
        od=od,
        do=do,
        start_val=start_val,
        start_test=start_test,
        hyper=hyper,
        do_test=False,
    )

    for key, value in row.items():
        if isinstance(value, (int, float, str)):
            trial.set_user_attr(key, value)

    return row.get("val_MCC", float("nan"))

if __name__ == "__main__":
    # Zakres okna
    od = 60000
    do = 72000
    start_val = 68000
    start_test = 70000

    print(f"Zakres: od={od}, do={do}")
    print(f"Split: train=[{od}, {start_val-1}], val=[{start_val}, {start_test-1}], test=[{start_test}, {do}]")


    storage_url = "sqlite:///optuna_mlp_features_Kier16.db"

    study = optuna.create_study(
        study_name="mlp_walkforward_joint",
        direction="maximize",
        storage=storage_url,
        load_if_exists=True,
    )

    n_trials = 50
    print(f"Startuję optymalizację ZigZag+MLP z Optuną: n_trials={n_trials}")

    study.optimize(objective, n_trials=n_trials)

    print("\nNajlepsze parametry (ZigZag + MLP) wg val_MCC:")
    print(study.best_params)
    print(f"Najlepsze val_MCC: {study.best_value:.5f}")

    best = study.best_params

    best_hyper = HYPERPARAMS.copy()
    best_hyper["hidden_sizes"] = [best["h1"], best["h2"]]
    best_hyper["learning_rate"] = best["learning_rate"]
    best_hyper["batch_size"] = best["batch_size"]
    best_hyper["dropout_p"] = best["dropout_p"]

    best_row = run_one(
        min_zp=best["min_zp"],
        ile_zz=best["ile_zz"],
        liczba_sw=best["liczba_sw"],
        dl_zz=best["dl_zz"],
        od=od,
        do=do,
        start_val=start_val,
        start_test=start_test,
        hyper=best_hyper,
        do_test=True,
    )

    import pandas as _pd  
    df_best = _pd.DataFrame([best_row])
    out_csv_best = data_dir / "mlp_features_Kier16.csv"
    df_best.to_csv(out_csv_best, index=False)
    print(f"Zapisano najlepszy wynik (ZigZag+MLP) do: {out_csv_best}")
