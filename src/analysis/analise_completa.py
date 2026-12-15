import argparse
import time
import traceback
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")
RESUMO = []

# Garantir que o Pandas não trunque tabelas no console e no arquivo de resumo
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.float_format', lambda x: f'{x:.4f}')

COLS = {
    "db":       ["db_value", "decibeis", "db", "nivel_db", "dB", "nivel"],
    "entropia": ["shannon_entropy", "entropia", "entropy", "H"],
    "p1":       ["p_one", "p1", "p1_bits", "prop_uns", "p_um"],
    "lag1":     ["lag1_corr", "ac1_bits", "ac1", "lag1"],
    "trans":    ["taxa_transicoes"],
    "runmax":   ["run_max"],
    "tempo":    ["window_start_timestamp", "db_timestamp", "timestamp", "tempo", "time"],
    "nbits":    ["n_bits", "quantidade_bits"],
    "nuns":     ["n_ones"],
}



# UTILITÁRIOS

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def reportar(titulo, df=None, texto=None):
    bloco = [f"\n{'='*80}\n=== {titulo} ===\n{'='*80}"]
    if texto:
        bloco.append(texto)
    if df is not None:
        bloco.append(df.to_string(index=False))
    s = "\n".join(bloco)
    print(s, flush=True)
    RESUMO.append(s)


def num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False), errors="coerce")


def achar(df, chave):
    for c in COLS[chave]:
        if c in df.columns:
            return c
    return None


def entropia_de(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def fazer_faixas(df, largura):
    lo = np.floor(df["db"].min() / largura) * largura
    hi = np.ceil(df["db"].max() / largura) * largura + largura
    bordas = np.arange(lo, hi + 1e-9, largura)
    return pd.cut(df["db"], bordas, right=False)


# CARGA DE DADOS

def carregar_sessao(caminho, rotulo, args):
    p = Path(caminho)
    csvp = p if p.is_file() else p / "janelas_decibelimetro.csv"
    if not csvp.exists():
        raise SystemExit(f"Não encontrei {csvp}.")
    raw = None
    for sep in (";", ","):
        try:
            df = pd.read_csv(csvp, sep=sep, encoding="utf-8-sig")
            if df.shape[1] > 3:
                raw = df
                break
        except Exception:
            continue
    if raw is None:
        raise SystemExit(f"Não consegui ler {csvp}.")

    cdb = achar(raw, "db")
    if cdb is None:
        raise SystemExit(f"Coluna de dB não encontrada. Colunas: {list(raw.columns)}")

    df = pd.DataFrame({"db": num(raw[cdb])})
    for k in ("p1", "lag1", "trans", "runmax", "entropia"):
        c = achar(raw, k)
        df[k] = num(raw[c]) if c else np.nan

    if df["p1"].isna().all():
        cn, cb = achar(raw, "nuns"), achar(raw, "nbits")
        if cn and cb:
            df["p1"] = num(raw[cn]) / num(raw[cb])
    if df["entropia"].isna().all() and df["p1"].notna().any():
        df["entropia"] = entropia_de(df["p1"])

    ct = achar(raw, "tempo")
    if ct and pd.to_datetime(raw[ct], errors="coerce", utc=True).notna().mean() > 0.9:
        t = pd.to_datetime(raw[ct], errors="coerce", utc=True)
        df["t_min"] = (t - t.min()).dt.total_seconds() / 60.0
    else:
        df["t_min"] = np.arange(len(df)) / (8 * 60.0)

    df = df.dropna(subset=["db", "entropia"])
    if args.min_db is not None:
        df = df[df["db"] >= args.min_db]
    if args.max_db is not None:
        df = df[df["db"] <= args.max_db]

    df = df.sort_values("t_min").reset_index(drop=True)
    df["sessao"] = rotulo
    log(f"  {rotulo}: {len(df)} janelas, dB {df['db'].min():.1f}-{df['db'].max():.1f}")
    return df


class Dados:
    pass


def carregar(args):
    D = Dados()
    D.args = args
    D.saida = Path(args.saida)
    D.saida.mkdir(parents=True, exist_ok=True)
    log("Lendo coletas ...")
    nomes = []
    for i, p in enumerate(args.coletas):
        nome = Path(p).stem if Path(p).is_file() else Path(p).name
        nomes.append(nome or f"coleta_{i+1}")
    D.sessoes = [carregar_sessao(p, n, args) for p, n in zip(args.coletas, nomes)]
    return D


#---------------------------------------------------------------------------------------------------------------------
# PARTE A — ANÁLISE DESCRITIVA

def passo_a1_stats(D):
    log("A1: estatísticas descritivas por faixa ...")
    largura = D.args.largura_faixa
    for y in ("entropia", "p1"):
        linhas = []
        for d in D.sessoes:
            if d[y].isna().all():
                continue
            faixas = fazer_faixas(d, largura)
            for faixa, g in d.groupby(faixas, observed=True):
                if len(g) < D.args.min_janelas_faixa:
                    continue
                linhas.append({
                    "sessao": d["sessao"].iloc[0],
                    "db_lo": faixa.left, "db_hi": faixa.right, "db_centro": (faixa.left + faixa.right) / 2,
                    "n": len(g),
                    "media": g[y].mean(), "mediana": g[y].median(), "std": g[y].std(),
                    "q05": g[y].quantile(0.05), "q25": g[y].quantile(0.25),
                    "q75": g[y].quantile(0.75), "q95": g[y].quantile(0.95),
                })
        t = pd.DataFrame(linhas)
        if len(t) == 0:
            continue
        t.to_csv(D.saida / f"faixas_stats_{y}.csv", sep=";", index=False, encoding="utf-8-sig")
        reportar(f"A1. ESTATÍSTICAS POR FAIXA — {y}", t)

        # Figura
        y_en = "Entropy" if y == "entropia" else "Proportion of ones ($p_1$)"
        fig, ax = plt.subplots(figsize=(10, 5))
        for d in D.sessoes:
            sub = t[t["sessao"] == d["sessao"].iloc[0]]
            if len(sub) < 3: continue
            ax.fill_between(sub["db_centro"], sub["q25"], sub["q75"], alpha=0.2, label=f"{d['sessao'].iloc[0]} IQR")
            ax.plot(sub["db_centro"], sub["mediana"], "o-", ms=3, label=f"{d['sessao'].iloc[0]} Median")
        if y == "p1":
            ax.axhline(0.5, color="k", ls=":", lw=1, label=r"$p_1 = 0.5$ (max. entropy)")
        ax.set_xlabel("Sound Level (dB)")
        ax.set_ylabel(y_en)
        ax.set_title(f"{y_en} vs dB — Median and IQR")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(D.saida / f"fig_a1_{y}_bandas.png", dpi=130)
        plt.close(fig)


def passo_a2_p1_crossing(D):
    log("A2: cruzamento de p1 com 0.5 ...")
    linhas = []
    for d in D.sessoes:
        if d["p1"].isna().all(): continue
        faixas = fazer_faixas(d, D.args.largura_faixa)
        med = d.groupby(faixas, observed=True)["p1"].median()
        cnt = d.groupby(faixas, observed=True).size()
        med = med[cnt >= D.args.min_janelas_faixa]
        centros = np.array([iv.left + D.args.largura_faixa / 2 for iv in med.index])
        vals = med.values
        crossings = []
        for i in range(len(vals) - 1):
            if (vals[i] - 0.5) * (vals[i + 1] - 0.5) < 0:
                x0, x1, y0, y1 = centros[i], centros[i + 1], vals[i], vals[i + 1]
                crossings.append(float(x0 + (0.5 - y0) * (x1 - x0) / (y1 - y0)))
        linhas.append({
            "sessao": d["sessao"].iloc[0],
            "cruzamentos": len(crossings),
            "db_cruzamento": crossings[0] if crossings else np.nan,
            "p1_min": float(vals.min()), "p1_max": float(vals.max()),
            "db_p1_min": float(centros[np.argmin(vals)]),
            "db_p1_max": float(centros[np.argmax(vals)]),
        })
    t = pd.DataFrame(linhas)
    t.to_csv(D.saida / "faixas_p1_crossing.csv", sep=";", index=False, encoding="utf-8-sig")
    reportar("A2. CRUZAMENTO DE p1 COM 0.5", t,
             texto="p1 = 0.5 ⇒ entropia máxima (1 bit). A localização do cruzamento identifica o pico teórico.")


#--------------------------------------------------------------------------------------------------------------------
# MODELOS DE REGRESSÃO

def get_models():
    rs = 42
    return {
        "Linear":         make_pipeline(StandardScaler(), Ridge(alpha=0.0)),
        "Ridge (α=1)":    make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Lasso (α=0.01)": make_pipeline(StandardScaler(), Lasso(alpha=0.01, max_iter=10000)),
        "Poly2":          make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), Ridge(alpha=1e-3)),
        "Poly3":          make_pipeline(StandardScaler(), PolynomialFeatures(3, include_bias=False), Ridge(alpha=1e-3)),
        "Poly5":          make_pipeline(StandardScaler(), PolynomialFeatures(5, include_bias=False), Ridge(alpha=1e-3)),
        "DT (d=3)":       make_pipeline(StandardScaler(), DecisionTreeRegressor(max_depth=3, random_state=rs)),
        "DT (d=5)":       make_pipeline(StandardScaler(), DecisionTreeRegressor(max_depth=5, random_state=rs)),
        "DT (d=10)":      make_pipeline(StandardScaler(), DecisionTreeRegressor(max_depth=10, random_state=rs)),
        "RF":             make_pipeline(StandardScaler(), RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=rs)),
        "SVR linear":     make_pipeline(StandardScaler(), SVR(kernel="linear")),
        "SVR rbf":        make_pipeline(StandardScaler(), SVR(kernel="rbf", C=1.0, gamma="scale")),
        "SVR poly2":      make_pipeline(StandardScaler(), SVR(kernel="poly", degree=2, C=1.0)),
        "kNN (k=5)":      make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5, n_jobs=-1)),
        "kNN (k=15)":     make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=15, n_jobs=-1)),
        "kNN (k=50)":     make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=50, n_jobs=-1)),
    }


def fit_eval(model, X_tr, y_tr, X_te, y_te):
    try:
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
    except Exception as e:
        return None, None, str(e)[:60]
    return pred, {
        "mae":  mean_absolute_error(y_te, pred),
        "rmse": float(np.sqrt(mean_squared_error(y_te, pred))),
        "r2":   r2_score(y_te, pred),
    }, ""


# -----------------------------------------------------------------------------------------------------------
# PARTE B — APRENDIZADO SUPERVISIONADO

def passo_b1_ablation(D, features):
    log("B1: ablação de features ...")
    c1, c2 = D.sessoes
    X1 = c1[features].values.astype(float); y1 = c1["db"].values.astype(float)
    X2 = c2[features].values.astype(float); y2 = c2["db"].values.astype(float)
    rng = np.random.default_rng(D.args.seed)
    n = D.args.subsample
    idx1 = rng.choice(len(X1), min(n, len(X1)), replace=False)
    idx2 = rng.choice(len(X2), min(n, len(X2)), replace=False)

    subsets = [features[:i] for i in range(1, len(features) + 1)]
    if len(features) > 2:
        subsets += [[features[i - 1]] for i in range(1, len(features) + 1)]

    model = make_pipeline(StandardScaler(), Ridge(alpha=0.0))
    linhas = []
    for sub in subsets:
        cols = [features.index(f) for f in sub]
        _, met, _ = fit_eval(clone(model), X1[idx1][:, cols], y1[idx1], X2[:, cols], y2)
        if met is not None: linhas.append({"features": " + ".join(sub), **met, "split": "c1→c2"})
        _, met, _ = fit_eval(clone(model), X2[idx2][:, cols], y2[idx2], X1[:, cols], y1)
        if met is not None: linhas.append({"features": " + ".join(sub), **met, "split": "c2→c1"})
    
    tab = pd.DataFrame(linhas)
    tab.to_csv(D.saida / "reg_01_ablation.csv", sep=";", index=False, encoding="utf-8-sig")
    reportar("B1. ABLAÇÃO DE FEATURES", tab, texto="R² cross-session.")

    # Gráfico 
    if len(tab) > 0:
        fig, ax = plt.subplots(figsize=(8, 5))
        features_uniq = tab["features"].unique()
        splits = tab["split"].unique()
        x = np.arange(len(features_uniq))
        width = 0.35
        
        for i, split in enumerate(splits):
            sub = tab[tab["split"] == split].set_index("features").reindex(features_uniq)
            ax.bar(x + i*width - width/2, sub["r2"].values, width, label=split)
            
        ax.set_ylabel(r"Cross-session $R^2$")
        ax.set_title("Feature Ablation — Predictability of dB")
        ax.set_xticks(x)
        ax.set_xticklabels(features_uniq)
        ax.legend(title=r"Train $\to$ Test")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(D.saida / "fig_b1_ablation.png", dpi=130)
        plt.close(fig)


def passo_b2_modelos_db(D, features):
    log("B2: comparação de modelos (dB) ...")
    c1, c2 = D.sessoes
    X1 = c1[features].values.astype(float); y1 = c1["db"].values.astype(float)
    X2 = c2[features].values.astype(float); y2 = c2["db"].values.astype(float)
    rng = np.random.default_rng(D.args.seed)
    n = D.args.subsample
    idx1 = rng.choice(len(X1), min(n, len(X1)), replace=False)
    idx2 = rng.choice(len(X2), min(n, len(X2)), replace=False)

    linhas = []
    preds_store = {}
    for nome, modelo in get_models().items():
        pred, met, err = fit_eval(clone(modelo), X1[idx1], y1[idx1], X2, y2)
        if met is not None:
            linhas.append({"modelo": nome, "split": "c1→c2", **met})
            preds_store[(nome, "c1→c2")] = pred
        pred, met, err = fit_eval(clone(modelo), X2[idx2], y2[idx2], X1, y1)
        if met is not None:
            linhas.append({"modelo": nome, "split": "c2→c1", **met})
            preds_store[(nome, "c2→c1")] = pred

    tab = pd.DataFrame(linhas)
    tab.to_csv(D.saida / "reg_02_modelos_db.csv", sep=";", index=False, encoding="utf-8-sig")

    pivot = tab.pivot_table(index="modelo", columns="split", values=["r2", "mae"], aggfunc="mean")
    pivot.columns = [f"{a}_{b}" for a, b in pivot.columns]
    pivot["r2_mean"] = pivot[["r2_c1→c2", "r2_c2→c1"]].mean(axis=1)
    pivot = pivot.sort_values("r2_mean", ascending=False)
    pivot.to_csv(D.saida / "reg_02_modelos_db_resumo.csv", sep=";", encoding="utf-8-sig")
    reportar("B2. COMPARAÇÃO DE MODELOS (dB)", pivot.reset_index(), texto="Ordenado por R² cross-session médio.")

    # Ranking em figura
    fig, ax = plt.subplots(figsize=(10, 6))
    sp = pivot.sort_values("r2_mean")
    colors = ["#4c78a8" if v > 0 else "#e45756" for v in sp["r2_mean"]]
    ax.barh(np.arange(len(sp)), sp["r2_mean"].values, color=colors)
    ax.set_yticks(np.arange(len(sp)))
    ax.set_yticklabels(sp.index, fontsize=9)
    ax.set_xlabel(r"Mean cross-session $R^2$")
    ax.set_title("Model Ranking — dB from Bits")
    fig.tight_layout()
    fig.savefig(D.saida / "fig_b2_ranking.png", dpi=130)
    plt.close(fig)

    return pivot, preds_store


def passo_b3_entropia_de_db(D):
    log("B3: entropia a partir do dB ...")
    c1, c2 = D.sessoes
    X1 = c1[["db"]].values.astype(float); y1 = c1["entropia"].values.astype(float)
    X2 = c2[["db"]].values.astype(float); y2 = c2["entropia"].values.astype(float)
    rng = np.random.default_rng(D.args.seed)
    n = D.args.subsample
    idx1 = rng.choice(len(X1), min(n, len(X1)), replace=False)

    modelos = {
        "Linear":  make_pipeline(StandardScaler(), Ridge(alpha=0.0)),
        "Poly2":   make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), Ridge(alpha=1e-3)),
        "Poly3":   make_pipeline(StandardScaler(), PolynomialFeatures(3, include_bias=False), Ridge(alpha=1e-3)),
        "Poly5":   make_pipeline(StandardScaler(), PolynomialFeatures(5, include_bias=False), Ridge(alpha=1e-3)),
        "DT (d=3)":make_pipeline(StandardScaler(), DecisionTreeRegressor(max_depth=3, random_state=42)),
        "DT (d=5)":make_pipeline(StandardScaler(), DecisionTreeRegressor(max_depth=5, random_state=42)),
        "RF":      make_pipeline(StandardScaler(), RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42)),
        "SVR rbf": make_pipeline(StandardScaler(), SVR(kernel="rbf", C=1.0, gamma="scale")),
    }
    linhas = []
    for nome, modelo in modelos.items():
        _, met, _ = fit_eval(clone(modelo), X1[idx1], y1[idx1], X2, y2)
        if met: linhas.append({"modelo": nome, **met})
    
    tab = pd.DataFrame(linhas)
    tab.to_csv(D.saida / "reg_03_entropia_de_db.csv", sep=";", index=False, encoding="utf-8-sig")
    reportar("B3. ENTROPIA A PARTIR DO dB", tab, texto="Treino em c1 (subamostra), teste em c2. Métricas (MAE, RMSE, R²) na escala da entropia, em bits.")

    # Gráfico 
    fig, axs = plt.subplots(2, 4, figsize=(16, 7), sharex=True, sharey=True)
    axs = axs.ravel()
    db_grid = np.linspace(X1.min(), X1.max(), 400).reshape(-1, 1)
    for i, nome in enumerate(modelos.keys()):
        m = clone(modelos[nome]); m.fit(X1[idx1], y1[idx1])
        pg = m.predict(db_grid)
        ax = axs[i]
        ax.scatter(X1[idx1, 0], y1[idx1], s=1, alpha=0.05, color="gray")
        ax.plot(db_grid[:, 0], pg, "r-", lw=2)
        ax.set_title(f"{nome}")
        ax.set_xlim(28, 115); ax.set_ylim(0.90, 1.005)
        if i >= 4: ax.set_xlabel("Sound Level (dB)")
        if i % 4 == 0: ax.set_ylabel("Entropy")
    fig.suptitle("Entropy vs dB — Fitted Curves")
    fig.tight_layout()
    fig.savefig(D.saida / "fig_b3_entropia_fits.png", dpi=130)
    plt.close(fig)


def passo_b4_learning_curves(D, features):
    log("B4: curvas de aprendizado ...")
    c1, c2 = D.sessoes
    X1 = c1[features].values.astype(float); y1 = c1["db"].values.astype(float)
    X2 = c2[features].values.astype(float); y2 = c2["db"].values.astype(float)

    sizes = [500, 1000, 2000, 5000, 10000, 20000, 40000]
    sizes = [s for s in sizes if s <= min(len(X1), 2 * len(X2))]
    if not sizes: return
    
    modelos = {
        "Linear":  make_pipeline(StandardScaler(), Ridge(alpha=0.0)),
        "Poly3":   make_pipeline(StandardScaler(), PolynomialFeatures(3, include_bias=False), Ridge(alpha=1e-3)),
        "RF":      make_pipeline(StandardScaler(), RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)),
    }
    n_seeds = 3
    linhas = []
    for nome, modelo in modelos.items():
        for s in sizes:
            maes = []
            for seed in range(n_seeds):
                r = np.random.default_rng(seed * 1000 + 42)
                idx = r.choice(len(X1), s, replace=False)
                m = clone(modelo); m.fit(X1[idx], y1[idx])
                maes.append(mean_absolute_error(y2, m.predict(X2)))
            linhas.append({"modelo": nome, "n_treino": s, "mae_mean": float(np.mean(maes)), "mae_std": float(np.std(maes))})
    
    tab = pd.DataFrame(linhas)
    tab.to_csv(D.saida / "reg_04_learning_curves.csv", sep=";", index=False, encoding="utf-8-sig")

    # Gráfico
    fig, ax = plt.subplots(figsize=(9, 5))
    for nome in modelos.keys():
        sub = tab[tab["modelo"] == nome]
        ax.errorbar(sub["n_treino"], sub["mae_mean"], yerr=sub["mae_std"], fmt="o-", label=nome, capsize=3)
    ax.set_xscale("log")
    ax.set_xlabel("Training set size (c1)")
    ax.set_ylabel("MAE in dB (c2)")
    ax.set_title("Learning Curves")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(D.saida / "fig_b4_learning_curves.png", dpi=130)
    plt.close(fig)

    reportar("B4. CURVAS DE APRENDIZADO", tab, texto="MAE em c2 vs. tamanho do treino em c1.")


def passo_b5_residuals_by_band(D, preds_store, best):
    log(f"B5: resíduos por faixa (modelo={best}) ...")
    if (best, "c1→c2") not in preds_store: return
    c2 = D.sessoes[1]
    y2 = c2["db"].values.astype(float)
    pred = preds_store[(best, "c1→c2")]
    res = y2 - pred

    largura = 5
    lo = np.floor(y2.min() / largura) * largura
    hi = np.ceil(y2.max() / largura) * largura + largura
    bins = np.arange(lo, hi + 1e-9, largura)
    faixas = pd.cut(y2, bins, right=False)

    linhas = []
    for faixa, g in pd.DataFrame({"res": res, "faixa": faixas}).groupby("faixa", observed=True):
        if len(g) < 50: continue
        linhas.append({
            "faixa_db": f"{faixa.left:.0f}-{faixa.right:.0f}",
            "n": len(g), "res_media": g["res"].mean(),
            "res_mediana": g["res"].median(), "mae": g["res"].abs().mean(),
        })
    tab = pd.DataFrame(linhas)
    tab.to_csv(D.saida / "reg_05_residuals_by_band.csv", sep=";", index=False, encoding="utf-8-sig")
    reportar(f"B5. RESÍDUOS POR FAIXA (modelo={best})", tab, texto="Viés sistemático por faixa. Convenção: resíduo = dB_real - dB_previsto (negativo = superestimativa).")

    # Gráfico 
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(tab)), tab["mae"].values, color="#f58518", alpha=0.7)
    ax.set_xticks(range(len(tab)))
    ax.set_xticklabels(tab["faixa_db"], rotation=90)
    ax.set_xlabel("dB Band")
    ax.set_ylabel("MAE (dB)")
    ax.set_title(f"MAE per Band — {best}")
    fig.tight_layout()
    fig.savefig(D.saida / "fig_b5_residuals_by_band.png", dpi=130)
    plt.close(fig)


def passo_b6_time(D, features, best):
    log(f"B6: resíduos ao longo do tempo (modelo={best}) ...")
    c1, c2 = D.sessoes
    X1 = c1[features].values.astype(float); y1 = c1["db"].values.astype(float)
    X2 = c2[features].values.astype(float); y2 = c2["db"].values.astype(float)
    rng = np.random.default_rng(D.args.seed)
    n = min(D.args.subsample, len(X1))
    idx1 = rng.choice(len(X1), n, replace=False)

    model = get_models()[best]
    model.fit(X1[idx1], y1[idx1])
    pred = model.predict(X2)

    # Gráfico 
    t = c2["t_min"].values
    fig, axs = plt.subplots(2, 1, figsize=(14, 7))
    roll = 51
    axs[0].plot(t, y2, lw=0.5, alpha=0.6, color="gray", label="Real")
    axs[0].plot(t, pred, lw=0.5, alpha=0.6, color="#d62728", label="Predicted")
    axs[0].set_ylabel("dB"); axs[0].set_xlabel("Time (min)")
    axs[0].set_title(f"Real vs Predicted dB — {best}")
    axs[0].legend(fontsize=8)
    res = y2 - pred
    axs[1].plot(t, res, lw=0.3, alpha=0.4, color="gray")
    axs[1].axhline(0, color="k", ls="--")
    axs[1].set_ylabel("Residual"); axs[1].set_xlabel("Time (min)")
    fig.tight_layout()
    fig.savefig(D.saida / "fig_b6_time.png", dpi=130)
    plt.close(fig)

    tercos = np.array_split(np.arange(len(res)), 3)
    linhas = [{"terco": i, "n": len(idx), "res_mediana": float(np.median(res[idx])), "res_mae": float(np.mean(np.abs(res[idx])))}
              for i, idx in enumerate(tercos, 1)]
    tab = pd.DataFrame(linhas)
    tab.to_csv(D.saida / "reg_06_residuals_by_third.csv", sep=";", index=False, encoding="utf-8-sig")
    reportar(f"B6. RESÍDUOS POR TERÇO DO TEMPO ({best})", tab, texto="MAE crescente no tempo ⇒ drift.")


def passo_b7_feature_importance(D, features):
    log("B7: importância de features ...")
    if len(features) < 2: return
    c1 = D.sessoes[0]
    X = c1[features].values.astype(float); y = c1["db"].values.astype(float)
    rng = np.random.default_rng(D.args.seed)
    idx = rng.choice(len(X), min(20000, len(X)), replace=False)

    rf = make_pipeline(StandardScaler(), RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42))
    rf.fit(X[idx], y[idx])
    imp = rf.named_steps["randomforestregressor"].feature_importances_

    lin = make_pipeline(StandardScaler(), Ridge(alpha=0.0))
    lin.fit(X[idx], y[idx])
    coef = np.abs(lin.named_steps["ridge"].coef_)

    tab = pd.DataFrame({"feature": features, "rf_importance": imp, "linear_coef_abs": coef})
    tab.to_csv(D.saida / "reg_07_feature_importance.csv", sep=";", index=False, encoding="utf-8-sig")

    # Gráfico 
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    axs[0].bar(features, imp, color="#4c78a8")
    axs[0].set_title("Random Forest — Importance")
    axs[1].bar(features, coef, color="#f58518")
    axs[1].set_title("Linear — |coef| (standardized)")
    fig.tight_layout()
    fig.savefig(D.saida / "fig_b7_feature_importance.png", dpi=130)
    plt.close(fig)
  
    reportar("B7. IMPORTÂNCIA DE FEATURES", tab, texto="p1 deve dominar.")


def passo_b8_regime3_predict(D, features):
    
    log("B8: Previsão no Regime 3 (dB >= 80) usando apenas p1...")
    c1, c2 = D.sessoes
    
    # Filtrar o 3º regime
    limiar_db = 80.0
    c1_r3 = c1[c1["db"] >= limiar_db].copy()
    c2_r3 = c2[c2["db"] >= limiar_db].copy()
    
    if len(c1_r3) < 100 or len(c2_r3) < 100:
        log("Dados insuficientes no Regime 3. Pulando...")
        return

    # Usar apenas p1 como feature
    feats_r3 = ["p1"]  
    
    X1 = c1_r3[feats_r3].values.astype(float); y1 = c1_r3["db"].values.astype(float)
    X2 = c2_r3[feats_r3].values.astype(float); y2 = c2_r3["db"].values.astype(float)

    modelos = {
        "Linear":  make_pipeline(StandardScaler(), Ridge(alpha=0.0)),
        "Poly2":   make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), Ridge(alpha=1e-3)),
        "Poly3":   make_pipeline(StandardScaler(), PolynomialFeatures(3, include_bias=False), Ridge(alpha=1e-3)),
        "DT (d=3)":make_pipeline(StandardScaler(), DecisionTreeRegressor(max_depth=3, random_state=42)),
        "DT (d=5)":make_pipeline(StandardScaler(), DecisionTreeRegressor(max_depth=5, random_state=42)),
        "RF":      make_pipeline(StandardScaler(), RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42)),
    }

    linhas = []
    for nome, modelo in modelos.items():
        # c1 -> c2
        _, met, _ = fit_eval(clone(modelo), X1, y1, X2, y2)
        if met: linhas.append({"modelo": nome, "split": "c1→c2", **met})
        # c2 -> c1
        _, met, _ = fit_eval(clone(modelo), X2, y2, X1, y1)
        if met: linhas.append({"modelo": nome, "split": "c2→c1", **met})

    tab = pd.DataFrame(linhas)
    tab.to_csv(D.saida / "reg_08_regime3_entropy.csv", sep=";", index=False, encoding="utf-8-sig")
    
    reportar(f"B8. PREVISÃO DO REGIME 3 (dB >= {limiar_db}) USANDO APENAS {feats_r3[0].upper()}", tab, 
             texto=f"Filtro: dB >= {limiar_db}. Avaliação cross-session. O modelo usa APENAS p1 para prever o dB no regime degradado.")

    # Gráfico 
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(c1_r3["p1"], c1_r3["db"], s=1, alpha=0.1, color="#4c78a8")
    ax.scatter(c2_r3["p1"], c2_r3["db"], s=1, alpha=0.1, color="#f58518")

    ax.set_xlabel(r"Proportion of ones ($p_1$)")
    ax.set_ylabel("Sound Level (dB)")
    ax.set_title(rf"Degraded regime (dB $\geq$ {limiar_db:g}): $p_1$ vs dB")

    handles = [
        Line2D([0], [0], marker="o", linestyle="", color="w",
            markerfacecolor="#4c78a8", markeredgecolor="#4c78a8",
            markersize=9, alpha=1.0, label="continua1"),
        Line2D([0], [0], marker="o", linestyle="", color="w",
            markerfacecolor="#f58518", markeredgecolor="#f58518",
            markersize=9, alpha=1.0, label="continua2"),
    ]
    ax.legend(handles=handles, frameon=True)

    fig.tight_layout()
    fig.savefig(D.saida / "fig_b8_regime3.png", dpi=130)
    plt.close(fig)


#---------------------------------------------------------------------------------------------------------------------------
# MAIN

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coletas", required=True, nargs=2)
    ap.add_argument("--saida", default="analise_completa")
    ap.add_argument("--largura-faixa", type=float, default=2.0)
    ap.add_argument("--min-janelas-faixa", type=int, default=30)
    ap.add_argument("--subsample", type=int, default=20000)
    ap.add_argument("--min-db", type=float, default=25.0)
    ap.add_argument("--max-db", type=float, default=115.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    D = carregar(args)
    features = []
    for k in ("p1", "lag1", "trans", "runmax"):
        if all(D.sessoes[i][k].notna().all() for i in range(2)):
            features.append(k)
    if not features: features = ["p1"]
    log(f"Features disponíveis: {features}")

    # PARTE A - Descritiva
    try: passo_a1_stats(D)
    except Exception as e: log(f"ERRO A1: {e}")
    try: passo_a2_p1_crossing(D)
    except Exception as e: log(f"ERRO A2: {e}")

    # PARTE B - Supervisionado
    try: passo_b1_ablation(D, features)
    except Exception as e: log(f"ERRO B1: {e}")
    
    pivot, preds_store = None, {}
    try: pivot, preds_store = passo_b2_modelos_db(D, features)
    except Exception as e: log(f"ERRO B2: {e}")
    
    best = pivot.index[0] if pivot is not None else "SVR rbf"

    try: passo_b3_entropia_de_db(D)
    except Exception as e: log(f"ERRO B3: {e}")
    try: passo_b4_learning_curves(D, features)
    except Exception as e: log(f"ERRO B4: {e}")
    if preds_store:
        try: passo_b5_residuals_by_band(D, preds_store, best)
        except Exception as e: log(f"ERRO B5: {e}")
    try: passo_b6_time(D, features, best)
    except Exception as e: log(f"ERRO B6: {e}")
    try: passo_b7_feature_importance(D, features)
    except Exception as e: log(f"ERRO B7: {e}")
    try: passo_b8_regime3_predict(D, features)
    except Exception as e: log(f"ERRO B8: {e}")

    (D.saida / "resumo.txt").write_text("\n".join(RESUMO), encoding="utf-8")
    log(f"Resultados em {D.saida.resolve()}")


if __name__ == "__main__":
    main()