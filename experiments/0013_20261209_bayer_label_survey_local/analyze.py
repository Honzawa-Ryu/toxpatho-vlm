"""0013 の集計（WSL で実行）: 0045 の閉じたモデルの回答と、0013 のローカルの MLLM の回答を同じ表に並べる。

主指標は 0045 と同じ: 抽出元の Bayer ラベルが present に含まれた割合をラベル別に出し、10 ラベルを等重みで平均（マクロ再現率）。
回答が読めなかった画像は当たらなかったとして数える（0045 と同じ）。抽出元以外の回答は誤りとしない。
区間: 化合物単位のクラスターブートストラップ（2,000 回、seed 45）の 2.5〜97.5 百分位。0045 の analyze.py と同じ計算。
足したもの（探索的、判定規則なし）: 医療・病理で追加学習したモデルと元のモデルの差、ローカルの最良と閉じたモデルの差（同じ画像で対応させ、
同じ化合物の引き直しで両方を計算）。全 272 枚に答えていない設定（Argon・Hydrogen のような途中のもの）も表には残し、失敗率を並べる。

使い方: ~/workspace/.venv-analysis/bin/python experiments/0013_.../analyze.py
  ローカルの回答は outputs/0013_.../<model>/runs.jsonl をクラスタから rsync しておく。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
cfg = yaml.safe_load((HERE / "config.yml").read_text(encoding="utf-8"))
LABELS = [k for k in cfg["options"] if k != "other_lesion"]
OUT = ROOT / "outputs" / HERE.name / "analysis"


def load() -> pd.DataFrame:
    items = pd.read_csv(ROOT / cfg["data_dir"] / "items.csv", dtype=str)
    # 化合物が空の WSI（2380、4 枚）は、その WSI を 1 つのクラスターとして引き直す（0045 の集計では区間の計算から落ちていた。点推定は同じ）
    items["compound"] = items["compound"].fillna("slide_" + items["slide_id"])
    files = sorted((ROOT / cfg["closed_runs"]).glob("*__main.jsonl")) + sorted((ROOT / "outputs" / HERE.name).glob("*/runs.jsonl"))
    files = [f for f in files if "__smoke" not in f.parent.name and "__remote" not in f.parent.name and "__compare" not in f.parent.name]
    recs = []
    for f in files:
        for line in f.read_text().splitlines():
            r = json.loads(line)
            assert r["prompt_sha"] == cfg["expected_prompt_sha"], (f, r["prompt_sha"])
            p = r.get("parsed") or {}
            recs.append({"rid": r["rid"], "model": r["model"], "present": p.get("present"), "main": p.get("main", "fail" if not p else ""),
                         "fail": not p, "sec": r.get("sec"), "hit_max": r.get("hit_max_new_tokens", False)})
    R = pd.DataFrame(recs)
    assert not R.duplicated(["model", "rid"]).any()
    # どのモデルも 272 枚すべてで数える。回答の記録が無い画像（0045 で失敗分を runs_failed/ に移したもの）も失敗とする
    full = pd.MultiIndex.from_product([R["model"].unique(), items["rid"]], names=["model", "rid"])
    R = R.set_index(["model", "rid"]).reindex(full).reset_index()
    R["fail"] = R["fail"].fillna(True).astype(bool)
    R["main"] = R["main"].fillna("fail")
    R["hit_max"] = R["hit_max"].fillna(False).astype(bool)
    R = R.merge(items[["rid", "label", "compound"]], on="rid", validate="many_to_one")
    R["hit"] = [isinstance(p, list) and lab in p for p, lab in zip(R["present"], R["label"])]
    R["main_hit"] = R["main"] == R["label"]
    R["n_present"] = [len(p) if isinstance(p, list) else 0 for p in R["present"]]
    return R


def tables(g: pd.DataFrame, compounds: pd.Index) -> tuple[np.ndarray, np.ndarray]:
    """化合物 × ラベルの (ヒット数, 枚数)。化合物の並びをそろえ、対応のある差に使えるようにする。"""
    hit = g.pivot_table(index="compound", columns="label", values="hit", aggfunc="sum", fill_value=0)
    cnt = g.pivot_table(index="compound", columns="label", values="hit", aggfunc="size", fill_value=0)
    hit = hit.reindex(index=compounds, columns=LABELS, fill_value=0)
    cnt = cnt.reindex(index=compounds, columns=LABELS, fill_value=0)
    return hit.to_numpy(float), cnt.to_numpy(float)


def macro(H: np.ndarray, N: np.ndarray, w: np.ndarray) -> float:
    n = w @ N
    return float(np.nanmean(np.where(n > 0, (w @ H) / np.where(n > 0, n, 1), np.nan)))


def main() -> None:
    R = load()
    compounds = pd.Index(sorted(R["compound"].unique()))
    rng = np.random.default_rng(cfg["seed"])
    W = np.stack([np.bincount(rng.integers(0, len(compounds), len(compounds)), minlength=len(compounds)).astype(float) for _ in range(2000)])
    one = np.ones(len(compounds))
    T = {m: tables(g, compounds) for m, g in R.groupby("model")}
    local = {f"local:{k}": v for k, v in cfg["models"].items()}

    rows = []
    for m, g in R.groupby("model"):
        H, N = T[m]
        boot = [macro(H, N, w) for w in W]
        rows.append({"model": m, "source": "local" if m.startswith("local:") else "closed (0045)",
                     "group": local.get(m, {}).get("group", ""), "n": len(g), "macro_recall": macro(H, N, one),
                     "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
                     "main_acc": g["main_hit"].mean(), "mean_n_present": g["n_present"].mean(), "fail": g["fail"].mean(),
                     "hit_max_new_tokens": g["hit_max"].mean(), "median_sec": g["sec"].median(),
                     **{f"recall__{lab}": g.loc[g["label"] == lab, "hit"].mean() for lab in LABELS}})
    S = pd.DataFrame(rows).sort_values("macro_recall", ascending=False)

    def paired(a: str, b: str, kind: str) -> dict:
        (Ha, Na), (Hb, Nb) = T[a], T[b]
        d = np.array([macro(Ha, Na, w) - macro(Hb, Nb, w) for w in W])
        return {"kind": kind, "a": a, "b": b, "diff": macro(Ha, Na, one) - macro(Hb, Nb, one),
                "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5)}

    P = []
    for k, v in cfg["models"].items():
        if "base" in v and f"local:{k}" in T and f"local:{v['base']}" in T:
            P.append(paired(f"local:{k}", f"local:{v['base']}", "追加学習 − 元のモデル"))
    loc = S[S.source == "local"]
    if len(loc):
        best = loc.iloc[0]["model"]
        for c in ("agy:gemini-4-neon-medium", "claude:opus", "codex:gpt-6.2-sol"):
            if c in T:
                P.append(paired(best, c, "ローカルの最良 − 閉じたモデル"))

    OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(P).to_csv(OUT / "paired.csv", index=False)
    pd.crosstab([R["model"], R["label"]], R["main"]).to_csv(OUT / "confusion_main.csv")
    pd.set_option("display.width", 250)
    print(S[["model", "source", "n", "macro_recall", "ci_low", "ci_high", "main_acc", "fail", "hit_max_new_tokens", "median_sec"]].round(3).to_string(index=False))
    print(pd.DataFrame(P).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
