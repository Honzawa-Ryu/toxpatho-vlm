"""0015 試験の身元はモデルのどこで消えるか。docs/design_study_effect.md（段階 1 承認 2026-12-16）。

A: 正常実質のパッチで EXP_ID（WSI が 2 枚以上ある 24 試験）を多クラス L2 ソフトマックス回帰で当てる。
   leave-one-WSI-out。C は外側 fold ごとに、その学習集合の中だけの入れ子 CV で選ぶ。C = 1.0 固定も併記。
B: 同じ表現での核分裂像・単細胞壊死の WSI 内 AUROC（N1）。新たに学習せず、0005・0007 の
   out-of-fold の予測を読み直して層ごとに取り直す（事前登録済みの化合物 5 fold をそのまま使うため）。
C: k = 50 の近傍で、所見ラベルを共有する割合 ÷ EXP_ID を共有する割合。同じ WSI のパッチは除く。
perm: EXP_ID を WSI 単位で入れ替えた帰無の置換 200 回（C = 1.0 固定、代表 2 条件）。予備の検出力。

holdout は読まない。比（A' と B' の比）は取らない。
"""
import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def save_atomic(path: Path, fn, **kw) -> None:
    """一時ファイルに書いてから置き換える。Preempt が書き込み中に来ても壊れた途中結果を残さない。"""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:          # np.savez はファイル名に .npz を足すので、開いた口を渡す
        fn(fh, **kw)
    os.replace(tmp, path)


def note_conv(c: dict, m: dict) -> dict:
    """LBFGS の収束を数えておく（2026-12-16、Astra の指摘 5）。反復上限に当たった回数と勾配の最大値。"""
    c["n_fits"] += 1
    c["hit_max_iter"] += int(m["hit_max_iter"])
    c["max_n_iter"] = max(c["max_n_iter"], m["n_iter"])
    if np.isfinite(m["grad_norm"]):
        c["max_grad_norm"] = max(c["max_grad_norm"], m["grad_norm"])
    else:
        c["nonfinite_grad"] += 1
    return c


def new_conv() -> dict:
    return {"n_fits": 0, "hit_max_iter": 0, "max_n_iter": 0, "max_grad_norm": 0.0, "nonfinite_grad": 0}


def bacc(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    """balanced accuracy（その標本に出てくるクラスだけで平均）。"""
    tot = np.bincount(y_true, minlength=k).astype(float)
    hit = np.bincount(y_true, weights=(y_pred == y_true).astype(float), minlength=k)
    m = tot > 0
    return float((hit[m] / tot[m]).mean())


def inner_assign(wsi: np.ndarray, exp: np.ndarray, tr: np.ndarray, n_inner: int, rng) -> np.ndarray:
    """学習側の行に内側の検証 fold 番号を割り当てる（-1 は内側 CV に使わない）。

    試験ごとに、その試験の学習側の WSI を順に 0..n_inner-1 へ配る。学習側に WSI が 1 枚しか
    残らない試験は、**内側 CV の学習からも検証からも外す**（設計書の「WSI が 2 枚の試験はその外側
    fold の内側 CV から外す」の字義どおり。2026-12-16、Astra の指摘 2。以前は検証からだけ外していた）。
    """
    a = np.full(len(wsi), -1)
    for e in np.unique(exp[tr]):
        ws = np.unique(wsi[tr & (exp == e)])
        if len(ws) < 2:
            continue
        for i, w in enumerate(rng.permutation(ws)):
            a[wsi == w] = i % n_inner
    a[~tr] = -1
    return a


def main() -> None:
    project_root = Path(os.environ["PROJECT_ROOT"])
    sys.path.insert(0, str(project_root))
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata
    from lib.probe import fit_softmax, predict_softmax, to_device
    from lib.within_wsi_eval import within_wsi_auroc

    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="config の models の名前、または uni2h")
    ap.add_argument("--parts", default="auto", help="A,B,C,perm のうち回すもの（auto は A,B,C と、perm_model なら perm）")
    # 置換は 1 条件で約 10 時間かかり（2026-12-17 の実測。帰無のラベルは当てはめに
    # 反復が要るので、A の 1 条件より 1 桁長い）、2 条件を 1 ジョブに入れるとジョブの
    # 上限 16 時間に収まらない。位置ごとに別のジョブへ分けられるようにする。
    # 計算の中身は変わらず、回す条件を選ぶだけ。
    ap.add_argument("--perm-position", default="", help="置換で回す位置（空なら config の perm_positions すべて）")
    args = ap.parse_args()
    config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
    parts = ["A", "B", "C"] + (["perm"] if args.model == config["perm_model"] else []) \
        if args.parts == "auto" else args.parts.split(",")
    perm_positions = [args.perm_position] if args.perm_position else list(config["perm_positions"])
    if any(q not in config["perm_positions"] for q in perm_positions):
        raise ValueError(f"config の perm_positions に無い位置: {perm_positions}")
    variant_key = args.model if args.parts == "auto" else f"{args.model}__{'_'.join(parts)}"
    if args.perm_position:
        variant_key += f"__{args.perm_position}"
    run_dir = Path(get_run_dir(project_root, __file__, variant_key, output_root=os.environ.get("OUTPUT_ROOT")))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "experiment.log")])
    log = logging.getLogger()
    write_run_metadata(run_dir, exp_name=os.environ["EXP_NAME"], variant_key=variant_key)
    t0 = time.time()
    torch.manual_seed(config["seed"])
    results = {"model": args.model, "parts": parts}

    # --- パッチの表（EXP_ID と所見ラベルはここから）---
    K = pd.read_parquet(config["patches"])
    K["slide_id"] = K["slide_id"].astype(str)
    n_all = len(K)
    # パッチの表は、パスが同じままでも中身（行の並び・EXP_ID・所見ラベル）が変わりうる。
    # 再開キャッシュの照合に使うため、実際に読む列の中身から指紋を作る（2026-12-17、Astra の指摘 4）。
    h_ = hashlib.sha256()
    for c_ in ["slide_id", "patch_idx", "EXP_ID", "compound"] + list(config["label_cols"]) + ["task__parenchyma"]:
        h_.update(c_.encode())
        a_ = K[c_].to_numpy()
        # 文字列は object や pandas の文字列型で返ることがあり、そのままだとポインタを
        # 読んでしまう。固定幅の Unicode に直してから中身を読む（2026-12-17、Astra の指摘 1）。
        if a_.dtype.kind in "OUS":
            a_ = a_.astype("U")
        h_.update(np.ascontiguousarray(a_).tobytes())
    patches_id = h_.hexdigest()

    # --- 特徴（位置 × 層）---
    nonfinite, ex = None, None
    if args.model == "uni2h":
        # 0007 と同じ取り方で CLS を計算し直す（0004 には入っていないため）。層は 1 つ。
        import torch.nn.functional as Fn
        from lib.uni2h import IMAGENET_MEAN, IMAGENET_STD, load_uni2h
        imgs = np.load(config["images_224"], mmap_mode="r")
        model = load_uni2h(config["hf_hub_cache"]).to("cuda").eval()
        mean = torch.tensor(IMAGENET_MEAN, device="cuda").view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device="cuda").view(1, 3, 1, 1)
        CLS = np.empty((n_all, 1, 1536), dtype=np.float32)   # 0007 と同じ精度（2026-12-16、Astra の指摘 3）
        for b0 in range(0, n_all, 128):
            x = torch.from_numpy(np.ascontiguousarray(imgs[b0:b0 + 128])).to("cuda").permute(0, 3, 1, 2).float().div(255)
            x = (x - mean) / std
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                c = model.forward_head(model.forward_features(x))
            CLS[b0:b0 + len(x), 0] = Fn.normalize(c.float(), dim=1).cpu().numpy()
        del model
        torch.cuda.empty_cache()
        feats = {"uni_cls": CLS}
        layers = [0]
        st_ = Path(config["images_224"]).stat()
        input_id = f"uni2h:{config['images_224']}:{st_.st_size}:{st_.st_mtime_ns}:K={patches_id}"
        log.info(f"UNI2-h CLS {CLS.shape} in {time.time() - t0:.0f}s")
    else:
        ex = project_root / config["extract_root"] / config["models"][args.model]
        index = pd.read_parquet(ex / "index.parquet")
        index["slide_id"] = index["slide_id"].astype(str)
        # 0004 の行の並びとパッチの表の並びが同じであることを確かめる（EXP_ID を行番号で結ぶため）
        if not (index["slide_id"].to_numpy() == K["slide_id"].to_numpy()).all() or \
           not (index["patch_idx"].to_numpy() == K["patch_idx"].to_numpy()).all():
            raise ValueError("0004 の index.parquet とパッチの表の行の並びが違う")
        feats = {p: np.load(ex / v["file"], mmap_mode="r") for p, v in config["positions"].items()}
        n_layers = feats["last_neutral"].shape[1]
        if config["layers"] != "linspace8":
            raise ValueError(config["layers"])
        layers = sorted({int(round(x)) for x in np.linspace(0, n_layers - 1, 8)})
        # 有限でない次元の表（0005 と同じ決め打ち。float16 のあふれで inf になる列を落とす）
        nf_path = project_root / config["extract_root"] / "nonfinite" / f"{ex.name}.json"
        sys.path.insert(0, str(project_root / "tools"))
        from scan_nonfinite import table_sha256
        nf = json.loads(nf_path.read_text())
        if nf["sha256"] != table_sha256(nf):
            raise ValueError(f"{nf_path}: sha256 が中身と合わない")
        if nf["variant"] != ex.name or nf["n_rows"] != n_all:
            raise ValueError(f"{nf_path}: 変種か行数が違う")
        nonfinite = nf["files"]
        st_ = [(v["file"], (ex / v["file"]).stat().st_size, (ex / v["file"]).stat().st_mtime_ns)
               for v in config["positions"].values()]
        input_id = f"{ex.name}:{nf['sha256']}:{st_}:K={patches_id}"   # 同じパスで中身を差し替えても気づけるように
        log.info(f"{ex.name}: 層 {n_layers}、使う層 {layers}")
    results["layers"] = layers
    dropped = {}

    def Xdev(pos: str, layer: int, rows: np.ndarray):
        """位置 pos・層 layer の特徴を GPU に載せる（決め打ちの表にある次元は落とす）。"""
        x = np.asarray(feats[pos][rows, layer])
        if nonfinite is not None:
            cols = nonfinite[config["positions"][pos]["file"]].get(str(layer), [])
            if cols:
                x = np.delete(x, cols, axis=1)
                dropped[f"{pos}__L{layer}"] = len(cols)
        X = to_device(x)
        if not bool(torch.isfinite(X).all()):
            raise ValueError(f"{pos} 層 {layer}: 列を落とした後にも有限でない値がある")
        return X

    # --- A の標本（正常実質 × WSI が 2 枚以上ある試験）---
    par = K["task__parenchyma"].to_numpy()
    cnt = K[par].groupby("EXP_ID")["slide_id"].nunique()
    keep_exp = sorted(cnt[cnt >= config["min_wsi_per_exp"]].index)
    drop_exp = {str(e): int((par & (K["EXP_ID"] == e).to_numpy()).sum()) for e in sorted(cnt[cnt < config["min_wsi_per_exp"]].index)}
    sub = np.where(par & K["EXP_ID"].isin(keep_exp).to_numpy())[0]
    exp = pd.Categorical(K["EXP_ID"].to_numpy()[sub], categories=keep_exp).codes.astype(int)
    wsi, wsi_names = pd.factorize(K["slide_id"].to_numpy()[sub])
    n_cls, n_wsi, n_sub = len(keep_exp), len(wsi_names), len(sub)
    exp_of_wsi = np.array([exp[wsi == w][0] for w in range(n_wsi)])
    if (np.bincount(exp_of_wsi, minlength=n_cls) < config["min_wsi_per_exp"]).any():
        raise ValueError("WSI が足りない試験が残っている")
    chance = 1.0 / n_cls
    results["A_sample"] = {"n_patches": n_sub, "n_exp": n_cls, "n_wsi": n_wsi,
                           "n_compounds": int(pd.unique(K["compound"].to_numpy()[sub]).size),
                           "chance": chance, "excluded_exp_patches": drop_exp,
                           "patches_per_exp": {str(e): int(c) for e, c in zip(keep_exp, np.bincount(exp, minlength=n_cls))}}
    log.info(f"A の標本: {n_sub} パッチ / {n_cls} 試験 / {n_wsi} WSI、外した試験 {len(drop_exp)} 件")

    # --- ブートストラップの引き直し（EXP_ID の中で層別して WSI 単位で復元抽出）---
    rows_of_wsi = [np.where(wsi == w)[0] for w in range(n_wsi)]

    def boot_idx(exp_of_wsi_: np.ndarray, rng) -> list:
        wsi_of_exp = [np.where(exp_of_wsi_ == e)[0] for e in range(n_cls)]
        out = []
        for _ in range(config["n_boot"]):
            pick = np.concatenate([rng.choice(ws, len(ws), replace=True) for ws in wsi_of_exp])
            out.append(np.concatenate([rows_of_wsi[w] for w in pick]))
        return out

    def boot_ci(y_true: np.ndarray, y_pred: np.ndarray, idx: list, qs=(2.5, 97.5)) -> tuple:
        b = np.array([bacc(y_true[i], y_pred[i], n_cls) for i in idx])
        b = (b - chance) / (1 - chance)
        return tuple(float(np.percentile(b, q)) for q in qs)

    # --- A ---
    a_rows, oof_frames = [], []
    if "A" in parts:
        yt_all = torch.as_tensor(exp, device="cuda", dtype=torch.long)
        Cs = list(config["C_grid"])
        idx_boot = boot_idx(exp_of_wsi, np.random.default_rng(config["seed"]))
        cache = run_dir / "a_parts"
        cache.mkdir(exist_ok=True)
        # 途中から再開するときに、設定を変えたのに古い結果を読んでしまわないよう、
        # 学習に効く設定の指紋を一緒に保存して照合する（2026-12-16）。
        fp_cfg = hashlib.sha256(json.dumps(
            {**{k: config[k] for k in ("seed", "min_wsi_per_exp", "C_grid", "C_fixed", "n_inner_folds",
                                       "tie_eps", "max_iter", "patches", "extract_root", "layers")},
             "input": input_id}, sort_keys=True).encode()).hexdigest()
        for pos in feats:
            for layer in layers:
                ta = time.time()
                # 条件ごとに保存して、途中で止まっても続きから回せるようにする
                # （-extra に回ると Preempt されうるため。2026-12-16）
                f_ = cache / f"{pos}__L{layer}.npz"
                if f_.exists():
                    z = np.load(f_)
                    if str(z["cfg"]) != fp_cfg:
                        raise ValueError(f"{f_}: 設定の指紋が今の設定と違う。消してから回し直す")
                    oof, chosen = {"cv": z["cv"], "fixed": z["fixed"]}, list(z["chosen"])
                    conv = json.loads(str(z["conv"]))
                    log.info(f"A {pos} L{layer}: 済みの結果を読む")
                else:
                    X = Xdev(pos, layer, sub)
                    oof = {"cv": np.full(n_sub, -1), "fixed": np.full(n_sub, -1)}
                    chosen, conv = [], new_conv()
                    for w in range(n_wsi):
                        te = wsi == w
                        tr = ~te
                        a = inner_assign(wsi, exp, tr, config["n_inner_folds"], np.random.default_rng(config["seed"] * 1000 + w))
                        sc = np.full((config["n_inner_folds"], len(Cs)), np.nan)
                        for j in range(config["n_inner_folds"]):
                            iv = a == j
                            itr = (a >= 0) & ~iv       # 内側 CV に使える行だけ（a == -1 は外す）
                            if not iv.any():
                                continue
                            for c, C_ in enumerate(Cs):
                                m = fit_softmax(X[itr], yt_all[itr], C_, config["max_iter"])
                                note_conv(conv, m)
                                sc[j, c] = bacc(exp[iv], predict_softmax(m, X[iv]).cpu().numpy(), n_cls)
                        mean = np.nanmean(sc, axis=0)
                        j_star = int(np.where(mean >= np.nanmax(mean) - config["tie_eps"])[0][0])
                        for scheme, C_ in (("cv", Cs[j_star]), ("fixed", config["C_fixed"])):
                            m = fit_softmax(X[tr], yt_all[tr], C_, config["max_iter"])
                            note_conv(conv, m)
                            oof[scheme][te] = predict_softmax(m, X[te]).cpu().numpy()
                        chosen.append(Cs[j_star])
                        if (w + 1) % 20 == 0:
                            log.info(f"  A {pos} L{layer}: 外側 {w + 1}/{n_wsi}（{time.time() - ta:.0f}s）")
                    del X
                    torch.cuda.empty_cache()
                    save_atomic(f_, np.savez, cv=oof["cv"], fixed=oof["fixed"],
                                chosen=np.array(chosen), cfg=fp_cfg, conv=json.dumps(conv))
                for scheme in ("cv", "fixed"):
                    b = bacc(exp, oof[scheme], n_cls)
                    lo, hi = boot_ci(exp, oof[scheme], idx_boot)
                    a_rows.append({"model": args.model, "position": pos, "layer": layer, "C_scheme": scheme,
                                   "bacc": b, "A_prime": (b - chance) / (1 - chance), "ci_lo": lo, "ci_hi": hi,
                                   "C_mode": float(pd.Series(chosen).mode().iloc[0]) if scheme == "cv" else config["C_fixed"]})
                    oof_frames.append(pd.DataFrame({"model": args.model, "position": pos, "layer": layer,
                                                    "C_scheme": scheme, "row": sub, "slide_id": wsi_names[wsi],
                                                    "exp": exp, "pred": oof[scheme]}))
                results.setdefault("A_C_chosen", {})[f"{pos}__L{layer}"] = [float(c) for c in chosen]
                results.setdefault("A_convergence", {})[f"{pos}__L{layer}"] = conv
                log.info(f"A {pos} L{layer}: A'(cv)={a_rows[-2]['A_prime']:.3f} A'(fixed)={a_rows[-1]['A_prime']:.3f} "
                         f"({time.time() - ta:.0f}s)")
        pd.DataFrame(a_rows).to_csv(run_dir / "a_summary.csv", index=False)
        pd.concat(oof_frames).to_parquet(run_dir / "a_oof.parquet", index=False)

    # --- B（0005・0007 の out-of-fold の予測を読み直す。新たに学習しない）---
    if "B" in parts:
        rng_b = np.random.default_rng(config["seed"])
        b_rows = []
        lc = None
        if args.model == "uni2h":
            P = pd.concat([pd.read_parquet(project_root / config["uni2h_root"] / r / "predictions.parquet")
                           for r in config["uni2h_runs"]])
            P = P[P["neg_mode"] == "plain"]
            cols = {("uni_cls", 0): "cls_lr"}
        else:
            # 0005 は既定の変種（qwen25_vl_7b の size504）だけ --extract-variant 無しで回してあり、
            # 出力名に変種名が付かない（outputs/0005_.../folds01234）。ほかは <変種>__folds01234。
            # 2026-12-18、ジョブ 30130 がここで FileNotFoundError になって判明。
            d0005 = project_root / config["probe0005_root"] / (
                "folds01234" if ex.name == config["probe0005_default_variant"] else f"{ex.name}__folds01234")
            P = pd.read_parquet(d0005 / "predictions.parquet")
            lc = pd.read_csv(d0005 / "layer_curve.csv").set_index(["task", "method", "layer"])["within_wsi_N1"]
            cols = {(pos, l): f"{config['positions'][pos]['probe']}__L{l}" for pos in config["positions"] for l in layers}
            missing = [c for c in cols.values() if c not in P.columns]
            if missing:
                raise ValueError(f"0005 の予測に無い列がある（層の決め方が違う？）: {missing}")
        P["slide_id"] = P["slide_id"].astype(str)
        for task in config["targets"]:
            Pt = P[(P["task"] == task) & ((P["y"] == 1) | P["is_N1"])]
            per_comp = {}
            for (pos, layer), col in cols.items():
                frames = []
                for k in sorted(Pt["fold"].unique()):
                    pw = within_wsi_auroc(Pt[Pt.fold == k].rename(columns={col: "s"}), "s", "y",
                                          config["min_pos_per_wsi"], config["min_neg_per_wsi"])
                    if len(pw):
                        m_ = pw.groupby("compound")["auroc"].mean()
                        frames.append(pd.DataFrame({"compound": m_.index, "auroc": m_.to_numpy(), "fold": k}))
                per_comp[(pos, layer)] = pd.concat(frames).sort_values("compound").reset_index(drop=True)
            # 化合物の顔ぶれと fold の対応は条件によらず同じ（WSI を外す条件は
            # 陽性・陰性の数だけで決まり、スコアを見ない）。条件どうしを対応させるため、
            # 引き直す組は 1 つの課題で 1 組だけ作って使い回す（2026-12-16、Neon の指摘 3）。
            base = list(per_comp.values())[0][["compound", "fold"]]
            for v in per_comp.values():
                if not v[["compound", "fold"]].equals(base):
                    raise ValueError(f"{task}: 条件によって化合物と fold の対応が違う")
            fidx = pd.factorize(base["fold"])[0]
            n_f = int(fidx.max()) + 1
            draws = [rng_b.integers(0, len(base), len(base)) for _ in range(config["n_boot"])]

            # fold ごとに化合物を平均し、その fold 平均を取る（0005・0007 の集計と同じ。
            # 化合物 5 fold は fold ごとの化合物数が違う（4〜9）ので、化合物等重みとは値が変わる。
            # 2026-12-16、Astra の指摘 1）。
            def fold_mean(a_: np.ndarray, f_: np.ndarray) -> float:
                tot = np.bincount(f_, weights=a_, minlength=n_f)
                cnt = np.bincount(f_, minlength=n_f)
                m_ = cnt > 0
                return float((tot[m_] / cnt[m_]).mean())

            for (pos, layer), v in per_comp.items():
                a_ = v["auroc"].to_numpy()
                auroc = fold_mean(a_, fidx)
                if lc is not None:   # 0005 が出した層ごとの値と突き合わせる（集計の一致の検査）
                    ref = lc.get((task, config["positions"][pos]["probe"], layer))
                    if ref is None or abs(auroc - ref) > 1e-9:
                        raise ValueError(f"{task} {pos} L{layer}: 0005 の layer_curve と合わない "
                                         f"（こちら {auroc}、0005 {ref}）")
                bs = np.array([fold_mean(a_[d], fidx[d]) for d in draws])
                b_rows.append({"model": args.model, "task": task, "position": pos, "layer": layer,
                               "auroc_within_wsi_N1": auroc, "B_prime": (auroc - 0.5) / 0.5,
                               "n_compounds": int(len(a_)), "n_folds": n_f,
                               "ci_lo": float((np.percentile(bs, 2.5) - 0.5) / 0.5),
                               "ci_hi": float((np.percentile(bs, 97.5) - 0.5) / 0.5)})
        pd.DataFrame(b_rows).to_csv(run_dir / "b_summary.csv", index=False)
        log.info(f"B: {len(b_rows)} 行（0005・0007 の予測から取り直し）")

    # --- C（k 近傍。全 9,710 枚、同じ WSI は除く）---
    if "C" in parts:
        c_rows = []
        Lb = torch.as_tensor(K[config["label_cols"]].to_numpy().astype(np.float32), device="cuda")
        exp_all = torch.as_tensor(pd.factorize(K["EXP_ID"])[0], device="cuda")
        sid_all = torch.as_tensor(pd.factorize(K["slide_id"])[0], device="cuda")
        kk = config["knn_k"]
        for pos in feats:
            for layer in layers:
                X = Xdev(pos, layer, np.arange(n_all))
                X = torch.nn.functional.normalize(X.float(), dim=1)
                share_lab, share_exp, per_lab = [], [], {c: [] for c in config["label_cols"]}
                too_few = 0
                for b0 in range(0, n_all, config["knn_chunk"]):
                    q = X[b0:b0 + config["knn_chunk"]]
                    sim = q @ X.T
                    same = sid_all[b0:b0 + len(q), None] == sid_all[None, :]
                    avail = (~same).sum(1)
                    too_few += int((avail < kk).sum())
                    sim = sim.masked_fill(same, -torch.inf)
                    nbr = sim.topk(kk, dim=1).indices
                    ok = avail >= kk
                    Ln = Lb[nbr]
                    sl = (Ln * Lb[b0:b0 + len(q), None, :]).sum(-1) > 0
                    share_lab.append(sl.float().mean(1)[ok])
                    share_exp.append((exp_all[nbr] == exp_all[b0:b0 + len(q), None]).float().mean(1)[ok])
                    for i, c in enumerate(config["label_cols"]):
                        has = (Lb[b0:b0 + len(q), i] > 0) & ok
                        if has.any():
                            per_lab[c].append((Ln[:, :, i] > 0).float().mean(1)[has])
                del X
                torch.cuda.empty_cache()
                sl = torch.cat(share_lab).mean().item()
                se = torch.cat(share_exp).mean().item()
                c_rows.append({"model": args.model, "position": pos, "layer": layer, "k": kk,
                               "n_excluded_too_few_neighbors": too_few,
                               "share_label": sl, "share_exp": se, "ratio": sl / se if se > 0 else float("nan"),
                               **{f"share__{c}": float(torch.cat(v).mean()) if v else float("nan")
                                  for c, v in per_lab.items()}})
                log.info(f"C {pos} L{layer}: label {sl:.3f} / exp {se:.3f} = {c_rows[-1]['ratio']:.2f}")
        pd.DataFrame(c_rows).to_csv(run_dir / "c_summary.csv", index=False)

    # --- 帰無の置換（予備の検出力）---
    if "perm" in parts:
        p_rows = []
        fp_perm = hashlib.sha256(json.dumps(
            {**{k: config[k] for k in ("seed", "min_wsi_per_exp", "C_fixed", "max_iter", "n_perm",
                                       "patches", "extract_root", "layers")},
             "input": input_id}, sort_keys=True).encode()).hexdigest()
        for pos in perm_positions:
            layer = layers[-1] if pos == "last_neutral" else layers[len(layers) // 2]
            tp = time.time()
            pcache = run_dir / "perm_parts"
            pcache.mkdir(exist_ok=True)
            fp = pcache / f"{pos}__L{layer}.npz"
            rng_p = np.random.default_rng(config["seed"])
            Yw = np.stack([exp_of_wsi[rng_p.permutation(n_wsi)] for _ in range(config["n_perm"])])  # (P, n_wsi)
            if fp.exists():
                z = np.load(fp)
                if str(z["cfg"]) != fp_perm:
                    raise ValueError(f"{fp}: 設定の指紋が今の設定と違う。消してから回し直す")
                oof = z["oof"]
                conv_p = json.loads(str(z["conv"]))
                log.info(f"perm {pos} L{layer}: 済みの結果を読む")
            else:
                X = Xdev(pos, layer, sub)
                conv_p = new_conv()
                Y = torch.as_tensor(Yw[:, wsi], device="cuda", dtype=torch.long)                    # (P, n_sub)
                oof = np.full((config["n_perm"], n_sub), -1, dtype=np.int16)
                # 本番の A と同じ経路（1 問題ずつ、C = 1.0 固定）で解く。まとめて解くと
                # 収束が揃わず、帰無の側だけ当てはまりが悪くなって検出力を過大に見積もる。
                for w in range(n_wsi):
                    te = wsi == w
                    tr = ~te
                    for p_ in range(config["n_perm"]):
                        m = fit_softmax(X[tr], Y[p_, tr], config["C_fixed"], config["max_iter"])
                        note_conv(conv_p, m)
                        oof[p_, te] = predict_softmax(m, X[te]).cpu().numpy()
                    if (w + 1) % 10 == 0:
                        log.info(f"  perm {pos} L{layer}: 外側 {w + 1}/{n_wsi}（{time.time() - tp:.0f}s）")
                del X, Y
                torch.cuda.empty_cache()
                # 指紋も同じ npz に入れる（別ファイルだと片方だけ残りうる。Neon 第 2 回の指摘 1）
                save_atomic(fp, np.savez, oof=oof, cfg=fp_perm, conv=json.dumps(conv_p))
            hits = 0
            for p_ in range(config["n_perm"]):
                yp = Yw[p_][wsi]
                idx = boot_idx(Yw[p_], np.random.default_rng(config["seed"] * 10000 + p_))
                lo90, hi90 = boot_ci(yp, oof[p_], idx, qs=(5.0, 95.0))
                b = (bacc(yp, oof[p_], n_cls) - chance) / (1 - chance)
                hits += int(hi90 < config["delta"])
                p_rows.append({"model": args.model, "position": pos, "layer": layer, "perm": p_,
                               "A_prime": b, "ci90_lo": lo90, "ci90_hi": hi90,
                               "declares_equivalence": bool(hi90 < config["delta"])})
            power = hits / config["n_perm"]
            results.setdefault("perm_power", {})[f"{pos}__L{layer}"] = power
            results.setdefault("perm_convergence", {})[f"{pos}__L{layer}"] = conv_p
            log.info(f"perm {pos} L{layer}: 検出力 {power:.3f}（{hits}/{config['n_perm']}、{time.time() - tp:.0f}s）")
        pd.DataFrame(p_rows).to_csv(run_dir / "perm.csv", index=False)
        pw = results["perm_power"]
        results["perm_positions_run"] = perm_positions
        # 位置ごとに分けて回したときは、このジョブだけでは判定しない。
        # 片方の条件だけで真になってしまうため（2026-12-17、Astra の指摘 1）。
        # 全部の位置を回したときだけ判定を書き、分けたときは集計の側で
        # 両方の results.json を読んで min(検出力) >= 0.8 を見る。
        if sorted(perm_positions) == sorted(config["perm_positions"]):
            results["perm_power_ok"] = bool(min(pw.values()) >= 0.8)
            log.info(f"予備の検出力: {pw}（0.8 以上が両方なら同等性を主張してよい: {results['perm_power_ok']}）")
        else:
            log.info(f"予備の検出力: {pw}（位置を分けて回したので、判定は両方そろってから）")

    # 落とした列は、途中から再開して Xdev を通らなかった条件でも記録できるよう、表から数え直す
    results["nonfinite_dropped_cols"] = dropped if nonfinite is None else {
        f"{pos}__L{layer}": len(nonfinite[v["file"]].get(str(layer), []))
        for pos, v in config["positions"].items() for layer in layers}
    results["elapsed_s"] = time.time() - t0
    (run_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=float))
    complete_run(run_dir)


if __name__ == "__main__":
    main()
