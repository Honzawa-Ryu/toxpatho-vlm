"""0004 を --part k/n で分けて流した出力を 1 つの変種につなぐ（MedGemma 2 の 1120 が Grace の 12 時間に収まらないため、2026-12-11）。
使い方: python merge_parts.py <変種名> <n>（例 medgemma2_26b_a4b__size504__mst1120 3）。<変種名>__part<k>of<n> が k = 0..n-1 まですべて完了していることを確かめてからつなぐ。
n を引数で受けるのは、同じ変種名で動作確認の分割（例 part0of1000）が残っていても取り違えないため（2026-12-16）。
つないだ結果は、分けずに流したときと同じ形（行の順は 0010 の patches.parquet と同じ）。"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def main() -> None:
    project_root = Path(os.environ["PROJECT_ROOT"])
    sys.path.insert(0, str(project_root))
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata

    variant, n = sys.argv[1], int(sys.argv[2])
    exp_out = project_root / "outputs" / Path(__file__).parent.name
    parts = sorted(exp_out.glob(f"{variant}__part*of{n}"), key=lambda d: int(d.name.split("__part")[1].split("of")[0]))
    assert [d.name for d in parts] == [f"{variant}__part{k}of{n}" for k in range(n)], [d.name for d in parts]
    for d in parts:
        assert json.loads((d / "completion.json").read_text())["status"] == "completed", d
    R = [json.loads((d / "results.json").read_text()) for d in parts]
    assert [r["rows"][0] for r in R] == [0] + [r["rows"][1] for r in R[:-1]], "行の範囲が連続していない"
    # 各 part で、行の範囲・index.parquet・すべての .npy の行数が揃っていることを、つなぐ前に確かめる（2026-12-16）。
    names = sorted(f.name for f in parts[0].glob("*.npy"))
    for d, r in zip(parts, R):
        want = r["rows"][1] - r["rows"][0]
        assert len(pd.read_parquet(d / "index.parquet")) == want, (d.name, "index.parquet", want)
        assert sorted(f.name for f in d.glob("*.npy")) == names, (d.name, "npy の顔ぶれが違う")
        for f in names:
            a = np.load(d / f, mmap_mode="r")
            assert len(a) == want, (d.name, f, want)
            a0 = np.load(parts[0] / f, mmap_mode="r")
            assert a.dtype == a0.dtype and a.shape[1:] == a0.shape[1:], (d.name, f, a.dtype, a.shape)

    # 書き出す前に、全体の整合を確かめる（2026-12-16）。
    total = R[-1]["rows"][1]
    for k in ("n_image_tokens", "format_suffix", "image_processor", "batch_size", "image_mean_from", "revision"):
        assert all(r.get(k) == R[0].get(k) for r in R), k
    I = pd.concat([pd.read_parquet(d / "index.parquet") for d in parts], ignore_index=True)
    A = pd.concat([pd.read_parquet(d / "answer_scores.parquet") for d in parts], ignore_index=True)
    assert len(I) == total, (len(I), total)
    # 指示文が丸ごと落ちていないかを、config.yml の顔ぶれと照らして確かめる（neutral は回答スコアを取らない）。
    want_prompts = set(yaml.safe_load(open(Path(__file__).parent / "config.yml"))["prompts"]) - {"neutral"}
    assert set(A["prompt"]) == want_prompts, (sorted(set(A["prompt"])), sorted(want_prompts))
    assert A.groupby("prompt")["row"].apply(lambda x: (np.sort(x.values) == np.arange(total)).all()).all(), "行が欠けているか重複している"
    assert len(A) == total * len(want_prompts), (len(A), total, len(want_prompts))
    assert names == sorted([f"last_{p}.npy" for p in want_prompts | {"neutral"}] + ["image_mean.npy", "image_max.npy"]), names

    run_dir = Path(get_run_dir(project_root, __file__, variant))
    write_run_metadata(run_dir, exp_name=Path(__file__).parent.name, variant_key=variant, merged_from=[d.name for d in parts])
    I.to_parquet(run_dir / "index.parquet", index=False)
    A.to_parquet(run_dir / "answer_scores.parquet", index=False)
    for f in names:
        arrs = [np.load(d / f, mmap_mode="r") for d in parts]
        out = np.lib.format.open_memmap(run_dir / f, mode="w+", dtype=arrs[0].dtype, shape=(total,) + arrs[0].shape[1:])
        i = 0
        for a in arrs:
            out[i:i + len(a)] = a
            i += len(a)
        out.flush()
    res = {k: v for k, v in R[0].items() if k not in ("rows", "part", "elapsed_s", "n_patches", "yes_no_mass_median", "yes_no_mass_lt_0.9", "frac_answer_yes")}
    res.update({"merged_from": [d.name for d in parts], "n_patches": total,
                "elapsed_s": sum(r["elapsed_s"] for r in R),
                "yes_no_mass_median": A.groupby("prompt")["yes_no_mass"].median().astype(float).to_dict(),
                "yes_no_mass_lt_0.9": A.groupby("prompt")["yes_no_mass"].apply(lambda x: float((x < 0.9).mean())).to_dict(),
                "frac_answer_yes": A.groupby("prompt")["score"].apply(lambda x: float((x > 0).mean())).to_dict()})
    (run_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, ensure_ascii=False))
    complete_run(run_dir)


if __name__ == "__main__":
    main()
