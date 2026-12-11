"""0014 の診断: Gemma 4 26B-A4B で、指示文を変えると深い層の画像トークンが変わった（動作確認 29677、層 30 で余弦類似度の最小 0.35）。
注意のマスクは、画像トークンが後ろの指示文を見ない作り（transformers 5.27 の create_masks_for_vision_model）。原因の候補は MoE で、
専門家ごとの行列計算に入る行の数が系列で変わり、丸めの差で専門家の選択が入れ替わって差が層ごとに広がること。次を比べる。
  same: 同じ入力を 2 回（実行ごとの揺らぎ）
  trunc: 画像の終わりの記号で系列を切ったもの（因果的な注意なら、画像トークンの状態は切っても変わらないはず）
  prompt: 指示文を中立のものに変えたもの（0014 本体の (d) と同じ比較）
全層で、画像トークンの差の最大と余弦類似度の最小、MoE のモデルでは選ばれた専門家が違う画像トークンの割合を記録する。
dense の Gemma 4 31B（0013 で取得済み）でも同じ比較をする。結果は判定に使わない。"""
import argparse
import json
import logging
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def main() -> None:
    project_root = Path(os.environ["PROJECT_ROOT"])
    sys.path.insert(0, str(project_root))
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="0004 の alt_models、無ければ 0013 の models の名前")
    ap.add_argument("--n", type=int, default=4, help="パッチの数")
    args = ap.parse_args()
    config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
    c4 = yaml.safe_load(open(project_root / config["models_from"]))
    c13 = yaml.safe_load(open(project_root / "experiments/0013_20261209_bayer_label_survey_local/config.yml"))
    m = c4["alt_models"].get(args.model) or c13["models"][args.model]
    variant_key = f"diag_invariance__{args.model}__{platform.machine()}"
    run_dir = Path(get_run_dir(project_root, __file__, variant_key, output_root=os.environ.get("OUTPUT_ROOT")))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "experiment.log")])
    log = logging.getLogger()
    write_run_metadata(run_dir, exp_name=os.environ["EXP_NAME"], variant_key=variant_key)

    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_dir = Path(snapshot_download(m["model_id"], revision=m["revision"]))
    processor = AutoProcessor.from_pretrained(model_dir)
    for k_, v_ in m.get("image_processor", {}).items():
        assert hasattr(processor.image_processor, k_), f"image_processor に {k_} が無い"
        setattr(processor.image_processor, k_, v_)
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
    img_tok = processor.tokenizer.image_token_id
    ck = m.get("chat_kwargs", {})
    prompts = c4["prompts"]

    routers = [mod for nm, mod in model.named_modules() if type(mod).__name__.endswith("TextRouter")]
    picks = []
    hooks = [r.register_forward_hook(lambda _m, _a, o: picks.append(o[2].detach().sort(-1).values)) for r in routers]
    log.info(f"model {args.model} family {model.config.model_type} routers {len(routers)}")
    per_layer = len(routers) == model.config.text_config.num_hidden_layers  # 全層に MoE があるときだけ、層とルータを対応づける

    def enc(prompt, img):
        text = processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
                                             tokenize=False, add_generation_prompt=True, **ck)
        return processor(text=[text], images=[[img]], return_tensors="pt").to("cuda")

    def run(inp):
        picks.clear()
        with torch.inference_mode():
            out = model(**inp, output_hidden_states=True)
        pos = (inp["input_ids"][0] == img_tok).nonzero()[:, 0]
        # ルータは (B*S, k) を返す（B=1）。画像トークンの行だけ取る
        return [h[0, pos].float() for h in out.hidden_states], [p[pos] for p in picks]

    def truncate(inp):
        end = int((inp["input_ids"][0] == img_tok).nonzero()[-1, 0]) + 2  # 画像の終わりの記号まで
        return {k: (v[:, :end] if torch.is_tensor(v) and v.dim() == 2 and v.shape[1] == inp["input_ids"].shape[1] else v)
                for k, v in inp.items()}

    imgs = np.load(project_root / config["images_256"], mmap_mode="r")
    rows = []
    for i in np.linspace(0, len(imgs) - 1, args.n).round().astype(int):
        img = Image.fromarray(imgs[i]).resize((config["size"], config["size"]), Image.BICUBIC)
        a_in = enc(prompts["mitosis"], img)
        ha, ra = run(a_in)
        for name, other in (("same", a_in), ("trunc", truncate(a_in)), ("prompt", enc(prompts["neutral"], img))):
            hb, rb = run(other)
            for l, (x, y) in enumerate(zip(ha, hb)):
                rows.append({"row": int(i), "compare": name, "layer": l, "max_abs_diff": (x - y).abs().max().item(),
                             "min_cos": torch.nn.functional.cosine_similarity(x, y, -1).min().item(),
                             # 層 l の出力の前にある MoE は l 番目のルータ（hidden_states[0] は埋め込み）
                             "frac_tokens_expert_changed": (float((ra[l - 1] != rb[l - 1]).any(-1).float().mean()) if per_layer and l >= 1 else None)})
    for h in hooks:
        h.remove()
    D = pd.DataFrame(rows)
    D.to_csv(run_dir / "invariance_by_layer.csv", index=False)
    S = D.groupby(["compare", "layer"]).agg(max_abs_diff=("max_abs_diff", "max"), min_cos=("min_cos", "min"),
                                           frac_expert_changed=("frac_tokens_expert_changed", "max")).reset_index()
    res = {"model": args.model, "family": model.config.model_type, "n_routers": len(routers),
           "first_layer_nonzero_diff": {c: (int(d[d.max_abs_diff > 0].layer.min()) if (d.max_abs_diff > 0).any() else None) for c, d in S.groupby("compare")},
           "last_layer": {c: d.iloc[-1][["max_abs_diff", "min_cos", "frac_expert_changed"]].to_dict() for c, d in S.groupby("compare")},
           "by_layer": {c: d.drop(columns="compare").round(6).to_dict("records") for c, d in S.groupby("compare")}}
    (run_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    log.info(json.dumps({k: v for k, v in res.items() if k != "by_layer"}, ensure_ascii=False, default=float))
    complete_run(run_dir)


if __name__ == "__main__":
    main()
