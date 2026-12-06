"""0011 Patho-R1-7B の重みの取得と、候補トークンの確認。"""
import json
import os
import sys
from pathlib import Path

import yaml


def main() -> None:
    project_root = Path(os.environ["PROJECT_ROOT"])
    sys.path.insert(0, str(project_root))
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
    run_dir = Path(get_run_dir(project_root, __file__, "default", output_root=os.environ.get("OUTPUT_ROOT")))
    write_run_metadata(run_dir, exp_name=os.environ["EXP_NAME"], variant_key="default")
    d = Path(snapshot_download(config["model_id"], revision=config["revision"]))
    tok = AutoTokenizer.from_pretrained(d)
    yes = [tok.decode([i]) for i in config["yes_ids"]]
    no = [tok.decode([i]) for i in config["no_ids"]]
    res = {"snapshot": str(d), "files": sorted(p.name for p in d.iterdir()), "yes_decoded": yes, "no_decoded": no,
           "ids_match": yes == config["expected_yes"] and no == config["expected_no"]}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    (run_dir / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    assert res["ids_match"], res
    complete_run(run_dir)


if __name__ == "__main__":
    main()
