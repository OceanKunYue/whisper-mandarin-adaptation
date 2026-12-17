#!/usr/bin/env python3
"""构建 A3 的行为评测清单：从 alimeeting_dev 中剔除 CKA 分析用过的 128 条。

背景：论文图 3 的 CKA 会议条件取 128 条样本，其 id 全部落在 alimeeting_dev 内
（与训练集交集为 0，因此不是训练泄漏）。但为了让「行为评测」与「表示分析」
使用互不重叠的样本，A3 主结果用 4,077 - 128 = 3,949 条，全部 4,077 条进补充材料。

用法：
  python3 scripts/build_a3_eval_manifest.py \
      --cka results/h2a_h3a_activation_cka.json \
      --out data/csl_a1/alimeeting_dev_excl_cka128.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def cka_meeting_ids(path: Path) -> set[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    conds = data.get("conditions") or {}
    ids: set[str] = set()
    for name, payload in conds.items():
        if "meeting" not in name.lower():
            continue
        for raw in payload.get("ids") or []:
            ids.add(str(raw).replace("alimeeting:", "").strip())
    return ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cka", default="results/h2a_h3a_activation_cka.json")
    ap.add_argument("--full", default="data/h3/alimeeting_dev.jsonl")
    ap.add_argument("--train", default="data/h3/alimeeting_train_15000.jsonl")
    ap.add_argument("--out", default="data/csl_a1/alimeeting_dev_excl_cka128.jsonl")
    args = ap.parse_args()

    rows = read(Path(args.full))
    excl = cka_meeting_ids(Path(args.cka))
    train_ids = {r["id"] for r in read(Path(args.train))}

    kept = [r for r in rows if r["id"] not in excl]
    hit = len(rows) - len(kept)
    leak = sum(1 for r in kept if r["id"] in train_ids)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"原清单 {len(rows)} 条，CKA 排除 {len(excl)} 条，命中 {hit} 条，剩余 {len(kept)} 条")
    print(f"写盘 {out}")
    print(f"与训练集重叠 {leak} 条（必须为 0）")
    if hit != len(excl):
        print(f"[警告] CKA 里有 {len(excl) - hit} 条 id 不在 alimeeting_dev 中，需人工核对")


if __name__ == "__main__":
    main()
