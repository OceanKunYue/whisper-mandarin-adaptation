#!/usr/bin/env python3
"""构建 A1-E（暴露匹配单阶段）训练清单。

原理：让单阶段模型在「累计样本消费」和「累计目标域暴露」两个量上，
与论文实际选中的渐进式模型对齐。

渐进式模型实际消费（依据 train_meta.json 的 best_checkpoint）：
  Stage 1  best=checkpoint-4000 -> 4000*16 = 64,000 样本
           数据源 h2_train（aishell 60,000 / cv 29,699），按比例摊分
  Stage 2  best=checkpoint-800  ->  800*16 = 12,800 样本
           数据源 35/25/40 混合 -> aishell 4,480 / cv 5,120 / ali 3,200
  合计 76,800 样本，Ali 暴露 3,200 条次

因此 A1-E 清单固定 76,800 条，比例约 61.6% / 34.3% / 4.2%，
全程无放回（76,800 < 可用池），即单遍 1 epoch、零重复采样。

用法：
  python3 scripts/build_a1e_manifest.py --out data/csl_a1/a1e_exposure_matched_4800.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

# 与 paper 实际选中模型对齐的常量（改这里必须同步改论文里的说明）
STAGE1_STEPS = 4000
STAGE2_STEPS = 800
EFF_BATCH = 16
STAGE2_MIX = {"aishell": 0.35, "common_voice_26_zhcn": 0.40, "alimeeting": 0.25}


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h2-train", default="data/h2/h2_train_aishell60k_cv26.jsonl")
    ap.add_argument("--ali-train", default="data/h3/alimeeting_train_15000.jsonl")
    ap.add_argument("--out", default="data/csl_a1/a1e_exposure_matched_4800.jsonl")
    ap.add_argument("--seed", type=int, default=20260911)
    args = ap.parse_args()

    h2 = read(Path(args.h2_train))
    ali = read(Path(args.ali_train))

    pool = {"aishell": [], "common_voice_26_zhcn": []}
    for r in h2:
        pool[r["source"]].append(r)
    pool["alimeeting"] = list(ali)

    n_s1 = STAGE1_STEPS * EFF_BATCH          # 64,000
    n_s2 = STAGE2_STEPS * EFF_BATCH          # 12,800
    total = n_s1 + n_s2                      # 76,800

    # Stage 1 按 h2_train 自身比例摊分（dataloader 打乱后的期望值）
    n_h2_total = len(h2)
    p_aishell = len(pool["aishell"]) / n_h2_total
    s1_aishell = round(n_s1 * p_aishell)
    s1_cv = n_s1 - s1_aishell

    need = {
        "aishell": s1_aishell + round(n_s2 * STAGE2_MIX["aishell"]),
        "common_voice_26_zhcn": s1_cv + round(n_s2 * STAGE2_MIX["common_voice_26_zhcn"]),
        "alimeeting": round(n_s2 * STAGE2_MIX["alimeeting"]),
    }

    rng = random.Random(args.seed)
    rows: list[dict] = []
    for src, k in need.items():
        avail = len(pool[src])
        if k > avail:
            raise SystemExit(f"{src}: 需要 {k} 条，池里只有 {avail} 条；无放回设计不成立")
        rows.extend(rng.sample(pool[src], k))

    rng.shuffle(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    cnt = Counter(r["source"] for r in rows)
    uniq = len({r["wav"] for r in rows})
    print(f"写盘 {out}")
    print(f"  总条数 {len(rows)}  唯一样本 {uniq}  重复 {len(rows) - uniq}")
    for src in ("aishell", "common_voice_26_zhcn", "alimeeting"):
        print(f"  {src:<22} {cnt[src]:>6}  {100 * cnt[src] / len(rows):5.2f}%  "
              f"(池 {len(pool[src])}, 用量 {100 * cnt[src] / len(pool[src]):.1f}%)")
    print(f"  对齐目标：总样本 {total}  Ali 暴露 {need['alimeeting']}  "
          f"Ali 占比 {100 * need['alimeeting'] / total:.2f}%")


if __name__ == "__main__":
    main()
