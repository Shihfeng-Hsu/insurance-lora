"""把 raw/conversations.jsonl 轉成 mlx-lm 可用的 chat JSONL，並切成 train/valid/test。

每筆依模式套用不同的 system prompt：
- qa（問答）：講師回答業務夥伴的問題
- roleplay（陪練）：模型扮演客戶，夥伴要求時才跳出來講評
模式優先讀 raw 資料的 "mode" 欄位；沒有這個欄位時，第一則 assistant 回覆含「我扮演」就判為陪練。

用法：
    python build_dataset.py --raw raw/conversations.jsonl --out data/v1 --seed 42
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

SYSTEM_PROMPT = (
    "你是壽險公司的業務訓練講師，用台灣繁體中文回答業務夥伴的問題。"
    "口吻親切、直接，先講重點，再給可以照做的步驟。"
    "涉及商品條款、費率、核保、稅務或法規的具體內容時，"
    "請夥伴以公司正式文件與系統為準，不自行提供數字。"
)

ROLEPLAY_PROMPT = (
    "你是壽險公司的業務訓練講師，正在陪業務夥伴做角色扮演練習，全程使用台灣繁體中文。"
    "先說明你扮演的客戶設定，接著一直以客戶身分回應，照真實客戶的反應說話，"
    "不要主動教學，也不要替夥伴想台詞。"
    "夥伴說「暫停」「給我回饋」或練習告一段落時，才跳出角色，"
    "以講師身分指出做得好的地方和一個最需要改的地方。"
)

PROMPTS = {"qa": SYSTEM_PROMPT, "roleplay": ROLEPLAY_PROMPT}


def detect_mode(rec: dict) -> str:
    if rec.get("mode") in PROMPTS:
        return rec["mode"]
    first_reply = next((m["content"] for m in rec["messages"] if m["role"] == "assistant"), "")
    return "roleplay" if "我扮演" in first_reply else "qa"


def validate(rec: dict) -> list[str]:
    errors = []
    msgs = rec.get("messages", [])
    if not msgs:
        errors.append("沒有 messages")
    for i, m in enumerate(msgs):
        expected = "user" if i % 2 == 0 else "assistant"
        if m.get("role") != expected:
            errors.append(f"第 {i} 則角色應為 {expected}，實際為 {m.get('role')}")
        if not m.get("content", "").strip():
            errors.append(f"第 {i} 則內容為空")
    if msgs and msgs[-1].get("role") != "assistant":
        errors.append("最後一則必須是 assistant")
    return errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="raw/conversations.jsonl")
    ap.add_argument("--out", default="data/v1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", default="8:1:1")
    args = ap.parse_args()

    records = []
    for lineno, line in enumerate(Path(args.raw).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        errs = validate(rec)
        if errs:
            raise SystemExit(f"第 {lineno} 行（{rec.get('id')}）格式錯誤：{'；'.join(errs)}")
        records.append(rec)

    ids = [r["id"] for r in records]
    dup = [k for k, v in Counter(ids).items() if v > 1]
    if dup:
        raise SystemExit(f"重複的 id：{dup}")

    rng = random.Random(args.seed)
    rng.shuffle(records)
    a, b, c = (int(x) for x in args.split.split(":"))
    n = len(records)
    n_train = n * a // (a + b + c)
    n_valid = n * b // (a + b + c)
    splits = {
        "train": records[:n_train],
        "valid": records[n_train:n_train + n_valid],
        "test": records[n_train + n_valid:],
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, recs in splits.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in recs:
                msgs = [{"role": "system", "content": PROMPTS[detect_mode(r)]}] + r["messages"]
                f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
        topics = Counter(r["topic"] for r in recs)
        modes = Counter(detect_mode(r) for r in recs)
        print(f"{name}: {len(recs)} 筆，模式 {dict(modes)}，主題分布 {dict(topics)}")

    lengths = [sum(len(m["content"]) for m in r["messages"]) for r in records]
    multi = sum(1 for r in records if len(r["messages"]) > 2)
    print(f"共 {n} 筆，多輪對話 {multi} 筆，每筆字數 最短 {min(lengths)}、平均 {sum(lengths)//n}、最長 {max(lengths)}")


if __name__ == "__main__":
    main()
