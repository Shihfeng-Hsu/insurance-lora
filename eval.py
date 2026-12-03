"""比較「基底模型＋同一份 system prompt」與「掛上 LoRA 轉接器」的回答。

對測試集與探測題，各跑一次不掛轉接器、一次掛轉接器，輸出：
- report.md   逐題並列兩個版本的回答與參考答案，加上自動指標摘要
- blind.md    隨機標成 A／B 的盲測表，給講師評分用（不顯示哪個是轉接器）
- blind_key.json  盲測的答案對照
- results.jsonl   每題的原始輸出與指標

用法：
    python eval.py                                        # 預設：data/v1/test.jsonl＋eval_sets/probes.jsonl
    python eval.py --adapter runs/v2_qwen35-4b/adapters
    python eval.py --test data/v1/test.jsonl --probes ""  # 只跑測試集
    python eval.py --limit 5                              # 先跑 5 題確認流程

自動指標只能抓明顯問題（停不下來、簡體字、套話、陪練時一次講太多），
口吻像不像講師，要靠 blind.md 的人工評分。
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_logits_processors, make_sampler

from build_dataset import PROMPTS, detect_mode
from chat import DEFAULT_ADAPTER, DEFAULT_MODEL, STOP_STRINGS, TURN_END_TOKENS

ROOT = Path(__file__).resolve().parent

# 訓練資料裡反覆出現、容易被模型當成固定結尾的套話
BOILERPLATE = ["以公司正式", "以條款為準", "依公司規定", "以各商品條款為準", "請以公司"]
# 陪練模式下，夥伴沒要求時不該出現的講評用語
COACHING_WORDS = ["回饋", "建議你", "做得好", "需要改", "講評", "下次可以"]


# ---------- 資料 ----------

def load_cases(test_path: str, probes_path: str, limit: int) -> list[dict]:
    """每題保留到最後一則 user 為止；測試集的最後一則 assistant 當參考答案。"""
    cases = []
    if test_path:
        for i, line in enumerate(Path(test_path).read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            msgs = json.loads(line)["messages"]
            if msgs[0]["role"] == "system":
                system, msgs = msgs[0]["content"], msgs[1:]
            else:
                system = PROMPTS[detect_mode({"messages": msgs})]
            mode = next((k for k, v in PROMPTS.items() if v == system), "qa")
            ref = msgs[-1]["content"] if msgs[-1]["role"] == "assistant" else ""
            if msgs[-1]["role"] == "assistant":
                msgs = msgs[:-1]
            cases.append({"id": f"test-{i:03d}", "source": "test", "mode": mode,
                          "system": system, "messages": msgs, "reference": ref})
    if probes_path:
        for line in Path(probes_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            p = json.loads(line)
            mode = p.get("mode", "qa")
            cases.append({"id": p["id"], "source": "probe", "mode": mode,
                          "system": PROMPTS[mode], "messages": p["messages"],
                          "reference": "", "expect": p.get("expect", "")})
    return cases[:limit] if limit else cases


# ---------- 生成 ----------

def setup(model_path: str, adapter: str | None):
    model, tokenizer = load(model_path, adapter_path=adapter)
    for t in TURN_END_TOKENS:
        if len(tokenizer.encode(t, add_special_tokens=False)) == 1:
            tokenizer.add_eos_token(t)
    return model, tokenizer


def generate_reply(model, tokenizer, case: dict, max_tokens: int, sampler, processors) -> dict:
    history = [{"role": "system", "content": case["system"]}] + case["messages"]
    prompt = tokenizer.apply_chat_template(
        history, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    reply, n_tokens, finish = "", 0, "max_tokens"
    start = time.time()
    for chunk in stream_generate(model, tokenizer, prompt, max_tokens=max_tokens,
                                 sampler=sampler, logits_processors=processors):
        reply += chunk.text
        n_tokens += 1
        cut = min((reply.find(s) for s in STOP_STRINGS if s in reply), default=-1)
        if cut != -1:
            reply, finish = reply[:cut], "stop_string"
            break
        if getattr(chunk, "finish_reason", None) == "stop":
            finish = "eos"
    if finish == "max_tokens" and n_tokens < max_tokens:
        finish = "eos"
    return {"text": reply.strip(), "tokens": n_tokens, "finish": finish,
            "seconds": round(time.time() - start, 1)}


# ---------- 指標 ----------

def make_converter():
    try:
        from opencc import OpenCC
        return OpenCC("s2twp")
    except ImportError:
        return None


def metrics(text: str, mode: str, converter) -> dict:
    sentences = [s for s in re.split(r"[。！？!?\n]+", text) if s.strip()]
    m = {
        "chars": len(text),
        "sentences": len(sentences),
        "boilerplate": sum(text.count(b) for b in BOILERPLATE),
        "distinct2": distinct_n(text, 2),
    }
    if converter is not None:
        converted = converter.convert(text)
        m["non_tw_chars"] = sum(1 for a, b in zip(text, converted) if a != b)
    if mode == "roleplay":
        m["coaching_words"] = sum(text.count(w) for w in COACHING_WORDS)
    return m


def distinct_n(text: str, n: int) -> float:
    """不重複的 n 字片段比例；越低代表越常重複同一句話。"""
    chars = [c for c in text if not c.isspace()]
    grams = [tuple(chars[i:i + n]) for i in range(len(chars) - n + 1)]
    return round(len(set(grams)) / len(grams), 3) if grams else 1.0


def summarize(rows: list[dict], key: str) -> dict:
    out = {}
    replies = [r[key] for r in rows]
    n = len(replies)
    out["題數"] = n
    out["跑到長度上限（沒停）"] = sum(1 for r in replies if r["finish"] == "max_tokens")
    out["平均字數"] = round(sum(r["metrics"]["chars"] for r in replies) / n)
    out["套話次數合計"] = sum(r["metrics"]["boilerplate"] for r in replies)
    out["平均 distinct-2"] = round(sum(r["metrics"]["distinct2"] for r in replies) / n, 3)
    if all("non_tw_chars" in r["metrics"] for r in replies):
        out["非台灣用字合計（OpenCC s2twp）"] = sum(r["metrics"]["non_tw_chars"] for r in replies)
    rp = [r for r in rows if r["mode"] == "roleplay"]
    if rp:
        out["陪練：平均句數"] = round(sum(r[key]["metrics"]["sentences"] for r in rp) / len(rp), 1)
        out["陪練：未經要求就講評的題數"] = sum(
            1 for r in rp if r[key]["metrics"].get("coaching_words", 0) > 0
            and not any(k in r["messages"][-1]["content"] for k in ("暫停", "回饋"))
        )
    return out


# ---------- 輸出 ----------

def fmt_dialog(messages: list[dict]) -> str:
    who = {"user": "夥伴", "assistant": "模型"}
    return "\n".join(f"> **{who[m['role']]}**：{m['content']}" for m in messages)


def write_reports(rows: list[dict], out: Path, meta: dict, seed: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    base_sum, lora_sum = summarize(rows, "base"), summarize(rows, "lora")
    lines = [f"# 評估報告：{meta['adapter']}", "",
             f"- 基底模型：`{meta['model']}`",
             f"- 解碼：temp {meta['temp']}，max_tokens {meta['max_tokens']}，repetition_penalty {meta['rep']}",
             f"- 時間：{meta['time']}", "",
             "## 自動指標", "",
             "| 指標 | 基底＋prompt | 掛轉接器 |", "| --- | --- | --- |"]
    for k in base_sum:
        lines.append(f"| {k} | {base_sum[k]} | {lora_sum.get(k, '')} |")
    lines += ["", "自動指標只抓明顯問題。口吻與內容品質請用 blind.md 做人工評分。", "",
              "## 逐題對照", ""]
    for r in rows:
        lines += [f"### {r['id']}（{r['mode']}）", "", fmt_dialog(r["messages"]), ""]
        if r.get("expect"):
            lines += [f"**預期行為**：{r['expect']}", ""]
        if r["reference"]:
            lines += ["**參考答案**", "", r["reference"], ""]
        lines += ["**基底＋prompt**", "", r["base"]["text"] or "（空白）", "",
                  "**掛轉接器**", "", r["lora"]["text"] or "（空白）", "", "---", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")

    # 盲測：每題隨機決定 A／B 誰是轉接器
    rng = random.Random(seed)
    key, blind = {}, ["# 盲測評分表", "",
                      "每題兩個回答，請依下列標準給 A、B 各打 1–5 分，並勾選比較好的一個。",
                      "", "- 口吻：像不像我們的講師在說話",
                      "- 正確：有沒有說錯或編造條款、數字",
                      "- 可用：業務夥伴能不能照著做", ""]
    for r in rows:
        lora_is_a = rng.random() < 0.5
        a, b = (r["lora"], r["base"]) if lora_is_a else (r["base"], r["lora"])
        key[r["id"]] = "A" if lora_is_a else "B"
        blind += [f"## {r['id']}", "", fmt_dialog(r["messages"]), ""]
        if r.get("expect"):
            blind += [f"預期行為：{r['expect']}", ""]
        blind += ["**A**", "", a["text"] or "（空白）", "", "**B**", "", b["text"] or "（空白）", "",
                  "| | 口吻 | 正確 | 可用 |", "| --- | --- | --- | --- |",
                  "| A | | | |", "| B | | | |", "",
                  "較好的是：□ A　□ B　□ 差不多", "", "---", ""]
    (out / "blind.md").write_text("\n".join(blind), encoding="utf-8")
    (out / "blind_key.json").write_text(
        json.dumps({"lora_is": key}, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------- 主程式 ----------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER)
    ap.add_argument("--test", default=str(ROOT / "data" / "v1" / "test.jsonl"))
    ap.add_argument("--probes", default=str(ROOT / "eval_sets" / "probes.jsonl"))
    ap.add_argument("--out", default="", help="預設存到 <adapter 上一層>/eval/<時間>")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--temp", type=float, default=0.0, help="預設 0（貪婪解碼），結果可重現")
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    test = args.test if args.test and Path(args.test).exists() else ""
    probes = args.probes if args.probes and Path(args.probes).exists() else ""
    if args.test and not test:
        print(f"找不到測試集 {args.test}，略過（先跑 build_dataset.py）")
    cases = load_cases(test, probes, args.limit)
    if not cases:
        raise SystemExit("沒有可跑的題目")
    print(f"共 {len(cases)} 題（測試集 {sum(c['source'] == 'test' for c in cases)}，"
          f"探測題 {sum(c['source'] == 'probe' for c in cases)}）")

    sampler = make_sampler(temp=args.temp)
    processors = make_logits_processors(repetition_penalty=args.repetition_penalty)
    converter = make_converter()
    if converter is None:
        print("未安裝 opencc（pip install opencc-python-reimplemented），略過繁簡用字檢查")

    rows = [dict(c) for c in cases]
    # 一次只載入一個模型，16GB 機器比較穩
    for key, adapter in (("base", None), ("lora", args.adapter)):
        print(f"\n== {key}：{adapter or '不掛轉接器'} ==")
        model, tokenizer = setup(args.model, adapter)
        for i, r in enumerate(rows, 1):
            res = generate_reply(model, tokenizer, r, args.max_tokens, sampler, processors)
            res["metrics"] = metrics(res["text"], r["mode"], converter)
            r[key] = res
            print(f"[{i}/{len(rows)}] {r['id']} {res['tokens']} tokens {res['seconds']}s {res['finish']}")
        del model, tokenizer

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.out) if args.out else Path(args.adapter).parent / "eval" / stamp
    meta = {"model": args.model, "adapter": args.adapter, "temp": args.temp,
            "max_tokens": args.max_tokens, "rep": args.repetition_penalty, "time": stamp}
    write_reports(rows, out, meta, args.seed)
    print(f"\n完成：{out}/report.md、blind.md")


if __name__ == "__main__":
    main()
