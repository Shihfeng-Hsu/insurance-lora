"""檢查結束符號與對話模板：找出模型為什麼停不下來。

用法：
    python check_template.py
    python check_template.py --model mlx-community/Qwen3-4B-4bit
"""
import argparse
from pathlib import Path
import json

from mlx_lm import load

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = str(ROOT / "models" / "Qwen3.5-4B-MLX-4bit")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data", default=str(ROOT / "data" / "v0" / "train.jsonl"))
    args = ap.parse_args()

    _, tok = load(args.model)

    print("=== 1. 結束符號 ===")
    print("eos_token        :", repr(tok.eos_token))
    print("eos_token_ids    :", sorted(tok.eos_token_ids))
    for t in ["<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<eos>"]:
        ids = tok.encode(t, add_special_tokens=False)
        if len(ids) == 1:
            mark = "✓ 會停" if ids[0] in tok.eos_token_ids else "✗ 不會停"
            print(f"{t:<16} id={ids[0]:<8} {mark}")
    print("→ 對話模板每輪結尾用的符號若標「不會停」，就是停不下來的原因。\n")

    print("=== 2. 訓練時模型看到的文字（多輪對話的結尾）===")
    sample = None
    with open(args.data, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if len(rec["messages"]) > 3:
                sample = rec
                break
        else:
            f.seek(0)
            sample = json.loads(f.readline())
    train_text = tok.apply_chat_template(sample["messages"], tokenize=False)
    print(train_text[-600:])
    print()

    print("=== 3. 推論時送給模型的開頭（enable_thinking=False）===")
    infer_msgs = sample["messages"][:2]  # system + 第一則 user
    infer_text = tok.apply_chat_template(
        infer_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    print(infer_text[-300:])
    print("\n→ 比對 2 和 3：assistant 回答前的格式（例如有沒有 <think></think>）要一致。")


if __name__ == "__main__":
    main()
