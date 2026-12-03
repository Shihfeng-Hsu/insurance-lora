"""掛上 LoRA 轉接器，在終端機跟模型多輪對話。

用法：
    python chat.py                                   # 掛轉接器
    python chat.py --no-adapter                      # 只用基底模型，方便對照
    python chat.py --adapter runs/<另一次實驗>/adapters
    python chat.py --extra-eos "<|im_end|>"          # 另外指定要停下來的符號
    python chat.py --mode roleplay                   # 陪練模式（模型扮演客戶）

對話中輸入：
    /reset  清空對話紀錄
    /exit   離開
"""
import argparse
from pathlib import Path

from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_logits_processors, make_sampler

from build_dataset import PROMPTS  # 與訓練資料用同一份 system prompt

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = str(ROOT / "models" / "Qwen3.5-4B-MLX-4bit")
DEFAULT_ADAPTER = str(ROOT / "runs" / "v2_qwen35-4b" / "adapters")

# 各家對話模板的「一輪結束」符號。模型轉檔時若沒把它列為 eos，生成就停不下來。
TURN_END_TOKENS = ["<|im_end|>", "<|endoftext|>", "<end_of_turn>"]
# 保險：模型若開始替使用者發言，看到這些字串就截斷。
STOP_STRINGS = ["<|im_start|>", "<start_of_turn>", "\nuser\n", "\n你：", "\n業務夥伴："]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER)
    ap.add_argument("--no-adapter", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--extra-eos", action="append", default=[])
    ap.add_argument("--mode", choices=list(PROMPTS), default="qa")
    args = ap.parse_args()

    adapter = None if args.no_adapter else args.adapter
    model, tokenizer = load(args.model, adapter_path=adapter)

    # 把對話模板的回合結束符號補進 eos 清單
    for t in TURN_END_TOKENS + args.extra_eos:
        ids = tokenizer.encode(t, add_special_tokens=False)
        if len(ids) == 1:
            tokenizer.add_eos_token(t)
    sampler = make_sampler(temp=args.temp, top_p=args.top_p)
    processors = make_logits_processors(repetition_penalty=args.repetition_penalty)

    print(f"模型：{args.model}｜轉接器：{adapter or '未掛'}｜模式：{args.mode}")
    print(f"停止符號 id：{sorted(tokenizer.eos_token_ids)}")
    print("輸入 /reset 清空紀錄，/exit 離開。\n")

    history = [{"role": "system", "content": PROMPTS[args.mode]}]
    while True:
        try:
            user = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user:
            continue
        if user == "/exit":
            break
        if user == "/reset":
            history = history[:1]
            print("（已清空對話紀錄）\n")
            continue

        history.append({"role": "user", "content": user})
        prompt = tokenizer.apply_chat_template(
            history,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,  # Qwen 系列關閉思考模式；其他模型會忽略
        )

        print("講師：", end="", flush=True)
        reply, printed = "", 0
        for chunk in stream_generate(
            model,
            tokenizer,
            prompt,
            max_tokens=args.max_tokens,
            sampler=sampler,
            logits_processors=processors,
        ):
            reply += chunk.text
            cut = min((reply.find(s) for s in STOP_STRINGS if s in reply), default=-1)
            if cut != -1:
                print(reply[printed:cut], end="", flush=True)
                reply = reply[:cut]
                break
            # 保留尾端幾個字暫不印，避免停止字串印出一半
            safe = len(reply) - max(len(s) for s in STOP_STRINGS)
            if safe > printed:
                print(reply[printed:safe], end="", flush=True)
                printed = safe
        else:
            print(reply[printed:], end="", flush=True)
        print("\n")
        history.append({"role": "assistant", "content": reply.strip()})


if __name__ == "__main__":
    main()
