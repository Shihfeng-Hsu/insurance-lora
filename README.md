# insurance-lora

在 16GB Apple Silicon Mac 上，用 [mlx-lm](https://github.com/ml-explore/mlx-lm) 對小型語言模型做 LoRA 微調，讓模型學會壽險業務訓練講師的口吻：回答業務夥伴的問題，也能陪練角色扮演。

這個 repo 只放程式、設定檔與規劃文件。基底模型、訓練好的轉接器與語料都不在裡面，要自行準備。

## 目前狀態

- 基底模型：Qwen3.5-4B（4-bit MLX 版），放在本機 `models/`
- 兩種模式：`qa`（講師回答問題）與 `roleplay`（模型扮演客戶，夥伴說「暫停」才講評），各用一份 system prompt
- 已完成端到端試跑（`configs/qwen35-4b-smoke.yaml`），v2 設定見 `configs/qwen35-4b-v2.yaml`
- 生成停不下來的問題已找到原因並修正，見 [docs/troubleshooting.md](docs/troubleshooting.md)

## 檔案

| 檔案 | 說明 |
| --- | --- |
| `build_dataset.py` | 讀 `raw/conversations.jsonl`，依模式補上 system prompt，檢查格式後切成 train/valid/test |
| `chat.py` | 掛上轉接器在終端機多輪對話，可切換 `--mode qa` / `--mode roleplay`，或用 `--no-adapter` 對照基底模型 |
| `check_template.py` | 檢查結束符號與對話模板，排查生成停不下來的問題 |
| `configs/` | mlx-lm 訓練設定 |
| `docs/research.md` | 框架研究：工具選型、模型選擇、語料、超參數、評估、CLI 設計、路線圖 |
| `docs/troubleshooting.md` | 試跑時遇到的問題與解法 |

## 需要自行準備的目錄

```text
insurance-lora/
├── models/Qwen3.5-4B-MLX-4bit/   # 基底模型（見下方下載方式）
├── raw/conversations.jsonl       # 原始對話語料
├── data/                         # build_dataset.py 產生
└── runs/                         # 訓練產生的轉接器
```

這四個目錄都在 `.gitignore` 裡。

## 使用方式

```bash
pip install -U "mlx-lm[train]"

# 1. 下載基底模型到專案內（不放系統快取）
huggingface-cli download mlx-community/Qwen3.5-4B-MLX-4bit \
  --local-dir models/Qwen3.5-4B-MLX-4bit

# 2. 修正模型設定的結束符號（原因見 docs/troubleshooting.md）
python - <<'EOF'
import json, shutil
p = "models/Qwen3.5-4B-MLX-4bit/config.json"
shutil.copy(p, p + ".orig")
c = json.load(open(p))
ids = [248046, 248044]  # <|im_end|>, <|endoftext|>
c["eos_token_id"] = ids
c.setdefault("text_config", {})["eos_token_id"] = ids
json.dump(c, open(p, "w"), ensure_ascii=False, indent=2)
EOF

# 3. 建資料、訓練、對話
python build_dataset.py
mlx_lm.lora --config configs/qwen35-4b-v2.yaml
python chat.py                    # 問答模式
python chat.py --mode roleplay    # 陪練模式
```

## 語料格式

`raw/conversations.jsonl` 每行一段對話，不含 system prompt：

```json
{"id": "s001", "topic": "異議處理", "mode": "qa", "messages": [{"role": "user", "content": "（業務夥伴的提問）"}, {"role": "assistant", "content": "（講師的回答）"}]}
```

- `mode` 可省略。省略時，第一則 assistant 回覆含「我扮演」就判為陪練，否則為問答。
- `messages` 必須 user、assistant 交替，最後一則是 assistant。
- 語料進來之前要先去識別化：客戶姓名、身分證字號、保單號碼、病歷等都要遮掉。
- 回答裡不要放具體的費率、保額或條款數字，這類內容交給 RAG 從正式文件檢索。

## 硬體

開發與測試環境是 M4 Mac Mini（16GB 統一記憶體）。4B 模型 4-bit 推論峰值記憶體約 2.6GB；訓練在 16GB 內可以跑，記憶體不足時的調整順序見 `docs/research.md`。
