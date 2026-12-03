# 試跑問題與解法

環境：M4 Mac Mini 16GB、mlx-lm、基底模型 `mlx-community/Qwen3.5-4B-MLX-4bit`。依遇到的順序記錄。

## 1. 回答講到一半就斷

**現象**：`mlx_lm.generate` 的輸出停在句子中間，結尾顯示 `Generation: 100 tokens`。

**原因**：`mlx_lm.generate` 預設最多生成 100 個 token。

**解法**：加 `--max-tokens 512` 以上，或改用 `chat.py`（預設 800）。

## 2. 回答像在自言自語

**現象**：模型輸出「我應該先肯定他，再說明兩者的不同……」這類規劃自己要怎麼回答的內容。

**原因**：Qwen3.5 預設開啟思考模式，推理內容跑進了回答。

**解法**：套用對話模板時設定 `enable_thinking=False`。`chat.py` 已內建。

檢查過模板：關閉思考模式時，推論開頭是 `<think>\n\n</think>\n\n`；訓練資料最後一則 assistant 回覆也會被渲染成同樣的空思考區塊，兩邊一致，不必重新訓練。

## 3. 生成停不下來、一直重複最後一句

**現象**：模型講完一輪後不停，接著替使用者發言，最後陷入重複。

**原因**：模型設定的結束符號和對話模板對不上。

| 項目 | 值 |
| --- | --- |
| `config.json` 的 `eos_token_id` | 248044（`<|endoftext|>`） |
| 對話模板每輪結尾 | `<|im_end|>`（248046） |
| `tokenizer_config.json` 的 `eos_token` | `<|im_end|>` |

mlx-lm 生成時讀 `config.json` 的 `eos_token_id`，所以只認 `<|endoftext|>`。模型輸出 `<|im_end|>` 後程式不會停。這個 4-bit 版是用 mlx-vlm 轉檔的，可能是轉檔時沒帶到正確設定。

**解法**（擇一，建議第一種）：

1. 改本地模型的 `config.json`，把兩個符號都列為結束符號：`"eos_token_id": [248046, 248044]`，`text_config` 裡的同名欄位也要改。改完後 `chat.py`、`mlx_lm.generate`、`mlx_lm.server` 都會正確停止。做法見 README。
2. 程式裡用 `tokenizer.add_eos_token("<|im_end|>")` 補上。`chat.py` 已內建，作為保險。
3. 命令列用 `mlx_lm.generate --extra-eos-token "<|im_end|>"`（參數名稱以安裝版本的 `--help` 為準）。

排查時可以跑 `python check_template.py`，它會列出目前的結束符號清單，並標示模板用的回合結束符號會不會讓生成停止。

`chat.py` 另外加了兩道保險：重複懲罰（預設 1.1），以及偵測到 `<|im_start|>` 等字串時截斷輸出。

## 4. 角色扮演時不會一句一句輪流

**現象**：請模型扮演客戶，它說要一來一往練習，結果自己一路講下去，或一開口就跳出角色講評。

**原因**：主要是資料。第一版 100 筆裡只有 5 筆多輪對話，而且示範回覆在同一輪裡又交代情境、又扮演客戶、又講評，模型照著學。問題 3 的結束符號錯誤也會放大這個現象。

**解法**：

- 問答與陪練分成兩種模式，各用一份 system prompt（`build_dataset.py` 的 `PROMPTS`，`chat.py --mode roleplay`）。
- 陪練資料的每一輪 assistant 只講客戶的一到三句話；只有使用者說「暫停」或「給我回饋」時才跳出角色講評。
- 每段演練 4 到 8 輪，先做 30 到 50 段。

## 5. Qwen3.5 的 LoRA 只掛到少數層

**現象**：v0 設定的 `lora_parameters.keys` 只列了 `self_attn.*` 與 `mlp.*`，訓練效果有限。

**原因**：Qwen3.5 是混合架構，32 層中有 24 層用線性注意力（`linear_attn`），層名跟 `self_attn` 不同。v0 又只掛後 16 層（`num_layers: 16`），注意力部分實際只套到 4 層。

**解法**（`configs/qwen35-4b-v2.yaml`）：

- `num_layers: -1`，32 層全部掛。
- `keys` 補上 `linear_attn.in_proj_qkv`、`linear_attn.in_proj_z`、`linear_attn.out_proj`。
- 換模型時，先印出模型結構確認層名：

```bash
python -c "from mlx_lm import load; m,_=load('models/Qwen3.5-4B-MLX-4bit'); print(m)"
```

另外注意：mlx-lm 每 `grad_accumulation_steps` 個 iter 才更新一次權重。v0 的 200 iters ÷ 8 只有 25 次更新，v2 改成 800 iters（100 次更新）。

## 6. 測試時拿到訓練集裡的題目

**現象**：用「客戶說他已經有團保了」測試，回答很像訓練資料。

**原因**：這題在訓練集裡。答得像只代表模型記住了，不代表學會了。

**解法**：評估一律用測試集（`data/<版本>/test.jsonl`）的題目，同一題分別用掛轉接器與 `--no-adapter` 各問一次對照。

## 7. 讀檔出現 `Resource deadlock avoided`

**現象**：專案放在 iCloud 同步的桌面時，部分檔案讀取失敗。

**原因**：macOS 把不常用的檔案只留在雲端，本機剩佔位檔。

**解法**：在 Finder 對專案資料夾選「保留下載項目」，或把專案移到不同步的位置（例如 `~/dev`）。模型檔有 3GB，放在同步資料夾也會佔用 iCloud 空間。

## 8. 模型放在系統快取

**現象**：基底模型預設下載到 `~/.cache/huggingface/hub/`，和專案分開。

**解法**：用 `huggingface-cli download <repo> --local-dir models/<名稱>` 下載到專案內，程式與設定檔一律讀 `models/` 底下的路徑。快取裡的版本是符號連結指向 blob 檔，要搬移時用 `cp -L` 複製實際檔案。`models/` 已列入 `.gitignore`。
