# LoRA 自建微調框架研究：壽險業務訓練口吻 LLM

2026-11-25 整理

## 結論與建議架構

在 16GB M4 Mac Mini 上，建議用 Apple 的 MLX（mlx-lm）做 QLoRA，基底模型鎖定 3B–4B、4-bit 量化版本。LoRA 負責學「業務訓練的口吻與回答結構」，商品條款、核保規則這類事實知識交給 RAG 從教材檢索，不要指望 LoRA 把知識背進去。

這個分工有研究依據。LIMA 研究提出「表層對齊假說」：模型的知識幾乎都在預訓練階段學到，微調主要是教它用哪種格式與風格回應，1,000 筆風格一致的高品質範例就有明顯效果（[LIMA](https://arxiv.org/abs/2305.11206)）。另一篇比較知識注入的研究發現，RAG 在既有知識與全新知識上都穩定勝過微調，模型很難靠微調學會新事實（[Ovadia et al.](https://arxiv.org/html/2312.05934v3)）。用 LoRA 灌入愈多新知識，模型原本的世界知識退化得愈明顯（[How Much Knowledge Can You Pack into a LoRA Adapter](https://arxiv.org/html/2502.14502v2)）。

| 層 | 負責內容 | 做法 |
| --- | --- | --- |
| LoRA 轉接器 | 講師口吻、提問方式、回答結構、常用術語與台灣用語 | 用整理過的對話範例做 SFT |
| RAG 知識庫 | 商品條款、保障內容、核保規則、法規、數字 | 教材切段建索引，回答時檢索帶入 |
| System prompt | 角色設定、禁止事項、引用規則 | 固定模板，訓練與推論共用 |

選小模型在這台機器上是合理取捨。MLX 依 Apple Silicon 的統一記憶體設計，CPU 與 GPU 共用同一塊記憶體，這是 16GB Mac 能在本機微調的原因（[KDnuggets](https://www.kdnuggets.com/?p=205669)）。本機訓練另有一個好處：內訓教材與演練逐字稿不必上傳到雲端 GPU，資料外流風險較低。

開工前要先確認兩件公司內規：第一，公司對中國來源的模型（例如 Qwen 系列）是否有使用限制；第二，教材用於模型訓練是否需要資安或法遵單位核准。

## 底層工具選型

建議以 mlx-lm 當訓練引擎，自建框架只做「資料處理、設定管理、評估、實驗紀錄」這層包裝。社群最常比較的四套工具（Unsloth、Axolotl、TRL、LLaMA-Factory）都建在 PyTorch 與 Hugging Face 生態系上（[MarkTechPost](https://www.marktechpost.com/2026/07/22/unsloth-vs-axolotl-vs-trl-vs-llama-factory-a-fine-tuning-framework-comparison-on-speed-vram-and-multi-gpu/)），效能優化以 NVIDIA GPU 為主，在 Mac 上不是第一選擇。

| 工具 | 適用環境 | 特點 | 在本案的角色 |
| --- | --- | --- | --- |
| [mlx-lm](https://deepwiki.com/ml-explore/mlx-lm/4.1-lora-fine-tuning) | Apple Silicon | 官方套件；`mlx_lm.lora` 支援 LoRA、DoRA、QLoRA、全參數微調；`mlx_lm.fuse` 可把轉接器合併回基底模型 | 主要訓練引擎 |
| [mlx-lm-lora](https://pypi.org/project/mlx-lm-lora/) | Apple Silicon | 在 mlx-lm 之上加入 DPO、ORPO、GRPO 與量化感知訓練 | 第二階段做偏好對齊時使用 |
| [mlx-tune](https://pypi.org/project/mlx-tune/0.4.23/) | Apple Silicon | 以 MLX 實作 Unsloth 相容 API | 想讓程式碼日後好移植到 Unsloth 時可考慮 |
| Unsloth | NVIDIA GPU | 單 GPU 效率最好 | 日後租雲端 GPU 訓練較大模型時的後端 |
| Axolotl | NVIDIA GPU | YAML 設定驅動、可重現，適合正式產線 | 參考其設定檔設計 |
| TRL | NVIDIA GPU | Hugging Face 的 SFT、DPO、GRPO 訓練器，其他工具多半呼叫它 | 參考其最佳實踐文件 |
| LLaMA-Factory | NVIDIA GPU | 網頁介面、支援模型最多 | 不適合本案的命令列導向 |

mlx-lm 本身已經是命令列工具，可用 YAML 設定檔，命令列參數會覆蓋設定檔的值。自建框架的價值不在重寫訓練迴圈，而在把教材轉成訓練資料、保存每次實驗的設定與結果，並保留後端可換：今天接 MLX，之後要在雲端 GPU 訓練 8B 以上模型時，只要新增一個 Unsloth 或 TRL 後端。

## 基底模型選擇

首選 Qwen3.5-4B，備選 Gemma 4 E4B，兩者都是 Apache 2.0 授權，4-bit 量化後約 2–3GB，在 16GB 機器上訓練還有餘裕。專為繁中調校的 Gemma-3-TAIDE-12B 在地化表現最好，但 12B 對 16GB 訓練太緊，建議只當推論對照組。建議前兩個候選各跑一次小規模訓練，用評估結果決定，不要只看排行榜。

| 模型 | 參數量 | 授權 | MLX 可用性 | 繁中與在地化 | 在本案的角色 |
| --- | --- | --- | --- | --- | --- |
| [Qwen3.5-4B](https://rits.shanghai.nyu.edu/ai/qwen-3-5-small-models-9b-parameters-that-beat-120b/) | 4B | Apache 2.0 | 已有 mlx-community 4-bit 版，社群已發布多個 MLX LoRA 轉接器 | 中文強，但訓練資料偏簡中，需管控大陸用語 | 首選 |
| [Gemma 4 E4B](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/?hl=de) | 有效 4B | Apache 2.0 | 已有 MLX LoRA 範例 | 原生訓練 140 多種語言 | 備選；若公司限制中國模型則升為首選 |
| Qwen3-4B | 4B | Apache 2.0 | 支援成熟 | 中文強 | Qwen3.5 遇到相容問題時的退路 |
| [Gemma-3-TAIDE-12b-Chat-2602](https://kelaenderkoe.pages.dev/Function-https-taide.tw/en) | 12B | Gemma 授權 | 4-bit 可推論，訓練記憶體吃緊 | 國科會 TAIDE 計畫，針對台灣文化與專業用語調校 | 推論對照組 |
| [Llama-Breeze2-3B-Instruct](https://huggingface.co/MediaTek-Research/Llama-Breeze2-3B-Instruct) | 3B | Llama 3.2 社群授權 | 屬多模態自訂架構（internvl_chat），mlx-lm 是否支援需實測 | 聯發科在 900GB 繁中語料上續訓 | 暫不建議 |

- 數發部 AIEC 2025 年 10 月的評測中，Gemma-3-TAIDE-12b 在 13B 以下小模型名列前茅，且優於其基底 Gemma-3-12b-it（[INSIDE](https://www.inside.com.tw/article/39739-aiec-releases-language-model-evaluation-gemini-shows-strong-performance-on-taiwanese-values)）。它適合拿來比較「4B + LoRA」是否已經足夠。
- mlx-community 的 Qwen3.5-4B 4-bit 版是用 mlx-vlm 轉檔、含視覺模組；純文字 LoRA 可改用拿掉視覺模組的版本，下載量從 2.9GB 降到 2.2GB（[模型卡](https://huggingface.co/droyster/Qwen3.5-4B-Text-MLX-4bit)）。mlx-lm 早期版本曾不認得 Qwen3.5 架構（[issue #1136](https://github.com/ml-explore/mlx-lm/issues/1136)），請用最新版。
- Qwen 系列預設開啟思考模式，可用 `enable_thinking=False` 關閉（[Unsloth 文件](https://docs.unsloth.ai/basics/qwen3-how-to-run-and-finetune)）。業務訓練對話不需要推理鏈，訓練與推論都應固定用非思考模式。
- 請用 instruct 版作為基底。資料量只有幾千筆時，從 base 版開始會連「如何對話」都要重學。

## 語料準備

資料品質決定成敗，第一版目標是 500–1,000 筆由講師審過的對話範例。LIMA 的消融實驗顯示，只增加資料量、不增加提問多樣性，效益急速遞減；提高資料品質則有大幅收益（[LIMA](https://ar5iv.labs.arxiv.org/html/2305.11206)）。重點是「問法各式各樣、答法口吻一致」。

### 口吻資料與知識資料分開處理

| 資料類型 | 來源例 | 去處 | 處理方式 |
| --- | --- | --- | --- |
| 口吻資料 | 講師逐字稿、話術稿、演練回饋、主管陪訓紀錄 | LoRA 訓練集 | 改寫成「業務員提問 → 講師回答」的多輪對話 |
| 知識資料 | 商品班講義、條款、核保手冊、法規 | RAG 索引 | 按章節切段，保留出處與版本日期 |
| 混合型 | 講師解說某商品的演練稿 | 兩邊都放 | 訓練時讓範例回答引用檢索到的段落，教模型「依資料回答」 |

如果仍想讓模型內化少數核心觀念，同一個事實要用多種問法與說法重複出現。讓模型在訓練中接觸同一事實的多種變體，可以緩解「學不會新事實」的問題（[Ovadia et al.](https://arxiv.org/html/2312.05934v3)）。

### 格式

mlx-lm 讀取資料夾中的 `train.jsonl` 與 `valid.jsonl`。建議統一用 chat 格式，每行一段對話，system prompt 與推論時完全相同。訓練時開啟 `mask_prompt`，只對 assistant 回答計算損失：模型要學的是講師怎麼答，不是業務員怎麼問。

### 合成資料與人工審核

逐字稿數量通常不夠，可以用公司核准的大型模型依「口吻規格書」生成候選對話，再由講師審核修改。口吻規格書應寫明：常用句型、禁用語、提問順序、回答長度，並附 20–30 筆真實範例。合成資料不得自行編造商品數字或條款，涉及事實的內容一律從教材段落帶入。

### 去識別化與切分

- 客戶姓名、身分證字號、保單號碼、病歷細節在進入訓練集前都要遮掉，建議做成框架的前處理步驟。
- 以 80/10/10 切成訓練、驗證、測試集，測試集全程不參與訓練與調參。
- 另混入少量通用繁中對話資料，降低通用能力退化。比例沒有定論，可從 10–20% 試起，用評估結果調整。
- 單筆對話控制在 2,048 token 內；16GB 機器上序列長度是記憶體用量的主要變數。
- 訓練前用 OpenCC 做繁簡與用語檢查，避免資料本身混入大陸用語。

## 超參數與訓練設定

最重要的兩件事是：LoRA 要掛在所有線性層（包含 MLP），學習率要用短跑掃一輪再定。Thinking Machines 的「LoRA Without Regret」實驗發現，即使資料量小，LoRA 套用到所有權重矩陣、尤其 MLP 層時表現較好（[Thinking Machines](https://www.thinkingmachines.ai/blog/lora/)）；只掛注意力層的傳統做法明顯較差，LoRA 對大 batch 的容忍度也比全參數微調低（[筆記整理](https://leonericsson.github.io/blog/2025-10-15-lorawithoutregrets)）。

16GB 機器上的起始設定：

| 參數 | 起始值 | 說明 |
| --- | --- | --- |
| `fine_tune_type` | lora | 基底用 4-bit 模型即為 QLoRA |
| `num_layers` | -1（全部層） | 記憶體不夠再降到 16 |
| `lora_parameters.keys` | 注意力與 MLP 的所有投影層 | 明確列出，不要依賴預設值；Qwen3.5 要另外列線性注意力層 |
| `lora_parameters.rank` | 16 | 口吻任務容量需求不高，8–32 都合理 |
| `lora_parameters.scale` | 20 | mlx-lm 直接用 scale，不是 PEFT 的 alpha |
| `learning_rate` | 掃 1e-5、3e-5、1e-4 | 與 scale 連動，見下方說明 |
| `batch_size` | 1–2 | 搭配梯度累積 |
| `grad_accumulation_steps` | 4–8 | 有效 batch 約 8 |
| `grad_checkpoint` | true | 用運算時間換記憶體 |
| `max_seq_length` | 2048 | 超長對話先切短 |
| `mask_prompt` | true | 只訓練回答部分 |
| `iters` | 約 2–3 個 epoch | 觀察驗證損失不再下降就停 |
| `save_every`、`steps_per_eval` | 100 | 保留中途檢查點，可挑最佳一個 |

關於學習率與 scale：在 PEFT 中，LoRA 更新量會乘上 alpha/r，alpha 等於替有效學習率加上倍率。mlx-lm 的 scale 就是這個倍率，社群常見組合是 scale 20 搭學習率 1e-5 到 1e-4（例：[Qwen3.5-4B Text-to-SQL 轉接器](https://huggingface.co/sahilsangwan/qwen35-4b-text-to-sql-data-forge-lora) 用 rank 8、scale 20、學習率 2e-5）。網路上常見的 PEFT 建議值（例如 r=16、alpha=32、學習率 2e-4）換算後 scale 只有 2，直接搬到 mlx-lm 會把實際更新量放大約 10 倍。建議固定 scale，只掃學習率，每組跑 200 步比驗證損失。

記憶體不足時，依序調整：關閉其他 App、開啟 `grad_checkpoint`、`max_seq_length` 降到 1024、`num_layers` 降到 16、`rank` 降到 8。第一次訓練先用 50 步試跑，確認峰值記憶體與速度再跑完整版。

## 評估

每個版本都要跟「基底模型＋同一份 system prompt」比較。如果光靠 prompt 就能達到七八成口吻，LoRA 的必要性就要重新評估。

| 面向 | 問的問題 | 方法 |
| --- | --- | --- |
| 口吻 | 聽起來像不像公司講師 | 講師訂評分規準，對測試集做盲測 A/B；另用大型模型依同一規準打分密集追蹤 |
| 知識正確 | 商品與規則有沒有說錯 | 從教材建 100–200 題標準問答，在接上 RAG 的狀態下測，記錄編造率 |
| 通用能力 | 微調後有沒有變笨 | TMMLU+ 或 TMLU 抽樣，比對微調前後分數 |
| 用語 | 有沒有出現簡體字或大陸用語 | 用 OpenCC 比對，計算每千字異常詞數 |

TMMLU+ 有 22,690 題、涵蓋 66 個科目（[TMMLU+](https://arxiv.org/pdf/2403.01858v1)），已有轉接成 lm-evaluation-harness 可用的版本（[Hugging Face 資料集](https://huggingface.co/datasets/ZoneTwelve/tmmluplus)）。全部跑在小機器上太慢，可只抽和保險、金融、法律相關的科目。TMLU 則是針對台灣華語脈絡的知識與推理評測（[TMLU](https://ar5iv.labs.arxiv.org/html/2403.20180)）。

驗證損失只能當早停依據。一篇 Qwen3 微調研究的標題就是「文字損失較低，不代表理解較好」（[arXiv 2611.06062](https://arxiv.org/pdf/2611.06062)），最後選版本仍要看上表的實際評測。測試題另應包含「教材沒有的問題」，確認模型會說不知道或建議查詢來源，而不是用講師口吻編一個答案。這是保險場景最需要防的風險。

## CLI 框架設計

建議用 Python + Typer 做一個命令列工具（以下暫稱 `ilt`），每個子指令對應流程中的一步，訓練步驟呼叫 mlx-lm。設定採三層覆蓋：預設值 → 模型預設檔（例如 `qwen35-4b.yaml`）→ 命令列參數，與 mlx-lm 本身的設定優先順序一致。

| 指令 | 做什麼 | 範例 |
| --- | --- | --- |
| `ilt data ingest` | 讀入 docx、pptx、txt、xlsx 教材，抽取文字 | `ilt data ingest raw/transcripts --type transcript` |
| `ilt data mask` | 個資遮掩，輸出遮掩報告 | `ilt data mask --rules configs/pii.yaml` |
| `ilt data build` | 轉成 chat JSONL、加 system prompt、切分 train/valid/test | `ilt data build --style configs/style/trainer.md --split 8:1:1` |
| `ilt data check` | 格式、token 長度、重複、繁簡用語檢查 | `ilt data check data/v1` |
| `ilt train` | 讀設定、建立實驗目錄、呼叫 `mlx_lm.lora` | `ilt train --model qwen35-4b --data v1 --lr 3e-5` |
| `ilt sweep` | 一次跑多組學習率或 rank 的短訓練 | `ilt sweep --lr 1e-5,3e-5,1e-4 --iters 200` |
| `ilt eval` | 跑口吻、知識、通用、用語四項評估，輸出報表 | `ilt eval runs/<id> --suite all --baseline base` |
| `ilt chat` | 互動式試聊，可切換轉接器 | `ilt chat --run <id>` |
| `ilt export` | 合併轉接器或轉出部署格式 | `ilt export <id> --fuse` |

建議的目錄結構：

```text
insurance-lora/
├── ilt/                  # CLI 程式碼
│   ├── cli.py
│   ├── data/             # ingest / mask / build / check
│   ├── backends/
│   │   ├── mlx.py        # 現在用
│   │   └── unsloth.py    # 日後雲端 GPU 用
│   └── eval/
├── configs/
│   ├── models/           # 每個基底模型一個預設檔
│   ├── style/            # 口吻規格書、system prompt
│   └── pii.yaml
├── eval_sets/            # 標準問答、口吻測試題（去識別化後）
├── data/                 # .gitignore
└── runs/                 # .gitignore；每次實驗一個子目錄
```

每個 `runs/<日期>_<模型>_<簡短雜湊>/` 要自動存下：完整設定快照、當下的 git commit、訓練資料的雜湊值、損失曲線、評估報表與轉接器。三個月後問「哪個版本最好、用什麼資料訓的」才答得出來。

GitHub 上只放程式碼、設定檔與規劃文件。教材原檔、訓練資料與轉接器都不進 repo；轉接器從內訓資料學來，也屬於公司資產。

## 部署與路線圖

本機階段用 `mlx_lm.server` 提供 OpenAI 相容的本機端點（[教學](https://www.markaicode.com/run-fine-tune-llms-mac-mlx-lm/)），RAG 程式或測試介面都能直接接。`mlx_lm.fuse` 可把轉接器合併回基底模型，也有 GGUF 匯出選項（[mlx-lm 文件摘要](https://www.beri.net/learning/mlx-lm-docs)），但支援的架構有限，Qwen3.5 與 Gemma 4 要實測，不行就合併成 safetensors 後用 llama.cpp 轉檔給 Ollama 或 LM Studio。若日後要在伺服器上提供多個轉接器（例如各商品班一個），vLLM 可在同一個基底模型上依請求切換轉接器，且支援執行中動態載入（[vLLM 文件](https://docs.vllm.ai/en/stable/features/lora/)）。

建議分四個階段，每階段有進入下一階段的條件：

1. **端到端打通**：用 100 筆對話在 Qwen3.5-4B 跑完 `data build → train → eval → chat`。條件：峰值記憶體在 16GB 內、整條流程可以一個指令重跑。
2. **口吻第一版**：講師審過的 500–1,000 筆資料，掃學習率、比較兩個基底模型。條件：盲測中講師偏好 LoRA 版的比例明顯高於「基底＋ prompt」，且 TMMLU+ 抽樣分數沒有明顯下滑。
3. **接上 RAG**：教材建索引，訓練資料加入「依檢索段落回答」的範例。條件：標準問答的編造率降到可接受範圍，教材外的問題會拒答。
4. **偏好對齊或擴大**：用 mlx-lm-lora 的 DPO 把講師「這句不像我們」的回饋變成偏好資料；或租雲端 GPU，用 Unsloth 後端訓 12B 級模型。

## 資料來源

- [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206)
- [Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs](https://arxiv.org/html/2312.05934v3)
- [How Much Knowledge Can You Pack into a LoRA Adapter](https://arxiv.org/html/2502.14502v2)
- [LoRA Without Regret（Thinking Machines）](https://www.thinkingmachines.ai/blog/lora/)
- [TRL：LoRA Without Regret 重現指南](https://huggingface.co/docs/trl/main/en/lora_without_regret)
- [Unsloth vs Axolotl vs TRL vs LLaMA-Factory（MarkTechPost）](https://www.marktechpost.com/2026/07/22/unsloth-vs-axolotl-vs-trl-vs-llama-factory-a-fine-tuning-framework-comparison-on-speed-vram-and-multi-gpu/)
- [mlx-lm LoRA 微調說明（DeepWiki）](https://deepwiki.com/ml-explore/mlx-lm/4.1-lora-fine-tuning)
- [mlx-lm-lora](https://pypi.org/project/mlx-lm-lora/)
- [Qwen 3.5 小模型發布](https://rits.shanghai.nyu.edu/ai/qwen-3-5-small-models-9b-parameters-that-beat-120b/)
- [Gemma 4 發布公告](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/?hl=de)
- [TAIDE 研發時程](https://kelaenderkoe.pages.dev/Function-https-taide.tw/en)
- [AIEC 語言模型評測報導（INSIDE）](https://www.inside.com.tw/article/39739-aiec-releases-language-model-evaluation-gemini-shows-strong-performance-on-taiwanese-values)
- [Breeze 2 論文](https://arxiv.org/abs/2501.13921)
- [TMMLU+](https://arxiv.org/abs/2403.01858v3)
- [vLLM LoRA 文件](https://docs.vllm.ai/en/stable/features/lora/)
