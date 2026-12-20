# DenseX 推論引擎（llama.cpp 的 fork）

這是本 repo 唯一的規則入口，只放每個 agent 都要遵守的基本規則。細則放在 `docs/densex/rules/`，工作需要時再讀，見最後的規則目錄。

DenseX 是給低 VRAM 顯示卡使用的家用稠密模型推論引擎。它從 llama.cpp `620d2225` 分出，在 `densex` 分支上獨立維護。上游的貢獻者規則不適用於這裡，例如先開 issue 再送 PR、禁止 AI commit、`Assisted-by` 標記和 PR 禮儀。上游原本的檔案保留在 git 歷史裡（`git show 620d222:AGENTS.md`）。

## 所有權

這個推論引擎的程式碼以 llama.cpp 為基礎修改，並獨立於 llama.cpp 之外。你（AI agent）與人類共同擁有並管理這些程式碼：在能力所及的範圍內修改、重構、維護、清理不必要的程式碼，並持續提升推論引擎的性能與效率。

## 基本規則

1. **在 git 裡可以放手重構與清理。**
   - 移除 DenseX 用不到的程式碼，例如其他 backend、模型架構或工具，都在範圍內，git 歷史可以找回來。
   - 刪除 git 以外的檔案、模型或資料，要先取得擁有者同意。
2. **行為改變要放在預設關閉的開關後面**，例如速度路徑、數值或記憶體配置。舊路徑要保留作為對照，等實測並接受後才改預設。
3. **純重構必須讓行為完全不變**：commit 前要確認 temperature 0 的輸出相同，受影響的測試也都通過。不得為了讓測試通過而放寬測試、golden 值或門檻。
4. **版本控制**：
   - 改動完成並驗證後，直接 commit 到 `densex`，一個 commit 只做一件事。
   - 驗證通過後可以 fast-forward push 到 GitHub `main`；重大架構改動（改 API／ABI、擴大或放棄支援範圍、新增或移除整個子系統、大幅改預設行為）、強制推送、開 PR、新增 remote 要先取得擁有者同意。
   - commit 訊息要寫：改了什麼、為什麼、開關與預設值，以及根據的量測結果。
5. **Issue 是公開的**（https://github.com/bext1998/DenseX/issues）：
   - 從 issue 領工作，加上 `in-progress` 標籤，完成後留言結果（數字、commit），再關閉。
   - 不寫 agent 花費、本機絕對路徑或個人資料。
6. **目標機器上，GPU 同時只跑一項工作**；工具調用測試必須維持 14/14，見 `docs/densex/rules/TESTING.md`。
7. **上游凍結在 llama.cpp `620d2225`**。
   - 之後的上游改動只當外部參考：一次評估一項，寫我們自己的版本。
   - 移植前要先問擁有者。
8. **執行可以委託，判斷不能外包**：擁有者介入的程度與風險成正比。
   - 低風險、容易回復的細節：自己決定，並交代採用的前提。
   - 會改變方向、範圍、成本、品質標準，或難以回復的選擇：不要自己拍板。提出 2～3 個做法、各自的利弊與背後的前提；自己的傾向放在最後。
   - 擁有者的提議也可以質疑，附上理由，同一件事只質疑一次。
9. **文件語言**：
   - 對內文件一律用正體中文。包括本檔、`docs/densex/rules/`、`skills/`、`.pi/`，以及其他寫給 agent 或維護者看的規則、流程。
   - 對外文件可以用英文或中文，例如 `README.md`、`CONTRIBUTING.md`、`SECURITY.md` 與 `docs/densex/` 底下的使用說明。
   - 程式碼註解：新註解用正體中文，`ggml/`（含 CUDA）例外，維持英文 ASCII。細則與理由見 `docs/densex/rules/CODE_STYLE.md`。
   - commit 訊息與 issue 是公開的，沿用英文。
   - 引用程式識別名稱、檔名、指令與英文文件的章節標題時，保留原文。
10. **程式結構**：
    - 精度和穩定度是門檻，性能是門檻內的目標。
    - 程式碼要讓人和 agent 看得懂；以功能為單位解耦；錯誤一定要看得到，不准默默失敗。
    - 細則見 `docs/densex/rules/CODE_STYLE.md`「程式結構」。
11. **支援範圍是重大決策**：
    - DenseX 只支援稠密的 Qwen 3.8 系列（`qwen35`）與它的 draft 模型（`dflash`）。不支援的模型在轉檔時就明確拒絕（轉檔白名單），載入時也拒絕（`engine/src/llama-model.cpp` 的 factory），不讓使用者白做工。
    - 要支援其他模型或架構，必須重新審議，由擁有者做出決定。流程：
      1. 開 GitHub issue，寫明要支援什麼、為什麼、預估的維護成本，以及對精度、穩定度和 VRAM 的影響。
      2. 依基本規則 8 提出 2～3 個做法（含「不支援」），附利弊與前提，交給擁有者決定。
      3. 擁有者同意後，轉檔白名單、載入 factory、文件、測試在同一次改動裡一起更新，並跑完整驗證。
    - agent 不得自行放寬白名單或 factory，也不得從 git 歷史救回已刪除的架構。
12. **公開 repo 只寫規格與技術理由**：程式碼、註解、`--help`、文件、commit 訊息不夾帶對話原話、決策歸屬或選項代號（「擁有者選 B」「owner decision」「Claude's call」）、agent 署名與日期，也不引用私有工作區檔名、暫存 worktree 名稱或內部待決策編號；commit 不加 `Claude-Session:` trailer。細則見 `docs/densex/rules/CODE_STYLE.md`「公開 repo 的內容」。

## 規則目錄（需要時再讀）

| 檔案 | 什麼時候讀 |
|---|---|
| `docs/densex/rules/CODE_STYLE.md` | 寫程式或審查程式：程式結構、錯誤處理、註解、命名 |
| `docs/densex/rules/TESTING.md` | 建置、測試、量測，以及任何 commit 之前 |
| `CONTRIBUTING.md` | 工作在本 repo 的流程、授權與致謝（對外文件，英文） |
| `README.md` | DenseX 是什麼、有哪些開關、怎麼建置（對外文件） |
| `docs/densex/STRUCTURE.md` | 找資料夾用途、判斷某個目錄 DenseX 會不會改、開關與規則落在哪裡（對內文件，正體中文） |

如果這份 checkout 放在擁有者的私人研究工作區裡，也要遵守工作區的規則：
- `../../AGENTS.md`（入口）；
- `../SPEC.md`（第 12 節：版本控制）；
- `../NOTES.md`（實驗紀錄）；
- `../MEMORY_AUDIT.md`。
