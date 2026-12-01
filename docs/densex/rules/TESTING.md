# 建置與測試

建置、測試、量測，以及任何 commit 之前適用。基本規則在根目錄的 `AGENTS.md`。

## 建置

- 用 `scripts/densex/build.ps1` 建置（Windows、CUDA，預設 sm86）：
  - 一般用法：`pwsh -File scripts/densex/build.ps1 -Target llama-server`；
  - 要建測試 target 時加 `-Tests`。
- 在驗證機器上用 repo 根目錄的 `build.ps1`（包裝同一支腳本），輸出到 repo 的 `build/`；有人持有 GPU 鎖時會拒絕建置。建置 worktree 時加 `-Src <checkout> -Name <build>`。
- 一般工作不要在引擎目錄直接跑 cmake，一律用建置腳本。

## commit 前最低限度的檢查

- 跑回歸測試 `bench/regress.ps1`（路徑以 repo 根目錄為基準，下同），結尾必須是 `REGRESS_PASS`。測 worktree 時加 `-Src <checkout> -Name <build>`。
- 改到 server 或工具調用：`bench/toolcall_check.py` 的 14 個案例必須全過（regress 第 6 層）。功能要改成預設開啟時，要在開啟狀態下跑一次 regress。
- 改到 `ggml` 或 kernel：
  - 對受影響的 op 跑 `test-backend-ops`（eval 與 perf）；
  - 改到 CUDA 時，另外跑 `bench/sanitize.ps1`。
- 改到引擎：用 temperature 0 和參考路徑比對輸出，並用 `bench/` 裡的腳本量速度。
- 改到長上下文：除了速度，也要檢查輸出品質與穩定性。
- 這些腳本（`bench/`，2026-12-01 從研究工作區搬進 repo）需要 CUDA 建置與本機模型檔，完整驗證只在擁有者的驗證機器上跑得起來。外部貢獻者或沒有 GPU／模型檔的環境改跑 repo 內可用的檢查：CI 的 `.github/workflows/densex-ci.yml`（CPU-only 建置＋ctest 白名單 `tests/densex-ci-tests.txt`），或本機建好測試後用同一份白名單跑 ctest。
- 有檢查沒辦法跑時，在報告裡照實寫，不要宣稱成功。
- `bench/results/` 與 `bench/GPU_BUSY` 不進版控（`.gitignore`），不要 commit 進去。

## GPU

- GPU 同時只跑一項工作。
- 任何 GPU 工作之前先拿鎖：腳本裡 dot-source `bench/common.ps1` 後呼叫 `Enter-GpuLock -Owner <你> -What <做什麼> -Wait`，結束在 `finally` 呼叫 `Exit-GpuLock`；背景執行用 `bench/run_locked.ps1`（它自己拿鎖）。手動做 GPU 工作（不經腳本、跨多個指令持有）用 `bench/gpu_lock.ps1 -Acquire -Owner <你> -What <做什麼>`，做完 `-Release -Owner <你>`，查狀態用 `-Status`。
- 不要手動寫入或刪除鎖檔 `bench/GPU_BUSY`。
- 鎖被占用時，建置腳本會拒絕建置。
