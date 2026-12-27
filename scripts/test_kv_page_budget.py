#!/usr/bin/env python3
"""scripts/kv_page_budget.py 的測試：容量邊界、GDN 未知語意與小頁頁池生命周期。

只用標準庫、單程序、不配置大型緩衝區。
"""
from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from kv_page_budget import (  # noqa: E402
    MIB,
    KVPagePool,
    KVPoolConfig,
    RamExhaustedError,
    evaluate_kv_budget,
    main,
)


class TestKVPageBudget(unittest.TestCase):
    def test_capacity_boundaries_non_whole_page_cap_and_infeasible_cap(self) -> None:
        cfg = KVPoolConfig(page_tokens=256, staging_pages=2)

        r_pre = evaluate_kv_budget(cfg, strategy="prealloc_full", depth_tokens=4096)
        self.assertEqual(r_pre.status, "OK")
        self.assertEqual(r_pre.gpu_resident_pages, 512)
        self.assertEqual(r_pre.decode_full_history_h2d_bytes, 0)

        r_od = evaluate_kv_budget(cfg, strategy="on_demand", depth_tokens=4096)
        self.assertEqual(r_od.gpu_resident_pages, 16)
        self.assertLess(r_od.gpu_pool_total_bytes, r_pre.gpu_pool_total_bytes)

        # 有上限的頁池：16K = 64 頁 -> 62 常駐 + 2 staging。
        r_cap = evaluate_kv_budget(cfg, strategy="capped_gpu_ram_pool", depth_tokens=122880, cap_tokens=16384)
        self.assertEqual(r_cap.status, "OK")
        self.assertEqual(r_cap.requested_cap_tokens, 16384)
        self.assertEqual(r_cap.effective_cap_tokens, 16384)
        self.assertEqual(r_cap.gpu_resident_pages, 62)
        self.assertEqual(r_cap.active_pages, 480)
        self.assertEqual(r_cap.ram_evicted_pages, 418)
        self.assertEqual(r_cap.gpu_pool_total_bytes, 64 * cfg.page_aligned_bytes)
        self.assertEqual(r_cap.decode_full_history_h2d_bytes, 418 * cfg.page_aligned_bytes)

        # 非整頁上限（16512 = 64.5 頁）向下取整為 64 頁 -> effective_cap_tokens == 16384。
        r_non_whole = evaluate_kv_budget(cfg, strategy="capped_gpu_ram_pool", depth_tokens=32768, cap_tokens=16512)
        self.assertEqual(r_non_whole.requested_cap_tokens, 16512)
        self.assertEqual(r_non_whole.effective_cap_tokens, 16384)
        self.assertEqual(r_non_whole.gpu_resident_pages, 62)

        # 不可行上限：cap_tokens <= staging_pages * page_tokens -> INFEASIBLE_CAP
        r_bad = evaluate_kv_budget(cfg, strategy="capped_gpu_ram_pool", depth_tokens=4096, cap_tokens=512)
        self.assertEqual(r_bad.status, "INFEASIBLE_CAP")
        self.assertEqual(r_bad.gpu_resident_pages, 0)

    def test_gdn_unknown_vs_explicit_and_metadata_modes(self) -> None:
        # 預設 gdn_state_mib=None：GDN 未知（不當 0，也不填 34 MiB），只回報已知小計。
        cfg_unknown = KVPoolConfig(page_tokens=256, staging_pages=2)
        r_unk = evaluate_kv_budget(cfg_unknown, strategy="prealloc_full", depth_tokens=4096)
        self.assertIsNone(r_unk.gdn_state_bytes)
        self.assertIsNone(r_unk.gpu_all_kv_related_bytes)
        self.assertEqual(
            r_unk.gpu_known_kv_related_bytes,
            r_unk.gpu_pool_total_bytes + r_unk.metadata_bytes + r_unk.draft_kv_bytes,
        )
        self.assertIsNone(r_unk.to_mib_dict()["gdn_state_mib"])
        self.assertIsNone(r_unk.to_mib_dict()["gpu_all_kv_related_mib"])

        # 明確給 GDN 參數：計入 gpu_all_kv_related_bytes，不動 gpu_known_kv_related_bytes。
        cfg_known = KVPoolConfig(page_tokens=256, staging_pages=2, gdn_state_mib=12.5)
        r_known = evaluate_kv_budget(cfg_known, strategy="prealloc_full", depth_tokens=4096)
        self.assertEqual(r_known.gdn_state_bytes, int(round(12.5 * MIB)))
        self.assertEqual(
            r_known.gpu_all_kv_related_bytes,
            r_known.gpu_known_kv_related_bytes + r_known.gdn_state_bytes,
        )

        # active_pages metadata 模式在 on_demand 下隨活躍頁數縮放。
        cfg_active_meta = KVPoolConfig(page_tokens=256, metadata_mode="active_pages")
        r_od_meta = evaluate_kv_budget(cfg_active_meta, strategy="on_demand", depth_tokens=4096)
        self.assertEqual(r_od_meta.metadata_bytes, 16 * cfg_active_meta.metadata_bytes_per_page)

    def test_abnormal_capacity_and_config_validation(self) -> None:
        for bad_pt in (0, -16):
            with self.assertRaises(ValueError):
                KVPoolConfig(page_tokens=bad_pt)
        with self.assertRaises(ValueError):
            KVPoolConfig(staging_pages=-1)
        with self.assertRaises(ValueError):
            KVPoolConfig(gdn_state_mib=-0.5)
        with self.assertRaises(ValueError):
            KVPoolConfig(metadata_mode="bogus")

        cfg = KVPoolConfig()
        with self.assertRaises(ValueError):
            evaluate_kv_budget(cfg, strategy="prealloc_full", depth_tokens=-1)
        with self.assertRaises(ValueError):
            evaluate_kv_budget(cfg, strategy="prealloc_full", depth_tokens=cfg.logical_ctx + 1)
        with self.assertRaises(ValueError):
            evaluate_kv_budget(cfg, strategy="capped_gpu_ram_pool", depth_tokens=4096, cap_tokens=0)
        with self.assertRaises(ValueError):
            evaluate_kv_budget(cfg, strategy="unknown_strategy", depth_tokens=4096)

        for bad_argv in (
            ["--page-tokens", "0"],
            ["--page-tokens", "-4"],
            ["--staging-pages", "-1"],
            ["--gdn-state-mib", "-2"],
        ):
            buf = io.StringIO()
            with redirect_stderr(buf):
                with self.assertRaises(SystemExit) as cm:
                    main(bad_argv)
            self.assertEqual(cm.exception.code, 2)

    def test_small_page_replay_lifecycle_and_restore_evict_branches(self) -> None:
        pool = KVPagePool(page_tokens=4, gpu_cap_pages=2, ram_cap_pages=2)

        # 空 GPU 上直接 evict 要拋 RuntimeError。
        with self.assertRaises(RuntimeError):
            pool.evict_lru()

        # 1. 先在頁 0 內 append，再跨到頁 1
        pool.append(["t0", "t1", "t2"])
        pool.append(["t3", "t4", "t5"])
        self.assertEqual(pool.read_all(), [(i, f"t{i}") for i in range(6)])

        # 直接 evict_lru 把頁 0 移到 RAM，GPU 空出一格（1 < 2）。
        evicted = pool.evict_lru()
        self.assertEqual(evicted, 0)
        self.assertIn(0, pool.ram_pages)
        self.assertEqual(len(pool.gpu_pages), 1)

        # restore 分支 A：GPU 還有空位，不需交換。
        pool.restore(0)
        self.assertIn(0, pool.gpu_pages)
        self.assertEqual(len(pool.ram_pages), 0)

        # restore 分支 B：頁已在 GPU，只刷新 LRU，內容不變。
        pool.restore(1)
        self.assertEqual(list(pool.gpu_pages.keys()), [0, 1])

        # restore 分支 C：缺頁要拋 KeyError。
        with self.assertRaises(KeyError):
            pool.restore(99)

        # 3. 跨進頁 2 與頁 3 時強制驅逐到 RAM
        pool.append(["t6", "t7", "t8", "t9", "t10", "t11", "t12"])
        self.assertEqual(len(pool.gpu_pages), 2)
        self.assertEqual(len(pool.ram_pages), 2)
        self.assertEqual(pool.read_all(), [(i, f"t{i}") for i in range(13)])

        # RAM 已滿時直接 evict_lru 要拋 RamExhaustedError，且不改狀態。
        with self.assertRaises(RamExhaustedError):
            pool.evict_lru()

        # restore 分支 D：GPU 已滿，與 LRU 的 GPU 頁原子交換。
        self.assertIn(0, pool.ram_pages)
        pool.restore(0)
        self.assertIn(0, pool.gpu_pages)
        self.assertEqual(len(pool.gpu_pages), 2)
        self.assertEqual(len(pool.ram_pages), 2)
        self.assertEqual(pool.read_all(), [(i, f"t{i}") for i in range(13)])

        # 5. append 時 RAM 不足要原子失敗，不能部分寫入。
        snapshot_before = pool.read_all()
        len_before = pool.length
        with self.assertRaises(RamExhaustedError):
            pool.append(["t13", "t14", "t15", "t16_overflow"])
        self.assertEqual(pool.length, len_before)
        self.assertEqual(pool.read_all(), snapshot_before)

        # 6. reject_draft 越界檢查與正常截斷
        with self.assertRaises(ValueError):
            pool.reject_draft(-1)
        with self.assertRaises(ValueError):
            pool.reject_draft(pool.length + 1)
        pool.reject_draft(9)
        self.assertEqual(pool.length, 9)
        self.assertEqual(pool.read_all(), [(i, f"t{i}") for i in range(9)])

        # 7. 拒絕草稿後再 append，以及 reset
        pool.append(["t9_new", "t10_new"])
        self.assertEqual(
            pool.read_all(),
            [(i, f"t{i}") for i in range(9)] + [(9, "t9_new"), (10, "t10_new")],
        )
        pool.reset()
        self.assertEqual(pool.length, 0)
        self.assertEqual(pool.read_all(), [])


if __name__ == "__main__":
    unittest.main()
