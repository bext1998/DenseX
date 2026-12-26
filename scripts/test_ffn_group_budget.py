#!/usr/bin/env python3
"""scripts/ffn_group_budget.py 的測試：通道分組位元組守恆、邊界與 CLI 失敗路徑。

只用標準庫、單程序、不讀模型檔。
"""
from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ffn_group_budget import (  # noqa: E402
    MIB,
    BudgetEnv,
    LayerFFNSpec,
    SyntheticModelSpec,
    evaluate_channel_groups,
    evaluate_whole_layer,
    find_min_offload,
    main,
    make_qwen38_27b_synthetic,
    slice_layer_channel_groups,
)


def _assert_vram_ledger_balanced(tc: unittest.TestCase, model: SyntheticModelSpec, res) -> None:
    tc.assertEqual(res.ffn_gpu_bytes + res.ffn_cpu_bytes, model.w_trunk_ffn_bytes)
    recomputed = (
        res.w_trunk_non_ffn_bytes
        + res.ffn_gpu_bytes
        + res.w_draft_bytes
        + res.kv_main_bytes
        + res.kv_draft_bytes
        + res.staging_bytes
        + res.gpu_alignment_bytes
        + res.scratch_oh_bytes
    )
    tc.assertEqual(recomputed, res.total_vram_bytes)
    if res.fits:
        tc.assertEqual(res.status, "OK")
        tc.assertEqual(res.shortfall_bytes, 0)
        tc.assertLessEqual(res.total_vram_bytes, res.budget_bytes)
    else:
        tc.assertEqual(res.status, "INSUFFICIENT_VRAM")
        tc.assertEqual(res.shortfall_bytes, res.total_vram_bytes - res.budget_bytes)
        tc.assertGreater(res.shortfall_bytes, 0)


class TestFFNGroupBudget(unittest.TestCase):
    def test_single_layer_0_1_67_68_groups_and_channel_partition(self) -> None:
        # 17408 / 256 == 68，每層剛好 68 組。
        model = make_qwen38_27b_synthetic(n_trunk=1, n_embd=5120, n_ff=17408)
        layer = model.ffn_layers[0]
        groups = slice_layer_channel_groups(layer, group_size=256)
        self.assertEqual(len(groups), 68)
        self.assertEqual(sum(g.physical_bytes for g in groups), layer.total_bytes())

        covered = [c for g in groups for c in range(g.ch_start, g.ch_end)]
        self.assertEqual(covered, list(range(17408)))

        env = BudgetEnv(vram_total_mib=12287.5, n_ctx=131072)
        for n_off in (0, 1, 67, 68):
            res = evaluate_channel_groups(model, env, n_offload_groups=n_off, group_size=256)
            _assert_vram_ledger_balanced(self, model, res)
            self.assertEqual(res.offload_units, n_off)
            self.assertEqual(res.total_units, 68)
            if n_off == 0:
                self.assertEqual(res.ffn_cpu_bytes, 0)
                self.assertEqual(res.ffn_gpu_bytes, model.w_trunk_ffn_bytes)
                self.assertEqual(res.staging_bytes, 0)
            elif n_off == 68:
                self.assertEqual(res.ffn_gpu_bytes, 0)
                self.assertEqual(res.ffn_cpu_bytes, model.w_trunk_ffn_bytes)
            else:
                self.assertGreater(res.ffn_gpu_bytes, 0)
                self.assertGreater(res.ffn_cpu_bytes, 0)

    def test_hand_calculated_non_divisible_physical_conservation_and_full_offload_zero_gpu(self) -> None:
        # 獨立手算：n_ff=1000、n_embd=512、group_size=256、IQ3_XXS（blck=256, type=98）
        # - gate [512, 1000]：2 區塊/列 * 98 B * 1000 列 = 196,000 B
        # - up   [512, 1000]：196,000 B
        # - down [1000, 512]：ceil(1000/256)=4 區塊/列 * 98 B * 512 列 = 200,704 B
        # - 單層實體合計 = 592,704 B
        # - 組 0..2（256 通道）：gate=50,176、up=50,176、down=50,176 -> 每組 150,528 B，qpad=0
        # - 組 3（232 通道）：gate=45,472、up=45,472、down=1*98*512=50,176 -> 141,120 B
        #   明細 qpad = (98 - (232 * 98 // 256)) * 512 = (98 - 88) * 512 = 5,120 B
        # - 實體相加 3 * 150,528 + 141,120 = 592,704 B，完全守恆
        layer = LayerFFNSpec(
            layer_idx=0,
            n_embd=512,
            n_ff=1000,
            gate_type="IQ3_XXS",
            up_type="IQ3_XXS",
            down_type="IQ3_XXS",
        )
        self.assertEqual(layer.tensor_bytes(), {"gate": 196000, "up": 196000, "down": 200704})
        self.assertEqual(layer.total_bytes(), 592704)

        groups = slice_layer_channel_groups(layer, group_size=256, buffer_align_bytes=256)
        self.assertEqual(len(groups), 4)
        self.assertEqual([g.n_channels for g in groups], [256, 256, 256, 232])
        self.assertEqual([g.physical_bytes for g in groups], [150528, 150528, 150528, 141120])
        self.assertEqual([g.quant_block_pad_bytes for g in groups], [0, 0, 0, 5120])
        self.assertEqual(sum(g.physical_bytes for g in groups), 592704)
        self.assertEqual([c for g in groups for c in range(g.ch_start, g.ch_end)], list(range(1000)))

        model = SyntheticModelSpec(
            name="hand-calc-1000",
            n_trunk=1,
            n_embd=512,
            n_ff=1000,
            n_full_attn=1,
            n_head_kv=4,
            head_dim=256,
            w_trunk_non_ffn_bytes=0,
            w_draft_bytes=0,
            nextn_layers=0,
            ffn_layers=(layer,),
        )
        env = BudgetEnv(vram_total_mib=4096.0, m_safe_mib=0.0, n_ctx=256, scratch_base_mib=0.0, scratch_long_ctx_mib=0.0)

        # 0% offload：GPU 只計 592,704 B 實體 FFN，不重複加 5,120 B 量化補齊。
        r0 = evaluate_channel_groups(model, env, n_offload_groups=0, group_size=256)
        _assert_vram_ledger_balanced(self, model, r0)
        self.assertEqual(r0.ffn_gpu_bytes, 592704)
        self.assertEqual(r0.ffn_cpu_bytes, 0)
        self.assertEqual(r0.quant_block_pad_gpu_bytes, 5120)
        self.assertEqual(r0.quant_block_pad_cpu_bytes, 0)
        # 組 3 的 gate/up（45472 % 256 == 160 -> 各補 96 B）與 down（50176 % 256 == 0 -> 不補）：對齊補齊 192 B。
        self.assertEqual(r0.gpu_alignment_bytes, 192)
        self.assertEqual(r0.total_vram_bytes, r0.kv_main_bytes + 592704 + 192)

        # 100% offload：GPU 的 FFN 與對齊補齊都必須是 0，GPU 上不殘留尾端量化區塊。
        r4 = evaluate_channel_groups(model, env, n_offload_groups=4, group_size=256)
        _assert_vram_ledger_balanced(self, model, r4)
        self.assertEqual(r4.ffn_gpu_bytes, 0)
        self.assertEqual(r4.ffn_cpu_bytes, 592704)
        self.assertEqual(r4.gpu_alignment_bytes, 0)
        self.assertEqual(r4.cpu_alignment_bytes, 192)
        self.assertEqual(r4.cpu_stream_bytes, 592704 + 192)
        self.assertEqual(r4.quant_block_pad_gpu_bytes, 0)
        self.assertEqual(r4.quant_block_pad_cpu_bytes, 5120)

    def test_reject_non_positive_and_block_splitting_group_sizes(self) -> None:
        layer_iq3 = LayerFFNSpec(0, 512, 1000, "IQ3_XXS", "IQ3_XXS", "IQ3_XXS")
        for bad_gs in (0, -8, 128, 100, 200):
            with self.assertRaises(ValueError):
                slice_layer_channel_groups(layer_iq3, group_size=bad_gs)

        layer_q4 = LayerFFNSpec(0, 512, 1000, "Q4_0", "Q4_0", "Q4_0")
        with self.assertRaises(ValueError):
            slice_layer_channel_groups(layer_q4, group_size=20)
        # 64 是 Q4_0 blck_size=32 的倍數，即使 1000 % 64 != 0 也合法。
        g_q4 = slice_layer_channel_groups(layer_q4, group_size=64)
        self.assertEqual(sum(g.physical_bytes for g in g_q4), layer_q4.total_bytes())

        # CLI 對非法參數要乾淨地以 exit 2 拒絕，不能印 traceback 或除以零。
        for bad_argv in (
            ["--group-size", "0"],
            ["--group-size", "-8"],
            ["--group-size", "128", "--qtype", "IQ3_XXS"],
            ["--ctx", "0"],
            ["--vram-mib", "-1"],
        ):
            buf = io.StringIO()
            with redirect_stderr(buf):
                with self.assertRaises(SystemExit) as cm:
                    main(bad_argv)
            self.assertEqual(cm.exception.code, 2)

    def test_heterogeneous_non_monotonic_find_min_offload(self) -> None:
        # 非巢狀 spread(N)：blk.{11,24,37,50} 用較重的 IQ3_XXS，其餘 IQ1_S。
        # spread(5) 選到 [11, 24, 37, 50, 63]，總 VRAM 比 spread(6) 還低。
        heavy = {11, 24, 37, 50}
        layers = tuple(
            LayerFFNSpec(
                layer_idx=i,
                n_embd=5120,
                n_ff=17408,
                gate_type="IQ3_XXS" if i in heavy else "IQ1_S",
                up_type="IQ3_XXS" if i in heavy else "IQ1_S",
                down_type="IQ3_XXS" if i in heavy else "IQ1_S",
            )
            for i in range(64)
        )
        model = SyntheticModelSpec(
            name="hetero-non-monotonic",
            n_trunk=64,
            n_embd=5120,
            n_ff=17408,
            n_full_attn=16,
            n_head_kv=4,
            head_dim=256,
            w_trunk_non_ffn_bytes=int(round(3508.0 * MIB)),
            w_draft_bytes=int(round(332.3 * MIB)),
            nextn_layers=1,
            ffn_layers=layers,
        )
        base_env = BudgetEnv(vram_total_mib=12287.5, m_safe_mib=300.0, n_ctx=131072)
        r4 = evaluate_whole_layer(model, base_env, 4)
        r5 = evaluate_whole_layer(model, base_env, 5)
        r6 = evaluate_whole_layer(model, base_env, 6)
        self.assertLess(r5.total_vram_bytes, r4.total_vram_bytes)
        self.assertLess(r5.total_vram_bytes, r6.total_vram_bytes)

        # 預算取在 r5 與 r6 之間：真正的最小解是 5，二分搜尋會漏掉。
        target_budget_mib = (r5.total_vram_bytes + 1024) / MIB
        tight_env = BudgetEnv(vram_total_mib=target_budget_mib + 300.0, m_safe_mib=300.0, n_ctx=131072)
        best = find_min_offload(model, tight_env, "whole_layer")
        self.assertTrue(best.fits)
        self.assertEqual(best.offload_units, 5)

    def test_boundary_budgets_and_insufficient_vram_reporting(self) -> None:
        model = make_qwen38_27b_synthetic(n_trunk=64, n_embd=5120, n_ff=17408)
        base_env = BudgetEnv(vram_total_mib=12287.5, n_ctx=131072)

        res0 = evaluate_whole_layer(model, base_env, 0)
        exact_vram_mib = res0.total_vram_bytes / MIB + base_env.m_safe_mib
        env_exact = BudgetEnv(vram_total_mib=exact_vram_mib, m_safe_mib=base_env.m_safe_mib, n_ctx=131072)
        res_exact = find_min_offload(model, env_exact, "whole_layer")
        self.assertTrue(res_exact.fits)
        self.assertEqual(res_exact.offload_units, 0)

        env_tight = BudgetEnv(vram_total_mib=exact_vram_mib - 1.0, m_safe_mib=base_env.m_safe_mib, n_ctx=131072)
        res_tight = find_min_offload(model, env_tight, "whole_layer")
        self.assertTrue(res_tight.fits)
        self.assertGreaterEqual(res_tight.offload_units, 1)

        env_impossible = BudgetEnv(vram_total_mib=4096.0, n_ctx=131072)
        for strat in ("whole_layer", "whole_tensor", "channel_group"):
            res = find_min_offload(model, env_impossible, strat, group_size=256)
            _assert_vram_ledger_balanced(self, model, res)
            self.assertFalse(res.fits)
            self.assertEqual(res.status, "INSUFFICIENT_VRAM")
            self.assertGreater(res.shortfall_bytes, 0)

    def test_constrained_budget_comparison_three_strategies(self) -> None:
        model = make_qwen38_27b_synthetic(
            n_trunk=64, n_embd=5120, n_ff=17408, gate_type="IQ3_XXS", up_type="IQ3_XXS", down_type="IQ3_XXS"
        )
        env = BudgetEnv(vram_total_mib=12287.5, m_safe_mib=300.0, n_ctx=131072)

        r_layer = find_min_offload(model, env, "whole_layer")
        r_tensor = find_min_offload(model, env, "whole_tensor")
        r_group = find_min_offload(model, env, "channel_group", group_size=256)

        for r in (r_layer, r_tensor, r_group):
            _assert_vram_ledger_balanced(self, model, r)
            self.assertTrue(r.fits)

        self.assertLess(r_group.staging_bytes, r_layer.staging_bytes)
        self.assertLess(r_group.cpu_stream_bytes, r_layer.cpu_stream_bytes)
        self.assertLessEqual(r_tensor.cpu_stream_bytes, r_layer.cpu_stream_bytes)


if __name__ == "__main__":
    unittest.main()
