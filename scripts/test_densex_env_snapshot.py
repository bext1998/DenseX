#!/usr/bin/env python3
"""scripts/densex_env_snapshot.py 的測試：開關登記與未設定／=1／=0 三態語意。

CPU only、不讀模型、不建置：只解析來源檔與快照檔。三態是快照閘門要擋的東西：
只記預設值無法區分「預設開」和「關不掉」，所以每個開關都要能講清楚三種環境值
各自的效果。
"""
import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import densex_env_snapshot as snap  # noqa: E402

ROOT = snap.ROOT
SNAPSHOT = ROOT / "scripts/densex_env_defaults.json"


class DensexEnvSnapshotTests(unittest.TestCase):
    def test_hplq_mmq_three_states(self):
        """DENSEX_HPLQ_MMQ：未設定與 =1 開啟，=0 關閉。"""
        states = snap.read_default_states(ROOT)
        self.assertIn("DENSEX_HPLQ_MMQ", states)
        self.assertEqual(states["DENSEX_HPLQ_MMQ"], {"unset": True, "1": True, "0": False})

    def test_every_registered_switch_has_three_states(self):
        """所有已登記開關都能解析出三態；新開關形狀認不出時這裡就會失敗。"""
        states = snap.read_default_states(ROOT)
        self.assertEqual(set(states), set(snap.SITES))
        for name, values in states.items():
            self.assertEqual(set(values), {"unset", "1", "0"}, name)

    def test_snapshot_matches_sources(self):
        """快照檔與來源一致：開關清單、預設值、表達式都相同。"""
        want = json.loads(SNAPSHOT.read_text(encoding="utf-8"))["switches"]
        got = snap.read_defaults(ROOT)
        self.assertEqual(set(want), set(got))
        for name, entry in got.items():
            self.assertEqual(want[name]["default"], entry["default"], name)
            self.assertEqual(want[name]["expr"], entry["expr"], name)
            self.assertEqual(want[name]["file"], entry["file"], name)

    def test_hplq_mmq_snapshot_entry(self):
        want = json.loads(SNAPSHOT.read_text(encoding="utf-8"))["switches"]["DENSEX_HPLQ_MMQ"]
        self.assertIs(want["default"], True)
        self.assertEqual(want["file"], "ggml/src/ggml-cuda/mmq.cu")

    def test_mutated_expression_is_not_silently_accepted(self):
        """表達式改一點點（語意可能變）就必須解析失敗，不能沿用舊三態。"""
        for expr in (
            "!(value && value[0] == '0')",
            "!(value && value[0] == '0' && value[1] == '\\0' && 1)",
            "!(value && value[0] == '0' && value[1] == '\\0') || 1",
            "fa_decode_mma == nullptr || atoi(fa_decode_mma) != 0 || 0",
            "mmq_slots == nullptr",
        ):
            with self.subTest(expr=expr):
                with self.assertRaises(ValueError):
                    snap._states(expr)

    def test_check_command_passes(self):
        result = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", "-B", str(HERE / "densex_env_snapshot.py"), "--check"],
            capture_output=True, encoding="utf-8", errors="replace", timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("DENSEX_ENV_DEFAULTS_OK", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
