import unittest

import report as r


def raw():
    for g in r.GROUPS:
        for n in r.WIDTHS:
            for rotate in [0, 1]:
                for arm in r.ARMS:
                    for rep in [0, 1]:
                        for s in range(30):
                            count = min(30, 3*(68//g))
                            i = s % count if rotate else 0
                            yield dict(groups=g, tokens=n, rotating=rotate, arm=arm, sample=s,
                                       layer=(25, 38, 50)[i % 3], first=i//3*g,
                                       bytes=g*1566720, set_bytes=g*1566720*count,
                                       nmse=0, qin=1, gate_up=2, swiglu=1, qhidden=1, down=2,
                                       total=8 if arm in (2, 4, 8) else 10, **{"pass": rep})


def layout():
    for i in range(64):
        for name in ("gate", "up", "down"):
            down = name == "down"
            q = r.budget.QUANT_TYPES["IQ3_S" if down else "IQ3_XXS"]
            yield dict(layer=i, name=name, type=q.name, block=256, block_bytes=q.type_size,
                       columns=17408 if down else 5120, rows=5120 if down else 17408,
                       bytes=68*5120*q.type_size)


class ReportTest(unittest.TestCase):
    def test_full_grid(self):
        rows = list(r.summarize(r.read_runs(raw())))
        self.assertEqual(len(rows), 336)
        wins = [v for v in rows if v["cpu_candidate"]]
        r.check_published(rows)
        self.assertEqual(len(wins), 15)
        with self.assertRaisesRegex(ValueError, "candidate mismatch"):
            r.check_published(wins[1:])
        for v in wins:
            self.assertEqual((v["tokens"], v["cache"]), (8, "rotating"))
            self.assertIn(v["arm"], (2, 4, 8))
            self.assertEqual((v["speedup"], v["paired_gain_us"]), (1.25, 2))

    def test_recheck_is_separate(self):
        rows = [x for x in raw() if (x["groups"], x["tokens"], x["rotating"]) in r.RECHECK
                and x["arm"] in (0, -1, 2)]
        self.assertEqual(len(r.read_runs(rows, recheck=True)), 9)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            r.read_runs(rows)
        with self.assertRaisesRegex(ValueError, "outside recheck"):
            r.read_runs([next(raw())], recheck=True)

    def test_drift_and_round_reversal(self):
        def times(a, b):
            return {(p, i): {"total": (a, b)[p]} for p in (0, 1) for i in range(30)}
        self.assertFalse(r.compare(times(9, 9), [times(10, 12)])[0])
        self.assertFalse(r.compare(times(5, 11), [times(10, 10)])[0])
        self.assertFalse(r.compare(times(8, 8), [times(10, 10), times(7, 7)])[0])

    def test_reject_bad_samples(self):
        good = next(raw())
        for change in (dict(nmse="nan"), dict(nmse=0.000501), dict(first=1),
                       dict(total=-1), dict(set_bytes=1), dict(layer=50)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "invalid|slice|set"):
                r.read_runs([dict(good, **change)])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            r.read_runs([good, good])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            r.read_runs([good])

    def test_layout(self):
        tensors = list(layout())
        plan = r.placement(tensors)
        self.assertEqual(plan["measured_ffn_bytes"], 64*106536960)
        for plans in plan["estimated_plans"].values():
            for v in plans.values():
                self.assertEqual(v["ffn_gpu_bytes"]+v["ffn_cpu_bytes"], plan["measured_ffn_bytes"])
        for change in (dict(block=128), dict(columns=1), dict(bytes=1)):
            with self.assertRaises(ValueError):
                r.placement([dict(tensors[0], **change), *tensors[1:]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            r.placement([*tensors, tensors[0]])


if __name__ == "__main__":
    unittest.main()
