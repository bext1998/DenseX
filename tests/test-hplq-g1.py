#!/usr/bin/env python3
"""DenseX：以 p31 研究公式產生小測資，檢查 Python、CPU 與 CUDA 逐位元一致。

輸入為研究工作區與原生測試執行檔；輸出保留測資及逐項結果。
所有張量在 CPU 建立，--device cuda 的原生測試須由 GPU 鎖持有人啟動。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE / "gguf-py"))
from gguf.constants import GGMLQuantizationType
from gguf.quants import dequantize, pack_hplq_g1, quantize


def run(exe: Path, *args: str) -> str:
    result = subprocess.run([str(exe), *args], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(result.stdout, end="", flush=True)
    if result.returncode != 0:
        raise RuntimeError(f"hplq-test: native test failed rc={result.returncode}: {args}")
    return result.stdout


def unknown_gguf(path: Path, type_id: int) -> None:
    name = b"test.weight"
    # DenseX：只造單張量標頭，載入器應在解讀資料區前拒絕型別。
    data = struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(name)) + name
    data += struct.pack("<IQIQ", 1, 128, type_id, 0)
    path.write_bytes(data + bytes((-len(data)) % 32))


def check_pack_errors() -> None:
    q = np.zeros((1, 128), dtype=np.int8)
    s = np.ones((1, 1), dtype=np.float16)
    invalid = ((q, s, 7), (q.astype(np.float32), s, 2), (q + 2, s, 2),
               (q[:, :127], s, 2), (q, -s, 2), (q, s * np.inf, 2))
    for codes, scales, bits in invalid:
        try:
            pack_hplq_g1(codes, scales, bits)
        except ValueError:
            continue
        raise AssertionError("hplq-test: malformed codes/scales were accepted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="both")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    check_pack_errors()

    import torch

    p31_path = args.workspace / "HPLQ/e3a/p31_hplq_gptq.py"
    spec = importlib.util.spec_from_file_location("hplq_test_p31", p31_path)
    p31 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p31)

    seed = 60
    rng = np.random.default_rng(seed)
    rows, cols = 3, 128 * 17
    scale_edges = np.array([0.0, 2**-24, 2**-14, 0.125, 1.0, 65504.0], dtype=np.float16)
    records = []
    for bits in range(2, 7):
        limit = 1 << (bits - 1)
        q = rng.integers(-limit, limit, (rows, cols), dtype=np.int8)
        # DenseX：每個 chunk 邊界均放入兩端格點，並跨越奇數 block 的 2-byte 對齊。
        q[:, ::32] = -limit
        q[:, 31::32] = limit - 1
        scales = np.exp2(rng.uniform(-12, 3, (rows, cols // 128))).astype(np.float16)
        scales.flat[:scale_edges.size] = scale_edges
        expected = p31.reconstruct_from_qs(torch.from_numpy(q), torch.from_numpy(scales.astype(np.float32)),
                                          group=128, rot_block=1).numpy()
        packed = pack_hplq_g1(q, scales, bits)
        qtype = GGMLQuantizationType(128 + bits - 2)
        decoded = dequantize(packed, qtype)
        if not np.array_equal(decoded.view(np.uint32), expected.view(np.uint32)):
            raise AssertionError(f"hplq-test: Python bit mismatch for {bits} bits")

        # DenseX：獨立逐元素驗算三種平面位置，避免 pack/unpack 共同錯誤互相抵銷。
        blocks = packed.reshape((-1, 2 + 16 * bits))
        u = q.reshape((-1, 128)).astype(np.int16) + limit
        low_bits = 2 if bits <= 3 else 4
        for ib, block in enumerate(blocks):
            for j in range(128):
                chunk, k = divmod(j, 32)
                if low_bits == 4:
                    index, shift = 16 * chunk + k % 16, 4 * (k // 16)
                else:
                    index, shift = 8 * chunk + 4 * (k // 16) + k % 4, 2 * ((k % 16) // 4)
                value = (int(block[2 + index]) >> shift) & ((1 << low_bits) - 1)
                if bits > low_bits:
                    high_bits = bits - low_bits
                    if high_bits == 1:
                        index, shift = 4 * chunk + k % 4, k // 4
                    else:
                        index, shift = 8 * chunk + 4 * (k // 16) + k % 4, 2 * ((k % 16) // 4)
                    value |= ((int(block[2 + 16 * low_bits + index]) >> shift) & ((1 << high_bits) - 1)) << low_bits
                assert value == u[ib, j], (bits, ib, j, value, u[ib, j])

        packed_path = args.output / f"g1-{bits}.bin"
        expected_path = args.output / f"g1-{bits}.f32"
        packed.tofile(packed_path)
        expected.astype("<f4").tofile(expected_path)
        record = {"bits": bits, "count": expected.size, "python_max_abs": 0.0}
        print(f"hplq-test: bits={bits} device=python count={expected.size} max_abs=0 different_bits=0", flush=True)
        if args.exe:
            devices = ("cpu", "cuda") if args.device == "both" else (args.device,)
            for device in devices:
                record[device] = run(args.exe, "dequant", str(bits), str(expected.size),
                                     str(packed_path), str(expected_path), device).strip()
        sample = rng.normal(size=(3, 256)).astype(np.float32)
        assert np.isfinite(dequantize(quantize(sample, qtype), qtype)).all()
        records.append(record)

    allocs = json.loads((args.workspace / "HPLQ/e1k/e1k_allocs.json").read_text(encoding="utf-8"))
    pairs = list(zip(allocs["bits"], allocs["params"], strict=True))
    assert len(pairs) == len(allocs["names"]) == 496
    total = sum(params // 128 * (2 + 16 * bits) for bits, params in pairs)
    assert total == 8_990_085_120
    alloc_path = args.output / "allocs.tsv"
    alloc_path.write_text("".join(f"{bits}\t{params}\n" for bits, params in pairs), encoding="ascii")
    print(f"hplq-test: Python tensors=496 bytes={total}", flush=True)
    if args.exe:
        run(args.exe, "sizes", str(alloc_path))
        for type_id in (43, 250):
            path = args.output / f"unknown-{type_id}.gguf"
            unknown_gguf(path, type_id)
            text = run(args.exe, "unknown", str(path))
            if f"unsupported/unknown ggml_type {type_id}" not in text:
                raise AssertionError(f"hplq-test: missing unsupported type diagnostic for {type_id}")
    (args.output / "summary.json").write_text(json.dumps({"seed": seed, "torch": torch.__version__,
        "numpy": np.__version__, "source": str(p31_path), "records": records, "tensors": 496,
        "bytes": total, "native_test": str(args.exe), "device": args.device}, indent=2) + "\n", encoding="utf-8")
    print("HPLQ_G1_PYTHON_PASS" if not args.exe else "HPLQ_G1_EXACT_PASS")


if __name__ == "__main__":
    main()
