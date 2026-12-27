#!/usr/bin/env python3
"""DenseX #97 離線 FFN 容量模擬：比較三種 FFN offload 粒度，不讀任何 GGUF。

1. whole_layer：選中的層三個 FFN 張量（gate/up/down）一起搬到 CPU。
2. whole_tensor：以單一 FFN 張量為單位（gate、up 或 down）。
3. channel_group_256：以成對的中間通道組（預設 256 通道）為單位，跨 gate 輸出列、
   up 輸出列與 down 輸入欄切分，守恆實際量化位元組（含合法的尾端量化區塊），
   另計 buffer 對齊與 prefetch staging。

只模擬離線容量與位元組總帳，不宣稱實機速度。
輸入：CLI 參數（--vram-mib、--m-safe-mib、--ctx、--group-size、--qtype、--json）。
開關與預設值：沒有環境變數；預設 12287.5 MiB VRAM、M_safe 300 MiB、ctx 131072、
IQ3_XXS、256 通道組。
依賴：Python 標準庫。
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

MIB = 1024 * 1024
DEFAULT_M_SAFE_MIB = 300.0
DEFAULT_BUFFER_ALIGN_BYTES = 256


@dataclass(frozen=True)
class QuantType:
    name: str
    blck_size: int
    type_size: int

    @property
    def bytes_per_elem(self) -> float:
        return self.type_size / self.blck_size


# 量化區塊大小對照 ggml/src/ggml-common.h 的 static_assert。
QUANT_TYPES: Dict[str, QuantType] = {
    "F32": QuantType("F32", 1, 4),
    "F16": QuantType("F16", 1, 2),
    "Q4_0": QuantType("Q4_0", 32, 18),
    "Q8_0": QuantType("Q8_0", 32, 34),
    "Q2_K": QuantType("Q2_K", 256, 84),
    "Q3_K": QuantType("Q3_K", 256, 110),
    "Q4_K": QuantType("Q4_K", 256, 144),
    "Q5_K": QuantType("Q5_K", 256, 176),
    "Q6_K": QuantType("Q6_K", 256, 210),
    "IQ1_S": QuantType("IQ1_S", 256, 50),
    "IQ1_M": QuantType("IQ1_M", 256, 56),
    "IQ2_XXS": QuantType("IQ2_XXS", 256, 66),
    "IQ2_XS": QuantType("IQ2_XS", 256, 74),
    "IQ2_S": QuantType("IQ2_S", 256, 82),
    "IQ3_XXS": QuantType("IQ3_XXS", 256, 98),
    "IQ3_S": QuantType("IQ3_S", 256, 110),
    "IQ4_XS": QuantType("IQ4_XS", 256, 136),
}


def align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    return ((value + alignment - 1) // alignment) * alignment


def align_ctx_256(n_ctx: int) -> int:
    """把正的 ctx 長度向上對齊到 256 的倍數。

    與 densex-auto-place.cpp 不同：那邊 n_ctx <= 0 會退回 n_ctx_train=262144，
    這支離線模擬要求明確給正數。
    """
    if n_ctx <= 0:
        raise ValueError("ffn_group_budget: n_ctx must be positive")
    return align_up(n_ctx, 256)


def quant_row_bytes(ne0: int, qtype: QuantType) -> Tuple[int, int]:
    """回傳長度 ne0 的一列之 (physical_row_bytes, trailing_quant_pad_bytes)。

    ggml 沿 ne0 以 qtype.blck_size 為區塊量化；ne0 不是 blck_size 的倍數時，
    尾端不完整的區塊仍佔滿一個 type_size。trailing_quant_pad_bytes 只是明細，
    已經包含在 physical_row_bytes 內。
    """
    if ne0 <= 0:
        return 0, 0
    n_blocks = (ne0 + qtype.blck_size - 1) // qtype.blck_size
    physical_bytes = n_blocks * qtype.type_size
    exact_unpadded = (ne0 * qtype.type_size) // qtype.blck_size
    pad_bytes = physical_bytes - exact_unpadded
    return physical_bytes, pad_bytes


def quant_matrix_bytes(ne0: int, ne1: int, qtype: QuantType) -> Tuple[int, int]:
    """回傳 2D ggml 張量 [ne0, ne1] 的 (physical_bytes, trailing_quant_pad_bytes)。"""
    row_b, row_pad = quant_row_bytes(ne0, qtype)
    return row_b * ne1, row_pad * ne1


def resolve_prefetch_slots(has_offload: bool, env_slots: int | None = None) -> int:
    """對照 densex-auto-place.cpp 的 resolve_prefetch_slots：沒有 offload 時為 0，否則夾在 [0, 8]，預設 4。"""
    if not has_offload:
        return 0
    if env_slots is not None:
        return max(0, min(8, env_slots))
    return 4


def compute_spread_layers(n_offload: int, n_trunk: int) -> List[int]:
    """對照 densex-auto-place.cpp 的 compute_spread_layers。"""
    if n_offload <= 0:
        return []
    uniq = set()
    for k in range(n_offload):
        layer = ((k + 1) * n_trunk) // n_offload - 1
        layer = max(0, min(n_trunk - 1, layer))
        uniq.add(layer)
    return sorted(uniq)


@dataclass(frozen=True)
class LayerFFNSpec:
    layer_idx: int
    n_embd: int
    n_ff: int
    gate_type: str
    up_type: str
    down_type: str

    def tensor_bytes(self) -> Dict[str, int]:
        gate_b, _ = quant_matrix_bytes(self.n_embd, self.n_ff, QUANT_TYPES[self.gate_type])
        up_b, _ = quant_matrix_bytes(self.n_embd, self.n_ff, QUANT_TYPES[self.up_type])
        down_b, _ = quant_matrix_bytes(self.n_ff, self.n_embd, QUANT_TYPES[self.down_type])
        return {"gate": gate_b, "up": up_b, "down": down_b}

    def total_bytes(self) -> int:
        tb = self.tensor_bytes()
        return tb["gate"] + tb["up"] + tb["down"]


@dataclass(frozen=True)
class SyntheticModelSpec:
    name: str
    n_trunk: int
    n_embd: int
    n_ff: int
    n_full_attn: int
    n_head_kv: int
    head_dim: int
    w_trunk_non_ffn_bytes: int
    w_draft_bytes: int
    nextn_layers: int
    ffn_layers: Tuple[LayerFFNSpec, ...]

    @property
    def w_trunk_ffn_bytes(self) -> int:
        return sum(layer.total_bytes() for layer in self.ffn_layers)

    @property
    def w_trunk_bytes(self) -> int:
        return self.w_trunk_non_ffn_bytes + self.w_trunk_ffn_bytes


def make_qwen38_27b_synthetic(
    *,
    n_trunk: int = 64,
    n_embd: int = 5120,
    n_ff: int = 17408,
    gate_type: str = "IQ3_XXS",
    up_type: str = "IQ3_XXS",
    down_type: str = "IQ3_XXS",
    w_trunk_non_ffn_mib: float = 3508.0,
    w_draft_mib: float = 332.3,
    nextn_layers: int = 1,
) -> SyntheticModelSpec:
    """以 Qwen 3.8 27B 形狀為基準的合成模型。

    形狀固定為 n_trunk=64、n_embd=5120、n_ff=17408、n_full_attn=16、n_head_kv=4、
    head_dim=256。非 FFN 的 trunk 權重（預設 3508.0 MiB）不含 MTP 草稿權重
    （332.3 MiB），後者另計在 w_draft_bytes。
    """
    layers = tuple(
        LayerFFNSpec(
            layer_idx=i,
            n_embd=n_embd,
            n_ff=n_ff,
            gate_type=gate_type,
            up_type=up_type,
            down_type=down_type,
        )
        for i in range(n_trunk)
    )
    return SyntheticModelSpec(
        name=f"synthetic-qwen38-27b-{gate_type}",
        n_trunk=n_trunk,
        n_embd=n_embd,
        n_ff=n_ff,
        n_full_attn=max(1, n_trunk // 4),
        n_head_kv=4,
        head_dim=256,
        w_trunk_non_ffn_bytes=int(round(w_trunk_non_ffn_mib * MIB)),
        w_draft_bytes=int(round(w_draft_mib * MIB)),
        nextn_layers=nextn_layers,
        ffn_layers=layers,
    )


@dataclass(frozen=True)
class ChannelGroupSlice:
    layer_idx: int
    group_idx: int
    ch_start: int
    ch_end: int
    gate_bytes: int
    up_bytes: int
    down_physical_bytes: int
    # 尾端量化區塊補齊的明細，已含在 down_physical_bytes 內，不重複加總。
    quant_block_pad_bytes: int
    # 實際子張量大小之外，buffer 對齊多出的位元組。
    buffer_align_pad_bytes: int

    @property
    def n_channels(self) -> int:
        return self.ch_end - self.ch_start

    @property
    def physical_bytes(self) -> int:
        return self.gate_bytes + self.up_bytes + self.down_physical_bytes

    @property
    def aligned_bytes(self) -> int:
        return self.physical_bytes + self.buffer_align_pad_bytes

    @property
    def max_subtensor_bytes(self) -> int:
        return max(self.gate_bytes, self.up_bytes, self.down_physical_bytes)


def slice_layer_channel_groups(
    layer: LayerFFNSpec,
    group_size: int = 256,
    buffer_align_bytes: int = DEFAULT_BUFFER_ALIGN_BYTES,
) -> List[ChannelGroupSlice]:
    """把 [0, layer.n_ff) 切成成對的通道組，對齊 gate/up 的輸出列與 down 的輸入欄。

    要求 group_size > 0 且 group_size % down_q.blck_size == 0，避免組邊界切開 down
    沿 ne0=n_ff 的量化區塊。n_ff % group_size != 0 時允許寬度小於 group_size 的尾組，
    由它獨自擁有 down 的尾端量化區塊，不重複計入。
    """
    if group_size <= 0:
        raise ValueError("ffn_group_budget: group_size must be positive")
    gate_q = QUANT_TYPES[layer.gate_type]
    up_q = QUANT_TYPES[layer.up_type]
    down_q = QUANT_TYPES[layer.down_type]

    if group_size % down_q.blck_size != 0:
        raise ValueError(
            f"ffn_group_budget: group_size ({group_size}) must be a multiple of down quant block size "
            f"({down_q.blck_size} for {down_q.name})"
        )

    gate_row_b, _ = quant_row_bytes(layer.n_embd, gate_q)
    up_row_b, _ = quant_row_bytes(layer.n_embd, up_q)

    groups: List[ChannelGroupSlice] = []
    g_idx = 0
    for ch_start in range(0, layer.n_ff, group_size):
        ch_end = min(layer.n_ff, ch_start + group_size)
        width = ch_end - ch_start

        gate_b = gate_row_b * width
        up_b = up_row_b * width

        # ch_start 必為 down_q.blck_size 的倍數；尾端的 ch_end 向上補滿整個區塊。
        blk_start = ch_start // down_q.blck_size
        blk_end = (ch_end + down_q.blck_size - 1) // down_q.blck_size
        down_phys_row_b = (blk_end - blk_start) * down_q.type_size
        down_phys_b = down_phys_row_b * layer.n_embd

        # 尾端量化區塊補齊的明細，已含在 down_phys_b 內。
        down_exact_row_b = (width * down_q.type_size) // down_q.blck_size
        quant_pad_b = down_phys_b - (down_exact_row_b * layer.n_embd)

        buf_pad_b = (
            (align_up(gate_b, buffer_align_bytes) - gate_b)
            + (align_up(up_b, buffer_align_bytes) - up_b)
            + (align_up(down_phys_b, buffer_align_bytes) - down_phys_b)
        )

        groups.append(
            ChannelGroupSlice(
                layer_idx=layer.layer_idx,
                group_idx=g_idx,
                ch_start=ch_start,
                ch_end=ch_end,
                gate_bytes=gate_b,
                up_bytes=up_b,
                down_physical_bytes=down_phys_b,
                quant_block_pad_bytes=quant_pad_b,
                buffer_align_pad_bytes=buf_pad_b,
            )
        )
        g_idx += 1
    return groups


@dataclass(frozen=True)
class BudgetEnv:
    vram_total_mib: float = 12287.5
    m_safe_mib: float = DEFAULT_M_SAFE_MIB
    n_ctx: int = 131072
    # 正式設定的量測錨點（主 KV Q4_0/Q4_0、草稿 KV Q8_0/Q8_0），不是引擎預設值。
    ctk: str = "Q4_0"
    ctv: str = "Q4_0"
    draft_ctk: str = "Q8_0"
    draft_ctv: str = "Q8_0"
    draft_kv_window: int = 0
    draft_n_max: int = 8
    n_ubatch: int = 512
    prefetch_slots: int | None = None
    buffer_align_bytes: int = DEFAULT_BUFFER_ALIGN_BYTES
    # densex-auto-place.cpp 的 scratch/driver 開銷公式：800 + 48 * ctx_frac MiB。
    scratch_base_mib: float = 800.0
    scratch_long_ctx_mib: float = 48.0

    @property
    def aligned_ctx(self) -> int:
        return align_ctx_256(self.n_ctx)

    @property
    def budget_bytes(self) -> int:
        return int(round((self.vram_total_mib - self.m_safe_mib) * MIB))

    @property
    def scratch_oh_bytes(self) -> int:
        ctx_frac = max(0.0, min(1.0, (self.aligned_ctx - 16384.0) / (131072.0 - 16384.0)))
        return int(round((self.scratch_base_mib + self.scratch_long_ctx_mib * ctx_frac) * MIB))


def compute_kv_bytes(model: SyntheticModelSpec, env: BudgetEnv) -> Tuple[int, int]:
    """回傳 (kv_main_bytes, kv_draft_bytes)，主 KV 與草稿 KV 分開計帳。"""
    n_ctx = env.aligned_ctx
    ctk = QUANT_TYPES[env.ctk]
    ctv = QUANT_TYPES[env.ctv]
    kv_main = int(
        round(
            model.n_full_attn
            * model.n_head_kv
            * model.head_dim
            * (ctk.bytes_per_elem + ctv.bytes_per_elem)
            * n_ctx
        )
    )
    if model.nextn_layers <= 0 or model.w_draft_bytes <= 0:
        return kv_main, 0
    draft_cells = n_ctx
    if env.draft_kv_window > 0:
        raw = min(n_ctx, env.draft_kv_window + max(0, env.draft_n_max) + max(1, env.n_ubatch))
        draft_cells = align_ctx_256(raw)
    dctk = QUANT_TYPES[env.draft_ctk]
    dctv = QUANT_TYPES[env.draft_ctv]
    kv_draft = int(
        round(
            model.nextn_layers
            * model.n_head_kv
            * model.head_dim
            * (dctk.bytes_per_elem + dctv.bytes_per_elem)
            * draft_cells
        )
    )
    return kv_main, kv_draft


@dataclass(frozen=True)
class PlacementResult:
    strategy: str
    offload_units: int
    total_units: int
    # 權重實體位元組總帳（守恆：ffn_gpu_bytes + ffn_cpu_bytes == w_trunk_ffn_bytes）。
    w_trunk_non_ffn_bytes: int
    ffn_gpu_bytes: int
    ffn_cpu_bytes: int
    w_draft_bytes: int
    # 串流與對齊（只算 buffer 對齊；quant_block_pad 是實體位元組內的明細）。
    cpu_stream_bytes: int
    gpu_alignment_bytes: int
    cpu_alignment_bytes: int
    quant_block_pad_gpu_bytes: int
    quant_block_pad_cpu_bytes: int
    # VRAM 組成（互不重疊，相加等於 total_vram_bytes）。
    kv_main_bytes: int
    kv_draft_bytes: int
    staging_bytes: int
    prefetch_slots: int
    scratch_oh_bytes: int
    total_vram_bytes: int
    budget_bytes: int
    fits: bool
    shortfall_bytes: int
    status: str

    @property
    def quant_block_pad_bytes(self) -> int:
        return self.quant_block_pad_gpu_bytes + self.quant_block_pad_cpu_bytes

    def to_mib_dict(self) -> Dict[str, object]:
        return {
            "strategy": self.strategy,
            "offload_units": self.offload_units,
            "total_units": self.total_units,
            "status": self.status,
            "fits": self.fits,
            "gpu_weights_mib": round((self.w_trunk_non_ffn_bytes + self.ffn_gpu_bytes) / MIB, 2),
            "draft_weights_mib": round(self.w_draft_bytes / MIB, 2),
            "ffn_gpu_mib": round(self.ffn_gpu_bytes / MIB, 2),
            "ffn_cpu_mib": round(self.ffn_cpu_bytes / MIB, 2),
            "cpu_stream_mib": round(self.cpu_stream_bytes / MIB, 2),
            "gpu_alignment_mib": round(self.gpu_alignment_bytes / MIB, 4),
            "cpu_alignment_mib": round(self.cpu_alignment_bytes / MIB, 4),
            "quant_block_pad_gpu_info_mib": round(self.quant_block_pad_gpu_bytes / MIB, 4),
            "quant_block_pad_cpu_info_mib": round(self.quant_block_pad_cpu_bytes / MIB, 4),
            "kv_main_mib": round(self.kv_main_bytes / MIB, 2),
            "kv_draft_mib": round(self.kv_draft_bytes / MIB, 2),
            "staging_mib": round(self.staging_bytes / MIB, 2),
            "prefetch_slots": self.prefetch_slots,
            "scratch_oh_mib": round(self.scratch_oh_bytes / MIB, 2),
            "total_vram_mib": round(self.total_vram_bytes / MIB, 2),
            "budget_mib": round(self.budget_bytes / MIB, 2),
            "shortfall_mib": round(self.shortfall_bytes / MIB, 2),
        }


def _finalize_result(
    *,
    strategy: str,
    offload_units: int,
    total_units: int,
    model: SyntheticModelSpec,
    env: BudgetEnv,
    ffn_gpu_bytes: int,
    ffn_cpu_bytes: int,
    cpu_stream_bytes: int,
    gpu_alignment_bytes: int,
    cpu_alignment_bytes: int,
    quant_block_pad_gpu_bytes: int,
    quant_block_pad_cpu_bytes: int,
    max_stream_unit_bytes: int,
) -> PlacementResult:
    if ffn_gpu_bytes + ffn_cpu_bytes != model.w_trunk_ffn_bytes:
        raise AssertionError(
            f"ffn_group_budget: FFN physical byte conservation violated: {ffn_gpu_bytes} + {ffn_cpu_bytes} != {model.w_trunk_ffn_bytes}"
        )
    kv_main_bytes, kv_draft_bytes = compute_kv_bytes(model, env)
    slots = resolve_prefetch_slots(offload_units > 0, env.prefetch_slots)
    staging_bytes = slots * align_up(max_stream_unit_bytes, env.buffer_align_bytes) if slots > 0 else 0
    scratch_oh_bytes = env.scratch_oh_bytes

    total_vram_bytes = (
        model.w_trunk_non_ffn_bytes
        + ffn_gpu_bytes
        + model.w_draft_bytes
        + kv_main_bytes
        + kv_draft_bytes
        + staging_bytes
        + gpu_alignment_bytes
        + scratch_oh_bytes
    )
    budget_bytes = env.budget_bytes
    fits = total_vram_bytes <= budget_bytes
    shortfall_bytes = max(0, total_vram_bytes - budget_bytes)
    status = "OK" if fits else "INSUFFICIENT_VRAM"
    return PlacementResult(
        strategy=strategy,
        offload_units=offload_units,
        total_units=total_units,
        w_trunk_non_ffn_bytes=model.w_trunk_non_ffn_bytes,
        ffn_gpu_bytes=ffn_gpu_bytes,
        ffn_cpu_bytes=ffn_cpu_bytes,
        w_draft_bytes=model.w_draft_bytes,
        cpu_stream_bytes=cpu_stream_bytes,
        gpu_alignment_bytes=gpu_alignment_bytes,
        cpu_alignment_bytes=cpu_alignment_bytes,
        quant_block_pad_gpu_bytes=quant_block_pad_gpu_bytes,
        quant_block_pad_cpu_bytes=quant_block_pad_cpu_bytes,
        kv_main_bytes=kv_main_bytes,
        kv_draft_bytes=kv_draft_bytes,
        staging_bytes=staging_bytes,
        prefetch_slots=slots,
        scratch_oh_bytes=scratch_oh_bytes,
        total_vram_bytes=total_vram_bytes,
        budget_bytes=budget_bytes,
        fits=fits,
        shortfall_bytes=shortfall_bytes,
        status=status,
    )


def evaluate_whole_layer(model: SyntheticModelSpec, env: BudgetEnv, n_offload_layers: int) -> PlacementResult:
    """評估整層 FFN offload：以 spread(N) 選出 N 層。"""
    if n_offload_layers < 0 or n_offload_layers > model.n_trunk:
        raise ValueError(f"ffn_group_budget: n_offload_layers must be in [0, {model.n_trunk}]")
    offload_set = set(compute_spread_layers(n_offload_layers, model.n_trunk))
    ffn_gpu = 0
    ffn_cpu = 0
    gpu_align = 0
    cpu_align = 0
    qpad_gpu = 0
    qpad_cpu = 0
    max_tensor_b = 0
    for layer in model.ffn_layers:
        tb = layer.tensor_bytes()
        _, down_pad = quant_matrix_bytes(layer.n_ff, layer.n_embd, QUANT_TYPES[layer.down_type])
        if layer.layer_idx in offload_set:
            qpad_cpu += down_pad
        else:
            qpad_gpu += down_pad
        for b in tb.values():
            pad = align_up(b, env.buffer_align_bytes) - b
            if layer.layer_idx in offload_set:
                ffn_cpu += b
                cpu_align += pad
                if b > max_tensor_b:
                    max_tensor_b = b
            else:
                ffn_gpu += b
                gpu_align += pad
    return _finalize_result(
        strategy="whole_layer",
        offload_units=len(offload_set),
        total_units=model.n_trunk,
        model=model,
        env=env,
        ffn_gpu_bytes=ffn_gpu,
        ffn_cpu_bytes=ffn_cpu,
        cpu_stream_bytes=ffn_cpu + cpu_align,
        gpu_alignment_bytes=gpu_align,
        cpu_alignment_bytes=cpu_align,
        quant_block_pad_gpu_bytes=qpad_gpu,
        quant_block_pad_cpu_bytes=qpad_cpu,
        max_stream_unit_bytes=max_tensor_b,
    )


def _ordered_ffn_tensors(model: SyntheticModelSpec) -> List[Tuple[int, str, int, int]]:
    """固定順序，按角色分塊：先全部層的 down，再全部層的 up，最後全部層的 gate。"""
    ordered: List[Tuple[int, str, int, int]] = []
    for role in ("down", "up", "gate"):
        for layer in model.ffn_layers:
            b = layer.tensor_bytes()[role]
            if role == "down":
                _, qpad = quant_matrix_bytes(layer.n_ff, layer.n_embd, QUANT_TYPES[layer.down_type])
            else:
                qpad = 0
            ordered.append((layer.layer_idx, role, b, qpad))
    return ordered


def evaluate_whole_tensor(model: SyntheticModelSpec, env: BudgetEnv, n_offload_tensors: int) -> PlacementResult:
    """評估整張量 FFN offload（逐個 gate/up/down 張量，每層三個）。"""
    total_tensors = model.n_trunk * 3
    if n_offload_tensors < 0 or n_offload_tensors > total_tensors:
        raise ValueError(f"ffn_group_budget: n_offload_tensors must be in [0, {total_tensors}]")

    ordered_tensors = _ordered_ffn_tensors(model)
    ffn_gpu = 0
    ffn_cpu = 0
    gpu_align = 0
    cpu_align = 0
    qpad_gpu = 0
    qpad_cpu = 0
    max_tensor_b = 0
    for idx, (_, _, b, qpad) in enumerate(ordered_tensors):
        pad = align_up(b, env.buffer_align_bytes) - b
        if idx < n_offload_tensors:
            ffn_cpu += b
            cpu_align += pad
            qpad_cpu += qpad
            if b > max_tensor_b:
                max_tensor_b = b
        else:
            ffn_gpu += b
            gpu_align += pad
            qpad_gpu += qpad

    return _finalize_result(
        strategy="whole_tensor",
        offload_units=n_offload_tensors,
        total_units=total_tensors,
        model=model,
        env=env,
        ffn_gpu_bytes=ffn_gpu,
        ffn_cpu_bytes=ffn_cpu,
        cpu_stream_bytes=ffn_cpu + cpu_align,
        gpu_alignment_bytes=gpu_align,
        cpu_alignment_bytes=cpu_align,
        quant_block_pad_gpu_bytes=qpad_gpu,
        quant_block_pad_cpu_bytes=qpad_cpu,
        max_stream_unit_bytes=max_tensor_b,
    )


def _all_channel_groups(
    model: SyntheticModelSpec,
    group_size: int,
    buffer_align_bytes: int,
) -> List[ChannelGroupSlice]:
    all_groups: List[ChannelGroupSlice] = []
    for layer in model.ffn_layers:
        all_groups.extend(
            slice_layer_channel_groups(layer, group_size=group_size, buffer_align_bytes=buffer_align_bytes)
        )
    return all_groups


def evaluate_channel_groups(
    model: SyntheticModelSpec,
    env: BudgetEnv,
    n_offload_groups: int,
    group_size: int = 256,
) -> PlacementResult:
    """評估跨所有層的成對中間通道組 FFN offload。"""
    all_groups = _all_channel_groups(model, group_size=group_size, buffer_align_bytes=env.buffer_align_bytes)
    total_groups = len(all_groups)
    if n_offload_groups < 0 or n_offload_groups > total_groups:
        raise ValueError(f"ffn_group_budget: n_offload_groups must be in [0, {total_groups}]")

    ffn_gpu = 0
    ffn_cpu = 0
    cpu_stream = 0
    gpu_align = 0
    cpu_align = 0
    qpad_gpu = 0
    qpad_cpu = 0
    max_unit_b = 0

    for idx, grp in enumerate(all_groups):
        if idx < n_offload_groups:
            ffn_cpu += grp.physical_bytes
            cpu_align += grp.buffer_align_pad_bytes
            cpu_stream += grp.aligned_bytes
            qpad_cpu += grp.quant_block_pad_bytes
            if grp.max_subtensor_bytes > max_unit_b:
                max_unit_b = grp.max_subtensor_bytes
        else:
            ffn_gpu += grp.physical_bytes
            gpu_align += grp.buffer_align_pad_bytes
            qpad_gpu += grp.quant_block_pad_bytes

    return _finalize_result(
        strategy=f"channel_group_{group_size}",
        offload_units=n_offload_groups,
        total_units=total_groups,
        model=model,
        env=env,
        ffn_gpu_bytes=ffn_gpu,
        ffn_cpu_bytes=ffn_cpu,
        cpu_stream_bytes=cpu_stream,
        gpu_alignment_bytes=gpu_align,
        cpu_alignment_bytes=cpu_align,
        quant_block_pad_gpu_bytes=qpad_gpu,
        quant_block_pad_cpu_bytes=qpad_cpu,
        max_stream_unit_bytes=max_unit_b,
    )


def find_min_offload(
    model: SyntheticModelSpec,
    env: BudgetEnv,
    strategy: str,
    group_size: int = 256,
) -> PlacementResult:
    """以線性掃描找出滿足 env.budget_bytes 的最小 offload 單位數。

    不用二分搜尋：異質層權重下 spread(N) 選出的層不是巢狀集合，u=0 -> 1 時
    staging 也會跳升，總量對 u 不單調，二分搜尋可能回傳非最小解。
    """
    if strategy == "whole_layer":
        for n in range(0, model.n_trunk + 1):
            cand = evaluate_whole_layer(model, env, n)
            if cand.fits:
                return cand
        return evaluate_whole_layer(model, env, model.n_trunk)

    if strategy == "whole_tensor":
        ordered = _ordered_ffn_tensors(model)
        total_u = len(ordered)
        ffn_gpu = sum(b for (_, _, b, _) in ordered)
        gpu_align = sum(align_up(b, env.buffer_align_bytes) - b for (_, _, b, _) in ordered)
        qpad_gpu = sum(qp for (_, _, _, qp) in ordered)
        ffn_cpu = 0
        cpu_align = 0
        qpad_cpu = 0
        max_b = 0

        res0 = _finalize_result(
            strategy="whole_tensor",
            offload_units=0,
            total_units=total_u,
            model=model,
            env=env,
            ffn_gpu_bytes=ffn_gpu,
            ffn_cpu_bytes=0,
            cpu_stream_bytes=0,
            gpu_alignment_bytes=gpu_align,
            cpu_alignment_bytes=0,
            quant_block_pad_gpu_bytes=qpad_gpu,
            quant_block_pad_cpu_bytes=0,
            max_stream_unit_bytes=0,
        )
        if res0.fits:
            return res0

        last = res0
        for idx, (_, _, b, qp) in enumerate(ordered, start=1):
            pad = align_up(b, env.buffer_align_bytes) - b
            ffn_gpu -= b
            ffn_cpu += b
            gpu_align -= pad
            cpu_align += pad
            qpad_gpu -= qp
            qpad_cpu += qp
            if b > max_b:
                max_b = b
            last = _finalize_result(
                strategy="whole_tensor",
                offload_units=idx,
                total_units=total_u,
                model=model,
                env=env,
                ffn_gpu_bytes=ffn_gpu,
                ffn_cpu_bytes=ffn_cpu,
                cpu_stream_bytes=ffn_cpu + cpu_align,
                gpu_alignment_bytes=gpu_align,
                cpu_alignment_bytes=cpu_align,
                quant_block_pad_gpu_bytes=qpad_gpu,
                quant_block_pad_cpu_bytes=qpad_cpu,
                max_stream_unit_bytes=max_b,
            )
            if last.fits:
                return last
        return last

    if strategy == "channel_group":
        # 先統一驗證 group_size > 0 且能整除每一層 down_q.blck_size。
        all_groups = _all_channel_groups(model, group_size=group_size, buffer_align_bytes=env.buffer_align_bytes)
        total_u = len(all_groups)
        ffn_gpu = sum(g.physical_bytes for g in all_groups)
        gpu_align = sum(g.buffer_align_pad_bytes for g in all_groups)
        qpad_gpu = sum(g.quant_block_pad_bytes for g in all_groups)
        ffn_cpu = 0
        cpu_align = 0
        cpu_stream = 0
        qpad_cpu = 0
        max_b = 0

        res0 = _finalize_result(
            strategy=f"channel_group_{group_size}",
            offload_units=0,
            total_units=total_u,
            model=model,
            env=env,
            ffn_gpu_bytes=ffn_gpu,
            ffn_cpu_bytes=0,
            cpu_stream_bytes=0,
            gpu_alignment_bytes=gpu_align,
            cpu_alignment_bytes=0,
            quant_block_pad_gpu_bytes=qpad_gpu,
            quant_block_pad_cpu_bytes=0,
            max_stream_unit_bytes=0,
        )
        if res0.fits:
            return res0

        last = res0
        for idx, g in enumerate(all_groups, start=1):
            ffn_gpu -= g.physical_bytes
            ffn_cpu += g.physical_bytes
            gpu_align -= g.buffer_align_pad_bytes
            cpu_align += g.buffer_align_pad_bytes
            cpu_stream += g.aligned_bytes
            qpad_gpu -= g.quant_block_pad_bytes
            qpad_cpu += g.quant_block_pad_bytes
            if g.max_subtensor_bytes > max_b:
                max_b = g.max_subtensor_bytes
            last = _finalize_result(
                strategy=f"channel_group_{group_size}",
                offload_units=idx,
                total_units=total_u,
                model=model,
                env=env,
                ffn_gpu_bytes=ffn_gpu,
                ffn_cpu_bytes=ffn_cpu,
                cpu_stream_bytes=cpu_stream,
                gpu_alignment_bytes=gpu_align,
                cpu_alignment_bytes=cpu_align,
                quant_block_pad_gpu_bytes=qpad_gpu,
                quant_block_pad_cpu_bytes=qpad_cpu,
                max_stream_unit_bytes=max_b,
            )
            if last.fits:
                return last
        return last

    raise ValueError(f"ffn_group_budget: unknown strategy: {strategy}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="DenseX #97 offline FFN group budget simulator (synthetic capacity model only)"
    )
    parser.add_argument("--vram-mib", type=float, default=12287.5, help="Total GPU VRAM in MiB (>= 0)")
    parser.add_argument("--m-safe-mib", type=float, default=DEFAULT_M_SAFE_MIB, help="Safety margin in MiB (>= 0)")
    parser.add_argument("--ctx", type=int, default=131072, help="Positive context length (aligned up to 256)")
    parser.add_argument(
        "--group-size",
        type=int,
        default=256,
        help="Intermediate channels per group (> 0, multiple of down quant block size)",
    )
    parser.add_argument("--qtype", type=str, default="IQ3_XXS", choices=sorted(QUANT_TYPES.keys()))
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.vram_mib < 0:
        parser.error("ffn_group_budget: --vram-mib must be non-negative")
    if args.m_safe_mib < 0:
        parser.error("ffn_group_budget: --m-safe-mib must be non-negative")
    if args.ctx <= 0:
        parser.error("ffn_group_budget: --ctx must be positive")
    if args.group_size <= 0:
        parser.error("ffn_group_budget: --group-size must be positive")
    down_blck = QUANT_TYPES[args.qtype].blck_size
    if args.group_size % down_blck != 0:
        parser.error(
            f"ffn_group_budget: --group-size ({args.group_size}) must be a multiple of {args.qtype} block size ({down_blck})"
        )

    model = make_qwen38_27b_synthetic(gate_type=args.qtype, up_type=args.qtype, down_type=args.qtype)
    env = BudgetEnv(vram_total_mib=args.vram_mib, m_safe_mib=args.m_safe_mib, n_ctx=args.ctx)

    results = [
        find_min_offload(model, env, "whole_layer"),
        find_min_offload(model, env, "whole_tensor"),
        find_min_offload(model, env, "channel_group", group_size=args.group_size),
    ]

    if args.json:
        print(json.dumps([r.to_mib_dict() for r in results], indent=2))
        return 0

    print(
        f"Model={model.name} ctx={env.aligned_ctx} VRAM={env.vram_total_mib:.1f} MiB "
        f"(budget={env.budget_bytes / MIB:.1f} MiB, M_safe={env.m_safe_mib:.1f} MiB)"
    )
    header = (
        f"{'strategy':<18} {'status':<18} {'units':<12} {'cpu_stream':>11} "
        f"{'staging':>9} {'gpu_align':>10} {'total_vram':>11} {'shortfall':>10}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        d = r.to_mib_dict()
        units_str = f"{r.offload_units}/{r.total_units}"
        print(
            f"{d['strategy']:<18} {d['status']:<18} {units_str:<12} "
            f"{d['cpu_stream_mib']:>10.2f}M {d['staging_mib']:>8.2f}M "
            f"{d['gpu_alignment_mib']:>9.4f}M {d['total_vram_mib']:>10.2f}M "
            f"{d['shortfall_mib']:>9.2f}M"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
