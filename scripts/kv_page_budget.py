#!/usr/bin/env python3
"""DenseX #98 離線 KV 分頁容量模型與小頁狀態模擬。

第一部分：固定 131072 邏輯長度下的容量與每次解碼的搬運位元組，比較
prealloc_full、on_demand 與 capped_gpu_ram_pool（staging 計入 GPU 頁池上限）。
GDN 遞迴狀態是明確的選填參數：沒給時回報 UNKNOWN，不當成 0 也不憑空填值，
總計只加已知的小計。
第二部分：輕量合成小頁 KVPagePool 狀態機，支援原子 append、跨頁寫入、強制驅逐、
restore、拒絕草稿（seq_rm）、reset（clear），以及 RAM 不足時不部分寫入的錯誤處理。

不配置實際大型緩衝區；所有容量數字都是離線推估。
輸入：CLI 參數（--page-tokens、--staging-pages、--metadata-mode、--gdn-state-mib、--json）。
開關與預設值：沒有環境變數；預設 page_tokens 256、staging 2 頁、metadata 固定邏輯頁表、
GDN 狀態未知。
依賴：Python 標準庫。
"""

from __future__ import annotations

import argparse
import json
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

MIB = 1024 * 1024
LOGICAL_CTX_LEN = 131072

# 各 ggml 型別的 bytes/elem，對照 ggml/src/ggml-common.h。
KV_TYPE_BYTES_PER_ELEM: Dict[str, float] = {
    "F16": 2.0,
    "Q8_0": 34.0 / 32.0,
    "Q4_0": 18.0 / 32.0,
}


def align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    return ((value + alignment - 1) // alignment) * alignment


@dataclass(frozen=True)
class KVPoolConfig:
    logical_ctx: int = LOGICAL_CTX_LEN
    n_full_attn_layers: int = 16
    n_gdn_layers: int = 48
    n_head_kv: int = 4
    head_dim: int = 256
    # 正式設定的量測錨點：主 KV Q4_0/Q4_0，不是引擎的 F16 預設值。
    ctk: str = "Q4_0"
    ctv: str = "Q4_0"
    # 草稿（MTP）KV 參數，與主 KV 分開計帳。
    nextn_layers: int = 1
    draft_ctk: str = "Q8_0"
    draft_ctv: str = "Q8_0"
    # 分頁參數。
    page_tokens: int = 256
    buffer_align_bytes: int = 256
    metadata_bytes_per_page: int = 64
    # fixed_logical_table：每個邏輯頁先配一個描述符；active_pages：只算目前活躍的頁。
    metadata_mode: str = "fixed_logical_table"
    staging_pages: int = 2
    # GDN 遞迴狀態大小（MiB）；None 代表未確認，不默默當成 0。
    gdn_state_mib: float | None = None

    def __post_init__(self) -> None:
        if self.logical_ctx <= 0:
            raise ValueError("kv_page_budget: logical_ctx must be positive")
        if self.page_tokens <= 0:
            raise ValueError("kv_page_budget: page_tokens must be positive")
        if self.staging_pages < 0:
            raise ValueError("kv_page_budget: staging_pages must be non-negative")
        if self.buffer_align_bytes <= 0:
            raise ValueError("kv_page_budget: buffer_align_bytes must be positive")
        if self.metadata_bytes_per_page < 0:
            raise ValueError("kv_page_budget: metadata_bytes_per_page must be non-negative")
        if self.metadata_mode not in ("fixed_logical_table", "active_pages"):
            raise ValueError(f"kv_page_budget: unknown metadata_mode: {self.metadata_mode}")
        if self.gdn_state_mib is not None and self.gdn_state_mib < 0:
            raise ValueError("kv_page_budget: gdn_state_mib must be non-negative when specified")

    @property
    def bytes_per_token_main(self) -> float:
        return (
            self.n_full_attn_layers
            * self.n_head_kv
            * self.head_dim
            * (KV_TYPE_BYTES_PER_ELEM[self.ctk] + KV_TYPE_BYTES_PER_ELEM[self.ctv])
        )

    @property
    def page_raw_bytes(self) -> int:
        return int(round(self.bytes_per_token_main * self.page_tokens))

    @property
    def page_aligned_bytes(self) -> int:
        return align_up(self.page_raw_bytes, self.buffer_align_bytes)

    @property
    def page_align_pad_bytes(self) -> int:
        return self.page_aligned_bytes - self.page_raw_bytes

    @property
    def total_logical_pages(self) -> int:
        return math.ceil(self.logical_ctx / self.page_tokens)

    @property
    def draft_kv_bytes(self) -> int:
        if self.nextn_layers <= 0:
            return 0
        aligned_ctx = align_up(self.logical_ctx, 256)
        return int(
            round(
                self.nextn_layers
                * self.n_head_kv
                * self.head_dim
                * (KV_TYPE_BYTES_PER_ELEM[self.draft_ctk] + KV_TYPE_BYTES_PER_ELEM[self.draft_ctv])
                * aligned_ctx
            )
        )

    @property
    def gdn_state_bytes(self) -> int | None:
        if self.gdn_state_mib is None:
            return None
        return int(round(self.gdn_state_mib * MIB))


@dataclass(frozen=True)
class KVBudgetRow:
    strategy: str
    requested_cap_tokens: int
    effective_cap_tokens: int
    depth_tokens: int
    status: str
    active_pages: int
    gpu_resident_pages: int
    ram_evicted_pages: int
    kv_gpu_payload_bytes: int
    kv_ram_payload_bytes: int
    alignment_bytes: int
    metadata_bytes: int
    metadata_mode: str
    staging_bytes: int
    draft_kv_bytes: int
    gdn_state_bytes: int | None
    gpu_pool_total_bytes: int
    # 已知小計：gdn_state_bytes 為 None 時不含 GDN。
    gpu_known_kv_related_bytes: int
    # 只有在明確給 gdn_state_bytes 時才含 GDN 的總計，否則為 None。
    gpu_all_kv_related_bytes: int | None
    decode_full_history_h2d_bytes: int

    def to_mib_dict(self) -> Dict[str, object]:
        return {
            "strategy": self.strategy,
            "requested_cap_tokens": self.requested_cap_tokens,
            "effective_cap_tokens": self.effective_cap_tokens,
            "depth_tokens": self.depth_tokens,
            "status": self.status,
            "active_pages": self.active_pages,
            "gpu_resident_pages": self.gpu_resident_pages,
            "ram_evicted_pages": self.ram_evicted_pages,
            "kv_gpu_payload_mib": round(self.kv_gpu_payload_bytes / MIB, 2),
            "kv_ram_payload_mib": round(self.kv_ram_payload_bytes / MIB, 2),
            "alignment_mib": round(self.alignment_bytes / MIB, 4),
            "metadata_mib": round(self.metadata_bytes / MIB, 4),
            "metadata_mode": self.metadata_mode,
            "staging_mib": round(self.staging_bytes / MIB, 2),
            "draft_kv_mib": round(self.draft_kv_bytes / MIB, 2),
            "gdn_state_mib": None if self.gdn_state_bytes is None else round(self.gdn_state_bytes / MIB, 2),
            "gpu_pool_total_mib": round(self.gpu_pool_total_bytes / MIB, 2),
            "gpu_known_kv_related_mib": round(self.gpu_known_kv_related_bytes / MIB, 2),
            "gpu_all_kv_related_mib": (
                None if self.gpu_all_kv_related_bytes is None else round(self.gpu_all_kv_related_bytes / MIB, 2)
            ),
            "decode_h2d_mib": round(self.decode_full_history_h2d_bytes / MIB, 2),
        }


def evaluate_kv_budget(
    cfg: KVPoolConfig,
    *,
    strategy: str,
    depth_tokens: int,
    cap_tokens: int | None = None,
) -> KVBudgetRow:
    """計算互不重疊的 KV 容量，以及每次解碼為讀遍歷史要傳的 H2D 位元組。"""
    if depth_tokens < 0 or depth_tokens > cfg.logical_ctx:
        raise ValueError(f"kv_page_budget: depth_tokens must be in [0, {cfg.logical_ctx}]")

    active_pages = math.ceil(depth_tokens / cfg.page_tokens) if depth_tokens > 0 else 0
    if cfg.metadata_mode == "fixed_logical_table":
        metadata_pages = cfg.total_logical_pages
    else:
        metadata_pages = cfg.total_logical_pages if strategy == "prealloc_full" else active_pages
    metadata_bytes = metadata_pages * cfg.metadata_bytes_per_page
    draft_kv_bytes = cfg.draft_kv_bytes
    gdn_state_bytes = cfg.gdn_state_bytes

    if strategy == "prealloc_full":
        req_cap = cfg.logical_ctx
        eff_cap = cfg.total_logical_pages * cfg.page_tokens
        gpu_pages = cfg.total_logical_pages
        ram_pages = 0
        staging_bytes = 0
        status = "OK"
    elif strategy == "on_demand":
        req_cap = cfg.logical_ctx
        eff_cap = cfg.total_logical_pages * cfg.page_tokens
        gpu_pages = active_pages
        ram_pages = 0
        staging_bytes = 0
        status = "OK"
    elif strategy == "capped_gpu_ram_pool":
        if cap_tokens is None or cap_tokens <= 0:
            raise ValueError("kv_page_budget: cap_tokens must be positive for capped_gpu_ram_pool")
        req_cap = cap_tokens
        # 上限不是整頁時向下取整頁，requested 與 effective 容量都回報。
        cap_total_pages = cap_tokens // cfg.page_tokens
        eff_cap = cap_total_pages * cfg.page_tokens
        # 上限包含 staging_pages。
        max_resident_pages = cap_total_pages - cfg.staging_pages
        staging_bytes = cfg.staging_pages * cfg.page_aligned_bytes
        if max_resident_pages <= 0:
            known_subtotal = staging_bytes + metadata_bytes + draft_kv_bytes
            all_total = None if gdn_state_bytes is None else known_subtotal + gdn_state_bytes
            return KVBudgetRow(
                strategy=strategy,
                requested_cap_tokens=req_cap,
                effective_cap_tokens=eff_cap,
                depth_tokens=depth_tokens,
                status="INFEASIBLE_CAP",
                active_pages=active_pages,
                gpu_resident_pages=0,
                ram_evicted_pages=active_pages,
                kv_gpu_payload_bytes=0,
                kv_ram_payload_bytes=active_pages * cfg.page_raw_bytes,
                alignment_bytes=0,
                metadata_bytes=metadata_bytes,
                metadata_mode=cfg.metadata_mode,
                staging_bytes=staging_bytes,
                draft_kv_bytes=draft_kv_bytes,
                gdn_state_bytes=gdn_state_bytes,
                gpu_pool_total_bytes=staging_bytes,
                gpu_known_kv_related_bytes=known_subtotal,
                gpu_all_kv_related_bytes=all_total,
                decode_full_history_h2d_bytes=0,
            )
        gpu_pages = min(active_pages, max_resident_pages)
        ram_pages = max(0, active_pages - gpu_pages)
        status = "OK"
    else:
        raise ValueError(f"kv_page_budget: unknown strategy: {strategy}")

    kv_gpu_payload = gpu_pages * cfg.page_raw_bytes
    kv_ram_payload = ram_pages * cfg.page_raw_bytes
    alignment_bytes = gpu_pages * cfg.page_align_pad_bytes
    gpu_pool_total = kv_gpu_payload + alignment_bytes + staging_bytes
    known_subtotal = gpu_pool_total + metadata_bytes + draft_kv_bytes
    all_total = None if gdn_state_bytes is None else known_subtotal + gdn_state_bytes
    decode_h2d = ram_pages * cfg.page_aligned_bytes

    return KVBudgetRow(
        strategy=strategy,
        requested_cap_tokens=req_cap,
        effective_cap_tokens=eff_cap,
        depth_tokens=depth_tokens,
        status=status,
        active_pages=active_pages,
        gpu_resident_pages=gpu_pages,
        ram_evicted_pages=ram_pages,
        kv_gpu_payload_bytes=kv_gpu_payload,
        kv_ram_payload_bytes=kv_ram_payload,
        alignment_bytes=alignment_bytes,
        metadata_bytes=metadata_bytes,
        metadata_mode=cfg.metadata_mode,
        staging_bytes=staging_bytes,
        draft_kv_bytes=draft_kv_bytes,
        gdn_state_bytes=gdn_state_bytes,
        gpu_pool_total_bytes=gpu_pool_total,
        gpu_known_kv_related_bytes=known_subtotal,
        gpu_all_kv_related_bytes=all_total,
        decode_full_history_h2d_bytes=decode_h2d,
    )


class RamExhaustedError(RuntimeError):
    """RAM 備援放不下驅逐頁時拋出；狀態必須維持不變。"""


class KVPagePool:
    """輕量合成小頁 KV 頁池：變更為原子操作，GPU 頁採 LRU 驅逐。"""

    def __init__(self, *, page_tokens: int, gpu_cap_pages: int, ram_cap_pages: int) -> None:
        if page_tokens <= 0 or gpu_cap_pages <= 0 or ram_cap_pages < 0:
            raise ValueError("kv_page_budget: page_tokens and gpu_cap_pages must be > 0, ram_cap_pages >= 0")
        self.page_tokens = page_tokens
        self.gpu_cap_pages = gpu_cap_pages
        self.ram_cap_pages = ram_cap_pages
        # OrderedDict 保存 LRU 順序：最舊的在前，最近用過的在後。
        self.gpu_pages: OrderedDict[int, List[Tuple[int, str]]] = OrderedDict()
        self.ram_pages: Dict[int, List[Tuple[int, str]]] = {}
        self.length: int = 0

    def append(self, payloads: Sequence[str]) -> None:
        """在邏輯位置 [self.length, self.length + len(payloads)) 原子地 append token。"""
        if not payloads:
            return
        new_length = self.length + len(payloads)
        needed_total_pages = math.ceil(new_length / self.page_tokens)
        max_total_pages = self.gpu_cap_pages + self.ram_cap_pages
        if needed_total_pages > max_total_pages:
            raise RamExhaustedError(
                f"kv_page_budget: need {needed_total_pages} pages, but GPU({self.gpu_cap_pages})+RAM({self.ram_cap_pages})={max_total_pages}"
            )

        for val in payloads:
            pos = self.length
            page_id = pos // self.page_tokens
            if page_id in self.ram_pages:
                self.restore(page_id)
            elif page_id not in self.gpu_pages:
                if len(self.gpu_pages) >= self.gpu_cap_pages:
                    self.evict_lru()
                self.gpu_pages[page_id] = []
            else:
                self.gpu_pages.move_to_end(page_id)
            self.gpu_pages[page_id].append((pos, val))
            self.length += 1

    def evict_lru(self) -> int:
        """把最久沒用的 GPU 頁驅逐到 RAM。"""
        if not self.gpu_pages:
            raise RuntimeError("kv_page_budget: no GPU pages to evict")
        if len(self.ram_pages) >= self.ram_cap_pages:
            raise RamExhaustedError("kv_page_budget: RAM backing store is full; cannot evict GPU page")
        page_id, data = self.gpu_pages.popitem(last=False)
        self.ram_pages[page_id] = data
        return page_id

    def restore(self, page_id: int) -> None:
        """把被驅逐的頁從 RAM 原子地移回 GPU。"""
        if page_id in self.gpu_pages:
            self.gpu_pages.move_to_end(page_id)
            return
        if page_id not in self.ram_pages:
            raise KeyError(f"kv_page_budget: page {page_id} not found")
        if len(self.gpu_pages) >= self.gpu_cap_pages:
            target_data = self.ram_pages.pop(page_id)
            evict_id, evict_data = self.gpu_pages.popitem(last=False)
            self.ram_pages[evict_id] = evict_data
            self.gpu_pages[page_id] = target_data
        else:
            self.gpu_pages[page_id] = self.ram_pages.pop(page_id)

    def reject_draft(self, pos_from: int) -> None:
        """對照 llama_kv_cache::seq_rm(seq, pos_from, -1)：移除 logical_pos >= pos_from 的 token。"""
        if pos_from < 0 or pos_from > self.length:
            raise ValueError(f"kv_page_budget: pos_from {pos_from} out of range [0, {self.length}]")
        if pos_from == self.length:
            return
        for store in (self.gpu_pages, self.ram_pages):
            empty_ids = []
            for pid, entries in store.items():
                kept = [(p, v) for (p, v) in entries if p < pos_from]
                if kept:
                    store[pid] = kept
                else:
                    empty_ids.append(pid)
            for pid in empty_ids:
                del store[pid]
        self.length = pos_from

    def reset(self) -> None:
        """對照 llama_kv_cache::clear(true)。"""
        self.gpu_pages.clear()
        self.ram_pages.clear()
        self.length = 0

    def read_all(self) -> List[Tuple[int, str]]:
        """依序讀出完整邏輯歷史 [0, self.length)，不跳過任何頁。"""
        n_pages = math.ceil(self.length / self.page_tokens) if self.length > 0 else 0
        out: List[Tuple[int, str]] = []
        for pid in range(n_pages):
            if pid in self.gpu_pages:
                entries = self.gpu_pages[pid]
            elif pid in self.ram_pages:
                entries = self.ram_pages[pid]
            else:
                raise RuntimeError(f"kv_page_budget: missing logical page {pid}")
            out.extend(entries)
        return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DenseX #98 offline KV page pool simulator")
    parser.add_argument("--page-tokens", type=int, default=256, help="Tokens per KV page (> 0)")
    parser.add_argument("--staging-pages", type=int, default=2, help="Staging pages inside GPU cap (>= 0)")
    parser.add_argument(
        "--metadata-mode",
        choices=("fixed_logical_table", "active_pages"),
        default="fixed_logical_table",
        help="Metadata sizing model",
    )
    parser.add_argument(
        "--gdn-state-mib",
        type=float,
        default=None,
        help="Explicit GDN recurrent state in MiB (omit when unknown)",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.page_tokens <= 0:
        parser.error("kv_page_budget: --page-tokens must be positive")
    if args.staging_pages < 0:
        parser.error("kv_page_budget: --staging-pages must be non-negative")
    if args.gdn_state_mib is not None and args.gdn_state_mib < 0:
        parser.error("kv_page_budget: --gdn-state-mib must be non-negative")

    cfg = KVPoolConfig(
        page_tokens=args.page_tokens,
        staging_pages=args.staging_pages,
        metadata_mode=args.metadata_mode,
        gdn_state_mib=args.gdn_state_mib,
    )
    depths = (4096, 32768, 65536, 122880)
    caps = (16384, 32768, 65536)

    rows: List[KVBudgetRow] = []
    for d in depths:
        rows.append(evaluate_kv_budget(cfg, strategy="prealloc_full", depth_tokens=d))
        rows.append(evaluate_kv_budget(cfg, strategy="on_demand", depth_tokens=d))
        for cap in caps:
            rows.append(evaluate_kv_budget(cfg, strategy="capped_gpu_ram_pool", depth_tokens=d, cap_tokens=cap))

    if args.json:
        print(json.dumps([r.to_mib_dict() for r in rows], indent=2))
        return 0

    header = (
        f"{'strategy':<20} {'eff_cap':>7} {'depth':>7} {'gpu_kv':>8} {'ram_kv':>8} "
        f"{'staging':>8} {'gpu_pool':>9} {'draft':>7} {'gdn':>8} {'known_sub':>10} {'h2d/step':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        d = r.to_mib_dict()
        gdn_str = "UNKNOWN" if d["gdn_state_mib"] is None else f"{d['gdn_state_mib']:.2f}M"
        print(
            f"{d['strategy']:<20} {d['effective_cap_tokens']:>7} {d['depth_tokens']:>7} "
            f"{d['kv_gpu_payload_mib']:>7.2f}M {d['kv_ram_payload_mib']:>7.2f}M "
            f"{d['staging_mib']:>7.2f}M {d['gpu_pool_total_mib']:>8.2f}M "
            f"{d['draft_kv_mib']:>6.2f}M {gdn_str:>8} {d['gpu_known_kv_related_mib']:>9.2f}M "
            f"{d['decode_h2d_mib']:>8.2f}M"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
