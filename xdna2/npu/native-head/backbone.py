"""Native STDC blocks with direct DMA scatter into their concatenated outputs."""
import argparse
from dataclasses import dataclass, replace
from math import prod
import os
from pathlib import Path
import subprocess

import aie.iron as iron
from aie.dialects import arith
from aie.dialects.aie import AIETileType, DMAChannelDir
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import IntegerType
from aie.iron import (Acquire, Bd, Buffer, DeviceConfiguration, DmaChannel, Flow, Kernel,
                      Lock, ObjectFifo, Release, Runtime, TaskGroup, TileDma, Worker)
from aie.iron.controlflow import range_
from aie.iron.device import Tile
import ml_dtypes
import numpy as np
import onnx
from onnx import numpy_helper

from coarse_project import packed_source_digest
from design import HERE, tensor
import dpp_neck
import mlff4_front
from depthwise import HIGH_FRAME, LOW_SIZE, STEM_PROJECT_WORDS, STEM_RGB_SIZE, pointwise_parameters
from strip_dma import make_strip_ingress
from mlff16_front import HIGH as HIGH16, SOURCE_SIZE as SIZE16, POINTWISE_STREAM_GUARD_WORDS, pack_pointwise
from mlff32_front import HIGH_PADDED as HIGH32
from mlff8_front import HIGH as HIGH8
from panel_dma import fill_panels

LANES = 4
# AIE2P cores address local tile locks through the east memory window.
CORE_LOCAL_LOCK_BASE = 48
RESIDENT_ROW_ROOM, RESIDENT_ROW_READY = 2, 3
WEIGHT_FILE = HERE / "backbone-weights.npz"
STDC5_PROJECTION = "5/conv_list.0/conv/Conv"
STDC7_PROJECTION = "7/conv_list.0/conv/Conv"


@dataclass(frozen=True)
class Surface:
    owner: str
    offset: int
    frame: tuple[int, int, int]
    channels: int
    start: int = 0
    halo: int = 1

    @property
    def width(self):
        return self.frame[1] - 2 * self.halo

    @property
    def height(self):
        return self.frame[0] - 2 * self.halo

    @property
    def pitch(self):
        return self.frame[2]

    @property
    def row(self):
        return self.frame[1] * self.pitch

    def slice(self, channels, start):
        return replace(self, channels=channels, start=start)


@dataclass(frozen=True)
class Stage:
    key: str
    src: Surface
    dst: Surface
    kind: str
    kernel: int
    stride: int
    part: int
    block: int
    stream_rows: bool = False
    resident_rows: bool = False
    producer_key: str | None = None
    cache_projection_rows: bool = False
    project_row_dma: bool = False
    packed_projection_reduce: bool = False

    @property
    def columns(self):
        return self.dst.channels // (self.part * LANES)

    @property
    def symbol(self):
        suffix = ""
        if self.stream_rows:
            suffix = "_resident" if self.resident_rows else "_stream"
        elif self.project_row_dma:
            suffix = "_rowdma"
        elif self.cache_projection_rows:
            suffix = "_rows"
        if self.packed_projection_reduce:
            suffix += "_packed"
        return f"pp_stdc_{self.kind}_{self.src.channels}_{self.part}_{self.block}_{self.kernel}{suffix}"


def allocate(offset, h, w, channels, *, owner="work", halo=1):
    shape = (h + 2 * halo, w + 2 * halo, channels)
    return Surface(owner, offset, shape, channels, halo=halo), offset + prod(shape)


def dense(key, src, dst, kernel):
    if kernel == 1:
        part = max(8, dst.channels // 32)
        part = min(part if part % 8 == 0 else 8, 32)
    else:
        limit = 4096 // src.channels
        part = min(32, limit, dst.channels // LANES)
    if dst.channels % (part * LANES):
        raise ValueError(f"Unsupported output partition for {key}")
    block = 2 if kernel == 3 and src.channels >= 512 else 7
    if dst.width % block:
        raise ValueError(f"Invalid tile width for {key}")
    return Stage(key, src, dst, "dense", kernel, 1, part, block)


def block_pair(first_block, input_surface, final, offset):
    h, w = final.height, final.width
    half = final.channels // 2
    up, offset = allocate(offset, 2 * h, 2 * w, half)
    down, offset = allocate(offset, h, w, half)
    concat, offset = allocate(offset, h, w, final.channels)
    part = min(half // LANES, 64)
    first = str(first_block)
    stages = [dense(f"{first}/conv_list.0/conv/Conv", input_surface, up, 1),
              Stage(f"{first}/avd_layer/avd_layer.0/Conv", up, down, "dw", 3, 2, part, 2),
              Stage(f"{first}/skip/AveragePool", up, concat.slice(half, 0), "avg", 3, 2, part, 2)]
    for number, source, output in ((first_block, down, concat), (first_block + 1, concat, final)):
        offset_out = half
        if number % 2:
            first_slice = output.slice(half, 0)
            stages.append(dense(f"{number}/conv_list.0/conv/Conv", source, first_slice, 1))
            source = first_slice
        for idx, c in enumerate((half // 2, half // 4, half // 4), start=1):
            out = output.slice(c, offset_out)
            stages.append(dense(f"{number}/conv_list.{idx}/conv/Conv", source, out, 3))
            offset_out += c
            source = out
    return stages, offset


HIGH_STEM = Surface("work", dpp_neck.STEM_OFFSET, dpp_neck.STEM, dpp_neck.STEM[2], halo=0)
HIGH_FEATURES = {name: Surface(name, 0, shape, shape[2]) for name, shape in
                 (("high8", HIGH8), ("high16", HIGH16), ("high32", HIGH32))}
TAIL, TAIL_SIZE = block_pair(6, HIGH_FEATURES["high16"], HIGH_FEATURES["high32"], dpp_neck.SOURCE_SIZE)


def all_stages():
    offset = dpp_neck.SOURCE_SIZE
    source = HIGH_STEM
    stages = []
    for first, key in ((2, "high8"), (4, "high16"), (6, "high32")):
        output = HIGH_FEATURES[key]
        operations, offset = block_pair(first, source, output, offset)
        stages.extend(operations)
        source = output
    return stages, offset


ALL, ALL_SIZE = all_stages()
STEM0_OFFSET = ALL_SIZE
STEM0_FRAME = (*HIGH_FRAME[:2], 40)
WITH_STEM0_SIZE = STEM0_OFFSET + prod(STEM0_FRAME)
FULL_WEIGHTS = HERE / "backbone-all-weights.npz"
WIDER_POINTWISE_WEIGHTS = HERE / "backbone-wider-pointwise-weights.npz"


def wider_pointwise(stages):
    return [replace(s, part=s.part * 2) if s.kind == "dense" and s.kernel == 1
            and s.columns >= 2 and s.part < 32 else s for s in stages]


def widen_pointwise_projection(stages, weights, key):
    index, = [i for i, stage in enumerate(stages) if stage.key == key]
    stage = stages[index]
    widened, = wider_pointwise([stage])
    if widened == stage:
        return stages, weights

    packed = weights.copy()
    prefix = f"{stage.key}_"
    panels = [packed.pop(f"{prefix}{part}") for part in range(stage.dst.channels // stage.part)]
    # Each group needs a guard only after its last packed panel.
    for part, (first, second) in enumerate(zip(panels[::2], panels[1::2], strict=True)):
        packed[f"{prefix}{part}"] = np.concatenate((first[:-POINTWISE_STREAM_GUARD_WORDS], second))
    return [*stages[:index], widened, *stages[index + 1:]], packed


def wider_reduce(stages):
    return [replace(s, block=7) if s.kind in ("dw", "avg") else s for s in stages]


def fused_downsample(stages):
    # The downsample and the concat immediately follow one another in the work BO.
    # Interleave their pixels so one shim scatter can write both outputs.
    aliases = {}
    plan = []
    for index, stage in enumerate(stages):
        if stage.kind == "dw":
            average = stages[index + 1]
            down, concat = stage.dst, average.dst
            if (average.kind != "avg" or average.src != stage.src or average.part != stage.part
                    or average.block != stage.block or down.frame != concat.frame[:2] + (concat.channels,)
                    or down.offset + prod(down.frame) != concat.offset or concat.pitch != 2 * down.pitch):
                raise ValueError(f"Incompatible stride-2 outputs for {stage.key}")
            frame = (*down.frame[:2], down.pitch + concat.pitch)
            aliases[down.offset] = (down.offset, frame, 0)
            aliases[concat.offset] = (down.offset, frame, down.pitch)
            plan.append(replace(stage, kind="downsample"))
        elif stage.kind != "avg":
            plan.append(stage)

    def relocate(surface):
        location = aliases.get(surface.offset) if surface.owner == "work" else None
        if location is None:
            return surface
        offset, frame, start = location
        return replace(surface, offset=offset, frame=frame, start=start + surface.start)

    return [replace(stage, src=relocate(stage.src), dst=relocate(stage.dst)) for stage in plan]


def fused_projection(stages, blocks, *, cache_rows=False, row_dma=False, packed_reduce=False):
    selected = set(blocks)
    plan = []
    for stage in stages:
        if stage.kind == "downsample" and int(stage.key.split("/")[0]) in selected:
            producer = plan.pop()
            if (producer.kind != "dense" or producer.kernel != 1 or producer.dst != stage.src
                    or producer.part not in (8, 16) or stage.block != 7 or producer.src.halo != 1):
                raise ValueError(f"Incompatible pointwise producer for {stage.key}")
            stage = replace(stage, kind="pwdown", src=producer.src, part=producer.part,
                            producer_key=producer.key, cache_projection_rows=cache_rows, project_row_dma=row_dma,
                            packed_projection_reduce=packed_reduce)
        plan.append(stage)
    return plan


def projection_weights(stage, packed, dw):
    panels = np.concatenate([part.reshape(10, -1) for part in dw[stage.key]], axis=1)
    assert panels.shape == (10, stage.dst.channels)
    def reduction(offset):
        data = panels[:, offset:offset + stage.part]
        if stage.packed_projection_reduce:
            return np.tile(data, (1, 32 // stage.part))
        return np.pad(data, ((0, 0), (0, 32 - stage.part)))

    return [np.concatenate((packed[f"{stage.producer_key}_{index}"], reduction(offset).ravel()))
            for index, offset in enumerate(range(0, stage.dst.channels, stage.part))]


def streamed(stages, *, resident=False):
    return [replace(s, block=7, stream_rows=True, resident_rows=resident) if s.kind == "dense" and s.kernel == 3
            and s.src.channels == 512 else s for s in stages]


def coefficients(stages):
    graph = onnx.load(HERE.parent / "mean-only.onnx").graph
    nodes = {n.name: n for n in graph.node}
    initializers = {w.name: numpy_helper.to_array(w) for w in graph.initializer}
    result, dw = {}, {}
    for stage in stages:
        node = nodes[f"/backbone/features.{stage.key}"]
        if stage.kind == "avg":
            continue
        w, b = [initializers[k] for k in node.input[1:]]
        out_ch, in_ch, k = stage.dst.channels, stage.src.channels, stage.kernel
        if stage.kind == "dw":
            if w.shape != (out_ch, 1, 3, 3):
                raise ValueError(stage.key)
            dw[stage.key] = [np.concatenate((w[start:start+stage.part].reshape(stage.part, 9).T.ravel(),
                                            b[start:start+stage.part])).astype(ml_dtypes.bfloat16).view(np.uint16)
                             for start in range(0, out_ch, stage.part)]
        else:
            if w.shape != (out_ch, in_ch, k, k):
                raise ValueError(stage.key)
            values = w.reshape(out_ch // 8, 8, in_ch // 8, 8, k, k)
            panels = values.transpose(0, 4, 5, 2, 1, 3).reshape(out_ch // 8, -1)
            bias = np.tile(b.reshape(-1, 8), (1, 8))
            result[stage.key + "_"] = np.concatenate((bias, panels), axis=1).astype(ml_dtypes.bfloat16).view(np.uint16)
    return result, dw


def pack_weights(stages, archive):
    pw, _ = coefficients(stages)
    parts = {s.key + "_": s.dst.channels // s.part for s in stages if s.kind == "dense"}
    packed = pack_pointwise(pw, parts, 64, "mlff8_front_pack.o")
    np.savez(archive, **packed, source_sha256=packed_source_digest([m.ravel() for m in pw.values()]))


def load_weights(stages=TAIL, archive=WEIGHT_FILE):
    p, dw = coefficients(stages)
    with np.load(archive, allow_pickle=False) as f:
        if f["source_sha256"].item() != packed_source_digest([m.ravel() for m in p.values()]):
            raise ValueError("Stale STDC weights")
        return {k: f[k] for k in f.files if k != "source_sha256"}, dw


def build(stages, *, trace=False):
    cxx = Path(os.environ["PEANO_INSTALL_DIR"]) / "bin/clang++"
    include = Path(os.environ["MLIR_AIE_INSTALL_DIR"]) / "include"
    base = [str(cxx), "-std=c++20", "-O2", "-D__AIE_API_AIE_ADF_HPP__",
            "-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16", "--target=aie2p-none-unknown-elf", f"-I{include}",
            "--system-header-prefix=aie_api/", "-Wno-attributes", "-fno-fast-math",
            "-ffunction-sections", "-fdata-sections", "-fstack-size-section"]
    if trace:
        stages = [s for s in stages if s.key == "7/conv_list.1/conv/Conv"]
    for spec in {s.symbol: s for s in stages}.values():
        if spec.kind == "pwdown":
            path = "backbone_pointwise_downsample.cc"
        else:
            path = "backbone_dense.cc" if spec.kind == "dense" else "backbone_reduce.cc"
        flags = [f"-DPP_NAME={spec.symbol}", f"-DPP_INPUT={spec.src.channels}", f"-DPP_OUTPUT={spec.part}",
                 f"-DPP_PIXELS={spec.block}", f"-DPP_KERNEL_SIZE={spec.kernel}",
                 f"-DPP_AVERAGE={int(spec.kind == 'avg')}", f"-DPP_FUSED_REDUCE={int(spec.kind == 'downsample')}"]
        if spec.packed_projection_reduce:
            flags.append("-DPP_PACKED_PROJECT_REDUCE=1")
        if spec.project_row_dma:
            flags.append("-DPP_PROJECT_ROW_DMA=1")
        elif spec.cache_projection_rows:
            flags.append("-DPP_REUSE_PROJECT_ROWS=1")
        if spec.stream_rows:
            flags.extend(("-DPP_STREAM_ROWS", f"-DPP_STREAM_NAME={spec.symbol}", "-UPP_NAME", "-DPP_NAME=unused_dense"))
        if spec.resident_rows:
            flags.extend(("-DPP_RESIDENT_ROWS=1", f"-DPP_ROW_ROOM={CORE_LOCAL_LOCK_BASE + RESIDENT_ROW_ROOM}",
                          f"-DPP_ROW_READY={CORE_LOCAL_LOCK_BASE + RESIDENT_ROW_READY}"))
        if trace:
            flags.append("-DPP_BACKBONE_TRACE")
        ending = "_trace.o" if trace else ".o"
        subprocess.run([*base, *flags, "-c", path, "-o", spec.symbol + ending], cwd=HERE, check=True)


def compute_dense(src, ready, room, dst, free, done, weight, kernel, rows, patches, weights_ready=None):
    if weights_ready is not None:
        weights_ready.acquire()
    for _ in range_(rows * patches):
        ready.acquire()
        free.acquire()
        kernel(src, dst, weight)
        room.release()
        done.release()


def compute_streamed(src, ready, room, dst, free, done, weight, kernel, rows, patches, accum):
    for _ in range_(rows * patches):
        free.acquire()
        for row in range_(3):
            ready.acquire()
            kernel(src, dst, weight, accum, arith.index_cast(IntegerType.get_signless(32), row))
            room.release()
        done.release()


def compute_streamed_ping_pong(first, ready, room, dst, free, done, weight, kernel,
                               rows, patches, accum, second):
    def row(source, index):
        ready.acquire()
        kernel(source, dst, weight, accum, arith.constant(IntegerType.get_signless(32), index))
        room.release()

    def patch(even, odd):
        free.acquire()
        row(even, 0)
        row(odd, 1)
        row(even, 2)
        done.release()

    if rows * patches % 2:
        raise ValueError("Streamed ping-pong requires an even number of patches")
    for _ in range_(rows * patches // 2):
        patch(first, second)
        patch(second, first)


def compute_resident_rows(first, second, dst, free, done, weight, kernel, rows, patches, weights_ready):
    if weights_ready is not None:
        weights_ready.acquire()
    if rows * patches % 2:
        raise ValueError("The resident row ring requires an even number of windows")
    for _ in range_(rows * patches // 2):
        free.acquire()
        kernel(first, second, dst, weight)
        done.release()
        free.acquire()
        kernel(second, first, dst, weight)
        done.release()


def compute_reduce(src, ready, room, dst, free, done, weight, kernel, begin, end, patches, block, group):
    ty = IntegerType.get_signless(32)
    for y in range_(begin, end):
        for x in range_(0, patches * block, block):
            ready.acquire()
            free.acquire()
            kernel(src, dst, weight, arith.index_cast(ty, y), arith.index_cast(ty, x), group)
            room.release()
            done.release()


def compute_fused_rows(src, ready, room, dst, free, done, weight, kernel, begin, end, patches, block, cache):
    ty = IntegerType.get_signless(32)
    for y in range_(begin, end):
        for x in range_(0, patches * block, block):
            ready.acquire()
            free.acquire()
            kernel(src, dst, weight, arith.index_cast(ty, y), arith.index_cast(ty, x), begin, cache)
            room.release()
            done.release()


def compute_row_dma(src, ready, room, dst, free, done, weight, project, reduce, begin, end,
                    patches, block, region_rows, cache, weights_ready=None):
    if weights_ready is not None:
        weights_ready.acquire()
    ty = IntegerType.get_signless(32)

    def process_row(y, top):
        row = arith.index_cast(ty, y)
        for x in range_(0, patches * block, block):
            column = arith.index_cast(ty, x)
            for slot in range(0 if top else 1, 3):
                ready.acquire()
                project(src, cache, weight, row, column, slot)
                room.release()
            free.acquire()
            reduce(cache, dst, weight, row, column)
            done.release()

    for y in range_(begin, end, region_rows):
        process_row(y, True)
        for delta in range_(1, region_rows):
            process_row(arith.addi(y, delta), False)


def words(size):
    return np.ndarray[(size,), np.dtype[np.uint32]]


def weight_panels(stage, packed, dw):
    if stage.kind == "dense":
        return [packed[f"{stage.key}_{part}"] for part in range(stage.dst.channels // stage.part)]
    if stage.kind == "pwdown":
        return projection_weights(stage, packed, dw)
    if stage.kind in ("dw", "downsample"):
        return dw[stage.key]
    return [np.zeros(32, dtype=np.uint16)] * (stage.dst.channels // stage.part)


def weight_dma_payload(stages, params, start, mode):
    offsets, chunks = {}, []
    for stage in stages:
        selected = stage.resident_rows or (mode == "all" and (stage.kind == "dense" or stage.project_row_dma))
        if selected:
            offsets[stage.key] = start
            panels = weight_panels(stage, *params)
            start += sum(panel.size for panel in panels)
            chunks.extend(panels)
    return offsets, np.concatenate(chunks)


def make_schedule(source, target, stage, sizes, weights, *, reuse_stripe=False, prefetch_rows=False, share_weights=False, interleave_weights=False, weight_source=None, weight_offset=0, weight_multicast=False, first_column=0, column_budget=8):
    c_in, k, block, stride = stage.src.channels, stage.kernel, stage.block, stage.stride
    width, height = stage.dst.width, stage.dst.height
    prefetch_rows = stage.stream_rows and (prefetch_rows or stage.resident_rows)
    spatial = min(column_budget // stage.columns, height)
    share_weights = share_weights and stage.kind in ("dense", "pwdown") and spatial > 1
    interleave_weights = share_weights and interleave_weights and stage.columns > 1
    share_weights = share_weights and (stage.columns == 1 or interleave_weights)
    weight_buffers = {}
    if not spatial or height % spatial:
        raise ValueError(f"Uneven blocks for {stage.key}")
    rows = height // spatial
    patches = width // block
    reuse_stripe = reuse_stripe and k == 3 and rows > 1
    rows_per_fill = rows if reuse_stripe else 1
    span = stage.src.width + (2 if k == 3 else 0)
    window = stride * (block - 1) + k
    px = c_in // 2
    step = px + 1 if window * px > 1023 else px
    params = weight_panels(stage, *weights)
    if stage.kind == "pwdown":
        # A full high-resolution region can exceed one 512 KiB MemTile.
        reserved = LANES * params[0].nbytes if weight_source is not None else 0
        limit = (512 * 1024 - 8192 - reserved) // 4
        rows_per_fill = next(n for n in range(rows_per_fill, 0, -1)
                             if rows % n == 0 and (k + (n - 1) * stride) * span * step <= limit)
    span_rows = k + (rows_per_fill - 1) * stride
    input_size = (1 if stage.stream_rows or stage.project_row_dma else k) * window * c_in
    sides = 2 if stage.kind in ("downsample", "pwdown") else 1
    result_words = stage.part * block * sides // 2
    column_width = LANES * stage.part
    pixel_words = sides * column_width // 2
    bank_words = block * pixel_words
    cache_size = (3 if stage.project_row_dma else 2) * patches * window * stage.part
    prefix = stage.key.split("/")[0] + "_" + stage.key.split("/")[1].replace(".", "_")
    sig = [tensor(input_size), tensor(result_words * 2), tensor(len(params[0]))]
    if stage.resident_rows:
        sig.insert(0, tensor(input_size))
    elif stage.stream_rows:
        sig.extend((np.ndarray[(64,), np.dtype[np.float32]], np.int32))
    elif stage.kind != "dense":
        sig.extend((np.int32, np.int32, np.int32))
    object_path = str(HERE / (stage.symbol + ".o"))
    if stage.project_row_dma:
        sig[1] = tensor(cache_size)
        finalize = Kernel(stage.symbol + "_finish", object_path,
                          [tensor(cache_size), tensor(result_words * 2), tensor(len(params[0])), np.int32, np.int32])
    elif stage.cache_projection_rows:
        sig.append(tensor(cache_size))
    kernel = Kernel(stage.symbol, object_path, sig)
    ingress, egress, routes, programs, workers = [], [], [], [], []
    weight_ingress = []
    if weight_source is not None and (len(params[0]) % 2 or len(params) != LANES * stage.columns):
        raise ValueError("Weight DMA requires complete columns of even-length panels")
    def cluster_columns(cluster):
        if interleave_weights:
            start = first_column + cluster
            return range(start, start + spatial * stage.columns, spatial)
        first = first_column + cluster * stage.columns
        return range(first, first + stage.columns)

    owner_step = 2 if share_weights else 1
    tile_groups = [[[Tile(col, lane + 2) for lane in range(LANES)] for col in cluster_columns(cluster)]
                   for cluster in range(spatial)]
    weight_channels = {}
    for cluster in range(spatial):
        cols = cluster_columns(cluster)
        weight_owner = cluster - cluster % owner_step
        receive_weights = weight_source is not None and cluster == weight_owner
        upload_weights = receive_weights and (not weight_multicast or cluster == 0)
        shims = [Tile(c, 0, tile_type=AIETileType.ShimNOCTile) for c in cols]
        memory = [Tile(c, 1) for c in cols]
        tiles = tile_groups[cluster]
        edge = memory[0]
        bridge = Flow(shims[0], edge, src_channel=0, dst_channel=4, shim_symbol=f"{prefix}_src_{cluster}")
        feed = Flow(edge, sum(tiles, []), src_channel=0, dst_channel=0)
        ingress.append(bridge)
        routes.extend((bridge, feed))
        span_words = span * step
        total = span_rows * span_words
        stripe = Buffer(words(total), tile=edge, name=f"{prefix}_stripe_{cluster}")
        available, loaded, neutral = Lock(edge, init=1), Lock(edge), Lock(edge)
        store = TensorAccessPattern((1, total), 0, [1, span_rows, span, px], [0, span_words, step, 1])
        input_channels = [DmaChannel(DMAChannelDir.S2MM, bridge.endpoint(edge), [
            Bd(stripe, tap=store, acquires=[Acquire(available)], releases=[Release(loaded)])
        ])]
        send = []
        for row in range(rows_per_fill):
            skip = int(stage.project_row_dma and row > 0)
            needed = k - skip
            descriptors = min(patches, 131071 // (needed * window * px))
            for n in range(0, patches, descriptors):
                valid = min(descriptors, patches - n)
                change_x = stride * block * step
                tap = TensorAccessPattern((1, total), (row * stride + skip) * span_words + n * change_x,
                                          [valid, needed, window, px], [change_x, span_words, step, 1])
                first = row == 0 and n == 0
                last = row + 1 == rows_per_fill and n + valid == patches
                acquire = Acquire(loaded) if first else Acquire(neutral, 0, greater_equal=False)
                release = Release(available) if last else Release(neutral, 0)
                send.append(Bd(stripe, tap=tap, acquires=[acquire], releases=[release]))
        input_channels.append(DmaChannel(DMAChannelDir.MM2S, feed.endpoint(edge), send))
        for j, (mem, shim, grid) in enumerate(zip(memory, shims, tiles)):
            scratch = Buffer(words(bank_words), tile=mem, name=f"{prefix}_group_{cluster}_{j}")
            ready_all, empty_signal = Lock(mem), Lock(mem)
            drain = Flow(mem, shim, src_channel=5, dst_channel=0, shim_symbol=f"{prefix}_out_{cluster}_{j}")
            egress.append((drain, cluster * rows, j))
            routes.append(drain)
            receipts, closing, first_side = [], [], []
            if upload_weights:
                panel_words = len(params[0]) // 2
                weight_staging = Buffer(words(LANES * panel_words), tile=mem,
                                        name=f"{prefix}_parameters_{cluster}_{j}")
                weights_arrived = Lock(mem)
                upload = Flow(shim, mem, src_channel=1, dst_channel=5,
                              shim_symbol=f"{prefix}_upload_{cluster}_{j}")
                weight_ingress.append((upload, j))
                routes.append(upload)
                receipts.append(DmaChannel(DMAChannelDir.S2MM, upload.endpoint(mem), [
                    Bd(weight_staging, acquires=[Acquire(empty_signal, 0, greater_equal=False)],
                       releases=[Release(weights_arrived, LANES)])
                ]))
            for lane, tile in enumerate(grid):
                part = j * LANES + lane
                window_data = Buffer(tensor(input_size), tile=tile, name=f"{prefix}_data_{cluster}_{part}")
                inputs = [window_data]
                if prefetch_rows:
                    inputs.append(Buffer(tensor(input_size), tile=tile, name=f"{prefix}_next_{cluster}_{part}"))
                blank = Lock(tile, RESIDENT_ROW_ROOM if stage.resident_rows else None, init=len(inputs))
                present = Lock(tile, RESIDENT_ROW_READY if stage.resident_rows else None)
                output = Buffer(tensor(result_words * 2), tile=tile, name=f"{prefix}_result_{cluster}_{part}")
                output_free, done = Lock(tile, init=1), Lock(tile)
                write = Flow(tile, mem, src_channel=0, dst_channel=lane)
                routes.append(write)
                tile_dma = []
                weight_key = (weight_owner, part)
                if receive_weights:
                    weight_ready, weight_neutral = Lock(tile), Lock(tile)
                    weight_buffer = Buffer(tensor(len(params[part])), tile=tile,
                                           name=f"{prefix}_weight_{weight_owner}_{part}")
                    weight_buffers[weight_key] = (weight_buffer, weight_ready)
                    if upload_weights:
                        if weight_multicast:
                            destinations = [tile_groups[group][j][lane]
                                            for group in range(0, spatial, owner_step)]
                        else:
                            destinations = [tile]
                        delivery = Flow(mem, destinations, src_channel=lane + 1, dst_channel=1)
                        weight_channels[part] = delivery
                        routes.append(delivery)
                        tap = TensorAccessPattern((1, LANES * panel_words), lane * panel_words,
                                                  [1, 1, 1, panel_words], [0, 0, 0, 1])
                        receipts.append(DmaChannel(DMAChannelDir.MM2S, delivery.endpoint(mem), [
                            Bd(weight_staging, tap=tap, acquires=[Acquire(weights_arrived)],
                               releases=[Release(empty_signal, 0)])
                        ]))
                    delivery = weight_channels[part]
                    tile_dma.append(DmaChannel(DMAChannelDir.S2MM, delivery.endpoint(tile), [
                        Bd(weight_buffer, acquires=[Acquire(weight_neutral, 0, greater_equal=False)],
                           releases=[Release(weight_ready, 2 if share_weights else 1)])
                    ]))
                programs.append(TileDma(tile, [
                    *tile_dma,
                    DmaChannel(DMAChannelDir.S2MM, feed.endpoint(tile), [
                        Bd(buf, acquires=[Acquire(blank)], releases=[Release(present)]) for buf in inputs
                    ]),
                    DmaChannel(DMAChannelDir.MM2S, write.endpoint(tile), [
                        Bd(output, acquires=[Acquire(done)], releases=[Release(output_free)])
                    ]),
                ]))
                room = Lock(mem, init=1)
                point = lane * stage.part // 2
                tap = TensorAccessPattern((1, bank_words), point, [1, block, sides, stage.part // 2],
                                          [0, pixel_words, column_width // 2, 1])
                receipts.append(DmaChannel(DMAChannelDir.S2MM, write.endpoint(mem), [
                    Bd(scratch, tap=tap, acquires=[Acquire(room)], releases=[Release(ready_all)])
                ]))
                last = (block - 1) * pixel_words + point
                acquire_end = Acquire(empty_signal, 0, greater_equal=False)
                if sides == 2:
                    tap = TensorAccessPattern((1, bank_words), last, [1, 1, 1, stage.part // 2], [0, 0, 0, 1])
                    first_side.append(Bd(scratch, tap=tap, acquires=[acquire_end], releases=[Release(empty_signal, 0)]))
                    last += column_width // 2
                tap = TensorAccessPattern((1, bank_words), last, [1, 1, 1, stage.part // 2], [0, 0, 0, 1])
                closing.append(Bd(scratch, tap=tap, acquires=[Acquire(empty_signal, 0, greater_equal=False)],
                                  releases=[Release(room)]))
                if weight_key not in weight_buffers:
                    weight_buffers[weight_key] = (Buffer(
                        initial_value=params[part], tile=tile, name=f"{prefix}_weight_{weight_owner}_{part}"), None)
                wbuf, weight_ready = weight_buffers[weight_key]
                args = [window_data, present, blank, output, output_free, done, wbuf, kernel]
                if stage.resident_rows:
                    fn = compute_resident_rows
                    args = [window_data, inputs[1], output, output_free, done, wbuf, kernel, rows, patches, weight_ready]
                elif stage.stream_rows:
                    fn = compute_streamed
                    accum = Buffer(np.ndarray[(64,), np.dtype[np.float32]], tile=tile, name=f"{prefix}_acc_{cluster}_{part}")
                    args.extend((rows, patches, accum))
                    if prefetch_rows:
                        fn = compute_streamed_ping_pong
                        args.append(inputs[1])
                elif stage.kind == "dense":
                    fn = compute_dense
                    args.extend((rows, patches, weight_ready))
                else:
                    region = (cluster * rows, (cluster + 1) * rows, patches, block)
                    if stage.project_row_dma:
                        fn = compute_row_dma
                        args.extend((finalize, *region, rows_per_fill))
                        args.append(Buffer(tensor(cache_size), tile=tile, name=f"{prefix}_cache_{cluster}_{part}"))
                        args.append(weight_ready)
                    elif stage.cache_projection_rows:
                        args.extend(region)
                        fn = compute_fused_rows
                        args.append(Buffer(tensor(cache_size), tile=tile, name=f"{prefix}_cache_{cluster}_{part}"))
                    else:
                        fn = compute_reduce
                        args.extend((*region, part))
                stack = 4096 if stage.kind == "pwdown" else 2048
                workers.append(Worker(fn, args, tile=tile, stack_size=stack, name=f"{prefix}_worker_{cluster}_{part}"))
            first_tap = TensorAccessPattern((1, bank_words), 0, [1, 1, 1, (block - 1) * pixel_words],
                                            [0, 0, 0, 1])
            send_head = Bd(scratch, tap=first_tap, acquires=[Acquire(ready_all, LANES)],
                           releases=[Release(empty_signal, 0)])
            receipts.append(DmaChannel(DMAChannelDir.MM2S, drain.endpoint(mem), [send_head, *first_side, *closing]))
            programs.append(TileDma(mem, [*input_channels, *receipts] if j == 0 else receipts))

    src, dst = stage.src, stage.dst
    if k == 3 and src.halo != 1:
        raise ValueError(f"{stage.key} needs a source halo")

    def transfer(src_buffer, dst_buffer, weight_buffer, ports):
        tasks = TaskGroup()
        for i, (_, y, col) in enumerate(egress):
            base = dst.offset + (y + dst.halo) * dst.row + dst.halo * dst.pitch + dst.start + col * column_width
            if sides == 2:
                tap = TensorAccessPattern((1, sizes[dst.owner]), base, [rows, width, 2, column_width],
                                          [dst.row, dst.pitch, dst.channels, 1])
            else:
                tap = TensorAccessPattern((1, sizes[dst.owner]), base, [1, rows, width, column_width],
                                          [0, dst.row, dst.pitch, 1])
            ports[spatial + i].drain(dst_buffer, tap=tap, group=tasks, wait=True)
        inset = src.halo if k == 1 else 0
        for i in range(spatial):
            base = src.offset + (i * rows * stride + inset) * src.row + inset * src.pitch + src.start
            read = TensorAccessPattern((1, sizes[src.owner]), base, [rows // rows_per_fill, span_rows, span, c_in],
                                       [rows_per_fill * stride * src.row, src.row, src.pitch, 1])
            ports[i].fill(src_buffer, tap=read, group=tasks)
        if weight_buffer is not None:
            count = LANES * len(params[0])
            for (_, j), port in zip(weight_ingress, ports[spatial + len(egress):], strict=True):
                tap = TensorAccessPattern((1, sizes["work"]), weight_offset + j * count,
                                          [1, 1, 1, count], [0, 0, 0, 1])
                port.fill(weight_buffer, tap=tap, group=tasks)
        tasks.finish()

    def sequence(src_buffer, dst_buffer, *ports):
        transfer(src_buffer, dst_buffer, None, ports)

    def sequence_dma(src_buffer, dst_buffer, weight_buffer, *ports):
        transfer(src_buffer, dst_buffer, weight_buffer, ports)

    runtime_ports = [*ingress, *(item[0] for item in egress), *(item[0] for item in weight_ingress)]
    runtime_args = [source, target] if weight_source is None else [source, target, weight_source]
    callback = sequence if weight_source is None else sequence_dma
    runtime = Runtime(callback, [*runtime_args, *runtime_ports],
                      name=f"stdc_{prefix}", implicit_configure=False)
    for route in routes:
        runtime.add_flow(route)
    for dma in programs:
        runtime.add_tile_dma(dma)
    return runtime, workers, callback


def process_stem(source, ready, room, out, kernel, y, width, block, *weights):
    ty = IntegerType.get_signless(32)
    for x in range_(0, width, block):
        ready.acquire()
        target = out.acquire(1)
        kernel(source, target, y, arith.index_cast(ty, x), *weights)
        room.release()
        out.release(1)


def make_stem_configuration(rgb, data, *, shared_stem=False):
    spec = mlff4_front.STEM_HIGH
    height, width, channels = dpp_neck.STEM
    block, rows = mlff4_front.BLOCK, mlff4_front.ROWS
    patch_count = width // block
    stripe_count = height // (rows * LANES)
    point_count = rows * block * channels
    params = mlff4_front.backbone_weights()
    routes, dmas, workers, inputs, outputs = [], [], [], [], []
    kernel = Kernel("ppmatting_stdc_stem", str(HERE / "mlff4_front.o"),
                     [tensor(spec.input_rows * spec.input_width * spec.step), tensor(point_count),
                      np.int32, np.int32, *(tensor(len(item)) for item in params)])
    for col in range(stripe_count):
        shim = Tile(col, 0, tile_type=AIETileType.ShimNOCTile)
        mem = Tile(col, 1)
        tiles = [Tile(col, lane + 2) for lane in range(LANES)]
        span = ((patch_count - 1) * spec.step_x + spec.input_width) * spec.step
        ingress, paths, programs, slots = make_strip_ingress(
            shim, mem, tiles, name=f"stdc_stem_{col}", stride=span, window_height=spec.input_rows,
            window_width=spec.input_width * spec.step, y_step=spec.step_y, x_step=spec.step_x * spec.step,
            windows=patch_count,
        )
        routes.extend(paths)
        dmas.extend(programs)
        inputs.append(ingress)
        result = ObjectFifo(tensor(LANES * point_count), depth=2, name=f"stdc_stem_out_{col}")
        producers = result.prod().join([lane * point_count for lane in range(LANES)], tile=mem,
                                       obj_types=[tensor(point_count)] * LANES)
        groups = [[Buffer(initial_value=a, tile=home, name=f"stdc_stem_weights_{col}_{left}_{i}")
                   for i, (a, home) in enumerate(zip(params, (tiles[left], tiles[left], tiles[left + 1])))]
                  for left in range(0, LANES, 2)]
        for lane, tile in enumerate(tiles):
            weights = groups[lane // 2]
            y = (col * LANES + lane) * rows
            args = [*slots[lane], producers[lane].prod(), kernel, y, width, block, *weights]
            workers.append(Worker(process_stem, args, tile=tile, stack_size=17024, name=f"stdc_stem_{col}_{lane}"))
        outputs.append(result.cons(tile=shim))

    def sequence(source, destination, *ports):
        tasks = TaskGroup()
        for col in range(stripe_count):
            offset = spec.offset + col * LANES * spec.step_y * spec.stride
            span = ((patch_count - 1) * spec.step_x + spec.input_width) * spec.step
            take = TensorAccessPattern((1, LOW_SIZE + STEM_RGB_SIZE), offset,
                                      [1, 1, spec.input_rows + (LANES - 1) * spec.step_y, span],
                                      [0, 0, spec.stride, 1])
            pitch = mlff4_front.HIGH[1] if shared_stem else width
            base = (pitch + 1) * channels if shared_stem else dpp_neck.STEM_OFFSET
            volume = mlff4_front.FEATURE_INPUT if shared_stem else ALL_SIZE
            start = base + col * LANES * rows * pitch * channels
            scatter = TensorAccessPattern((1, volume), start, [patch_count, LANES * rows, block, channels],
                                         [block * channels, pitch * channels, channels, 1])
            ports[stripe_count + col].drain(destination, tap=scatter, group=tasks, wait=True)
            ports[col].fill(source, tap=take, group=tasks)
        tasks.finish()

    runtime = Runtime(sequence, [rgb, data, *inputs, *outputs], name="stdc_stem", implicit_configure=False)
    for route in routes:
        runtime.add_flow(route)
    for dma in dmas:
        runtime.add_tile_dma(dma)
    return DeviceConfiguration("stdc_stem_cfg", iron.get_current_device(), workers=workers, runtimes=[runtime]), runtime


def process_dual_stem(source, ready, room, out, free, done, kernel, y, width, block,
                      left_ready, right_ready, *weights):
    if left_ready is not None:
        left_ready.acquire()
        right_ready.acquire()
    ty = IntegerType.get_signless(32)
    for x in range_(0, width, block):
        ready.acquire()
        free.acquire()
        kernel(source, out, y, arith.index_cast(ty, x), *weights)
        room.release()
        done.release()


def dual_stem_weights(project):
    params = list(mlff4_front.backbone_weights())
    if project:
        params.append(pointwise_parameters()[:STEM_PROJECT_WORDS])
    return params


def make_dual_stem_configuration(rgb, features, work, *, project=False, weight_offset=None, weight_volume=0):
    spec = mlff4_front.STEM_HIGH
    height, width, channels = dpp_neck.STEM
    block, rows = mlff4_front.BLOCK, mlff4_front.ROWS
    patch_count = width // block
    stripe_count = height // (rows * LANES)
    stem1_words = rows * block * channels
    stem0_words = 4 * rows * block * STEM0_FRAME[2]
    combined = stem0_words + stem1_words
    params = dual_stem_weights(project)
    routes, programs, workers, inputs, first_outputs, second_outputs = [], [], [], [], [], []
    symbol = "ppmatting_stdc_stem_projected0" if project else "ppmatting_stdc_stem_shared0"
    kernel = Kernel(symbol, str(HERE / "mlff4_front.o"),
                     [tensor(spec.input_rows * spec.input_width * spec.step), tensor(combined),
                      np.int32, np.int32, *(tensor(len(item)) for item in params)])
    span = ((patch_count - 1) * spec.step_x + spec.input_width) * spec.step
    shims = [Tile(col, 0, tile_type=AIETileType.ShimNOCTile) for col in range(stripe_count)]
    workers_by_column = [[Tile(col, lane + 2) for lane in range(LANES)] for col in range(stripe_count)]
    upload_routes, upload_regions = [], []
    if weight_offset is not None:
        for side, planes in enumerate((params[:2], params[2:])):
            shim = shims[stripe_count // 2 * side]
            consumers = [tile for lanes in workers_by_column for tile in lanes[side::2]]
            upload = Flow(shim, consumers, src_channel=1, dst_channel=1,
                          shim_symbol=f"stdc_stem_weights_{side}")
            count = sum(plane.size for plane in planes)
            upload_routes.append(upload)
            upload_regions.append((weight_offset, count))
            weight_offset += count
        routes.extend(upload_routes)

    for col, (shim, tiles) in enumerate(zip(shims, workers_by_column, strict=True)):
        mem = Tile(col, 1)
        ingress, paths, dmas, slots = make_strip_ingress(
            shim, mem, tiles, name=f"stdc_dual_stem_{col}", stride=span, window_height=spec.input_rows,
            window_width=spec.input_width * spec.step, y_step=spec.step_y, x_step=spec.step_x * spec.step,
            windows=patch_count,
        )
        routes.extend(paths)
        programs.extend(dmas)
        inputs.append(ingress)
        gather_size = LANES * combined // 2
        gather = Buffer(words(gather_size), tile=mem, name=f"stdc_stem_pair_{col}")
        first = Flow(mem, shim, src_channel=4, dst_channel=0, shim_symbol=f"stdc_stem1_out_{col}")
        second = Flow(mem, shim, src_channel=5, dst_channel=1, shim_symbol=f"stdc_stem0_out_{col}")
        routes.extend((first, second))
        first_outputs.append(first)
        second_outputs.append(second)
        groups = []
        for left in range(0, LANES, 2):
            weights, readiness = [], []
            for side, planes in enumerate((params[:2], params[2:])):
                tile = tiles[left + side]
                name = f"stdc_stem_pair_weights_{col}_{left}_{side}"
                if upload_routes:
                    buffers = [Buffer(tensor(param.size), tile=tile, name=f"{name}_{i}")
                               for i, param in enumerate(planes)]
                    neutral, ready = Lock(tile), Lock(tile)
                    descriptors = [
                        Bd(buffer, acquires=[Acquire(neutral, 0, greater_equal=False)],
                           releases=[Release(ready, 2) if i == len(buffers) - 1 else Release(neutral, 0)])
                        for i, buffer in enumerate(buffers)
                    ]
                    delivery = DmaChannel(DMAChannelDir.S2MM, upload_routes[side].endpoint(tile), descriptors)
                    dmas[left + side].add_channel(delivery)
                else:
                    buffers = [Buffer(initial_value=param, tile=tile, name=f"{name}_{i}")
                               for i, param in enumerate(planes)]
                    ready = None
                weights.extend(buffers)
                readiness.append(ready)
            groups.append((*readiness, *weights))
        receive, transfers = [], [[], []]
        for lane, tile in enumerate(tiles):
            out = Buffer(tensor(combined), tile=tile, name=f"stdc_stem_both_{col}_{lane}")
            free, done = Lock(tile, init=1), Lock(tile)
            link = Flow(tile, mem, src_channel=0, dst_channel=lane)
            routes.append(link)
            dmas[lane].add_channels([DmaChannel(DMAChannelDir.MM2S, link.endpoint(tile), [
                Bd(out, acquires=[Acquire(done)], releases=[Release(free)])
            ])])
            room, ready = Lock(mem, init=2), Lock(mem)
            base = lane * combined // 2
            packed = TensorAccessPattern((1, gather_size), base, [1, 1, 1, combined // 2], [0, 0, 0, 1])
            receive.append(DmaChannel(DMAChannelDir.S2MM, link.endpoint(mem), [
                Bd(gather, tap=packed, acquires=[Acquire(room, 2)], releases=[Release(ready, 2)])
            ]))
            for descriptors, (offset, n) in zip(transfers, ((base, stem1_words), (base + stem1_words // 2, stem0_words))):
                tap = TensorAccessPattern((1, gather_size), offset, [1, 1, 1, n // 2], [0, 0, 0, 1])
                descriptors.append(Bd(gather, tap=tap, acquires=[Acquire(ready)], releases=[Release(room)]))
            y = (col * LANES + lane) * rows
            args = [*slots[lane], out, free, done, kernel, y, width, block, *groups[lane // 2]]
            workers.append(Worker(process_dual_stem, args, tile=tile, stack_size=17024,
                                  name=f"stdc_dual_stem_{col}_{lane}"))
        dmas[-1].add_channels([*receive, *(DmaChannel(DMAChannelDir.MM2S, path.endpoint(mem), bds)
                                         for path, bds in zip((first, second), transfers))])

    def sequence(source, destination, high, *ports):
        tasks = TaskGroup()
        fill_panels(ports[3 * stripe_count:], upload_regions, high, weight_volume, tasks)
        for col in range(stripe_count):
            offset = spec.offset + col * LANES * spec.step_y * spec.stride
            take = TensorAccessPattern((1, LOW_SIZE + STEM_RGB_SIZE), offset,
                                      [1, 1, spec.input_rows + (LANES - 1) * spec.step_y, span],
                                      [0, 0, spec.stride, 1])
            pitch = mlff4_front.HIGH[1] * channels
            start = pitch + channels + col * LANES * rows * pitch
            o1 = TensorAccessPattern((1, mlff4_front.FEATURE_INPUT), start, [patch_count, LANES * rows, block, channels],
                                     [block * channels, pitch, channels, 1])
            ch = STEM0_FRAME[2]
            stride = STEM0_FRAME[1] * ch
            start = STEM0_OFFSET + (6 + col * LANES * rows * 2) * stride + 6 * ch
            o0 = TensorAccessPattern((1, WITH_STEM0_SIZE), start, [patch_count, LANES * rows * 2, block * 2, ch],
                                     [block * 2 * ch, stride, ch, 1])
            ports[stripe_count + col].drain(destination, tap=o1, group=tasks, wait=True)
            ports[stripe_count * 2 + col].drain(high, tap=o0, group=tasks, wait=True)
            ports[col].fill(source, tap=take, group=tasks)
        tasks.finish()

    runtime = Runtime(sequence, [rgb, features, work, *inputs, *first_outputs, *second_outputs, *upload_routes],
                      name="stdc_dual_stem", implicit_configure=False)
    for route in routes:
        runtime.add_flow(route)
    for program in programs:
        runtime.add_tile_dma(program)
    return DeviceConfiguration("stdc_dual_stem_cfg", iron.get_current_device(), workers=workers, runtimes=[runtime]), runtime


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--stream-rows", action="store_true")
    parser.add_argument("--resident-rows", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--wider-pointwise", action="store_true")
    parser.add_argument("--wider-reduce", action="store_true")
    parser.add_argument("--fuse-downsample", action="store_true")
    parser.add_argument("--fuse-projection-blocks", type=int, nargs="+", choices=(2, 4, 6), default=())
    rows = parser.add_mutually_exclusive_group()
    rows.add_argument("--cache-projection-rows", action="store_true")
    rows.add_argument("--project-row-dma", action="store_true")
    parser.add_argument("--packed-projection-reduce", action="store_true")
    args = parser.parse_args()
    if args.trace and not args.build:
        parser.error("Trace markers require an object build")
    stages, archive = (ALL, FULL_WEIGHTS) if args.all else (TAIL, WEIGHT_FILE)
    if args.wider_pointwise:
        if not args.all:
            parser.error("--wider-pointwise requires --all")
        stages, archive = wider_pointwise(stages), WIDER_POINTWISE_WEIGHTS
    if args.wider_reduce:
        stages = wider_reduce(stages)
    if args.fuse_downsample and not args.build:
        parser.error("Fused downsampling uses the existing weight archive")
    if args.fuse_downsample:
        stages = fused_downsample(stages)
    if args.fuse_projection_blocks:
        if not (args.all and args.build and args.fuse_downsample and args.wider_reduce):
            parser.error("--fuse-projection-blocks requires --all --build --fuse-downsample --wider-reduce")
        stem = Surface("features", 0, mlff4_front.HIGH, 64)
        stages = [replace(stages[0], src=stem), *stages[1:]]
        stages = fused_projection(stages, args.fuse_projection_blocks,
                                  cache_rows=args.cache_projection_rows, row_dma=args.project_row_dma,
                                  packed_reduce=args.packed_projection_reduce)
        stages = [stage for stage in stages if stage.kind == "pwdown"]
    if args.build:
        build(streamed(stages, resident=args.resident_rows) if args.stream_rows or args.resident_rows else stages, trace=args.trace)
    else:
        pack_weights(stages, archive)
