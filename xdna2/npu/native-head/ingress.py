"""Receive one DDR stripe once and gather projection patches in MemTile SRAM."""
from aie.dialects.aie import DMAChannelDir
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Acquire, Bd, Buffer, DmaChannel, Flow, Lock, Release, TileDma
import numpy as np

from design import tensor

ROWS_PER_STRIPE = 2
PATCHES_PER_STRIPE = 7


def stripe_ingress(shim, memory, cores, *, channels, width, rows, vertical_hop, horizontal_hop):
    """Construct the stripe input, tile-local buffers and all hardware DMA descriptors."""
    local_index = shim.col
    stem = f"stripe_{local_index}"
    stride = (width + (PATCHES_PER_STRIPE - 1) * horizontal_hop) * channels // 2
    top_count = (rows + (ROWS_PER_STRIPE - 1) * vertical_hop) * stride
    total = top_count + vertical_hop * stride
    host = Flow(shim, memory, src_channel=0, dst_channel=5, shim_symbol=f"{stem}_input")
    feeds = [Flow(memory, core, src_channel=4 + side, dst_channel=0)
             for side, core in enumerate(cores)]
    loading = Buffer(np.ndarray[(total,), np.dtype[np.uint32]], tile=memory, name=f"{stem}_resident")
    writable = Lock(memory, init=2, name=f"{stem}_available")
    tail_pass = Lock(memory, init=0, name=f"{stem}_continue")
    ready = [Lock(memory, name=f"{stem}_ready_{side}") for side in range(2)]
    flat = (1, total)
    top = TensorAccessPattern(flat, 0, [1, 1, 1, top_count], [0, 0, 0, 1])
    bottom = TensorAccessPattern(flat, top_count, [1, 1, 1, total - top_count], [0, 0, 0, 1])
    channels_at_memory = [
        DmaChannel(DMAChannelDir.S2MM, host.endpoint(memory), [
            Bd(loading, tap=top, acquires=[Acquire(writable, 2)], releases=[Release(ready[0])]),
            Bd(loading, tap=bottom, acquires=[Acquire(tail_pass, 0, greater_equal=False)], releases=[Release(ready[1])]),
        ])
    ]
    tile_buffers, programs = [], []
    for side, (core, feed, filled) in enumerate(zip(cores, feeds, ready)):
        offset = side * vertical_hop * stride
        width_words = width * channels // 2
        walk = (vertical_hop * stride, horizontal_hop * channels // 2, stride, 1)
        if ROWS_PER_STRIPE * PATCHES_PER_STRIPE * rows * width_words <= 131071:
            pattern = TensorAccessPattern(flat, offset,
                                          [ROWS_PER_STRIPE, PATCHES_PER_STRIPE, rows, width_words], walk)
            bds = [Bd(loading, tap=pattern, acquires=[Acquire(filled)], releases=[Release(writable)])]
        else:
            # Two BDs preserve the stripe in L2 until both halves have streamed.
            bds = []
            for band in range(ROWS_PER_STRIPE):
                pattern = TensorAccessPattern(flat, offset + band * walk[0],
                                              [1, PATCHES_PER_STRIPE, rows, width_words], walk)
                acquire = Acquire(filled) if band == 0 else Acquire(tail_pass, 0, greater_equal=False)
                release = Release(writable) if band == ROWS_PER_STRIPE - 1 else Release(tail_pass, 0)
                bds.append(Bd(loading, tap=pattern, acquires=[acquire], releases=[release]))
        channels_at_memory.append(DmaChannel(DMAChannelDir.MM2S, feed.endpoint(memory), bds))
        receive = Buffer(tensor(width * rows * channels), tile=core, name=f"{stem}_patch_{side}")
        free = Lock(core, init=1, name=f"{stem}_patch_free_{side}")
        full = Lock(core, name=f"{stem}_patch_full_{side}")
        tile_buffers.append((receive, free, full))
        programs.append(TileDma(core, [DmaChannel(DMAChannelDir.S2MM, feed.endpoint(core), [
            Bd(receive, acquires=[Acquire(free)], releases=[Release(full)])
        ])]))
    programs.append(TileDma(memory, channels_at_memory))
    return host, feeds, tile_buffers, programs
