"""Replay overlapping tile windows from a shared MemTile strip."""
from aie.dialects.aie import DMAChannelDir
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Acquire, Bd, Buffer, DmaChannel, Flow, Lock, Release, TileDma
import numpy as np

from design import tensor

MAX_MEMTILE_WORDS = 131071


def make_strip_ingress(shim, memory, tiles, *, name, stride, window_height,
                       window_width, y_step, x_step, windows, pixel_width=None, split_rows=0, peers=(), split_tiles=(), split_memory=None,
                       stripes_per_load=1):
    if stripes_per_load < 1:
        raise ValueError("At least one stripe must fit in each ingress transfer")
    if any(i % 2 for i in (stride, window_width, x_step)):
        raise ValueError("MemTile windows must be aligned to 32-bit words")
    lanes = len(tiles)
    if split_tiles and (not split_rows or not split_memory or peers or len(split_tiles) != lanes):
        raise ValueError("Each split DMA lane requires one buffer tile")
    if peers and len(peers) != lanes:
        raise ValueError("Each DMA lane requires exactly one peer")
    row_words = stride // 2
    window_words = window_width // 2
    if pixel_width is not None:
        if pixel_width % 2 or any(width % pixel_width for width in (stride, window_width, x_step)):
            raise ValueError("A padded strip must contain whole 32-bit aligned pixels")
        pixel_words = pixel_width // 2
        # The guard prevents the stream optimizer folding a wide row to one
        # DMA dimension with a count larger than the MemTile encoding allows.
        pixel_stride = pixel_words + 1
        strip_pixels = stride // pixel_width
        row_words = strip_pixels * pixel_stride
    # Adjacent stripes share the rows already retained in the MemTile.
    bank_height = window_height + (stripes_per_load * lanes - 1) * y_step
    size = bank_height * row_words
    bank = Buffer(np.ndarray[(size,), np.dtype[np.uint32]], tile=memory, name=f"{name}_stripe")
    sinks_per_lane = 2 if split_tiles else 1
    free, bypass = Lock(memory, init=lanes * sinks_per_lane), Lock(memory)
    ingress = Flow(shim, memory, src_channel=0, dst_channel=4, shim_symbol=f"{name}_in")
    routes = [ingress]
    programs, reads, inputs, peer_inputs = [], [], [], []
    split_reads, split_receivers = [], []
    write_groups = [[] for _ in range(stripes_per_load)]

    def skip():
        return Acquire(bypass, 0, greater_equal=False)

    for lane, tile in enumerate(tiles):
        sinks = [tile, peers[lane]] if peers else tile
        link = Flow(memory, sinks, src_channel=lane, dst_channel=0)
        routes.append(link)
        arrived = Lock(memory)
        for stripe, stripe_writes in enumerate(write_groups):
            position = stripe * lanes + lane
            offset = (window_height + (position - 1) * y_step) * row_words if position else 0
            copied_rows = y_step if position else window_height
            if pixel_width is not None:
                transfer = TensorAccessPattern((1, size), offset,
                           [1, copied_rows, strip_pixels, pixel_words], [0, row_words, pixel_stride, 1])
            else:
                transfer = TensorAccessPattern((1, size), offset, [1, 1, 1, copied_rows * row_words], [0, 0, 0, 1])
            hold = skip() if position else Acquire(free, lanes * sinks_per_lane)
            stripe_writes.append(Bd(bank, tap=transfer, acquires=[hold], releases=[Release(arrived, sinks_per_lane)]))

        def transmit(path, mem, row_offset, rows):
            per_descriptor = MAX_MEMTILE_WORDS // (rows * window_words)
            channel = []
            for stripe in range(stripes_per_load):
                base = ((stripe * lanes + lane) * y_step + row_offset) * row_words
                for first in range(0, windows, per_descriptor):
                    count = min(per_descriptor, windows - first)
                    if pixel_width is not None:
                        step = x_step // pixel_width * pixel_stride
                        window = TensorAccessPattern((1, size), base + first * step,
                            [count, rows, window_words // pixel_words, pixel_words],
                            [step, row_words, pixel_stride, 1])
                    else:
                        window = TensorAccessPattern((1, size), base + first * x_step // 2,
                            [1, count, rows, window_words], [0, x_step // 2, row_words, 1])
                    acquire = skip() if first else Acquire(arrived)
                    # Recycle the shared bank after this lane has read its last stripe.
                    last = stripe == stripes_per_load - 1 and first + count == windows
                    release = Release(free) if last else Release(bypass, 0)
                    channel.append(Bd(bank, tap=window, acquires=[acquire], releases=[release]))
            return DmaChannel(DMAChannelDir.MM2S, path.endpoint(mem), channel)

        row_offset = split_rows if split_tiles else 0
        reads.append(transmit(link, memory, row_offset, window_height - row_offset))
        room, ready = Lock(tile, init=1), Lock(tile)
        if split_tiles:
            neighbor = split_tiles[lane]
            split_link = Flow(split_memory, neighbor, src_channel=lane, dst_channel=0)
            routes.append(split_link)
            split_reads.append(transmit(split_link, split_memory, 0, split_rows))
            front_room, front_ready = Lock(neighbor, init=1), Lock(neighbor)
            front = Buffer(tensor(split_rows * window_width), tile=neighbor, name=f"{name}_first_{lane}")
            rest = Buffer(tensor((window_height - split_rows) * window_width), tile=tile, name=f"{name}_rest_{lane}")
            front_bd = Bd(front, acquires=[Acquire(front_room)], releases=[Release(front_ready)])
            split_receivers.append(TileDma(neighbor, [DmaChannel(DMAChannelDir.S2MM, split_link.endpoint(neighbor), [front_bd])]))
            receives = [Bd(rest, acquires=[Acquire(room)], releases=[Release(ready)])]
            inputs.append([front, ready, room, rest, front_ready, front_room])
        elif split_rows:
            first = Buffer(tensor(split_rows * window_width), tile=tile, name=f"{name}_first_{lane}")
            rest = Buffer(tensor((window_height - split_rows) * window_width), tile=tile, name=f"{name}_rest_{lane}")
            passthrough = Lock(tile)
            receives = [
                Bd(first, acquires=[Acquire(room)], releases=[Release(passthrough, 0)]),
                Bd(rest, acquires=[Acquire(passthrough, 0, greater_equal=False)], releases=[Release(ready)]),
            ]
            inputs.append([first, ready, room, rest])
        else:
            data = Buffer(tensor(window_height * window_width), tile=tile, name=f"{name}_patch_{lane}")
            receives = [Bd(data, acquires=[Acquire(room)], releases=[Release(ready)])]
            inputs.append([data, ready, room])
        programs.append(TileDma(tile, [DmaChannel(DMAChannelDir.S2MM, link.endpoint(tile), receives)]))

        if peers:
            peer = peers[lane]
            data = Buffer(tensor(window_height * window_width), tile=peer, name=f"{name}_peer_{lane}")
            room, ready = Lock(peer, init=1), Lock(peer)
            bd = Bd(data, acquires=[Acquire(room)], releases=[Release(ready)])
            programs.append(TileDma(peer, [DmaChannel(DMAChannelDir.S2MM, link.endpoint(peer), [bd])]))
            peer_inputs.append([data, ready, room])

    if split_tiles:
        programs.extend((*split_receivers, TileDma(split_memory, split_reads)))
    writes = [bd for stripe in write_groups for bd in stripe]
    programs.append(TileDma(memory, [DmaChannel(DMAChannelDir.S2MM, ingress.endpoint(memory), writes), *reads]))
    return ingress, routes, programs, inputs + peer_inputs
