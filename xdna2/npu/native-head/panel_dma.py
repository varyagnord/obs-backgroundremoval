"""Upload packed projection panels from one shim through a MemTile."""
import numpy as np

from aie.dialects.aie import DMAChannelDir
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Acquire, Bd, Buffer, DmaChannel, Flow, Lock, Release

from design import tensor


def upload_panels(shim, memory, consumers, panel_words, name, *, first_delivery=1):
    """One transfer from DDR, followed by one delivery stream per panel."""
    if panel_words % 2:
        raise ValueError("DMA weight panels must be aligned to 32-bit words")
    lanes = len(consumers)
    bank_words = lanes * panel_words // 2
    bank = Buffer(np.ndarray[(bank_words,), np.dtype[np.uint32]], tile=memory,
                  name=f"{name}_bank")
    ready, idle = Lock(memory), Lock(memory)
    upload = Flow(shim, memory, src_channel=1, dst_channel=5, shim_symbol=f"{name}_in")
    channels = [DmaChannel(DMAChannelDir.S2MM, upload.endpoint(memory), [
        Bd(bank, acquires=[Acquire(idle, 0, greater_equal=False)], releases=[Release(ready, lanes)])
    ])]
    deliveries = []
    for lane, tiles in enumerate(consumers):
        route = Flow(memory, tiles, src_channel=first_delivery + lane, dst_channel=1)
        tap = TensorAccessPattern((1, bank_words), lane * panel_words // 2,
                                  [1, 1, 1, panel_words // 2], [0, 0, 0, 1])
        channels.append(DmaChannel(DMAChannelDir.MM2S, route.endpoint(memory), [
            Bd(bank, tap=tap, acquires=[Acquire(ready)], releases=[Release(idle, 0)])
        ]))
        deliveries.append(route)
    return upload, deliveries, channels


def fill_panels(ports, regions, data, volume, group):
    for port, (offset, count) in zip(ports, regions, strict=True):
        tap = TensorAccessPattern((1, volume), offset, [1, 1, 1, count], [0, 0, 0, 1])
        port.fill(data, tap=tap, group=group)


def receive_panel(tile, route, panel, name, *, consumers=1):
    if route is None:
        return Buffer(initial_value=panel, tile=tile, name=name), None, []
    weights = Buffer(tensor(panel.size), tile=tile, name=name)
    ready, neutral = Lock(tile), Lock(tile)
    dma = DmaChannel(DMAChannelDir.S2MM, route.endpoint(tile), [
        Bd(weights, acquires=[Acquire(neutral, 0, greater_equal=False)], releases=[Release(ready, consumers)])
    ])
    return weights, ready, [dma]
