"""Keep the three DPP MLP activation grids inside the AIE array."""
from collections import defaultdict

import numpy as np
import aie.iron as iron
from aie.dialects import arith
from aie.dialects.aie import AIETileType, DMAChannelDir
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import IntegerType
from aie.iron import (Acquire, Bd, Buffer, DeviceConfiguration, DmaChannel, Flow, Kernel, Lock,
                      PacketFlow, Release, Runtime, TaskGroup, TileDma, Worker)
from aie.iron.controlflow import range_
from aie.iron.device import Tile

from design import HERE, tensor
from dpp_mlp import (BRANCH_OUT, BRANCH_RESIDUAL, CHANNELS, EXPANDED, GRIDS, LANES, SLICE,
                     SOURCE_SIZE, load_weights)


def linear(words, offset=0, count=None):
    return TensorAccessPattern((1, words), offset, [1, 1, 1, count if count is not None else words],
                               [0, 0, 0, 1])


def expand_row(source, ready, room, free, done, pw_kernel, dw_kernel, grid, stream, weights_ready, *values):
    ty = IntegerType.get_signless(32)
    parts = tuple(zip(values[0::4], values[1::4], values[2::4], values[3::4]))
    if weights_ready is not None:
        weights_ready.acquire()

    def project(row):
        ready.acquire()
        for cache, pw, _, _ in parts:
            pw_kernel(source, cache, pw, row)
        room.release()

    def produce(row):
        free.acquire()
        for cache, _, dw, result in parts:
            dw_kernel(cache, result, dw, row)
        done.release()

    if stream:
        project(arith.constant(ty, 0))
        one = arith.constant(ty, 1)
        for y in range_(1, grid):
            row = arith.index_cast(ty, y)
            project(row)
            produce(arith.subi(row, one))
        produce(arith.constant(ty, grid - 1))
    else:
        for y in range_(grid):
            project(arith.index_cast(ty, y))
        for y in range_(grid):
            produce(arith.index_cast(ty, y))


def contract_row(source, ready, room, prior, prior_ready, prior_room, output, free, done,
                 weights, kernel, grid, weights_ready):
    ty = IntegerType.get_signless(32)
    if weights_ready is not None:
        weights_ready.acquire()
    prior_ready.acquire()
    for y in range_(grid):
        ready.acquire()
        free.acquire()
        kernel(source, output, weights, prior, arith.index_cast(ty, y))
        room.release()
        done.release()
    prior_room.release()


class Circuit:
    def __init__(self):
        self.routes = []
        self.channels = defaultdict(list)

    def link(self, *args, **kwargs):
        flow = Flow(*args, **kwargs)
        self.routes.append(flow)
        return flow

    def channel(self, tile, direction, flow, descriptors):
        self.channels[tile].append(DmaChannel(direction, flow.endpoint(tile), descriptors))

    def receive(self, tile, flow, buffer, *, tap=None):
        free, ready = Lock(tile, init=1), Lock(tile)
        self.channel(tile, DMAChannelDir.S2MM, flow, [Bd(buffer, tap=tap, acquires=[Acquire(free)], releases=[Release(ready)])])
        return free, ready

    def join_rows(self, tile, sinks, output, grid, width, tag):
        # Each producer owns its slice until the last pixel of its slice has left SRAM.
        words = grid * width // 2
        data = Buffer(np.ndarray[(words,), np.dtype[np.uint32]], tile=tile, name=tag)
        loaded, neutral = Lock(tile), Lock(tile)
        rooms = [Lock(tile, init=1) for _ in sinks]
        for (flow, count, segments), room in zip(sinks, rooms):
            start, *rest = segments
            stride = rest[0] - start if rest else 0
            tap = TensorAccessPattern((1, words), start // 2, [1, len(segments), grid, count // 2],
                                      [0, stride // 2, width // 2, 1])
            self.channel(tile, DMAChannelDir.S2MM, flow,
                         [Bd(data, tap=tap, acquires=[Acquire(room)], releases=[Release(loaded)])])
        last = (grid - 1) * width // 2
        head = Bd(data, tap=linear(words, 0, last), acquires=[Acquire(loaded, len(sinks))],
                  releases=[Release(neutral, 0)])
        # DMA must send the last pixel in physical channel order.
        lanes = sorted((offset, count, rooms[i] if offset == segments[-1] else None)
                       for i, (_, count, segments) in enumerate(sinks) for offset in segments)
        tail = [Bd(data, tap=linear(words, last + offset // 2, count // 2),
                   acquires=[Acquire(neutral, 0, greater_equal=False)],
                   releases=[Release(room) if room is not None else Release(neutral, 0)])
                for offset, count, room in lanes]
        descriptors = [head, *tail]
        if output is not None:
            self.channel(tile, DMAChannelDir.MM2S, output, descriptors)
        return descriptors


def weight_payload(*, include_contract):
    packed, _ = load_weights()
    sizes = (2 * LANES, LANES) if include_contract else (2 * LANES,)
    return np.concatenate([packed[f"fc{stage}_{grid}_{part}"]
                           for stage, lanes in enumerate(sizes, 1) for grid in GRIDS for part in range(lanes)])


def make_configuration(data, *, stream=False, cache_bfp=False, neighbor=False,
                       weight_offset=0, weight_volume=0, contract_dma=False):
    packed, depthwise = load_weights()
    net = Circuit()
    workers, inputs, outputs = [], [], []
    weight_inputs = []
    contract_inputs = []

    def upload(shim, tile, lane, tag):
        route = PacketFlow(shim.col * LANES + lane, shim, tile, src_channel=1, dst_channel=1,
                           shim_symbol=f"dpp_mlp_upload_{tag}")
        net.routes.append(route)
        return route

    for i, grid in enumerate(GRIDS):
        base = 3 * i
        halves = 1 if grid == 2 else 2
        shims = [Tile(base + j, 0, tile_type=AIETileType.ShimNOCTile) for j in range(halves + 1)]
        memory = [Tile(base + j, 1) for j in range(halves + 1)]
        expand_tiles = [[Tile(base + j, lane + 2) for lane in range(LANES)] for j in range(halves)]
        contract_tiles = [Tile(base + halves, lane + 2) for lane in range(LANES)]
        expand_consumers = sum(expand_tiles, []) + ([memory[-1]] if stream else [])
        expand_input = net.link(shims[0], expand_consumers, src_channel=0, dst_channel=0,
                                shim_symbol=f"dpp_mlp_source_{grid}")
        grid_words = grid * grid * CHANNELS // 2
        inputs.append((expand_input, BRANCH_RESIDUAL[i], 2 * grid_words))
        if stream:
            residual = expand_input
        else:
            residual = net.link(shims[-1], memory[-1], src_channel=0, dst_channel=4,
                                shim_symbol=f"dpp_mlp_residual_{grid}")
            inputs.append((residual, BRANCH_RESIDUAL[i], 2 * grid_words))
        expand_stack = 5120 if cache_bfp else 2048
        contract_stack = 7680 if cache_bfp else 2048
        active_row = grid * SLICE
        active_grid = grid * active_row
        suffix = "_bfp" if cache_bfp else ""
        object_path = str(HERE / f"dpp_mlp_{grid}{suffix}.o")
        expand_weight = [packed[f"fc1_{grid}_{part}"] for part in range(2 * LANES)]
        contract_weight = [packed[f"fc2_{grid}_{part}"] for part in range(LANES)]
        pw = Kernel(f"ppmatting_dpp_expand_{grid}", object_path,
                    [tensor(grid * CHANNELS), tensor(active_grid), tensor(len(expand_weight[0])), np.int32])
        dw = Kernel(f"ppmatting_dpp_depthwise_{grid}", object_path,
                    [tensor(active_grid), tensor(active_row), tensor(len(depthwise[grid][0])), np.int32])
        adjacent = neighbor and halves == 2
        activation_type = (np.ndarray[(grid * EXPANDED // 2,), np.dtype[np.uint32]]
                           if adjacent else tensor(grid * EXPANDED))
        contract = Kernel(f"ppmatting_dpp_contract_{grid}", object_path,
                          [activation_type, tensor(active_row), tensor(len(contract_weight[0])),
                           tensor(active_grid), np.int32])

        sender = memory[0]
        if halves == 2:
            sender = memory[1] if adjacent else memory[-1]
        from_join = net.link(sender, contract_tiles, src_channel=0, dst_channel=0)
        handoff = ([net.link(memory[j], memory[-1], src_channel=0, dst_channel=j + (2 if stream else 0)) for j in range(2)]
                   if halves == 2 and not adjacent else [from_join] * halves)
        transfers = []
        for j, cores in enumerate(expand_tiles):
            sends = []
            for lane, tile in enumerate(cores):
                part = j * LANES + lane
                src = Buffer(tensor(grid * CHANNELS), tile=tile, name=f"mlp_expand_in_{grid}_{part}")
                room, ready = net.receive(tile, expand_input, src)
                local_parts = [part] if halves == 2 else [part, part + LANES]
                weights_ready = None
                if weight_volume:
                    panel_words = len(expand_weight[0])
                    weights_ready, idle = Lock(tile), Lock(tile)
                    weights = [Buffer(tensor(panel_words), tile=tile, name=f"mlp_expand_w_{grid}_{k}")
                               for k in local_parts]
                    route = upload(shims[j], tile, lane, f"expand_{grid}_{part}")
                    net.channel(tile, DMAChannelDir.S2MM, route, [
                        Bd(buffer, acquires=[Acquire(idle, 0, greater_equal=False)],
                           releases=[Release(weights_ready) if k == len(weights) - 1 else Release(idle, 0)])
                        for k, buffer in enumerate(weights)
                    ])
                    regions = [weight_offset + (i * 2 * LANES + k) * panel_words for k in local_parts]
                    weight_inputs.append((route, regions, panel_words))
                else:
                    weights = [Buffer(initial_value=expand_weight[k], tile=tile, name=f"mlp_expand_w_{grid}_{k}")
                               for k in local_parts]
                parts = [(Buffer(tensor(active_grid), tile=tile, name=f"mlp_cache_{grid}_{k}"),
                          parameters,
                          Buffer(initial_value=depthwise[grid][k], tile=tile, name=f"mlp_dw_w_{grid}_{k}"),
                          Buffer(tensor(active_row), tile=tile, name=f"mlp_expanded_out_{grid}_{k}"))
                         for k, parameters in zip(local_parts, weights, strict=True)]
                send = net.link(tile, memory[j], src_channel=0, dst_channel=lane)
                free, done = Lock(tile, init=1), Lock(tile)
                if len(parts) == 2:
                    neutral = Lock(tile)
                    write = [Bd(parts[0][3], acquires=[Acquire(done)], releases=[Release(neutral, 0)]),
                             Bd(parts[1][3], acquires=[Acquire(neutral, 0, greater_equal=False)], releases=[Release(free)])]
                else:
                    write = [Bd(parts[0][3], acquires=[Acquire(done)], releases=[Release(free)])]
                net.channel(tile, DMAChannelDir.MM2S, send, write)
                positions = [lane * SLICE + half * CHANNELS for half in range(len(parts))]
                sends.append((send, SLICE, positions))
                args = [src, ready, room, free, done, pw, dw, grid, stream, weights_ready,
                        *(item for part in parts for item in part)]
                workers.append(Worker(expand_row, args, tile=tile, stack_size=expand_stack, name=f"mlp_expand_{grid}_{part}"))
            descriptors = net.join_rows(memory[j], sends, None if adjacent else handoff[j], grid,
                                        EXPANDED // halves, f"mlp_expanded_row_{grid}_{j}")
            transfers.extend(descriptors)
        if adjacent:
            # An eastern MemTile DMA can address both its own and its western slab.
            net.channel(sender, DMAChannelDir.MM2S, from_join, transfers)
        elif halves == 2:
            net.join_rows(memory[-1], [(link, CHANNELS, [j * CHANNELS]) for j, link in enumerate(handoff)],
                          from_join, grid, EXPANDED, f"mlp_join_{grid}")

        remaining = Buffer(np.ndarray[(grid_words,), np.dtype[np.uint32]], tile=memory[-1], name=f"mlp_prior_{grid}")
        free, ready = Lock(memory[-1], init=LANES), Lock(memory[-1])
        net.channel(memory[-1], DMAChannelDir.S2MM, residual,
                    [Bd(remaining, acquires=[Acquire(free, LANES)], releases=[Release(ready, LANES)])])
        output_groups = [[], []]
        for lane, tile in enumerate(contract_tiles):
            src = Buffer(activation_type, tile=tile, name=f"mlp_contract_in_{grid}_{lane}")
            activation_tap = None
            if adjacent:
                activation_tap = TensorAccessPattern((1, grid * EXPANDED // 2), 0,
                                                     [1, 2, grid, CHANNELS // 2],
                                                     [0, CHANNELS // 2, EXPANDED // 2, 1])
            src_room, src_ready = net.receive(tile, from_join, src, tap=activation_tap)
            prior = Buffer(tensor(active_grid), tile=tile, name=f"mlp_contract_prior_{grid}_{lane}")
            tag = f"mlp_contract_w_{grid}_{lane}"
            weights_ready = None
            if contract_dma:
                route = upload(shims[-1], tile, lane, f"contract_{grid}_{lane}")
                prior_link = PacketFlow(lane, memory[-1], tile, src_channel=lane + 1, dst_channel=1)
                net.routes.append(prior_link)
                extent = len(contract_weight[lane])
                params = Buffer(tensor(extent), tile=tile, name=tag)
                weights_ready, idle = Lock(tile), Lock(tile)
                prior_room, prior_ready = Lock(tile, init=1), Lock(tile)
                net.channel(tile, DMAChannelDir.S2MM, route, [
                    Bd(params, acquires=[Acquire(idle, 0, greater_equal=False)], releases=[Release(weights_ready)]),
                    Bd(prior, acquires=[Acquire(prior_room)], releases=[Release(prior_ready)]),
                ])
                start = weight_offset + len(GRIDS) * 2 * LANES * len(expand_weight[0])
                contract_inputs.append((route, (start + (i * LANES + lane) * extent,), extent))
            else:
                prior_link = net.link(memory[-1], tile, src_channel=lane + 1, dst_channel=1)
                prior_room, prior_ready = net.receive(tile, prior_link, prior)
                params = Buffer(initial_value=contract_weight[lane], tile=tile, name=tag)
            prior_tap = TensorAccessPattern((1, grid_words), lane * SLICE // 2,
                                           [1, 1, grid * grid, SLICE // 2], [0, 0, CHANNELS // 2, 1])
            net.channel(memory[-1], DMAChannelDir.MM2S, prior_link,
                        [Bd(remaining, tap=prior_tap, acquires=[Acquire(ready)], releases=[Release(free)],
                            packet=(0, lane) if contract_dma else None)])

            j, part = divmod(lane, 2)
            target_mem = memory[j]
            # With two columns the second output group gathers on the contractor's MemTile.
            target_channel = 4 + part
            if halves == 1 and j == 1:
                target_channel = part + (2 if stream else 0)
            send = net.link(tile, target_mem, src_channel=0, dst_channel=target_channel)
            out = Buffer(tensor(active_row), tile=tile, name=f"mlp_contract_out_{grid}_{lane}")
            out_room, out_done = Lock(tile, init=1), Lock(tile)
            net.channel(tile, DMAChannelDir.MM2S, send,
                        [Bd(out, acquires=[Acquire(out_done)], releases=[Release(out_room)])])
            output_groups[j].append((send, SLICE, [part * SLICE]))
            args = [src, src_ready, src_room, prior, prior_ready, prior_room, out, out_room, out_done,
                    params, contract, grid, weights_ready]
            workers.append(Worker(contract_row, args, tile=tile, stack_size=contract_stack, name=f"mlp_contract_{grid}_{lane}"))

        for j, group in enumerate(output_groups):
            output = net.link(memory[j], shims[j], src_channel=5, dst_channel=0, shim_symbol=f"dpp_mlp_out_{grid}_{j}")
            net.join_rows(memory[j], group, output, grid, CHANNELS // 2, f"mlp_final_row_{grid}_{j}")
            outputs.append((output, BRANCH_OUT[i] + j * CHANNELS // 2, grid))

    def sequence(state, *ports):
        input_ports = ports[:len(inputs)]
        end_outputs = len(inputs) + len(outputs)
        end_expansion = end_outputs + len(weight_inputs)
        if contract_inputs:
            # The residual and contract weights arrive on the same tile channel.
            uploads = TaskGroup()
            for port, (_, (offset,), size) in zip(ports[end_expansion:], contract_inputs, strict=True):
                port.fill(state, tap=linear(weight_volume, offset, size), group=uploads, wait=True)
            uploads.finish()
        tasks = TaskGroup()
        for port, (_, offset, grid) in zip(ports[len(inputs):end_outputs], outputs, strict=True):
            tap = TensorAccessPattern((1, SOURCE_SIZE), offset,
                                      [1, 1, grid * grid, CHANNELS // 2], [0, 0, CHANNELS, 1])
            port.drain(state, tap=tap, group=tasks, wait=True)
        for port, (_, offset, count) in zip(input_ports, inputs, strict=True):
            tap = linear(SOURCE_SIZE, offset, count)
            port.fill(state, tap=tap, group=tasks)
        for port, (_, offsets, size) in zip(ports[end_outputs:end_expansion], weight_inputs, strict=True):
            for offset in offsets:
                port.fill(state, tap=linear(weight_volume, offset, size), group=tasks)
        tasks.finish()

    rt = Runtime(sequence, [data, *(flow for flow, _, _ in (*inputs, *outputs, *weight_inputs, *contract_inputs))],
                 name="dpp_fused_mlp", implicit_configure=False)
    for flow in net.routes:
        rt.add_flow(flow)
    for tile, channels in net.channels.items():
        rt.add_tile_dma(TileDma(tile, channels))
    return DeviceConfiguration("dpp_fused_mlp_cfg", iron.get_current_device(), workers=workers, runtimes=[rt]), rt
