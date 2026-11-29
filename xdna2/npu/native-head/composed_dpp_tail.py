"""Compose the DPP tail and complete decoder."""
import argparse
from dataclasses import replace
from itertools import groupby
from math import prod
from pathlib import Path

import aie.iron as iron
from aie.iron import CompileTime, DeviceConfiguration, In, InOut, Out, Program, Runtime
from aie.iron.device import from_name
from aie.utils import set_current_device

from composed_front import make_sections
from composed_mlff32_front import make_mlff32_sections
import coarse_project
import numpy as np
import dpp_tail
import dpp_mlp
import dpp_mlp_fused
import dpp_attention
import dpp_neck
import backbone
from depthwise import LOW_SIZE, STEM_RGB_SIZE, local_weight_panels
from design import HEIGHT, WIDTH, tensor
import mlff4_front
import mlff8_front
import mlff16_front
import mlff32_front
import mlff8_tail

STDC45_CONFIGURATION = "stdc_4_5_boundary_cfg"
STDC67_CONFIGURATION = "stdc_6_7_boundary_cfg"
STDC7_TAIL = "stdc_7_conv_list_2_3_cfg"
DPP_AVERAGE_PORTS = (0, 5, 3, 1)


def overlap_pyramid_with_stdc(average, stages):
    pool, _, submit_average = average
    runtimes, submits = zip(*stages, strict=True)

    def issue(calls):
        (_, average_args), *convolutions = calls
        pending = submit_average(*average_args, defer_wait=True)
        for (_, args), submit in zip(convolutions, submits, strict=True):
            submit(*args)
        pending.finish()

    return Runtime.merge([pool, *runtimes], name="stdc_7_tail_and_dpp_pyramid", run=issue)


def overlap_pyramid_with_mid(average, projection):
    pool, _, submit_average = average
    mid, _, submit_projection = projection

    def issue(calls):
        (_, average_args), (_, projection_args) = calls

        def finish_average():
            submit_average(*average_args)

        submit_projection(*projection_args, before_projection=finish_average)

    return Runtime.merge([pool, mid], name="dpp_pyramid_high32_and_mid", run=issue)


def backbone_operations(*, native_rgb, wider_pointwise, wider_reduce, fuse_downsample,
                        shared_stem, fuse_projection_blocks, cache_projection_rows, project_row_dma,
                        packed_projection_reduce, stream_rows, resident_rows, merge_stdc45, merge_stdc67):
    operations, archive = (backbone.ALL, backbone.FULL_WEIGHTS) if native_rgb else (backbone.TAIL, backbone.WEIGHT_FILE)
    if wider_pointwise:
        operations = backbone.wider_pointwise(operations)
        archive = backbone.WIDER_POINTWISE_WEIGHTS
    if wider_reduce:
        operations = backbone.wider_reduce(operations)
    packed, depthwise = backbone.load_weights(operations, archive)
    if merge_stdc67:
        operations, packed = backbone.widen_pointwise_projection(operations, packed, backbone.STDC7_PROJECTION)
    if merge_stdc45:
        operations, packed = backbone.widen_pointwise_projection(operations, packed, backbone.STDC5_PROJECTION)
    if fuse_downsample:
        operations = backbone.fused_downsample(operations)
    if shared_stem:
        stem_surface = backbone.Surface("features", 0, mlff4_front.HIGH, 64)
        operations = [replace(operations[0], src=stem_surface), *operations[1:]]
    if fuse_projection_blocks:
        operations = backbone.fused_projection(operations, fuse_projection_blocks,
                                               cache_rows=cache_projection_rows, row_dma=project_row_dma,
                                               packed_reduce=packed_projection_reduce)
    if stream_rows or resident_rows:
        operations = backbone.streamed(operations, resident=resident_rows)
    return operations, (packed, depthwise)


def additional_weight_payloads(front32, tail_levels, mid, front, dpp_heads, coarse, stem, project_stem, front4, *, mlp_dma, tail_dma, dpp_projection_dma, dpp_tail_dma, coarse_auxiliary=False, native_head=False):
    """Emit panels in the order they appear in the mapped work buffer."""
    if front32:
        yield ("front", 32), mlff32_front.weight_dma_payload(mlff32_front.load_weights()[0])
    for level in tail_levels:
        yield ("tail", level), mlff8_tail.load_projection_weights(level).ravel()
    if mid:
        yield ("dpp_mid", 0), dpp_neck.load_mid_weights().ravel()
    if front:
        yield ("front", 16), mlff16_front.front_weight_payload()
        yield ("front", 8), mlff8_front.front_weight_payload()
    if dpp_heads:
        yield ("dpp_heads", 0), dpp_attention.head_weight_payload(include_projection=dpp_projection_dma)
    if coarse:
        panels = (coarse_project.native_panels_with_auxiliary_weights() if coarse_auxiliary
                  else coarse_project.native_weight_panels())
        yield ("coarse", 0), np.concatenate(panels)
    if stem:
        yield ("stem", 0), np.concatenate(backbone.dual_stem_weights(project_stem))
    if front4:
        yield ("front4", 0), np.concatenate(mlff4_front.coefficients()[:2])
    if mlp_dma:
        yield ("dpp_mlp", 0), dpp_mlp_fused.weight_payload(include_contract=mlp_dma == "all")


    if tail_dma:
        yield ("mlff2", 0), np.concatenate(local_weight_panels(native_head))
    if dpp_tail_dma:
        yield ("dpp_tail", 0), dpp_tail.load_output_weights().ravel()


def stdc_configuration_batches(operations, paired_blocks, triple_blocks, merge_stdc45, merge_stdc67):
    def batch_name(stage):
        block, kernel, *_ = stage.key.split("/")
        if merge_stdc45 and (block, kernel) in (("4", "conv_list.1"), ("4", "conv_list.2"),
                                                ("4", "conv_list.3"), ("5", "conv_list.0")):
            return STDC45_CONFIGURATION
        if merge_stdc67 and (block, kernel) in (("6", "conv_list.2"), ("6", "conv_list.3"), ("7", "conv_list.0")):
            return STDC67_CONFIGURATION
        if int(block) in triple_blocks and kernel in ("conv_list.1", "conv_list.2", "conv_list.3"):
            kernel = "conv_list.1_3"
        elif int(block) in paired_blocks and kernel in ("conv_list.2", "conv_list.3"):
            kernel = "conv_list.2_3"
        return f"stdc_{block}_{kernel.replace('.', '_')}_cfg"

    for name, stages in groupby(operations, key=batch_name):
        yield name, tuple(stages)


@iron.jit
def chain(raw_dpp: InOut, raw32: InOut, source32: InOut, source16_front: InOut, upstream16: InOut,
          source: InOut, upstream: InOut, features: InOut, branches: InOut, shared: InOut, alpha: Out,
          *, attention32: CompileTime[str], high_multicast: CompileTime[int], mlp: CompileTime[bool],
          mlp_weight_dma: CompileTime[str], paired_stdc_blocks: CompileTime[tuple], triple_stdc_blocks: CompileTime[tuple],
          broadcast: CompileTime[bool], compact: CompileTime[bool], fixed: CompileTime[bool],
          attention_mode: CompileTime[str], pool: CompileTime[bool], neck: CompileTime[bool],
          neck_multicast: CompileTime[int], fuse_pool: CompileTime[bool], vector_softmax: CompileTime[bool],
          backbone_tail: CompileTime[bool], native_rgb: CompileTime[bool], stream_rows: CompileTime[bool],
          reuse_stripe: CompileTime[bool], shared_stem: CompileTime[bool], shared_stem0: CompileTime[bool], stage_profile: CompileTime[str], wider_pointwise: CompileTime[bool], wider_reduce: CompileTime[bool], prefetch_rows: CompileTime[bool], fuse_downsample: CompileTime[bool], share_stdc_weights: CompileTime[bool], interleave_stdc_weights: CompileTime[bool], project_stem0: CompileTime[bool], share_color: CompileTime[bool], tail_bands: CompileTime[int], wide_head: CompileTime[bool], native_head: CompileTime[bool], tail_dw: CompileTime[str], fuse_projection_blocks: CompileTime[tuple], cache_projection_rows: CompileTime[bool], project_row_dma: CompileTime[bool], packed_projection_reduce: CompileTime[bool], fused_mlp: CompileTime[bool], stream_mlp: CompileTime[bool], cache_mlp_bfp: CompileTime[bool], neighbor_mlp: CompileTime[bool], resident_rows: CompileTime[bool], weight_dma: CompileTime[str], mlff32_weight_dma: CompileTime[bool], tail_weight_levels: CompileTime[tuple], mid_weight_dma: CompileTime[bool], front_weight_dma: CompileTime[bool], dpp_head_weight_dma: CompileTime[bool], coarse_weight_dma: CompileTime[bool], stem_weight_dma: CompileTime[bool], front4_weight_dma: CompileTime[bool], reconfig_teardown: CompileTime[bool], weight_multicast: CompileTime[bool], local_head_input: CompileTime[bool], direct_cooked: CompileTime[bool], vector_tail_gate: CompileTime[bool], native_tail_projection: CompileTime[bool], mlff2_summary_carry: CompileTime[bool], mlff2_weight_dma: CompileTime[bool], preproject_low: CompileTime[bool], packed_attention: CompileTime[bool], mlff4_summary_carry: CompileTime[bool], dpp_projection_weight_dma: CompileTime[bool],
          overlap_dpp_mlff32: CompileTime[bool], runtime_only: CompileTime[bool] = False,
          merge_stdc45: CompileTime[bool] = False, merge_stdc67: CompileTime[bool] = False):
    with_attention = attention_mode != "none"
    dpp_size = dpp_attention.SOURCE_SIZE if with_attention else dpp_mlp.SOURCE_SIZE if mlp else dpp_tail.SOURCE_SIZE
    if neck:
        dpp_size = dpp_neck.SOURCE_SIZE
    if backbone_tail:
        dpp_size = backbone.ALL_SIZE if native_rgb else backbone.TAIL_SIZE
    if shared_stem0:
        dpp_size = backbone.WITH_STEM0_SIZE
    prefix, stdc = [], []
    mlff32_weights, tail_weights, mid_weights, front_weights, attention_weights, coarse_weights, stem_weights, front4_weights = {}, {}, {}, {}, {}, {}, {}, {}
    mlp_weights, mlff2_weights, dpp_tail_weights = {}, {}, {}
    owner_ports = {"work": 0, "high8": 5, "high16": 3, "high32": 1, "features": 7}
    merge_pyramid = False
    if backbone_tail:
        owners = {"work": raw_dpp, "high8": source, "high16": source16_front, "high32": raw32, "features": features}
        sizes = {"work": dpp_size, "high8": mlff8_front.SOURCE_SIZE, "high16": mlff16_front.SOURCE_SIZE,
                 "high32": prod(mlff32_front.HIGH_PADDED), "features": mlff4_front.FEATURE_INPUT}
        operations, params = backbone_operations(
            native_rgb=native_rgb, wider_pointwise=wider_pointwise, wider_reduce=wider_reduce,
            fuse_downsample=fuse_downsample, shared_stem=shared_stem,
            fuse_projection_blocks=fuse_projection_blocks, cache_projection_rows=cache_projection_rows,
            project_row_dma=project_row_dma, packed_projection_reduce=packed_projection_reduce,
            stream_rows=stream_rows, resident_rows=resident_rows, merge_stdc45=merge_stdc45, merge_stdc67=merge_stdc67)
        weight_offsets = {}
        if weight_dma:
            weight_offsets, payload = backbone.weight_dma_payload(operations, params, dpp_size, weight_dma)
            sizes["work"] += payload.size
            for (stage, level), panels in additional_weight_payloads(
                mlff32_weight_dma, tail_weight_levels, mid_weight_dma, front_weight_dma, dpp_head_weight_dma, coarse_weight_dma, stem_weight_dma, project_stem0, front4_weight_dma,
                mlp_dma=mlp_weight_dma, tail_dma=mlff2_weight_dma, dpp_projection_dma=dpp_projection_weight_dma,
                dpp_tail_dma=overlap_dpp_mlff32, coarse_auxiliary=mlff4_summary_carry, native_head=native_head,
            ):
                offset = sizes["work"]
                sizes["work"] += panels.size
                region = dict(weight_offset=offset, weight_volume=sizes["work"])
                if stage == "dpp_mid":
                    mid_weights = region
                elif stage == "dpp_heads":
                    attention_weights = region
                elif stage == "dpp_tail":
                    dpp_tail_weights = region
                elif stage == "stem":
                    stem_weights = region
                elif stage == "mlff2":
                    mlff2_weights = region
                elif stage == "dpp_mlp":
                    mlp_weights = dict(**region, contract_dma=mlp_weight_dma == "all")
                else:
                    region["weight_source"] = raw_dpp
                    if stage == "tail":
                        tail_weights[level] = region
                    elif stage == "coarse":
                        region["auxiliary_dma"] = mlff4_summary_carry
                        coarse_weights = region
                    elif stage == "front4":
                        front4_weights = region
                    elif level == 32:
                        mlff32_weights = region
                    else:
                        front_weights[level] = region
        merge_pyramid = neck and 7 in paired_stdc_blocks and 7 not in triple_stdc_blocks
        average_ports = (*DPP_AVERAGE_PORTS, 7) if shared_stem else DPP_AVERAGE_PORTS
        batches = stdc_configuration_batches(operations, paired_stdc_blocks, triple_stdc_blocks, merge_stdc45, merge_stdc67)
        for name, batch in batches:
            workers, runtimes, submits, ports = [], [], [], []
            merge_average = merge_pyramid and name == STDC7_TAIL
            if merge_average:
                columns = (2, 1)
            elif name == STDC45_CONFIGURATION:
                columns = (2, 1, 1, 4)
            elif name == STDC67_CONFIGURATION:
                columns = (2, 2, 4)
            else:
                columns = {1: (8,), 2: (4, 4), 3: (4, 2, 2)}[len(batch)]
            first_column = 0
            for stage, budget in zip(batch, columns, strict=True):
                dma_weights = stage.key in weight_offsets
                stage_call, stage_workers, submit = backbone.make_schedule(
                    owners[stage.src.owner], owners[stage.dst.owner], stage, sizes, params,
                    reuse_stripe=reuse_stripe, prefetch_rows=prefetch_rows, share_weights=share_stdc_weights, interleave_weights=interleave_stdc_weights,
                    weight_source=raw_dpp if dma_weights else None, weight_offset=weight_offsets.get(stage.key, 0),
                    weight_multicast=weight_multicast, first_column=first_column, column_budget=budget)
                first_column += budget
                workers.extend(stage_workers)
                runtimes.append(stage_call)
                submits.append(submit)
                stage_ports = (owner_ports[stage.src.owner], owner_ports[stage.dst.owner])
                ports.append((*stage_ports, owner_ports["work"]) if dma_weights else stage_ports)
            keys = [stage.key for stage in batch]
            if merge_average:
                average = dpp_neck.make_average_schedule(
                    raw_dpp, source, source16_front, raw32, high32_padded=True,
                    stem=features if shared_stem else None, name="dpp_pyramid_lower_levels",
                    levels=(0, 1, 2), first_column=first_column,
                )
                workers.extend(average[1])
                runtimes = [overlap_pyramid_with_stdc(average, zip(runtimes, submits, strict=True))]
                ports = [(*average_ports, *(port for stage_ports in ports for port in stage_ports))]
                keys = keys[:1]
            configuration = DeviceConfiguration(name, iron.get_current_device(), workers=workers, runtimes=runtimes)
            prefix.append(configuration)
            stdc.extend((key, configuration, stage_call, stage_ports)
                        for key, stage_call, stage_ports in zip(keys, runtimes, ports, strict=True))
    if native_rgb:
        if shared_stem0:
            stem, stem_call = backbone.make_dual_stem_configuration(shared, features, raw_dpp, project=project_stem0, **stem_weights)
        else:
            stem, stem_call = backbone.make_stem_configuration(shared, features if shared_stem else raw_dpp, shared_stem=shared_stem)
        prefix.insert(0, stem)
    if neck:
        if merge_pyramid:
            average = dpp_neck.make_average_schedule(
                raw_dpp, source, source16_front, raw32, high32_padded=True,
                stem=features if shared_stem else None, name="dpp_pyramid_high32", levels=(3,), first_column=4,
            )
            projection = dpp_neck.make_mid_schedule(raw_dpp, multicast=neck_multicast, **mid_weights)
            mid_call = overlap_pyramid_with_mid(average, projection)
            conv_mid = DeviceConfiguration("dpp_conv_mid_cfg", iron.get_current_device(),
                                           workers=[*projection[1], *average[1]], runtimes=[mid_call])
            prefix.append(conv_mid)
        else:
            pyramid, average_call = dpp_neck.make_average_configuration(
                raw_dpp, source, source16_front, raw32, high32_padded=backbone_tail,
                stem=features if shared_stem else None,
            )
            conv_mid, mid_call = dpp_neck.make_mid_configuration(raw_dpp, multicast=neck_multicast, **mid_weights)
            prefix.extend((pyramid, conv_mid))
    if pool and not fuse_pool:
        pool_cfg, pool_call = dpp_attention.make_pool_configuration(raw_dpp)
        prefix.append(pool_cfg)
    if with_attention:
        attention_cfg, attention_call = dpp_attention.make_configuration(
            raw_dpp, matrix=attention_mode == "matrix", fuse_pool=fuse_pool, vector_softmax=vector_softmax, projection_weight_dma=dpp_projection_weight_dma, **attention_weights,
        )
        prefix.append(attention_cfg)
    if fused_mlp:
        mlp_cfg, mlp_call = dpp_mlp_fused.make_configuration(
            raw_dpp, stream=stream_mlp, cache_bfp=cache_mlp_bfp, neighbor=neighbor_mlp, **mlp_weights,
        )
        prefix.append(mlp_cfg)
    elif mlp:
        expand, expand_call = dpp_mlp.make_configuration(raw_dpp, expand=True, broadcast=broadcast)
        contract, contract_call = dpp_mlp.make_configuration(raw_dpp, expand=False)
        prefix.extend((expand, contract))
    dpp_tail_configurations = []
    if overlap_dpp_mlff32:
        mlff32_weights["dpp_schedule"] = dpp_tail.make_schedule(
            source_size=dpp_size, compact=compact, fixed=fixed, first_column=6, **dpp_tail_weights,
        )
    else:
        tail_dpp, produce_dpp = dpp_tail.make_configuration(
            raw_dpp, source, source_size=dpp_size, compact=compact, fixed=fixed,
        )
        dpp_tail_configurations.append(tail_dpp)
    configs, calls = make_mlff32_sections(
        raw32, source32, source16_front, upstream16, source, upstream, features,
        attention32=attention32, high_multicast=high_multicast, high_padded=backbone_tail, shared_stem=shared_stem, tail_weights=tail_weights, front_weights=front_weights, packed_attention=packed_attention, **mlff32_weights,
    )
    front32, thirtytwo, *stages = configs
    produce32, reduce32, *calls = calls
    prepare, sixteen, front, attention = stages
    produce16, reduce16, calculate, reduce8 = calls

    argument_types = [raw_dpp, raw32, source32, source16_front, upstream16, source,
                      upstream, features, branches, shared, alpha]
    actions = {}

    def make_entry(name, selected, *, configure_only=False):
        def sequence(*values):
            for group in selected:
                for config, scheduled in groupby(actions[group], key=lambda item: item[0]):
                    with config.configure():
                        if not configure_only:
                            for _, operation, indexes in scheduled:
                                operation.call(*(values[i] for i in indexes))

        return Runtime(sequence, argument_types, name=name, implicit_configure=False)

    groups = ("stem", "stdc2_3", "stdc4_5", "stdc6_7", "dpp", "mlff32", "mlff16", "mlff8", "mlff4", "mlff2_head")
    if stage_profile == "stdc67":
        detailed = tuple(config.name.removesuffix("_cfg") for key, config, *_ in stdc
                         if key.startswith(("6/", "7/")))
        groups = (*groups[:3], *detailed, *groups[4:])
    entry = make_entry("compose_sequence", groups)
    entries = [entry]
    if stage_profile:
        entries.extend(make_entry(f"profile_{name}", (name,)) for name in groups)
    if stage_profile == "loads":
        entries.extend(make_entry(f"profile_load_{name}", (name,), configure_only=True) for name in groups)
        entries.append(make_entry("profile_load_all", groups, configure_only=True))
    coordinator = None if runtime_only else (entries if stage_profile else entry)
    projection_name = "mlff4_projection" if runtime_only else "program_configuration"
    if shared_stem:
        early, middle, tail, produce_branches, project, finish = make_sections(
            features, branches, shared, alpha, coordinator, columns=(4, 3, 1), stem_high=False,
            merge_rgb=False, keep_high=True, horizontal=1, projection_name=projection_name,
            stem_input=raw_dpp if shared_stem0 else None, stem_base=backbone.STEM0_OFFSET,
            stem_frame=backbone.STEM0_FRAME, stem_volume=backbone.WITH_STEM0_SIZE,
            project_stem0=project_stem0, share_color=share_color, tail_bands=tail_bands, wide_head=wide_head, native_head=native_head, vector=tail_dw, local_head_input=local_head_input, direct_cooked=direct_cooked, vector_gate=vector_tail_gate, native_projection=native_tail_projection, summary_carry=mlff2_summary_carry, coarse_weights=coarse_weights, front4_weights=front4_weights, mlff2_weights=mlff2_weights, preproject_low=preproject_low, packed_attention=packed_attention, coarse_summary_carry=mlff4_summary_carry,
        )
    else:
        early, middle, tail, produce_branches, project, finish = make_sections(
            features, branches, shared, alpha, coordinator, projection_name=projection_name,
        )
    actions.update({name: [] for name in groups})
    if native_rgb:
        stem_ports = (9, 7, 0) if shared_stem0 else (9, 7 if shared_stem else 0)
        actions["stem"].append((stem, stem_call, stem_ports))
    for key, config, stage_call, ports in stdc:
        block = int(key.split("/", 1)[0]) // 2 * 2
        group = config.name.removesuffix("_cfg") if stage_profile == "stdc67" and block == 6 else f"stdc{block}_{block + 1}"
        actions[group].append((config, stage_call, ports))
    if neck:
        average_ports = (*DPP_AVERAGE_PORTS, 7) if shared_stem else DPP_AVERAGE_PORTS
        if merge_pyramid:
            actions["dpp"].append((conv_mid, mid_call, (*average_ports, 0)))
        else:
            actions["dpp"].extend(((pyramid, average_call, average_ports), (conv_mid, mid_call, (0,))))
    if pool and not fuse_pool:
        actions["dpp"].append((pool_cfg, pool_call, (0,)))
    if with_attention:
        actions["dpp"].append((attention_cfg, attention_call, (0,)))
    if fused_mlp:
        actions["dpp"].append((mlp_cfg, mlp_call, (0,)))
    elif mlp:
        actions["dpp"].extend(((expand, expand_call, (0,)), (contract, contract_call, (0,))))
    if dpp_tail_configurations:
        actions["dpp"].append((tail_dpp, produce_dpp, (0, 5)))
    front32_ports = (1, 5, 2, 0) if mlff32_weight_dma else (1, 5, 2)
    def tail_ports(level, source, destination):
        ports = (source, destination)
        return (*ports, owner_ports["work"]) if level in tail_weights else ports

    actions["mlff32"] = [(front32, produce32, front32_ports), (thirtytwo, reduce32, tail_ports(32, 2, 3))]
    front16_ports = (3, 5, 4, 0) if front_weight_dma else (3, 5, 4)
    front8_ports = (5, 6, 0) if front_weight_dma else (5, 6)
    actions["mlff16"] = [(prepare, produce16, front16_ports), (sixteen, reduce16, tail_ports(16, 4, 5))]
    actions["mlff8"] = [(front, calculate, front8_ports), (attention, reduce8, tail_ports(8, 6, 7))]
    coarse_ports = (8, 9, 0) if coarse_weight_dma else (8, 9)
    front4_ports = (7, 9, 8, 0) if front4_weight_dma else (7, 9, 8)
    actions["mlff4"] = [(early, produce_branches, front4_ports), (middle, project, coarse_ports)]
    actions["mlff2_head"] = [(tail, finish, (9, 10, 0) if shared_stem0 else (9, 10))]
    configurations = [*prefix, *dpp_tail_configurations, front32, thirtytwo, *stages, early, middle, tail]
    if runtime_only:
        configurations.append(DeviceConfiguration("program_configuration", iron.get_current_device(), runtimes=entries))
    return Program.compose(configurations, entry=entries,
                           expand_load_pdis=True, reconfig_teardown=reconfig_teardown).resolve_program()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-summaries", action="store_true")
    parser.add_argument("--multicast-columns", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--compact-attention", action="store_true")
    parser.add_argument("--mlp", action="store_true")
    parser.add_argument("--fuse-mlp", action="store_true")
    parser.add_argument("--stream-mlp", action="store_true")
    parser.add_argument("--cache-mlp-bfp", action="store_true")
    parser.add_argument("--neighbor-mlp", action="store_true")
    parser.add_argument("--independent-expansion", action="store_true")
    parser.add_argument("--compact-resize", action="store_true")
    parser.add_argument("--fixed-resize", action="store_true")
    parser.add_argument("--attention", choices=("none", "dot", "matrix"), default="none")
    parser.add_argument("--pool", action="store_true")
    parser.add_argument("--neck", action="store_true")
    parser.add_argument("--neck-multicast", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--fuse-pool", action="store_true")
    parser.add_argument("--vector-softmax", action="store_true")
    parser.add_argument("--backbone-tail", action="store_true")
    parser.add_argument("--native-rgb", action="store_true")
    parser.add_argument("--stream-backbone-rows", action="store_true")
    parser.add_argument("--resident-backbone-rows", action="store_true")
    parser.add_argument("--backbone-weight-dma", type=Path)
    parser.add_argument("--backbone-weight-scope", choices=("resident", "all"), default="resident")
    parser.add_argument("--mlff32-weight-dma", action="store_true")
    parser.add_argument("--overlap-dpp-mlff32", action="store_true",
                        help="Run the DPP output and MLFF32 high branch in parallel")
    parser.add_argument("--dpp-mid-weight-dma", action="store_true")
    parser.add_argument("--dpp-head-weight-dma", action="store_true")
    parser.add_argument("--dpp-projection-weight-dma", action="store_true")
    parser.add_argument("--dpp-mlp-weight-dma", choices=("expand", "all"), default="")
    parser.add_argument("--mlff4-weight-dma", action="store_true")
    parser.add_argument("--stem-weight-dma", action="store_true")
    parser.add_argument("--mlff4-input-weight-dma", action="store_true")
    parser.add_argument("--reconfig-teardown", action="store_true")
    parser.add_argument("--mlff-front-weight-dma", action="store_true")
    for level in (32, 16, 8):
        parser.add_argument(f"--mlff{level}-tail-weight-dma", action="store_true")
    parser.add_argument("--multicast-backbone-weight-dma", action="store_true")
    parser.add_argument("--reuse-backbone-stripes", action="store_true")
    parser.add_argument("--share-stem", action="store_true")
    parser.add_argument("--share-stem0", action="store_true")
    parser.add_argument("--stage-profile", nargs="?", choices=("groups", "stdc67", "loads"), const="groups", default="")
    parser.add_argument("--emit-mlir", type=Path, metavar="PATH", help="Write resolved MLIR for an external build")
    parser.add_argument("--runtime-only", action="store_true",
                        help="Export only the full-frame XRT kernel used by OBS")
    parser.add_argument("--wider-pointwise", action="store_true")
    parser.add_argument("--wider-reduce", action="store_true")
    parser.add_argument("--prefetch-rows", action="store_true")
    parser.add_argument("--pair-stdc-convolutions", type=int, nargs="*", choices=range(2, 8), default=())
    parser.add_argument("--triple-stdc-convolutions", type=int, nargs="*", choices=range(2, 6), default=())
    parser.add_argument("--merge-stdc45", action="store_true",
                        help="Share one configuration between the last STDC4 convolutions and the first STDC5 projection")
    parser.add_argument("--merge-stdc67", action="store_true",
                        help="Share one configuration between the last STDC6 convolutions and the first STDC7 projection")
    parser.add_argument("--fuse-downsample", action="store_true")
    row_reuse = parser.add_mutually_exclusive_group()
    row_reuse.add_argument("--cache-projection-rows", action="store_true")
    row_reuse.add_argument("--project-row-dma", action="store_true")
    parser.add_argument("--packed-projection-reduce", action="store_true")
    parser.add_argument("--fuse-projection-blocks", type=int, nargs="+", choices=(2, 4, 6), default=())
    parser.add_argument("--share-stdc-weights", action="store_true")
    parser.add_argument("--interleave-stdc-weights", action="store_true")
    parser.add_argument("--project-stem0", action="store_true")
    parser.add_argument("--share-color-stripe", action="store_true")
    parser.add_argument("--tail-bands", type=int, choices=(2, 4), default=2)
    parser.add_argument("--wide-head", action="store_true")
    parser.add_argument("--native-head", action="store_true")
    parser.add_argument("--local-head-input", action="store_true")
    parser.add_argument("--direct-cooked-dma", action="store_true")
    parser.add_argument("--vector-tail-gate", action="store_true")
    parser.add_argument("--native-tail-projection", action="store_true")
    parser.add_argument("--mlff2-summary-carry", action="store_true")
    parser.add_argument("--mlff2-weight-dma", action="store_true")
    parser.add_argument("--mlff2-preproject-low", action="store_true")
    parser.add_argument("--packed-decoder-attention", action="store_true")
    parser.add_argument("--mlff4-summary-carry", action="store_true")
    parser.add_argument("--tail-dw", choices=("32pad", "32pipe", "64pad", "64pair"), default="32pad")
    args = parser.parse_args()
    if args.runtime_only and args.stage_profile:
        parser.error("--stage-profile requires the per-stage XRT entries")
    tail_weight_levels = tuple(level for level in (32, 16, 8)
                               if getattr(args, f"mlff{level}_tail_weight_dma"))
    if (args.mlff32_weight_dma or tail_weight_levels or args.dpp_mid_weight_dma
        or args.mlff_front_weight_dma or args.dpp_head_weight_dma or args.mlff4_weight_dma or args.stem_weight_dma or args.mlff4_input_weight_dma or args.multicast_backbone_weight_dma or args.dpp_mlp_weight_dma or args.mlff2_weight_dma) and args.backbone_weight_dma is None:
        parser.error("Weight DMA options require a payload path from --backbone-weight-dma")
    args.stream_mlp = args.stream_mlp or args.cache_mlp_bfp or args.neighbor_mlp
    args.fuse_mlp = args.fuse_mlp or args.stream_mlp
    args.mlp = args.mlp or args.fuse_mlp
    if args.dpp_mlp_weight_dma and not args.fuse_mlp:
        parser.error("--dpp-mlp-weight-dma requires a fused DPP MLP")
    args.wide_head = args.wide_head or args.native_head
    if (args.project_stem0 or args.share_color_stripe or args.tail_bands != 2) and not args.share_stem0:
        parser.error("--project-stem0, --share-color-stripe and --tail-bands 4 require --share-stem0")
    if args.direct_cooked_dma:
        args.local_head_input = True
    if args.local_head_input and not args.share_color_stripe:
        parser.error("--local-head-input requires --share-color-stripe")
    if args.wide_head and not args.share_stem0:
        parser.error("--wide-head requires --share-stem0")
    if (args.cache_projection_rows or args.project_row_dma or args.packed_projection_reduce) and not args.fuse_projection_blocks:
        parser.error("row reuse and packed reduction require --fuse-projection-blocks")
    if args.fuse_projection_blocks and not ((args.share_stem or args.share_stem0) and args.fuse_downsample and args.wider_reduce):
        parser.error("--fuse-projection-blocks requires shared stem, --fuse-downsample and --wider-reduce")
    args.share_stdc_weights = args.share_stdc_weights or args.interleave_stdc_weights
    args.share_stem = args.share_stem or args.share_stem0
    if args.share_stem:
        args.native_rgb = True
    if args.stage_profile == "stdc67" and (args.fuse_downsample or args.merge_stdc67
                                          or 6 in args.pair_stdc_convolutions or 7 in args.pair_stdc_convolutions):
        parser.error("The per-operation STDC profile requires separate configurations")
    if (args.stage_profile or args.wider_pointwise) and not args.native_rgb:
        parser.error("--stage-profile and --wider-pointwise require the native RGB graph")
    if args.mlff4_summary_carry and not (args.share_stem and args.mlff2_preproject_low and args.packed_decoder_attention):
        parser.error("--mlff4-summary-carry requires shared stem, --mlff2-preproject-low and --packed-decoder-attention")
    args.backbone_tail = args.backbone_tail or args.native_rgb
    overlap_dpp_mlff32 = args.overlap_dpp_mlff32 and not args.stage_profile
    if overlap_dpp_mlff32 and not (args.native_rgb and args.mlff32_weight_dma):
        parser.error("--overlap-dpp-mlff32 requires native RGB and --mlff32-weight-dma")
    args.neck = args.neck or args.backbone_tail
    if args.neck:
        args.pool = True
    if args.fuse_pool:
        args.pool = True
    if args.pool and args.attention == "none":
        parser.error("DPP adaptive pooling requires attention")
    if args.attention != "none":
        args.mlp = True
    if args.dpp_projection_weight_dma and not args.dpp_head_weight_dma:
        parser.error("--dpp-projection-weight-dma requires --dpp-head-weight-dma")
    if args.dpp_head_weight_dma and args.attention == "none":
        parser.error("--dpp-head-weight-dma requires DPP attention")
    set_current_device(from_name("npu2", n_cols=8))
    frame32 = mlff8_tail.MLFF32_FRAME if args.compact_attention else mlff8_tail.MLFF32_ALIGNED_FRAME
    words = dpp_attention.SOURCE_SIZE if args.attention != "none" else dpp_mlp.SOURCE_SIZE if args.mlp else dpp_tail.SOURCE_SIZE
    if args.neck:
        words = dpp_neck.SOURCE_SIZE
    if args.backbone_tail:
        words = backbone.ALL_SIZE if args.native_rgb else backbone.TAIL_SIZE
    if args.share_stem0:
        words = backbone.WITH_STEM0_SIZE
    payload_segments = []
    if args.backbone_weight_dma is not None:
        if not (args.native_rgb and args.share_stem0 and args.resident_backbone_rows):
            parser.error("--backbone-weight-dma requires the resident RGB graph with shared stem0")
        operations, params = backbone_operations(
            native_rgb=args.native_rgb, wider_pointwise=args.wider_pointwise, wider_reduce=args.wider_reduce,
            fuse_downsample=args.fuse_downsample, shared_stem=args.share_stem,
            fuse_projection_blocks=args.fuse_projection_blocks, cache_projection_rows=args.cache_projection_rows,
            project_row_dma=args.project_row_dma, packed_projection_reduce=args.packed_projection_reduce,
            stream_rows=args.stream_backbone_rows, resident_rows=args.resident_backbone_rows,
            merge_stdc45=args.merge_stdc45, merge_stdc67=args.merge_stdc67)
        missing_kernels = [stage for stage in operations if not (backbone.HERE / f"{stage.symbol}.o").is_file()]
        if missing_kernels:
            backbone.build(missing_kernels)
        _, payload = backbone.weight_dma_payload(operations, params, words, args.backbone_weight_scope)
        payload_segments.append(payload)
        payload_segments.extend(panels for _, panels in additional_weight_payloads(
            args.mlff32_weight_dma, tail_weight_levels, args.dpp_mid_weight_dma, args.mlff_front_weight_dma,
            args.dpp_head_weight_dma, args.mlff4_weight_dma, args.stem_weight_dma, args.project_stem0, args.mlff4_input_weight_dma,
            mlp_dma=args.dpp_mlp_weight_dma, tail_dma=args.mlff2_weight_dma, dpp_projection_dma=args.dpp_projection_weight_dma,
            dpp_tail_dma=overlap_dpp_mlff32, coarse_auxiliary=args.mlff4_summary_carry, native_head=args.native_head,
        ))
        words += sum(chunk.size for chunk in payload_segments)
    design = chain.specialize(
        raw_dpp=tensor(words),
        raw32=tensor(prod(mlff32_front.HIGH_PADDED if args.backbone_tail else mlff32_front.HIGH)),
        source32=tensor(prod(frame32)), source16_front=tensor(mlff16_front.SOURCE_SIZE),
        upstream16=tensor(prod(mlff8_tail.MLFF16_FRAME)), source=tensor(mlff8_front.SOURCE_SIZE),
        upstream=tensor(mlff8_tail.INPUT_SIZE), features=tensor(mlff4_front.FEATURE_INPUT if args.share_stem else mlff4_front.STEM_FEATURE_INPUT),
        branches=tensor(mlff4_front.FRAME_OUT), shared=tensor(LOW_SIZE + STEM_RGB_SIZE),
        alpha=tensor(HEIGHT * WIDTH),
        attention32=("carry" if args.keep_summaries else "aligned") if args.compact_attention else "wide",
        high_multicast=args.multicast_columns, mlp=args.mlp, broadcast=not args.independent_expansion,
        mlp_weight_dma=args.dpp_mlp_weight_dma,
        paired_stdc_blocks=tuple(args.pair_stdc_convolutions),
        triple_stdc_blocks=tuple(args.triple_stdc_convolutions),
        compact=args.compact_resize or args.fixed_resize, fixed=args.fixed_resize,
        attention_mode=args.attention, pool=args.pool, neck=args.neck, neck_multicast=args.neck_multicast,
        fuse_pool=args.fuse_pool, vector_softmax=args.vector_softmax, backbone_tail=args.backbone_tail, native_rgb=args.native_rgb, stream_rows=args.stream_backbone_rows, reuse_stripe=args.reuse_backbone_stripes, shared_stem=args.share_stem, shared_stem0=args.share_stem0,
        stage_profile=args.stage_profile, wider_pointwise=args.wider_pointwise, wider_reduce=args.wider_reduce, prefetch_rows=args.prefetch_rows, fuse_downsample=args.fuse_downsample, share_stdc_weights=args.share_stdc_weights, interleave_stdc_weights=args.interleave_stdc_weights, project_stem0=args.project_stem0, share_color=args.share_color_stripe, tail_bands=args.tail_bands, wide_head=args.wide_head, native_head=args.native_head, tail_dw=args.tail_dw, fuse_projection_blocks=tuple(args.fuse_projection_blocks), cache_projection_rows=args.cache_projection_rows, project_row_dma=args.project_row_dma, packed_projection_reduce=args.packed_projection_reduce, fused_mlp=args.fuse_mlp, stream_mlp=args.stream_mlp, cache_mlp_bfp=args.cache_mlp_bfp, neighbor_mlp=args.neighbor_mlp, resident_rows=args.resident_backbone_rows, weight_dma=args.backbone_weight_scope if args.backbone_weight_dma is not None else "", mlff32_weight_dma=args.mlff32_weight_dma, tail_weight_levels=tail_weight_levels, mid_weight_dma=args.dpp_mid_weight_dma, front_weight_dma=args.mlff_front_weight_dma, dpp_head_weight_dma=args.dpp_head_weight_dma, coarse_weight_dma=args.mlff4_weight_dma, stem_weight_dma=args.stem_weight_dma, front4_weight_dma=args.mlff4_input_weight_dma, reconfig_teardown=args.reconfig_teardown, weight_multicast=args.multicast_backbone_weight_dma, local_head_input=args.local_head_input, direct_cooked=args.direct_cooked_dma, vector_tail_gate=args.vector_tail_gate, native_tail_projection=args.native_tail_projection, mlff2_summary_carry=args.mlff2_summary_carry, mlff2_weight_dma=args.mlff2_weight_dma, preproject_low=args.mlff2_preproject_low, packed_attention=args.packed_decoder_attention, mlff4_summary_carry=args.mlff4_summary_carry, dpp_projection_weight_dma=args.dpp_projection_weight_dma,
        overlap_dpp_mlff32=overlap_dpp_mlff32, runtime_only=args.runtime_only,
        merge_stdc45=args.merge_stdc45, merge_stdc67=args.merge_stdc67,
        full_elf=True, use_cache=False,
        aiecc_flags=["--device-name=program_configuration", "--sequence-name=compose_sequence"]
        if args.runtime_only else [],
    )
    artifact = args.emit_mlir
    if artifact is None:
        artifact, _ = design.compile()
    else:
        module = design.compilable.generate_mlir()
        artifact.write_text(module.operation.get_asm(enable_debug_info=True) + "\n")
    if args.backbone_weight_dma is not None:
        with args.backbone_weight_dma.open("wb") as file:
            for chunk in payload_segments:
                chunk.astype("<u2", copy=False).tofile(file)
    print(Path(artifact).resolve())


if __name__ == "__main__":
    main()
