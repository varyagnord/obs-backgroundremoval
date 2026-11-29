"""Dispatch the MLFF4x projection and the stem/MLFF2x image against one feature BO."""
import argparse
import csv
import json
from pathlib import Path
from time import CLOCK_MONOTONIC_RAW, clock_gettime_ns, perf_counter_ns

import ml_dtypes
import numpy as np
import pyxrt
from aie.utils.hostruntime.xrtruntime.tensor import XrtTransport

from mlff4_front import FEATURE_INPUT, HIGH, LOW, LOW_OFFSET, STEM_FEATURE_INPUT
import mlff16_front
import mlff32_front
import dpp_tail
import dpp_mlp
import dpp_attention
import dpp_neck
import backbone
import mlff8_tail
import mlff8_front
from mlff4_geometry import H, W, patch_shape, patch_elements
from depthwise import LOW_FRAME, LOW_SIZE, STEM_MARGIN, STEM_RGB_FRAME, STEM_RGB_SIZE
from design import HEIGHT, WIDTH
from run import stats


class Command:
    def __init__(self, device, manifest):
        files = json.loads(manifest.read_text())
        self.image = pyxrt.xclbin(files["image"])
        device.register_xclbin(self.image)
        self.hardware = pyxrt.hw_context(device, self.image.get_uuid())
        entry, = self.image.get_kernels()
        self.kernel = pyxrt.kernel(self.hardware, entry.get_name())
        instructions = Path(files["inst"]).read_bytes()
        self.code = XrtTransport(device, len(instructions), pyxrt.bo.cacheable, self.kernel.group_id(1))
        self.code.host_bytes[:] = np.frombuffer(instructions, np.uint8)
        self.code.to_device(0, self.code.nbytes)
        self.runner = pyxrt.run(self.kernel)

    def bind(self, source, output):
        for i, arg in enumerate((3, self.code.handle(0, self.code.nbytes), self.code.nbytes,
                                 source.handle(0, source.nbytes), output.handle(0, output.nbytes))):
            self.runner.set_arg(i, arg)

    def execute(self):
        self.runner.start()
        state = self.runner.wait(2500)
        if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f"Incomplete XDNA command, state {state}")


PROFILE_STAGES = ("stem", "stdc2_3", "stdc4_5", "stdc6_7", "dpp", "mlff32", "mlff16", "mlff8", "mlff4", "mlff2_head")


class FullElf(Command):
    def __init__(self, device, binary):
        self.image = pyxrt.elf(str(binary))
        self.hardware = pyxrt.hw_context(device, self.image)
        self.kernel = pyxrt.ext.kernel(self.hardware, "program_configuration:compose_sequence")
        self.runner = pyxrt.run(self.kernel)

    def bind(self, *buffers):
        self.buffers = buffers
        self._bind(self.runner)

    def _bind(self, runner):
        for i, buffer in enumerate(self.buffers):
            runner.set_arg(i, buffer.handle(0, buffer.nbytes))

    def stage_runs(self, names):
        stages = {}
        for name in names:
            kernel = pyxrt.ext.kernel(self.hardware, f"program_configuration:profile_{name}")
            runner = pyxrt.run(kernel)
            self._bind(runner)
            command = Command.__new__(Command)
            command.kernel, command.runner = kernel, runner
            stages[name] = command
        return stages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tail", type=Path)
    parser.add_argument("--coarse-build", type=Path, default=Path("coarse-project-c8d1/image.json"))
    parser.add_argument("--features", type=Path)
    parser.add_argument("--attention", action="store_true", help="provide the three pre-attention branch outputs")
    parser.add_argument("--front", action="store_true", help="provide backbone and MLFF8x outputs for the MLFF4x front end")
    parser.add_argument("--stem-high", action="store_true", help="supply only the upstream MLFF8x tensor")
    parser.add_argument("--mlff16", action="store_true", help="supply MLFF16x attention inputs along with the other upstream taps")
    parser.add_argument("--mlff16-front", action="store_true", help="supply backbone16, MLFF32x and DPP for native MLFF16x")
    parser.add_argument("--mlff32", action="store_true", help="supply MLFF32x depthwise branch tensors")
    parser.add_argument("--mlff32-front", action="store_true", help="supply backbone32 and DPP for native MLFF32x")
    parser.add_argument("--mlff32-l1-aligned", action="store_true", help="use the padded 32-lane SRAM layout")
    parser.add_argument("--dump-mlff32-branches", type=Path)
    parser.add_argument("--dump-mlff32", type=Path)
    parser.add_argument("--dump-mlff16-branches", type=Path)
    parser.add_argument("--dump-mlff16", type=Path)
    parser.add_argument("--mlff8-front", action="store_true", help="supply the three inputs to MLFF8x")
    parser.add_argument("--dump-mlff8-branches", type=Path)
    parser.add_argument("--mlff8", action="store_true", help="supply MLFF8x attention inputs")
    parser.add_argument("--dump-mlff8", type=Path)
    parser.add_argument("--merge-rgb", action="store_true", help="decode merged RGB branch layout")
    parser.add_argument("--dump-branches", type=Path)
    parser.add_argument("--rgb", type=Path, default=Path("../quality.f32"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dump-coarse", type=Path)
    parser.add_argument("--cycles", action="store_true")
    parser.add_argument("--timeline", type=Path)
    parser.add_argument("--stage-timings", type=Path)
    parser.add_argument("--pdi-timings", type=Path)
    parser.add_argument("--profile-stdc67", action="store_true")
    parser.add_argument("--passes", type=int, default=100)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--dpp-tail", action="store_true", help="supply DPP multiscale residuals")
    parser.add_argument("--dump-dpp", type=Path)
    parser.add_argument("--dpp-mlp", action="store_true", help="supply DPP transformer states before their MLP")
    parser.add_argument("--dump-dpp-mlp", type=Path)
    parser.add_argument("--dump-dpp-activation-workspace", type=Path,
                        help="capture the DDR region used by the unfused DPP MLP")
    parser.add_argument("--dpp-attention", action="store_true", help="supply the three pooled DPP states")
    parser.add_argument("--dpp-pool", action="store_true", help="supply only the DPP conv_mid state")
    parser.add_argument("--dump-dpp-attention", type=Path)
    parser.add_argument("--dpp-fused-pool", action="store_true", help="use the image with the adaptive grid kept in L1")
    parser.add_argument("--dump-dpp-pool", type=Path)
    parser.add_argument("--dpp-neck", action="store_true", help="supply only backbone tensors for DPP")
    parser.add_argument("--dump-dpp-mid", type=Path)
    parser.add_argument("--backbone-tail", action="store_true", help="run STDC blocks 6 and 7 on NPU")
    parser.add_argument("--dump-backbone", type=Path)
    parser.add_argument("--dump-stdc-stride2", type=Path,
                        help="inspect the three stride-2 outputs from a native RGB ELF using --fuse-downsample")
    parser.add_argument("--native-rgb", action="store_true", help="run the model from RGB without feature fixtures")
    parser.add_argument("--shared-stem", action="store_true", help="read the stem from the shared decoder input")
    parser.add_argument("--shared-stem0", action="store_true")
    parser.add_argument("--backbone-weight-dma", type=Path)
    args = parser.parse_args()
    dma_weights = None
    if args.backbone_weight_dma is not None:
        if not (args.native_rgb and args.shared_stem0):
            parser.error("--backbone-weight-dma requires --native-rgb and --shared-stem0")
        payload = args.backbone_weight_dma.read_bytes()
        if not payload or len(payload) % 2:
            parser.error("Weight DMA payload must contain little-endian uint16 words")
        dma_weights = np.frombuffer(payload, dtype="<u2")
    args.shared_stem = args.shared_stem or args.shared_stem0
    args.native_rgb = args.native_rgb or args.shared_stem
    if (args.stage_timings is not None or args.pdi_timings is not None) and (not args.native_rgb or args.passes < 1):
        parser.error("profiling requires native RGB and at least one pass")
    args.backbone_tail = args.backbone_tail or args.native_rgb
    if args.native_rgb and args.features is not None:
        parser.error("RGB-only mode does not consume prepared features")
    args.dpp_neck = args.dpp_neck or args.backbone_tail
    if args.dump_stdc_stride2 and not args.native_rgb:
        parser.error("--dump-stdc-stride2 requires native RGB")
    if args.dump_backbone and not args.backbone_tail:
        parser.error("Backbone diagnostics require --backbone-tail")
    args.dpp_pool = args.dpp_pool or args.dpp_neck or args.dpp_fused_pool
    if args.dump_dpp_mid and not args.dpp_neck:
        parser.error("Conv_mid diagnostics require --dpp-neck")
    args.dpp_attention = args.dpp_attention or args.dpp_pool
    args.dpp_mlp = args.dpp_mlp or args.dpp_attention
    if args.dump_dpp_activation_workspace and not args.dpp_mlp:
        parser.error("--dump-dpp-activation-workspace requires DPP MLP")
    if args.dump_dpp_attention and not args.dpp_attention:
        parser.error("Attention diagnostics require --dpp-attention")
    if args.dump_dpp_pool and args.dpp_fused_pool:
        parser.error("The fused pooling image keeps the grids in device SRAM")
    if args.dump_dpp_pool and not args.dpp_pool:
        parser.error("Adaptive pooling diagnostics require --dpp-pool")
    args.dpp_tail = args.dpp_tail or args.dpp_mlp
    if args.dump_dpp_mlp and not args.dpp_mlp:
        parser.error("DPP MLP diagnostics require --dpp-mlp")
    args.mlff32_front = args.mlff32_front or args.dpp_tail
    if args.dump_dpp and not args.dpp_tail:
        parser.error("DPP diagnostics require --dpp-tail")

    args.mlff32 = args.mlff32 or args.mlff32_front
    if args.mlff32_l1_aligned and not args.mlff32_front:
        parser.error("Aligned MLFF32x requires --mlff32-front")
    if args.dump_mlff32_branches and not args.mlff32_front:
        parser.error("MLFF32x branch diagnostics require --mlff32-front")
    if args.dump_mlff32 and not args.mlff32:
        parser.error("MLFF32x diagnostics require --mlff32")
    args.mlff16_front = args.mlff16_front or args.mlff32
    args.mlff16 = args.mlff16 or args.mlff16_front
    args.mlff8_front = args.mlff8_front or args.mlff16
    args.mlff8 = args.mlff8 or args.mlff8_front
    if args.dump_mlff16_branches and not args.mlff16_front:
        parser.error("MLFF16x branch diagnostics require --mlff16-front")
    if args.dump_mlff16 and not args.mlff16:
        parser.error("MLFF16x diagnostics require --mlff16")
    if args.dump_mlff8_branches and not args.mlff8_front:
        parser.error("MLFF8x branch diagnostics require --mlff8-front")
    if args.mlff8:
        args.stem_high = True
        args.merge_rgb = not args.shared_stem
    if args.dump_mlff8 and not args.mlff8:
        parser.error("MLFF8x tensor diagnostics require --mlff8")
    if args.merge_rgb and not args.stem_high:
        parser.error("The merged layout requires --stem-high")
    args.front = args.front or args.stem_high
    default_features = "coarse-attention-input.f32" if args.attention else "coarse-project-input.f32"
    if args.front:
        args.attention = True
        default_features = "mlff4-stem-input.f32" if args.stem_high else "mlff4-front-input.f32"
    if args.mlff8:
        default_features = "mlff8-front-input.f32" if args.mlff8_front else "mlff8-input.f32"
    raw_shapes = ((256, 32, 56), (384 if args.mlff16 else 96, 16, 28), (256, 4, 7))
    if args.mlff16:
        default_features = "mlff16-input.f32"
    if args.mlff16_front:
        default_features = "mlff16-front-input.f32"
        raw_shapes = ((256, 32, 56), (512, 16, 28), (128, 8, 14), (256, 4, 7))
    if args.mlff32:
        default_features = "mlff32-input.f32"
        raw_shapes = ((256, 32, 56), (512, 16, 28), (512, 8, 14), (256, 4, 7))
    if args.mlff32_front:
        default_features = "mlff32-front-input.f32"
        raw_shapes = ((256, 32, 56), (512, 16, 28), (1024, 8, 14), (256, 4, 7))
    if args.dpp_tail:
        boundary = "neck" if args.dpp_neck else "pool" if args.dpp_pool else "attention" if args.dpp_attention else "mlp" if args.dpp_mlp else "tail"
        default_features = "backbone-tail-input.f32" if args.backbone_tail else f"dpp-{boundary}-input.f32"
        if args.dpp_neck:
            raw_shapes = (*raw_shapes[:2], (64, 64, 112)) if args.backbone_tail else (*raw_shapes[:-1], (64, 64, 112))
        elif not args.dpp_pool:
            raw_shapes = (*raw_shapes, *((256, dim, dim) for dim in dpp_tail.GRIDS))
    rgb = np.memmap(args.rgb, mode="r", dtype=np.float32).reshape(-1, 3, HEIGHT, WIDTH)
    if args.native_rgb:
        features = np.empty((len(rgb), 0), dtype=np.float32)
    else:
        raw_counts = [int(np.prod(p)) for p in raw_shapes]
        feature_path = args.features or Path(default_features)
        features = np.memmap(feature_path, mode="r", dtype=np.float32)
        if args.mlff8_front:
            features = features.reshape(-1, sum(raw_counts))
        elif args.mlff8:
            features = features.reshape(-1, mlff8_tail.ACTIVE, mlff8_tail.H, mlff8_tail.W)
        elif args.front:
            feature_pixels = H * W // 4 if args.stem_high else H * W * 5 // 4
            features = features.reshape(-1, 64 * feature_pixels)
        else:
            features = features.reshape(-1, 131, H, W)
    if not len(features) or len(features) != len(rgb):
        raise ValueError("Expected matching nonempty inputs")
    if args.frames is not None and not 0 < args.frames <= len(features):
        raise ValueError("Frame limit outside fixture bounds")

    device = pyxrt.device(0)
    full_elf = args.tail.suffix == ".elf"
    if args.attention and not full_elf:
        parser.error("The attention runner requires a composed ELF image")
    if full_elf:
        combined = FullElf(device, args.tail)
        groups = [0, 0, 0]
    else:
        coarse = Command(device, args.coarse_build)
        tail = Command(device, args.tail)
        groups = [coarse.kernel.group_id(3), tail.kernel.group_id(3), tail.kernel.group_id(4)]
    source, shared, output = [
        XrtTransport(device, size * 2, pyxrt.bo.host_only, group)
        for size, group in zip((patch_elements(args.attention), LOW_SIZE + STEM_RGB_SIZE, HEIGHT * WIDTH), groups)
    ]
    if args.front:
        input_size = STEM_FEATURE_INPUT if args.stem_high and not args.shared_stem else FEATURE_INPUT
        frontend = XrtTransport(device, input_size * 2, pyxrt.bo.host_only, 0)
        frontend.host_bytes.fill(0)
        wire = frontend.host_bytes.view(ml_dtypes.bfloat16)
        if args.stem_high and not args.shared_stem:
            low = wire.reshape(LOW)[1:-1, 1:-1]
        else:
            high = wire[:LOW_OFFSET].reshape(HIGH)[1:-1, 1:-1]
            low = wire[LOW_OFFSET:].reshape(LOW)[1:-1, 1:-1]
        if args.mlff8:
            upstream = XrtTransport(device, mlff8_tail.INPUT_SIZE * 2, pyxrt.bo.host_only, 0)
            upstream.host_bytes.fill(0)
            upstream_view = upstream.host_bytes.view(ml_dtypes.bfloat16).reshape(mlff8_tail.FRAME)[3:-3, 3:-3]
            upstream_view[:, :, mlff8_tail.ACTIVE] = ml_dtypes.bfloat16(1)
            frontend.to_device(0, frontend.nbytes)
            if args.mlff8_front:
                raw = XrtTransport(device, mlff8_front.SOURCE_SIZE * 2, pyxrt.bo.host_only, 0)
                raw.host_bytes.fill(0)
                bfloat = raw.host_bytes.view(ml_dtypes.bfloat16)
                raw_planes = []
                for index, (offset, shape) in enumerate(zip(mlff8_front.OFFSETS, mlff8_front.PLANES)):
                    view = bfloat[offset:offset + int(np.prod(shape))].reshape(shape)
                    raw_planes.append(view[1:-1, 1:-1] if index < 2 else view)
                upstream.to_device(0, upstream.nbytes)
                if args.mlff16:
                    frame16 = mlff8_tail.MLFF16_FRAME
                    source16 = XrtTransport(device, int(np.prod(frame16)) * 2, pyxrt.bo.host_only, 0)
                    source16.host_bytes.fill(0)
                    lanes16 = source16.host_bytes.view(ml_dtypes.bfloat16).reshape(frame16)[3:-3, 3:-3]
                    lanes16[:, :, 384] = ml_dtypes.bfloat16(1)
                    raw.to_device(0, raw.nbytes)
                    raw_handle = raw.handle(0, raw.nbytes)
                    if args.mlff16_front:
                        front16 = XrtTransport(device, mlff16_front.SOURCE_SIZE * 2, pyxrt.bo.host_only, 0)
                        front16.host_bytes.fill(0)
                        wire16 = front16.host_bytes.view(ml_dtypes.bfloat16)
                        high16 = wire16[:mlff16_front.LOW_OFFSET].reshape(mlff16_front.HIGH)[1:-1, 1:-1]
                        low16 = wire16[mlff16_front.LOW_OFFSET:].reshape(mlff16_front.LOW)[1:-1, 1:-1]
                        frame_inputs = (raw_planes[0], high16, low16, raw_planes[2])
                        source16.to_device(0, source16.nbytes)
                        if args.mlff32:
                            frame32 = (mlff8_tail.MLFF32_ALIGNED_FRAME if args.mlff32_l1_aligned
                                       else mlff8_tail.MLFF32_FRAME)
                            source32 = XrtTransport(device, int(np.prod(frame32)) * 2, pyxrt.bo.host_only, 0)
                            source32.host_bytes.fill(0)
                            lanes32 = source32.host_bytes.view(ml_dtypes.bfloat16).reshape(frame32)[3:-3, 3:-3]
                            lanes32[:, :, 512] = ml_dtypes.bfloat16(1)
                            front16.to_device(0, front16.nbytes)
                            frame_inputs = (raw_planes[0], high16, lanes32[:, :, :512], raw_planes[2])
                            if args.mlff32_front:
                                shape32 = mlff32_front.HIGH_PADDED if args.backbone_tail else mlff32_front.HIGH
                                raw32 = XrtTransport(device, int(np.prod(shape32)) * 2, pyxrt.bo.host_only, 0)
                                high32 = raw32.host_bytes.view(ml_dtypes.bfloat16).reshape(shape32)
                                if args.backbone_tail:
                                    raw32.host_bytes.fill(0)
                                    raw32.to_device(0, raw32.nbytes)
                                    high32 = high32[1:-1, 1:-1]
                                source32.to_device(0, source32.nbytes)
                                frame_inputs = (raw_planes[0], high16, high32, raw_planes[2])
                                if args.dpp_tail:
                                    dpp_words = (dpp_attention.SOURCE_SIZE if args.dpp_attention else
                                                 dpp_mlp.SOURCE_SIZE if args.dpp_mlp else dpp_tail.SOURCE_SIZE)
                                    if args.dpp_neck:
                                        if args.native_rgb:
                                            dpp_words = backbone.WITH_STEM0_SIZE if args.shared_stem0 else backbone.ALL_SIZE
                                        else:
                                            dpp_words = backbone.TAIL_SIZE if args.backbone_tail else dpp_neck.SOURCE_SIZE
                                    weight_words = 0 if dma_weights is None else dma_weights.size
                                    dpp = XrtTransport(device, (dpp_words + weight_words) * 2, pyxrt.bo.host_only, 0)
                                    dpp_wire = dpp.host_bytes.view(ml_dtypes.bfloat16)
                                    mid = dpp_wire[:dpp_tail.PIXELS * dpp_tail.CHANNELS].reshape(mlff8_front.DPP)
                                    branch_shapes = [(g, g, dpp_tail.CHANNELS) for g in dpp_tail.GRIDS]
                                    branch_offsets = (dpp_attention.POOLED if args.dpp_attention else
                                                      dpp_mlp.BRANCH_RESIDUAL if args.dpp_mlp else dpp_mlp.BRANCH_OUT)
                                    if args.dpp_pool:
                                        branch_offsets = ()
                                    dpp_views = [mid, *(dpp_wire[base:base + int(np.prod(shape))].reshape(shape)
                                                        for base, shape in zip(branch_offsets, branch_shapes))]
                                    if args.dpp_neck:
                                        stem_end = dpp_neck.STEM_OFFSET + int(np.prod(dpp_neck.STEM))
                                        dpp_views = [dpp_wire[dpp_neck.STEM_OFFSET:stem_end].reshape(dpp_neck.STEM)]
                                        if args.backbone_tail:
                                            dpp_wire[stem_end:dpp_words].fill(0)
                                            if dma_weights is not None:
                                                dpp_wire[dpp_words:].view(np.uint16)[:] = dma_weights
                                            start = stem_end * 2
                                            dpp.to_device(start, dpp.nbytes - start)
                                    dpp_handle = dpp.handle(0, dpp.nbytes)
                                    supplied32 = () if args.backbone_tail else (high32,)
                                    frame_inputs = (raw_planes[0], high16, *supplied32, *dpp_views)
                                    combined.bind(dpp, raw32, source32, front16, source16, raw, upstream,
                                                  frontend, source, shared, output)
                                else:
                                    combined.bind(raw32, source32, front16, source16, raw, upstream,
                                                  frontend, source, shared, output)
                            else:
                                combined.bind(source32, front16, source16, raw, upstream, frontend, source, shared, output)
                        else:
                            combined.bind(front16, source16, raw, upstream, frontend, source, shared, output)
                    else:
                        frame_inputs = (raw_planes[0], lanes16[:, :, :384], raw_planes[2])
                        combined.bind(source16, raw, upstream, frontend, source, shared, output)
                else:
                    frame_inputs = raw_planes
                    combined.bind(raw, upstream, frontend, source, shared, output)
            else:
                combined.bind(upstream, frontend, source, shared, output)
        else:
            combined.bind(frontend, source, shared, output)
    elif full_elf:
        combined.bind(source, shared, output)
    else:
        coarse.bind(source, shared)
        tail.bind(shared, output)

    source.host_bytes.fill(0)
    shared.host_bytes.fill(0)
    pad = 3 if args.attention else 1
    features_plane = source.host_bytes.view(ml_dtypes.bfloat16).reshape(patch_shape(args.attention))
    packed = features_plane[pad:pad+H, pad:pad+W, :131]
    if args.attention:
        features_plane[pad:pad+H, pad:pad+W, 67 if args.merge_rgb else 131] = ml_dtypes.bfloat16(1)
    rgb_plane = shared.host_bytes.view(ml_dtypes.bfloat16)[LOW_SIZE:].reshape(STEM_RGB_FRAME)
    pixels = rgb_plane[STEM_MARGIN:STEM_MARGIN+HEIGHT, STEM_MARGIN:STEM_MARGIN+WIDTH]
    pixels[:, :, 3] = ml_dtypes.bfloat16(1)
    coarse_plane = shared.host_bytes.view(ml_dtypes.bfloat16)[:LOW_SIZE].reshape(LOW_FRAME)[4:4+H, 4:4+W]
    coarse_plane[:, :, 32] = ml_dtypes.bfloat16(1)
    if args.front:
        source.to_device(0, source.nbytes)
    shared.to_device(0, shared.nbytes)
    shared_handle = shared.handle(0, shared.nbytes)
    to_device = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
    if args.mlff32:
        front16_handle = front16.handle(0, front16.nbytes)
    matte = output.host_bytes.view(ml_dtypes.bfloat16).reshape(HEIGHT, WIDTH)
    prep, calls, end_to_end, history = [], [], [], []

    if args.native_rgb:
        feature_bytes = 0
    elif args.mlff16:
        earlier = front16 if args.mlff16_front else source16
        feature_bytes = earlier.nbytes + raw.nbytes - int(np.prod(mlff8_front.LOW)) * 2
        if args.mlff32:
            mlff32_input = raw32 if args.mlff32_front else source32
            feature_bytes += (0 if args.backbone_tail else mlff32_input.nbytes) - int(np.prod(mlff16_front.LOW)) * 2
        if args.dpp_neck:
            feature_bytes += int(np.prod(dpp_neck.STEM)) * 2 - int(np.prod(mlff8_front.DPP)) * 2
        elif args.dpp_tail:
            feature_bytes += 0 if args.dpp_pool else dpp_tail.SOURCE_SIZE * 2 - int(np.prod(mlff8_front.DPP)) * 2
    elif args.mlff8_front:
        feature_bytes = raw.nbytes
    elif args.mlff8:
        feature_bytes = upstream.nbytes
    else:
        feature_bytes = frontend.nbytes if args.front else source.nbytes
    print(json.dumps({"feature_input_bytes": feature_bytes,
                      "branch_scratch_bytes": source.nbytes if args.front else 0, "shared_bo_bytes": shared.nbytes,
                      "shared_feature_payload_bytes": H * W * 32 * 2, "output_bytes": output.nbytes}),
          flush=True)

    def invoke():
        begin = clock_gettime_ns(CLOCK_MONOTONIC_RAW)
        if full_elf:
            combined.execute()
            midpoint = begin
        else:
            coarse.execute()
            midpoint = clock_gettime_ns(CLOCK_MONOTONIC_RAW)
            # The tail reads the projection from the same DMA address.
            tail.execute()
        output.from_device(0, output.nbytes)
        end = clock_gettime_ns(CLOCK_MONOTONIC_RAW)
        return begin, midpoint, end

    profile_names = PROFILE_STAGES
    if args.profile_stdc67:
        labels = [stage.key.split("/")[0] + "_" + stage.key.split("/")[1].replace(".", "_")
                  for stage in backbone.TAIL]
        profile_names = (*PROFILE_STAGES[:3], *(f"stdc_{name}" for name in labels), *PROFILE_STAGES[4:])
    stage_commands = combined.stage_runs(profile_names) if args.stage_timings is not None else {}
    load_commands = {}
    if args.pdi_timings is not None:
        load_commands = combined.stage_runs([f"load_{name}" for name in (*PROFILE_STAGES, "all")])
    stride2 = {}
    if args.dump_stdc_stride2:
        stride2 = {stage.key: (stage.dst, []) for stage in backbone.fused_downsample(backbone.ALL)
                   if stage.kind == "downsample"}
    counters = []
    backbone_file = args.dump_backbone.open("wb") if args.dump_backbone is not None else None
    mid_file = args.dump_dpp_mid.open("wb") if args.dump_dpp_mid is not None else None
    pool_file = args.dump_dpp_pool.open("wb") if args.dump_dpp_pool is not None else None
    attention_file = args.dump_dpp_attention.open("wb") if args.dump_dpp_attention is not None else None
    mlp_file = args.dump_dpp_mlp.open("wb") if args.dump_dpp_mlp is not None else None
    dpp_file = args.dump_dpp.open("wb") if args.dump_dpp is not None else None
    mlff32_branches_file = args.dump_mlff32_branches.open("wb") if args.dump_mlff32_branches is not None else None
    mlff32_file = args.dump_mlff32.open("wb") if args.dump_mlff32 is not None else None
    mlff16_branches_file = args.dump_mlff16_branches.open("wb") if args.dump_mlff16_branches is not None else None
    mlff16_file = args.dump_mlff16.open("wb") if args.dump_mlff16 is not None else None
    mlff8_branch_file = args.dump_mlff8_branches.open("wb") if args.dump_mlff8_branches is not None else None
    mlff8_file = args.dump_mlff8.open("wb") if args.dump_mlff8 is not None else None
    branch_file = args.dump_branches.open("wb") if args.dump_branches is not None else None
    coarse_file = args.dump_coarse.open("wb") if args.dump_coarse is not None else None
    try:
        with args.output.open("wb") as dest:
            for values, color in zip(features[:args.frames], rgb[:args.frames]):
                start = perf_counter_ns()
                if args.native_rgb:
                    pass
                elif args.mlff8_front:
                    for dst, src, shape in zip(frame_inputs, np.split(values, np.cumsum(raw_counts[:-1])), raw_shapes):
                        np.copyto(dst, src.reshape(shape).transpose(1, 2, 0), casting="unsafe")
                    if args.mlff16:
                        raw_handle.sync(to_device, mlff8_front.OFFSETS[1] * 2, 0)
                        base = mlff8_front.OFFSETS[2] * 2
                        if args.dpp_neck:
                            offset = dpp_neck.STEM_OFFSET * 2
                            dpp_handle.sync(to_device, int(np.prod(dpp_neck.STEM)) * 2, offset)
                        elif args.dpp_mlp:
                            dpp_handle.sync(to_device, dpp_tail.PIXELS * dpp_tail.CHANNELS * 2, 0)
                            if not args.dpp_pool:
                                offset = (dpp_attention.POOLED_START if args.dpp_attention else dpp_mlp.RESIDUAL_START) * 2
                                dpp_handle.sync(to_device, dpp.nbytes - offset, offset)
                        elif args.dpp_tail:
                            dpp.to_device(0, dpp.nbytes)
                        else:
                            raw_handle.sync(to_device, raw.nbytes - base, base)
                        if args.mlff32:
                            front16_handle.sync(to_device, mlff16_front.LOW_OFFSET * 2, 0)
                            if not args.backbone_tail:
                                mlff32_input.to_device(0, mlff32_input.nbytes)
                        else:
                            front_input = front16 if args.mlff16_front else source16
                            front_input.to_device(0, front_input.nbytes)
                    else:
                        raw.to_device(0, raw.nbytes)
                elif args.mlff8:
                    np.copyto(upstream_view[:, :, :mlff8_tail.ACTIVE], values.transpose(1, 2, 0), casting="unsafe")
                    upstream.to_device(0, upstream.nbytes)
                elif args.front:
                    high_size = 0 if args.stem_high else 64 * H * W
                    if high_size:
                        h = values[:high_size].reshape(64, H, W).transpose(1, 2, 0)
                        np.copyto(high, h, casting="unsafe")
                    l = values[high_size:].reshape(64, H // 2, W // 2).transpose(1, 2, 0)
                    np.copyto(low, l, casting="unsafe")
                    frontend.to_device(0, frontend.nbytes)
                else:
                    np.copyto(packed, values.transpose(1, 2, 0), casting="unsafe")
                    source.to_device(0, source.nbytes)
                np.copyto(pixels[:, :, :3], color.transpose(1, 2, 0), casting="unsafe")
                shared_handle.sync(to_device, STEM_RGB_SIZE * 2, LOW_SIZE * 2)
                prep.append((perf_counter_ns() - start) / 1e6)
                begin, _, end = invoke()
                calls.append((end - begin) / 1e6)
                alpha = matte.astype(np.float32)
                end_to_end.append((perf_counter_ns() - start) / 1e6)
                if not np.isfinite(alpha).all():
                    raise ValueError("Non-finite alpha")
                alpha.tofile(dest)
                if stride2:
                    dpp.from_device(0, dpp.nbytes)
                    for dst, samples in stride2.values():
                        size = int(np.prod(dst.frame))
                        grid = dpp_wire[dst.offset:dst.offset + size].reshape(dst.frame)
                        samples.append(grid[1:-1, 1:-1, :2 * dst.channels].astype(np.float32))
                if backbone_file is not None:
                    raw32.from_device(0, raw32.nbytes)
                    high32.transpose(2, 0, 1).astype(np.float32).tofile(backbone_file)
                if mid_file is not None or pool_file is not None or attention_file is not None or mlp_file is not None:
                    dpp.from_device(0, dpp.nbytes)
                    if mid_file is not None:
                        mid.transpose(2, 0, 1).astype(np.float32).tofile(mid_file)
                    for file, offsets in ((pool_file, dpp_attention.POOLED),
                                          (attention_file, dpp_mlp.BRANCH_RESIDUAL), (mlp_file, dpp_mlp.BRANCH_OUT)):
                        if file is not None:
                            for off, shape in zip(offsets, branch_shapes):
                                out = dpp_wire[off:off + int(np.prod(shape))].reshape(shape)
                                out.transpose(2, 0, 1).astype(np.float32).tofile(file)
                if dpp_file is not None:
                    raw.from_device(0, raw.nbytes)
                    raw_planes[2].transpose(2, 0, 1).astype(np.float32).tofile(dpp_file)
                if mlff32_branches_file is not None:
                    source32.from_device(0, source32.nbytes)
                    lanes32[:, :, :512].transpose(2, 0, 1).astype(np.float32).tofile(mlff32_branches_file)
                if mlff32_file is not None:
                    front16.from_device(0, front16.nbytes)
                    low16.transpose(2, 0, 1).astype(np.float32).tofile(mlff32_file)
                if mlff16_branches_file is not None:
                    source16.from_device(0, source16.nbytes)
                    lanes16[:, :, :384].transpose(2, 0, 1).astype(np.float32).tofile(mlff16_branches_file)
                if mlff16_file is not None:
                    raw.from_device(0, raw.nbytes)
                    raw_planes[1].transpose(2, 0, 1).astype(np.float32).tofile(mlff16_file)
                if mlff8_branch_file is not None:
                    upstream.from_device(0, upstream.nbytes)
                    upstream_view[:, :, :mlff8_tail.ACTIVE].transpose(2, 0, 1).astype(np.float32).tofile(mlff8_branch_file)
                if mlff8_file is not None:
                    frontend.from_device(0, frontend.nbytes)
                    low.transpose(2, 0, 1).astype(np.float32).tofile(mlff8_file)
                if branch_file is not None:
                    source.from_device(0, source.nbytes)
                    if args.merge_rgb:
                        active = features_plane[pad:pad+H, pad:pad+W]
                        chunks = (active[:, :, :64], active[:, :, 72:], active[:, :, 64:67])
                    else:
                        chunks = (packed,)
                    for part in chunks:
                        part.transpose(2, 0, 1).astype(np.float32).tofile(branch_file)
                if coarse_file is not None or args.cycles:
                    shared.from_device(0, LOW_SIZE * 2)
                    if coarse_file is not None:
                        coarse_plane[:, :, :32].transpose(2, 0, 1).astype(np.float32).tofile(coarse_file)
                    if args.cycles:
                        masks = np.stack((coarse_plane[:, 0::8, 33:36], coarse_plane[:, 1::8, 33:36]))
                        digits = np.asarray(masks, dtype=np.int32)
                        counters.append(digits @ np.array([1, 128, 16384], dtype=np.int32))
        if args.dump_dpp_activation_workspace:
            dpp.from_device(0, dpp.nbytes)
            begin = dpp_mlp.BRANCH_ACT[0]
            dpp_wire[begin:dpp_mlp.RESIDUAL_START].view(np.uint16).tofile(args.dump_dpp_activation_workspace)
        for _ in range(5):
            invoke()
        history.extend(invoke() for _ in range(args.passes))
        if stage_commands:
            expected = matte.view(np.uint16).copy()
            samples = {name: [] for name in stage_commands}
            for _ in range(5 + args.passes):
                for name, command in stage_commands.items():
                    start = clock_gettime_ns(CLOCK_MONOTONIC_RAW)
                    command.execute()
                    samples[name].append((clock_gettime_ns(CLOCK_MONOTONIC_RAW) - start) / 1e6)
                output.from_device(0, output.nbytes)
                if not np.array_equal(matte.view(np.uint16), expected):
                    raise RuntimeError("Segmented execution changed alpha")
            args.stage_timings.write_text(
                json.dumps({name: stats(times[5:]) for name, times in samples.items()}, indent=2) + "\n")
        if load_commands:
            expected = matte.view(np.uint16).copy()
            samples = {name: [] for name in load_commands}
            for _ in range(5 + args.passes):
                for name, command in load_commands.items():
                    start = clock_gettime_ns(CLOCK_MONOTONIC_RAW)
                    command.execute()
                    samples[name].append((clock_gettime_ns(CLOCK_MONOTONIC_RAW) - start) / 1e6)
            output.from_device(0, output.nbytes)
            if not np.array_equal(matte.view(np.uint16), expected):
                raise RuntimeError("Configuration-only execution wrote to alpha")
            args.pdi_timings.write_text(
                json.dumps({name: stats(times[5:]) for name, times in samples.items()}, indent=2) + "\n")
    finally:
        for file in (backbone_file, mid_file, pool_file, attention_file):
            if file is not None:
                file.close()
        if mlp_file is not None:
            mlp_file.close()
        if dpp_file is not None:
            dpp_file.close()
        if mlff32_branches_file is not None:
            mlff32_branches_file.close()
        if mlff32_file is not None:
            mlff32_file.close()
        if mlff16_branches_file is not None:
            mlff16_branches_file.close()
        if mlff16_file is not None:
            mlff16_file.close()
        if mlff8_branch_file is not None:
            mlff8_branch_file.close()
        if mlff8_file is not None:
            mlff8_file.close()
        if branch_file is not None:
            branch_file.close()
        if coarse_file is not None:
            coarse_file.close()
    if stride2:
        np.savez(args.dump_stdc_stride2, **{key: np.stack(samples) for key, (_, samples) in stride2.items()})
    if args.timeline is not None:
        with args.timeline.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("frame", "start_mono_raw_ns", "end_mono_raw_ns", "coarse_end_mono_raw_ns"))
            writer.writerows((i, lo, hi, mid) for i, (lo, mid, hi) in enumerate(history))
    if counters:
        by_stage = np.moveaxis(np.stack(counters), 1, 0).reshape(2, -1)
        if np.any(by_stage <= 0):
            parser.error("The ELF did not produce valid cycle data")
        print(json.dumps({name: {"median_cycles": float(np.median(samples)),
                                 "p95_cycles": float(np.percentile(samples, 95)), "max_cycles": int(samples.max())}
                          for name, samples in zip(("attention", "projection"), by_stage)}))
    print(json.dumps({"unique_frames": len(calls), "pack": stats(prep), "verify_xrt": stats(calls),
                      "distinct_frames_including_conversion": stats(end_to_end),
                      "warm_repeated_dispatch": stats([(c - a) / 1e6 for a, _, c in history]),
                      "coarse_call": None if full_elf else stats([(b - a) / 1e6 for a, b, _ in history]),
                      "tail_call": None if full_elf else stats([(c - b) / 1e6 for _, b, c in history])}))


if __name__ == "__main__":
    main()
