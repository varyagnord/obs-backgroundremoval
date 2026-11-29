"""Create and validate native BFP16 EBS8 panels for the last two convolutions."""
import numpy as np
from design import HERE, parameters
from coarse_project import packed_source_digest
from mlff16_front import pack_pointwise

PACKED = HERE / "head-bfp16-weights.npz"
FIRST = 27 * 64
SECOND = 9 * 64


def pack_weights():
    coeff = parameters()
    bias_start = FIRST + SECOND
    b0, b1, projection = np.split(coeff[bias_start:bias_start + 72], [32, 64])
    matrices = {}
    for name, original, bias in (("first", coeff[:FIRST], b0), ("second", coeff[FIRST:bias_start], b1)):
        transposed = original.reshape(-1, 8, 8).transpose(0, 2, 1).reshape(-1)
        matrices[name] = np.concatenate((bias, bias, transposed))[None, :]
    packed = pack_pointwise(matrices, {"first": 1, "second": 1}, 64, "mlff8_front_pack.o")
    np.savez(PACKED, first=packed["first"], second=packed["second"], projection=np.pad(projection, (0, 56)),
             source_sha256=packed_source_digest([coeff]))


def load_weights(coeff):
    with np.load(PACKED, allow_pickle=False) as packed:
        if packed["source_sha256"].item() != packed_source_digest([coeff]):
            raise ValueError("Stale packed head weights")
        data = tuple(packed[name] for name in ("first", "second", "projection"))
    if tuple(len(x) for x in data) != (1152, 512, 64):
        raise ValueError("Unexpected packed head layout")
    return np.concatenate(data)


if __name__ == "__main__":
    pack_weights()
