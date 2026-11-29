"""Bind the packed layout once when both frames use the same model weights."""
from collections import Counter
import re


PAIR_ENTRY_PREFIX = "compose_pair_shared_weights_"
SHARED_SINGLE_ENTRY = "compose_sequence_shared_weights"
SHARED_TRIPLET_ENTRY = "compose_triplet_shared_weights"
SEQUENCE = re.compile(r"(?ms)^    aie\.runtime_sequence @(\w+)\([^\n]*\n.*?^    \}[^\n]*\n")
STAGE = re.compile(r"(?ms)^(      aiex\.configure @\w+ \{\n)(.*?)(^      \}[^\n]*\n)")
SYMBOL = r'@("?\w+"?)'
ALLOCATION = re.compile(r"aie\.shim_dma_allocation " + SYMBOL + r"\(%\w+, (MM2S|S2MM), \d+\)")
ROUTE_SOURCE = re.compile(r"aie\.route from " + SYMBOL + r" to ")
TASK = re.compile(r"aiex\.dma_configure_task_for " + SYMBOL)
DESCRIPTOR = re.compile(
    r" +aie\.dma_bd\((?P<argument>%\w+) : (?P<type>memref<\d+xui16>)"
    r" offset = (?P<offset>\d+) len = \d+ sizes = \[(?P<sizes>[\d, ]+)\]"
    r" strides = \[(?P<strides>[\d, ]+)\]\)"
)
CALL = re.compile(r"(?P<call> +aiex\.run @(?P<name>\w+)\([^)]*)\) : \((?P<types>[^)]*)\)")

def shift_frame_arguments(text, shift):
    return re.sub(r"%arg(\d+)\b", lambda match: f"%arg{shift + int(match[1])}", text)


def append_weight_argument(header, name, weights):
    prefix, separator, suffix = header.rpartition(") {")
    if not separator:
        raise ValueError(f"Unknown signature in {name}")
    return f"{prefix}, %weights: {weights}{separator}{suffix}"


def split_pair_weights(source, weight_words):
    signatures = {sequence[1]: sequence[0].splitlines(keepends=True)[0] for sequence in SEQUENCE.finditer(source)}
    entry = f"{PAIR_ENTRY_PREFIX}{weight_words}"
    sizes = [int(words) for words in re.findall(r"memref<(\d+)xui16>", signatures["compose_pair"])]
    if len(sizes) != 22 or sizes[:11] != sizes[11:] or not 0 < weight_words < sizes[0]:
        raise ValueError("Unexpected paired frame layout")
    work_words = sizes[0] - weight_words
    combined = f"memref<{sizes[0]}xui16>"
    workspace = f"memref<{work_words}xui16>"
    weights = f"memref<{weight_words}xui16>"
    allocations = dict(ALLOCATION.findall(source))
    route_sources = set(ROUTE_SOURCE.findall(source))
    consumers = set()
    transformed = {}

    def split_sequence(sequence):
        name = sequence[1]
        header, *body = sequence[0].splitlines(keepends=True)
        rewritten = []
        port = None
        for line in body:
            task = TASK.search(line)
            if task:
                port = task[1]
            if combined in line:
                descriptor = DESCRIPTOR.match(line)
                if not descriptor or descriptor["type"] != combined or not port:
                    raise ValueError(f"Unknown work-buffer use in {name}: {line.strip()}")
                offset = int(descriptor["offset"])
                sizes = map(int, descriptor["sizes"].split(", "))
                strides = map(int, descriptor["strides"].split(", "))
                end = offset + sum((size - 1) * stride for size, stride in zip(sizes, strides, strict=True))
                if offset >= work_words:
                    # A source endpoint or an explicit MM2S allocation is read by the NPU.
                    direction = allocations.get(port, "MM2S" if port in route_sources else None)
                    if direction != "MM2S" or end >= work_words + weight_words:
                        raise ValueError(f"Invalid weight DMA in {name}: {line.strip()}")
                    start, stop = descriptor.start("argument"), descriptor.end("offset")
                    line = f"{line[:start]}%weights : {weights} offset = {offset - work_words}{line[stop:]}"
                    consumers.add(name)
                elif end >= work_words:
                    raise ValueError(f"DMA spans workspace and weights in {name}: {line.strip()}")
            rewritten.append(line.replace(combined, workspace))
        header = header.replace(combined, workspace)
        if name in consumers:
            header = append_weight_argument(header, name, weights)
        return header + "".join(rewritten)

    for sequence in SEQUENCE.finditer(source):
        if sequence[1].startswith("pair_"):
            transformed[sequence[1]] = split_sequence(sequence)
    if not consumers:
        raise ValueError("The paired entry has no weight DMA")

    def rewrite(sequence):
        name = sequence[1]
        if name != "compose_pair":
            return transformed.get(name, sequence[0])
        header, *body = sequence[0].replace(combined, workspace).splitlines(keepends=True)
        header = append_weight_argument(header.replace(f"@{name}(", f"@{entry}("), name, weights)
        rewritten = [header]
        calls = Counter()
        for line in body:
            call = CALL.match(line)
            if call and call["name"] in consumers:
                line = (f"{call['call']}, %weights) : ({call['types']}, {weights})"
                        f"{line[call.end():]}")
                calls[call["name"]] += 1
            rewritten.append(line)
        if calls.keys() != consumers or any(count != 2 for count in calls.values()):
            raise ValueError(f"Missing paired weight arguments: {dict(calls)}")
        return "".join(rewritten)

    return SEQUENCE.sub(rewrite, source), entry


def add_shared_single_entry(source, weight_words):
    """Use the first call of each paired stage with an independent weight argument."""
    sequences = {sequence[1]: sequence for sequence in SEQUENCE.finditer(source)}
    original = sequences["compose_sequence"]
    pair = sequences[f"{PAIR_ENTRY_PREFIX}{weight_words}"]
    header, *_, footer = original[0].splitlines(keepends=True)
    pair_header, *pair_body, _ = pair[0].splitlines(keepends=True)
    (combined, *other_sizes) = re.findall(r"memref<(\d+)xui16>", header)
    if len(other_sizes) != 10 or int(combined) <= weight_words:
        raise ValueError("Unexpected single-frame argument layout")
    expected_sizes = [int(combined) - weight_words, *map(int, other_sizes)]
    paired_sizes = list(map(int, re.findall(r"memref<(\d+)xui16>", pair_header)))
    if paired_sizes != expected_sizes * 2 + [weight_words]:
        raise ValueError("The single and paired entries have different frame layouts")
    header = header.replace("@compose_sequence(", f"@{SHARED_SINGLE_ENTRY}(", 1)
    header = header.replace(f"memref<{combined}xui16>", f"memref<{expected_sizes[0]}xui16>", 1)
    header = append_weight_argument(header, SHARED_SINGLE_ENTRY, f"memref<{weight_words}xui16>")

    body = "".join(pair_body)
    stages = list(STAGE.finditer(body))
    if not stages or body != "".join(stage[0] for stage in stages):
        raise ValueError("The paired entry contains an unknown configuration")

    single_stages = []
    for stage in stages:
        calls = stage[2].splitlines(keepends=True)
        if not calls or len(calls) % 2 or any(not call.startswith("        aiex.run ") for call in calls):
            raise ValueError(f"Invalid pair of stages in {stage[1].strip()}")
        half = len(calls) // 2
        first, second = calls[:half], calls[half:]
        if any(shift_frame_arguments(call, 11) != duplicate for call, duplicate in zip(first, second, strict=True)):
            raise ValueError(f"Two frame layouts differ in {stage[1].strip()}")
        single_stages.append(stage[1] + "".join(first) + stage[3])

    addition = header + "".join(single_stages) + footer
    return source[:original.end()] + addition + source[original.end():]


def add_triplet_entry(source, weight_words):
    """Run the same configured stages over three independent frames."""
    pair_name = f"{PAIR_ENTRY_PREFIX}{weight_words}"
    pair, = (entry for entry in SEQUENCE.finditer(source) if entry[1] == pair_name)
    header, *lines, footer = pair[0].splitlines(keepends=True)
    _, opening, tail = header.partition(f"@{pair_name}(")
    signature, closing, _ = tail.rpartition(") {")
    if not opening or not closing:
        raise ValueError("Unexpected paired entry header")
    arguments = signature.split(", ")
    first, second = arguments[:11], arguments[11:22]
    if (len(arguments) != 23 or arguments[-1] != f"%weights: memref<{weight_words}xui16>"
            or second != [shift_frame_arguments(argument, 11) for argument in first]):
        raise ValueError("Unexpected paired entry signature")
    third = [shift_frame_arguments(argument, 22) for argument in first]
    header = header.replace(f"@{pair_name}(", f"@{SHARED_TRIPLET_ENTRY}(", 1)
    header = header.replace(signature, ", ".join([*first, *second, *third, arguments[-1]]), 1)

    body = "".join(lines)
    stages = list(STAGE.finditer(body))
    if not stages or body != "".join(stage[0] for stage in stages):
        raise ValueError("The paired entry contains an unknown configuration")
    triplet = [header]
    for stage in stages:
        calls = stage[2].splitlines(keepends=True)
        if not calls or len(calls) % 2 or any(not call.startswith("        aiex.run ") for call in calls):
            raise ValueError(f"Expected paired runtime calls in {stage[1].strip()}")
        half = len(calls) // 2
        if [shift_frame_arguments(call, 11) for call in calls[:half]] != calls[half:]:
            raise ValueError(f"Paired calls differ in {stage[1].strip()}")
        triplet.extend((stage[1], stage[2], shift_frame_arguments("".join(calls[:half]), 22), stage[3]))
    triplet.append(footer)
    return source[:pair.end()] + "".join(triplet) + source[pair.end():]
