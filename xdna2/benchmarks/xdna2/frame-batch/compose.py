"""Run two frames per configuration with independent frame buffers."""
import argparse
from pathlib import Path
import re


def second_frame(text, arguments):
    return re.sub(r"%arg(\d+)\b", lambda match: f"%arg{arguments + int(match[1])}", text)


def compose(source, reconfigure):
    entry, = re.finditer(
        r"(?ms)^    aie\.runtime_sequence @compose_sequence\(([^\n]+)\) \{\n(.*?)^    \} loc\(", source)
    signature, sequence = entry.groups()
    arguments = len(re.findall(r"%arg\d+: memref<\d+xui16>", signature))
    if arguments != 11:
        raise ValueError(f"Expected eleven frame buffers, found {arguments}")
    stages = list(re.finditer(r"(?ms)^(      aiex\.configure @(\w+) \{\n)(.*?)(^      \}[^\n]*\n)", sequence))
    if not stages or sequence != "".join(stage.group() for stage in stages):
        raise ValueError("The frame entry must consist of configuration calls")
    if reconfigure - {stage[2] for stage in stages}:
        raise ValueError("Unknown configuration for repeated loading")

    pairs = []
    for stage in stages:
        header, name, body, footer = stage.groups()
        if not body or any(not line.startswith("        aiex.run ") for line in body.splitlines()):
            raise ValueError(f"Expected runtime calls in {name}")
        second = second_frame(body, arguments)
        if name in reconfigure:
            pairs.extend((stage.group(), header + second + footer))
        else:
            pairs.append(header + body + second + footer)

    source = source[:entry.start(2)] + "".join(pairs) + source[entry.end(2):]
    return source[:entry.end(1)] + ", " + second_frame(signature, arguments) + source[entry.end(1):]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reconfigure", nargs="*", default=[])
    args = parser.parse_args()
    args.output.write_text(compose(args.input.read_text(), set(args.reconfigure)))


if __name__ == "__main__":
    main()
