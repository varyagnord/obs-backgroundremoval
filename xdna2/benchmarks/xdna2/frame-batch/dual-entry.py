"""Keep the single-frame XRT entry and add the completed two-frame entry."""
import argparse
from pathlib import Path
import re


SEQUENCE = re.compile(r"(?ms)^    aie\.runtime_sequence @(\w+)\([^\n]*\n.*?^    \}[^\n]*\n")


def dual_entry(single, batch):
    main = "compose_sequence"
    functions = {sequence[1]: sequence.group() for sequence in SEQUENCE.finditer(batch)}
    batch_entry = functions[main].replace(f"@{main}(", "@compose_pair(", 1)
    calls = set(re.findall(r"aiex\.run @(\w+)\(", batch_entry))
    batch_entry = re.sub(r"(aiex\.run @)(\w+)(\()", r"\1pair_\2\3", batch_entry)
    definitions = set()

    def add_pair_entry(sequence):
        name = sequence[1]
        if name == main:
            return sequence.group() + batch_entry
        if name in calls:
            definitions.add(name)
            return sequence.group() + functions[name].replace(f"@{name}(", f"@pair_{name}(", 1)
        return sequence.group()

    result = SEQUENCE.sub(add_pair_entry, single)
    if definitions != calls or result.count("aie.runtime_sequence @compose_pair(") != 1:
        raise ValueError("Missing batch runtime definitions in the single-frame graph")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("single", type=Path)
    parser.add_argument("batch", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(dual_entry(args.single.read_text(), args.batch.read_text()))


if __name__ == "__main__":
    main()
