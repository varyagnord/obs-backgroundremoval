"""Await completion tokens before a subsequent frame can reuse shim descriptors."""
import argparse
from pathlib import Path
import re


def collect_shim_tokens(sequence, ports):
    body = sequence.group()
    frees = r"(?m)^([ \t]*)aiex\.dma_free_task\((%\w+)\)([^\n]*)$"
    completed = set(re.findall(r"aiex\.dma_await_task\((%\w+)\)", body))
    outstanding = {free[2] for free in re.finditer(frees, body)} - completed
    if not outstanding:
        return body

    definitions = (r'(?ms)^([ \t]*)(?P<id>%\w+) = aiex\.dma_configure_task_for @(?P<port>"[^"\n]+"|[\w.]+) '
                   r'\{\n.*?^\1\}(?: \{(?P<attrs>[^\n]*)\})?(?P<location> loc\([^\n]*\))?$')
    if ports is not None:
        outstanding &= {task["id"] for task in re.finditer(definitions, body) if task["port"].strip('"') in ports}
    found = set()

    def request_token(task):
        if task["id"] not in outstanding:
            return task.group()
        attrs = [] if task["attrs"] is None else [attr.strip() for attr in task["attrs"].split(",")]
        attrs = [attr for attr in attrs if not attr.startswith("issue_token")]
        attrs.insert(0, "issue_token = true")
        closing = task.start("attrs") - 2 if task["attrs"] is not None else task.start("location")
        if closing == -1:
            closing = task.end()
        found.add(task["id"])
        return task.string[task.start():closing] + " {" + ", ".join(attrs) + "}" + (task["location"] or "")

    body = re.sub(definitions, request_token, body)
    if found != outstanding:
        raise ValueError(f"Missing shim configurations in {sequence[1]} for {sorted(outstanding - found)}")

    def wait_for_completion(free):
        if free[2] not in outstanding:
            return free.group()
        return f"{free[1]}aiex.dma_await_task({free[2]}){free[3]}\n{free.group()}"

    return re.sub(frees, wait_for_completion, body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--warned-ports", type=Path)
    parser.add_argument("--wait-port", action="append", default=[])
    args = parser.parse_args()
    ports = None
    if args.warned_ports is not None:
        ports = set(re.findall(r"warning: [^@\n]+@([^:\n]+): reuses buffer descriptor", args.warned_ports.read_text()))
        if not ports:
            raise ValueError("The log contains no shim descriptor reuse warnings")
    if args.wait_port:
        ports = (ports or set()) | set(args.wait_port)
    sequences = r"(?ms)^    aie\.runtime_sequence @(\w+)\([^\n]*\n.*?^    \}[^\n]*$"
    source = re.sub(sequences, lambda sequence: collect_shim_tokens(sequence, ports), args.input.read_text())
    args.output.write_text(source)


if __name__ == "__main__":
    main()
