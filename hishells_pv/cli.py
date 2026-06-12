"""Small command dispatcher for the report-facing HIShells-PV workflow."""

from __future__ import annotations

import runpy
import sys


COMMANDS = {
    "generate": "hishells_pv.pipeline.generate",
    "train": "hishells_pv.train.torch",
    "infer": "hishells_pv.infer.infer_pv",
    "calibrate": "hishells_pv.infer.calibrate",
    "postprocess": "hishells_pv.infer.postprocess",
    "aggregate-all": "hishells_pv.infer.aggregate",
}


def _print_help() -> None:
    names = ", ".join(COMMANDS)
    print("Usage: python -m hishells_pv.cli <command> [args...]")
    print(f"Commands: {names}")


def dispatch(command: str, argv: list[str] | None = None) -> None:
    module = COMMANDS.get(command)
    if module is None:
        _print_help()
        raise SystemExit(f"Unknown command: {command}")
    args = list(sys.argv[1:] if argv is None else argv)
    sys.argv = [command, *args]
    runpy.run_module(module, run_name="__main__")


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        _print_help()
        return
    command = args.pop(0)
    dispatch(command, args)


def generate() -> None:
    dispatch("generate")


def train() -> None:
    dispatch("train")


def infer() -> None:
    dispatch("infer")


def calibrate() -> None:
    dispatch("calibrate")


def postprocess() -> None:
    dispatch("postprocess")


def aggregate_all() -> None:
    dispatch("aggregate-all")


if __name__ == "__main__":
    main()
