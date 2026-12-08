"""Calls every test function of a module, for the GPU image, which has no pytest.

usage: rtx5090/run.sh env PYTHONPATH=/modded-nanogpt LIVE_ROW_STORE_DEVICE=cuda \
    python /modded-nanogpt/rtx5090/run_tests_without_pytest.py test_live_row_store
"""

import importlib
import sys
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> None:
    (module_name,) = sys.argv[1:] if argv is None else argv
    members = vars(importlib.import_module(module_name))
    tests = {name: test for name, test in members.items() if name.startswith("test_")}
    assert tests, f"{module_name} has no test functions"
    for name, test in tests.items():
        test()
        print(f"PASS {name}")
    print(f"{len(tests)} passed")


if __name__ == "__main__":
    main()
