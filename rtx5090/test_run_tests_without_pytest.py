import sys
from types import ModuleType

import pytest

from run_tests_without_pytest import main


def register_module(monkeypatch: pytest.MonkeyPatch, **members: object) -> str:
    module = ModuleType("module_under_test")
    vars(module).update(members)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module.__name__


def fail() -> None:
    raise AssertionError("a failed check")


def test_main_calls_the_test_functions_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    called = []
    module_name = register_module(
        monkeypatch,
        test_first=lambda: called.append("first"),
        helper=fail,
        test_second=lambda: called.append("second"),
    )

    main([module_name])

    assert called == ["first", "second"]
    assert capsys.readouterr().out == "PASS test_first\nPASS test_second\n2 passed\n"


def test_main_lets_a_failing_test_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    module_name = register_module(monkeypatch, test_broken=fail)

    with pytest.raises(AssertionError, match="a failed check"):
        main([module_name])


def test_main_refuses_a_module_without_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    module_name = register_module(monkeypatch, helper=fail)

    with pytest.raises(AssertionError, match="has no test functions"):
        main([module_name])
