"""Tests for the AT-SPI helper against a fake gi.repository.Atspi."""

import importlib
import sys
from types import SimpleNamespace

import pytest


class Acc:
    def __init__(self, children=(), actions=(), rect=(0, 0, 10, 10), text=None, sticks=True, accepts=True):
        self.children = list(children)
        self.actions = list(actions)
        self.rect = rect
        self.text = text
        self.sticks = sticks
        self.accepts = accepts
        self.done = []

    def get_child_count(self):
        return len(self.children)

    def get_child_at_index(self, i):
        return self.children[i] if i < len(self.children) else None

    def get_action_iface(self):
        return self if self.actions else None

    def get_text_iface(self):
        return self if self.text is not None else None

    get_editable_text_iface = get_text_iface

    def get_component_iface(self):
        return self

    def get_state_set(self):
        return SimpleNamespace(contains=lambda _: False, get_states=lambda: [])

    def get_role_name(self):
        return "entry"

    def get_name(self):
        return ""


def _set_text(acc, text):
    if acc.sticks:
        acc.text = text
    return True


@pytest.fixture
def helper(monkeypatch):
    atspi = SimpleNamespace(
        CoordType=SimpleNamespace(SCREEN=0),
        StateType=SimpleNamespace(EDITABLE="editable"),
        Component=SimpleNamespace(
            get_extents=lambda acc, _: SimpleNamespace(**dict(zip(("x", "y", "width", "height"), acc.rect)))
        ),
        Action=SimpleNamespace(
            get_n_actions=lambda acc: len(acc.actions),
            get_action_name=lambda acc, i: acc.actions[i],
            do_action=lambda acc, i: acc.done.append(i) or acc.accepts,
        ),
        Text=SimpleNamespace(get_text=lambda acc, *_: acc.text),
        EditableText=SimpleNamespace(set_text_contents=_set_text),
    )
    monkeypatch.setitem(sys.modules, "gi", SimpleNamespace(require_version=lambda *_: None))
    monkeypatch.setitem(sys.modules, "gi.repository", SimpleNamespace(Atspi=atspi))
    monkeypatch.delitem(sys.modules, "tsugite_computer.atspi_helper", raising=False)
    module = importlib.import_module("tsugite_computer.atspi_helper")
    yield module
    sys.modules.pop("tsugite_computer.atspi_helper", None)


def _desktop(helper, *apps):
    helper.Atspi.get_desktop = lambda _: Acc(children=apps)


class TestClick:
    def test_prefers_click_actions_in_order(self, helper):
        button = Acc(actions=["showMenu", "press", "click"])
        _desktop(helper, Acc(children=[button]))
        assert helper.click("0.0") == {"action": "click"}
        assert button.done == [2]

    def test_exits_when_action_is_rejected(self, helper):
        _desktop(helper, Acc(children=[Acc(actions=["click"], accepts=False)]))
        with pytest.raises(SystemExit, match="rejected the click action"):
            helper.click("0.0")

    def test_falls_back_to_first_action(self, helper):
        button = Acc(actions=["showMenu", "expand"])
        _desktop(helper, Acc(children=[button]))
        assert helper.click("0.0") == {"action": "showMenu"}
        assert button.done == [0]

    def test_returns_center_without_actions(self, helper):
        _desktop(helper, Acc(children=[Acc(rect=(10, 20, 30, 40))]))
        assert helper.click("0.0") == {"center": [25, 40]}

    def test_rejects_zero_size_element(self, helper):
        _desktop(helper, Acc(children=[Acc(rect=(10, 20, 0, 0))]))
        with pytest.raises(SystemExit, match="no on-screen position"):
            helper.click("0.0")


class TestSetText:
    def test_sets_text_directly(self, helper):
        entry = Acc(text="old")
        _desktop(helper, Acc(children=[entry]))
        assert helper.set_text("0.0", "new") == {"ok": True}
        assert entry.text == "new"

    def test_returns_center_when_only_surrounding_whitespace_differs(self, helper):
        _desktop(helper, Acc(children=[Acc(text="hello", sticks=False)]))
        assert helper.set_text("0.0", " hello ") == {"center": [5, 5]}

    def test_returns_center_when_text_does_not_stick(self, helper):
        _desktop(helper, Acc(children=[Acc(text="old", sticks=False)]))
        assert helper.set_text("0.0", "new") == {"center": [5, 5]}

    def test_rejects_non_editable(self, helper):
        _desktop(helper, Acc(children=[Acc()]))
        with pytest.raises(SystemExit, match="not editable"):
            helper.set_text("0.0", "new")


def test_resolve_stale_id_asks_for_a_fresh_tree(helper):
    _desktop(helper, Acc(children=[Acc()]))
    with pytest.raises(SystemExit, match=r"No UI element with id 0\.5; call computer_ui_tree\(\) again"):
        helper.resolve("0.5")


def test_tree_limits_walk_depth(helper):
    _desktop(helper, Acc(children=[Acc(children=[Acc(children=[Acc()])])]))
    (app,) = helper.tree("1")
    assert [c["id"] for c in app["children"]] == ["0.0"]
    assert app["children"][0]["children"] == []
