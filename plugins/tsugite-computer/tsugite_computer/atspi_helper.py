"""AT-SPI helper run inside the desktop as `python3 -c <source> <subcommand> ...`.

It imports only the stdlib and gi. Node ids are child-index paths from the desktop root.
"""

import json
import sys

import gi

gi.require_version("Atspi", "2.0")
from gi.repository import Atspi  # noqa: E402

CLICK_ACTIONS = ("click", "press", "activate", "jump", "toggle")


def extents(acc):
    r = Atspi.Component.get_extents(acc, Atspi.CoordType.SCREEN)
    return [r.x, r.y, r.width, r.height]


def action_names(acc):
    if acc.get_action_iface() is None:
        return []
    return [Atspi.Action.get_action_name(acc, i) for i in range(Atspi.Action.get_n_actions(acc))]


def own_text(acc):
    """Text of this node alone, without the U+FFFC placeholders AT-SPI inserts for child objects."""
    if acc.get_text_iface() is None:
        return None
    return Atspi.Text.get_text(acc, 0, -1).replace("\ufffc", "").strip()


def node_json(acc, node_id, depth, max_depth):
    editable = acc.get_editable_text_iface() is not None and acc.get_state_set().contains(Atspi.StateType.EDITABLE)
    children = []
    if depth < max_depth:
        for i in range(acc.get_child_count()):
            child = acc.get_child_at_index(i)
            if child is not None:
                children.append(node_json(child, f"{node_id}.{i}", depth + 1, max_depth))
    return {
        "id": node_id,
        "role": acc.get_role_name(),
        "name": acc.get_name() or "",
        "states": [s.value_nick for s in acc.get_state_set().get_states()],
        "rect": extents(acc) if acc.get_component_iface() is not None else None,
        "actions": action_names(acc),
        "editable": editable,
        "text": own_text(acc),
        "children": children,
    }


def center(acc, node_id):
    x, y, w, h = extents(acc)
    if w <= 0 or h <= 0:
        sys.exit(f"UI element {node_id} has no on-screen position")
    return [x + w // 2, y + h // 2]


def resolve(node_id):
    acc = Atspi.get_desktop(0)
    for index in node_id.split("."):
        acc = acc.get_child_at_index(int(index)) if acc is not None else None
    if acc is None:
        sys.exit(f"No UI element with id {node_id}; call computer_ui_tree() again")
    return acc


def tree(max_depth, app=None):
    desktop = Atspi.get_desktop(0)
    apps = []
    for i in range(desktop.get_child_count()):
        acc = desktop.get_child_at_index(i)
        if acc is None or (app and app.lower() not in (acc.get_name() or "").lower()):
            continue
        apps.append(node_json(acc, str(i), 0, int(max_depth)))
    return apps


def click(node_id):
    acc = resolve(node_id)
    names = action_names(acc)
    if names:
        index = next((names.index(n) for n in CLICK_ACTIONS if n in names), 0)
        if not Atspi.Action.do_action(acc, index):
            sys.exit(f"UI element {node_id} rejected the {names[index]} action")
        return {"action": names[index]}
    return {"center": center(acc, node_id)}


def set_text(node_id, text):
    acc = resolve(node_id)
    if acc.get_editable_text_iface() is None:
        sys.exit(f"UI element {node_id} ({acc.get_role_name()}) is not editable")
    if Atspi.EditableText.set_text_contents(acc, text) and Atspi.Text.get_text(acc, 0, -1) == text:
        return {"ok": True}
    return {"center": center(acc, node_id)}


if __name__ == "__main__":
    commands = {"tree": tree, "click": click, "set_text": set_text}
    print(json.dumps(commands[sys.argv[1]](*sys.argv[2:])))
