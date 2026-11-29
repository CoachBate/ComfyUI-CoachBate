"""CoachBate Bypass If Empty: skip a branch when an optional input is not set.

Put the node right after an input that may legitimately be missing (typically
a subgraph input nobody wired, such as an optional last frame). When a value
arrives it is passed straight through. When nothing arrives, every node after
it is bypassed, exactly as if you had pressed Ctrl+B on them, so nothing in
that branch fails with "Required input is missing".

Why this works on the server: an unconnected subgraph input just disappears
from the prompt the frontend sends, and so do prompts posted straight to the
API. A PromptServer on_prompt handler sees both, before validation, and
rewrites the prompt:

- the gate node is bypassed;
- any node that needed one of the bypassed outputs on a REQUIRED input is
  bypassed too, and the walk continues from there;
- a node that takes the bypassed output on an OPTIONAL input is where the walk
  stops: that input is simply left unconnected (the video node's optional
  end-image input, for example, then runs without a last frame).

"Bypassed" follows ComfyUI's own bypass rule: a consumer of a bypassed node's
output is rewired to that node's first linked input of the same type, if there
is one. So a bypassed resize node still hands its width/height inputs on to
whoever used its width/height outputs.

The decision is made from the wiring and literal widget values (None or a blank
string count as empty). It can't look at what a connected node will produce at
run time.
"""

import logging

log = logging.getLogger("coachbate")

GATE_CLASS = "CoachBateBypassIfEmpty"
GATE_INPUT = "value"


class _AnyType(str):
    """'*' that also compares equal to every type, for frontends that check."""

    def __ne__(self, other):
        return False


ANY = _AnyType("*")


class CoachBateBypassIfEmpty:
    CATEGORY = "CoachBate/Utils"
    FUNCTION = "passthrough"
    RETURN_TYPES = (ANY,)
    RETURN_NAMES = ("value",)
    DESCRIPTION = (
        "Passes its input through. If the input is not connected (or is an empty "
        "value), every node after it is bypassed when you queue, up to the first "
        "node that takes the branch on an optional input."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                GATE_INPUT: (ANY, {
                    "tooltip": "Any value. Leave it unconnected (or empty) to bypass "
                               "everything after this node.",
                }),
            },
        }

    def passthrough(self, value=None):
        return (value,)


# --------------------------------------------------------------------------
# Prompt rewrite (pure: no ComfyUI imports, so it is unit-testable)
# --------------------------------------------------------------------------

def _is_link(v):
    return (isinstance(v, list) and len(v) == 2
            and isinstance(v[0], str) and isinstance(v[1], int))


def _is_empty_literal(v):
    return v is None or (isinstance(v, str) and not v.strip())


def _type_name(spec):
    """Input/return type as a comparable string; combos (lists) become 'COMBO'."""
    if isinstance(spec, (list, tuple)) and spec and not isinstance(spec, str):
        spec = spec[0] if isinstance(spec, tuple) else "COMBO"
    if isinstance(spec, (list, tuple)):
        return "COMBO"
    return str(spec)


def _types_match(a, b):
    # V3 MatchType sockets take on whatever type is connected, so they match anything.
    if a == "*" or b == "*" or a.startswith("COMFY_MATCHTYPE") or b.startswith("COMFY_MATCHTYPE"):
        return True
    sa, sb = set(a.split(",")), set(b.split(","))
    return bool(sa & sb)


class _NodeInfo:
    """Required/optional input names and types, plus output types, of a class."""

    def __init__(self, cls):
        self.ok = cls is not None
        self.required = {}
        self.optional = {}
        self.outputs = []
        if cls is None:
            return
        try:
            types = cls.INPUT_TYPES() or {}
            for name, spec in (types.get("required") or {}).items():
                self.required[name] = _type_name(spec)
            for name, spec in (types.get("optional") or {}).items():
                self.optional[name] = _type_name(spec)
            self.outputs = [_type_name(t) if isinstance(t, (list, tuple)) else str(t)
                            for t in (getattr(cls, "RETURN_TYPES", ()) or ())]
        except Exception as exc:
            log.debug("[CoachBate] Bypass If Empty: no input info for %s: %s", cls, exc)
            self.ok = False

    def is_optional(self, name):
        # Unknown inputs on a known class are optional only if declared so.
        # Unknown classes: treat every input as required (bypass, not crash).
        return name in self.optional

    def input_order(self):
        return list(self.required.items()) + list(self.optional.items())


def bypass_empty_gates(prompt, get_class):
    """Rewrite an API-format prompt in place. Returns the list of bypassed node ids.

    prompt:    {node_id: {"class_type": str, "inputs": {name: literal | [src_id, slot]}}}
    get_class: class_type -> node class (or None if unknown)
    """
    if not isinstance(prompt, dict):
        return []

    info_cache = {}

    def info(node_id):
        ct = prompt[node_id].get("class_type")
        if ct not in info_cache:
            info_cache[ct] = _NodeInfo(get_class(ct))
        return info_cache[ct]

    def gate_is_empty(node):
        inputs = node.get("inputs") or {}
        if GATE_INPUT not in inputs:
            return True
        v = inputs[GATE_INPUT]
        if _is_link(v):
            return v[0] not in prompt
        return _is_empty_literal(v)

    removed = set()

    def resolve(link, seen=None):
        """Follow a link through bypassed nodes. Returns a live link or None."""
        src, slot = link
        if src not in prompt:
            return None
        if src not in removed:
            return link
        seen = seen or set()
        if (src, slot) in seen:
            return None
        seen.add((src, slot))
        ni = info(src)
        out_type = ni.outputs[slot] if slot < len(ni.outputs) else "*"
        inputs = prompt[src].get("inputs") or {}
        for name, in_type in ni.input_order():
            v = inputs.get(name)
            if _is_link(v) and _types_match(in_type, out_type):
                return resolve(v, seen)
        return None

    gates = [nid for nid, n in prompt.items()
             if isinstance(n, dict) and n.get("class_type") == GATE_CLASS and gate_is_empty(n)]
    if not gates:
        return []
    removed.update(gates)

    changed = True
    while changed:
        changed = False
        for nid, node in prompt.items():
            if nid in removed or not isinstance(node, dict):
                continue
            inputs = node.get("inputs") or {}
            for name in list(inputs):
                v = inputs[name]
                if not (_is_link(v) and v[0] in removed):
                    continue
                live = resolve(v)
                if live is not None:
                    inputs[name] = live
                elif info(nid).is_optional(name):
                    del inputs[name]
                    if node.get("class_type") == GATE_CLASS and gate_is_empty(node):
                        # A later gate whose source was just bypassed is empty too.
                        removed.add(nid)
                        changed = True
                        break
                else:
                    removed.add(nid)
                    changed = True
                    break
            if changed:
                break  # restart: earlier rewires may now point at a newly removed node

    for nid in removed:
        prompt.pop(nid, None)
    return sorted(removed)


def _on_prompt(json_data):
    prompt = json_data.get("prompt") if isinstance(json_data, dict) else None
    if not isinstance(prompt, dict):
        return json_data
    if not any(isinstance(n, dict) and n.get("class_type") == GATE_CLASS for n in prompt.values()):
        return json_data
    import nodes
    bypassed = bypass_empty_gates(prompt, nodes.NODE_CLASS_MAPPINGS.get)
    if bypassed:
        log.info("[CoachBate] Bypass If Empty: input not set, bypassed %d node(s): %s",
                 len(bypassed), ", ".join(bypassed))
    return json_data


def register_bypass_if_empty_handler():
    from server import PromptServer
    PromptServer.instance.add_on_prompt_handler(_on_prompt)
