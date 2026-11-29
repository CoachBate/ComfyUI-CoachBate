"""Plain-assertion tests for the Bypass If Empty prompt rewrite.

Run with the embedded interpreter:
    python_embeded\\python.exe ComfyUI\\custom_nodes\\ComfyUI-CoachBate\\tests\\test_bypass_if_empty.py
"""

import copy
import importlib.util
import pathlib
import sys

_path = pathlib.Path(__file__).resolve().parent.parent / "nodes_bypass_if_empty.py"
_spec = importlib.util.spec_from_file_location("nodes_bypass_if_empty", _path)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)
bypass = mod.bypass_empty_gates


def node(required=None, optional=None, outputs=()):
    class N:
        RETURN_TYPES = tuple(outputs)

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {k: (v,) for k, v in (required or {}).items()},
                    "optional": {k: (v,) for k, v in (optional or {}).items()}}
    return N


CLASSES = {
    "CoachBateBypassIfEmpty": mod.CoachBateBypassIfEmpty,
    "Float": node(outputs=["FLOAT"]),
    "Int": node(outputs=["INT"]),
    "ResizeImageMaskNode": node(required={"input": "IMAGE,MASK", "megapixels": "FLOAT"},
                                outputs=["IMAGE,MASK"]),
    "ImageResizePixaroma": node(required={"image": "IMAGE"},
                                optional={"mask": "MASK", "width": "INT", "height": "INT"},
                                outputs=["IMAGE", "MASK", "INT", "INT", "INT"]),
    "VideoNode": node(required={"model": "MODEL", "first": "IMAGE"},
                      optional={"end_image": "IMAGE"}, outputs=["VIDEO"]),
    "NeedsInt": node(required={"w": "INT"}, outputs=["INT"]),
    "NeedsString": node(required={"text": "STRING"}, outputs=["STRING"]),
    "Save": node(required={"video": "VIDEO"}),
    "Model": node(outputs=["MODEL"]),
    "LoadImage": node(outputs=["IMAGE"]),
}


def user_graph(gate_inputs):
    """The subgraph from the screenshot, flattened the way the frontend sends it."""
    return {
        "9": {"class_type": "LoadImage", "inputs": {}},
        "8": {"class_type": "Model", "inputs": {}},
        "10:1": {"class_type": "CoachBateBypassIfEmpty", "inputs": gate_inputs},
        "10:5": {"class_type": "Float", "inputs": {}},
        "10:151": {"class_type": "Int", "inputs": {}},
        "10:6779": {"class_type": "ResizeImageMaskNode",
                    "inputs": {"input": ["10:1", 0], "megapixels": ["10:5", 0]}},
        "10:6781": {"class_type": "ImageResizePixaroma",
                    "inputs": {"image": ["10:6779", 0], "width": ["10:151", 0],
                               "height": ["10:151", 0], "ImageResizeState": ""}},
        "10:200": {"class_type": "VideoNode",
                   "inputs": {"model": ["8", 0], "first": ["9", 0], "end_image": ["10:6781", 0]}},
        "10:300": {"class_type": "NeedsInt", "inputs": {"w": ["10:6781", 2]}},
        "11": {"class_type": "Save", "inputs": {"video": ["10:200", 0]}},
    }


def test_missing_input_bypasses_branch_and_stops_at_optional_input():
    p = user_graph({})
    removed = bypass(p, CLASSES.get)
    assert removed == ["10:1", "10:6779", "10:6781"], removed
    assert "end_image" not in p["10:200"]["inputs"]
    assert p["10:200"]["inputs"]["first"] == ["9", 0]
    # width output passes through like a real bypass: to the node's width input source.
    assert p["10:300"]["inputs"]["w"] == ["10:151", 0]
    assert "11" in p and "10:5" in p


def test_connected_input_changes_nothing():
    p = user_graph({"value": ["9", 0]})
    before = copy.deepcopy(p)
    assert bypass(p, CLASSES.get) == []
    assert p == before


def test_link_to_absent_node_counts_as_empty():
    p = user_graph({"value": ["999", 0]})
    assert "10:6781" in bypass(p, CLASSES.get)


def test_blank_string_literal_is_empty_and_text_is_not():
    for literal, expect_bypass in (("", True), ("   ", True), (None, True), ("hi", False), (0, False)):
        p = {
            "1": {"class_type": "CoachBateBypassIfEmpty", "inputs": {"value": literal}},
            "2": {"class_type": "NeedsString", "inputs": {"text": ["1", 0]}},
        }
        removed = bypass(p, CLASSES.get)
        assert bool(removed) == expect_bypass, (literal, removed)
        if expect_bypass:
            assert removed == ["1", "2"]


def test_no_gate_is_a_noop():
    p = user_graph({})
    del p["10:1"]
    p["10:6779"]["inputs"]["input"] = ["9", 0]
    before = copy.deepcopy(p)
    assert bypass(p, CLASSES.get) == []
    assert p == before


def test_unknown_class_is_treated_as_required():
    p = {
        "1": {"class_type": "CoachBateBypassIfEmpty", "inputs": {}},
        "2": {"class_type": "SomethingNotInstalled", "inputs": {"x": ["1", 0]}},
    }
    assert bypass(p, CLASSES.get) == ["1", "2"]


def test_chained_gates():
    # Gate B is fed by the output of a node that gate A bypasses.
    p = {
        "a": {"class_type": "CoachBateBypassIfEmpty", "inputs": {}},
        "r": {"class_type": "ImageResizePixaroma", "inputs": {"image": ["a", 0]}},
        "b": {"class_type": "CoachBateBypassIfEmpty", "inputs": {"value": ["r", 0]}},
        "v": {"class_type": "VideoNode",
              "inputs": {"model": ["m", 0], "first": ["i", 0], "end_image": ["b", 0]}},
        "m": {"class_type": "Model", "inputs": {}},
        "i": {"class_type": "LoadImage", "inputs": {}},
    }
    removed = bypass(p, CLASSES.get)
    assert removed == ["a", "b", "r"], removed
    assert "end_image" not in p["v"]["inputs"]


def test_on_prompt_handler_leaves_other_prompts_alone():
    data = {"prompt": {"1": {"class_type": "LoadImage", "inputs": {}}}}
    assert mod._on_prompt(data) is data
    assert mod._on_prompt({"no_prompt": 1}) == {"no_prompt": 1}


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} passed")
    sys.exit(0)
