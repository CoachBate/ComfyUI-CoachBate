import torch


class _AnyType(str):
    def __ne__(self, other):
        return False


_any = _AnyType("*")


def _to_str(value):
    try:
        if isinstance(value, torch.Tensor):
            return (
                f"Tensor  shape={tuple(value.shape)}"
                f"  dtype={value.dtype}"
                f"  min={value.min().item():.4f}"
                f"  max={value.max().item():.4f}"
            )
        if isinstance(value, dict) and "samples" in value:
            return f"Latent  shape={tuple(value['samples'].shape)}"
        return str(value)
    except Exception:
        return str(value)


def _update_by_path(workflow, parts, update):
    """Follow a compound execution id through the workflow's subgraph
    definitions and apply `update` to the graph holding the last segment.
    Returns False when any step can't be resolved (caller falls back)."""
    if len(parts) < 2:
        return False
    try:
        defs = {
            str(sg.get("id")): sg
            for sg in (workflow.get("definitions") or {}).get("subgraphs", [])
            if isinstance(sg, dict)
        }
        nodes = workflow.get("nodes", [])
        for part in parts[:-1]:
            inst = next((n for n in nodes if str(n.get("id")) == part), None)
            sg = defs.get(str(inst.get("type"))) if inst else None
            if sg is None:
                return False
            nodes = sg.get("nodes", [])
        return update(nodes)
    except Exception:
        return False


class CoachBateTextPreviewEdit:
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("string",)
    FUNCTION = "execute"
    OUTPUT_NODE = True
    CATEGORY = "CoachBate"
    DESCRIPTION = (
        "A text widget that acts as both viewer and editable buffer. "
        "When prompt_in is connected, it displays and passes through any incoming value, "
        "converting tensors and latents to human-readable summaries. "
        "When not connected, it outputs the typed widget text directly."
    )
    RETURN_TOOLTIPS = (
        "The active prompt text — either the converted prompt_in value or the typed widget text.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Editable text shown in the node. Used as the output when nothing is connected to 'any'.",
                }),
            },
            "optional": {
                "any": (_any, {
                    "forceInput": True,
                    "tooltip": "Any value to display and pass through. Overrides the typed text when connected. Tensors and latents are converted to a readable summary.",
                }),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
                "extra_pnginfo": "EXTRA_PNGINFO",
                "prompt": "PROMPT",
            },
        }

    def execute(self, text="", any=None, unique_id=None, extra_pnginfo=None, prompt=None):
        out = _to_str(any) if any is not None else text

        # Mirror the passed-through value into the API `prompt` graph too.
        # That dict is frozen at QUEUE time, so this node's `text` literal in
        # it is whatever the widget held before the run (empty on a fresh
        # node, or the previous image's line during a batch). Save nodes embed
        # this same dict object (hidden PROMPT input) into the PNG/video, so
        # writing `out` here makes the saved prompt chunk carry THIS image's
        # text on node <unique_id> -- no need for readers to fall back to the
        # workflow JSON. API ids are the full compound id ("10:3") for nodes
        # inside subgraphs, so use unique_id as-is.
        if any is not None and isinstance(prompt, dict):
            try:
                pnode = prompt.get(str(unique_id))
                if isinstance(pnode, dict):
                    pins = pnode.setdefault("inputs", {})
                    if isinstance(pins, dict):
                        pins["text"] = out
            except Exception:
                pass

        if any is not None and extra_pnginfo is not None:
            workflow = extra_pnginfo.get("workflow") or {}
            # Subgraph nodes receive compound execution ids like "10:3"
            # (outerNodeId:innerNodeId); the serialized node id is the last
            # segment, both at top level and inside subgraph definitions.
            uid = str(unique_id).split(":")[-1]

            def _find_and_update(nodes):
                for node in nodes:
                    if str(node.get("id")) == uid:
                        vals = node.get("widgets_values")
                        # widgets_values may be a positional list (classic) or a
                        # dict keyed by widget name (Nodes 2.0).  The "text"
                        # textarea is the first/only widget either way.
                        if isinstance(vals, list):
                            if vals:
                                vals[0] = out
                            else:
                                vals.append(out)
                        elif isinstance(vals, dict):
                            vals["text"] = out
                        else:
                            node["widgets_values"] = [out]
                        return True
                return False

            # Walk the compound id exactly ("10:7:3" = root node 10, a subgraph
            # instance -> its definition's node 7, another instance -> node 3)
            # so the node in the RIGHT subgraph is updated even if another
            # graph has a node with the same last-segment id. Falls back to
            # the first-match search below if the path can't be followed.
            if not _update_by_path(workflow, str(unique_id).split(":"), _find_and_update):
                if not _find_and_update(workflow.get("nodes", [])):
                    for sg in (workflow.get("definitions") or {}).get("subgraphs", []):
                        if _find_and_update(sg.get("nodes", [])):
                            break

        # Only push a UI update when a value actually flowed in through 'any'.
        # When nothing is connected the widget text IS the source — emitting
        # ui.text would make onExecuted repaint the textarea with the value
        # serialized at queue time, clobbering anything typed after pressing
        # Run (visible as a spurious "update" at the end of every batch job).
        if any is not None:
            return {"ui": {"text": [out]}, "result": (out,)}
        return {"result": (out,)}


NODE_CLASS_MAPPINGS = {
    "CoachBateTextPreviewEdit": CoachBateTextPreviewEdit,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CoachBateTextPreviewEdit": "CoachBate Text Preview and Edit",
}
