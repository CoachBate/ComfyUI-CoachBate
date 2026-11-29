"""Run with the embedded interpreter from the ComfyUI root:
    python_embeded/python.exe ComfyUI/custom_nodes/ComfyUI-CoachBate/tests/test_lora_list_filter.py
(folder_paths must be importable, i.e. the ComfyUI directory on sys.path)."""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
sys.path.insert(0, PACK)
sys.path.insert(0, os.path.abspath(os.path.join(PACK, "..", "..")))  # ComfyUI root

import folder_paths  # noqa: E402
import nodes_lora_list_filter as f  # noqa: E402


def test_is_listed_lora():
    assert f.is_listed_lora("a.safetensors")
    assert f.is_listed_lora("flux/style/a.safetensors")
    assert f.is_listed_lora("_file_itself_is_fine.safetensors")
    assert not f.is_listed_lora("_archive/a.safetensors")
    assert not f.is_listed_lora("flux/_old/deep/a.safetensors")
    assert not f.is_listed_lora(r"flux\.cache\a.safetensors")
    assert not f.is_listed_lora("flux/a.pt")
    assert not f.is_listed_lora("flux/a.PT")
    assert f.is_listed_lora("flux/a.pth")


def _touch(root, rel):
    path = os.path.join(root, *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").close()


def test_patch_filters_loras_only():
    with tempfile.TemporaryDirectory() as tmp:
        loras = os.path.join(tmp, "_root_may_start_with_underscore", "loras")
        ckpts = os.path.join(tmp, "checkpoints")
        for rel in ["keep.safetensors", "sub/keep2.safetensors", "sub/drop.pt",
                    "_archive/x.safetensors", "sub/_old/deeper/y.safetensors",
                    ".hidden/z.safetensors", "notes.txt"]:
            _touch(loras, rel)
        for rel in ["model.pt", "_archive/m.safetensors"]:
            _touch(ckpts, rel)

        saved = dict(folder_paths.folder_names_and_paths)
        saved_cache = dict(folder_paths.filename_list_cache)
        original = folder_paths.get_filename_list_
        try:
            folder_paths.folder_names_and_paths["loras"] = ([loras], folder_paths.supported_pt_extensions)
            folder_paths.folder_names_and_paths["checkpoints"] = ([ckpts], folder_paths.supported_pt_extensions)
            folder_paths.filename_list_cache.clear()
            assert f.patch_lora_list_filter()
            assert f.patch_lora_list_filter()  # idempotent

            got = [p.replace("\\", "/") for p in folder_paths.get_filename_list("loras")]
            assert got == ["keep.safetensors", "sub/keep2.safetensors"], got

            # other model folders are untouched (still list .pt and _ folders)
            ck = sorted(p.replace("\\", "/") for p in folder_paths.get_filename_list("checkpoints"))
            assert ck == ["_archive/m.safetensors", "model.pt"], ck

            # explicit paths into a hidden folder still resolve
            assert folder_paths.get_full_path("loras", "_archive/x.safetensors")
        finally:
            folder_paths.get_filename_list_ = original
            folder_paths.folder_names_and_paths.clear()
            folder_paths.folder_names_and_paths.update(saved)
            folder_paths.filename_list_cache.clear()
            folder_paths.filename_list_cache.update(saved_cache)


if __name__ == "__main__":
    test_is_listed_lora()
    test_patch_filters_loras_only()
    print("OK - all LoRA list filter checks passed")
