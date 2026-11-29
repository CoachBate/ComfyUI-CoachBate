"""Hide archived LoRAs from every LoRA list ComfyUI builds.

Two rules, applied to the "loras" model folder only:
  * any subfolder whose name starts with "_" or "." is never walked, so nothing
    inside it (at any depth) is scanned or listed;
  * *.pt files are dropped.

Why at the folder_paths level and not in one node: every LoRA dropdown --
LoraLoader, Easy-Use, rgthree's Power Lora Loader (its /rgthree/api/loras route
and get_lora_by_filename both read folder_paths.get_filename_list("loras")) --
embeds the same list, and on this install it was repeated 282 times in
/object_info (125 of 156 MB, which is what hung the frontend at startup). The
same filter used to live as a local commit inside rgthree-comfy and was lost
when the pack updated with `reset --hard origin/main`; living here, a
third-party update can't revert it.

The patch replaces folder_paths.get_filename_list_ (the uncached builder).
get_filename_list() looks that name up in the module globals on every cache
miss, so rebinding the module attribute is enough. Pruned folders are left out
of the mtime map the cache validates against, so files churning inside an
archive folder don't force a rescan; moving something INTO one still changes
its (tracked) parent's mtime and does. A file under a hidden folder is still
resolvable by explicit path via get_full_path() -- it just isn't offered.
"""

import logging
import os
import time

import folder_paths

log = logging.getLogger("coachbate")

_FOLDER = "loras"
_SKIP_EXTENSIONS = frozenset({".pt"})
_ALWAYS_SKIP_DIRS = frozenset({".git"})


def _is_hidden_dir(name: str) -> bool:
    return name.startswith(("_", "."))


def is_listed_lora(relative_path: str) -> bool:
    """True if a path relative to a loras root survives the filter."""
    parts = relative_path.replace("\\", "/").split("/")
    if any(_is_hidden_dir(part) for part in parts[:-1]):
        return False
    return os.path.splitext(parts[-1])[1].lower() not in _SKIP_EXTENSIONS


def _walk_loras(directory: str, extensions) -> tuple[list[str], dict[str, float]]:
    """folder_paths.recursive_search, but pruning hidden dirs before descending."""
    if not os.path.isdir(directory):
        return [], {}
    files: list[str] = []
    dirs: dict[str, float] = {}
    try:
        dirs[directory] = os.path.getmtime(directory)
    except OSError:
        log.warning("[CoachBate] Unable to access %s. Skipping this path.", directory)

    for dirpath, subdirs, filenames in os.walk(directory, followlinks=True, topdown=True):
        subdirs[:] = [d for d in subdirs if d not in _ALWAYS_SKIP_DIRS and not _is_hidden_dir(d)]
        for name in filenames:
            ext = os.path.splitext(name)[1].lower()
            if ext in _SKIP_EXTENSIONS or (extensions and ext not in extensions):
                continue
            try:
                files.append(os.path.relpath(os.path.join(dirpath, name), directory))
            except ValueError:
                continue
        for d in subdirs:
            path = os.path.join(dirpath, d)
            try:
                dirs[path] = os.path.getmtime(path)
            except OSError:
                continue
    return files, dirs


def patch_lora_list_filter() -> bool:
    original = folder_paths.get_filename_list_
    if getattr(original, "_coachbate_lora_filter", False):
        return True

    def get_filename_list_(folder_name):
        if folder_paths.map_legacy(folder_name) != _FOLDER:
            return original(folder_name)
        roots, extensions = folder_paths.folder_names_and_paths[_FOLDER][:2]
        listed: set[str] = set()
        dirs: dict[str, float] = {}
        for root in roots:
            files, root_dirs = _walk_loras(root, extensions)
            listed.update(files)
            dirs.update(root_dirs)
        return sorted(listed), dirs, time.perf_counter()

    get_filename_list_._coachbate_lora_filter = True
    get_filename_list_._coachbate_original = original
    folder_paths.get_filename_list_ = get_filename_list_
    # Nodes that loaded before us may already have cached the unfiltered list.
    folder_paths.filename_list_cache.pop(_FOLDER, None)
    return True
