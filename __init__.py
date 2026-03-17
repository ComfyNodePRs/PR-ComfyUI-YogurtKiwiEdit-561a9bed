print("Loading Yogurt Kiwi Edit...")

import inspect
import os

import folder_paths

from .yogurt_kiwi_edit import *

KIWI_EDIT_FOLDER_NAME = "kiwi_edit"
KIWI_EDIT_MODELS_DIR = os.path.join(folder_paths.models_dir, "KiwiEdit")

if KIWI_EDIT_FOLDER_NAME not in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths[KIWI_EDIT_FOLDER_NAME] = (
        [KIWI_EDIT_MODELS_DIR],
        ["folder"],
    )
else:
    folder_paths.add_model_folder_path(KIWI_EDIT_FOLDER_NAME, KIWI_EDIT_MODELS_DIR)

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

for name, obj in list(globals().items()):
    if inspect.isclass(obj) and hasattr(obj, "_NODE_NAME"):
        node_name = f"YogurtKiwiEdit{name}"
        NODE_CLASS_MAPPINGS[node_name] = obj
        NODE_DISPLAY_NAME_MAPPINGS[node_name] = f"{obj._NODE_NAME} (Yogurt Kiwi Edit)"

print(f"Yogurt Kiwi Edit loaded: {tuple(NODE_DISPLAY_NAME_MAPPINGS.values())}")

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
