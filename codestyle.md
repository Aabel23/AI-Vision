# CODE STYLE — Writing Standard

> Applies to every file in this project. The agent must follow it; hand-written
> code must follow it too.
> Single goal: **the reader understands it without having to ask anyone.**

---

## 1. Language

| Element | Language |
|---|---|
| Variable, function, class, file names | English |
| Comments and docstrings | English |
| Documentation files | English |

Everything in this repository is written in English. Conversation with the user
happens in Vietnamese, but nothing written to disk does.

---

## 2. File header block — MANDATORY

Every `.py` file opens with this block. **No exceptions.**

```python
# =============================================================================
#  FILE     : src/data/dataset_loader.py
#  MODULE   : data
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Read the image + label dataset from disk and hand it to PyTorch.
#
#  INTRODUCTION
#      Before training, the model needs images as tensors (multi-dimensional
#      number arrays), not .jpg files. This file handles exactly that
#      conversion:
#          .jpg file + .txt file  ->  image tensor + label tensor
#
#      It does NOT train, does NOT draw, does NOT evaluate. It only loads data.
#
#  CONTENTS
#      - load_image_paths()  : scan a folder, return the list of image paths
#      - read_yolo_label()   : read one .txt label file -> list of bounding boxes
#      - YoloDataset         : class wrapping the two functions above for PyTorch
#
#  DEPENDS ON (what this file needs)
#      - torch, PIL
#      - src/utils/paths.py
#
#  USED BY (who needs this file)
#      - src/train/train_yolo.py
#
#  RUN STANDALONE
#      python -m src.data.dataset_loader
# =============================================================================
```

### What each section answers

| Section | Question it answers |
|---|---|
| `FILE` | Which file am I reading? (full path, in case it gets copied elsewhere) |
| `MODULE` | Which group does it belong to? |
| `STATUS` | May I edit it? See section 6 |
| `PURPOSE` | One sentence. Never more than one |
| `INTRODUCTION` | Context: why this file exists, and what it deliberately does **not** do |
| `CONTENTS` | Table of contents — know what is inside without scrolling |
| `DEPENDS ON` | What breaks *this* file |
| `USED BY` | What *this* file breaks when changed |
| `RUN STANDALONE` | Command to test the module alone |

---

## 3. Function docstring — MANDATORY

Required even for a 3-line function:

```python
def read_yolo_label(label_path: str) -> list[dict]:
    """
    WHAT IT DOES
        Read one YOLO-format .txt label file and return the list of objects.

    HOW IT WORKS (step by step)
        1. Open the file and read it line by line.
        2. Each line holds 5 numbers: class_id center_x center_y width height
        3. Split the line into 5 numbers and cast their types.
        4. Wrap each line into a dict so callers read fields by name.

    PARAMETERS
        label_path (str): path to the .txt file.
                          Example: "data/labels/train/img001.txt"

    RETURNS
        list[dict]: each dict has keys 'class_id', 'cx', 'cy', 'w', 'h'.
                    An empty file (image with no objects) returns an empty list.

    RAISES
        FileNotFoundError : the file does not exist.
        ValueError        : a line does not hold 5 numbers -> corrupt label file.

    EXAMPLE
        read_yolo_label("data/labels/train/img001.txt")
        -> [{'class_id': 0, 'cx': 0.51, 'cy': 0.33, 'w': 0.18, 'h': 0.26}]

    NOTES
        Coordinates are already normalized in the file, so they lie in 0.0-1.0.
        Multiply by image width/height to get pixels.
    """
```

`HOW IT WORKS`, `RAISES` and `NOTES` may be dropped when the function is trivial.
`WHAT IT DOES` / `PARAMETERS` / `RETURNS` / `EXAMPLE` may **never** be dropped.

---

## 4. Naming

| Kind | Case | Example |
|---|---|---|
| Variables, functions | `snake_case` | `image_width`, `load_model()` |
| Constants | `UPPER_SNAKE` | `CONF_THRESHOLD = 0.25` |
| Classes | `PascalCase` | `YoloDataset` |
| Files, folders | `snake_case` | `dataset_loader.py` |
| Internal-only files | leading underscore | `_internal_helper.py` |

### Naming principles

- **A name states the JOB, not the TYPE.**
  `image_paths` ✅ — `list1` ❌ — `str_list` ❌
- **Functions start with a verb:** `load_`, `read_`, `draw_`, `count_`, `is_`,
  `has_`
- **No abbreviations** except these five: `img`, `cfg`, `idx`, `num`, `bbox`
- A long clear name **always beats** a short ambiguous one.

---

## 5. Python file layout

Fixed order, never rearranged:

```python
# 1. File header block (section 2)

# 2. Imports — three groups, separated by one blank line
import os                          # Python standard library
from pathlib import Path

import torch                       # third-party libraries
from PIL import Image

from src.utils.paths import get_data_dir    # this project's own code

# 3. Constants — UPPERCASE, each with a comment saying where the number came from
IMG_EXTENSIONS = (".jpg", ".jpeg", ".png")   # accepted image extensions
CONF_THRESHOLD = 0.25                        # Ultralytics default confidence

# 4. Functions

# 5. Classes (if any)

# 6. Standalone test block — MANDATORY
if __name__ == "__main__":
    # Run with: python -m src.data.dataset_loader
    # Print a few lines to confirm the module works on its own.
    ...
```

---

## 6. STATUS flags

| Flag | Meaning | Editable? |
|---|---|---|
| `IN DEVELOPMENT` | Still being written | ✅ Freely |
| `STABLE` | Works, tested | ✅ Editable, but ask first |
| `🔒 LEGACY — LOCKED` | Frozen heritage | ❌ **FORBIDDEN** — see [LEGACY.md](LEGACY.md) |

A file moves to `LEGACY` **only when the user says so**. The agent never locks a
file on its own.

---

## 7. Forbidden

| ❌ Forbidden | Why |
|---|---|
| Uncommented code | Violates the core rule |
| Functions over 30 lines | Unreadable. Split them |
| Files over 200 lines | Split the module |
| Indentation nested more than 3 levels | Confusing. Extract a function or return early |
| `from x import *` | You cannot tell where a name came from |
| Magic numbers | Bare numbers with no stated origin |
| Bare `except:` | Swallows the real error, kills debugging |
| Mutable globals | Impossible to trace who changed the value |
| Clever one-liners | Fast to write, slow to read |
| Premature optimization | Correct first, fast later |

---

## 8. Side-by-side example

### ❌ Wrong

```python
def proc(d, t=0.25):
    return [x for x in d if x[4] > t and x[3] * x[2] > 100]
```

Problems: meaningless names (`proc`, `d`, `t`, `x`), no docstring, magic number
`100`, nobody knows what `x[4]` / `x[3]` / `x[2]` are, and two unrelated
conditions are crammed into one line.

### ✅ Right

```python
MIN_BOX_AREA_PX = 100   # drop boxes under 100 square pixels, usually noise

def filter_weak_detections(detections: list[dict],
                           conf_threshold: float = 0.25) -> list[dict]:
    """
    WHAT IT DOES
        Remove weak detections: low confidence score, or box too small.

    PARAMETERS
        detections (list[dict]): raw model output. Each dict needs
                                 'conf' (confidence 0-1), 'w', 'h' (pixels).
        conf_threshold (float) : minimum confidence to keep. Default 0.25.

    RETURNS
        list[dict]: only the detections that passed both checks.

    EXAMPLE
        filter_weak_detections([{'conf': 0.9, 'w': 50, 'h': 40}])
        -> [{'conf': 0.9, 'w': 50, 'h': 40}]
    """
    kept_detections = []

    for detection in detections:
        is_confident = detection["conf"] >= conf_threshold
        is_large_enough = (detection["w"] * detection["h"]) >= MIN_BOX_AREA_PX

        if is_confident and is_large_enough:
            kept_detections.append(detection)

    return kept_detections
```

Each condition gets **a name** (`is_confident`, `is_large_enough`) before being
combined — the intent is readable at a glance.
