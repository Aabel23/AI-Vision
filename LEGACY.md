# LEGACY — Locked Files

A file listed here is frozen. It may be read, imported and called. It may not be
edited, renamed, reformatted, tidied, or have a comment corrected — not even a
typo, and not even when the change looks obviously right.

The only thing that unlocks one is the phrase
**"ủy quyền tối đa để chỉnh sửa"**, and that authorization covers the one edit
it was given for and nothing after it.

To extend a locked file, write a new file that imports it.

---

## Locked on 2026-09-02

The whole forward pipeline, after a review that found no unused import, no
cross-import between steps, one function one line over the 30-line guide, and
every module running on its own from the command line.

| File | What it is |
|---|---|
| `models/weights.py` | Builds `models/weights.npz`: the 98 085 starting numbers, and the architecture entries beside them |
| `src/forward.py` | The engine that walks a step list, from convolution through to the score |
| `src/detect/data_loader.py` | Reads a `.jpg` and its label into the arrays the network takes |
| `src/detect/decode.py` | Turns the `(5, 8, 8)` grid into boxes in label format |
| `src/detect/draw_boxes.py` | Draws a box file onto a photo |
| `src/image_process/main/conv_filter.py` | One convolution layer |
| `src/image_process/main/activate.py` | ReLU |
| `src/image_process/main/pooling.py` | Max pooling |
| `src/image_process/main/head.py` | The 1x1 output layer |

## Deliberately NOT locked

| File | Why |
|---|---|
| `src/detect/loss.py` | Unlocked on 2026-09-03 by the owner, to retune LAMBDA_NOOBJ. The loss formula is still being settled |
| `src/main.py` | It is the controller. The backward pass and the weight update get wired in here, so it has to keep changing |
| `models/pipeline.json`, `models/training.json` | They exist to be edited: that is the whole point of keeping the wiring out of Python |
| `models/weights.npz` | Training overwrites it |
| `src/image_process/ref/` | Old exercises, never part of the system |

## What may still be built without unlocking anything

Everything left to do is a new file plus a line in a JSON:

- the backward steps, one file per operation
- `src/backprop.py` to drive them
- the weight update
- an evaluation step, so the `precision` column stops printing `-`
