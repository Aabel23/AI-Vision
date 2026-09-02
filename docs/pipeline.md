# Pipeline Reference

**Date:** 2026-09-02
**Subject:** how one image travels from a `.jpg` on disk to a list of predicted
boxes, and how to run any part of that journey on its own.

---

## 1. The rule this pipeline is built on

Every step is a file that **knows nothing about the other steps**. It reads an
array from disk, does exactly one thing, and writes an array back. None of them
imports another step, and none of them imports `models/weights.py`.

That buys two things:

- **Any step runs on its own.** `python -m src.image_process.main.pooling` works
  whether or not anything else ran today, as long as its input file exists.
- **Every stage stays on disk.** After a run, all fourteen arrays are still in
  `src/progress/` and can be opened and inspected without repeating the work.

Exactly one file is allowed to know the order: `src/main.py`. It performs no
arithmetic, so a wrong number can never be blamed on it.

Verified import counts, where "internal" means an import from this project:

| File | Lines | Internal imports |
|---|---|---|
| `src/image_process/main/conv_filter.py` | 240 | **0** |
| `src/image_process/main/activate.py` | 163 | **0** |
| `src/image_process/main/pooling.py` | 195 | **0** |
| `src/image_process/main/head.py` | 238 | **0** |
| `src/detect/decode.py` | 257 | **0** |
| `models/weights.py` | 320 | **0** |
| `src/main.py` | 119 | 6 - this is the wiring file |
| `src/detect/data_loader.py` | 334 | 1 - see section 7 |
| `src/detect/draw_boxes.py` | 152 | 2 - not converted yet |

---

## 2. The whole journey

Measured on `data/images/train/00001bcc92282a38.jpg`, a 1024 x 683 photo.

| # | Step | Reads | Writes | Shape out | Bytes |
|---|---|---|---|---|---|
| 0 | `data_loader.load_image` | the `.jpg` | `input.npy` | `(3, 128, 128)` | 196 736 |
| 1 | `conv_filter` layer 1 | `input.npy` | `conv1.npy` | `(16, 128, 128)` | 1 048 704 |
| 2 | `activate` layer 1 | `conv1.npy` | `relu1.npy` | `(16, 128, 128)` | 1 048 704 |
| 3 | `pooling` layer 1 | `relu1.npy` | `pool1.npy` | `(16, 64, 64)` | 262 272 |
| 4 | `conv_filter` layer 2 | `pool1.npy` | `conv2.npy` | `(32, 64, 64)` | 524 416 |
| 5 | `activate` layer 2 | `conv2.npy` | `relu2.npy` | `(32, 64, 64)` | 524 416 |
| 6 | `pooling` layer 2 | `relu2.npy` | `pool2.npy` | `(32, 32, 32)` | 131 200 |
| 7 | `conv_filter` layer 3 | `pool2.npy` | `conv3.npy` | `(64, 32, 32)` | 262 272 |
| 8 | `activate` layer 3 | `conv3.npy` | `relu3.npy` | `(64, 32, 32)` | 262 272 |
| 9 | `pooling` layer 3 | `relu3.npy` | `pool3.npy` | `(64, 16, 16)` | 65 664 |
| 10 | `conv_filter` layer 4 | `pool3.npy` | `conv4.npy` | `(128, 16, 16)` | 131 200 |
| 11 | `activate` layer 4 | `conv4.npy` | `relu4.npy` | `(128, 16, 16)` | 131 200 |
| 12 | `pooling` layer 4 | `relu4.npy` | `pool4.npy` | `(128, 8, 8)` | 32 896 |
| 13 | `head` | `pool4.npy` | `head.npy` | `(5, 8, 8)` | 1 408 |
| 14 | `decode` | `head.npy` | `boxes.txt` | 62 boxes | 4 969 |

A full run from an empty `src/progress/` takes **4.93 s**.

Two rules explain every shape change in that table:

- **Convolution changes the channel count and nothing else.** Padding keeps the
  height and width intact.
- **Pooling changes height and width and nothing else.** It halves both and
  never mixes one map into another.

So reading a shape is enough to say which operation just ran.

---

## 3. How to run it

### The whole thing

```
python -m src.main
```

### One step at a time

Every step is its own command. The layer steps take their layer number from a
constant at the top of the file, so running layer 3 means editing `LAYER = 3`
first.

```
python -m src.image_process.main.conv_filter      # LAYER at top of file
python -m src.image_process.main.activate
python -m src.image_process.main.pooling
python -m src.image_process.main.head             # no layer number
python -m src.detect.decode
```

Every command must be run from the repository root, and `PYTHONPATH` must point
there. `.vscode/settings.json` already sets it for the integrated terminal, so
the Run button works with no extra setup.

### Rebuilding the weights

```
python -m models.weights
```

That discards everything training has learned and writes a fresh
`models/weights.npz` from seed 0. It is the only command that creates that file.

---

## 4. How a step knows which layer it is on

`conv_filter.py`, `activate.py` and `pooling.py` each carry one constant:

```python
LAYER = 1
```

Everything else follows from it - which weights to pull out of the archive, and
which files to read and write:

| `LAYER` | reads | weights used | writes |
|---|---|---|---|
| 1 | `input.npy` | `conv1_kernel`, `conv1_bias` | `conv1.npy` |
| 2 | `pool1.npy` | `conv2_kernel`, `conv2_bias` | `conv2.npy` |
| 3 | `pool2.npy` | `conv3_kernel`, `conv3_bias` | `conv3.npy` |
| 4 | `pool3.npy` | `conv4_kernel`, `conv4_bias` | `conv4.npy` |

`main.py` passes the number as an argument instead - `conv_filter.main(2)` - so
it never edits any file to drive the whole chain.

`head.py` has no such constant. It asks the archive how many convolution blocks
exist and reads the pooling output of the last one, so adding a fifth block to
the network needs no edit there.

---

## 5. Why every intermediate file is `.npy` and never `.jpg`

This was measured, not assumed. An earlier version of the pipeline passed each
stage through a `.jpg`, and the activation step was found to change **exactly 0
pixels**. A `.jpg` holds whole numbers 0-255 only, so the `np.clip(0, 255)`
needed to save one had already removed every negative value before ReLU ever saw
it.

With `.npy` the same step now erases **141 292 of 262 144 values, 53.9 %**.

| | `.jpg` | `.npy` |
|---|---|---|
| Numbers it can hold | integers 0-255 | any `float32` |
| Negative values | destroyed | kept |
| Round trip | lossy | **bit for bit identical** |

The same reasoning makes the weight archive a `.npz`: a `.npy` holds exactly one
array, and a weight set is ten arrays of different shapes.

---

## 6. File formats

### `models/weights.npz`

Ten learnable arrays plus seven architecture numbers under an `arch_` prefix.

```
conv1_kernel (16, 3, 3, 3)     conv1_bias (16,)
conv2_kernel (32, 16, 3, 3)    conv2_bias (32,)
conv3_kernel (64, 32, 3, 3)    conv3_bias (64,)
conv4_kernel (128, 64, 3, 3)   conv4_bias (128,)
head_kernel  (5, 128, 1, 1)    head_bias  (5,)

arch_INPUT_SIZE = 128      arch_GRID_SIZE = 8
arch_INPUT_CHANNELS = 3    arch_VALUES_PER_CELL = 5
arch_KERNEL_SIZE = 3       arch_HEAD_KERNEL_SIZE = 1
arch_CONV_CHANNELS = [16, 32, 64, 128]
```

Total 98 085 learnable numbers, 396 848 bytes on disk.

The prefix matters: `load_weights()` filters those seven out, so a training loop
walking the returned dict never tries to nudge the number 128 as though it were
a weight. `load_architecture()` returns them instead.

The architecture numbers live there because a `.npz` of kernels alone cannot say
what image size the network was built for. `INPUT_SIZE` is not derivable from any
kernel: a convolution runs on an image of any size.

### `src/progress/boxes.txt`

The same five columns as `data/labels/train/*.txt`, so one reader handles both a
prediction and a ground truth label.

```
class_id  centre_x  centre_y  width  height
0         0.2558    0.6028    0.2506  0.5645
```

The four coordinates are fractions of the image, not pixels, and the centre is
the middle of the box rather than a corner.

---

## 7. Known gaps and debts

### The pipeline is not trained

Every number in `weights.npz` is still the random noise seed 0 produced. The
decoder currently reports **62 of 64 cells** as holding a person, and the offsets
it produces are all near zero, so every box sits at the left edge of its own
cell. That is what an untrained network looks like; it is not a defect in any
step above.

### Steps not yet converted

| File | State | What is missing |
|---|---|---|
| `src/detect/data_loader.py` | still imports `models.weights` | it reads `INPUT_SIZE` from the module rather than from the archive, and has no `main()` writing `input.npy`; `src/main.py` does that for it |
| `src/detect/draw_boxes.py` | still imports `data_loader` | it has no `main()` reading `boxes.txt` |
| `src/detect/forward.py` | superseded | it chains four steps together, which is now `src/main.py`'s job |

### Architecture debts, measured

| Debt | Consequence |
|---|---|
| Resize ignores aspect ratio | a 1024 x 683 photo is stretched 1.5x vertically before the network sees it |
| One grid, one box per cell | at most 64 people per image; the dataset contains one image with 81 |
| A cell sees 46 x 46 px | a person 67 px wide does not fit inside one cell's view |
| No batch normalization | the signal spread grows about 1.3x per block, 0.61 at the input to 2.06 at the head |
| Disk between every step | a full pass takes 4.93 s against 2.58 s in memory, 47 % slower |

### What is still to build

| # | Step | State |
|---|---|---|
| 6 | Loss - one number measuring how wrong a prediction is | not started |
| 7 | Backpropagation - a gradient for each of 98 085 weights | not started |
| 8 | Training loop | not started |
| 9 | Inference, including NMS to merge duplicate boxes | not started |

Step 7 is the largest. It is also the reason `head.npy`, `pool*.npy` and
`relu*.npy` are all kept on disk: computing a gradient for a layer needs the
input that layer saw, and those files are exactly that record.

---

## 8. Where every number in this document came from

Nothing here is estimated. Shapes and byte counts were read off the files after
a run; the timings are from `time python -m src.main` and from timing the same
chain in memory; the 141 292 erased values and the 62 of 64 cells are printed by
`activate.py` and `decode.py` themselves. The `.npz` round trip was checked with
`np.array_equal` across all ten arrays, and `conv2d` and `max_pool2d` were
checked against `torch.nn.functional`, agreeing to `9.5e-07` and exactly. Those
checks are written up in `docs/normalization_report.md`.
