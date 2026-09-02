# Pipeline Reference

**Date:** 2026-09-02
**Subject:** how one image travels from a `.jpg` to a prediction or a score,
and how to run any part of that journey on its own.

---

## 1. The rule this is built on

Every step is a file that **knows nothing about the other steps**. It reads an
array from disk, does one thing, and writes an array back. No step imports
another step, and since this revision no step imports `models/weights.py`
either: what a step needs from the model comes out of `models/weights.npz`.

That buys three things.

- **Any step runs on its own.** `python -m src.image_process.main.pooling` works
  whether or not anything else ran today, as long as its input file exists.
- **Every stage stays on disk.** After a run all the arrays sit in
  `src/progress/` and can be opened without repeating the work. The backward
  pass will need exactly that record.
- **A bigger model does not mean rewriting this.** What runs, in what order,
  reading and writing what, is described in `models/pipeline.json`, not in
  Python.

Verified with an import scan across every file:

| File | Lines | Imports from this project |
|---|---|---|
| `src/image_process/main/conv_filter.py` | 274 | **none** |
| `src/image_process/main/activate.py` | 178 | **none** |
| `src/image_process/main/pooling.py` | 214 | **none** |
| `src/image_process/main/head.py` | 262 | **none** |
| `src/detect/data_loader.py` | 368 | **none** |
| `src/detect/decode.py` | 316 | **none** |
| `src/detect/draw_boxes.py` | 248 | **none** |
| `src/detect/loss.py` | 413 | **none** |
| `models/weights.py` | 329 | **none** |
| `src/forward.py` | 248 | the step modules - this is the engine |
| `src/main.py` | 138 | `forward`, `data_loader`, `loss` - this is the controller |

No file reports an unused import.

---

## 2. Who does what

```
src/main.py       the way in, and the epoch loop. No arithmetic happens here.
   |
   +--> src/forward.py     drives a step list: convolution through to the score
   +--> src/backprop.py    the same idea in reverse.  NOT WRITTEN YET
```

`src/main.py` controls: which mode, how many epochs, how many samples, and it
appends one row to the training log per epoch. Everything else it delegates.

`src/forward.py` is the engine. It reads a step list, and for each entry looks
the step name up in `STEP_FUNCTIONS` to find the module that runs it. It then
asks that function which arguments it accepts, passes the entry's keys that
match, and drops the rest. That is why an entry can carry `layer` for a
convolution and not for the decoder without the engine knowing the difference.

---

## 3. The two chains

Both are driven by the same engine over the same step modules.

**Inference** - `models/pipeline.json`, 15 steps:

```
image.jpg -> input.npy
  conv1 -> relu1 -> pool1        (16, 64, 64)
  conv2 -> relu2 -> pool2        (32, 32, 32)
  conv3 -> relu3 -> pool3        (64, 16, 16)
  conv4 -> relu4 -> pool4        (128, 8, 8)
  head                           (5, 8, 8)
  decode                         boxes.txt
  draw                           boxes.jpg
```

**Training** - the same list stopped at `head`, then the scoring step:

```
  ... as above, up to head ...
  loss                           target.npy, and a number
```

Training reuses `models/pipeline.json` rather than copying it.
`models/training.json` holds only the settings for a run: how many epochs, how
many samples, the learning rate, where to stop, and where the log goes.

---

## 4. How to run it

```
python -m src.main                 inference on one image, ending in boxes.jpg
python -m src.main train           the epoch loop, ending in a log row
python -m models.weights           rebuild models/weights.npz from seed 0
```

One step at a time, each from the repository root:

```
python -m src.image_process.main.conv_filter        LAYER at top of the file
python -m src.image_process.main.activate
python -m src.image_process.main.pooling
python -m src.image_process.main.head
python -m src.detect.decode
python -m src.detect.draw_boxes  <image.jpg>
python -m src.detect.loss        <label.txt>
```

`.vscode/settings.json` puts the repository root on `PYTHONPATH` for the
integrated terminal, so the Run button works with no extra setup.

---

## 5. How a step is told what to do

Three ways, in order of how firmly they bind.

**A constant at the top of the file.** `LAYER = 1` in the three layer steps. It
supplies the defaults below and nothing more, so a bare command-line run needs
no arguments.

**A line in the step list.** Every key on that line is the name of an argument
that step's `main()` accepts:

```json
{"step": "conv", "layer": 2,
 "input_file": "src/progress/pool1.npy",
 "output_file": "src/progress/conv2.npy",
 "kernel_key": "conv2_kernel", "bias_key": "conv2_bias"}
```

Changing a pooling window to 4x4 is adding `"pool_size": 4, "stride": 4` to one
line. No Python is touched.

**A value only known while running.** `src/main.py` hands the engine which photo
and which label are being worked on. A step that accepts `image_file` or
`label_file` gets it; the rest never see it. That is how the drawing step gets
a picture without knowing the dataset exists, and how the inference chain never
touches a label.

A key written in the step list wins over a runtime value of the same name.

---

## 6. Why intermediate files are `.npy` and never `.jpg`

Measured, not assumed. An earlier version passed each stage through a `.jpg`,
and the activation step was found to change **exactly 0 values**: the
`np.clip(0, 255)` needed to save one had already removed every negative number
before ReLU saw it. With `.npy` the same step now erases **141 292 of 262 144
values, 53.9 %**.

The weight archive is a `.npz` for the same family of reasons: a `.npy` holds
exactly one array, and a weight set is ten arrays of different shapes.

---

## 7. What the archive holds

Ten learnable arrays, 98 085 numbers, plus eight architecture entries under an
`arch_` prefix:

```
conv1_kernel (16, 3, 3, 3)     ...     head_kernel (5, 128, 1, 1)

arch_INPUT_SIZE = 128       arch_GRID_SIZE = 8
arch_KERNEL_SIZE = 3        arch_VALUES_PER_CELL = 5
arch_INPUT_CHANNELS = 3     arch_HEAD_KERNEL_SIZE = 1
arch_CONV_CHANNELS = [16, 32, 64, 128]
arch_VALUE_NAMES = [objectness, tx, ty, tw, th]
```

`load_weights()` filters the prefix out, so a training loop walking the returned
dict never tries to nudge the number 128 as though it were a weight.

Those entries are there because a pile of kernels cannot say what image size the
network was built for: a convolution runs on an image of any size. They are also
what lets a step read the meaning of each output row instead of numbering the
rows itself.

---

## 8. The loss

Objectness is a yes-or-no question, so it uses binary cross entropy. The four box
numbers are quantities, so they use squared error. Both are measured **after the
sigmoid**, in the same 0..1 units the label is already written in, so no label
passes through a logit and no infinity can appear.

Empty cells outnumber occupied ones about 60 to 1, so their objectness error is
scaled by 0.5 and the box error of an occupied cell is scaled by 5. Without that
the network learns the one trick that scores well on 63 cells out of 64: claim
there is never anybody.

YOLO26 uses binary cross entropy too, paired with CIoU for the box and a
task-aligned assigner, read from `ultralytics/utils/loss.py`. CIoU is not used
here because its derivative has to be written by hand for the backward pass and
runs to dozens of lines; binary cross entropy paired with a sigmoid collapses to
`predicted - target`, which is one.

---

## 9. What is not built

| # | Step | State |
|---|---|---|
| 7 | Backward pass, and `src/backprop.py` to drive it | not started |
| 8 | Weight update. `learning_rate` sits in `models/training.json` unused | not started |
| 9 | Precision. The log column exists and prints `-` | not started |

Nothing updates a weight yet, so every epoch reports the same loss. That is the
expected reading, and a second epoch differing from the first would mean
something is wrong.

Known debts, all measured: the resize ignores aspect ratio and stretches a
1024x683 photo 1.5x vertically; one grid with one box per cell caps an image at
64 people while the dataset holds one with 81; a cell sees 46x46 pixels while a
typical person is 67 wide; there is no batch normalization, and the signal
spread grows about 1.3x per block.

---

## 10. Where the numbers came from

Nothing here is estimated. Shapes, line counts and byte counts were read off the
files; timings are from running the modes; the 141 292 erased values and the
62 of 64 cells are printed by the steps themselves. The `.npz` round trip was
checked with `np.array_equal` across all ten arrays, and `conv2d` and
`max_pool2d` were checked against `torch.nn.functional`, agreeing to `9.5e-07`
and exactly. Those checks are written up in `docs/normalization_report.md`.
