# Input Normalization Report

**Date:** 2026-09-02
**Subject:** verification of the data loader and the first convolution layer,
and the input normalization change that verification forced.

---

## 1. Verdict

Two separate questions were asked. They got opposite answers.

| Question | Answer |
|---|---|
| Do `load_image`, `read_label`, `conv2d`, `relu`, `max_pool2d` compute the right thing? | **Yes.** No failure in 100 images. |
| Was the pipeline as a whole set up correctly? | **No.** Eight of the sixteen conv1 filters were unusable before training could start. |

The fault was not in any function. It was in the range the pixels were scaled
to. It has been fixed in `src/detect/data_loader.py`.

---

## 2. What was verified, and how

### 2.1 An independent answer from PyTorch

The hand-written layers were run beside `torch.nn.functional`, which computes
the same operations with a separately written and widely tested implementation.
Padding was matched exactly (`F.pad(mode="replicate")` followed by `F.conv2d`
with no further padding) so the two answers are comparable element by element.

| Hand-written function | Compared against | Largest absolute difference |
|---|---|---|
| `conv2d()` | `F.pad` + `F.conv2d` | `9.537e-07` |
| `max_pool2d()` | `F.max_pool2d(2, 2)` | `0.000e+00` |

`max_pool2d` agrees bit for bit. The convolution differs at the `1e-7` level,
which is the rounding step of `float32` at values near 3: two implementations
that add 27 products in a different order cannot agree more closely than that.
This is rounding, not a defect.

Sample size: the first 5 images of the train split.

### 2.2 Contract checks over 100 images

Every image was passed through `load_image` -> `conv2d` -> `relu` ->
`max_pool2d`, and each stage was checked against what it promises.

| Check | Result |
|---|---|
| `load_image` returns `(3, 128, 128)`, `float32`, values inside the stated range | 100 / 100 |
| `read_label` returns `class_id == 0` and all four coordinates inside 0..1 | 436 / 436 boxes |
| `conv2d` returns `(16, 128, 128)` | 100 / 100 |
| `relu` preserves the shape and leaves no negative value | 100 / 100 |
| `relu` output equals `np.where(x > 0, x, 0)` | 100 / 100 |
| `max_pool2d` returns `(16, 64, 64)` | 100 / 100 |
| No `NaN` or infinity at any stage | 100 / 100 |
| Pooling never produced a value larger than its input | 100 / 100 |

**Hard failures: 0.** Run time 157.0 s, that is 1.57 s per image.

### 2.3 A theoretical prediction, checked against measurement

For `y = sum(w_i * x_i)` with weights drawn at variance `2 / fan_in`, the
variance of the output works out to `2 * E[x^2]`, independently of how the
input pixels correlate with each other. That gives a number to predict before
running anything. Measured spread came within 5-7 % of the prediction under
every normalization tried (see the table in section 4), which confirms both the
convolution and the He initialization in `models/weights.py` behave as the
mathematics says they should.

The measured value sits slightly above the prediction in every case. The
formula describes the spread of one filter around zero, while the measurement
pools sixteen filters whose individual means differ, and that extra
between-filter spread adds to the total. This is an interpretation consistent
with the per-filter table, not something isolated by a separate measurement.

### 2.4 The labels

| Property | Value |
|---|---|
| Boxes across 100 images | 436 |
| Images with no box | 0 |
| Most boxes in one image | 25 |
| Boxes with an edge outside the image | 47 |
| Largest overshoot | 0.001447 of image width = 0.19 px at 128 px input |
| Median overshoot | 0.000554 |

The overshoots are rounding in the original annotation, under a fifth of one
pixel at the size the network sees. No action needed.

An earlier count reported 46 rather than 47 because it ignored overshoots below
`1e-6`. Exactly one box falls in that gap.

---

## 3. The fault the verification exposed

### 3.1 Symptom

The feature map written to disk after ReLU was 99.8 % pure black, mean value
0.03 out of 255. Pooling the same map kept it at 99.2 % black.

### 3.2 Cause

`load_image` divided the pixels by 255, so every input value lay in 0.0 to 1.0
and none was ever negative. For an output `y = w . x` with `x` never negative,
the sign of `y` is dominated by the sum of the filter's weights. Measured
correlation between a filter's weight sum and the fraction of its output below
zero was **-0.8881**, close enough to -1 to be treated as deterministic.

The consequence, per filter:

- weight sum clearly negative -> almost every output negative -> ReLU erases the
  whole map;
- weight sum clearly positive -> almost no output negative -> ReLU never fires
  and the filter stays purely linear.

Five filters fell in the first group, four in the second. Only seven of sixteen
used the nonlinearity at all.

### 3.3 Why this would not have fixed itself during training

The derivative of ReLU is 0 wherever its input is negative. For a filter whose
output is negative nearly everywhere, the gradient reaching both its 27 weights
and its bias is therefore about 0. Nothing updates them, so nothing moves them
out of that state. The filter is dead permanently, before the first training
step. This is the failure mode known as **dying ReLU**.

### 3.4 Root cause

The He initialization used in `models/weights.py` cites He et al. 2015, which
assumes the layer input is centred on zero. It was being fed input with mean
0.4166. Each filter therefore carried a fixed offset of `sum(w) * 0.4166`,
which for the worst filter was `-2.68 * 0.4166 = -1.12` against an output
spread of only 0.74 - large enough to submerge the signal entirely.

The fault was in the data preparation, not in the initialization.

---

## 4. The two candidate fixes, measured side by side

Both were run on the **same 10 images**, with the **same kernel** (seed 0) and
the **same classification thresholds**, so the columns are directly comparable.

- **baseline** - `pixels / 255`, the original behaviour.
- **A** - `(pixels / 255 - 0.5) / 0.5`, one shift and one scale for all channels.
- **B** - `(pixels / 255 - mean) / std`, measured per colour channel.

A filter counts as **dead** when over 99 % of its output is negative, and as
**linear** when under 1 % is.

| | baseline | A | B |
|---|---|---|---|
| input min | +0.0000 | -1.0000 | -1.5390 |
| input max | +1.0000 | +1.0000 | +2.1595 |
| input mean | +0.4166 | -0.1667 | **+0.0157** |
| input `E[x^2]` | 0.2342 | 0.2703 | 0.7511 |
| conv std predicted | 0.6844 | 0.7352 | 1.2256 |
| conv std measured | 0.7379 | 0.7864 | 1.3017 |
| **dead filters** | **5** | **0** | **0** |
| **linear filters** | **4** | **0** | **0** |
| **healthy filters** | **7** | **16** | **16** |
| fraction negative, mean | 0.3399 | 0.5777 | **0.5244** |
| fraction negative, lowest filter | 0.0001 | 0.2846 | **0.4354** |
| fraction negative, highest filter | 0.9993 | 0.7443 | **0.5881** |
| correlation, weight sum vs fraction negative | -0.8881 | +0.8262 | +0.6980 |

### Reading the table

Both fixes remove every dead and every linear filter: all sixteen become
usable. They differ in how evenly.

The ideal fraction of negative output per filter is 0.5, meaning ReLU switches
each filter off about half the time. Measured spread across the sixteen
filters:

- baseline spans 0.0001 to 0.9993, a range of **0.9992**;
- A spans 0.2846 to 0.7443, a range of **0.4597**;
- B spans 0.4354 to 0.5881, a range of **0.1527**.

**B is three times tighter than A.** A overshoots: subtracting a flat 0.5 when
the true mean is 0.4166 pushes the input mean to -0.1667, which is why A's
correlation flips sign rather than vanishing. B lands the input mean at +0.0157,
within noise of zero.

A residual correlation of +0.698 remains under B. It comes from the input mean
not being exactly zero on this 10-image subset, which is a property of the
subset rather than of the constants.

---

## 5. Measured dataset statistics

Taken over 3000 train images, 62 s of run time, accumulated in `float64`.

| Channel | Mean | Std |
|---|---|---|
| R | 0.4400 | 0.2859 |
| G | 0.4115 | 0.2787 |
| B | 0.3852 | 0.2847 |

Stability was checked by splitting the 3000 images into two disjoint halves of
1500 and comparing:

- largest disagreement on the means: **0.0128**
- largest disagreement on the spreads: **0.0013**

The channel means are not interchangeable. R sits 0.055 above B, four times the
sampling noise, because the photographs lean red. That is why the constants are
per channel rather than one number for all three.

---

## 6. What changed in the code

Only `src/detect/data_loader.py` was touched.

```python
# before
pixels = pixels / PIXEL_MAX

# after
DATASET_MEAN = np.array([0.4400, 0.4115, 0.3852], dtype=np.float32)
DATASET_STD = np.array([0.2859, 0.2787, 0.2847], dtype=np.float32)
pixels = (pixels / PIXEL_MAX - DATASET_MEAN) / DATASET_STD
```

The subtraction happens while the array is still `(height, width, channels)`,
so the three constants line up with the last axis without any reshaping. The
transpose to `(channels, height, width)` follows as before.

`load_image` no longer returns values inside 0.0 to 1.0. It returns values
centred on 0 with a spread near 1; a black pixel lands near -1.5 and a white
one near +2.2. Any code that assumed the old range must be updated. As of this
report nothing did: `PIXEL_MAX` is still exported and still used by
`save_feature_map` in `src/image_process/main/conv_filter.py`, which stretches
a feature map to 0-255 for display and is unaffected.

---

## 7. What was NOT verified

Stated so the results above are not trusted further than they reach.

| Not covered | Reason |
|---|---|
| conv2, conv3, conv4, the output head | not written yet |
| 13 654 of the 13 754 train images | only the first 100 were run |
| The PyTorch cross-check beyond 5 images | run time |
| Whether a label box actually lands on a person | needs the box drawing step, not done |
| The val split | only train was measured |
| Filter health beyond conv1 | depends on layers that do not exist |

The filter-health figures come from 10 images. They are stable because they
average 16 384 positions per filter per image, but they are not a full-dataset
measurement.

---

## 8. How to reproduce

All measurement scripts were scratchpad tools, not project files, and were not
kept. Each is short enough to rewrite from its description:

1. **Contract check** - loop `iter_dataset("train", limit=100)`, assert the
   shape, dtype and range of every stage, and compare `relu` output against
   `np.where(x > 0, x, 0)`.
2. **PyTorch cross-check** - `F.pad(x, (1,1,1,1), mode="replicate")` then
   `F.conv2d(x, kernel, bias)`, and `F.max_pool2d(x, 2, 2)`; report the largest
   absolute difference against the hand-written functions.
3. **Filter health** - convolve 10 images, take `(output < 0).mean(axis=(1, 2))`
   to get one fraction per filter, and correlate it against
   `kernel.sum(axis=(1, 2, 3))`.
4. **Dataset statistics** - accumulate `sum` and `sum of squares` per channel in
   `float64` over 3000 images, then `std = sqrt(mean_of_squares - mean^2)`.
