# =============================================================================
#  FILE     : src/image_process/main/flatten.py
#  MODULE   : image_process / main
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Turn the 2D pooled feature map into a 1D vector of numbers.
#
#  INTRODUCTION
#      A convolution layer thinks in rows and columns. A fully-connected layer
#      does not: it only accepts one long line of numbers. This file is the
#      bridge between the two:
#
#          pooled.jpg  (height x width)  ->  flat.npy  (height * width,)
#
#      Nothing is computed here. No number changes value. Only the SHAPE of the
#      array changes, from two dimensions to one.
#
#      From this step on the data is no longer a picture, so it is stored as
#      .npy (NumPy's own array format) instead of .jpg. A .jpg can only hold
#      whole numbers 0-255 and compresses them lossily, which would corrupt the
#      values the next layers need.
#
#  CONTENTS
#      - flatten_feature_map() : 2D array -> 1D array
#
#  DEPENDS ON (what this file needs)
#      - numpy, PIL
#      - pooled.jpg, produced by main/pooling.py
#
#  USED BY (who needs this file)
#      - main/dense.py, which reads flat.npy
#
#  RUN STANDALONE
#      cd src/image_process
#      python main/flatten.py
# =============================================================================

import numpy as np
from PIL import Image


# ============================================================
# 1. LOAD POOLED FEATURE MAP
# ============================================================

image = Image.open("pooled.jpg").convert("L")
x = np.asarray(image, dtype=np.float32)

print("Input shape :", x.shape)


# ============================================================
# 2. FLATTEN
# ============================================================

def flatten_feature_map(x):
    """
    WHAT IT DOES
        Lay a 2D array out as a single 1D array, row after row.

    PARAMETERS
        x (np.ndarray): 2D array of shape (height, width).

    RETURNS
        np.ndarray: 1D array of length height * width. Row 0 comes first,
                    then row 1, and so on. Values are copied unchanged.

    EXAMPLE
        flatten_feature_map(np.array([[1, 2], [3, 4]]))
        -> array([1., 2., 3., 4.])
    """
    # -1 tells NumPy: "work out this length yourself from the total number
    # of elements". One dimension only, so it becomes height * width.
    return x.reshape(-1)


# ============================================================
# 3. APPLY FLATTEN
# ============================================================

flat = flatten_feature_map(x)

print("Output shape:", flat.shape)
print("First 8 values:", flat[:8])


# ============================================================
# 4. SAVE
# ============================================================

np.save("flat.npy", flat)
print("Saved: flat.npy")
