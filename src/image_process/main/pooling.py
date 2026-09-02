import numpy as np
from PIL import Image


# ============================================================
# 1. LOAD FEATURE MAP
# ============================================================

image = Image.open("activate.jpg").convert("L")
x = np.asarray(image, dtype=np.float32)

print("Input shape :", x.shape)


# ============================================================
# 2. MAX POOLING
# ============================================================

def max_pool2d(x, pool_size=2, stride=2):
    h, w = x.shape

    out_h = (h - pool_size) // stride + 1
    out_w = (w - pool_size) // stride + 1

    output = np.zeros((out_h, out_w), dtype=np.float32)

    for i in range(out_h):
        for j in range(out_w):

            # Get the small region
            region = x[
                i * stride : i * stride + pool_size,
                j * stride : j * stride + pool_size
            ]

            # Keep the strongest value
            output[i, j] = np.max(region)

    return output


# ============================================================
# 3. APPLY POOLING
# ============================================================

pooled = max_pool2d(x, pool_size=2, stride=2)

print("Output shape:", pooled.shape)


# ============================================================
# 4. CONVERT TO IMAGE
# ============================================================

pooled = np.clip(pooled, 0, 255).astype(np.uint8)


# ============================================================
# 5. SAVE
# ============================================================

Image.fromarray(pooled).save("pooled.jpg")
print("Saved: pooled.jpg")