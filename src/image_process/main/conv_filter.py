import numpy as np
from PIL import Image


# ============================================================
# 1. IMAGE
# ============================================================

image = Image.open("input.jpg").convert("L")
x = np.asarray(image, dtype=np.float32)


# ============================================================
# 2. KERNEL — CHANGE THESE VALUES MANUALLY
# ============================================================

kernel = np.array([
    [0,  0,  0, 0],
    [0,  1,  0, 0],
    [0,  0,  0, 0],
    [0,  0,  0, 0],
], dtype=np.float32)


# ============================================================
# 3. CONVOLUTION
# ============================================================

def conv2d(x, kernel):
    k = kernel.shape[0]
    pad = k//2
    # Add border so output keeps the same size
    xp = np.pad(x, pad, mode="edge")
    h, w = x.shape
    output = np.zeros((h, w), dtype=np.float32)

    for i in range(h):
        for j in range(w):

            # Region currently under the kernel
            region = xp[i:i+k, j:j+k]
            # Multiply each pixel by its kernel weight
            # then add everything together
            output[i, j] = np.sum(region * kernel)

    return output


# ============================================================
# 4. APPLY KERNEL
# ============================================================

y = conv2d(x, kernel)


# ============================================================
# 5. MAKE RESULT VIEWABLE
# ============================================================

y = np.clip(y, 0, 255).astype(np.uint8)
print("Input shape:", x.shape)
print("Output shape:", y.shape)

# ============================================================
# 6. SAVE
# ============================================================

Image.fromarray(y).save("conv.jpg")


print("Kernel:")
print(kernel)

print("\nDone.")