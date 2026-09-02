import numpy as np
from PIL import Image

# ============================================================
# 1. READ CONVOLUTION OUTPUT
# ============================================================
image = Image.open("conv.jpg").convert("L")
x = np.asarray(image, dtype=np.float32)

# ============================================================
# 2. ACTIVATION — ReLU
# ============================================================
def relu(x):
    return np.maximum(0, x)

# ============================================================
# 3. APPLY ACTIVATION
# ============================================================
y = relu(x)

# ============================================================
# 4. MAKE RESULT VIEWABLE
# ============================================================
y = np.clip(y, 0, 255).astype(np.uint8)

print("Input shape:", x.shape)
print("Output shape:", y.shape)

# ============================================================
# 5. SAVE
# ============================================================
Image.fromarray(y).save("activate.jpg")

print("\nActivation: ReLU")
print("Done.")