# ============================================================
# RESIDUAL BLOCK - PURE PYTHON
#
# y = F(x) + x
#
# x -> Conv -> Norm -> ReLU -> (+ x) -> y
# ============================================================


# ------------------------------------------------------------
# 1. CONVOLUTION
# ------------------------------------------------------------
def conv2d(x, kernel, bias=0.0, stride=1, padding=0):
    """
    x      : ma trận input 2D
    kernel : ma trận kernel 2D
    bias   : bias
    stride : bước trượt
    padding: số lớp zero-padding

    Output:
        Conv(x)
    """

    # Kích thước input
    H = len(x)
    W = len(x[0])

    # Kích thước kernel
    KH = len(kernel)
    KW = len(kernel[0])

    # Padding
    padded_H = H + 2 * padding
    padded_W = W + 2 * padding

    padded = [
        [0.0 for _ in range(padded_W)]
        for _ in range(padded_H)
    ]

    # Copy input vào giữa
    for i in range(H):
        for j in range(W):
            padded[i + padding][j + padding] = x[i][j]

    # Kích thước output
    OH = (padded_H - KH) // stride + 1
    OW = (padded_W - KW) // stride + 1

    output = [
        [0.0 for _ in range(OW)]
        for _ in range(OH)
    ]

    # Convolution
    for i in range(OH):
        for j in range(OW):

            value = 0.0

            for ki in range(KH):
                for kj in range(KW):

                    input_value = padded[
                        i * stride + ki
                    ][
                        j * stride + kj
                    ]

                    kernel_value = kernel[ki][kj]

                    value += input_value * kernel_value

            output[i][j] = value + bias

    return output


# ------------------------------------------------------------
# 2. NORMALIZATION
# ------------------------------------------------------------
def normalize(x, epsilon=1e-5):
    """
    Normalization đơn giản:

        mean = average(x)
        variance = average((x - mean)^2)

        x_norm = (x - mean) / sqrt(variance + epsilon)

    Không dùng math.sqrt để giữ pure Python tuyệt đối.
    """

    # Flatten matrix
    values = []

    for row in x:
        for value in row:
            values.append(value)

    # Mean
    mean = 0.0

    for value in values:
        mean += value

    mean /= len(values)

    # Variance
    variance = 0.0

    for value in values:
        diff = value - mean
        variance += diff * diff

    variance /= len(values)

    # sqrt bằng Newton-Raphson
    def sqrt_newton(value):
        if value == 0:
            return 0.0

        guess = value

        for _ in range(20):
            guess = 0.5 * (guess + value / guess)

        return guess

    std = sqrt_newton(variance + epsilon)

    # Normalize
    output = []

    for row in x:

        new_row = []

        for value in row:

            normalized = (value - mean) / std

            new_row.append(normalized)

        output.append(new_row)

    return output


# ------------------------------------------------------------
# 3. ReLU
# ------------------------------------------------------------
def relu(x):
    """
    ReLU:

        f(x) = max(0, x)
    """

    output = []

    for row in x:

        new_row = []

        for value in row:

            if value > 0:
                new_row.append(value)
            else:
                new_row.append(0.0)

        output.append(new_row)

    return output


# ------------------------------------------------------------
# 4. RESIDUAL ADDITION
# ------------------------------------------------------------
def add_residual(Fx, x):
    """
    y = F(x) + x
    """

    H = len(Fx)
    W = len(Fx[0])

    # Hai tensor phải cùng kích thước
    if len(x) != H:
        raise ValueError("Residual shape mismatch")

    if len(x[0]) != W:
        raise ValueError("Residual shape mismatch")

    output = []

    for i in range(H):

        row = []

        for j in range(W):

            value = Fx[i][j] + x[i][j]

            row.append(value)

        output.append(row)

    return output


# ------------------------------------------------------------
# 5. RESIDUAL BLOCK
# ------------------------------------------------------------
def residual_block(x, kernel, bias=0.0):
    """
    Toàn bộ:

        x
        |
        Conv
        |
        Norm
        |
        ReLU
        |
        + <------ x
        |
        y
    """

    # F(x)
    out = conv2d(
        x,
        kernel,
        bias=bias,
        stride=1,
        padding=1
    )

    out = normalize(out)

    out = relu(out)

    # y = F(x) + x
    y = add_residual(out, x)

    return y


# ============================================================
# TEST
# ============================================================

x = [
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
    [7.0, 8.0, 9.0]
]


kernel = [
    [1.0, 0.0, -1.0],
    [1.0, 0.0, -1.0],
    [1.0, 0.0, -1.0]
]


y = residual_block(x, kernel)


print("Input:")
for row in x:
    print(row)


print("\nOutput:")
for row in y:
    print(row)