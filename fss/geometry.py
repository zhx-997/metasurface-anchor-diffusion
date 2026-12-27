import numpy as np


PERIOD_MM = 6.096

# Howard (2025), Fig. 6.1(b)。每行从左到中心，高位在左。行号自上而下。
REFERENCE = np.unpackbits(np.array([
    0x2C, 0x5D, 0xF4, 0xAD, 0xCD, 0xDC, 0x80, 0x6E,
    0xF2, 0xE5, 0x98, 0xBA, 0x36, 0x45, 0x92,
], dtype=np.uint8))


def index_map():
    """15 行、每行 30 个半格。位编号采用本项目的行优先顺序。"""
    row = np.arange(15)[:, None]
    column = np.arange(30)
    return 8 * row + (np.minimum(column, 29 - column) + row % 2) // 2


def expand(bits):
    """把 [..., 120] 个二值变量展开成 [..., 30, 30] 个等边方格。"""
    bits = np.asarray(bits)
    if bits.shape[-1:] != (120,) or bits.dtype.kind not in "biu":
        raise ValueError("Expected 120 binary integer variables per cell")
    if not np.isin(bits, (0, 1)).all():
        raise ValueError("Non-binary geometry")
    return np.repeat(bits[..., index_map()], 2, axis=-2)


def corner_contacts(grid):
    """相邻四格只有对角两格覆金属的位置，包含跨周期边界的位置。"""
    grid = np.asarray(grid)
    if grid.shape[-2:] != (30, 30) or not np.isin(grid, (0, 1)).all():
        raise ValueError("Expected a 30 by 30 binary unit cell")
    right = np.roll(grid, -1, axis=-1)
    below = np.roll(grid, -1, axis=-2)
    opposite = np.roll(right, -1, axis=-2)
    return (grid == opposite) & (right == below) & (grid != right)


def check():
    # 独立按每行碎片的半格数构造参数图，含镜像轴与周期接缝。
    rows = []
    for r in range(15):
        widths = [1] + [2] * 7 if r % 2 else [2] * 7 + [1]
        left = np.repeat(np.arange(8) + 8 * r, widths)
        rows.append(np.concatenate((left, left[::-1])))
    np.testing.assert_array_equal(index_map(), rows)
    pattern = expand(REFERENCE)
    np.testing.assert_array_equal(pattern[:, ::-1], pattern)
    # 用论文版图的所有单比特邻居检查每一位的覆盖范围。
    neighbors = np.repeat(REFERENCE[None, :], 120, axis=0)
    k = np.arange(120)
    neighbors[k, k] ^= 1
    affected = expand(neighbors) != pattern
    np.testing.assert_array_equal(affected.sum(0), np.ones((30, 30), dtype=int))
    area, count = np.unique(affected.sum((1, 2)), return_counts=True)
    np.testing.assert_array_equal(area, [4, 8])
    np.testing.assert_array_equal(count, [15, 105])
    if REFERENCE.sum() != 62 or pattern.sum() != 476:
        raise ValueError("Unexpected reference metal area")
    print(f"120 variables, 62 set, 476/900 metal squares ({pattern.mean():.3%})")
    points = np.argwhere(corner_contacts(pattern))
    vertices = (points + 1) % 30
    print(f"Pitch {PERIOD_MM / 30:.4f} mm, contact vertices (row, col) {vertices.tolist()}")


if __name__ == "__main__":
    check()
