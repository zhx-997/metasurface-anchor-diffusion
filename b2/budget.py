import numpy as np


def shortlist(prediction, condition, budget=13, first=None):
    """返回 (步骤, 锚点) 编号。输入只有预测功率与目标，入选后才能读严格仿真。"""
    p = np.asarray(prediction)
    c = np.asarray(condition, dtype=np.float64)
    if p.shape != (2, 64, 49) or c.shape != (50,) or not 1 <= budget <= 64:
        raise ValueError("Expected two sets of 64 predictions and one B2 condition")
    if (not np.isfinite(p).all() or not np.isfinite(c).all()
            or p.min() < 0 or c.min() < 0 or c[:-1].sum() <= 0):
        raise ValueError("Invalid power data")
    score = np.abs(p - c[:-1]).sum(-1) / c[:-1].sum()
    if first is None:
        # 合并两步，平分时按第一步优先、锚点编号从小到大。
        index = np.argsort(score.ravel(), kind="stable")[:budget]
        return np.column_stack(np.unravel_index(index, score.shape))
    if not 0 <= first <= budget:
        raise ValueError("Invalid first-stage quota")
    order = np.argsort(score, axis=1, kind="stable")
    return np.column_stack((np.repeat((0, 1), (first, budget-first)),
                            np.r_[order[0,:first], order[1,:budget-first]]))
