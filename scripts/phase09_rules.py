# scripts/phase09_rules.py — pure numpy / fractions, no torch, no file I/O, no main
import numpy as np
from fractions import Fraction


def multiplicity(keys) -> np.ndarray:
    """For each row i, count rows j sharing the transition (keys[:,0], keys[:,1])."""
    pairs = np.stack([keys[:, 0], keys[:, 1]], axis=1)
    _, inv, counts = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    return counts[inv].astype(np.int64)


def oversampling_ratio(keys, labels) -> float:
    """(pos rows / pos transitions) / (neg rows / neg transitions); positives are label 1."""
    labels = np.asarray(labels)
    n = len(labels)
    pairs = np.stack([keys[:, 0], keys[:, 1]], axis=1)
    _, inv = np.unique(pairs, axis=0, return_inverse=True)
    n_trans = len(inv)
    pos = labels.astype(np.int64)
    neg = 1 - pos
    pos_trans = np.zeros(n_trans, dtype=np.int64)
    neg_trans = np.zeros(n_trans, dtype=np.int64)
    np.add.at(pos_trans, inv, pos)
    np.add.at(neg_trans, inv, neg)
    if bool(np.any((pos_trans > 0) & (neg_trans > 0))):
        raise ValueError("a transition carries both labels")
    pos_rows = int(pos.sum())
    neg_rows = int(neg.sum())
    if pos_rows == 0 or neg_rows == 0:
        raise ValueError("a class is absent")
    n_pos_trans = int((pos_trans > 0).sum())
    n_neg_trans = int((neg_trans > 0).sum())
    return float((pos_rows / n_pos_trans) / (neg_rows / n_neg_trans))


def slope_median(logits, labels, a, b) -> float:
    """Median of a * p * (1 - p) over label-0 rows, p = sigmoid(a * z + b) in float64."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    mask = labels == 0
    if not bool(mask.any()):
        raise ValueError("no label-0 rows")
    with np.errstate(over="ignore"):
        p = 1.0 / (1.0 + np.exp(-(a * logits[mask] + b)))
    return float(np.median(a * p * (1.0 - p)))


def r0_gate(slope_r, slope_pcal) -> bool:
    if slope_pcal <= 0:
        raise ValueError("slope_pcal must be positive")
    return bool(3 * slope_r <= slope_pcal)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based average ranks of `values`; tied values share the mean of the ranks they span."""
    n = len(values)
    order = np.argsort(values, kind="mergesort")
    s = values[order]
    ranks_sorted = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]:
            j += 1
        ranks_sorted[i:j + 1] = (i + 1 + j + 1) / 2.0
        i = j + 1
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def auc(logits, labels):
    """Mann-Whitney AUC with average ranks for ties; None if either class is absent."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    n = len(labels)
    n_pos = int(labels.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _average_ranks(logits)
    pos_rank_sum = float(ranks[labels].sum())
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def per_step_table(logits, labels, keys) -> list:
    """One dict per distinct k = keys[:,1] - keys[:,2], ascending k."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    kvals = (keys[:, 1] - keys[:, 2]).astype(np.int64)
    out = []
    for kv in np.unique(kvals):
        m = kvals == kv
        out.append({
            "k": int(kv),
            "n": int(m.sum()),
            "positives": int(labels[m].sum()),
            "auc": auc(logits[m], labels[m]),
        })
    return out


def w0_select(results, pcal):
    """Qualifying weight with fewest timeouts (ties: larger weight); None if none qualify."""
    best = None
    for w, r in results.items():
        if 2 * r["collisions"] <= 3 * pcal["collisions"]:
            if best is None:
                best = w
            else:
                r_best = results[best]
                if r["timeouts"] < r_best["timeouts"] or (
                        r["timeouts"] == r_best["timeouts"] and w > best):
                    best = w
    return best


def p1(x_timeouts, pcal_timeouts) -> dict:
    x = list(x_timeouts)
    p = list(pcal_timeouts)
    if len(x) != 6 or len(p) != 6:
        raise ValueError("both lists must have length 6")
    x_total = int(sum(x))
    pcal_total = int(sum(p))
    x_at_most_5 = int(sum(t <= 5 for t in x))
    testable = bool(sum(t >= 10 for t in p) >= 3)
    if not testable:
        held = None
    else:
        held = bool(2 * x_total <= pcal_total and x_at_most_5 >= 5)
    return {
        "testable": testable,
        "held": held,
        "x_total": x_total,
        "pcal_total": pcal_total,
        "x_at_most_5": x_at_most_5,
    }


def p2(x_collisions, tf_collisions, pcal_collisions) -> dict:
    x = list(x_collisions)
    tf = list(tf_collisions)
    p = list(pcal_collisions)
    if len(x) != 6 or len(tf) != 6 or len(p) != 6:
        raise ValueError("all lists must have length 6")
    below_tf = int(sum(a < b for a, b in zip(x, tf)))
    x_total = int(sum(x))
    pcal_total = int(sum(p))
    held = bool(below_tf >= 5 and 2 * x_total <= 3 * pcal_total)
    return {
        "below_tf": below_tf,
        "x_total": x_total,
        "pcal_total": pcal_total,
        "held": held,
    }


def p3(rows, x_failures, pcal_failures) -> dict:
    x = list(x_failures)
    p = list(pcal_failures)
    n = len(rows)
    if n < 1 or len(x) != n or len(p) != n:
        raise ValueError("rows, x_failures and pcal_failures must be equal length and non-empty")
    against = int(sum(r["p"] < 0.05 and r["pcal_only"] > r["x_only"] for r in rows))
    held = bool(against == 0 and sum(x) <= sum(p) + 5 * n)
    return {
        "against": against,
        "x_mean": sum(x) / n,
        "pcal_mean": sum(p) / n,
        "held": held,
    }


def fixes(p1_result, p2_result, p3_result) -> bool:
    return bool(p1_result["held"] is True and p2_result["held"] and p3_result["held"])
