"""Vibration trend classification and onset estimation (make.fun bounty).

Reads <id>.in (one JSON line: timestamps/values) from MAKEFUN_INPUT_DIR
(default /input), writes <id>.out (one JSON line: label/onset_time) to
MAKEFUN_OUTPUT_DIR (default /output). Python 3.13, standard library only.
"""
import json
import math
import os
from statistics import median

med = median


def split_active(t, v):
    """Indices of 'active' readings: drop the low inactive floor cluster.

    Candidate splits are the multiplicative gaps in the sorted values,
    tried largest first. A split is a genuine floor only if the gap is
    huge, the two clusters overlap in time (floor logs interleave with
    active ones), or the upper cluster is a dense burst reaching the end.
    """
    n = len(v)
    sv = sorted(v)
    gaps = []
    for j in range(1, n):
        if sv[j - 1] > 0 and sv[j] / sv[j - 1] >= 1.4:
            gaps.append((sv[j] / sv[j - 1], j))
    gaps.sort(reverse=True)
    span = t[-1] - t[0]
    for r, j in gaps[:6]:
        if n - j < 4 or (j < 2 and r < 8):
            continue
        thr = sv[j]
        up = [i for i in range(n) if v[i] >= thr]
        lo = [i for i in range(n) if v[i] < thr]
        ov = min(t[up[-1]], t[lo[-1]]) - max(t[up[0]], t[lo[0]])
        dens_up = len(up) / max(1e-9, t[up[-1]] - t[up[0]])
        dens_lo = len(lo) / max(1e-9, t[lo[-1]] - t[lo[0]])
        reaches_end = t[up[-1]] >= t[0] + 0.9 * span
        if r >= 6 or ov >= 0.3 * span or (reaches_end and r >= 2.5 and dens_up >= 4 * dens_lo):
            return up
    return list(range(n))


def mark_glitches(v):
    """Isolated single readings far from two agreeing neighbours."""
    m = len(v)
    g = [False] * m
    for i in range(1, m - 1):
        a, b = v[i - 1], v[i + 1]
        if max(a, b) <= 1.6 * min(a, b):
            if v[i] > 2.5 * max(a, b) or v[i] < min(a, b) / 2.5:
                g[i] = True
    return g


def solve(t, v):
    n = len(v)
    if n < 15:
        return 'insufficient_data', None
    ai = split_active(t, v)
    at = [t[i] for i in ai]
    av = [v[i] for i in ai]
    # Rules A and B take precedence regardless of shape.
    if len(ai) < 15 or at[-1] - at[0] < 14:
        return 'insufficient_data', None
    g = mark_glitches(av)
    ct = [at[i] for i in range(len(at)) if not g[i]]
    cv = [av[i] for i in range(len(av)) if not g[i]]
    m = len(cv)
    y = [math.log(x) for x in cv]
    k0 = max(6, m // 3)
    Lstart = med(y[:k0])
    mad0 = med([abs(y[i] - Lstart) for i in range(min(k0, m))]) or 0.01
    sm = [med(y[max(0, i - 1):i + 2]) for i in range(m)]

    def spike_check(peak_need, drop_need):
        thr_hi = Lstart + max(peak_need, 3.5 * mad0)
        thr_lo = Lstart + 0.12
        i = 0
        while i < m:
            if sm[i] > thr_hi:
                j = i
                while j + 1 < m and sm[j + 1] > thr_lo:
                    j += 1
                after = y[j + 1:]
                if j - i + 1 >= 3 and ct[j] - ct[i] >= 1.0 and len(after) >= 3:
                    # Restart transient: elevation right after a long gap
                    # (or at the start) that decays away -- not a spike.
                    gap_before = ct[i] - ct[i - 1] if i > 0 else 1e9
                    reg = y[i:j + 1]
                    half = max(1, len(reg) // 2)
                    if not ((i <= 1 or gap_before >= 5) and med(reg[half:]) < med(reg[:half]) - 0.25):
                        rec = med(after)
                        peak = med(reg)
                        if peak - rec >= drop_need and rec - Lstart <= 0.35:
                            on_t = ct[i]
                            pre = [x for x in at if x < on_t]
                            if len(pre) >= 6 and pre[-1] - pre[0] >= 10 and \
                                    sum(1 for x in at if x >= on_t) >= 7 and at[-1] - on_t >= 14:
                                return on_t
                i = j + 1
            else:
                i += 1
        return None

    sp = spike_check(0.45, 0.35)
    if sp is not None:
        return 'spike_recovery', sp

    # Step / sustained-rise: scan a change point, comparing a constant+
    # constant fit (step) with constant+linear fit (rise), in log space.
    S = [0.0] * (m + 1)
    S2 = [0.0] * (m + 1)
    ST = [0.0] * (m + 1)
    ST2 = [0.0] * (m + 1)
    STY = [0.0] * (m + 1)
    for i in range(m):
        S[i + 1] = S[i] + y[i]
        S2[i + 1] = S2[i] + y[i] * y[i]
        ST[i + 1] = ST[i] + ct[i]
        ST2[i + 1] = ST2[i] + ct[i] * ct[i]
        STY[i + 1] = STY[i] + ct[i] * y[i]

    def sse_const(a, b):
        nn = b - a
        s = S[b] - S[a]
        return (S2[b] - S2[a]) - s * s / nn

    def sse_lin(a, b):
        nn = b - a
        sx = ST[b] - ST[a]
        sy = S[b] - S[a]
        sxx = ST2[b] - ST2[a]
        sxy = STY[b] - STY[a]
        syy = S2[b] - S2[a]
        den = nn * sxx - sx * sx
        if den <= 0:
            return sse_const(a, b)
        return syy - (sy * sy) / nn - ((nn * sxy - sx * sy) ** 2) / (nn * den)

    sse1 = sse_const(0, m)
    bestA = (1e300, -1)
    bestB = (1e300, -1)
    for i in range(4, m - 3):
        # Confirmation support: >=6 pre readings over >=10 days,
        # >=7 post readings over >=14 days.
        if i < 6 or ct[i - 1] - ct[0] < 10:
            continue
        if m - i < 7 or ct[-1] - ct[i] < 14:
            continue
        sa = sse_const(0, i) + sse_const(i, m)
        if sa < bestA[0]:
            bestA = (sa, i)
        sb = sse_const(0, i) + sse_lin(i, m)
        if sb < bestB[0]:
            bestB = (sb, i)

    if bestA[1] >= 0:
        iA = bestA[1]
        shiftA = med(y[iA:]) - med(y[:iA])
        gain = 1 - min(bestA[0], bestB[0]) / sse1 if sse1 > 0 else 0
        if shiftA > max(0.14, 3 * mad0) and gain > 0.25:
            if bestA[0] > 1e-9 and bestB[0] < 0.72 * bestA[0]:
                # Sustained rise: refine onset as the first sustained
                # crossing above the extrapolated pre-baseline trend.
                rough = bestB[1]
                cut = ct[rough] - 3
                base = [(ct[i], y[i]) for i in range(m) if ct[i] <= cut]
                if len(base) < 6:
                    base = [(ct[i], y[i]) for i in range(min(k0, m))]
                nn = len(base)
                sx = sum(p[0] for p in base)
                sy = sum(p[1] for p in base)
                sxx = sum(p[0] * p[0] for p in base)
                sxy = sum(p[0] * p[1] for p in base)
                den = nn * sxx - sx * sx
                if den > 0:
                    b1 = (nn * sxy - sx * sy) / den
                    b0 = (sy - b1 * sx) / nn
                else:
                    b1, b0 = 0.0, sy / nn
                resid = [abs(p[1] - (b0 + b1 * p[0])) for p in base]
                delta = min(0.2, max(0.05, 2.2 * med(resid)))
                sm5 = [med(y[max(0, i - 2):i + 3]) for i in range(m)]
                onset = ct[rough]
                for i in range(4, m):
                    if ct[i] < ct[rough] - 20:
                        continue
                    if sm5[i] > b0 + b1 * ct[i] + delta and \
                            (i + 1 >= m or sm5[i + 1] > b0 + b1 * ct[i + 1] + delta):
                        onset = ct[i]
                        break
                return 'sustained_rise', onset
            return 'step_stable', ct[iA]

    sp = spike_check(0.30, 0.30)
    if sp is not None:
        return 'spike_recovery', sp

    # Rule C: a clear upward departure only at the very end, with 2-5
    # elevated active readings (glitches excluded) and the departure
    # midpoint less than 7 days before the last active timestamp.
    k = m
    while k > 0 and y[k - 1] > Lstart + 0.17:
        k -= 1
    tail = m - k
    if 2 <= tail <= 5 and k >= 6:
        first_elev_t = ct[k]
        last_pre_t = None
        for x in at:
            if x < first_elev_t:
                last_pre_t = x
        if last_pre_t is not None and at[-1] - (last_pre_t + first_elev_t) / 2 < 7:
            tail_med = med(y[k:])
            earlier = False
            run = 0
            for idx in range(k):
                if y[idx] > tail_med - 0.1:
                    run += 1
                else:
                    run = 0
                if run >= 3:
                    earlier = True
            decaying = tail >= 3 and cv[-1] < cv[k] * 0.65
            if not earlier and not decaying:
                return 'insufficient_data', None

    return 'no_change', None


def main():
    idir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    odir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(odir, exist_ok=True)
    for fn in sorted(os.listdir(idir)):
        if not fn.endswith('.in'):
            continue
        out_path = os.path.join(odir, fn[:-3] + '.out')
        try:
            with open(os.path.join(idir, fn), encoding='utf-8') as f:
                d = json.load(f)
            label, onset = solve(d['timestamps'], d['values'])
        except Exception:
            label, onset = 'no_change', None
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(json.dumps({'label': label, 'onset_time': onset}) + '\n')
        os.chmod(out_path, 0o644)


if __name__ == '__main__':
    main()
