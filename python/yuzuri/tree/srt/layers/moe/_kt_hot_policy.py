"""CPU-side measurements and expert selection for dynamic hot lending."""

import numpy as np


# -- the period and the bar ---------------------------------------------------------
# What a round costs and what a swap wins are measured where they happen, in seconds of the decode:
#   r0  the host time of a round without its loads (counts, scores, the choice);
#   b   the host time of one swap's load (the copy from the arena);
#   g   what one route on the CPU adds to a forward: the slope of the forward time against the routes the tables
#       did not hold, over consecutive windows' differences (a slow drift, the context growing, cancels). It
#       stands once it is more than twice its standard error away from zero;
#   q   per forward, the rate the swaps wait for: for each swap half the rate it wins (the wait for a round,
#       P / 2 forwards on average) plus the new expert's rate (in no table until the next round, P forwards);
#   T   how long a place keeps an expert: the places over the swaps a forward (their turnover).
# A score is a rate x half-life / ln 2. A swap of a victim scored v for an expert scored e wins, over the T
# forwards it lasts, g x ln 2 / half-life x (e x (T - P) - v x T) and costs b:
#   swap when  e x (1 - P / T) - v > b x half-life / (g x ln 2 x T)    (the bar)
# and a period P costs r0 / P + g x q x P a forward, least at
#   P = sqrt(r0 / (g x q))                                             (between 4 and half the half-life)
# Until g, b and r0 stand on every rank (and where the loads run in the background, GGUF: no b), the period and
# new > victim x KT_KV_HOT_DYN_HYST stay as they start.
_LN2 = float(np.log(2.0))


def new_driver(period):
    return {"period": period, "since": 0, "t_call": None, "gap_sum": 0.0, "gap_max": 0.0, "gaps": 0, "f": None,
            "win": None, "last_xy": None, "masks": [], "counted": None,
            "n": 0, "sxx": 0.0, "sxy": 0.0, "syy": 0.0, "g": None, "g_se": None,
            "r0": None, "b": None, "q": None, "s": None, "T": None, "bar": None}


def ema(D, key: str, v: float, period: int, half_life: float) -> None:
    D[key] = v if D[key] is None else D[key] + (v - D[key]) * (1.0 - 0.5 ** (period / half_life))


def advance(D, t_in, half_life):
    """Return the elapsed period and previous window only when a round is due."""
    if D["t_call"] is not None:
        gap = t_in - D["t_call"]
        D["gap_sum"] += gap
        D["gap_max"] = max(D["gap_max"], gap)
        D["gaps"] += 1
    D["t_call"] = t_in
    D["since"] += 1
    if D["since"] < D["period"]:
        return
    period, D["since"] = D["since"], 0
    # this window's forward time: none when a prompt or a pause sat in it (one gap far above the others, or the
    # window far above the ones before)
    y = D["gap_sum"] / D["gaps"] if D["gaps"] else None
    if y is not None and (D["gap_max"] > 2.0 * y or (D["f"] is not None and y > 2.0 * D["f"])):
        y = None
    if y is not None:
        ema(D, "f", y, period, half_life)
    D["gap_sum"], D["gap_max"], D["gaps"] = 0.0, 0.0, 0
    win, D["win"] = D["win"], (y, period)  # (the counts of a window come a round after its time)
    return period, win


def observe_window(D, x: float, y: float) -> None:
    """One window: x routes a forward the tables did not hold, y seconds a forward."""
    last, D["last_xy"] = D["last_xy"], (x, y)
    if last is None:
        return
    dx, dy = x - last[0], y - last[1]
    D["n"] += 1
    D["sxx"] += dx * dx
    D["sxy"] += dx * dy
    D["syy"] += dy * dy
    if D["n"] < 3 or D["sxx"] <= 0:
        return
    g = D["sxy"] / D["sxx"]
    se = (max(D["syy"] - g * D["sxy"], 0.0) / (D["n"] - 1) / D["sxx"]) ** 0.5
    D["g_se"] = se
    D["g"] = g if g > 2.0 * se else None


def observe_swaps(D, moved, count, period, half_life):
    ema(D, "q", moved * _LN2 / half_life / period, period, half_life)
    ema(D, "s", count / period, period, half_life)


def proposal(D, layers, resident, half_life, fixed_period, default_period=None):
    """Local measurements in the integer units used by the rank reduction."""
    g = D["g"]
    ok = bool(g) and D["r0"] is not None and D["b"] is not None
    P, T, bar = D["period"], 0, 0
    if ok:
        if not fixed_period:
            top = max(4, int(half_life / 2))
            if default_period is not None and D["g_se"] is not None and D["g_se"] * 6.0 >= g:
                top = min(top, default_period)
            if D["q"] is None:
                P = min(top, default_period) if default_period is not None else top
            elif not D["q"]:
                P = top
            else:
                P = int(min(top, max(4, round((D["r0"] / (g * D["q"])) ** 0.5))))
        places = sum(L.k + (L.n if resident and L.res_t is not None else 0) for L in layers)
        T = int(min(1 << 30, max(2 * P, places / D["s"]))) if D["s"] else 1 << 30
        bar = int(D["b"] * half_life / (g * _LN2 * T) * 1e6)
    return ok, P, T, bar


def invalidate_window(D) -> None:
    """Drop in-flight hit masks and window slope delta after slots are evicted."""
    D["masks"].clear()
    D["last_xy"] = None


def reset_after_regrow(D, default_period: int, fixed_period: bool) -> None:
    """Re-anchor workload-dependent policy state after post-prefill slot regrowth.

    Hardware timings (g, r0, b) remain valid; stale pre-shrink masks, elapsed
    gaps, and low-turnover EMAs from a larger slot budget must not delay
    adaptation in the new context.
    """
    D["masks"].clear()
    D["win"] = None
    D["last_xy"] = None
    D["t_call"] = None
    D["gap_sum"] = 0.0
    D["gap_max"] = 0.0
    D["gaps"] = 0
    D["since"] = 0
    D["q"] = None
    D["s"] = None
    if not fixed_period:
        D["period"] = min(D["period"], default_period)


def held_mask(layers, shape, res, new):
    """What the tables hold through the window that starts now: the held experts less the ones this round chose
    (those enter the table a round later)."""
    M = np.zeros(shape, dtype=bool)
    for L in layers:
        on = [e for e in L.held[: L.k] if e >= 0] + (L.res_now if res else [])
        if on:
            M[L.idx, on] = True
    for i, e in new:
        M[i, e] = False
    return M


def published_hits(seen, prefix, ids, held):
    """Only newly available experts' routes since publication are extra hits."""
    i, e = zip(*ids)
    delta = seen[i, e] - prefix[i, e]
    return float(np.maximum(delta[~held[i, e]], 0).sum())


def counted_mask(D, layers, shape, res):
    C = D["counted"]
    if C is None or C.shape != shape:
        C = np.zeros(shape, dtype=bool)
        for L in layers:
            C[L.idx, 0 if res else L.n:] = True
        D["counted"] = C
    return C


def is_ep(L) -> bool:
    """The slots hold whole experts, this rank's share (kt_gguf_hot.py under KT_GGUF_HOT_EP)."""
    return bool(getattr(L.method, "ep", False))


def is_gguf(L) -> bool:
    """The slots' method is the GGUF hot method (kt_gguf_hot.py): raw GGUF rows, a reader for more."""
    return getattr(L.method, "reader", None) is not None and hasattr(L.method, "fill_experts")


def _eligible(D, Ls, res, shape):
    """The experts each of these layers may take into a place: past the resident ones unless the resident rows
    swap too, and under EP this rank's."""
    key = (tuple(L.idx for L in Ls), tuple(res), shape)
    if D.get("may_key") != key:
        A = np.zeros(shape, dtype=bool)
        for i, (L, r) in enumerate(zip(Ls, res)):
            A[i, 0 if r else L.n:] = True
            if is_ep(L):
                A[i, np.arange(shape[1]) % L.method.world != L.method.rank] = False
        D["may_key"], D["may"] = key, A
    return D["may"]


def select_swaps(D, Ls, S, budget, *, resident, hysteresis, cap, early=False):
    """Rank candidate swaps without changing the layers or submitting copies."""
    swaps = []  # (layer, 0: slot / 1: resident row, its index, expert out, expert in)
    moved = 0.0  # the scores the swaps move, as in q
    if not Ls:
        return swaps, moved
    bar = D["bar"]
    tilt = 1.0 - D["period"] / D["T"] if D["T"] else 1.0
    # Every layer at once. A layer's places are its lent slots, and with the dynamic resident rows those rows
    # too (one pool: the lowest score anywhere goes). The places are given up in order: the empty ones as they
    # stand, then the lowest score first; the experts come in by score, the highest first; pair i swaps while
    # every pair before it did.
    res = [resident and L.res_t is not None for L in Ls]
    width = max(L.k + (L.n if r else 0) for L, r in zip(Ls, res))
    place = np.full((len(Ls), width), -2, dtype=np.int64)  # the expert a place holds; -1 empty, -2 no place
    for i, (L, r) in enumerate(zip(Ls, res)):
        place[i, : L.k] = L.held[: L.k]
        if r:
            place[i, L.k: L.k + L.n] = L.res_held
    Sl = S[[L.idx for L in Ls]]
    free = _eligible(D, Ls, res, Sl.shape).copy()  # the experts a layer may take: not held, this rank's
    ii, jj = np.nonzero(place >= 0)
    free[ii, place[ii, jj]] = False
    cs = np.where(free, Sl, -np.inf)
    ci = np.argsort(-cs, axis=1, kind="stable")[:, :width]
    cv = np.take_along_axis(cs, ci, 1)
    vs = np.where(place >= 0, np.take_along_axis(Sl, np.maximum(place, 0), 1),
                  np.where(place == -1, -np.inf, np.inf))
    vi = np.argsort(vs, axis=1, kind="stable")
    vv = np.take_along_axis(vs, vi, 1)
    with np.errstate(invalid="ignore"):
        pays = cv > vv * hysteresis if bar is None else cv * tilt - vv > bar
    ok = (cv > 0) & (vv < np.inf) & ((vv == -np.inf) | pays)
    take = np.minimum(np.cumprod(ok, axis=1).sum(axis=1), budget)
    # The background loader's batch has a size (its staging). The pairs that gain the most go first, whichever
    # layer they are in: an empty slot before any other, and a layer's pairs in their own order (their gain
    # only falls), so a pair still swaps only while every pair before it did.
    pairs = [(i, t) for i in range(len(Ls)) for t in range(int(take[i]))]
    if cap and len(pairs) > cap:
        pairs.sort(key=lambda p: -(cv[p] - vv[p]))
    left = cap
    for i, t in pairs:
        L = Ls[i]
        if cap and is_gguf(L):
            if not left:
                continue
            left -= 1
        j, e = int(vi[i, t]), int(ci[i, t])
        old = int(place[i, j])
        se, so = float(cv[i, t]), (float(vv[i, t]) if old >= 0 else 0.0)
        if j < L.k:
            swaps.append((L, 0, j, old, e))
        else:
            swaps.append((L, 1, j - L.k, old, e))
        moved += (se - so) / 2.0 if early else (se - so) / 2.0 + se
    return swaps, moved


def preview_steps(period, votes, world):
    """All TP ranks must select from the same completed snapshot or all skip it."""
    return period - 1 if period > 1 and votes == world else 0


def preview_scores(scores, counts, elapsed, half_life):
    """Estimate current scores without committing a partial window twice."""
    return scores * (0.5 ** (elapsed / half_life)) + counts


def regrow_counts(current, rounds, start):
    """Do not subtract a previous window after the normal round zeroed cnt."""
    if start is None or start[0] != rounds:
        return current
    return current - start[1]


def regrow_order(counts, resident, places, previous, held=(), bounds=None):
    """Highest current demand last for _dyn_fill's pop, then old slots as fallback."""
    if places <= 0:
        return previous
    # A round may have promoted a previous expert into a surviving slot.
    # Keep the last occurrence since refill pops from the end.
    occupied = set(held)
    previous = list(dict.fromkeys(e for e in reversed(previous) if e not in occupied))[::-1]
    if not np.any(counts[resident:] > 0):
        return previous
    if bounds is not None and len(bounds) == len(counts) + 1:
        # Resolve equal decode counts only. A prefill-only expert cannot
        # displace an observed decode route.
        order = np.lexsort((-np.diff(bounds)[resident:], -counts[resident:])) + resident
    else:
        order = np.argsort(-counts[resident:], kind="stable") + resident
    best = []
    for e in order:
        if counts[e] <= 0 or len(best) == places:
            break
        if e not in occupied:
            best.append(int(e))
    chosen = set(best)
    return [e for e in previous if e not in chosen] + best[::-1]


def cached_regrowth(order, places, cached):
    """Refill from RAM only. Unfilled slots remain available for dynamic swaps."""
    ready = []
    skipped = 0
    for e in reversed(order):
        if len(ready) >= places:
            break
        if cached(e):
            ready.append(e)
        else:
            skipped += 1
    return ready[::-1], skipped


def lend_min_bytes(minimum, spare, reduce_min):
    """Agree before decode_lend can skip the collective in _release_free."""
    shared = reduce_min([max(0, spare)])[0]
    return max(1, minimum - shared)
