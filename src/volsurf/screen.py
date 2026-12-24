"""Remove quotes that cannot be right, before fitting. Stage 1 output is not changed."""
import numpy as np
import pandas as pd


def stale_quotes(bid, ask, strike, is_call):
    """Flag quotes that offer free money against other strikes of the same type and expiry.

    A put must cost no more than a put with a higher strike (a call: lower strike), so a
    bid above such an ask is impossible in a live market. The quote involved in the most
    such pairs is removed first, and the count is redone, until no pair is left.
    """
    order = np.argsort(strike if not is_call else -strike)  # prices should rise along this order
    b, a = np.asarray(bid)[order], np.asarray(ask)[order]
    bad = np.triu(b[:, None] > a[None, :] + 1e-9, 1)  # i cheaper by rule, yet bid(i) > ask(j)
    drop = np.zeros(len(b), bool)
    while bad.any():
        n = bad.sum(0) + bad.sum(1)
        i = n.argmax()
        drop[i] = True
        bad[i, :] = bad[:, i] = False
    out = np.zeros(len(b), bool)
    out[order] = drop
    return out


def screen(v, min_price, min_points=8):
    """Return (kept vols, counts).

    Drops prices under `min_price`: far strikes all trade near the smallest possible
    price, whatever the strike, so they say little about vol. Where there is a bid and
    ask, also drops stale quotes.
    """
    low = v.mid < min_price
    stale = pd.Series(False, index=v.index)
    if "bid" in v:
        for (_, _, c), q in v[~low].groupby(["root", "expiry", "is_call"]):
            stale[q.index] = stale_quotes(q.bid.to_numpy(), q.ask.to_numpy(), q.strike.to_numpy(float), c)
    kept = v[~low & ~stale]
    few = kept.groupby(["root", "expiry"]).k.transform("size") < min_points
    return kept[~few].reset_index(drop=True), {
        f"price under {min_price:g}": int(low.sum()), "stale (bid above the ask of a more valuable option)": int(stale.sum()),
        "too few points left": int(few.sum())}
