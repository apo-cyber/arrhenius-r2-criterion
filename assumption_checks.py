#!/usr/bin/env python
"""Checks of the assumptions behind the main results (Tables S2–S5; coverage of the lower bound in Section 2.2).

A. Table 4 with 40,000 replicates: lack-of-fit F and chi-square, and the share of replicates with k_hat <= 0
B. Replicates with k_hat <= 0: how many, and the pass rates when they are excluded / counted as failures   (Table S2)
C. Size of the pooled-variance F test when sigma differs between temperatures
D. Error models and reaction orders: pass rate, F test, extrapolation error, coverage of the lower bound     (Table S4)
E. Table 2 under other error models and reaction orders                                          (Table S5)
F. Pooled F against a Welch-Satterthwaite t test of the same curvature contrast (n_T = 3)                    (Table S3)
G. Faster degradation, and the coverage of the lower bound at each noise level                               (coverage in Section 2.2; the rest is not in the paper)
H. Estimate-based test on the rate scale (Table 3) and on the log scale                                      (Section 2.3)
I. Numbers quoted in the text: other thresholds, size of F at 134 kJ/mol, 12-month power
J. Arrhenius relations: pass rate by Ea when the rates are matched at 25-60 °C                                   (Section 4.2)

    python assumption_checks.py > output/assumption_checks.txt        # about 20 s
"""
import numpy as np
from scipy import stats

R, TREF = 8.314, 313.15
K25 = -np.log(0.95) / 30
N = 40000
T3 = np.array([40., 50., 60.])
TS = {3: T3, 4: np.array([40., 50., 60., 70.]), 5: np.array([40., 50., 60., 70., 80.])}
TIMES = {3: [0., 3., 6.], 4: [0., 2., 4., 6.], 6: [0., 1., 2., 3., 4., 6.]}
FORMS = [("Arrhenius", 0.), ("concave", 4.), ("convex", -4.)]


def inv(tc): return 1 / (np.asarray(tc, float) + 273.15)

def lnk_tn(tc, ea, n):
    T = np.asarray(tc, float) + 273.15
    return np.log(K25) + ea * 1e3 / R * (1 / 298.15 - 1 / T) + n * np.log(T / 298.15)

def lnk_break(tc, lo, hi, tb):
    x, xb = inv(tc), inv(tb)
    at = np.log(K25) + lo * 1e3 / R * (1 / 298.15 - xb)
    return np.where(np.asarray(tc) <= tb, np.log(K25) + lo * 1e3 / R * (1 / 298.15 - x), at + hi * 1e3 / R * (xb - x))

def control(tc, lnk):
    """Arrhenius relation with the same apparent Ea (matched at the centre of the range, as in r2_break.py)"""
    p = np.polyfit(inv(tc), lnk, 1); xm = inv(np.mean(tc))
    return np.polyval(p, xm) + p[0] * (inv(tc) - xm), -p[0] * R / 1e3

def content(kt, order):
    if order == 0: return np.clip(1 - kt, 0, None)
    return np.exp(-kt) if order == 1 else 1 / (1 + kt)

def noisy_log(C, sig, err, rng, n):
    """sig: SD at each temperature (nT,). Returns observed ln(C/C0); NaN where a linear-scale value is <= 0"""
    s = np.broadcast_to(np.asarray(sig, float), (C.shape[0],))[None, :, None]; sh = (n,) + C.shape
    if err == "log": return np.log(C)[None] + s * rng.standard_normal(sh)
    if err == "t5": return np.log(C)[None] + s * rng.standard_t(5, sh) / np.sqrt(5 / 3)
    if err == "shared0":                                   # initial assay shared by all temperatures
        e = s * rng.standard_normal(sh); e[:, :, 0] = e[:, :1, 0]; return np.log(C)[None] + e
    if err == "run":                                       # error shared by each test day (half the variance) + individual error
        e = (rng.standard_normal((n, 1, C.shape[1])) + rng.standard_normal(sh)) / np.sqrt(2); return np.log(C)[None] + s * e
    if err == "linear":
        y = C[None] + s * rng.standard_normal(sh)
        return np.log(np.where(y > 0, y, np.nan))
    raise ValueError(err)

def analyse(tc, t, y, f=1.):
    """t: (nT, npts). Also returns the share of replicates kept"""
    n, nT, m = y.shape; finite = np.isfinite(y).all((1, 2))
    tm = t - t.mean(1, keepdims=True); sxx = (tm ** 2).sum(1)
    y = np.where(finite[:, None, None], y, 0.)
    b = (y * tm).sum(-1) / sxx
    s2 = ((y - y.mean(-1, keepdims=True) - b[..., None] * tm) ** 2).sum(-1) / (m - 2)
    ok = finite & (b < 0).all(1); kh, s2 = -b[ok], s2[ok]; lk = np.log(kh)
    x = inv(tc); xc = x - x.mean(); S = (xc ** 2).sum()
    sl = lk @ xc / S; mu = lk.mean(1); fit = mu[:, None] + sl[:, None] * xc
    r2 = 1 - ((lk - fit) ** 2).sum(1) / ((lk - mu[:, None]) ** 2).sum(1)
    def wrss(v):
        w = 1 / v; xw = (w * x).sum(1) / w.sum(1); yw = (w * lk).sum(1) / w.sum(1)
        dx = x - xw[:, None]; dy = lk - yw[:, None]; bw = (w * dx * dy).sum(1) / (w * dx ** 2).sum(1)
        return (w * (dy - bw[:, None] * dx) ** 2).sum(1)
    df1, df2 = nT - 2, nT * (m - 2); vp = s2.mean(1, keepdims=True) / (kh ** 2 * sxx); vi = s2 / (kh ** 2 * sxx)
    pF = stats.f.sf(wrss(vp) / df1, df1, df2); pC = stats.chi2.sf(wrss(vi), df1)
    c = 1 / nT + (1 / 298.15 - x.mean()) * xc / S
    l25 = lk @ c; se = np.sqrt((vp * c ** 2).sum(1))
    X = np.exp(np.log(K25 * f) - l25); L = X * np.exp(-stats.t.ppf(.95, df2) * se)
    return dict(ok=ok.mean(), r2=r2, F=np.mean(pF < .05), C=np.mean(pC < .05), X=np.median(X),
                p=np.mean(r2 > .95), pall=np.mean(r2 > .95) * ok.mean(), cov=np.mean(L <= 1), L=np.median(L / X), se=np.median(se))

def run(tc, lnk, sig, rng, m=4, err="log", order=1, cap=None, n=N, sdk=0.):
    k = np.exp(lnk); t = np.tile(TIMES[m], (len(tc), 1))
    if cap:                                                # stop sampling at cap degradation (same number of equally spaced times)
        tcap = {0: cap, 1: -np.log(1 - cap), 2: 1 / (1 - cap) - 1}[order] / k
        t = t * np.minimum(1, tcap / 6)[:, None]
    if sdk == 0: return analyse(tc, t, noisy_log(content(k[:, None] * t, order), sig, err, rng, n))
    ke = k * np.exp(rng.normal(0, sdk, (n, len(tc)))); assert err == "log"
    return analyse(tc, t, np.log(content(ke[..., None] * t, order)) + sig * rng.standard_normal((n,) + t.shape))

CASES = [("Arrhenius 80", lnk_tn(T3, 80, 0)), ("break 50C 80>120", lnk_break(T3, 80, 120, 50)), ("break 50C 80>160", lnk_break(T3, 80, 160, 50)),
         ("break 35C 80>120", lnk_break(T3, 80, 120, 35)), ("break 35C 80>160", lnk_break(T3, 80, 160, 35)), ("break 35C 80>40", lnk_break(T3, 80, 40, 35))]


def welch(lnk, sg, rng, m, n=200000):
    """n_T=3: the lack-of-fit statistic is the squared curvature contrast d'ln k_hat over its variance.
    Pooled variance -> F(1, 3(m-2)); separate variances -> t with Satterthwaite degrees of freedom."""
    x = inv(T3); d = np.array([x[1] - x[2], x[2] - x[0], x[0] - x[1]])
    t = np.array(TIMES[m]); c = t - t.mean(); S = c @ c
    y = -np.exp(lnk)[:, None] * t + np.asarray(sg)[:, None] * rng.standard_normal((n, 3, m)); b = y @ c / S
    s2 = ((y - y.mean(2, keepdims=True) - b[..., None] * c) ** 2).sum(2) / (m - 2); ok = (b < 0).all(1); kh, s2 = -b[ok], s2[ok]
    z2 = (np.log(kh) @ d) ** 2; w = d ** 2 / (kh ** 2 * S); vi = s2 * w; V = vi.sum(1)
    nu = V ** 2 / ((vi ** 2).sum(1) / (m - 2))
    return (np.mean(z2 / (s2.mean(1) * w.sum(1)) > stats.f.ppf(.95, 1, 3 * (m - 2))), np.mean(2 * stats.t.sf(np.sqrt(z2 / V), nu) < .05))


def coverage(tc, lnk, s, rng, f):
    """Coverage of the lower bound when the true rate at 25 °C is K25 * f"""
    t = np.array(TIMES[4]); c = t - t.mean(); S = c @ c; y = -np.exp(lnk)[:, None] * t + s * rng.standard_normal((N, 3, 4)); b = y @ c / S
    s2 = ((y - y.mean(2, keepdims=True) - b[..., None] * c) ** 2).sum(2) / 2; ok = (b < 0).all(1); k, s2 = -b[ok], s2[ok]
    x = inv(tc); xc = x - x.mean(); w = 1 / 3 + (1 / 298.15 - x.mean()) * xc / (xc @ xc)
    return np.mean(np.log(k) @ w + stats.t.ppf(.95, 6) * np.sqrt(s2.mean(1) / S * (w ** 2 / k ** 2).sum(1)) >= np.log(K25 * f))


def extra():
    rng = np.random.default_rng(1229)
    print("\nG. True t90 at 25 °C varied (all rates multiplied by 61.6/t90). n_T=3, 4 time points")
    print(f" {'t90':>5}{'sig':>6}{'loss40':>8} | {'Arrh R2':>8}{'cover':>7} | {'brk50>160 R2':>13}{'ctrl':>7}{'F':>7}{'ctrl F':>7}{'X':>6} | {'brk35>160 R2':>13}{'F':>7}{'ctrl F':>7}{'cover':>7}")
    t0 = -np.log(.9) / K25
    for t90 in (t0, 36., 24., 12.):
        f = np.log(t0 / t90)
        for s in (.01, .02, .05):
            A, B, C = (CASES[i][1] + f for i in (0, 2, 4))
            a, b, bc = run(T3, A, s, rng), run(T3, B, s, rng), run(T3, control(T3, B)[0], s, rng)
            c, cc = run(T3, C, s, rng), run(T3, control(T3, C)[0], s, rng)
            print(f" {t90:>5.1f}{s:>6}{1-np.exp(-6*np.exp(A[0])):>8.1%} | {a['p']:>8.1%}{coverage(T3, A, s, rng, np.exp(f)):>7.1%} | {b['p']:>13.1%}{bc['p']:>7.1%}{b['F']:>7.1%}{bc['F']:>7.1%}"
                  f"{b['X']*np.exp(f):>6.2f} | {c['p']:>13.1%}{c['F']:>7.1%}{cc['F']:>7.1%}{coverage(T3, C, s, rng, np.exp(f)):>7.1%}")
    XS = (1, 1.25, 1.4, 2, 3); n = 200000
    print("\nH. Estimate-based test, 36 months. Rate scale: as in Table 3. Log scale: ln k25 - ln k_pred + ln X. Columns X = 1, 1.25, 1.4, 2, 3")
    t = np.array(TIMES[4]); c = t - t.mean(); S = c @ c; tr = np.array([0, 3, 6, 9, 12, 18, 24, 36.]); cr = tr - tr.mean(); Sr = cr @ cr
    x = inv(T3); xc = x - x.mean(); w = 1 / 3 + (1 / 298.15 - x.mean()) * xc / (xc @ xc)
    for B, s, r in ((3, .01, 1), (1, .02, 1), (3, .02, 1), (3, .02, 2), (3, .02, 3), (3, .05, 1)):
        sg = s / np.sqrt(r)
        y = -np.exp(CASES[0][1])[:, None] * t + sg * rng.standard_normal((n, B, 3, 4)); b = y @ c / S
        s2 = ((y - y.mean(-1, keepdims=True) - b[..., None] * c) ** 2).sum(-1) / 2; k = -b.mean(1); v = s2.mean(1) / S / B
        ok = (k > 0).all(1); k, v = k[ok], v[ok]; lp = np.log(k) @ w; vp = (v / k ** 2 * w ** 2).sum(1); kp = np.exp(lp)
        y = -K25 * tr + sg * rng.standard_normal((len(k), B, 8)); b = y @ cr / Sr; kr = -b.mean(1); pos = kr > 0
        vr = (((y - y.mean(-1, keepdims=True) - b[..., None] * cr) ** 2).sum(-1) / 6).mean(1) / Sr / B; q = stats.t.ppf(.975, 6 * B)
        rate = [np.mean(np.abs(kr - kp / X) > q * np.sqrt(vr + vp * (kp / X) ** 2)) for X in XS]
        lg = [np.mean(pos & (np.abs(np.log(np.where(pos, kr, 1)) - lp + np.log(X)) > q * np.sqrt(vr / kr ** 2 + vp))) for X in XS]
        print(f" B={B} sigma={s} r={r}: SE of ln k_pred {np.median(np.sqrt(vp)):.2f} | rate" + "".join(f"{p:>7.1%}" for p in rate) + " | log" + "".join(f"{p:>7.1%}" for p in lg))
    print("\nI. Numbers quoted in the text. Pass rate of relation / control at three thresholds (n_T=3, 4 time points, sigma=0.02)")
    for nm, n_ in FORMS:
        l = lnk_tn(T3, 80, n_); a, b = run(T3, l, .02, rng), run(T3, control(T3, l)[0], .02, rng)
        print(f" {nm:<10}" + "  ".join(f"R2>{h}: {np.mean(a['r2'] > h):.1%} / {np.mean(b['r2'] > h):.1%}" for h in (.90, .95, .99)))
    l = control(TS[4], lnk_break(TS[4], 80, 160, 50))[0]
    print(f" size of F, n_T=4, sigma=0.05, apparent Ea 134 (control of the 80>160 break at 50 °C), 200,000: {run(TS[4], l, .05, rng, n=n)['F']:.1%}")
    tr = np.array([0, 3, 6, 9, 12.]); cr = tr - tr.mean(); Sr = cr @ cr
    for B, r in ((1, 1), (3, 1), (3, 2), (3, 3)):
        y = -K25 * tr + .02 / np.sqrt(r) * rng.standard_normal((n, B, 5)); b = y @ cr / Sr
        vr = (((y - y.mean(-1, keepdims=True) - b[..., None] * cr) ** 2).sum(-1) / 3).mean(1) / Sr / B
        print(f" fixed claim, 12 months, sigma=0.02, B={B}, r={r}, X=2: {np.mean(np.abs(-b.mean(1) - K25 / 2) > stats.t.ppf(.975, 3 * B) * np.sqrt(vr)):.1%}")


def causes():
    rng = np.random.default_rng(20261231); t0 = -np.log(.9) / K25
    print("\nJ. Arrhenius relations, pass rate of R²>0.95 (n_T=3, 4 time points, σ=0.02) when all have the rate of the Ea=80 product at one temperature")
    for a in (25., 40., 50., 60.):
        print(f"   matched at {a:.0f} °C: " + "  ".join(f"Ea {e}: {run(T3, lnk_tn(T3, e, 0) - lnk_tn(a, e, 0) + lnk_tn(a, 80, 0), .02, rng)['p']:.1%}" for e in (67, 80, 105)))


def main():
    rng = np.random.default_rng(20261229)
    print(f"NREP={N} (Monte Carlo SE of a rate <= 0.25 points)\n\nA. Table 4: n_T=3, 4 time points")
    for s in (.01, .02, .05):
        print(f" sigma={s}\n {'':<18}{'Ea_app':>7}{'X':>6}{'R2':>7}{'F':>7}{'chi2':>7}{'k<=0':>7} | control {'R2':>7}{'F':>7}{'chi2':>7}{'k<=0':>7}")
        for nm, l in CASES:
            c, ea = control(T3, l); a = run(T3, l, s, rng); b = run(T3, c, s, rng)
            print(f" {nm:<18}{ea:>7.1f}{a['X']:>6.2f}{a['p']:>7.1%}{a['F']:>7.1%}{a['C']:>7.1%}{1-a['ok']:>7.1%} |         {b['p']:>7.1%}{b['F']:>7.1%}{b['C']:>7.1%}{1-b['ok']:>7.1%}")
    a = run(T3, CASES[0][1], .02, np.random.default_rng(5))
    print(f"\n All-observation lower bound, Arrhenius 80, sigma=0.02: median SE of ln t90 {a['se']:.2f}, median bound/estimate {a['L']:.2f}, coverage {a['cov']:.1%}")
    print("\nB. k<=0: share and pass rates. cond = excluded (as in the paper), all = counted as failures; right-hand block = Arrhenius control of the same apparent Ea")
    print(f" {'nT':>2}{'pts':>4}{'sig':>6} {'form':<10}{'k<=0':>7}{'cond':>7}{'all':>7} | {'k<=0':>7}{'cond':>7}{'all':>7} | {'d_cond':>7}{'d_all':>7}")
    big = [0, 0]
    for nT in (3, 4, 5):
        for m in (3, 4, 6):
            for s in (.01, .02, .05):
                for nm, n_ in FORMS:
                    l = lnk_tn(TS[nT], 80, n_); c, _ = control(TS[nT], l); a = run(TS[nT], l, s, rng, m); b = run(TS[nT], c, s, rng, m)
                    d = a['p'] - b['p'], a['pall'] - b['pall']; big = [max(big[0], abs(d[0])), max(big[1], abs(d[1]))]
                    print(f" {nT:>2}{m:>4}{s:>6} {nm:<10}{1-a['ok']:>7.1%}{a['p']:>7.1%}{a['pall']:>7.1%} | {1-b['ok']:>7.1%}{b['p']:>7.1%}{b['pall']:>7.1%} | {d[0]:>+7.1%}{d[1]:>+7.1%}")
    print(f" largest difference from the control: cond {big[0]:.1%}, all {big[1]:.1%}")
    print("\nC. sigma ratio at 40:50:60 °C (root mean square 0.02). size = Arrhenius, Ea = 80")
    print(f" {'ratio':<12}{'size F':>8}{'size chi2':>10}{'break50>160 F':>15}{'break35>160 F':>15}{'its ctrl F':>12}{'R2 pass':>9}")
    for r in ((1, 1, 1), (1, 1.5, 2), (2, 1.5, 1), (1, 2, 3), (3, 2, 1), (1, 3, 1), (1, 1, 3), (3, 1, 1), (1, 2, 5), (5, 2, 1)):
        q = np.array(r, float); q *= .02 / np.sqrt((q ** 2).mean()); a = run(T3, CASES[0][1], q, rng)
        print(f" {':'.join(map(str, r)):<12}{a['F']:>8.1%}{a['C']:>10.1%}{run(T3, CASES[2][1], q, rng)['F']:>15.1%}{run(T3, CASES[4][1], q, rng)['F']:>15.1%}{run(T3, control(T3, CASES[4][1])[0], q, rng)['F']:>12.1%}{a['p']:>9.1%}")
    print(" size of F for other Ea and numbers of time points")
    for m in (4, 6):
        for ea in (80, 120, 160):
            print(f"  pts={m} Ea={ea}: " + "  ".join(f"{':'.join(map(str, r))} {run(T3, lnk_tn(T3, ea, 0), np.array(r) * .02 / np.sqrt(np.mean(np.square(r))), rng, m)['F']:.1%}" for r in ((1, 1, 1), (1, 2, 3), (3, 2, 1), (1, 1, 3), (3, 1, 1), (1, 3, 1))))
    print("\nD. Error models and reaction orders. n_T=3, 4 time points, sigma=0.02. cap = sampling stops at 30 % degradation")
    sc = [("base", {}), ("base,cap", dict(cap=.3)), ("t5", dict(err="t5")), ("shared t0", dict(err="shared0")), ("run effect", dict(err="run")),
          ("sd(lnk)=.05", dict(sdk=.05)), ("sd(lnk)=.10", dict(sdk=.10)), ("linear", dict(err="linear")), ("linear,cap", dict(err="linear", cap=.3)),
          ("zero,cap", dict(order=0, cap=.3)), ("second", dict(order=2)), ("second,cap", dict(order=2, cap=.3)),
          ("zero,lin,cap", dict(order=0, err="linear", cap=.3)), ("second,lin,cap", dict(order=2, err="linear", cap=.3))]
    ds = [("Arrhenius", CASES[0][1]), ("concave", lnk_tn(T3, 80, 4)), ("convex", lnk_tn(T3, 80, -4)), CASES[1], CASES[2], CASES[3], CASES[4]]
    for nm, kw in sc:
        print(f" [{nm}]  {'':<8}{'excl':>7}{'R2':>7}{'F':>7}{'X':>6}{'L/X':>6}{'cover':>7} | ctrl {'R2':>7}{'F':>7}")
        for cn, l in ds:
            a = run(T3, l, .02, rng, **kw); b = run(T3, control(T3, l)[0], .02, rng, **kw)
            print(f"   {cn:<17}{1-a['ok']:>7.1%}{a['p']:>7.1%}{a['F']:>7.1%}{a['X']:>6.2f}{a['L']:>6.2f}{a['cov']:>7.1%} |      {b['p']:>7.1%}{b['F']:>7.1%}")
    print("\nE. Table 2 (0-36 months, batches as replicates, sigma=0.02); claim = X times the true t90 of each reaction order")
    t = np.array([0, 3, 6, 9, 12, 18, 24, 36.]); tm = t - t.mean(); S = (tm ** 2).sum()
    print(f" {'':<16}{'B':>2}" + "".join(f"{'X=' + str(X):>8}" for X in (1, 1.25, 1.4, 2, 3)))
    for nm, o, err in (("base", 1, "log"), ("t5", 1, "t5"), ("linear", 1, "linear"), ("zero", 0, "log"), ("second", 2, "log"), ("zero,lin", 0, "linear"), ("second,lin", 2, "linear")):
        t90 = -np.log(.9) / K25; kk = {0: .1, 1: -np.log(.9), 2: 1 / .9 - 1}[o] / t90
        for B in (1, 3):
            y = noisy_log(np.tile(content(kk * t, o), (B, 1)), .02, err, rng, N); b = (y * tm).sum(-1) / S
            s2 = ((y - y.mean(-1, keepdims=True) - b[..., None] * tm) ** 2).sum(-1) / 6
            se = np.sqrt(s2.mean(1) / S / B); q = stats.t.ppf(.975, 6 * B)
            print(f" {nm:<16}{B:>2}" + "".join(f"{np.mean(np.abs(-b.mean(1) - K25 / X) > q * se):>8.1%}" for X in (1, 1.25, 1.4, 2, 3)))
    print("\nF. Pooled F and Welch-Satterthwaite t, n_T=3, 200,000 replicates")
    print(f" {'pts':>4} {'ratio':<8}{'Ea':>4} | {'F size':>7}{'Welch':>7} | {'F brk50>160':>12}{'Welch':>7} | {'F brk35>160':>12}{'Welch':>7}")
    rng = np.random.default_rng(8)
    for m in (4, 6):
        for q in ((1, 1, 1), (1, 2, 3), (3, 2, 1), (3, 1, 1), (1, 3, 1)):
            sg = np.array(q) * .02 / np.sqrt(np.mean(np.square(q)))
            for ea in (80, 160):
                a = welch(lnk_tn(T3, ea, 0), sg, rng, m); s = f" {m:>4} {':'.join(map(str, q)):<8}{ea:>4} | {a[0]:>7.1%}{a[1]:>7.1%}"
                if ea == 80:
                    b, c = welch(CASES[2][1], sg, rng, m), welch(CASES[4][1], sg, rng, m)
                    s += f" | {b[0]:>12.1%}{b[1]:>7.1%} | {c[0]:>12.1%}{c[1]:>7.1%}"
                print(s)
    extra()
    causes()

if __name__ == "__main__": main()
