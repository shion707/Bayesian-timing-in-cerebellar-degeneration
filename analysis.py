"""Behavioural statistics and Figs 1d-e, 2c-d. Run: python analysis.py"""
import os, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats, optimize

warnings.filterwarnings('ignore', category=RuntimeWarning)   # empty cells in incomplete sessions
HERE = os.path.dirname(os.path.abspath(__file__))
SH, LO = np.arange(650, 1101, 50), np.arange(1050, 1501, 50)
COL = {'MC': ('#2f5fae', '#86b8e8'), 'CD': ('#b02a40', '#efa5b4')}
NAME = {'MC': 'Matched Control', 'CD': 'Cerebellar Degeneration'}


def measures(g):
    """Per-participant cell means/SDs, slope, variability, RMSE, RMS bias and serial dependence for group g."""
    t = pd.read_csv(f'{HERE}/trials.csv')
    ids = sorted(i for i in t.participant.unique() if i.startswith(g))      # group is the ID prefix (CD or MC)
    T, Y = (t.pivot(index='trial', columns='participant', values=v).reindex(index=range(1, 801), columns=ids).values
            for v in ('target_ms', 'produced_ms'))
    Y0 = Y.copy()
    Y[(Y < 300) | (Y > 2500)] = np.nan                       # implausible responses
    m, sd = np.nanmean(Y, 0), np.nanstd(Y, 0, ddof=1)
    Y[np.abs(Y - m) > 2.5 * sd] = np.nan                     # 2.5-SD trim within each participant
    n = Y.shape[1]; blk = np.arange(800) // 400
    mean, sd = np.full((2, 10, n), np.nan), np.full((2, 10, n), np.nan)
    half = np.full((2, 2, 10, n), np.nan)                     # bias from odd / even trials of each cell
    dev = np.full_like(Y, np.nan)                             # deviation from the cell mean
    for s in range(n):
        for b, tars in enumerate((SH, LO)):
            for i, tar in enumerate(tars):
                f = np.flatnonzero((T[:, s] == tar) & (blk == b))
                m = Y[f, s]
                mean[b, i, s], sd[b, i, s] = np.nanmean(m), np.nanstd(m, ddof=1)
                dev[f, s] = m - np.nanmean(m)
                v = m[~np.isnan(m)] - tar
                half[:, b, i, s] = v[0::2].mean(), v[1::2].mean()
    dt = np.vstack([np.full(n, np.nan), T[:-1] - T[1:]])     # previous minus current sample
    r2 = (slice(1, 400), slice(401, 800))
    pooled = []                                               # trials of all participants, each realigned to the prior mean
    for b, (r, c0) in enumerate(((slice(0, 400), 875), (slice(400, 800), 1275))):
        y = Y[r] - np.nanmean(mean[b], 0) + c0; k = ~np.isnan(y)
        pooled.append((T[r][k], y[k]))
    return dict(
        ids=np.array(ids), mean=mean, pooled=pooled, excluded=((~np.isnan(Y0) & np.isnan(Y)).sum(), (~np.isnan(Y0)).sum()),
        slope=np.array([[np.polyfit(x, mean[b, :, s], 1)[0] for s in range(n)] for b, x in enumerate((SH, LO))]),
        var=np.nanmean(sd, 1),
        rmse=np.array([np.sqrt(np.nanmean((Y[r] - T[r]) ** 2, 0)) for r in (slice(0, 400), slice(400, 800))]),
        # RMS of the offset-removed bias across durations, as the product of odd- and even-trial estimates
        rbias=np.sqrt(np.clip(np.prod(half - half.mean(2, keepdims=True), 0).mean(1), 0, None)),
        sdi=np.array([[np.nanmean(dev[r, s][dt[r, s] > 0]) - np.nanmean(dev[r, s][dt[r, s] < 0]) for s in range(n)] for r in r2]),
        curve=[sdcurve(dev[r], dt[r]) for r in r2])


def sdcurve(dev, dt):
    """Binned deviation vs delta sample duration (Fig 2c), plus the trial data for the DoG fit."""
    x = np.round(dt / 50)                                     # delta sample duration in 50-ms steps, -9 to 9
    m, se, cnt = np.zeros(19), np.zeros(19), np.zeros(19)
    for i in range(19):
        v = dev[x == i - 9]
        m[i], se[i], cnt[i] = np.nanmean(v), np.nanstd(v, ddof=1) / np.sqrt(np.sum(~np.isnan(v))), np.sum(~np.isnan(v))
    m[9] = se[9] = 0
    k = ~np.isnan(dev) & ~np.isnan(x)
    return m, se, cnt, (dev[k], x[k])


def dogfit(curves):
    """Derivative-of-Gaussian fits with one width (in 50-ms bins) shared by all curves and one height per curve."""
    dog = lambda w, x: x / w ** 2 * np.exp(-x ** 2 / (2 * w ** 2))
    amp = lambda w: [dog(w, x) @ d / (dog(w, x) @ dog(w, x)) for d, x in curves]
    sse = lambda w: sum(np.sum((d - a * dog(w, x)) ** 2) for (d, x), a in zip(curves, amp(w)))
    w = min(np.arange(2, 30, .1), key=sse)
    return w, [a * dog(w, np.arange(-9, 10)) for a in amp(w)]


def anova(mc, cd):
    """2 (group) x 2 (prior) mixed ANOVA; mc, cd are 2 x n arrays (short, long). Returns (F, p) for group, prior, interaction."""
    m, d = [x.mean(0) for x in (mc, cd)], [x[1] - x[0] for x in (mc, cd)]
    n = np.array([len(x) for x in m]); df = n.sum() - 2
    ssw = lambda v: sum(((x - x.mean()) ** 2).sum() for x in v)
    ssb = lambda v: sum(k * (x.mean() - np.concatenate(v).mean()) ** 2 for k, x in zip(n, v))
    F = [ssb(m) / ssw(m) * df,
         2 / (1 / n).sum() * np.mean([x.mean() for x in d]) ** 2 / (ssw(d) / 2) * df,
         ssb(d) / ssw(d) * df]
    return [(f, stats.f.sf(f, 1, df)) for f in F], df


def group_cell_means():
    """Group mean of per-participant cell means: {'CD': (short10, long10), 'MC': (short10, long10)}."""
    return {g: tuple(np.nanmean(measures(g)['mean'], 2)) for g in ('CD', 'MC')}


GZ, GW = np.polynomial.hermite_e.hermegauss(31); GW = GW / GW.sum()   # quadrature over standard-normal measurement noise


def bls(tm, prior, wm):
    """BLS estimate (Eqs. 1-4): posterior mean for measurements tm, uniform prior over the prior range, measurement SD = wm * duration."""
    T = np.linspace(prior.min(), prior.max(), 400)
    L = np.exp(-(tm[..., None] - T) ** 2 / (2 * (wm * T) ** 2)) / T
    return L @ T / L.sum(-1)


def bls_fit(ts, tp, prior):
    """Maximum-likelihood fit of wm and wp (Eqs. 1-5): tm ~ N(ts, wm*ts), te = BLS(tm), tp ~ N(te, wp*te).
    The mean prediction is centred on the prior mean, as the data are. Returns wm, wp and the mean prediction as a function of ts."""
    u = np.unique(ts); i = np.searchsorted(u, ts)
    def model(wm, s):
        te = bls(s[:, None] * (1 + wm * GZ), prior, wm)                     # BLS estimate at each quadrature measurement
        return te, prior.mean() - (bls(u[:, None] * (1 + wm * GZ), prior, wm) @ GW).mean()
    def nll(q):
        wm, wp = np.exp(q); te, off = model(wm, u); te = te[i]
        f = GW @ (np.exp(-(tp[:, None] - te - off) ** 2 / (2 * (wp * te) ** 2)) / (wp * te)).T
        return -np.log(f / np.sqrt(2 * np.pi) + 1e-300).sum()
    wm, wp = np.exp(optimize.minimize(nll, np.log([.1, .1]), method='Nelder-Mead').x)
    def mean_pred(s):
        te, off = model(wm, np.asarray(s, float)); return te @ GW + off
    return wm, wp, mean_pred


fF = lambda f: f'{f:.1f}' if f >= 1 else f'{f:.2f}'
fe = lambda e: f'{e:.2f}' if e >= .01 else f'{e:.3f}'                    # partial eta squared, F / (F + df_error)
fp = lambda p: 'p < .001' if float(f'{p:.1g}') < .001 else f'p = {p:.1g}' if p < .01 else f'p = {p:#.2g}'


def sd_keep(M, k=2.5):
    """Participants kept for serial dependence: within k SD of their group mean in both priors."""
    return {g: np.all(np.abs(M[g]['sdi'] - M[g]['sdi'].mean(1, keepdims=True)) <= k * M[g]['sdi'].std(1, ddof=1, keepdims=True), 0) for g in M}


def report(M):
    for g in ('CD', 'MC'):
        n, tot = M[g]['excluded']
        print(f'Outliers removed, {g}: {n} of {tot} trials ({100 * n / tot:.1f}%)')
    keep = sd_keep(M); out = ', '.join(i for g in M for i in M[g]['ids'][~keep[g]])
    for key, lab in (('slope', 'Slope'), ('var', 'Variability'), ('rmse', 'RMSE'), ('rbias', 'RMS bias'), ('sdi', f'Serial dependence ({out} excluded, > 2.5 SD)')):
        r, df = anova(*(M[g][key][:, keep[g]] if key == 'sdi' else M[g][key] for g in ('MC', 'CD')))
        print(f'{lab}: ' + '; '.join(f"{e} F(1,{df}) = {fF(f)}, {fp(p)}, partial eta^2 = {fe(f / (f + df))}" for e, (f, p) in zip(('group', 'prior', 'group x prior'), r)))


def paired(ax, M, key, ylab):
    """Individual lines (short -> long) and group means with 95% CI."""
    for k, g in enumerate(('MC', 'CD')):
        v = M[g][key][:, sd_keep(M)[g]] if key == 'sdi' else M[g][key]
        ax.plot([2 * k + 1, 2 * k + 2], v, '-', color=COL[g][1], alpha=.35, lw=.8)
        for j in (0, 1):
            ax.errorbar(2 * k + 1 + j, v[j].mean(), 1.96 * v[j].std(ddof=1) / np.sqrt(v.shape[1]), fmt='o', ms=8,
                        color=COL[g][j], mfc='w', mew=2, lw=2, zorder=3)
    ax.set(xticks=[1, 2, 3, 4], xticklabels=['short\nMC', 'long', 'short\nCD', 'long'], xlim=(.5, 4.5), ylabel=ylab)


def bracket(ax, y, h):
    ax.plot([1.5, 1.5, 3.5, 3.5], [y - h, y, y, y - h], 'k-', lw=.8); ax.text(2.5, y, '*', ha='center', fontsize=14)


def fig1(M):
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    for a, g in zip(ax, ('MC', 'CD')):
        a.plot([550, 1600], [550, 1600], 'k-', lw=.6)
        for b, ts, c0 in ((0, SH, 875), (1, LO, 1275)):
            y = M[g]['mean'][b] - np.nanmean(M[g]['mean'][b], 0) + c0     # re-centred on the prior mean
            a.plot(np.repeat(ts, y.shape[1]), y.ravel(), 'o', color=COL[g][b], alpha=.25, ms=4, mec='none')
            tp = y.mean(1)
            wm, wp, pred = bls_fit(*M[g]['pooled'][b], ts)
            print(f"Fig 1d BLS fit (maximum likelihood), {g} {['short', 'long'][b]} prior: wm = {wm:.3f}, wp = {wp:.3f}")
            s = np.linspace(ts[0], ts[-1], 100)
            a.plot(s, pred(s), '-', color=COL[g][b], lw=3, label=['Short prior', 'Long prior'][b])
            a.plot(ts, tp, 'o', mfc='w', mec='k', ms=6, zorder=3)
            a.plot([c0, c0, 550], [550, c0, c0], '--', color='.6', lw=.8)
            a.bar(ts, 20, 25, 560 + 30 * b, color=['.55', '.8'][b])
        a.set(xlim=(550, 1600), ylim=(550, 1600), xticks=[600, 1000, 1400], yticks=[600, 1000, 1400], aspect='equal',
              xlabel='Sample duration (ms)', ylabel='Reproduction (ms)', title=f"{NAME[g]} (n={M[g]['slope'].shape[1]})")
        a.legend(frameon=False, loc='upper left')
    paired(ax[2], M, 'slope', 'Slope'); bracket(ax[2], 1.08, .04); ax[2].set(ylim=(0, 1.15), yticks=[.2, .6, 1])
    for a, l in zip(ax, ['d', '', 'e']):
        if l: a.text(-.15, 1.02, l, transform=a.transAxes, fontsize=18, weight='bold')
    for a in ax: a.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(f'{HERE}/fig1.png', dpi=150); plt.close(fig)


def fig2(M):
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    dx = np.arange(-9, 10) * 50
    w, fits = dogfit([M[g]['curve'][b][3] for g in ('MC', 'CD') for b in (0, 1)])
    print(f'Fig 2c DoG fit: shared width {w * 50:.0f} ms')
    for b, a in enumerate(ax[:2]):
        a.axhline(0, color='k', ls='--', lw=.8); a.axvline(0, color='k', ls='--', lw=.8)
        for gi, g in enumerate(('MC', 'CD')):
            m, se, cnt, _ = M[g]['curve'][b]; dog = fits[2 * gi + b]; c = np.array(matplotlib.colors.to_rgb(COL[g][0]))
            for i in range(1, 18):                                           # -400 to 400 ms; the sparse +/-450 bins are not shown
                fc = c + (1 - c) * (1 - cnt[i] / cnt.max())                # fainter for sparse bins
                a.errorbar(dx[i], m[i], se[i], fmt='o', color=fc, ms=5)
            a.plot(dx, dog, '-', color=COL[g][0], lw=2)
            a.text(470, dog[-1] + (4 if g == 'MC' else -6), g, color=COL[g][0], fontsize=13)
        a.set(xlim=(-470, 470), ylim=(-49, 49), xticks=[-400, -200, 0, 200, 400], yticks=[-40, -20, 0, 20, 40],
              xlabel='ΔSample duration (ms)', ylabel='Deviation (ms)', title=['Short prior', 'Long prior'][b])
    ax[2].axhline(0, color='k', ls='--', lw=.8)
    paired(ax[2], M, 'sdi', 'Serial dependence (ms)'); bracket(ax[2], 45, 3); ax[2].set(ylim=(-30, 50), title='Sequential effect')
    for a, l in zip(ax, ['c', '', 'd']):
        if l: a.text(-.15, 1.02, l, transform=a.transAxes, fontsize=18, weight='bold')
    for a in ax: a.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(f'{HERE}/fig2.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    M = {g: measures(g) for g in ('MC', 'CD')}
    report(M); fig1(M); fig2(M)
