"""Cerebellar circuit model: best-fit parameters and lesion, Figs 3b,c,e and 4a,c,d. Run: python model.py"""
import os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from analysis import measures

HERE = os.path.dirname(os.path.abspath(__file__))
N, S0, K, LTD, LTP = 200, 70, 2.5, 10, 0.1             # basis size, sigma0 (ms), k, l_ltd, f_ltp
LTD_F = 1 - 0.7 ** 10                                   # LTD efficacy
SH, LO = np.arange(650, 1101, 50), np.arange(1050, 1501, 50)


def rates(t, s0=S0, n=N):
    """Granule-cell activity (Eqs. 6-7): n Gaussians peaking at i*4000/n ms with SD s0*(0.1 + k*i/n)."""
    i = np.arange(1, n + 1)[:, None]; s = s0 * (0.1 + K * i / n)
    return np.exp(-(t - i * 4000 / n) ** 2 / (2 * s ** 2)) / np.sqrt(2 * np.pi * s ** 2)


def weights(prior, s0=S0, lr=LTD, n=N, eff=LTD_F):
    """PF-PC weights at steady state (Eq. 10) for LTD efficacy eff."""
    a = lr * eff * rates(prior, s0, n).mean(1)
    return LTP / (a + LTP)


def readout(prior, S, s0=S0, lr=LTD, L=0):
    """Mean reproduced duration for samples at prior mean +/-225 ms.
    Each measurement of the sample is mapped to a reproduction by the arc length along S*Vpc; the measurement has
    Gaussian noise with SD equal to the basis width at the sample duration, and the reproduction is averaged over it.
    Lesion L: N reduced by (1-L), sigma0 and S scaled by 1/(1-L)."""
    n, s0, S = round(N * (1 - L)), s0 / (1 - L), S / (1 - L)
    c = prior.mean(); tw = c + np.arange(-1300, 1301); tw = tw[tw >= 1]
    V = S * (weights(prior, s0, lr, n) @ rates(tw, s0, n))
    arc = np.r_[0, np.hypot(np.diff(V), 1)].cumsum(); arc -= np.interp(c, tw, arc)
    m = np.arange(max(1, c - 1100), c + 1101)                 # possible measurements
    x = X(prior); sd = s0 * (0.1 + K * x / 4000)                 # basis width at each sample duration
    P = np.exp(-0.5 * ((m - x[:, None]) / sd[:, None]) ** 2); P /= P.sum(1, keepdims=True)
    return P @ np.interp(m - c, arc, tw)


X = lambda prior: prior.mean() + np.arange(-225, 226)
slope = lambda prior, *a, **k: np.polyfit(X(prior), readout(prior, *a, **k), 1)[0]
calib = lambda prior, tgt, s0=S0, lr=LTD: np.exp(brentq(lambda q: slope(prior, np.exp(q), s0, lr) - tgt, 7, 28))


# ---- BLS observers (Fig 4c)
gauss = lambda x, m, s: np.exp(-0.5 * ((x - m) / s) ** 2) / (np.sqrt(2 * np.pi) * s)
width = lambda u, L: S0 / (1 - L) * (0.1 + K * u / 4000)  # basis SD at duration u


def bls(prior, lik, blur=None):
    """Mean BLS estimate; likelihood SD lik(t), uniform prior over the samples, optionally blurred by SD blur(t)."""
    M = np.arange(3001.)[:, None]
    U, q = (prior, 1) if blur is None else (np.arange(200., 2600), gauss(np.arange(200., 2600)[:, None], prior, blur(prior)).sum(1))
    post = gauss(M, U, lik(U)) * q
    est = post @ U / np.maximum(post.sum(1), 1e-300)
    pm = gauss(M, X(prior), lik(X(prior)))
    return est @ pm / pm.sum(0)


def observer(kind, prior, c, L):
    """teal: intact prior, noisier likelihood; orange: blurred prior, intact likelihood; purple: blurred prior, noisier likelihood."""
    lik = lambda u: c * width(u, L)
    if kind == 'teal': return bls(prior, lik)
    if kind == 'orange': return bls(prior, lambda u: c * width(u, 0), lambda u: c * np.sqrt(np.maximum(width(u, L) ** 2 - width(u, 0) ** 2, 1e-6)))
    return bls(prior, lik, lik)


def min_lesion(prior, mc, cd, s0, lr):
    """Smallest lesion (1% steps up to 60%) that lowers the slope from the MC to the CD value, S re-calibrated;
    NaN if the slope stops falling first."""
    S, prev = calib(prior, mc, s0, lr), mc
    for L in np.arange(.01, .605, .01):
        s = slope(prior, S, s0, lr, L)
        if s >= prev: return np.nan
        if s <= cd: return L
        prev = s
    return np.nan


if __name__ == '__main__':
    D = {g: measures(g) for g in ('MC', 'CD')}
    obs = {g: D[g]['slope'].mean(1) for g in D}
    ci = lambda x: 1.96 * np.std(x, -1, ddof=1) / np.sqrt(x.shape[-1])

    # best fit and lesion sweep
    S = calib(SH, obs['MC'][0])                          # S matched to the controls' short-prior slope
    Ls = np.arange(0, .401, .02)
    circ = np.array([[slope(p, S, L=L) for p in (SH, LO)] for L in Ls])
    best = Ls[np.argmin(((circ - obs['CD']) ** 2).sum(1))]
    print(f'Basis set: N = {N} elements, peaks 20-4000 ms')
    print(f'Best fit: sigma0 = {S0} ms, k = {K}, l_ltd/f_ltp = {LTD / LTP:.0f} (l_ltd = {LTD}, f_ltp = {LTP}), S = {S / 1e5:.1f} x 10^5')
    print(f'Intact model slopes: short {circ[0, 0]:.2f}, long {circ[0, 1]:.2f} (MC data: {obs["MC"][0]:.2f}, {obs["MC"][1]:.2f})')
    i = np.flatnonzero(Ls == best)[0]
    print(f'Best-fit lesion: {best:.0%} -> short {circ[i, 0]:.2f}, long {circ[i, 1]:.2f} (CD data: {obs["CD"][0]:.2f}, {obs["CD"][1]:.2f})')

    # Fig 3: basis set, PF-PC weights during learning, readout
    t = np.arange(0, 1701)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    R = rates(t)[9:86:3]
    ax[0].plot(t, R.T / R.max(), color='#8c84c4', lw=.8)
    for e, g in zip(np.linspace(0, 10, 9), np.linspace(.82, .2, 9)):     # learning: LTD efficacy 1 - 0.7^e
        ax[1].plot(np.arange(1, N + 1) * 20, weights(SH, eff=1 - 0.7 ** e), color=str(g), lw=.8)
    ax[1].plot(np.arange(1, N + 1) * 20, weights(SH), color='#2f6fbf', lw=2)
    for a in ax[:2]:
        a.axvspan(650, 1100, color='#dceaf8', zorder=0)
        a.set(xlim=(100, 1700), xticks=[500, 1000, 1500], xlabel='Time (ms)')
    ax[0].set(ylim=(0, 1.05), yticks=[0, 1]); ax[1].set(ylim=(.75, 1.02), yticks=[.75, 1], yticklabels=['0.75', '1'])
    ax[0].set(ylabel='Activity'); ax[1].set(title='PF-PC synapse', ylabel='Weight')
    ax[2].plot([650, 1100], [650, 1100], 'k', lw=.6)
    ax[2].plot(X(SH), readout(SH, S), color='#2f6fbf', lw=2.5)
    ax[2].set(xlim=(640, 1110), ylim=(640, 1110), xticks=[650, 850, 1050], yticks=[650, 850, 1050], aspect='equal',
              xlabel='Sample duration (ms)', ylabel='Reproduction (ms)', title='Central tendency')
    for a, l in zip(ax, 'bce'): a.text(-.2, 1.05, l, transform=a.transAxes, fontsize=16, weight='bold')
    for a in ax: a.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(f'{HERE}/fig3.png', dpi=150); plt.close(fig)

    # Fig 4c observers: c fitted so that each observer matches the intact circuit
    cfit = lambda kind, p, tgt: np.exp(brentq(lambda q: np.polyfit(X(p), observer(kind, p, np.exp(q), 0), 1)[0] - tgt, -3, 5))
    col = {'orange': '#e07b1f', 'purple': '#8e2c9a', 'teal': '#2a9d8f'}
    bay = {}
    for k in col:
        for j, p in enumerate((SH, LO)):
            c = cfit('teal' if k == 'orange' else k, p, circ[0, j])
            bay[k, j] = [np.polyfit(X(p), observer(k, p, c, L), 1)[0] for L in Ls]

    # Fig 4d grid: sigma0 x lg(l_ltd/f_ltp)
    sx, ly = np.arange(46, 131, 2), np.arange(0, 5.01, .25)
    Z = np.array([[[min_lesion(p, obs['MC'][j], obs['CD'][j], x, LTP * 10 ** y)
                    for x in sx] for y in ly] for j, p in enumerate((SH, LO))])
    zx = Z[:, np.argmin(abs(ly - np.log10(LTD / LTP))), np.argmin(abs(sx - S0))]
    lim = [sx[~np.isnan(Z[j][ly == 2][0])].max() * (0.1 + K * 1000 / 4000) for j in (0, 1)]   # as sigma_1000, the Fig 4d x axis
    print(f'Fig 4d: minimum lesion at the cross: short {zx[0]:.0%}, long {zx[1]:.0%}; '
          f'no solution above sigma_1000 = {lim[0]:.0f} (short), {lim[1]:.0f} ms (long) at the cross row')

    # Fig 4
    fig = plt.figure(figsize=(11, 11))
    fig.subplots_adjust(hspace=.45, wspace=.3)
    blue, red = ('#2f5fae', '#86b8e8'), ('#b02a40', '#efa5b4')
    for g, (L, cs) in enumerate(((0, blue), (best, red))):
        a = fig.add_subplot(3, 2, g + 1); m = D[('MC', 'CD')[g]]['mean']
        for b, p in enumerate((SH, LO)):
            y = m[b] - m[b].mean() + p.mean()          # data centred on the prior mean
            r = readout(p, S, L=L); r += p.mean() - np.interp(p, X(p), r).mean()   # model centred on the prior mean, like the data
            a.plot(X(p), r, color=cs[b], lw=4, alpha=.8)
            a.errorbar(p, y.mean(1), ci(y), fmt='o', color='k', mfc=cs[b], ms=6, capsize=0)
        a.plot([600, 1600], [600, 1600], 'k', lw=.6)
        a.set(xlim=(580, 1620), ylim=(580, 1620), aspect='equal', xticks=[600, 1000, 1400], yticks=[600, 1000, 1400],
              xticklabels=[.6, 1, 1.4], yticklabels=[.6, 1, 1.4], title=('MC', 'CD')[g], xlabel='Sample duration (s)',
              ylabel='Reproduction (s)' if g == 0 else '')
    for j in range(2):
        a = fig.add_subplot(3, 2, j + 3)
        for k in col: a.plot(Ls * 100, bay[k, j], '--', color=col[k], lw=1.5, label=k)
        a.plot(Ls * 100, circ[:, j], color='0.6', lw=4, label='circuit')
        for g, x, cc in (('MC', 0, blue[0]), ('CD', best * 100, red[0])):
            a.errorbar(x, obs[g][j], ci(D[g]['slope'][j]), fmt='o', color='k', mfc=cc, ms=9, capsize=0)
        a.set(xlim=(-1, 41), ylim=(0, .95), xlabel='Lesion %', ylabel='Slope', title=('Short prior', 'Long prior')[j])
    fig.axes[2].legend(['Blurred prior; intact likelihood', 'Blurred prior; noisier likelihood',
                        'Intact prior; noisier likelihood', 'Circuit model'], frameon=False, fontsize=8, loc='lower left')
    for j in range(2):
        a = fig.add_subplot(3, 2, j + 5)
        s1000 = 0.1 + K * 1000 / 4000                  # x axis: SD of the element peaking at 1000 ms (sigma_1000 = 0.725 sigma0)
        im = a.contourf(sx * s1000, ly, Z[j] * 100, levels=np.arange(0, 61, 4), vmin=8, vmax=60, cmap='viridis')
        a.text(S0 * s1000, np.log10(LTD / LTP), 'X', color='w', fontsize=16, weight='bold', ha='center', va='center')
        a.set(xlabel=r'$\sigma_{1000}$ (ms)', ylabel='lg($l_{ltd}$ / $f_{ltp}$)', xticks=[40, 60, 80], yticks=range(5),
              title=('Short prior', 'Long prior')[j])
    fig.colorbar(im, ax=fig.axes[-2:], label='% lesion', shrink=.8)
    for a, l in zip(fig.axes, 'a.c.d.'):
        if l != '.': a.text(-.2, 1.08, l, transform=a.transAxes, fontsize=18, weight='bold')
    for a in fig.axes[:4]: a.spines[['top', 'right']].set_visible(False)
    fig.savefig(f'{HERE}/fig4.png', dpi=150); plt.close(fig)
