"""All data figures of the manuscript, drawn from the stored results only (no number is typed here).

Figure 1 idea      Figure 3 decay        Figure 4 gaps         Figure 5 comparison
Figure 6 camera    Figure 7 records      (Figure 2 is the method diagram, manuscript/diagram)
Sizes are those of the printed page (elsarticle 3p, 164.5 mm), so the text prints at 7-8 pt and exponents at 6 pt or more.  Colours: Okabe-Ito for methods,
one blue-to-red scale for the Hurst index.  Usage: python make_figures.py [1 3 4 5 6 7]   -> manuscript/figures/Figure_k.pdf
"""
import json
import math
import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES, REF = os.path.join(ROOT, 'results'), os.path.join(ROOT, 'refinement', 'results')
OUT = os.path.join(HERE, 'figures')
W = 164.5 / 25.4
CF, IP, CG, FI, DE = '#0072B2', '#D55E00', '#009E73', '#A6467A', '#222222'
GREY = '#6b6b6b'
HCOL = {0.5: '#1b3a6b', 0.55: '#2f6fb0', 0.6: '#2f6fb0', 0.65: '#3388ad', 0.75: '#7a7a7a', 0.85: '#cc6a1a', 0.9: '#c4501b', 0.95: '#a3200f'}
HMK = {0.5: 'o', 0.55: 's', 0.65: '^', 0.75: 'D', 0.85: 'v', 0.95: 'P'}
plt.rcParams.update({
    'text.usetex': True, 'text.latex.preamble': r'\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}'
    r'\DeclareMathSizes{7}{7}{6.2}{6.2}\DeclareMathSizes{8}{8}{6.8}{6.2}\def\defaultscriptratio{.89}\def\defaultscriptscriptratio{.89}',
    'font.family': 'serif', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.4, 'xtick.labelsize': 7.2,
    'ytick.labelsize': 7.2, 'legend.fontsize': 7.2, 'legend.frameon': False, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.major.size': 2.8, 'ytick.major.size': 2.8,
    'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6, 'lines.linewidth': 1.3, 'axes.labelpad': 2.5,
    'pdf.fonttype': 42, 'figure.constrained_layout.w_pad': .03, 'figure.constrained_layout.h_pad': .02,
    'figure.constrained_layout.wspace': .025, 'figure.constrained_layout.hspace': .04, 'savefig.dpi': 300})


def J(*p):
    return json.load(open(os.path.join(*p), encoding='utf-8'))


def ink(c):
    """The colour c, darkened until text on white has a contrast of at least 4.6 to 1."""
    v = np.array(matplotlib.colors.to_rgb(c))
    while 1.05 / (.05 + np.dot(np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4), (.2126, .7152, .0722))) < 4.6:
        v = v * .98
    return tuple(v)


def title(ax, letter, text):
    ax.set_title(rf'\textbf{{({letter})}} {text}', loc='left', pad=4)


def save(fig, k):
    os.makedirs(OUT, exist_ok=True)
    for name, kw in ((f'Figure_{k}.pdf', dict(metadata={'CreationDate': None})), (f'Figure_{k}.png', {})):
        for attempt in range(100):
            try:
                fig.savefig(os.path.join(OUT, name), **kw)
                break
            except PermissionError:                                           # Windows: another figure is writing the same TeX cache entry
                if attempt == 99:
                    raise
                time.sleep(.2)
    plt.close(fig)
    print('Figure', k)


def decades(ax, step=1):
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(10 ** step, numticks=20))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def ticks2(ax, v):
    ax.set_xscale('log', base=2)
    ax.set_xticks(v)
    ax.set_xticklabels([str(x) for x in v])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def fig1():
    d = J(REF, 'idea.json')
    a, b, y = (np.array(d[k]) for k in ('a', 'b', 'y'))
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.35), layout='constrained', gridspec_kw=dict(width_ratios=(1, 1.12, 1.25)))
    i = np.arange(0, a.size, 10)
    ax[0].hlines(y[i], a[i], b[i], color=CF, lw=1.0, alpha=.75)
    ax[0].set(xlabel='time', ylabel='window average', xlim=(0, 1))
    title(ax[0], 'a', 'Observations')
    r = d['rank_rows']
    D = np.array([q['D'] for q in r])
    gap = lambda k, s: s * (np.array([q[k] for q in r]) - d['exact'])
    x = ax[1]
    x.fill_between(D, np.maximum(gap('IP_L', -1), 1e-4), np.maximum(gap('IP_U', 1), 1e-4), color=IP, alpha=.14, lw=0)
    x.plot(D, gap('IP_U', 1), color=IP, marker='^', ms=3.2, lw=1.1)
    x.plot(D, gap('IP_L', -1), color=IP, marker='v', ms=3.2, lw=1.1, ls=(0, (3, 1.4)))
    x.plot(D, gap('U', 1), color=CF, marker='o', ms=3.4)
    x.plot(D, gap('L', -1), color=CF, marker='o', mfc='white', ms=3.4, ls=(0, (3, 1.4)))
    x.axhline(1, color=GREY, lw=.6, ls=':')
    x.text(8, 1.25, '1 nat', color=GREY, fontsize=7, va='bottom')
    x.set_yscale('log'); x.set_ylim(3e-4, 1e4); decades(x)
    ticks2(x, [8, 32, 128, 512])
    x.set(xlabel='features', ylabel=r'distance from exact $\ell$ (nats)')
    x.text(150, 2.3e3, 'inducing points', color=ink(IP), fontsize=7.8, ha='center')
    x.text(9, 9e-3, 'CovFourier', color=CF, fontsize=8.2)
    x.legend(handles=[Line2D([], [], color=GREY, lw=1.1, label=r'$U-\ell$'),
                      Line2D([], [], color=GREY, lw=1.1, ls=(0, (3, 1.4)), label=r'$\ell-L$')],
             loc='lower left', borderaxespad=.1, labelspacing=.25, handlelength=2)
    title(x, 'b', 'Interval against rank')
    z, H = ax[2], np.array(d['H_grid'])
    for j, s in enumerate(d['steps']):
        al = np.isin(np.round(H, 2), np.round(s['alive'], 2))
        z.plot(H[~al], np.full((~al).sum(), -j), ls='none', marker='|', ms=4, mew=.6, color='#b5b5b5')
        z.plot(H[al], np.full(al.sum(), -j), ls='none', marker='s', ms=3.3, mew=0, color=CF)
        z.text(1.02, -j, rf'\textbf{{{al.sum()}}}', color=CF, va='center', ha='left', fontsize=8.4)
    z.text(1.02, .62, 'left', color=CF, ha='left', va='center', fontsize=7.2)
    hx = H[int(np.argmax(d['exact_profile']))]
    z.axvline(hx, color=DE, lw=.7, ls=(0, (3, 2)), zorder=0)
    z.text(hx + .008, -3.52, r'exact maximiser', fontsize=7, ha='left', va='center')
    z.set(yticks=[0, -1, -2, -3], ylim=(-3.8, .9), xlim=(.485, 1.0), xlabel='candidate Hurst index $H$')
    z.set_yticklabels([f"{s['level']}" for s in d['steps']])
    z.set_ylabel('features', labelpad=1)
    title(z, 'c', 'Candidates kept at each rank')
    save(fig, 1)


def load_e1(kind):
    out = []
    for H in (.55, .75, .95):
        out += J(RES, f'E1_{kind}_H{H:.2f}.json')['cells']
    return out


KIND = (('P', 'Point values'), ('W', 'Window averages'), ('S', 'Heat kernels'))
HS3 = (.55, .75, .95)


def hkey(fig, extra=(), hs=HS3):
    h = [Line2D([], [], color=HCOL[v], lw=1.6, label=rf'$H={v:g}$') for v in hs] + list(extra)
    fig.legend(handles=h, loc='outside upper center', ncol=len(h), handlelength=1.8, columnspacing=1.4,
               handletextpad=.5, borderaxespad=.1)


def fig3():
    fig, ax = plt.subplots(1, 4, figsize=(W, 2.2), layout='constrained')
    order = {'P': lambda H: 2 * H, 'W': lambda H: 2 * H + 2, 'S': lambda H: 2 * H + 6}
    lab = {'P': r'$D^{-2H}$', 'W': r'$D^{-2H-2}$', 'S': r'$D^{-2H-6}$'}
    for j, (k, nm) in enumerate(KIND):
        c0 = [c for c in load_e1(k) if c['mode'] == 'none' and abs(c['f'] - .03) < 1e-12]
        for H in HS3:
            cc = sorted((c for c in c0 if c['H'] == H), key=lambda c: c['D'])
            D, e = np.array([c['D'] for c in cc]), np.array([c['trR'] for c in cc]) / 2000
            ax[j].plot(D, e, color=HCOL[H], marker='o', ms=2.8)
            g, a0 = (D[-4:], e[-4]) if k != 'S' else (D[-2:], e[-2])
            ax[j].plot(g, (.45 if k == 'S' else .2) * a0 * (g / g[0]) ** -order[k](H), color=HCOL[H], lw=1, ls=(0, (1, 1.3)))
        ax[j].set_yscale('log'); decades(ax[j], 2); ticks2(ax[j], [16, 64, 256, 1024])
        ax[j].set_xlabel('features $D$')
        ax[j].text(.05, .05, 'dotted: ' + lab[k], transform=ax[j].transAxes, fontsize=7.4)
        title(ax[j], 'abc'[j], nm)
    ax[0].set_ylabel(r'mean residual energy $\sum_i e_i^2/m$')
    a, mk = ax[3], {'P': 'o', 'W': 's', 'S': 'D'}
    x = np.array([8, 1200.])
    a.fill_between(x, x / 2, 2 * x, color='#e9e9e9', lw=0)
    a.plot(x, x, color=GREY, lw=.7)
    for k, _ in KIND:
        for H in HS3:
            for c in J(RES, f'E3_{k}_H{H:.2f}.json')['cells']:
                if c['D_meas'] and c['D_pred']:
                    a.plot(c['D_pred'], c['D_meas'], ls='none', marker=mk[k], ms=3.3, color=HCOL[H], mfc='white' if k == 'S' else HCOL[H], mew=.8)
    a.set(xscale='log', yscale='log', xlim=(8, 1200), ylim=(8, 1200), xlabel='predicted $D$', ylabel='measured $D$')
    h = [Line2D([], [], ls='none', marker=mk[k], color='.3', mfc='white' if k == 'S' else '.3', ms=3.3) for k in mk]
    a.legend(h, ['points', 'windows', 'kernels'], loc='upper left', handletextpad=.1, borderaxespad=.1, labelspacing=.25)
    title(a, 'd', 'Feature count')
    hkey(fig)
    save(fig, 3)


def fig4():
    fig, ax = plt.subplots(1, 4, figsize=(W, 2.25), layout='constrained')
    for j, (k, nm) in enumerate(KIND):
        c0 = [c for c in load_e1(k) if c['mode'] == 'none' and abs(c['f'] - .03) < 1e-12]
        for H in HS3:
            cc = sorted((c for c in c0 if c['H'] == H), key=lambda c: c['D'])
            D = np.array([c['D'] for c in cc])
            g = lambda n: np.array([c[n]['median'] for c in cc])
            ax[j].plot(D, g('gap_U0'), color=HCOL[H], lw=.8, ls=(0, (1, 1.3)), marker='x', ms=2.8, mew=.7)
            ax[j].plot(D, g('gap_Ld'), color=HCOL[H], marker='o', ms=2.8)
            ax[j].plot(D, g('gap_U'), color=HCOL[H], ls=(0, (3, 1.4)), marker='o', ms=2.8, mfc='white', mew=.8)
        ax[j].axhline(1, color=GREY, lw=.6, ls=':')
        ax[j].set_yscale('log'); decades(ax[j], 2); ticks2(ax[j], [16, 64, 256, 1024])
        ax[j].set_xlabel('features $D$')
        title(ax[j], 'abc'[j], nm)
    ax[0].text(10, 1.3, '1 nat', color=GREY, fontsize=7)
    ax[0].set_ylabel('distance from exact (nats)')
    a = ax[3]
    x = np.array([3e-8, 1e6])
    a.plot(x, x, color=GREY, lw=.7)
    for k, m in (('P', 'o'), ('W', 's'), ('S', 'D')):
        for c in load_e1(k):
            a.plot(c['rho'], c['width']['median'], ls='none', marker=m, ms=2.1, color=HCOL[c['H']], mfc='white' if k == 'S' else HCOL[c['H']], mew=.5)
    a.set(xscale='log', yscale='log', xlabel=r'$\rho=\operatorname{tr}R/\tau^2$', ylabel='interval width (nats)')
    a.set_xticks([1e-6, 1e-2, 1e2, 1e6]); a.set_yticks([1e-6, 1e-2, 1e2, 1e6])
    h = [Line2D([], [], ls='none', marker=m, color='.3', mfc='white' if m == 'D' else '.3', ms=3) for m in 'osD']
    a.legend(h, ['points', 'windows', 'kernels'], loc='upper left', handletextpad=.1, borderaxespad=.1, labelspacing=.25)
    title(a, 'd', r'Width against $\rho$')
    hkey(fig, [Line2D([], [], color='.3', marker='o', ms=2.8, label=r'$\ell-L$'),
               Line2D([], [], color='.3', ls=(0, (3, 1.4)), marker='o', mfc='white', ms=2.8, label=r'$U-\ell$, directional'),
               Line2D([], [], color='.3', lw=.8, ls=(0, (1, 1.3)), marker='x', ms=2.8, label=r'$U-\ell$, trace')])
    save(fig, 4)


def fig5():
    t, s = J(REF, 'timing_methods.json'), J(REF, 'timing_scaling.json')
    rk, st, lh = J(REF, 'rank_W_H0.75.json'), J(REF, 'streaming.json'), J(REF, 'learn_hurst.json')
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.6), layout='constrained', gridspec_kw=dict(width_ratios=(1.15, 1, 1)))
    T, w = t['times'], t['width_first_data_set']
    a = ax[0]
    pts = lambda pre, rs, ex=0.: ([ex + T[f'{pre}_{r}_setup'] + T[f'{pre}_{r}_eval'] for r in rs], [w[f'{pre}_{r}'] for r in rs])
    xc = [T['CF_64_setup'] + T['CF_64_eval'], T['CF_256_setup'] + T['CF_256_eval'], T['ALL_1016_setup'] + T['ALL_1016_eval']]
    yc = [w['CF_64'], w['CF_256'], w['ALL_1016']]
    xi, yi = pts('IP', (64, 256, 1016))
    xg = [T['dense_K'] + T[f'IP_{r}_setup'] + T[f'CGIP_{r}_eval'] for r in (64, 256, 1016)]
    yg = [w[f'CGIP_{r}'] for r in (64, 256, 1016)]
    lf, up, ri = ((-6, 0), 'right', 'center'), ((0, 5), 'center', 'bottom'), ((8, 0), 'left', 'center')          # label positions
    for x, y, c, m, n, ps in ((xc, yc, CF, 'o', 'CovFourier', (lf, lf, lf)), (xi, yi, IP, '^', 'IP', (up, up, ((-1, 5), 'right', 'bottom'))),
                              (xg, yg, CG, 's', 'CG with IP', (lf, ri, ri))):
        a.plot(x, y, color=c, marker=m, ms=4.4, label=n)
        for r, u, v, p in zip((64, 256, 1016), x, y, ps):
            a.annotate(str(r), (u, v), xytext=p[0], textcoords='offset points', fontsize=6.8, color=ink(c), ha=p[1], va=p[2])
    td = T['dense_K'] + T['dense_factor']
    a.axvline(td, color=DE, lw=.8, ls=(0, (3, 2)), zorder=0)
    a.text(td * .92, 1.2e4, 'dense Cholesky', fontsize=7, ha='right', va='center')
    a.set(xscale='log', yscale='log', xlabel='time, setup and one evaluation (s)', ylabel='interval width (nats)', ylim=(5e-4, 3e4), xlim=(.011, 2.6))
    a.legend(loc='lower left', borderaxespad=.1, labelspacing=.25, handlelength=1.6)
    title(a, 'a', '$m=2000$ window averages')
    m = np.array([r['m'] for r in s['rows']])
    g = lambda k: np.array([r['times'].get(k, np.nan) for r in s['rows']])
    b = ax[1]
    ser = (('ALL_1024', CF, 'o', 'CovFourier, 1024'), ('IP_1024', IP, '^', 'IP, 1024'), ('CGIP_258', CG, 's', 'CG, IP 258'), ('dense', DE, 'D', 'dense'))
    for k, c, mk, n in ser:
        b.plot(m, g(k), color=c, marker=mk, ms=3.6, label=n)
    sm = np.array([r['m'] for r in st['rows']])
    b.plot(sm, [r['total_s'] for r in st['rows']], color=CF, marker='o', mfc='white', ms=3.6, ls=(0, (3, 1.4)), label='CovFourier, streamed')
    b.set(xscale='log', yscale='log', xlabel='observations $m$', ylabel='time (s)')
    b.legend(loc='upper left', borderaxespad=.1, labelspacing=.2, handlelength=1.8, fontsize=6.8)
    b.set_ylim(top=3e4)
    title(b, 'b', 'Time')
    c = ax[2]
    for k, col, mk in (('ALL_1024', CF, 'o'), ('IP_1024', IP, '^'), ('CGIP_258', CG, 's')):
        c.plot(m, [r['width_' + k] for r in s['rows']], color=col, marker=mk, ms=3.6)
    c.plot(sm, [np.median(r['width']) for r in st['rows']], color=CF, marker='o', mfc='white', ms=3.6, ls=(0, (3, 1.4)))
    c.axhline(1, color=GREY, lw=.6, ls=':')
    c.text(2.0e3, .72, '1 nat', color=GREY, fontsize=7, va='top')
    c.set(xscale='log', yscale='log', xlabel='observations $m$', ylabel='interval width (nats)')
    title(c, 'c', 'Width')
    save(fig, 5)


def fig6():
    s, l = J(REF, 'camera_short.json'), J(REF, 'camera_long.json')
    old = J(ROOT, 'additional_analyses', 'application', 'camera_results.json')
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.45), layout='constrained', gridspec_kw=dict(width_ratios=(1.1, 1, 1)))
    a = ax[0]
    row = lambda d, c, k: next(r for r in d['rows'] if r['candidates'] == c and r['steps'] == k)
    lv = s['levels']
    a.plot(lv, row(s, 'exact_brownian', 1)['resolved_cumulative'], color=GREY, marker='s', ms=3.2, lw=1.1)
    a.plot(lv, row(s, 'both', 1)['resolved_cumulative'], color=CF, marker='o', ms=3.8)
    a.axhline(400, color=DE, lw=.6, ls=':')
    a.set(ylim=(-8, 425), xlabel='features', ylabel='rankings decided, of 400')
    ticks2(a, lv)
    v = row(s, 'both', 1)['resolved_cumulative']
    a.annotate(str(v[-1]), (lv[-1], v[-1]), xytext=(1, -12), textcoords='offset points', ha='center', color=CF, fontsize=8)
    a.text(46, 322, 'exact Brownian\nreference', color=GREY, fontsize=7.4, va='top')
    a.text(36, 150, 'both scores\nbounded', color=CF, fontsize=7.4, va='center')
    title(a, 'a', '240 exposures')
    z = np.load(os.path.join(REF, 'camera_short_s1.npz'))
    b = ax[1]
    o = np.argsort(z['delta'])
    k = np.arange(o.size)
    for n, c, al in ((128, '#c9c9c9', 1), (252, '#8fbfe0', 1), (504, CF, 1)):
        b.fill_between(k, z[f'lo_{n}'][o], z[f'hi_{n}'][o], color=c, alpha=al, lw=.5, edgecolor=c, label=f'{n} features')
    b.plot(k, z['delta'][o], color='k', lw=.7, label='dense value')
    b.axhline(0, color=GREY, lw=.6)
    b.set(xlabel='tracks, sorted by difference', ylabel='score difference (nats)', ylim=(-30, 42))
    b.legend(loc='upper left', borderaxespad=.1, labelspacing=.25, handlelength=1.4)
    title(b, 'b', 'Score intervals by rank')
    c = ax[2]
    lv = l['levels']
    c.plot(lv, row(l, 'exact_brownian', 1)['resolved_cumulative'], color=GREY, marker='s', ms=3.2, lw=1.1)
    c.plot(lv, row(l, 'both', 1)['resolved_cumulative'], color=CF, marker='o', ms=3.8)
    c.axhline(400, color=DE, lw=.6, ls=':')
    c.set(ylim=(-8, 425), xlabel='features', ylabel='rankings decided, of 400')
    ticks2(c, lv)
    title(c, 'c', f"{l['m']} exposures")
    save(fig, 6)


def fig7():
    r = J(REF, 'rivers.json')
    old = J(RES, 'E7c_per_basin_centre_train.json')
    fig, ax = plt.subplots(2, 2, figsize=(W, 4.5), layout='constrained')
    a = ax[0, 0]
    H = np.array([q['H'] for q in r['rows']])
    L, U = np.array([q['L'] for q in r['rows']]), np.array([q['U'] for q in r['rows']])
    base = max(L)
    a.fill_between(H, L - base, U - base, color=CF, alpha=.35, lw=0)
    a.plot(H, U - base, color=CF, marker='o', ms=2.6, lw=1)
    a.set(xlabel='candidate Hurst index $H$', ylabel=r'score $-\max L^\ast$ (nats)')
    a.axhline(0, color=GREY, lw=.6)
    ins = a.inset_axes([.5, .12, .49, .42])
    j = H >= .9
    ins.axhspan(0, 6, color='#e8f1f8', lw=0)
    ins.vlines(H[j], L[j] - base, U[j] - base, color=CF, lw=2.2)
    o7 = {q['H']: q for q in old['rows']}
    ins.set(xlim=(.895, .995), ylim=(-52, 6))
    ins.tick_params(labelsize=6.8)
    ins.set_xticks([.9, .94, .98])
    ins.text(.915, -46, r'kept: $U^\ast\ge\max L^\ast$', fontsize=6.8)
    title(a, 'a', 'River storage, ten basins')
    b = ax[0, 1]
    names = sorted(r['basins'], key=lambda g: np.mean(r['basins'][g]['enclosure']))
    for i, g in enumerate(names):
        e0, e1 = old['per_basin'][g]['enclosure'], r['basins'][g]['enclosure']
        b.plot(e0, [i, i], color='#c4c4c4', lw=3.2, solid_capstyle='butt')
        b.plot(e1, [i] * len(e1), color=CF, marker='s', ms=3.2, lw=1.4)
    b.axvline(.5, color=GREY, lw=.8, ls=(0, (3, 2)))
    b.text(.507, len(names) - 1.1, r'$H=\frac12$ excluded in every basin', fontsize=7.2, va='center')
    b.set(yticks=range(len(names)), xlabel='Hurst indices kept', xlim=(.48, 1.0), ylim=(-.7, len(names) - .3))
    b.set_yticklabels(names, fontsize=6.6)
    b.legend(handles=[Line2D([], [], color='#c4c4c4', lw=3.2), Line2D([], [], color=CF, marker='s', ms=3.2, lw=1.4)],
             labels=['258 features', '2048 features'], loc='center left', bbox_to_anchor=(.06, .45), handlelength=1.6)
    title(b, 'b', 'Basin by basin')
    hs = (.5, .55, .65, .75, .85, .95)
    P = {h: J(REF, f'per_site_H{h}.json')['0.003'] for h in hs}
    c = ax[1, 0]
    for k, col, mk, n in (('train', CF, 'o', '345 training sites'), ('heldout', IP, 's', '345 held-out sites')):
        v = np.array([P[h][k] for h in hs])
        c.plot(hs, v - v[0], color=col, marker=mk, ms=3.6, label=n)
    c.axhline(0, color=GREY, lw=.6)
    c.set(xlabel='candidate Hurst index $H$', ylabel=r'score $-$ score at $H=\frac12$ (nats)')
    c.set_xticks(hs)
    c.legend(loc='lower left')
    title(c, 'c', 'Boreholes, one history per site')
    d = ax[1, 1]
    B = {h: J(REF, f'boreholes_H{h}.json') for h in hs}
    caps = np.array(B[.5]['caps_K'])
    ref = np.array([q['L'] for q in B[.5]['curve_all']])
    for h in hs[1:]:
        lo, up = (np.array([q[k] for q in B[h]['curve_all']]) for k in 'LU')
        best = np.maximum.accumulate(up) - np.maximum.accumulate(ref)
        d.plot(caps, best, color=HCOL[h], marker=HMK[h], ms=3.2, lw=1.1)
        d.text(.78, best[0], rf'$H={h:g}$', color=ink(HCOL[h]), fontsize=7.2, ha='right', va='center')
    d.axhline(0, color=HCOL[.5], lw=1.3)
    d.text(.78, 4, r'$H=0.5$', ha='right', color=HCOL[.5], fontsize=7.2, va='bottom')
    d.set_xscale('log', base=2)
    d.set_xticks([1, 8, 64, 512, 4096, 32768]); d.set_xticklabels(['1', '8', '64', '512', '4096', r'32$\,$768'])
    d.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    d.set(xlabel=r'largest amplitude allowed, $\sigma_T$ (K)', ylabel=r'$U^\ast(H)-L^\ast(\frac12)$ (nats)', ylim=(-290, 32))
    d.set_xlim(.06, 48000)
    title(d, 'd', r'Boreholes, one shared history')
    save(fig, 7)


if __name__ == '__main__':
    for k in sys.argv[1:] or '134567':
        globals()['fig' + k]()
