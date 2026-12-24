"""Fill main.template.tex and supplement.template.tex with numbers computed from the stored results.

Every <<key>> of the templates is produced here; the program stops when a key is missing or unused, and when a statement
of the text is not supported by the results (assert).  Lower margins are rounded down and allowances up; medians and times
are rounded to the shown digits.
Usage: python make_numbers.py            -> main.tex, supplement.tex, numbers.json
       python make_numbers.py --draft    missing result files give '??' instead of an error
"""
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES, REF, ADD = (os.path.join(ROOT, *p) for p in (('results',), ('refinement', 'results'), ('additional_analyses',)))
DRAFT = '--draft' in sys.argv
N, HS6 = {}, (0.5, 0.55, 0.65, 0.75, 0.85, 0.95)


def J(*p):
    return json.load(open(os.path.join(*p), encoding='utf-8'))


# ---------------------------------------------------------------- formatting
def group(s):
    i, _, f = s.partition('.')
    neg, i = ('-', i[1:]) if i.startswith('-') else ('', i)
    if len(i) > 4:
        i = re.sub(r'(?<=\d)(?=(\d{3})+$)', r'\\,', i)
    return neg + i + ('.' + f if f else '')


def sig(x, n=3, mode='near', bare=False):
    """n significant digits; mode 'down'/'up' rounds outward.  Powers of ten below 1e-3 unless bare."""
    if x == 0:
        return '0'
    e = math.floor(math.log10(abs(x)))
    q = x / 10.0 ** (e - n + 1)
    q = {'near': round(q), 'down': math.floor(q + 1e-12), 'up': math.ceil(q - 1e-12)}[mode]
    if abs(q) >= 10 ** n:
        q, e = q / 10, e + 1
    v = q * 10.0 ** (e - n + 1)
    if e < -3:
        t = r'%s\times10^{%d}' % ('%.*f' % (n - 1, v / 10.0 ** e), e)
        return t if bare else '$' + t + '$'
    s = '%.*f' % (max(n - 1 - e, 0), v)
    return group(s)


def fix(x, d=2, mode='near'):
    f = {'near': lambda z: round(z), 'down': lambda z: math.floor(z + 1e-9), 'up': lambda z: math.ceil(z - 1e-9)}[mode]
    return group('%.*f' % (d, f(x * 10 ** d) / 10 ** d))


def plain(s):
    """The same number for Word and plain text."""
    s = re.sub(r'\\times10\^\{([^}]*)\}', lambda m: '×10' + m[1].translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')), s)
    return s.replace('$', '').replace('\\,', ' ')


def bold(s):
    return r'{\boldmath%s}' % s if s.startswith('$') else r'\textbf{%s}' % s


# ---------------------------------------------------------------- groups of numbers
def e1():
    cells = [c for k in 'PWS' for H in (.55, .75, .95) for c in J(RES, f'E1_{k}_H{H:.2f}.json')['cells']]
    assert len(cells) == 648 and all(c['viol_L'] + c['viol_Ld'] + c['viol_U'] == 0 for c in cells)
    N['e1.n'] = '$64\\,800$'
    gap = min(min(-c['max_Ld_minus_exact'], -c['max_exact_minus_U']) for c in cells)
    assert gap > 0
    N['e1.mingap'] = sig(gap, 2, 'down')
    c = next(c for c in cells if c['kind'] == 'W' and c['H'] == .75 and c['f'] == .03 and c['mode'] == 'none' and c['n'] == 256)
    N['e1.trace258'], N['e1.dir258'] = sig(c['gap_U0']['median']), sig(c['gap_U']['median'], 2)
    lo = [c for c in cells if c['rho'] <= 10]
    r = np.array([c['gap_U']['median'] / c['gap_Ld']['median'] for c in lo])
    N['e1.nrho10'], N['e1.ratmed'], N['e1.ratmax'] = str(len(lo)), fix(np.median(r)), fix(r.max(), 2, 'up')
    t = np.array([c['gap_U0']['median'] for c in lo])
    N['e1.trmed'], N['e1.trmax'] = sig(np.median(t), 2), sig(t.max(), 3)
    N['e1.wrho'] = fix(np.median([c['width']['median'] / c['rho'] for c in cells]))
    N['e1.wmed'] = '$' + fix(np.median([c['err_W']['median'] / c['rho'] for c in lo])) + '$'
    first, none = [], []
    for k in 'PWS':
        for H in (.55, .75, .95):
            for f in (.1, .03, .01):
                for mode in ('none', 'gauss', 'reml'):
                    s = sorted((c for c in cells if (c['kind'], c['H'], c['f'], c['mode']) == (k, H, f, mode) and c['rho'] <= 1), key=lambda c: c['D'])
                    (first.append(s[0]) if s else none.append((k, H)))
    assert len(first) + len(none) == 81 and set(none) == {('P', .55), ('P', .75)}
    N['e1.nset1'], N['e1.nset0'] = str(len(first)), str(len(none))
    N['e1.g1med'] = fix(max(c['gap_Ld']['median'] for c in first), 2, 'up')
    N['e1.g1q95'] = fix(max(c['gap_Ld']['q95'] for c in first), 2, 'up')
    rows = []
    for k, nm in (('P', 'points'), ('W', 'windows'), ('S', 'kernels')):
        for H in (.55, .75, .95):
            cc = [c for c in cells if c['kind'] == k and c['H'] == H]
            fi = [c for c in first if c['kind'] == k and c['H'] == H]
            D = sorted(c['D'] for c in fi)
            rows.append(' & '.join([nm if H == .55 else '', f'{H:.2f}', sig(min(-c['max_Ld_minus_exact'] for c in cc), 2, 'down'),
                                    sig(min(-c['max_exact_minus_U'] for c in cc), 2, 'down'), fix(np.median([c['width']['median'] / c['rho'] for c in cc])),
                                    f'{len(fi)}/9', fix(max(c['gap_Ld']['median'] for c in fi)) if fi else '--',
                                    ('--' if not D else str(D[0]) if D[0] == D[-1] else f'{D[0]}--{D[-1]}')]) + r'\\')
    N['TABLE.S.e1'] = '\n'.join(rows)


def rk():
    cl, ws, p, maxw = [], [], [], 0
    for k, nm in (('P', 'points'), ('W', 'windows'), ('S', 'kernels')):
        for H in (.55, .75, .95):
            m = J(REF, f'rank_{k}_H{H:.2f}.json')['methods']
            assert all(v['violations'] == 0 for v in m.values())
            cg = lambda r: min(v['width'] for q, v in m.items() if q.startswith(f'CGIP_{r}_'))
            a, b = [m['CF_enriched_256']['width'], m['IP_256']['width'], cg(256)], [m['CF_enriched_1016' if k == 'S' else 'CF_level_1016_s1']['width'], m['IP_1016']['width'], cg(1016)]
            for q in (a, b):
                assert q[0] < q[1]
                (p.append(q[0] / q[2]) if k == 'P' else ws.append(q[2] / q[0]))
            if k != 'P':
                maxw = max(maxw, b[0])
            f = lambda q: [bold(sig(v)) if v == min(q) else sig(v) for v in q]
            cl.append(('\\addlinespace[2pt]\n' if H == .55 and k != 'P' else '') + ' & '.join([nm if H == .55 else '', f'{H:.2f}'] + f(a) + f(b)) + r'\\')
            if (k, H) == ('W', .75):
                W75 = m
                for r, q in ((256, a), (1016, b)):
                    N[f'rk.W75.cf{r}'], N[f'rk.W75.ip{r}'], N[f'rk.W75.cg{r}'] = (sig(v) for v in q)
                    N[f'rk.W75.f{r}'] = sig(q[2] / q[0], 2)
                N['rk.W75.rho256'], N['rk.W75.rho1016'] = sig(m['CF_enriched_256']['rho'], 2), sig(m['CF_level_1016_s1']['rho'], 2)
    assert min(ws) > 1 and min(p) > 1
    N['rk.ws.min'], N['rk.ws.max'] = sig(min(ws), 2, 'down'), sig(max(ws), 2, 'down')
    N['rk.p.min'], N['rk.p.max'] = fix(min(p), 1, 'down'), fix(max(p), 1, 'up')
    N['rk.W75.cf254'] = sig(W75['CF_level_254_s1']['width'])
    N['rk.ws.maxw'] = fix(maxw, 3, 'up')
    N['TABLE.classes'] = '\n'.join(cl)
    return W75


def tm(W75):
    d = J(REF, 'timing_methods.json')
    t = d['times']
    assert d['guard']['largest_accepted_drift'] <= .25
    g = lambda x: fix(x, 2) if x >= .1 else sig(x, 2)
    N['tm.dK'], N['tm.dF'] = g(t['dense_K']), g(t['dense_factor'])
    N['tm.cf256s'], N['tm.cf256e'] = g(t['CF_256_setup']), g(t['CF_256_eval'])
    N['tm.all256'], N['tm.w256'] = g(t['ALL_256_setup'] + t['ALL_256_eval']), sig(d['width_first_data_set']['ALL_256'], 2)
    assert d['width_first_data_set']['ALL_256'] < d['width_first_data_set']['CF_256']
    N['tm.all1016s'], N['tm.all1016e'] = g(t['ALL_1016_setup']), g(t['ALL_1016_eval'])
    assert .8 < (t['ALL_1016_setup'] + t['ALL_1016_eval']) / (t['dense_K'] + t['dense_factor']) < 1.25          # 'as much as one dense evaluation'
    assert all(t[f'IP_{r}_setup'] + t[f'IP_{r}_eval'] < t[f'{c}_{r}_setup'] + t[f'{c}_{r}_eval'] for c, r in (('CF', 256), ('ALL', 1016)))
    N['tm.ip256s'], N['tm.ip256e'] = g(t['IP_256_setup']), g(t['IP_256_eval'])
    tt = lambda a, b: g(a + b)
    cg = lambda r: min((v for q, v in W75.items() if q.startswith(f'CGIP_{r}_')), key=lambda v: v['width'])
    z = lambda x: sig(x) if x >= 1e-3 else fix(x, 5)                          # 0.00089 is narrower than 8.90 x 10^-4
    s3 = lambda v, b=False: ' & '.join([z(v['gap_L']), z(v['gap_U']), bold(sig(v['width'])) if b else sig(v['width'])])
    dn = tt(t['dense_K'], t['dense_factor'])
    row = lambda nm, pr, a, ta, b, tb, bb=False: f'{nm} & {pr} & {s3(a, bb)} & {ta} & {s3(b, bb)} & {tb}' + r'\\'
    N['TABLE.cmp'] = '\n'.join([
        row('CovFourier', 'no', W75['CF_enriched_256'], tt(t['CF_256_setup'], t['CF_256_eval']), W75['CF_level_1016_s1'], tt(t['ALL_1016_setup'], t['ALL_1016_eval']), True),
        row('Uniform inducing points', 'no', W75['IP_256'], tt(t['IP_256_setup'], t['IP_256_eval']), W75['IP_1016'], tt(t['IP_1016_setup'], t['IP_1016_eval'])),
        row('CG, IP preconditioner', 'yes', cg(256), tt(t['dense_K'] + t['IP_256_setup'], t['CGIP_256_eval']), cg(1016), tt(t['dense_K'] + t['IP_1016_setup'], t['CGIP_1016_eval'])),
        r'\addlinespace[2pt]', f'Dense Cholesky (exact) & yes & 0 & 0 & 0 & {dn} & 0 & 0 & 0 & {dn}' + r'\\'])
    q = lambda nm, a, b: f"{nm} & {g(a[0])} & {g(a[1])} & {g(b[0])} & {g(b[1])}" + r'\\'
    e = lambda k, x=0.: (x + t[k + '_setup'], t[k + '_eval'])
    cgt = lambda r: (t['dense_K'] + t[f'IP_{r}_setup'], t[f'CGIP_{r}_eval'])
    N['TABLE.S.split'] = '\n'.join([q('CovFourier', e('CF_256'), e('ALL_1016')), q('Uniform inducing points', e('IP_256'), e('IP_1016')),
                                    q('CG, IP preconditioner', cgt(256), cgt(1016)), q('Dense Cholesky', (t['dense_K'], t['dense_factor']), (t['dense_K'], t['dense_factor']))])


def sc():
    d = J(REF, 'timing_scaling.json')
    assert d['guard']['largest_accepted_drift'] <= .25
    r = d['rows'][-1]
    assert r['m'] == 32000
    t = r['times']
    N['sc.all32'], N['sc.ip32'], N['sc.cg32'] = sig(t['ALL_1024']), sig(t['IP_1024']), sig(t['CGIP_258'])
    N['sc.wall32'], N['sc.wip32'], N['sc.wcg32'] = sig(r['width_ALL_1024']), sig(r['width_IP_1024']), sig(r['width_CGIP_258'])
    q = next(q for q in d['rows'] if q['m'] == 8000)['times']
    assert q['dense'] > 2 * q['ALL_1024']
    N['sc.all8'], N['sc.dense8'], N['sc.f8'] = sig(q['ALL_1024'], 2), sig(q['dense'], 2), fix(q['dense'] / q['ALL_1024'], 1, 'down')
    out = []
    for r in d['rows']:
        t = r['times']
        assert t['IP_258'] < t['CF_258'] and t['IP_1024'] < t['ALL_1024'] and r['width_ALL_1024'] < r['width_CF_258'] < r['width_CGIP_258'] < r['width_IP_258']
        out.append(' & '.join([group(str(r['m'])), sig(r['width_CF_258']), sig(t['CF_258']), sig(r['width_ALL_1024']), sig(t['ALL_1024']),
                               sig(r['width_IP_258']), sig(t['IP_258']), sig(r['width_IP_1024']), sig(t['IP_1024']),
                               sig(r['width_CGIP_258']), sig(t['CGIP_258']), sig(t['dense']) if 'dense' in t else '--']) + r'\\')
    N['TABLE.S.scaling'] = '\n'.join(out)
    k = J(REF, 'scaling_check.json')['rows']                                 # 'No interval was violated ... m <= 8000'
    assert [r['m'] for r in k] == [2000, 4000, 8000] and all(min(v) > 0 for r in k for v in r.values() if isinstance(v, list))


def e13():
    out = []
    for k, nm in (('P', 'points'), ('W', 'windows'), ('S', 'kernels')):
        for H in (.55, .75, .95):
            d = J(ADD, 'comparison', 'results', f'E13_{k}_H{H:.2f}.json')
            for r in d['rows']:
                if r['rank'] not in (16, 64, 256):
                    continue
                w = lambda c: r[c]['checks'][-1]['width']['median'] if isinstance(r[c]['checks'], list) else r[c]['checks']['100']['width']['median']
                a, b = (r['CF']['width']['median'], r['IP']['width']['median']), (w('CG-IP'), w('CG-CF'))
                assert r['CF']['viol'] == 0 and a[0] < a[1]
                f = lambda q: [bold(sig(v)) if v == min(q) else sig(v) for v in q]
                out.append(('\\addlinespace[3pt]\n' if r['rank'] == 16 and H == .55 and k != 'P' else '\\addlinespace[1pt]\n' if r['rank'] == 16 and H != .55 else '')
                           + ' & '.join([nm if (H, r['rank']) == (.55, 16) else '', f'{H:.2f}' if r['rank'] == 16 else '', str(r['rank'])] + f(a) + f(b)
                                        + [sig(r['FITC']['err']['median'])]) + r'\\')
                if (k, H, r['rank']) == ('W', .75, 256):
                    N['e13.fitc256'], N['e13.cgcf256'] = sig(r['FITC']['err']['median'], 2), sig(b[1], 2)
                    assert r['FITC']['err']['median'] < min(r['CF']['gap_L']['median'], r['CF']['gap_U']['median'])
    N['TABLE.S.e13'] = '\n'.join(out)


def idea():
    d = J(REF, 'idea.json')
    r = {q['D']: q for q in d['rank_rows']}
    top = max(r)
    for q in r.values():
        assert q['L'] < d['exact'] < q['U'] and q['IP_L'] < d['exact'] < q['IP_U']
    N['id.w254'], N['id.w1016'], N['id.ip1016'] = sig(r[254]['U'] - r[254]['L'], 2), sig(r[top]['U'] - r[top]['L'], 2), sig(r[top]['IP_U'] - r[top]['IP_L'])
    assert top == 1016 and [s['level'] for s in d['steps']] == [127, 254, 508, 1016]
    for i, s in enumerate(d['steps']):
        N[f'id.k{i}'] = str(len(s['alive']))
    hx = d['H_grid'][int(np.argmax(d['exact_profile']))]
    assert abs(hx - .75) < 1e-9 and [round(v, 2) for v in d['steps'][-1]['alive']] == [.75]


def lh():
    d = J(REF, 'learn_hurst.json')
    c = d['cells']
    assert d['violations'] == 0 and all(q['coverage'] == 1 for q in c)
    N['lh.nev'] = '$' + group(str(d['evaluations'])) + '$'
    for q, t in zip(c, ('60', '75', '90')):
        N['lh.s' + t], N['lh.h' + t] = str(q['singletons']), str(q['half_excluded'])
    N['lh.maxsize'] = {1: 'one', 2: 'two', 3: 'three', 4: 'four'}.get(max(q['enclosure_size_max'] for q in c), str(max(q['enclosure_size_max'] for q in c)))
    N['lh.eq'] = str(sum(q['L_maximiser_equals_exact'] for q in c))
    N['TABLE.S.learn'] = '\n'.join(' & '.join([f"{q['H_true']:.2f}", '100\\%', str(q['singletons']), str(q['enclosure_size_max']), str(q['L_maximiser_equals_exact']), str(q['half_excluded'])]) + r'\\' for q in c)


def st():
    d = J(REF, 'streaming.json')
    r = d['rows'][-1]
    assert r['m'] == 1000000 and d['guard']['largest_accepted_drift'] <= .25
    N['st.min'], N['st.gib'], N['st.rho'] = fix(r['total_s'] / 60, 1), fix(r['peak_GiB'], 2), sig(r['rho'], 2)
    N['st.wmin'], N['st.wmax'] = sig(min(r['width'])), sig(max(r['width']))
    N['st.perobs'] = sig(np.median(r['width']) / 1e6, 2)
    N['st.trace'] = sig(np.median(r['width_simple']), 2)
    q = next(q for q in J(RES, 'E6_scale.json')['rows'] if q['m'] == 1000000 and q['D'] == 258)              # the same paths
    N['st.fac'] = sig(np.median(np.array(q['U']) - np.array(q['Ld'])) / np.median(r['width']), 1)
    N['TABLE.S.stream'] = '\n'.join(' & '.join([group(str(q['m'])), sig(q['rho'], 2), sig(np.median(q['width'])), sig(np.median(q['width_simple'])), sig(q['pass1_s']), sig(q['pass2_s']), sig(q['total_s']), fix(q['peak_GiB'], 2)]) + r'\\' for q in d['rows'])


def cam():
    s, l, old = J(REF, 'camera_short.json'), J(REF, 'camera_long.json'), J(ADD, 'application', 'camera_results.json')
    row = lambda d, c, k: next(r for r in d['rows'] if r['candidates'] == c and r['steps'] == k)
    b, o = row(s, 'both', 1)['resolved_cumulative'], row(s, 'exact_brownian', 1)['resolved_cumulative']
    assert s['levels'] == [32, 64, 128, 252, 504]
    N['cam.both.128'], N['cam.both.504'] = str(b[2]), str(b[4])
    assert b[4] == 397 and o[4] == 400
    N['cam.open'], N['cam.med'] = fix(row(s, 'both', 1)['open_max_abs_difference'], 2, 'up'), fix(s['median_abs_difference'], 1)
    assert sum(r['wrong_certified'] for r in old['rows']) == 0
    cnt = lambda me: [sum(r['resolved_persistent'] + r['resolved_brownian'] for r in old['rows'] if r['method'] == me and r['D'] == D) for D in (32, 64, 128)]
    N['cam.old.both.128'] = str(cnt('CF_directional')[2])
    f = lambda nm, v, bo=False: ' & '.join([nm] + [(bold(str(x)) if bo and x else str(x)) for x in v] + ['--'] * (5 - len(v))) + r'\\'
    N['TABLE.camera'] = '\n'.join([
        r'\multicolumn{6}{@{}l}{\emph{Both candidate scores bounded, no products by $K$}}\\',
        f('IP, trace, difference', cnt('IP_trace')), f('CovFourier, difference', cnt('CF_directional')), f('CovFourier, direct', b, True),
        r'\addlinespace[3pt]', r'\multicolumn{6}{@{}l}{\emph{Exact Brownian score, no products by $K$}}\\',
        f('IP, trace, difference', cnt('IP_trace_exact_Brownian')), f('CovFourier, difference', cnt('CF_directional_exact_Brownian')), f('CovFourier, direct', o, True),
        r'\addlinespace[3pt]', r'\multicolumn{6}{@{}l}{\emph{Exact Brownian score, products by $K$ available}}\\',
        f('IP, exact residual, difference', cnt('IP_kernel_product_exact_Brownian'))])
    lb, lo = row(l, 'both', 1), row(l, 'exact_brownian', 1)
    N['cam.long.both'] = {0: 'none', 1: 'one'}.get(lb['resolved_cumulative'][-1], str(lb['resolved_cumulative'][-1]))
    N['cam.long.one'], N['cam.long.w'], N['cam.long.med'] = str(lo['resolved_cumulative'][-1]), sig(lb['median_width'][-1]), fix(l['median_abs_difference'], 1)


def riv():
    d = J(REF, 'rivers.json')
    r = {q['H']: q for q in d['rows']}
    kept = [h for h in r if r[h]['U'] >= max(q['L'] for q in r.values())]
    assert kept == [.95, .96] and len(r) == 18
    m = r[.95]['L'] - r[.5]['U']
    N['riv.margin1'], N['riv.margin'] = fix(m, 1, 'down'), fix(m, 0, 'down')
    assert max(r, key=lambda h: r[h]['exact']) == .95
    N['riv.exact'], N['riv.held'] = fix(r[.95]['exact'] - r[.5]['exact'], 1), fix(r[.95]['heldout'] - r[.5]['heldout'], 1)
    z = d['zero_noise']
    assert z['H_hat'] == .95
    N['riv.zero'] = fix(z['train_margin_vs_half'], 1)
    b = d['basins']
    assert all(.5 not in v['enclosure'] and len(v['enclosure']) <= 2 and min(v['enclosure']) >= .85 and max(v['enclosure']) <= .98 for v in b.values())
    N['riv.bmin'] = fix(min(v['margin_vs_half'] for v in b.values()), 0, 'down')
    old = J(RES, 'E7c_per_basin_centre_train.json')['per_basin']
    fe = lambda e: r'$\{' + ', '.join(f'{h:.2f}' for h in e) + r'\}$'
    N['TABLE.S.basins'] = '\n'.join(' & '.join([g, f"$[{old[g]['enclosure'][0]:.2f},{old[g]['enclosure'][1]:.2f}]$", fe(b[g]['enclosure']), fix(b[g]['margin_vs_half'], 0, 'down')]) + r'\\' for g in sorted(b))
    return m, r[.95]['heldout'] - r[.5]['heldout']


def bore(rv):
    P = {h: J(REF, f'per_site_H{h}.json') for h in HS6}
    for fl, s in (('0.003', ''), ('0.0001', '4')):
        for k in ('train', 'heldout'):
            v = [P[h][fl][k] for h in HS6]
            assert v == sorted(v, reverse=True)
            N[f'ps.{k[:2] if k == "train" else "he"}{s}'] = fix(v[0] - v[1], 1, 'down')
    B = {h: J(REF, f'boreholes_H{h}.json') for h in HS6}
    G = {h: J(REF, f'boreholes_grid_H{h}.json') for h in HS6[1:]}
    assert all(G[h][k]['undecided'] == 0 for h in G for k in ('train', 'all')) and all(G[h]['points'] == 21607 for h in G)
    # the grid bounds were computed without rounding allowance: their margins must exceed it by a wide factor (grid: sigma_T <= 32 768 K)
    fp = max(v['rounding'] for b in B.values() for v in b.values() if isinstance(v, dict) and 'rounding' in v and v['sigma_T'] <= 32768)
    assert min(G[h][k]['smallest_margin'] for h in G for k in ('train', 'all')) > 100 * fp
    ref = np.maximum.accumulate([q['L'] for q in B[.5]['curve_all']])
    for h in HS6[1:]:
        assert np.all(np.maximum.accumulate([q['U'] for q in B[h]['curve_all']]) < ref)
        assert np.all(np.maximum.accumulate([q[1] for q in B[h]['curve_train']]) < np.maximum.accumulate([q[1] for q in B[.5]['curve_train']]))
    iv = lambda h, k: (B[h][k]['L'], B[h][k]['U'])
    mg = lambda k: iv(.5, k)[0] - max(iv(h, k)[1] for h in HS6[1:])
    N['jt.wmax'] = fix(max(iv(h, 'train_free')[1] - iv(h, 'train_free')[0] for h in HS6), 2, 'up')
    N['jt.rho.new'] = sig(max(B[h]['train_free']['rho'] for h in HS6), 2, 'up')
    N['jt.sT.lo'] = group(str(int(round(B[.5]['train_free']['sigma_T'], -2))))
    e = J(ADD, 'checks', 'E14_grid_summary.json')['grids']
    w = [v['width_at_fit'] for v in e['ext_T_e']['train']['rows'].values()]
    N['jt.old.min'], N['jt.old.max'] = fix(min(w), 0), fix(max(w), 0)
    N['jt.tr8'], N['jt.trf'] = fix(mg('train_8'), 1, 'down'), fix(mg('train_free'), 1, 'down')
    N['jt.he32'] = fix(mg('heldout_32'), 1, 'down')
    assert all(B[h]['interior'][k] for h in HS6 for k in ('train', 'all'))                                   # no unrestricted fit lies on a search limit
    N['jt.sT.hi'] = group(str(int(round(B[.95]['train_free']['sigma_T'], -3))))
    hf = [iv(h, 'heldout_free') for h in HS6]
    assert [q[0] for q in hf] == sorted(q[0] for q in hf)                                                    # increases with H
    N['jt.hefspread'], N['jt.hefhalf'] = fix(max(q[1] for q in hf) - min(q[0] for q in hf), 1, 'up'), fix(hf[-1][0] - hf[0][1], 1, 'down')
    he8 = [iv(h, 'heldout_8')[0] for h in HS6]
    N['jt.he8spread'] = fix(max(he8[:4]) - min(he8[:4]), 1, 'up')
    assert he8[0] == max(he8) and iv(.95, 'heldout_free')[0] == max(iv(h, 'heldout_free')[0] for h in HS6)
    best = lambda k: max(HS6, key=lambda h: iv(h, k)[0])
    diff = lambda k: iv(best(k), k)[0] - max(iv(h, k)[1] for h in HS6 if h != best(k))
    rows = [f"Rivers, ten basins & 100/70 blocks & 0.95 & {fix(rv[0], 1, 'down')} & -- & {fix(rv[1], 1)} & 0.95" + r'\\', r'\addlinespace[2pt]',
            f"Boreholes, one history per site & 345/345 sites & 0.50 & {N['ps.tr']} & -- & {N['ps.he']} & 0.50" + r'\\']
    for k, nm in (('8', r'\quad $\sigma_T\le8$~K'), ('32', r'\quad $\sigma_T\le32$~K'), ('free', r'\quad unrestricted $\sigma_T$')):
        assert best('train_' + k) == .5 and best('all_' + k) == .5
        rows.append(f"{nm} & 345/345 sites & 0.50 & {fix(diff('train_' + k), 1, 'down')} & {fix(diff('all_' + k), 1, 'down')} & {fix(diff('heldout_' + k), 1 if diff('heldout_' + k) > 1 else 2, 'down')} & {best('heldout_' + k):.2f}" + r'\\')
    rows.insert(3, r'Boreholes, one shared history\\')
    N['TABLE.real'] = '\n'.join(rows)
    out = []
    for h in HS6:
        f = lambda k: fix(iv(h, k)[0], 2, 'down')
        out.append(' & '.join([f'{h:.2f}'] + [f(a + b) for a in ('train_', 'all_', 'heldout_') for b in ('8', '32', 'free')] + [group(str(int(round(B[h]['train_free']['sigma_T']))))]) + r'\\')
    N['TABLE.S.joint'] = '\n'.join(out)
    N['jt.wall'] = fix(max(iv(h, k)[1] - iv(h, k)[0] for h in HS6 for k in ('train_8', 'train_32', 'train_free', 'all_8', 'all_32', 'all_free', 'heldout_8', 'heldout_32', 'heldout_free')), 2, 'up')
    N['TABLE.S.persite'] = '\n'.join(' & '.join([f'{h:.2f}'] + [fix(P[h][fl][k], 1) for fl in ('0.003', '0.0001') for k in ('train', 'heldout')] + [fix(P[h][fl]['sigma_T'], 1) for fl in ('0.003', '0.0001')]) + r'\\' for h in HS6)
    dc = J(REF, 'boreholes_dense_check.json')['rows']
    assert len(dc) == 15 and all(q['L'] <= q['gram'] <= q['U'] for q in dc)
    dq = lambda s: max(abs(q['quadrature'] - q['gram']) for q in dc if s(q['sigma_T']))
    N['jt.quad'], N['jt.quadhi'] = sig(dq(lambda s: s <= 512), 1, 'up'), sig(dq(lambda s: s > 512), 1, 'up')
    N['jt.dense.w'] = sig(max(q['U'] - q['L'] for q in dc), 2, 'up')


# ---------------------------------------------------------------- tables of the supplement and numbers typed in the text
CLS = (('P', 'points'), ('W', 'windows'), ('S', 'kernels'))
near = lambda x, shown, unit: abs(x - shown) <= 0.5000001 * unit


def pw(x):
    """Two significant digits, always as a power of ten below 0.1 (signed excesses)."""
    if abs(x) >= 0.1:
        return '$' + fix(x) + '$'
    e = math.floor(math.log10(abs(x)))
    return r'$%.1f\times10^{%d}$' % (x / 10.0 ** e, e)


def e3():
    out, ratio, both, start, late = [], [], {'P': 0, 'W': 0, 'S': 0}, [], []
    n = 0
    for k, nm in CLS:
        for H in (.55, .75, .95):
            d = J(RES, f'E3_{k}_H{H:.2f}.json')
            c = {(q['m'], q['eps']): q for q in d['cells']}
            row = [nm if H == .55 else '', f'{H:.2f}']
            for m in (1000, 10000, 100000):
                for e in (1.0, 1e-2, 1e-4):
                    q = c.get((m, e))
                    if q is None:
                        row.append('')
                        continue
                    n += 1
                    a, b = q.get('D_meas'), q.get('D_pred')
                    if a is None or b is None or not math.isfinite(a) or a > 1026:
                        row.append('$>1026$')
                    else:
                        row.append(f'{a:.0f}/{b:.0f}')
                    if q.get('ratio_D') and math.isfinite(q['ratio_D']) and a <= 1026 and b <= 1026:
                        ratio.append(q['ratio_D'])
                        both[k] += 1
            out.append(' & '.join(row) + r'\\')
            for m in d['sum_e2']:
                r = np.array(d['sum_e2'][m]) / np.array(d['sum_T'][m])
                start.append(r[0])
                late.append(r[d['ngrid'].index(90)])
    assert n == 63 and len(ratio) == 28 and near(min(ratio), .99, .01) and near(max(ratio), 1.20, .01) and 27 - both['P'] == 25
    assert near(min(start), .34, .01) and near(max(start), .83, .01) and near(min(late), .95, .01) and near(max(late), .99, .01)
    N['TABLE.S.e3'] = '\n'.join(out)


def e4():
    reg, nl, win, opt, better, eig = [], [], 0, [], 0, {'P': [], 'W': []}
    for k, nm in CLS:
        for H in (.55, .75, .95):
            R = {r['rank']: r['methods'] for r in J(RES, f'E4_{k}_H{H:.2f}.json')['rows']}
            g = lambda D, m, q='gap_Ld': R[D][m][q]['median']
            for D in R:
                win += g(D, 'CF') < g(D, 'IP-VFE')
                better += abs(g(D, 'CF', 'd_nlpd_vs_exact')) < abs(g(D, 'IP-VFE', 'd_nlpd_vs_exact'))
                if 'IP-opt' in R[D]:
                    opt.append(g(D, 'CF') / g(D, 'IP-opt'))
                if k in eig:
                    eig[k].append(g(D, 'CF') / g(D, 'ORACLE'))
            f = lambda q: [bold(sig(v)) if v == min(q) else sig(v) for v in q]
            row = f([g(16, m) for m in ('CF', 'IP-VFE', 'IP-opt')]) + f([g(64, m) for m in ('CF', 'IP-VFE')]) + f([g(256, m) for m in ('CF', 'IP-VFE')])
            row += [sig(g(256, 'ORACLE'), 2)] + f([g(256, 'CF', 'gap_U'), g(256, 'IP-VFE', 'gap_U0')])
            reg.append(('\\addlinespace[2pt]\n' if H == .55 and k != 'P' else '') + ' & '.join([nm if H == .55 else '', f'{H:.2f}'] + row) + r'\\')
            nl.append(' & '.join([nm if H == .55 else '', f'{H:.2f}'] + [pw(g(D, m, 'd_nlpd_vs_exact')) for D in (16, 64, 256) for m in ('CF', 'IP-VFE')]) + r'\\')
            m = J(REF, f'rank_{k}_H{H}.json')['methods']['CF_enriched_256']                     # the stored study agrees with the current engine
            assert abs(m['gap_L'] / g(256, 'CF') - 1) < 2e-2 and abs(m['gap_U'] / g(256, 'CF', 'gap_U') - 1) < 5e-2, (k, H, m, g(256, 'CF', 'gap_U'))
    lose = [v for v in opt if v > 1]
    assert win == 62 and len(opt) == 24 and len(lose) == 4 and better == 57
    assert 1.005 <= min(lose) and max(lose) < 1.055, lose
    assert 1.51 < max(eig['P']) <= 1.52 and 3.66 < max(eig['W']) <= 3.67, (max(eig['P']), max(eig['W']))
    N['TABLE.S.regime'], N['TABLE.S.nlpd'] = '\n'.join(reg), '\n'.join(nl)


def e5():
    c, out = J(RES, 'E5_learn_hurst.json')['cells'], []
    for q in c:
        for b in ('CF', 'IP'):
            for D in (16, 64, 256):
                r = q[f'{b}{D}']
                first = (b, D) == ('CF', 16)
                out.append(('\\addlinespace[2pt]\n' if first and q['H_true'] > .6 else '') + ' & '.join(
                    [f"{q['H_true']:.2f}" if first else '', b, str(D), pw(r['dH_vs_exact']['median']), pw(r['dH_vs_exact']['q95']), f"{r['abs_dH_le_0.005']:.2f}", f"{r['tau_ratio']['median']:.3f}"]) + r'\\')
    med = lambda b: [q[b]['dH_vs_exact']['median'] for q in c]
    assert all(near(a, s, u) for a, s, u in zip(med('CF256') + med('IP256'), (.018, .003, .0004, .25, .088, .0095), (.001, .001, .0001, .01, .001, .0001)))
    N['TABLE.S.e5'] = '\n'.join(out)
    d = J(RES, 'E5c_enclosure.json')
    assert d['violations_L_U']['256'] == [0, 0]
    N['TABLE.S.e5c'] = '\n'.join(' & '.join([f"{q['H_true']:.2f}"] + [f"{q['D256']['enclosure_width'][z]:.2f}" for z in ('median', 'q95')] + ['%.0f\\%%' % (100 * q['D256'][z]) for z in ('coverage', 'H_half_excluded')]) + r'\\' for q in d['cells'])
    assert [round(q['D256']['enclosure_width']['median'], 2) for q in d['cells']] == [.19, .09, .02] and all(q['D256']['coverage'] == 1 for q in d['cells'])


def e6():
    rows, out = J(RES, 'E6_scale.json')['rows'], []
    for r in rows:
        w, w0 = (np.median(np.array(r[a]) - np.array(r['Ld'])) for a in ('U', 'U0'))
        out.append(' & '.join([group(str(r['m'])) if r['n'] == 64 else '', str(r['D']), sig(r['rho']), sig(w), sig(w0, 2)]) + r'\\')
        if r['m'] == 1000000 and r['D'] == 258:
            w = np.array(r['U']) - np.array(r['Ld'])
            assert near(w.min(), 123, 1) and near(w.max(), 136, 1), w
    N['TABLE.S.e6'] = '\n'.join(out)


def e7():
    nm = {'centre_train': 'training climatology, centring and scaling (main analysis)', 'main': 'climatology of all years, centring within blocks', 'clim_train': 'training climatology, centring within blocks',
          'trend': 'linear trend removed in each block', 'noise_fixed': r'noise ratio fixed at $\kappa=10^{-6}$', 'L365': 'blocks of 365 days', 'L1460': 'blocks of 1460 days'}
    d, out = J(RES, 'E7_real_rivers.json')['runs'], []
    assert set(d) == set(nm)
    for k in nm:
        s = d[k]['summary']
        assert .9 <= s['H_hat_train'] <= .95 and s['delta_test_vs_half'] > 1000
        out.append(' & '.join([nm[k], f"{d[k]['n_train']}/{d[k]['n_blocks'] - d[k]['n_train']}", f"{s['H_hat_train']:.2f}", fix(s['delta_train_vs_half'], 0), fix(s['delta_test_vs_half'], 0)]) + r'\\')
    N['TABLE.S.variants'] = '\n'.join(out)


def e10():
    d, out = J(RES, 'E10_stress.json'), []
    assert all(r['viol'] == 0 for r in d['rows'])
    name = lambda c: r'windows, $\tau=0.001\,\mathrm{sd}$' if 'small noise' in c else 'increments' if 'ncrement' in c else 'windows'
    v = {}
    for r in d['rows']:
        v[name(r['case'])[:9], r['H'], r['D']] = r
        out.append(' & '.join([name(r['case']), f"{r['H']:.2f}", str(r['D']), sig(r['rho'], 2), sig(r['gap_Ld']['median'], 2), sig(r['gap_U']['median'], 2)]) + r'\\')
    g = lambda *k: (v[k]['rho'], v[k]['gap_Ld']['median'], v[k]['gap_U']['median'])
    a, b, c, e = g('windows, ', .75, 1026), g('windows', .51, 258), g('windows', .99, 66), g('increment', .75, 1026)
    assert near(a[0], .68, .01) and max(a[1:]) < 1.2 and max(g('windows, ', .75, 258)[1:]) > 5
    assert near(b[0], 2.2, .1) and max(b[1:]) < 1.2 and max(g('windows', .51, 66)[1:]) > 5
    assert near(c[0], .08, .01) and max(c[1:]) < 1.2 and max(g('windows', .99, 18)[1:]) > 3
    assert near(e[0], 382, 1) and near(e[1], 171, 1)
    assert all(q['dH']['median'] == 0 and max(abs(q['dH']['max']), abs(q['dH']['min'])) < .0301 for q in d['learning'])
    N['TABLE.S.e10'] = '\n'.join(out)


def typed():
    """Numbers written in the text as digits."""
    q = J(RES, 'E11_precision.json')
    assert max(v['max_rel'] for v in q['kummer'].values()) <= 1.3e-14 and max(max(v['points_max_abs'], v['boxes_max_abs']) for v in q['moments'].values()) <= 9.45e-15
    assert max(z for v in q['orthonormality'].values() for z in v.values()) <= 3.15e-15
    assert max(v['max_abs_diff'] for v in q['exact_two_algorithms']) < 2.3e-7 and max(v['cond'] for v in q['exact_two_algorithms']) < 2.05e7
    N['e11.terms'] = sig(max(abs(v) for z in q['bracket_terms'] for k, v in z.items() if 'minus' in k), 2, 'up')
    o = next(v for v in J(ADD, 'orthogonality.json') if v['H'] == .75)
    assert near(o['initial'], 1.05e-11, 1e-13) and near(o['corrected'], 5.35e-17, 1e-19)
    f = J(ADD, 'comparison', 'results', 'CG_floor_check.json')
    assert near(f['determinant_penalty'], 48.67, .01)
    N['cg.floor'], N['cg.gain'] = '%.4f' % f['determinant_penalty'], sig(f['maximum_further_gain'], 2, 'up')


def ms():
    d = J(REF, 'timing_moments.json')
    m = d['rows']
    assert d['guard']['largest_accepted_drift'] <= .25 and [r['m'] for r in m] == [2000, 16000]
    for r, t in zip(m, ('2', '16')):
        N['ms.d' + t], N['ms.f' + t], N['ms.x' + t] = sig(r['direct_s']), sig(r['fast_s'], 2), sig(r['speedup'])
    N['ms.diff'] = sig(max(r['max_abs_moment_diff'] for r in m), 2, 'up')


def attempt(f, *a):
    try:
        return f(*a)
    except (FileNotFoundError, AssertionError) as e:
        if not DRAFT:
            raise
        print('draft:', f.__name__, 'missing ' + os.path.basename(e.filename) if isinstance(e, FileNotFoundError) else 'failed a check')


def labels():
    """Numbers of the labels of both documents, read from the .aux files, or from labels.json where LaTeX has not run."""
    store = os.path.join(HERE, 'labels.json')
    new = {}
    for doc, key in (('main', 'M'), ('supplement', 'S')):
        p = os.path.join(HERE, doc + '.aux')
        if os.path.exists(p):
            for k, v in re.findall(r'\\newlabel\{([^{}]+)\}\{\{([^{}]*)\}', open(p, encoding='utf-8').read()):
                new[key + ':' + k] = v
    if new:
        json.dump(new, open(store, 'w', encoding='utf-8', newline='\n'), indent=1, sort_keys=True)
    elif os.path.exists(store):
        new = json.load(open(store, encoding='utf-8'))
    N.update(new)


def main():
    labels()
    attempt(e1)
    W75 = attempt(rk)
    for f, a in ((tm, (W75,)), (sc, ()), (e13, ()), (idea, ()), (lh, ()), (st, ()), (cam, ()), (e3, ()), (e4, ()), (e5, ()), (e6, ()), (e7, ()), (e10, ()), (typed, ()), (ms, ())):
        attempt(f, *a)
    rv = attempt(riv)
    if rv:
        attempt(bore, rv)
    used = set()
    for name in ('main', 'supplement', 'companion_note'):
        p = os.path.join(HERE, name + '.template.tex')
        if not os.path.exists(p):
            continue
        t = open(p, encoding='utf-8').read()
        keys = set(re.findall(r'<<([^<>]+)>>', t))
        used |= keys
        miss = sorted(k for k in keys if k not in N)
        if miss:
            print(name, 'missing', miss)
            assert DRAFT
        t = re.sub(r'<<([^<>]+)>>', lambda m: N.get(m[1], '??' if not m[1].startswith('TABLE') else ''), t)
        t = t.replace('$$', '')                                                # a number in mathematics inside mathematics
        open(os.path.join(HERE, name + '.tex'), 'w', encoding='utf-8', newline='\n').write(t)
    for name in ('highlights.template.txt', 'letter.template.json'):
        t = open(os.path.join(HERE, name), encoding='utf-8').read()
        keys = set(re.findall(r'<<([^<>]+)>>', t))
        assert DRAFT or keys <= set(N), keys - set(N)
        open(os.path.join(HERE, name.replace('.template', '')), 'w', encoding='utf-8', newline='\n').write(
            re.sub(r'<<([^<>]+)>>', lambda m: plain(N.get(m[1], '??')), t))
    if os.path.exists(os.path.join(HERE, 'supplement.template.tex')):
        rest = sorted(k for k in set(N) - used if k[:2] not in ('M:', 'S:'))
        assert DRAFT or not rest, rest
        if rest:
            print('unused', rest)
    json.dump({k: v for k, v in N.items() if k[:2] not in ('M:', 'S:')}, open(os.path.join(HERE, 'numbers.json'), 'w'), indent=1, sort_keys=True)
    print(len(N), 'numbers')


if __name__ == '__main__':
    main()
