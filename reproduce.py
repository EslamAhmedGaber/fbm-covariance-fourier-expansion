"""Entry point: python reproduce.py check | paper | list   (see README.md)."""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
ENV = dict(os.environ, COVFOURIER_PROJECT_ROOT=ROOT, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')

EXPERIMENTS = (                                                                # command, content, approximate time
    ('code/experiments/e1_bracket_exact.py KIND H          KIND = P W S, H = 0.55 0.75 0.95', 'E1, E2: validity and width (Figure 4)', '9 x 2-4 min'),
    ('code/experiments/e3_feature_count.py KIND H', 'E3: feature counts (Figure 3)', '9 x 10 min'),
    ('code/experiments/e4_benchmark_rank.py KIND H', 'E4: equal-rank benchmark', '9 x 2-10 min'),
    ('code/experiments/e5_learn_hurst.py, e5b_enclosure.py, e5c_enclosure.py', 'E5: learning H at small rank', '1.5 h'),
    ('code/experiments/e6_scale.py SCRATCH 0.75', 'E6: streaming at small rank, direct moments (4 GB scratch)', '80 min'),
    ('code/experiments/e7_real_rivers.py, e7c_per_basin_centre_train.py', 'E7: rivers at rank 258', '30 min'),
    ('code/experiments/e8_real_boreholes.py', 'E8: boreholes, one history per site (needs CRUTEM5)', '1 h'),
    ('code/experiments/e10_e11_e12.py E10|E11', 'stress tests, 50-digit checks of the interval terms', '3 min, 1 h'),
    ('additional_analyses/comparison/code/e13_certified_comparison.py KIND H 16,64,256', 'E13: comparison with CG bounds and FITC', '9 x 1-5 min'),
    ('additional_analyses/comparison/code/e13b_scaling.py, check_cg_floor.py', 'scaling study at rank 258 and floor of the CG width', '20 min'),
    ('additional_analyses/application/camera_prediction.py', 'camera tracks: simulation and difference bounds', '1 min'),
    ('refinement/all_moment_rank.py KIND H', 'widths at ranks 256 and 1016 (Tables 2 and 3)', '9 x 1-2 min'),
    ('refinement/idea.py part K, then merge', 'Figure 1', '5 min'),
    ('refinement/learn_hurst_full_rank.py part K 4, then merge 4', 'learning H at level 1016', '4 processes, 35 min'),
    ('refinement/camera_adaptive.py short|long', 'camera rankings by Algorithm 2 (Table 4)', '2 and 20 min'),
    ('refinement/rivers_full_rank.py', 'rivers at level 2048', '15 min'),
    ('refinement/boreholes_full_rank.py all', 'joint borehole model at rank 2048 (cache 2 GB)', '1.5 h'),
    ('refinement/boreholes_grid.py H | dense', 'upper bounds on the nuisance grid; dense check on 20 sites', '5 x 40 min, 10 min'),
    ('refinement/boreholes_per_site.py H', 'boreholes, one history per site, continuous scales', '6 x 5 min'),
    ('refinement/timing.py methods | scaling | contain | moments', 'times (idle machine)', '1, 10, 1 and 5 min'),
    ('refinement/streaming.py', 'one million windows at rank 1024 (idle machine)', '10 min'),
)


def run(*cmd, cwd=ROOT):
    return subprocess.Popen([sys.executable, '-B', *cmd], cwd=cwd, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def together(jobs):
    """Run independent checks at the same time; print the end of every log and stop on a failure."""
    t0, ps, bad = time.time(), [(j, run(*j)) for j in jobs], []
    for j, p in ps:
        out = p.communicate()[0].decode('utf-8', 'replace').strip().splitlines()
        print(('ok    ' if p.returncode == 0 else 'FAILED') + ' ' + ' '.join(j) + ('' if not out else '   ' + out[-1]))
        if p.returncode:
            print('\n'.join(out[-25:]))
            bad.append(j)
    print(f'{time.time() - t0:.0f} s')
    if bad:
        raise SystemExit(1)


def main(what):
    if what == 'list':
        for c, d, t in EXPERIMENTS:
            print(f'{d}\n    python {c}\n    time: {t}')
    elif what == 'check':
        together([('tests/test_engine.py',), ('refinement/extended.py',)]
                 + [('proofs/check_statements.py', p) for p in ('ingredients', 'spaces', 'interval', 'refined')])
        together([('manuscript/make_numbers.py',)])
    elif what == 'paper':
        together([('manuscript/make_figures.py', k) for k in '1345'])
        together([('manuscript/make_figures.py', k) for k in '67'])
        together([('manuscript/build.py',)])
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'help')
