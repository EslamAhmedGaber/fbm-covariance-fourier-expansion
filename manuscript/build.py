"""Numbers -> main.tex and supplement.tex -> one-column, two-column and supplement PDFs, and the note on the companion paper.

Usage: python build.py [--draft]       (needs a TeX distribution with elsarticle; runs pdflatex in this folder)
The date is fixed, so two builds give the same pages.
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = dict(os.environ, SOURCE_DATE_EPOCH='1798027200', FORCE_SOURCE_DATE='1', TZ='UTC')              # 23 December 2026
JOBS = {'main': ['main.tex'], 'supplement': ['supplement.tex'], 'main_two_column': ['-jobname=main_two_column', r'\def\CFtwocolumn{1}\input{main}'],
        'companion_note': ['companion_note.tex']}


def tex(job):
    return subprocess.Popen(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', *JOBS[job]], cwd=HERE, env=ENV,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def run(jobs):
    ps = {j: tex(j) for j in jobs}
    for j, p in ps.items():
        out = p.communicate()[0].decode('latin-1')
        if p.returncode:
            print(out[-3000:])
            raise SystemExit(f'{j}: pdflatex failed')


def main():
    draft = ['--draft'] if '--draft' in sys.argv else []
    numbers = lambda *a: subprocess.run([sys.executable, '-B', os.path.join(HERE, 'make_numbers.py'), *a], check=True)
    numbers('--draft')                                                         # cross-document numbers are known after the first run
    run(['main', 'supplement'])
    numbers(*draft)
    for _ in range(3):
        run(JOBS)
    bad = 0
    for j in JOBS:
        log = open(os.path.join(HERE, j + '.log'), encoding='latin-1').read().replace('\n', ' ')
        w = re.findall(r'(?:LaTeX|Package \w+|Class \w+|pdfTeX) (?:Font )?[Ww]arning.{0,160}|Overfull .{0,90}', log)
        bad += len(w)
        print(j, 'pages', re.search(r'Output written on .*?\((\d+) pages?', log)[1], 'warnings', len(w))
        for x in w[:12]:
            print('   ', x)
    raise SystemExit(1 if bad and not draft else 0)


if __name__ == '__main__':
    main()
