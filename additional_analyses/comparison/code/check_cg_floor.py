"""E13b determinant contribution and maximum possible further width reduction at 32,000 windows."""
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from e13b_scaling import C, H, F, M_IP, MS

def main():
    rng = np.random.default_rng(1313)
    count = max(MS)
    centres = rng.uniform(0.03, 0.97, count)
    widths = rng.uniform(0.005, 0.06, count)
    design = C.Boxes(np.clip(centres - widths / 2, 0, 1), np.clip(centres + widths / 2, 0, 1))
    diagonal = design.norms(H)
    tau2 = (F * np.sqrt(diagonal.mean())) ** 2
    inducing = np.arange(1, M_IP + 1, dtype=float) / M_IP
    features = C.ip_features(design, H, inducing, K_diag=diagonal)
    floor = 0.5 * np.log1p(features.e2 / tau2).sum()
    results = Path(__file__).resolve().parents[1] / 'results' / 'E13b_scaling.json'
    rows = json.loads(results.read_text())['rows']
    row = next(item for item in rows if item['m'] == count)
    cg = next(r for r in row['CG-IP']['checks'] if r['iterations'] == 2)
    width = cg['U'] - cg['L']
    print(f'{count} windows. Two-step width {width:.10f}, determinant penalty {floor:.10f}, maximum gain {width - floor:.10f} nats.')
    assert 0 <= width - floor < 0.000063
    out = results.parent / 'CG_floor_check.json'
    out.write_text(json.dumps({'m': count, 'H': H, 'M_IP': M_IP, 'f': F, 'two_step_width': width,
                               'determinant_penalty': floor, 'maximum_further_gain': width - floor}, indent=1))
    print('wrote', out)

if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()

