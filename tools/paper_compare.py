"""Apply the fixed development thresholds and paired per-domain analyses."""
import csv

import numpy as np

KEYS = ('psnr_db', 'ssim_gaussian11', 'deltae00', 'weak_edge', 'low_gradient', 'high_cast')


def read(path):
    groups = {}
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            group = groups.setdefault(row['domain'], {})
            ident = row['id']
            if ident in group:
                raise ValueError(f'Duplicate domain/id: {path}, {ident}')
            group[ident] = [float(row[k]) if row[k] else np.nan for k in KEYS]
    return groups


def aligned(*sets):
    for d, group in sets[0].items():
        if any(data.keys() != sets[0].keys() or data[d].keys() != group.keys() for data in sets[1:]):
            raise ValueError('Validation pairs have different domain/id sets.')
        arrays = tuple(np.array([data[d][ident] for ident in group]) for data in sets)
        if any(not np.isfinite(a[:, :3]).all() for a in arrays):
            raise ValueError(f'Invalid primary metrics in {d}.')
        yield d, arrays


def macro(values):
    return float(np.mean(list(values)))


def compare(baseline, candidate, raw, bootstrap=False):
    domains, draws = {}, []
    rng = np.random.default_rng(42)
    for d, (b,c,r) in aligned(baseline, candidate, raw):
        delta = c-b
        psnr = delta[:,0]
        a_bad, b_bad = c[:,0] < r[:,0], b[:,0] < r[:,0]
        cast = c[:,5] == 1
        valid_weak = np.isfinite(delta[:,3])
        valid_flat = np.isfinite(delta[:,4])
        entry = dict(n=len(c), psnr=float(c[:,0].mean()), ssim=float(c[:,1].mean()),
                     deltae=float(c[:,2].mean()), delta_psnr=float(psnr.mean()),
                     delta_ssim=float(delta[:,1].mean()), delta_deltae=float(delta[:,2].mean()),
                     risk_pct=100*float(a_bad.mean()), risk_change_pp=100*float(a_bad.mean()-b_bad.mean()),
                     p10_psnr=float(np.percentile(psnr,10)),
                     harmed=int((a_bad & ~b_bad).sum()), rescued=int((b_bad & ~a_bad).sum()),
                     high_cast_n=int(cast.sum()),
                     high_cast_deltae=float(delta[cast,2].mean()) if cast.any() else None,
                     weak_n=int(valid_weak.sum()),
                     weak_delta=float(delta[valid_weak,3].mean()) if valid_weak.any() else None,
                     high_cast_weak_n=int((cast & valid_weak).sum()),
                     high_cast_weak_delta=(float(delta[cast & valid_weak,3].mean())
                                           if (cast & valid_weak).any() else None),
                     flat_n=int(valid_flat.sum()),
                     flat_delta=float(delta[valid_flat,4].mean()) if valid_flat.any() else None)
        if bootstrap:
            sample = rng.integers(0,len(c),size=(10000,len(c)))
            replicates = psnr[sample].mean(1)
            entry['ci_psnr'] = np.percentile(replicates,[2.5,97.5]).tolist()
            draws.append(replicates)
        domains[d] = entry
    means = {key:macro(e[key] for e in domains.values()) for key in
             ('psnr','ssim','deltae','delta_psnr','delta_ssim','delta_deltae','risk_pct','risk_change_pp')}
    weakest = min(domains,key=lambda d:domains[d]['delta_psnr'])
    result = dict(domains=domains, macro=means, worst_domain=weakest,
                  worst_delta=domains[weakest]['delta_psnr'],
                  nonnegative=sum(v['delta_psnr'] >= 0 for v in domains.values()))
    if bootstrap:
        result['ci_psnr'] = np.percentile(np.mean(draws,axis=0),[2.5,97.5]).tolist()
    return result


def decide(val, budgets):
    baseline, raw = (read(val/f'{m}.csv') for m in ('v14','raw'))
    comparisons, passed = {}, []
    for b in budgets:
        run = read(val/f'F_{b}.csv')
        comp = compare(baseline, run, raw)
        means = comp['macro']
        gates = dict(psnr=means['delta_psnr'] >= .10, domains=comp['nonnegative'] >= 4,
                     worst=comp['worst_delta'] >= -.10, ssim=means['delta_ssim'] >= -.001,
                     deltae=means['delta_deltae'] <= .10, risk=means['risk_change_pp'] <= 1.)
        comp['gates'] = gates
        comparisons[b] = comp
        if all(gates.values()):
            passed.append(b)
    chosen = budgets[0]
    if passed:
        best = max(comparisons[b]['macro']['delta_psnr'] for b in passed)
        chosen = min(b for b in passed if comparisons[b]['macro']['delta_psnr'] >= best-.05)
    return dict(upgrade=bool(passed), selected_budget=chosen, comparisons=comparisons)


def summarize(val, decision):
    chosen = decision['selected_budget']
    full, raw, anchor = (read(val/f'{label}.csv') for label in (f'F_{chosen}','raw','v14'))
    return dict(decision=decision, raw=compare(raw,raw,raw), anchor=compare(raw,anchor,raw),
                mechanism={label:compare(read(val/f'{label}.csv'),full,raw,bootstrap=True)
                           for label in ('G-blind-q','Q-mean')})
