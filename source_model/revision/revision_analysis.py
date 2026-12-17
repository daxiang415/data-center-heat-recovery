"""Investment selection, cash flows and hourly heat recovery under alternative contracts.

The frozen model code under model/ is imported read-only: candidate
generation, cash accounts, participation and selection are the archived
routines. This module only varies their inputs and adds (i) closed-form
bookkeeping for fixed full-utilisation dispatches and (ii) a continuous LP
with arbitrary time blocks and block-specific COP for the hourly check.
"""
from __future__ import annotations
import copy, importlib.util, json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

sys.dont_write_bytecode = True
ROUTES = ('none', 'source', 'operator', 'split')
REGIMES = ('directed_capped', 'unrestricted_two_way')
OBJ_TOL = 1e-6
LP_OPTIONS = {'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9}
KEEP = ['accepted', 'active_sources', 'annual_delivered_mwh', 'annual_source_origin_delivered_mwh',
        'annual_electric_origin_delivered_mwh', 'annual_hp_electricity_mwh', 'annual_aux_electricity_mwh',
        'annual_cooling_saved_mwh', 'annual_backup_mwh', 'resource_cash_npv_cny',
        'coalition_private_npv_cny', 'actual_support_cny', 'a_A_cny', 'a_B_cny', 'b_operator_cny',
        'resource_deficit_cny', 'direction_premium_cny', 'cap_premium_under_configured_contract_cny',
        'minimum_free_grant_under_configured_contract_cny']


def load_legacy(base):
    file = Path(base) / 'registered_design/analysis/robustness.py'
    spec = importlib.util.spec_from_file_location('legacy_robustness', file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['legacy_robustness'] = mod
    spec.loader.exec_module(mod)
    return mod


def load_inputs(base):
    return json.loads((Path(base) / 'waste-heat-policy-writing_20261017/data/constructed_inputs.json').read_text(encoding='utf-8'))


def variant(original, rate=None, years=None, pe_mult=1., ph_mult=1., om_net_mult=1., om_src_mult=1.,
            cop_mult=1., cop=None, cap=None, margin_source=0., margin_network=0., capex_mult=1., cooling_mult=1.):
    """Copy of the constructed inputs with one or more inputs changed."""
    cfg = copy.deepcopy(original)
    if rate is not None: cfg['annual_discount_rate'] = rate
    if years is not None: cfg['years'] = years
    cfg['electricity_cny_mwh'] *= pe_mult
    cfg['baseline_heat_cny_mwh'] *= ph_mult
    cfg['operator_om_cny_mwh_delivered'] *= om_net_mult
    for k, s in enumerate(cfg['sources']):
        s['source_om_cny_mwh_source'] *= om_src_mult
        s['cop'] = (cop[k] if cop is not None else s['cop']) * cop_mult
        s['source_capex_cny'] *= capex_mult * (1. + margin_source)
        s['operator_access_capex_cny'] *= capex_mult * (1. + margin_network)
        s['cooling_saved_mwhe_per_mwh_source'] *= cooling_mult
    for case in cfg['cases']:
        case['operator_shared_capex_cny'] *= capex_mult * (1. + margin_network)
        if cap is not None: case['contract_cap_cny_mwh_delivered'] = cap
    return cfg


_GEOM = {}


def geometry(rb, cfg, step=50):
    key = json.dumps([cfg['blocks'], [(s['cop'], s['delivery_fraction'], s['source_capacity_kw'],
                     s['hp_capacity_kw_output'], s['pipe_capacity_kw_output']) for s in cfg['sources']], step])
    if key not in _GEOM:
        _GEOM[key] = rb.finite_geometry(cfg, step)
    return _GEOM[key]


def selections(rb, cfg, label, step=50, case_ids=None):
    """Archived finite selection for every case, regime and route of one input setting."""
    geom, rows = geometry(rb, cfg, step), []
    for case in cfg['cases']:
        if case_ids and case['id'] not in case_ids: continue
        acc = rb.finite_accounts(cfg, case, geom)
        for regime in REGIMES:
            base = None
            for route in ROUTES:
                r = rb.finite_select(cfg, case, route, regime, geom, acc)
                if route == 'none': base = r
                row = dict(label); row.update(case_id=case['id'], transfer_regime=regime, route=route)
                row.update({k: r[k] for k in KEEP})
                row['additional_heat_mwh'] = r['annual_delivered_mwh'] - base['annual_delivered_mwh']
                row['additional_source_origin_mwh'] = (r['annual_source_origin_delivered_mwh']
                                                       - base['annual_source_origin_delivered_mwh'])
                rows.append(row)
    return rows


def full_dispatch(rb, cfg, i):
    cap = rb.bridge.delivery_cap(cfg['sources'][i])
    flows = []
    for blk in cfg['blocks']:
        f = [0., 0.]; f[i] = min(blk['demand_kw'], cap); flows.append(f)
    return flows


def anchor_row(rb, a, b, U, i, af, heat_i, label):
    """Closed-form minimum support, decomposition and recipient thresholds for one fixed dispatch."""
    dec = rb.budget.decomposition(a, b, U)
    ws = [0., 0.]; ws[i] = 1.
    wh = [0., 0.]; wh[i] = .5
    z = max(0., -a[i])
    row = dict(label)
    row.update(annuity_factor=af, delivered_mwh=heat_i, a_source_cny=a[i], b_network_cny=b,
               resource_cash_npv_cny=a[i] + b, payment_cap_pv_cny=U[i],
               min_support_bilateral_cny=dec['B_bilateral'], min_support_oneway_cny=dec['B_directed_uncapped'],
               min_support_capped_cny=dec['B_directed_capped'], resource_deficit_cny=dec['B_bilateral'],
               direction_premium_cny=dec['direction_premium'], cap_premium_cny=dec['cap_premium'],
               threshold_source_cny=rb.budget.threshold(a, b, U, ws, 0.),
               threshold_network_cny=rb.budget.threshold(a, b, U, [0., 0.], 1.),
               threshold_split_cny=rb.budget.threshold(a, b, U, wh, .5),
               critical_cap_cny_mwh=(min(max(b, 0.), z) / (af * heat_i) if heat_i > 0 else float('nan')))
    return row


def anchors(rb, cfg, label, case_ids=None):
    """Full-utilisation single-source dispatches A and B for every case of one input setting."""
    rows, af = [], rb.bridge.annuity(cfg['annual_discount_rate'], cfg['years'])
    for case in cfg['cases']:
        if case_ids and case['id'] not in case_ids: continue
        for i, src in enumerate(cfg['sources']):
            disp = full_dispatch(rb, cfg, i)
            heat = [sum(f[k] * blk['hours'] / 1000 for f, blk in zip(disp, cfg['blocks'])) for k in range(2)]
            pre = rb.bridge.pretransfer(cfg, case, heat)
            a = [float(v) for v in pre['source_pretransfer_npv_cny']]
            b = float(pre['operator_pretransfer_npv_cny'])
            U = [case['contract_cap_cny_mwh_delivered'] * q * af for q in heat]
            lab = dict(label); lab.update(case_id=case['id'], anchor=src['id'])
            rows.append(anchor_row(rb, a, b, U, i, af, heat[i], lab))
    return rows


def contrast(rows, case_id='restricted_contract', regime='directed_capped'):
    """Recipient contrast of one setting: what each route selects and the network-minus-source heat gaps."""
    def get(route):
        return next(r for r in rows if r['case_id'] == case_id and r['transfer_regime'] == regime and r['route'] == route)
    name = lambda r: r['active_sources'] if r['accepted'] else 'N'
    s, o = get('source'), get('operator')
    dh = o['annual_delivered_mwh'] - s['annual_delivered_mwh']
    dq = o['annual_source_origin_delivered_mwh'] - s['annual_source_origin_delivered_mwh']
    return {'sel_none': name(get('none')), 'sel_source': name(s), 'sel_network': name(o), 'sel_split': name(get('split')),
            'network_minus_source_heat_mwh': dh, 'network_minus_source_dc_origin_mwh': dq,
            'reversal': bool(dh > 1e-9 and dq < -1e-9)}


def route_thresholds(rb, cfg, case, step=50):
    """Per-candidate minimum grant under free allocation and under the three prescribed routes."""
    geom = geometry(rb, cfg, step)
    acc = rb.finite_accounts(cfg, case, geom)
    af = acc['af']
    U = geom['heat'] * case['contract_cap_cny_mwh_delivered'] * af
    n = geom['n']
    out = {k: np.full(n, np.nan) for k in ('free', 'source', 'operator', 'split')}
    for k in range(n):
        m = int(geom['nactive'][k])
        if m == 0: continue
        a = [float(v) for v in acc['a'][k]]; b = float(acc['b'][k]); u = [float(v) for v in U[k]]
        ws = [(1. / m if geom['active'][k][i] else 0.) for i in range(2)]
        out['free'][k] = rb.budget.decomposition(a, b, u)['B_directed_capped']
        out['source'][k] = rb.budget.threshold(a, b, u, ws, 0.)
        out['operator'][k] = rb.budget.threshold(a, b, u, [0., 0.], 1.)
        out['split'][k] = rb.budget.threshold(a, b, u, [w / 2 for w in ws], .5)
    return geom, acc, out


def budget_path(geom, acc, thr, cfg):
    """Entry thresholds along a budget path: best resource value among admitted nonempty candidates."""
    order = np.argsort(np.where(np.isfinite(thr), thr, np.inf), kind='stable')
    rows, best, bestR = [], None, -np.inf
    ids = [cfg['sources'][i]['id'] for i in range(2)]
    for k in order:
        if not np.isfinite(thr[k]): break
        R = float(acc['R'][k])
        if R > bestR + 1e-6 or (abs(R - bestR) <= 1e-6 and best is not None and geom['total'][k] > geom['total'][best] + 1e-9):
            best, bestR = int(k), R
            rows.append({'budget_threshold_cny': float(thr[k]),
                         'active_sources': '+'.join(ids[i] for i in range(2) if geom['active'][k][i]),
                         'delivered_mwh': float(geom['total'][k]), 'dc_origin_mwh': float(acc['source_origin'][k].sum()),
                         'resource_cash_npv_cny': R,
                         'accepted_at_threshold': bool(R + float(thr[k]) > 1e-6)})
    return rows


# ---------------- continuous LP with arbitrary blocks and block-specific COP ----------------

def helen_profile(csv_path, year=2024, peak_kw=1000.):
    df = pd.read_csv(csv_path, sep=';', decimal=',')
    t = pd.to_datetime(df['datetime_utc'], format='%d.%m.%Y %H:%M')
    x = df.loc[t.dt.year == year, 'dh_MWh'].to_numpy(float)
    return peak_kw * x / x.max()


def lp_setup(cfg, tau, D, f):
    src = cfg['sources']
    af = cfg['years'] if cfg['annual_discount_rate'] == 0 else (1 - (1 + cfg['annual_discount_rate']) ** -cfg['years']) / cfg['annual_discount_rate']
    e = np.asarray(tau, float) / 1000.
    pe, ph = cfg['electricity_cny_mwh'], cfg['baseline_heat_cny_mwh']
    C = [s['cop'] * np.asarray(f, float) for s in src]
    g = [s['delivery_fraction'] for s in src]
    cap = [np.minimum(D, g[i] * np.minimum(np.minimum(src[i]['source_capacity_kw'] * C[i] / (C[i] - 1),
           src[i]['hp_capacity_kw_output']), src[i]['pipe_capacity_kw_output'])) for i in range(2)]
    sco = [af * e * (C[i] - 1) / (g[i] * C[i]) * (src[i]['cooling_saved_mwhe_per_mwh_source'] * pe - src[i]['source_om_cny_mwh_source']) for i in range(2)]
    tco = [af * e * (ph - cfg['operator_om_cny_mwh_delivered'] - cfg['aux_mwhe_per_mwh_delivered'] * pe - pe / (g[i] * C[i])) for i in range(2)]
    return {'af': af, 'e': e, 'C': C, 'g': g, 'cap': cap, 'sco': sco, 'tco': tco, 'D': np.asarray(D, float)}


def accounts_from_dispatch(cfg, case, S, d):
    """Energy and pretransfer cash accounts for delivered powers d[i] (kW per block)."""
    src, e = cfg['sources'], S['e']
    E = [float(e @ d[i]) for i in range(2)]
    active = [i for i in range(2) if E[i] > 1e-9]
    a = [float(S['sco'][i] @ d[i]) - (src[i]['source_capex_cny'] if i in active else 0.) for i in range(2)]
    b = sum(float(S['tco'][i] @ d[i]) for i in range(2))
    b -= (case['operator_shared_capex_cny'] + sum(src[i]['operator_access_capex_cny'] for i in active)) if active else 0.
    src_origin = sum(float(e @ (d[i] * (S['C'][i] - 1) / S['C'][i])) for i in range(2))
    el_origin = sum(float(e @ (d[i] / S['C'][i])) for i in range(2))
    hp_el = sum(float(e @ (d[i] / (S['g'][i] * S['C'][i]))) for i in range(2))
    cool = sum(src[i]['cooling_saved_mwhe_per_mwh_source'] * float(e @ (d[i] * (S['C'][i] - 1) / (S['g'][i] * S['C'][i]))) for i in range(2))
    return {'E': E, 'active': active, 'a': a, 'b': b, 'R': a[0] + a[1] + b, 'delivered_mwh': E[0] + E[1],
            'dc_origin_mwh': src_origin, 'electric_origin_mwh': el_origin, 'hp_electricity_mwh': hp_el,
            'aux_electricity_mwh': cfg['aux_mwhe_per_mwh_delivered'] * (E[0] + E[1]), 'cooling_saved_mwh': cool,
            'backup_mwh': float(e @ S['D']) - E[0] - E[1]}


def lp_fixed_build(rb, cfg, case, route, regime, built, S):
    nb = len(S['D']); nv = 2 * nb + 2
    gd, gh = rb.bridge.support(route, case['budget_cny'], built)
    src = cfg['sources']
    c = -np.r_[S['sco'][0] + S['tco'][0], S['sco'][1] + S['tco'][1], 0., 0.]
    lo = np.zeros(nv); hi = np.zeros(nv)
    for i in built:
        hi[i * nb:(i + 1) * nb] = S['cap'][i]
        hi[2 * nb + i] = np.inf
        if regime == 'unrestricted_two_way': lo[2 * nb + i] = -np.inf
    rows, cols, vals, rhs = [], [], [], []
    r = 0
    if len(built) == 2:
        for i in range(2):
            rows += list(range(nb)); cols += list(range(i * nb, (i + 1) * nb)); vals += [1.] * nb
        rhs += list(S['D']); r = nb
    over = np.flatnonzero(S['D'] > cfg['backup_capacity_kw'] + 1e-12)
    for t in over:
        for i in built:
            rows.append(r); cols.append(i * nb + t); vals.append(-1.)
        rhs.append(cfg['backup_capacity_kw'] - S['D'][t]); r += 1
    for i in built:
        rows += [r] * nb + [r]; cols += list(range(i * nb, (i + 1) * nb)) + [2 * nb + i]
        vals += list(-S['sco'][i]) + [-1.]; rhs.append(gd[i] - src[i]['source_capex_cny']); r += 1
        if regime == 'directed_capped':
            rows += [r] * nb + [r]; cols += list(range(i * nb, (i + 1) * nb)) + [2 * nb + i]
            vals += list(-case['contract_cap_cny_mwh_delivered'] * S['af'] * S['e']) + [1.]; rhs.append(0.); r += 1
    opcap = case['operator_shared_capex_cny'] + sum(src[i]['operator_access_capex_cny'] for i in built)
    for i in built:
        rows += [r] * nb + [r]; cols += list(range(i * nb, (i + 1) * nb)) + [2 * nb + i]
        vals += list(-S['tco'][i]) + [1.]
    rhs.append(gh - opcap); r += 1
    A = sparse.csr_matrix((vals, (rows, cols)), shape=(r, nv)); rhs = np.asarray(rhs)
    bounds = list(zip(lo, [None if np.isinf(h) else h for h in hi]))
    bounds = [(None if (l is not None and np.isinf(l)) else l, h) for l, h in bounds]
    res = linprog(c, A_ub=A, b_ub=rhs, bounds=bounds, method='highs', options=LP_OPTIONS)
    if not res.success:
        return {'feasible': False, 'status': int(res.status)}
    # largest heat on the numerical optimal face, as in the archived continuous reference
    heat = -np.r_[S['e'], S['e'], 0., 0.]
    A2 = sparse.vstack([A, sparse.csr_matrix(c)]); rhs2 = np.r_[rhs, res.fun + 1e-7]
    hi_res = linprog(heat, A_ub=A2, b_ub=rhs2, bounds=bounds, method='highs', options=LP_OPTIONS)
    x = hi_res.x if hi_res.success else res.x
    d = [x[:nb], x[nb:2 * nb]]
    capex = sum(src[i]['source_capex_cny'] for i in built) + opcap
    return {'feasible': True, 'resource': float(-res.fun - capex), 'spending': float(sum(gd) + gh),
            'private': float(-res.fun - capex + sum(gd) + gh), 'd': d, 'payments': [float(x[2 * nb]), float(x[2 * nb + 1])],
            'built': list(built)}


def lp_select(rb, cfg, case, route, regime, S):
    options = [{'private': 0., 'spending': 0., 'heat': 0., 'built': [], 'sol': None}]
    for built in ([0], [1], [0, 1]):
        sol = lp_fixed_build(rb, cfg, case, route, regime, built, S)
        if not sol['feasible']: continue
        acct = accounts_from_dispatch(cfg, case, S, sol['d'])
        if set(acct['active']) != set(built): continue      # zero-flow closure is not an active design
        options.append({'private': sol['private'], 'spending': sol['spending'], 'heat': acct['delivered_mwh'],
                        'built': built, 'sol': sol, 'acct': acct})
    best = max(o['private'] for o in options)
    ties = [o for o in options if abs(o['private'] - best) <= OBJ_TOL]
    sel = max(ties, key=lambda o: (-o['spending'], o['heat'], -len(o['built'])))
    ids = [s['id'] for s in cfg['sources']]
    row = {'case_id': case['id'], 'transfer_regime': regime, 'route': route, 'accepted': bool(sel['built']),
           'active_sources': '+'.join(ids[i] for i in sel['built']), 'coalition_private_npv_cny': sel['private'],
           'actual_support_cny': sel['spending']}
    if sel['built']:
        ac = sel['acct']
        row.update(annual_delivered_mwh=ac['delivered_mwh'], annual_source_origin_delivered_mwh=ac['dc_origin_mwh'],
                   annual_electric_origin_delivered_mwh=ac['electric_origin_mwh'], annual_hp_electricity_mwh=ac['hp_electricity_mwh'],
                   annual_aux_electricity_mwh=ac['aux_electricity_mwh'], annual_cooling_saved_mwh=ac['cooling_saved_mwh'],
                   resource_cash_npv_cny=ac['R'])
    else:
        row.update(annual_delivered_mwh=0., annual_source_origin_delivered_mwh=0., annual_electric_origin_delivered_mwh=0.,
                   annual_hp_electricity_mwh=0., annual_aux_electricity_mwh=0., annual_cooling_saved_mwh=0., resource_cash_npv_cny=0.)
    return row


def lp_anchor(rb, cfg, case, i, S, label):
    """Full-utilisation single-source dispatch on arbitrary blocks, with closed-form support accounts."""
    d = [np.zeros(len(S['D'])), np.zeros(len(S['D']))]; d[i] = S['cap'][i].copy()
    ac = accounts_from_dispatch(cfg, case, S, d)
    U = [case['contract_cap_cny_mwh_delivered'] * S['af'] * ac['E'][k] for k in range(2)]
    lab = dict(label); lab.update(case_id=case['id'], anchor=cfg['sources'][i]['id'], dc_origin_mwh=ac['dc_origin_mwh'],
                                  electric_origin_mwh=ac['electric_origin_mwh'])
    return anchor_row(rb, ac['a'], ac['b'], U, i, S['af'], ac['E'][i], lab)
