"""Regenerate the sensitivity tables and four diagnostic plots.

Usage:  python run_revision_analyses.py [output_folder]        (default: ./regenerated)

Order of work
  1. load the original model routines (../model) and reproduce the archived 50 kW outcomes of the registered design;
  2. sensitivity sets S1-S6 (discount rate and horizon, one-at-a-time multipliers, price grid, COP grid,
     payment-cap sweep, investor return margins);
  3. budget paths under free and prescribed grant allocation, status of the archived fixed-portfolio LPs,
     mesh-versus-LP agreement, energy accounts for the emission comparison;
  4. hourly demand profile with constant and load-dependent COP (continuous LP);
  5. summary counts;
  6. Figures 14 and 15 of the article and Figures S1 and S2 of its Supplementary Material.
Tables are written to <output_folder>/tables and figures to <output_folder>/figures.
"""
from pathlib import Path
import sys, itertools, time, json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'model'
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE / 'regenerated'
T = OUT / 'tables'; F = OUT / 'figures'
T.mkdir(parents=True, exist_ok=True); F.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
import revision_analysis as ra

# ================================================================================================
# 1. Original model routines; reproduction of the archived outcomes
# ================================================================================================
rb = ra.load_legacy(BASE)
original = ra.load_inputs(BASE)
import pandas as pd, numpy as np, json
# 1. reproduce the archived 50 kW baseline (24 selections)
arch = pd.read_csv(BASE/'registered_design/results/robustness_outcomes.csv')
a50 = arch[(arch.capex_multiplier==1)&(arch.cooling_multiplier==1)&(arch.method=='grid50')]
mine = pd.DataFrame(ra.selections(rb, ra.variant(original), {'setting':'baseline'}))
m = mine.merge(a50, on=['case_id','transfer_regime','route'], suffixes=('','_arch'))
num = ['annual_delivered_mwh','annual_source_origin_delivered_mwh','resource_cash_npv_cny','coalition_private_npv_cny','actual_support_cny','a_A_cny','a_B_cny','b_operator_cny']
print('rows matched:', len(m), '| identical portfolios:', int((m.active_sources.fillna('')==m.active_sources_arch.fillna('')).sum()),
      '| max abs numeric difference:', max(float((m[c]-m[c+'_arch']).abs().max()) for c in num))
# 2. reproduce all 288 archived 50 kW financial settings
ok=0; worst=0.
for cm in (0.75,1.0,1.25):
    for cl in (0,0.5,1.0,1.5):
        mine = pd.DataFrame(ra.selections(rb, ra.variant(original, capex_mult=cm, cooling_mult=cl), {}))
        sub = arch[(arch.capex_multiplier==cm)&(arch.cooling_multiplier==cl)&(arch.method=='grid50')]
        mm = mine.merge(sub, on=['case_id','transfer_regime','route'], suffixes=('','_arch'))
        ok += int((mm.active_sources.fillna('')==mm.active_sources_arch.fillna('')).sum())
        worst = max(worst, max(float((mm[c]-mm[c+'_arch']).abs().max()) for c in num))
print('archived 12-cell design reproduced:', ok, 'of 288 portfolios identical; max abs numeric difference', worst)
anc = pd.DataFrame(ra.anchors(rb, ra.variant(original), {'setting':'baseline'}))
print(anc[['case_id','anchor','delivered_mwh','a_source_cny','b_network_cny','resource_cash_npv_cny','payment_cap_pv_cny','min_support_capped_cny','resource_deficit_cny','direction_premium_cny','cap_premium_cny','threshold_source_cny','threshold_network_cny','threshold_split_cny','critical_cap_cny_mwh']].round(2).to_string())


# ================================================================================================
# 2. Sensitivity sets S1-S6
# ================================================================================================
def run_set(name, settings):
    """settings: list of (label dict, variant kwargs). Saves anchors, selections and restricted-capped contrasts."""
    A, S, C = [], [], []
    for label, kw in settings:
        cfg = ra.variant(original, **kw)
        A += ra.anchors(rb, cfg, label)
        sel = ra.selections(rb, cfg, label)
        S += sel
        for cid in ('restricted_contract','flexible_contract','operator_cost_stress'):
            c = dict(label); c['case_id'] = cid; c.update(ra.contrast(sel, cid)); C.append(c)
    A, S, C = pd.DataFrame(A), pd.DataFrame(S), pd.DataFrame(C)
    A.to_csv(T/f'{name}_anchors.csv', index=False); S.to_csv(T/f'{name}_selections.csv', index=False); C.to_csv(T/f'{name}_contrasts.csv', index=False)
    return A, S, C
t0 = time.time()
# S1 discount rate x horizon (base 5 %, 15 years)
s1 = [({'rate': r, 'years': n}, {'rate': r, 'years': n}) for r in (0.03, 0.05, 0.08, 0.10) for n in (10, 15, 20)]
A1, S1, C1 = run_set('S1_discount_horizon', s1)
# S2 one-at-a-time prices, maintenance and COP
s2 = []
for par, key, mults in [('electricity_price','pe_mult',(0.75,0.9,1.0,1.1,1.25)), ('baseline_heat_price','ph_mult',(0.75,0.9,1.0,1.1,1.25)),
                        ('heat_pump_cop','cop_mult',(0.75,0.9,1.0,1.1,1.25)), ('network_maintenance','om_net_mult',(0.5,1.0,2.0)),
                        ('source_maintenance','om_src_mult',(0.5,1.0,2.0))]:
    for m in mults: s2.append(({'parameter': par, 'multiplier': m}, {key: m}))
A2, S2, C2 = run_set('S2_one_at_a_time', s2)
# S3 electricity price x baseline heat price
pes, phs = (450, 525, 600, 675, 750), (200, 225, 250, 275, 300)
s3 = [({'electricity_cny_mwh': pe, 'baseline_heat_cny_mwh': ph}, {'pe_mult': pe/600, 'ph_mult': ph/250}) for pe in pes for ph in phs]
A3, S3, C3 = run_set('S3_price_grid', s3)
# S4 COP_A x COP_B
s4 = [({'cop_A': ca, 'cop_B': cb}, {'cop': (ca, cb)}) for ca in (2.5, 3.0, 3.5, 4.0) for cb in (4.0, 4.5, 5.0, 6.0)]
A4, S4, C4 = run_set('S4_cop_grid', s4)
# S5 payment-rate cap sweep (all cases share the swept cap; shared capital and budgets as registered)
caps = [0, 5, 10, 15, 20, 22.5, 23.36, 23.37, 25, 30, 40, 50, 60]
s5 = [({'cap_cny_mwh': u}, {'cap': u}) for u in caps]
A5, S5, C5 = run_set('S5_cap_sweep', s5)
# S6 investor-specific minimum-return margins, as a share of each investor's own capital
s6 = [({'margin_source': ms, 'margin_network': mn}, {'margin_source': ms, 'margin_network': mn}) for ms in (0, .1, .2) for mn in (0, .1, .2)]
A6, S6, C6 = run_set('S6_return_margins', s6)
print('elapsed s', round(time.time()-t0, 1), '| settings', len(s1)+len(s2)+len(s3)+len(s4)+len(s5)+len(s6))
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
k = lambda v: v/1e3
def show_anchor(A, idx, case='restricted_contract'):
    d = A[A.case_id==case].copy()
    for c in ['resource_cash_npv_cny','min_support_capped_cny','resource_deficit_cny','direction_premium_cny','cap_premium_cny','threshold_source_cny','threshold_network_cny','threshold_split_cny']:
        d[c.replace('_cny','_k')] = (d[c]/1e3).round(1)
    cols = idx+['anchor','resource_cash_npv_k','min_support_capped_k','resource_deficit_k','direction_premium_k','cap_premium_k','critical_cap_cny_mwh']
    return d[cols].round(2)
print('\nS1 restricted anchors (CNY thousand)'); print(show_anchor(A1, ['rate','years']).to_string(index=False))
print('\nS1 restricted capped contrasts'); print(C1[C1.case_id=='restricted_contract'].drop(columns='case_id').to_string(index=False))


# ================================================================================================
# 3. Budget paths, LP status, mesh-versus-LP agreement, energy accounts
# ================================================================================================
base_cfg = ra.variant(original)
# F: per-candidate thresholds and budget paths, 50 kW mesh, three registered cases
paths = []
for case in base_cfg['cases']:
    geom, acc, thr = ra.route_thresholds(rb, base_cfg, case)
    for route in ('free','source','operator','split'):
        for r in ra.budget_path(geom, acc, thr[route], base_cfg):
            r.update(case_id=case['id'], allocation=route); paths.append(r)
    if case['id']=='restricted_contract':
        nonempty = geom['nactive']>0
        fin = {k: np.isfinite(v)&nonempty for k,v in thr.items()}
        ratio = thr['split'][fin['split']&(thr['free']>1e-6)]/thr['free'][fin['split']&(thr['free']>1e-6)]
        interior = int(((thr['free'] < np.minimum(thr['source'], thr['operator'])-1e-6)&nonempty).sum())
        print('restricted case: nonempty candidates', int(nonempty.sum()), '| free-allocation minimum strictly below both corner routes in', interior,
              'candidates | split/free ratio min-max', round(float(ratio.min()),3), round(float(ratio.max()),3))
P = pd.DataFrame(paths)[['case_id','allocation','budget_threshold_cny','active_sources','delivered_mwh','dc_origin_mwh','resource_cash_npv_cny','accepted_at_threshold']]
P.to_csv(T/'F_budget_paths_by_allocation.csv', index=False)
print(P[P.case_id=='restricted_contract'].round(2).to_string(index=False))
print(P[P.case_id=='operator_cost_stress'].round(2).to_string(index=False))

# G: LP status of the 864 fixed-portfolio problems and mesh agreement, from the archived records
aud = json.loads((BASE/'registered_design/results/robustness_lp_audit.json').read_text())['fixed_build_records']
L = pd.DataFrame([{'case_id':r['case_id'],'transfer_regime':r['transfer_regime'],'route':r['route'],'portfolio':'+'.join(r['built_sources']),'status':r['boundary_status']} for r in aud])
lp_tab = L.groupby(['case_id','transfer_regime','status']).size().unstack(fill_value=0).reset_index()
lp_tab.to_csv(T/'G_lp_fixed_portfolio_status.csv', index=False); print('\n', lp_tab.to_string(index=False)); print('by portfolio:\n', L.groupby(['portfolio','status']).size().unstack(fill_value=0))
print('totals', L.status.value_counts().to_dict())
fields = ['resource_deficit_cny','direction_premium_cny','cap_premium_under_configured_contract_cny','minimum_free_grant_under_configured_contract_cny','annual_delivered_mwh','annual_source_origin_delivered_mwh','maximum_coalition_private_npv_cny']
keys = ['capex_multiplier','cooling_multiplier','case_id','transfer_regime','route']
ref = arch[arch.method=='continuous_lp'].set_index(keys)
rowsM = []
for meth in ('grid100','grid50','grid25'):
    g = arch[arch.method==meth].set_index(keys)
    rec = {'method': meth, 'settings': len(g), 'identical_portfolios': int((g.active_sources.fillna('')==ref.active_sources.fillna('').reindex(g.index)).sum())}
    for f in fields: rec['max_abs_diff_'+f] = float((g[f]-ref[f].reindex(g.index)).abs().max())
    rowsM.append(rec)
M = pd.DataFrame(rowsM); M.to_csv(T/'G_mesh_vs_lp_agreement.csv', index=False); print('\n', M.T.to_string())

# E: energy accounts for emissions (baseline anchors) and break-even emission-factor ratios
sel = pd.DataFrame(ra.selections(rb, base_cfg, {}))
r = sel[(sel.case_id=='restricted_contract')&(sel.transfer_regime=='directed_capped')].set_index('route')
E = pd.DataFrame({name: {'delivered_heat_mwh': r.loc[rt,'annual_delivered_mwh'], 'compressor_electricity_mwh': r.loc[rt,'annual_hp_electricity_mwh'],
        'auxiliary_electricity_mwh': r.loc[rt,'annual_aux_electricity_mwh'], 'cooling_electricity_saved_mwh': r.loc[rt,'annual_cooling_saved_mwh']}
        for name, rt in (('B (source-directed)','source'),('A (network-directed)','operator'))}).T
E['net_electricity_mwh'] = E.compressor_electricity_mwh + E.auxiliary_electricity_mwh - E.cooling_electricity_saved_mwh
E['breakeven_ratio_vs_no_build'] = E.delivered_heat_mwh/E.net_electricity_mwh
dQ = E.loc['A (network-directed)','delivered_heat_mwh']-E.loc['B (source-directed)','delivered_heat_mwh']
dW = E.loc['A (network-directed)','net_electricity_mwh']-E.loc['B (source-directed)','net_electricity_mwh']
print('\n', E.round(3).to_string()); print('A minus B: heat', dQ, 'net electricity', round(dW,3), '| A lower-carbon than B only if EF_el/EF_heat <', round(dQ/dW,4))
E.to_csv(T/'E_emission_energy_accounts.csv')


# ================================================================================================
# 4. Hourly demand profile and load-dependent COP
# ================================================================================================
def lp_all(cfg, tau, D, f, label, case_ids=None):
    S = ra.lp_setup(cfg, tau, D, f)
    rows, anc = [], []
    for case in cfg['cases']:
        if case_ids and case['id'] not in case_ids: continue
        for i in range(2): anc.append(ra.lp_anchor(rb, cfg, case, i, S, label))
        for regime in ra.REGIMES:
            base = None
            for route in ra.ROUTES:
                r = ra.lp_select(rb, cfg, case, route, regime, S)
                if route=='none': base = r
                r['additional_heat_mwh'] = r['annual_delivered_mwh']-base['annual_delivered_mwh']
                r['additional_source_origin_mwh'] = r['annual_source_origin_delivered_mwh']-base['annual_source_origin_delivered_mwh']
                rr = dict(label); rr.update(r); rows.append(rr)
    return pd.DataFrame(anc), pd.DataFrame(rows), S
tau3 = np.array([b['hours'] for b in original['blocks']], float); D3 = np.array([b['demand_kw'] for b in original['blocks']], float)
# validation on the archived 288 continuous-LP settings
lp_arch = arch[arch.method=='continuous_lp']; same = 0; worst = 0.; n = 0
for cm in (0.75,1.0,1.25):
    for cl in (0,0.5,1.0,1.5):
        cfg = ra.variant(original, capex_mult=cm, cooling_mult=cl)
        _, rows, _ = lp_all(cfg, tau3, D3, np.ones(3), {})
        sub = lp_arch[(lp_arch.capex_multiplier==cm)&(lp_arch.cooling_multiplier==cl)]
        mm = rows.merge(sub, on=['case_id','transfer_regime','route'], suffixes=('','_arch'))
        n += len(mm); same += int((mm.active_sources.fillna('')==mm.active_sources_arch.fillna('')).sum())
        for c in ['annual_delivered_mwh','annual_source_origin_delivered_mwh','resource_cash_npv_cny','coalition_private_npv_cny','actual_support_cny']:
            worst = max(worst, float((mm[c]-mm[c+'_arch']).abs().max()))
print('block-general LP vs archived continuous reference:', same, 'of', n, 'portfolios identical; max abs difference', worst)

# hourly Helen-shaped demand, complete UTC year 2024, scaled to the 1000 kW constructed peak
Dh = ra.helen_profile(BASE/'waste-heat-policy-writing_20261017/data/helen_hourly_original.csv', 2024, 1000.)
print('hourly profile: hours', len(Dh), '| annual demand MWh', round(Dh.sum()/1000,1), '| load factor', round(Dh.mean()/1000,4), '| minimum kW', round(Dh.min(),1),
      '| hours above 810 kW', int((Dh>810).sum()), '| hours above 675 kW', int((Dh>675).sum()), '| three-block annual demand MWh', float(tau3@D3/1000))
t0 = time.time(); ANC, SEL = [], []
profiles = {'three_block': (tau3, D3), 'hourly_2024': (np.ones(len(Dh)), Dh)}
for pname, (tau, D) in profiles.items():
    for kappa in (0.0, 0.10, 0.20):
        f = 1 + kappa*(1 - 2*D/1000.)
        a_, s_, S = lp_all(ra.variant(original), tau, D, f, {'profile': pname, 'cop_slope': kappa})
        # delivered-energy-weighted seasonal COP of each full-utilisation source
        for i, sid in enumerate(('A','B')):
            w = S['e']*S['cap'][i]; a_.loc[a_.anchor==sid, 'seasonal_cop'] = float((w).sum()/ (w/S['C'][i]).sum())
        ANC.append(a_); SEL.append(s_)
ANC = pd.concat(ANC, ignore_index=True); SEL = pd.concat(SEL, ignore_index=True)
ANC.to_csv(T/'D_hourly_cop_anchors.csv', index=False); SEL.to_csv(T/'D_hourly_cop_selections.csv', index=False)
print('elapsed s', round(time.time()-t0,1))
d = ANC[ANC.case_id=='restricted_contract'].copy()
for c in ['a_source_cny','b_network_cny','resource_cash_npv_cny','min_support_capped_cny','resource_deficit_cny','direction_premium_cny','cap_premium_cny']:
    d[c.replace('_cny','_k')] = (d[c]/1e3).round(1)
print(d[['profile','cop_slope','anchor','seasonal_cop','delivered_mwh','dc_origin_mwh','electric_origin_mwh','a_source_k','b_network_k','resource_cash_npv_k','min_support_capped_k','resource_deficit_k','direction_premium_k','cap_premium_k','critical_cap_cny_mwh']].round(2).to_string(index=False))
CD = []
for (p,kp), g in SEL.groupby(['profile','cop_slope'], sort=False):
    for cid in ('restricted_contract','flexible_contract','operator_cost_stress'):
        c = {'profile': p, 'cop_slope': kp, 'case_id': cid}; c.update(ra.contrast(g.to_dict('records'), cid)); CD.append(c)
CD = pd.DataFrame(CD); CD.to_csv(T/'D_hourly_cop_contrasts.csv', index=False)
print(CD.round(1).to_string(index=False))


# ================================================================================================
# 5. Summary counts
# ================================================================================================
def flex_zero(S):
    g = S[(S.case_id=='flexible_contract')&(S.route!='none')]
    return int(((g.additional_heat_mwh.abs()<1e-9)&(g.additional_source_origin_mwh.abs()<1e-9)).sum()), len(g)
summ = []
for name, S, C in (('S1 discount x horizon', S1, C1), ('S2 one-at-a-time', S2, C2), ('S3 price grid', S3, C3), ('S4 COP grid', S4, C4), ('S6 return margins', S6, C6)):
    cr = C[C.case_id=='restricted_contract']
    z0, n0 = flex_zero(S)
    neg = S[(S.accepted)&(S.resource_cash_npv_cny<-1e-6)]
    red = S[(S.case_id=='restricted_contract')&(S.transfer_regime=='directed_capped')&(S.additional_heat_mwh<-1e-9)&(S.additional_source_origin_mwh>1e-9)]
    summ.append({'set': name, 'settings': len(cr), 'reversal_settings': int(cr.reversal.sum()), 'flexible_supported_rows_zero_increment': f'{z0}/{n0}',
                 'accepted_rows_negative_resource_npv': len(neg), 'restricted_capped_rows_less_total_more_dc_origin_vs_no_support': len(red)})
SU = pd.DataFrame(summ); SU.to_csv(T/'summary_counts.csv', index=False); print(SU.to_string(index=False))
# B anchor in restricted case: positive resource value yet positive support, across all settings
allA = pd.concat([A1.assign(set='S1'), A2.assign(set='S2'), A3.assign(set='S3'), A4.assign(set='S4'), A6.assign(set='S6')])
b = allA[(allA.case_id=='restricted_contract')&(allA.anchor=='B')]
print('restricted B across', len(b), 'settings: R>0 in', int((b.resource_cash_npv_cny>0).sum()), '| of these, support required in', int(((b.resource_cash_npv_cny>0)&(b.min_support_capped_cny>1e-6)).sum()),
      '| cap premium range k', round(b.cap_premium_cny.min()/1e3,1), round(b.cap_premium_cny.max()/1e3,1), '| critical cap range', round(b[b.resource_cash_npv_cny>0].critical_cap_cny_mwh.min(),2), round(b[b.resource_cash_npv_cny>0].critical_cap_cny_mwh.max(),2))
fb = allA[(allA.case_id=='flexible_contract')&(allA.anchor=='B')]
print('flexible B: support zero in', int((fb.min_support_capped_cny<1e-6).sum()), 'of', len(fb))
# hourly selections detail for the response
h = SEL[(SEL.profile=='hourly_2024')&(SEL.case_id=='restricted_contract')&(SEL.transfer_regime=='directed_capped')]
print(h[['cop_slope','route','active_sources','annual_delivered_mwh','annual_source_origin_delivered_mwh','annual_electric_origin_delivered_mwh','resource_cash_npv_cny','actual_support_cny','additional_heat_mwh','additional_source_origin_mwh']].round(1).to_string(index=False))
hb = ANC[(ANC.profile=='hourly_2024')&(ANC.anchor=='B')][['cop_slope','case_id','min_support_capped_cny','threshold_source_cny','threshold_split_cny','threshold_network_cny']]
print(hb.round(0).to_string(index=False))


# ================================================================================================
# 6. Figures 14 and 15 of the article; Figures S1 and S2 of the Supplementary Material
# ================================================================================================
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
BLUE='#3B6F92'; TEAL='#2E8B82'; ORANGE='#D89A51'; GREY='#87939D'; INK='#263642'; LIGHT='#E7ECEF'
have = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ('Arial','Liberation Sans','Helvetica','DejaVu Sans') if f in have), None)
FIGW = 160/25.4                                   # figure width: 160 mm
def style():
    """Figure settings: 9/8/7 pt type, open frame, outward ticks, frameless legends, 400 dpi."""
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': [FONT, 'DejaVu Sans'],
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
        'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.major.size': 3, 'ytick.major.size': 3,
        'xtick.major.width': .6, 'ytick.major.width': .6,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': True, 'axes.spines.bottom': True,
        'axes.grid': False, 'legend.frameon': False, 'figure.dpi': 200, 'savefig.dpi': 400, 'savefig.bbox': 'tight',
        'axes.titleweight': 'normal', 'axes.titlelocation': 'left', 'axes.labelweight': 'normal',
        'lines.linewidth': 1.5, 'patch.linewidth': .6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'axes.edgecolor': GREY, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'text.color': INK,
        'axes.linewidth': .6})
def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight='bold', fontsize=plt.rcParams['font.size'] + 1,
            va='bottom', ha='left')
def finish(fig, name):
    fig.savefig(F / f'{name}.png'); plt.close(fig)
    print('saved', name)
# data for panel b: restricted-contract B at finer discount rates (closed-form anchors of the archived accounts)
fin = pd.DataFrame([r for rate in np.arange(0.02, 0.1001, 0.01) for n in (10, 15, 20)
                    for r in ra.anchors(rb, ra.variant(original, rate=float(round(rate, 2)), years=n), {'rate': float(round(rate, 2)), 'years': n}, case_ids=['restricted_contract'])])
fin.to_csv(T/'S1b_discount_fine_anchors.csv', index=False)
b0 = anc[(anc.case_id=='restricted_contract')&(anc.anchor=='B')].iloc[0]
z, slope, ucrit = -b0.a_source_cny/1e3, b0.annuity_factor*b0.delivered_mwh/1e3, b0.critical_cap_cny_mwh
print('B source deficit k', round(z,2), '| PV of 1 CNY/MWh payment k', round(slope,3), '| critical cap', round(ucrit,3))

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap, to_rgb
# Figure 14 of the article (figure14_cap_and_financing.png)
# 1. Restricted-contract B at full dispatch (2100 MWh/year); source deficit and payment present value from the archived cash accounts.
# 2. Panel a: required grant = source deficit minus the capped payment (source-directed, equal to the freely allocated minimum); equal split needs twice that; a network-directed grant cannot reach the source below the critical cap.
# 3. Panel b: cap premium at the registered 10 CNY/MWh cap, recomputed with the annuity factor of each discount rate and horizon; all other inputs unchanged.
# 4. Dashed grey line: the registered CNY 0.30 million case budget.
style()
fig, axes = plt.subplots(1, 2, figsize=(FIGW, 2.95)); fig.subplots_adjust(left=.085, right=.985, bottom=.16, top=.84, wspace=.30)
ax = axes[0]; u = np.linspace(0, 30, 301); src_req = np.maximum(0, z - slope*u)
ax.plot(u, 2*src_req, color=BLUE, lw=1.3, ls=(0, (4, 2))); ax.plot(u, src_req, color=BLUE, lw=1.7)
ax.axhline(300, color=GREY, lw=.9, ls='--'); ax.axvline(ucrit, color=INK, lw=.6, ls=':')
ax.scatter([10], [z - slope*10], s=22, color=BLUE, zorder=5)
ax.annotate(f'registered cap: {z - slope*10:.0f}', (10, z - slope*10), xytext=(1.0, 120), fontsize=8, ha='left', va='center', arrowprops=dict(arrowstyle='-', color=INK, lw=.5, shrinkA=1, shrinkB=3))
ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.7, label='source-directed'), Line2D([], [], color=BLUE, lw=1.3, ls=(0, (4, 2)), label='equal split')],
          loc='upper right', bbox_to_anchor=(1.0, 1.0), fontsize=8, handlelength=2.2, borderaxespad=0.2)
ax.text(29.6, 312, 'case budget', color=GREY, fontsize=8, ha='right', va='bottom')
ax.text(ucrit + .5, 640, f'no grant needed\nabove {ucrit:.2f}', fontsize=8, ha='left', va='top')
ax.set_xlim(0, 30); ax.set_ylim(-25, 1080); ax.set_xlabel('Permitted payment rate (CNY/MWh)'); ax.set_ylabel('Required grant for B (thousand CNY)')
ax.set_title('Raising the payment cap removes\nthe grant requirement', loc='left'); panel_letter(ax, 'a', dx=-0.2, dy=1.09)
ax = axes[1]; shades = {10: '#9DB7C9', 15: '#3B6F92', 20: '#1F435B'}
for n in (10, 15, 20):
    g = fin[(fin.anchor=='B')&(fin.years==n)].sort_values('rate')
    ax.plot(100*g.rate, g.cap_premium_cny/1e3, color=shades[n], lw=1.6, marker='o', ms=3)
    ax.text(10.25, g.cap_premium_cny.iloc[-1]/1e3, f'{n} years', color=shades[n], fontsize=9, va='center', ha='left')
ax.axhline(300, color=GREY, lw=.9, ls='--'); ax.text(2.1, 308, 'case budget', color=GREY, fontsize=8, ha='left', va='bottom')
ax.set_xlim(1.6, 12.6); ax.set_ylim(-12, 540); ax.set_xticks(range(2, 11, 2)); ax.set_xlabel('Discount rate (%)'); ax.set_ylabel('Cap premium of B (thousand CNY)')
ax.set_title('Costlier or shorter financing enlarges\nthe cap premium', loc='left'); panel_letter(ax, 'b', dx=-0.2, dy=1.09)
finish(fig, 'figure14_cap_and_financing')

# Figure S1 of the Supplementary Material (figureS1_price_cop_maps.png)
# 1. Restricted contract, capped one-way payments, 50 kW mesh, registered CNY 0.30 million budget; archived selection routine.
# 2. Panel a varies electricity price and avoided baseline heat cost; panel b varies the two heat-pump COPs; all other inputs as registered.
# 3. Each cell: network-directed minus source-directed total heat, then data-centre-origin heat (MWh/year), then the selected source under source-directed -> network-directed support (N = no build).
# 4. Shading: sign of the data-centre-origin difference only.
def pale(color, a): return tuple((1-a)+a*v for v in to_rgb(color))
cmap = ListedColormap([pale(ORANGE, .42), '#F5F7F8', pale(BLUE, .30)])
def cell_map(ax, C, xcol, ycol, xs, ys):
    signs = np.zeros((len(ys), len(xs)))
    for iy, yv in enumerate(ys):
        for ix, xv in enumerate(xs):
            r = C[(C.case_id=='restricted_contract')&(np.isclose(C[xcol], xv))&(np.isclose(C[ycol], yv))].iloc[0]
            d, h = r.network_minus_source_heat_mwh, r.network_minus_source_dc_origin_mwh
            signs[iy, ix] = -1 if h < -1e-9 else 1 if h > 1e-9 else 0
            lab = (f'{d:+.0f}\n{h:+.0f}' if (abs(d) > 1e-9 or abs(h) > 1e-9) else '0\n0') + f'\n{r.sel_source} → {r.sel_network}'
            ax.text(ix, iy, lab.replace('-', '−'), ha='center', va='center', fontsize=7, linespacing=1.15)
    ax.imshow(signs, cmap=cmap, vmin=-1, vmax=1, aspect='auto', interpolation='nearest', origin='lower')
    ax.set_xticks(range(len(xs))); ax.set_xticklabels([f'{v:g}' for v in xs]); ax.set_yticks(range(len(ys))); ax.set_yticklabels([f'{v:g}' for v in ys])
    ax.set_xticks(np.arange(-.5, len(xs), 1), minor=True); ax.set_yticks(np.arange(-.5, len(ys), 1), minor=True)
    ax.grid(which='minor', color='white', lw=1.4); ax.tick_params(which='both', length=0)
    for s in ax.spines.values(): s.set_visible(False)
style()
fig, axes = plt.subplots(1, 2, figsize=(FIGW, 3.75)); fig.subplots_adjust(left=.085, right=.99, bottom=.27, top=.88, wspace=.22)
cell_map(axes[0], C3, 'electricity_cny_mwh', 'baseline_heat_cny_mwh', pes, phs)
axes[0].set_xlabel('Electricity price (CNY/MWh)'); axes[0].set_ylabel('Avoided baseline heat cost (CNY/MWh)'); axes[0].set_title('Energy prices', loc='left'); panel_letter(axes[0], 'a', dx=-0.19, dy=1.035)
cell_map(axes[1], C4, 'cop_B', 'cop_A', (4.0, 4.5, 5.0, 6.0), (2.5, 3.0, 3.5, 4.0))
axes[1].set_xlabel('COP of source B'); axes[1].set_ylabel('COP of source A'); axes[1].set_title('Heat-pump performance', loc='left'); panel_letter(axes[1], 'b', dx=-0.16, dy=1.035)
fig.legend(handles=[Patch(facecolor=pale(ORANGE, .42), label='Less DC-origin heat under network-directed support'), Patch(facecolor='#F5F7F8', edgecolor=LIGHT, label='Same'), Patch(facecolor=pale(BLUE, .30), label='More')],
           loc='lower center', bbox_to_anchor=(.54, .075), ncol=3, fontsize=8, columnspacing=1.2, handlelength=1.3)
fig.text(.54, .03, 'Cell lines: network minus source total heat, then DC-origin heat (MWh/year), then source → network selection; N = no build.', ha='center', fontsize=7)
finish(fig, 'figureS1_price_cop_maps')
print('reversal cells: prices', int(C3[C3.case_id=='restricted_contract'].reversal.sum()), 'of 25 | COPs', int(C4[C4.case_id=='restricted_contract'].reversal.sum()), 'of 16')

EF_GAS, EF_COAL = 56.1*3.6/1000/0.90, 94.6*3.6/1000/0.80     # t CO2 per MWh of displaced heat; IPCC 2006 default fuel factors, boiler efficiency 0.90 / 0.80 assumed
GRID_CN = 0.5306                                               # t CO2/MWh, national average 2023 (MEE and NBS announcement)
acct = {'B': E.loc['B (source-directed)'], 'A': E.loc['A (network-directed)']}
def avoided(name, ef_el, ef_h): return ef_h*acct[name].delivered_heat_mwh - ef_el*acct[name].net_electricity_mwh
em = []
for lab, efh in (('gas boiler', EF_GAS), ('coal boiler', EF_COAL)):
    for name in ('B', 'A'):
        em.append({'displaced_heat': lab, 'ef_heat_t_mwh': efh, 'project': name, 'avoided_t_at_zero_grid': avoided(name, 0, efh),
                   'avoided_t_at_china_2023': avoided(name, GRID_CN, efh), 'breakeven_grid_ef_vs_no_build': efh*acct[name].delivered_heat_mwh/acct[name].net_electricity_mwh})
    em.append({'displaced_heat': lab, 'ef_heat_t_mwh': efh, 'project': 'A minus B', 'avoided_t_at_zero_grid': avoided('A', 0, efh)-avoided('B', 0, efh),
               'avoided_t_at_china_2023': avoided('A', GRID_CN, efh)-avoided('B', GRID_CN, efh), 'breakeven_grid_ef_vs_no_build': efh*dQ/dW})
EM = pd.DataFrame(em); EM.to_csv(T/'E_emission_scenarios.csv', index=False); print(EM.round(4).to_string(index=False))

# heat delivered by the project that each grant route selects, three-block and hourly demand (Figure S2b)
bars = []
for prof in ('three_block', 'hourly_2024'):
    g = SEL[(SEL.profile==prof)&(SEL.cop_slope==0)&(SEL.case_id=='restricted_contract')&(SEL.transfer_regime=='directed_capped')].set_index('route')
    for rt in ('source', 'operator'): bars.append((g.loc[rt, 'active_sources'], g.loc[rt, 'annual_source_origin_delivered_mwh'], g.loc[rt, 'annual_electric_origin_delivered_mwh']))
xs = np.array([0, 1, 2.6, 3.6]); s = np.array([b[1] for b in bars]); e = np.array([b[2] for b in bars])
# Figure 15 of the article (figure15_emissions.png)
# 1. Annual energy accounts of the two projects selected at the baseline restricted budget: B (source-directed) and A (network-directed or split).
# 2. Avoided CO2 = displaced backup heat x heat emission factor - (compressor + auxiliary - saved cooling electricity) x grid emission factor.
# 3. Heat emission factors: IPCC 2006 default fuel factors (natural gas 56.1, other bituminous coal 94.6 kg CO2/GJ) with assumed boiler efficiencies 0.90 and 0.80.
# 4. Dotted line: China's 2023 national average grid factor, 0.5306 t CO2/MWh.
style()
fig, axes = plt.subplots(1, 2, figsize=(FIGW, 3.05), sharey=True); fig.subplots_adjust(left=.095, right=.975, bottom=.155, top=.76, wspace=.05)
x = np.linspace(0, 0.8, 161)
for ax, (lab, efh), letter in zip(axes, (('Gas-boiler backup heat', EF_GAS), ('Coal-boiler backup heat', EF_COAL)), 'ab'):
    ax.axhline(0, color=GREY, lw=.6); ax.axvline(GRID_CN, color=INK, lw=.6, ls=':')
    ax.plot(x, avoided('A', x, efh), color=ORANGE, lw=1.7); ax.plot(x, avoided('B', x, efh), color=BLUE, lw=1.7)
    xc = efh*dQ/dW; ax.scatter([xc], [avoided('B', xc, efh)], s=18, facecolors='white', edgecolors=INK, lw=.8, zorder=6)
    ax.annotate(f'equal at {xc:.2f}', (xc, avoided('B', xc, efh)), xytext=(xc+.03, avoided('B', xc, efh)+130), fontsize=8, ha='left', va='bottom', arrowprops=dict(arrowstyle='-', color=INK, lw=.5, shrinkA=1, shrinkB=3))
    ax.text(.805, avoided('B', .8, efh), 'B', color=BLUE, fontsize=9, va='center', ha='left'); ax.text(.805, avoided('A', .8, efh), 'A', color=ORANGE, fontsize=9, va='center', ha='left')
    ax.set_xlim(-.02, .86); ax.set_xticks([0, .2, .4, .6, .8]); ax.set_xlabel('Grid emission factor (t CO$_2$/MWh)')
    ax.set_title(f'{lab} ({efh:.3f} t CO$_2$/MWh)', loc='left'); panel_letter(ax, letter, dx=-0.06 if letter=='b' else -0.17, dy=1.03)
axes[0].text(GRID_CN-.012, 1010, 'China 2023\naverage', fontsize=8, ha='right', va='top')
axes[0].set_ylabel('Avoided CO$_2$ (t/year)'); axes[0].set_ylim(-170, 1080)
fig.text(.095, .925, 'Project A delivers more heat, yet avoids more CO$_2$ than B only where the grid factor\nis below 0.74 of the displaced-heat factor', fontsize=9, ha='left', va='center', linespacing=1.3)
finish(fig, 'figure15_emissions')

# Figure S2 of the Supplementary Material (figureS2_hourly_check.png)
# 1. Hourly demand: Helen district-heating production requirement, complete UTC year 2024 (8784 h), scaled to the constructed 1000 kW peak; three-block demand as registered.
# 2. Panel a: both profiles as duration curves, with the maximum delivered capacities of sources A and B.
# 3. Panel b: heat delivered by the project that each grant route selects at the registered CNY 0.30 million restricted budget (continuous LP, constant COP), split by energy origin.
style()
fig, axes = plt.subplots(1, 2, figsize=(FIGW, 3.0)); fig.subplots_adjust(left=.085, right=.985, bottom=.22, top=.84, wspace=.30)
ax = axes[0]; hrs = np.arange(1, len(Dh)+1)
ax.step([0, 2000, 3500, 8760], [1000, 500, 0, 0], where='post', color=GREY, lw=1.3)
ax.plot(hrs, np.sort(Dh)[::-1], color=TEAL, lw=1.7)
for capv, nm in ((810, 'A'), (675, 'B')):
    ax.axhline(capv, color=INK, lw=.6, ls=':'); ax.text(8700, capv+12, f'capacity {nm}', fontsize=8, ha='right', va='bottom')
ax.text(5350, 330, 'hourly profile,\n2845 MWh', color=TEAL, fontsize=8, ha='left', va='bottom'); ax.text(3700, 500, 'three blocks, 2750 MWh', color=GREY, fontsize=8, ha='left', va='bottom')
ax.set_xlim(0, 8784); ax.set_ylim(-20, 1060); ax.set_xticks([0, 2000, 4000, 6000, 8000]); ax.set_xticklabels(['0', '2k', '4k', '6k', '8k']); ax.set_xlabel('Hours of the year, sorted by demand'); ax.set_ylabel('Heat demand (kW)')
ax.set_title('The hourly profile adds\nlow-load hours', loc='left'); panel_letter(ax, 'a', dx=-0.2, dy=1.09)
ax = axes[1]
ax.bar(xs, s, .62, color=BLUE); ax.bar(xs, e, .62, bottom=s, color=ORANGE)
for xi, si, ei in zip(xs, s, e):
    ax.text(xi, si/2, f'{si:.0f}', ha='center', va='center', color='white', fontsize=8); ax.text(xi, si+ei/2, f'{ei:.0f}', ha='center', va='center', fontsize=8); ax.text(xi, si+ei+45, f'{si+ei:.0f}', ha='center', va='bottom', fontsize=8)
ax.set_xticks(xs); ax.set_xticklabels([f'{"Source" if i%2==0 else "Network"}\n{b[0]}' for i, b in enumerate(bars)])
ax.text(.5, -0.21, 'Three blocks', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=8); ax.text(3.1, -0.21, 'Hourly profile', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=8)
ax.set_ylim(0, 3450); ax.set_xlim(-.6, 4.2); ax.set_ylabel('Delivered heat (MWh/year)')
ax.legend(handles=[Patch(color=BLUE, label='data-centre origin'), Patch(color=ORANGE, label='electricity origin')], loc='upper left', fontsize=8, ncol=2, columnspacing=1.0, handlelength=1.2, borderaxespad=0.1)
ax.set_title('Network-directed support still delivers\nless data-centre-origin heat', loc='left'); panel_letter(ax, 'b', dx=-0.2, dy=1.09)
finish(fig, 'figureS2_hourly_check')

