"""Constructed integration experiment; not a calibrated spatial or policy model."""
from itertools import product
import math

TOL_CNY = 1e-6
TOL_ENERGY = 1e-9

def positive(value, label, zero=True):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{label}: finite numeric value required")
    if value < 0 or (not zero and value == 0):
        raise ValueError(f"{label}: invalid sign")
    return value

def validate(cfg):
    if cfg.get("evidence_type") != "scenario":
        raise ValueError("This sandbox only accepts explicitly constructed inputs")
    if cfg.get("currency") != "CNY":
        raise ValueError("Currency must be CNY")
    positive(cfg["annual_discount_rate"], "discount rate")
    if not isinstance(cfg["years"], int) or cfg["years"] < 1:
        raise ValueError("positive integer horizon required")
    if not isinstance(cfg["dispatch_grid_kw"], int) or cfg["dispatch_grid_kw"] < 1:
        raise ValueError("positive integer dispatch grid required")
    for key in ("electricity_cny_mwh", "baseline_heat_cny_mwh", "operator_om_cny_mwh_delivered",
                "aux_mwhe_per_mwh_delivered", "backup_capacity_kw"):
        positive(cfg[key], key)
    if len(cfg["sources"]) != 2 or len({s["id"] for s in cfg["sources"]}) != 2:
        raise ValueError("Exactly two distinct source IDs required")
    for src in cfg["sources"]:
        positive(src["cop"], "COP", False)
        if src["cop"] <= 1:
            raise ValueError("Heat-pump COP must exceed one")
        gamma = positive(src["delivery_fraction"], "delivery fraction", False)
        if gamma > 1:
            raise ValueError("delivery fraction must be <=1")
        for key in ("source_capacity_kw", "hp_capacity_kw_output", "pipe_capacity_kw_output",
                    "cooling_saved_mwhe_per_mwh_source", "source_om_cny_mwh_source",
                    "source_capex_cny", "operator_access_capex_cny"):
            positive(src[key], key)
    if not cfg["blocks"] or len({b["id"] for b in cfg["blocks"]}) != len(cfg["blocks"]):
        raise ValueError("Distinct, nonempty blocks required")
    for block in cfg["blocks"]:
        positive(block["hours"], "block hours", False)
        positive(block["demand_kw"], "block demand")
        if block["demand_kw"] > cfg["backup_capacity_kw"]:
            raise ValueError("Backup cannot meet the common baseline service")
    if abs(sum(b["hours"] for b in cfg["blocks"])-8760) > TOL_ENERGY:
        raise ValueError("Declared synthetic year must contain 8760 hours")
    for case in cfg["cases"]:
        for key in ("operator_shared_capex_cny", "contract_cap_cny_mwh_delivered", "budget_cny"):
            positive(case[key], key)
    if cfg["policy_routes"] != ["none", "source", "operator", "split"]:
        raise ValueError("Unexpected route set")
    return cfg

def annuity(rate, years):
    return years if rate == 0 else -math.expm1(-years*math.log1p(rate))/rate

def delivery_cap(src):
    return src["delivery_fraction"] * min(
        src["source_capacity_kw"] * src["cop"]/(src["cop"]-1),
        src["hp_capacity_kw_output"], src["pipe_capacity_kw_output"])

def energy_from_delivery(delivered_mwh, src):
    if delivered_mwh < 0 or not math.isfinite(delivered_mwh):
        raise ValueError("Nonnegative finite delivered heat required")
    c, g = src["cop"], src["delivery_fraction"]
    source = delivered_mwh*(c-1)/(g*c)
    hp = delivered_mwh/(g*c)
    return {"delivered_mwh": delivered_mwh, "source_mwh": source,
            "hp_electricity_mwh": hp, "hp_output_mwh": source+hp,
            "source_origin_delivered_mwh": g*source,
            "electric_origin_delivered_mwh": g*hp}

def points(limit, step):
    vals = {round(limit, 9), 0.0}
    vals.update(float(v) for v in range(0, math.floor(limit/step)*step+1, step))
    return vals

def block_options(block, sources, step):
    demand = block["demand_kw"]
    caps = [min(demand, delivery_cap(s)) for s in sources]
    aa, bb = points(caps[0], step), points(caps[1], step)
    # Add complementary points without asserting a continuous global optimum.
    aa.update(round(demand-b, 9) for b in tuple(bb) if 0 <= demand-b <= caps[0])
    bb.update(round(demand-a, 9) for a in tuple(aa) if 0 <= demand-a <= caps[1])
    return sorted((a, b) for a in aa for b in bb if a+b <= demand+TOL_ENERGY)

def candidates(cfg):
    options = [block_options(b, cfg["sources"], cfg["dispatch_grid_kw"]) for b in cfg["blocks"]]
    for dispatch in product(*options):
        heat = [sum(flow[i]*b["hours"]/1000 for flow,b in zip(dispatch,cfg["blocks"]))
                for i in range(2)]
        yield dispatch, heat

def pretransfer(cfg, case, heat):
    af = annuity(cfg["annual_discount_rate"], cfg["years"])
    active = [i for i,q in enumerate(heat) if q > TOL_ENERGY]
    energy = [energy_from_delivery(q,s) for q,s in zip(heat,cfg["sources"])]
    source_npv = [0.0, 0.0]
    source_annual = [0.0, 0.0]
    for i in active:
        src, en = cfg["sources"][i], energy[i]
        source_annual[i] = en["source_mwh"]*(
            src["cooling_saved_mwhe_per_mwh_source"]*cfg["electricity_cny_mwh"]
            -src["source_om_cny_mwh_source"])
        source_npv[i] = source_annual[i]*af-src["source_capex_cny"]
    dh_annual = sum(heat)*(
        cfg["baseline_heat_cny_mwh"]-cfg["operator_om_cny_mwh_delivered"]
        -cfg["aux_mwhe_per_mwh_delivered"]*cfg["electricity_cny_mwh"])
    dh_annual -= sum(e["hp_electricity_mwh"] for e in energy)*cfg["electricity_cny_mwh"]
    dh_capex = (case["operator_shared_capex_cny"]+
                sum(cfg["sources"][i]["operator_access_capex_cny"] for i in active)) if active else 0
    dh_npv = dh_annual*af-dh_capex
    return {"active":active, "energy":energy, "source_annual_cash_cny":source_annual,
            "operator_annual_cash_cny":dh_annual, "source_pretransfer_npv_cny":source_npv,
            "operator_pretransfer_npv_cny":dh_npv,
            "resource_cash_npv_cny":sum(source_npv)+dh_npv}

def support(route, budget, active):
    gd, gh = [0.0,0.0], 0.0
    if not active or route == "none":
        return gd, gh
    if route == "source":
        for i in active:
            gd[i] = budget/len(active)
    elif route == "operator":
        gh = budget
    elif route == "split":
        gh = budget/2
        for i in active:
            gd[i] = budget/(2*len(active))
    else:
        raise ValueError("Unknown support route")
    return gd, gh

def participation(pre, gd, gh, upper):
    lower = [max(0.0, -a-g) for a,g in zip(pre["source_pretransfer_npv_cny"],gd)]
    failures = [f"source_{i}_contract_cap" for i in pre["active"]
                if lower[i] > upper[i]+TOL_CNY]
    if sum(lower) > pre["operator_pretransfer_npv_cny"]+gh+TOL_CNY:
        failures.append("operator_participation")
    return {"feasible":not failures, "minimum_payment_pv_cny":lower,
            "payment_upper_pv_cny":upper, "failure_reasons":failures,
            "source_npv_cny":[a+g+p for a,g,p in
                              zip(pre["source_pretransfer_npv_cny"],gd,lower)],
            "operator_npv_cny":pre["operator_pretransfer_npv_cny"]+gh-sum(lower)}

def audit_dispatch(cfg, dispatch):
    for flow, block in zip(dispatch,cfg["blocks"]):
        if len(flow) != 2 or any(v < 0 or not math.isfinite(v) for v in flow):
            raise AssertionError("Invalid source flow")
        if sum(flow) > block["demand_kw"]+TOL_ENERGY:
            raise AssertionError("Shared heat demand overbooked")
        for kw,src in zip(flow,cfg["sources"]):
            en = energy_from_delivery(kw,src)  # same algebra for kW power
            for value,cap in ((en["source_mwh"],src["source_capacity_kw"]),
                              (en["hp_output_mwh"],src["hp_capacity_kw_output"]),
                              (en["hp_output_mwh"],src["pipe_capacity_kw_output"])):
                if value > cap+TOL_ENERGY:
                    raise AssertionError("Equipment/source capacity exceeded")

def row_score(row):
    return (round(row["coalition_private_npv_cny"],6),
            -row["actual_support_cny"], row["annual_delivered_mwh"],
            -len(row["active_sources"]))

def run(cfg):
    validate(cfg)
    demand = sum(b["hours"]*b["demand_kw"]/1000 for b in cfg["blocks"])
    af = annuity(cfg["annual_discount_rate"],cfg["years"])
    rows, benchmarks = {}, {}
    counts = {}
    for case in cfg["cases"]:
        counts[case["id"]] = {r:{"candidates":0,"participation_feasible":0} for r in cfg["policy_routes"]}
        for dispatch, heat in candidates(cfg):
            audit_dispatch(cfg,dispatch)
            pre = pretransfer(cfg,case,heat)
            rawrow = {"dispatch_kw":dispatch, "annual_delivered_by_source_mwh":heat, **pre}
            if (case["id"] not in benchmarks or
                pre["resource_cash_npv_cny"] > benchmarks[case["id"]]["resource_cash_npv_cny"]+TOL_CNY):
                benchmarks[case["id"]] = rawrow
            for route in cfg["policy_routes"]:
                counts[case["id"]][route]["candidates"] += 1
                gd,gh = support(route,case["budget_cny"],pre["active"])
                upper = [case["contract_cap_cny_mwh_delivered"]*q*af for q in heat]
                part = participation(pre,gd,gh,upper)
                if not part["feasible"]:
                    continue
                counts[case["id"]][route]["participation_feasible"] += 1
                payment = part["minimum_payment_pv_cny"]
                spending = sum(gd)+gh
                row = {**rawrow, **part, "case_id":case["id"], "route":route,
                       "evidence_type":"scenario", "active_sources":[cfg["sources"][i]["id"] for i in pre["active"]],
                       "source_grants_cny":gd, "operator_grant_cny":gh,
                       "actual_support_cny":spending,
                       "budget_limit_cny":case["budget_cny"],
                       "unused_budget_cny":case["budget_cny"]-spending,
                       "annual_demand_mwh":demand,"annual_delivered_mwh":sum(heat),
                       "annual_backup_mwh":demand-sum(heat),
                       "annual_hp_electricity_mwh":sum(e["hp_electricity_mwh"] for e in pre["energy"]),
                       "annual_aux_electricity_mwh":sum(heat)*cfg["aux_mwhe_per_mwh_delivered"],
                       "annual_cooling_saved_mwh":sum(e["source_mwh"]*s["cooling_saved_mwhe_per_mwh_source"]
                                                       for e,s in zip(pre["energy"],cfg["sources"])),
                       "minimum_contract_cny_mwh_delivered":[p/(q*af) if q>TOL_ENERGY else None
                                                           for p,q in zip(payment,heat)],
                       "government_npv_cny":-spending,
                       "coalition_private_npv_cny":sum(part["source_npv_cny"])+part["operator_npv_cny"]}
                residual = row["coalition_private_npv_cny"]+row["government_npv_cny"]-pre["resource_cash_npv_cny"]
                if abs(residual) > TOL_CNY:
                    raise AssertionError("Transfer conservation failed")
                if spending > case["budget_cny"]+TOL_CNY:
                    raise AssertionError("Support budget exceeded")
                key = (case["id"],route)
                if key not in rows or row_score(row) > row_score(rows[key]):
                    rows[key] = row
    physical_independent = [
        sum(min(delivery_cap(s),b["demand_kw"])*b["hours"]/1000 for b in cfg["blocks"])
        for s in cfg["sources"]]
    joint_max = sum(min(sum(delivery_cap(s) for s in cfg["sources"]),b["demand_kw"])*b["hours"]/1000
                    for b in cfg["blocks"])
    return {"status":"CONSTRUCTED_INTEGRATION_VALIDATED_NOT_FIELD_CALIBRATED",
            "annuity_factor":af,"objective":"maximum coalition private NPV in the declared finite candidate set",
            "input_evidence_type":"scenario","cases":[rows[(c["id"],r)] for c in cfg["cases"] for r in cfg["policy_routes"]],
            "resource_benchmarks":benchmarks,"candidate_counts":counts,
            "physical_diagnostic":{"independent_by_source_mwh":physical_independent,
                                   "independent_sum_mwh":sum(physical_independent),
                                   "joint_capacity_max_mwh":joint_max,
                                   "overstatement_fraction_of_joint":(sum(physical_independent)/joint_max-1) if joint_max else None},
            "limitations":["All inputs are constructed","Three constant annual blocks, no calibrated hourly weather/load",
                           "One abstract heat zone, no GIS or actual connection rights","One directional contract payments, coordinated uptake",
                           "No tax/financing/time-varying tariffs or carbon/social-welfare inference",
                           "Discrete candidate maximum, no continuous optimality certificate",
                           "Real policy eligibility and payment records are not supplied"]}
