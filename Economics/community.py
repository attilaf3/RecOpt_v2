"""Master community optimization tariffs and reporting settlement."""

import numpy as np


EPS = 1e-9
LOW_TARIFF_LIMIT_KWH = 2523.0
PRICE_GRID_A_LOW = 36.386
PRICE_GRID_A_HIGH = 70.104
PRICE_GRID_B_LOW = 22.962
PRICE_GRID_B_HIGH = 60.935
PRICE_PV_GRID = 5.25
SHARED_BUYER_LOW = 5.25
SHARED_BUYER_HIGH = 23.527
SHARED_RHD = 29.718


def settle_community_sharing(
    p_shared_in, p_shared_out, p_grid_a, dt, mode,
    a_low_remaining_kwh=None,
):
    """Shared-first A-sáv és eladó–vevő pénzügyi párosítás."""
    steps, users = p_shared_in.shape
    remaining = (
        np.full(users, LOW_TARIFF_LIMIT_KWH)
        if a_low_remaining_kwh is None
        else np.maximum(np.asarray(a_low_remaining_kwh, dtype=float).ravel(), 0.0).copy()
    )
    if remaining.size != users:
        raise ValueError("Az A tarifakeret-maradék hossza hibás.")
    shared_low = np.zeros(users)
    shared_high = np.zeros(users)
    grid_low = np.zeros(users)
    grid_high = np.zeros(users)
    pair_kwh = np.zeros((users, users))
    pair_payment = np.zeros((users, users))

    for t in range(steps):
        e_in = p_shared_in[t] * dt
        e_out = p_shared_out[t] * dt
        low_t = np.minimum(e_in, remaining)
        high_t = e_in - low_t
        remaining -= low_t
        shared_low += low_t
        shared_high += high_t

        e_grid = p_grid_a[t] * dt
        grid_low_t = np.minimum(e_grid, remaining)
        grid_high_t = e_grid - grid_low_t
        remaining -= grid_low_t
        grid_low += grid_low_t
        grid_high += grid_high_t

        sellers = np.flatnonzero(e_out > EPS)
        buyers = np.flatnonzero(e_in > EPS)
        if not len(sellers) or not len(buyers):
            continue
        buyer_value = low_t * SHARED_BUYER_LOW + high_t * SHARED_BUYER_HIGH
        if mode == "proportional":
            for seller in sellers:
                share = e_out[seller] / e_out[sellers].sum()
                pair_kwh[seller, buyers] += share * e_in[buyers]
                pair_payment[seller, buyers] += share * buyer_value[buyers]
        else:
            # Az energiamennyiség kiosztása már equal/no-redistribution. Az
            # eladói oldal tényleges PV-hozzájárulás szerint kap bevételt.
            for seller in sellers:
                share = e_out[seller] / e_out[sellers].sum()
                pair_kwh[seller, buyers] += share * e_in[buyers]
                pair_payment[seller, buyers] += share * buyer_value[buyers]

    buyer_energy = shared_low * SHARED_BUYER_LOW + shared_high * SHARED_BUYER_HIGH
    buyer_rhd = p_shared_in.sum(axis=0) * dt * SHARED_RHD
    return {
        "shared_low_kwh": shared_low,
        "shared_high_kwh": shared_high,
        "grid_a_low_kwh": grid_low,
        "grid_a_high_kwh": grid_high,
        "buyer_energy_ft": buyer_energy,
        "buyer_rhd_ft": buyer_rhd,
        "seller_revenue_ft": pair_payment.sum(axis=1),
        "pair_kwh": pair_kwh,
        "pair_payment_ft": pair_payment,
        "a_low_remaining_kwh": remaining,
    }


def community_household_bill(settlement, u, b_energy, b_low_remaining_kwh, p_pv_export, dt):
    import_a_cost = PRICE_GRID_A_LOW * settlement["grid_a_low_kwh"][u] + PRICE_GRID_A_HIGH * settlement["grid_a_high_kwh"][u]
    b_low_u = min(b_energy, float(b_low_remaining_kwh))
    b_high_u = max(b_energy - b_low_u, 0.0)
    remaining_b = max(float(b_low_remaining_kwh) - b_low_u, 0.0)
    import_b_cost = PRICE_GRID_B_LOW * b_low_u + PRICE_GRID_B_HIGH * b_high_u
    shared_cost = settlement["buyer_energy_ft"][u] + settlement["buyer_rhd_ft"][u]
    export_revenue = float(p_pv_export.sum() * dt * PRICE_PV_GRID)
    bill = import_a_cost + import_b_cost + shared_cost - export_revenue - settlement["seller_revenue_ft"][u]
    return bill, import_a_cost, import_b_cost, shared_cost, export_revenue, remaining_b
