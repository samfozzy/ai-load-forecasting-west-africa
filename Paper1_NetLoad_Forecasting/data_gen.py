"""
Synthetic, physically grounded hourly dataset for the Pwalugu PV+BESS
net-load forecasting case study (revised pipeline, December 2026).

This is a SIMULATION. The plant is not yet in commercial operation and no
SCADA record exists. Plant parameters and the annual-energy calibration
target come from the project tender documents (PVSyst v8.0.13 report,
Comprehensive Design Description, Schedule of Guaranteed Technical
Characteristics). Regional demand is scaled from published Energy
Commission of Ghana figures. All stochastic components are documented
below and in Section 3 of the manuscript.

Usage:  python data_gen.py  [outdir]
"""
import sys, json
import numpy as np
import pandas as pd

SEED = 42

# ---------------- Site and plant (tender documents) ----------------
LAT = 10.59            # deg N (PVSyst report)
LON_W = 0.76           # deg W (PVSyst report)
STD_MERIDIAN_W = 0.0   # GMT, Ghana standard time
C_DC = 50.0            # MWp
C_AC = 44.0            # MW, five 8.8 MW inverter stations
PR_Y1 = 0.8051         # Year-1 performance ratio (PVSyst / Design Description)
GAMMA_T = 0.0026       # 1/degC, tendered module temperature coefficient
NOCT = 45.0            # degC, assumed (not stated in documents reviewed)
E_TARGET_MWH = 83335.0 # full-plant Year-1 energy (Design Description)
GHI_TARGET = 2030.3    # kWh/m2/yr, project irradiance basis (SolarGIS)
TAU = 0.80             # clear-sky broadband transmittance
BESS_P = 15.0          # MW
BESS_E = 25.0          # MWh usable
ETA_DIS, ETA_CH = 0.9901, 0.9882   # guaranteed conversion efficiencies
CHARGE_FRAC = 0.5      # share of PV allocated to charging in the solar window

# ---------------- Regional demand (published figures + assumptions) -----
NATIONAL_AVG_MW = 2784.74   # EC Wholesale Market Bulletin, Sept 2025
NEDCO_SHARE = 0.109
UE_SHARE_OF_NEDCO = 0.15    # assumption
LOAD_FACTOR = 0.65          # assumption
GROWTH = 0.07               # per year, assumption
TEMP_SENS = 0.008           # fractional demand change per degC of daily-mean
                            # temperature above the seasonal norm (cooling), assumption

N_YEARS = 3
PEAK_AMP = 0.35
HOURS = N_YEARS * 365 * 24


def equation_of_time_min(n):
    """Spencer (1971) series, minutes."""
    B = 2 * np.pi * (n - 1) / 365.0
    return 229.18 * (0.000075 + 0.001868 * np.cos(B) - 0.032077 * np.sin(B)
                     - 0.014615 * np.cos(2 * B) - 0.040849 * np.sin(2 * B))


def solar_geometry(n, t_std_h):
    """Cooper declination, apparent solar time with longitude and EoT corrections.
    Returns sin(altitude) clipped at zero."""
    decl = np.radians(23.45 * np.sin(np.radians(360.0 * (284 + n) / 365.0)))
    t_solar = t_std_h + (4.0 * (STD_MERIDIAN_W - LON_W) + equation_of_time_min(n)) / 60.0
    omega = np.radians(15.0 * (t_solar - 12.0))
    phi = np.radians(LAT)
    s = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(omega)
    return np.maximum(s, 0.0)


def seasonal_kt(doy, level):
    """Seasonal mean clearness: rainy-season dip centred on day 200 (July),
    Harmattan haze Dec-Feb, clearest Mar-Apr."""
    rainy = 0.5 * (1 + np.cos(2 * np.pi * (doy - 200) / 365.0))
    m = level - 0.22 * rainy
    harm = (doy >= 335) | (doy <= 45)
    return np.where(harm, m - 0.07, m)


def build(level=0.72, K=1.0, seed=SEED, peak_amp=0.35):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01 00:00", periods=HOURS, freq="h")
    # use a 365-day year throughout (drop calendar leap effects for the generator)
    day = np.arange(HOURS) // 24
    doy = (day % 365) + 1
    hour = np.arange(HOURS) % 24
    t_mid = hour + 0.5                       # hourly mean at mid-hour

    # ---- irradiance ----
    sin_alt = solar_geometry(doy.astype(float), t_mid)
    I0 = 1361.0 * (1 + 0.033 * np.cos(np.radians(360.0 * doy / 365.0)))
    ghi_clear = I0 * sin_alt * TAU

    n_days = HOURS // 24
    ddoy = (np.arange(n_days) % 365) + 1
    kt_mean = seasonal_kt(ddoy, level)
    kt_day = np.empty(n_days)
    kt_day[0] = kt_mean[0]
    for i in range(1, n_days):
        kt_day[i] = kt_mean[i] + 0.6 * (kt_day[i - 1] - kt_mean[i - 1]) + rng.normal(0, 0.06)
    kt_day = np.clip(kt_day, 0.15, 0.95)
    kt = np.clip(kt_day[day] + rng.normal(0, 0.05, HOURS), 0.05, 1.0)
    ghi = ghi_clear * kt

    # synthetic day-ahead NWP clearness forecast (used only in the
    # weather-informed sensitivity experiment): daily clearness with error
    kt_day_fc = np.clip(kt_day + rng.normal(0, 0.12, n_days), 0.10, 0.95)
    ghi_fc = ghi_clear * kt_day_fc[day]

    # ---- ambient temperature ----
    t_seas = 29.5 + 5.5 * np.cos(2 * np.pi * (doy - 95) / 365.0)
    t_dev_day = np.zeros(n_days)
    for i in range(1, n_days):
        t_dev_day[i] = 0.7 * t_dev_day[i - 1] + rng.normal(0, 0.9)
    t_amb = t_seas + t_dev_day[day] + 6.5 * np.sin(np.radians(15 * (hour - 9))) \
        + rng.normal(0, 0.8, HOURS)

    # ---- PV ----
    t_cell = t_amb + (NOCT - 20.0) / 800.0 * ghi
    f_T = 1 - GAMMA_T * np.maximum(t_cell - 25.0, 0)
    # PR already contains annual thermal loss: normalise the thermal term to an
    # irradiance-weighted mean of one so it only redistributes losses in time
    f_T_norm = f_T / (np.sum(f_T * ghi) / np.sum(ghi))
    pv_dc = C_DC * (ghi / 1000.0) * PR_Y1 * K * f_T_norm
    pv = np.clip(pv_dc, 0, C_AC)

    # ---- demand ----
    dow = (np.arange(HOURS) // 24 + idx[0].dayofweek) % 7
    shape = (0.55 + 0.10 * np.exp(-0.5 * ((hour - 7) / 2.0) ** 2)
             + 0.08 * np.exp(-0.5 * ((hour - 13) / 2.5) ** 2)
             + peak_amp * np.exp(-0.5 * ((hour - 19.5) / 2.0) ** 2)
             - 0.20 * np.exp(-0.5 * ((hour - 3) / 2.5) ** 2))
    weekend = np.where(dow >= 5, 0.90, 1.0)
    season = 1 + 0.06 * np.cos(2 * np.pi * (doy - 100) / 365.0)
    growth = (1 + GROWTH) ** (np.arange(HOURS) / (365 * 24))
    temp_resp = 1 + TEMP_SENS * t_dev_day[day]
    # AR(1) hourly residual (unobserved drivers)
    e = np.zeros(HOURS)
    eps = rng.normal(0, 0.022, HOURS)
    for i in range(1, HOURS):
        e[i] = 0.5 * e[i - 1] + eps[i]
    base = shape * weekend * season * temp_resp * (1 + e)
    avg_target = NATIONAL_AVG_MW * NEDCO_SHARE * UE_SHARE_OF_NEDCO   # 45.5 MW
    y1 = slice(0, 365 * 24)
    demand = base * growth
    demand *= avg_target / demand[y1].mean()

    net_load = demand - pv

    # ---- rule-based BESS (input feature only; not removed from target) ----
    soc = np.zeros(HOURS)
    s = 0.2 * BESS_E
    for i in range(HOURS):
        h = hour[i]
        if 10 <= h < 15 and pv[i] > 2.0 and s < BESS_E:
            c = min(BESS_P, CHARGE_FRAC * pv[i], (BESS_E - s) / ETA_CH)
            s += c * ETA_CH
        elif 17 <= h < 22 and s > 0:
            d = min(BESS_P, s * ETA_DIS)
            s -= d / ETA_DIS
        soc[i] = s

    df = pd.DataFrame({
        "timestamp": idx, "hour": hour, "dow": dow, "doy": doy,
        "ghi_wm2": ghi, "ghi_fc_wm2": ghi_fc, "ghi_clear_wm2": ghi_clear,
        "t_amb_c": t_amb, "clearness_index": kt,
        "pv_mw": pv, "demand_mw": demand, "net_load_mw": net_load,
        "bess_soc_mwh": soc,
    })
    df["month"] = np.minimum(((doy - 1) // 30.42).astype(int) + 1, 12)
    df["is_weekend"] = (dow >= 5).astype(int)
    return df


def calibrate():
    """0) choose evening-peak amplitude so the Year-1 load factor equals the assumed 0.65;
    1) choose seasonal clearness level so annual GHI matches the project basis;
    2) choose K so Year-1 energy matches the Design Description target."""
    global PEAK_AMP
    lo, hi = 0.05, 0.60
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        d = build(peak_amp=mid).demand_mw.values[:8760]
        if d.mean() / d.max() > LOAD_FACTOR:
            lo = mid
        else:
            hi = mid
    PEAK_AMP = 0.5 * (lo + hi)
    lo, hi = 0.55, 0.85
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        g = build(level=mid, peak_amp=PEAK_AMP).ghi_wm2.values[:8760].sum() / 1000.0
        if g < GHI_TARGET:
            lo = mid
        else:
            hi = mid
    level = 0.5 * (lo + hi)
    df1 = build(level=level, K=1.0, peak_amp=PEAK_AMP)
    e1 = df1.pv_mw.values[:8760].sum()
    K = E_TARGET_MWH / e1
    for _ in range(6):  # refine for clipping non-linearity
        e = build(level=level, K=K, peak_amp=PEAK_AMP).pv_mw.values[:8760].sum()
        K *= E_TARGET_MWH / e
    return level, K, PEAK_AMP


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    level, K, amp = calibrate()
    df = build(level=level, K=K, peak_amp=amp)
    df.to_csv(f"{out}/pwalugu_synthetic_dataset.csv", index=False)
    y1 = df.iloc[:8760]
    summary = {
        "kt_level": level, "K": K, "evening_peak_amplitude": amp,
        "ghi_annual_kwh_m2_y1": y1.ghi_wm2.sum() / 1000,
        "pv_energy_mwh_y1": y1.pv_mw.sum(),
        "pv_peak_mw": df.pv_mw.max(),
        "hours_at_ac_limit": int((df.pv_mw >= C_AC - 1e-6).sum()),
        "capacity_factor_ac_y1": y1.pv_mw.mean() / C_AC,
        "specific_yield_kwh_kwp_y1": y1.pv_mw.sum() / C_DC,
        "demand_mean_y1": y1.demand_mw.mean(), "demand_peak_y1": y1.demand_mw.max(),
        "load_factor_y1": y1.demand_mw.mean() / y1.demand_mw.max(),
        "demand_mean_y3": df.iloc[2 * 8760:].demand_mw.mean(),
        "net_load_min": df.net_load_mw.min(), "net_load_mean": df.net_load_mw.mean(),
        "net_load_max": df.net_load_mw.max(),
        "neg_net_load_hours": int((df.net_load_mw < 0).sum()),
        "pv_share_of_demand_energy": df.pv_mw.sum() / df.demand_mw.sum(),
        "max_hourly_pv_to_demand": float((df.pv_mw / df.demand_mw).max()),
        "soc_mean": df.bess_soc_mwh.mean(),
        "rte": ETA_CH * ETA_DIS,
        "ghi_fc_daily_rel_rmse": float(np.sqrt(np.mean((df.groupby(df.index // 24).ghi_fc_wm2.sum()
                                       - df.groupby(df.index // 24).ghi_wm2.sum()) ** 2))
                                       / df.groupby(df.index // 24).ghi_wm2.sum().mean()),
    }
    json.dump(summary, open(f"{out}/dataset_summary.json", "w"), indent=2)
    for k, v in summary.items():
        print(f"{k:32s} {v}")
