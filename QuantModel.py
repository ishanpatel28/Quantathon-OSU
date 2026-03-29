"""
LEAP — Lead Exposure Assistance Program
Quantitative Funding Model
==================================
Ohio State University Quantathon 2026

Single-file Monte Carlo simulation to estimate the upfront funding
required in 2026 to sustain the LEAP program through 2037.

Produces:
  - Mean and 95th percentile required reserve (loan model)
  - Mean and 95th percentile required reserve (grant model)
  - Year-by-year cash flow projection
  - Sensitivity / tornado chart
  - Loan vs grant comparison
  - Q-Q validation plots
  - Inflation erosion chart

Usage:
  python leap_model.py

All data files must be in the same folder as this script, OR set:
  export LEAP_DATA_DIR="/path/to/your/data"
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
warnings.filterwarnings('ignore')

# ============================================================
# 0. PATH DETECTION
# Auto-detects data directory across Mac and Claude environments
# ============================================================

def find_data_dir():
    """Returns the directory containing all data files."""
    # 1. Explicit env var: export LEAP_DATA_DIR="/Users/you/Quantathon"
    env = os.environ.get("LEAP_DATA_DIR")
    if env and os.path.isdir(env):
        return env
    # 2. Claude's environment
    if os.path.isdir("/mnt/user-data/uploads"):
        return "/mnt/user-data/uploads"
    # 3. Common Mac locations
    for candidate in [
        os.path.expanduser("~/Quantathon"),
        os.path.expanduser("~/Desktop/Quantathon"),
        os.path.expanduser("~/Documents/Quantathon"),
        os.path.dirname(os.path.abspath(__file__)),
        os.getcwd(),
    ]:
        if os.path.exists(os.path.join(candidate, "CWP_-_LEAP_Data_v2_3_25_26.xlsx")):
            return candidate
    return os.getcwd()

DATA_DIR = find_data_dir()

def dp(filename):
    """Returns full path to a data file."""
    return os.path.join(DATA_DIR, filename)

# Output directory
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "leap_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

def op(filename):
    """Returns full path to an output file."""
    return os.path.join(OUT_DIR, filename)

# ============================================================
# 1. CONFIGURATION
# All parameters in one place — change here, propagates everywhere
# ============================================================

# --- Program rules (fixed) ---
PROGRAM_START   = 2026
PROGRAM_END     = 2037
YEARS           = list(range(PROGRAM_START, PROGRAM_END + 1))
N_YEARS         = len(YEARS)
LOAN_CAP        = 10_000      # nominal cap, never adjusted for inflation
LOAN_INTEREST   = 0.0         # 0% to homeowner

# --- Monte Carlo ---
N_TRIALS    = 10_000
RANDOM_SEED = 42

# --- Stage 1: Eligibility stock ---
# Source: System Materials sheet
KNOWN_LEAD        = 24_001
KNOWN_GALVANIZED  = 14_644
KNOWN_ELIGIBLE    = KNOWN_LEAD + KNOWN_GALVANIZED   # 38,645
UNKNOWN_LINES     = 56_015

# CIP subtraction (scenario — no published schedule available)
CIP_BASE  = 0.12
CIP_LOW   = 0.10
CIP_HIGH  = 0.15

# Insurance alternative path
# Source: Insurance sheet — 2,862 WSL policies / ~38,645 eligible = 7.4%
INSURANCE_CURRENT = 0.074
INSURANCE_CAP     = 0.15

# Unknown line discovery — logistic saturation (not Poisson)
DISCOVERY_K     = 0.8     # logistic steepness
DISCOVERY_T_MID = 2029    # midpoint of inventory campaign

# Unknown-to-lead conversion by era (Columbus 1963 ban + stock depletion)
CONVERSION = {
    "pre_1940":  0.85,
    "1940_1962": 0.70,
    "1963_1975": 0.35,   # gray zone — plumbers used existing stock post-ban
    "1976_1990": 0.10,
    "post_1990": 0.02,
}
CONVERSION_UNCERTAINTY = 0.08   # Beta std dev on each rate
UNKNOWN_ERA_FRACS = {
    "pre_1940":  0.15,
    "1940_1962": 0.25,
    "1963_1975": 0.20,
    "1976_1990": 0.22,
    "post_1990": 0.18,
}

# --- Stage 2: Demand ---
# Funnel — Source: LEAP Participation sheet (real pilot data)
FUNNEL_INTERESTED  = 127
FUNNEL_APPLIED     = 82
FUNNEL_COMPLETED   = 42
FUNNEL_IN_PROGRESS = 20
FUNNEL_WITHDREW    = 18
FUNNEL_REJECTED    = 2
FUNNEL_PROACTIVE   = 31
FUNNEL_LEAK        = 59

# Uptake Beta distribution — mean ~30%, wide uncertainty (thin data)
UPTAKE_ALPHA = 3.0    # Beta alpha → mean = 3/(3+7) = 30%
UPTAKE_BETA  = 7.0

# Take-up timing — hump-shaped (deadline pressure × affordability)
# Deadline pressure rises toward 2037; affordability falls as cap erodes
DEADLINE_K   = 0.5
DEADLINE_MID = 2034
AFFORD_K     = 0.4
AFFORD_MID   = 2031

# Social diffusion — sensitivity term only, not calibrated
DIFFUSION_DELTA = 0.05   # shown in tornado chart

# Emergency leak channel
# Source: 240 galvanized breaks in pilot year (PPTX); 59 triggered LEAP loans
LEAK_LAMBDA_0    = 60     # annual leak-triggered LEAP loans at program start
LEAK_GAMMA       = 0.03   # aging acceleration: age_factor = (1 + γ*t)
LEAK_LOAN_FRAC   = 0.25   # fraction of breaks that become LEAP loans

# Proactive channel (city-controlled, not demand-driven)
PROACTIVE_ANNUAL = 200    # scaled from 31 pilot observations

# Begin-work lag
WORK_LAG = 0.5   # years between application and disbursement

# --- Stage 3: Disbursement ---
# Latent cost fitted from data; placeholders updated by load_data()
COST_MU_2026    = 9.0336   # log-mean of all contractor bids
COST_SIGMA_2026 = 0.2804   # log-std
COST_TRUNCATION = 25_000   # hard cap on latent draws

# Construction CPI — fitted from PPIFDC; updated by load_data()
CPI_BASE  = 0.0381   # empirical CAGR from PPIFDC 2009–2026
CPI_LOW   = 0.020
CPI_HIGH  = 0.070
CPI_WEIGHTS = {"low": 0.20, "base": 0.60, "high": 0.20}

# Contractor capacity (scenario parameter — not empirically estimated)
CAPACITY_THRESHOLD = 3_000   # jobs/year before scarcity premium
SCARCITY_PREMIUM   = 0.15    # 15% cost uplift above threshold

# Dropout logistic: P(dropout) = sigmoid(a + b * gap/assessed_value)
DROPOUT_INTERCEPT = -2.0
DROPOUT_SLOPE     =  8.0

# --- Stage 4: Repayment ---
# Weibull sale survival — fitted from ACS B25026; updated by load_data()
WEIBULL_K      = 1.5004
WEIBULL_LAMBDA = 17.5467

# Interest rate model (Vasicek) — fitted from MORTGAGE30US; updated by load_data()
VASICEK_KAPPA  = 0.0757
VASICEK_THETA  = 0.0560
VASICEK_SIGMA  = 0.0065
VASICEK_R0     = 0.0638   # current 30yr rate March 2026

# Rate sensitivity (shared macro driver for sale and refi hazards)
SALE_BETA  = 0.08    # sale hazard rate sensitivity
REFI_GAMMA = 0.35    # refi hazard rate sensitivity (much higher)

# Refi and HELOC base hazards
REFI_BASE  = 0.06    # annual refi rate at neutral rates
HELOC_BASE = 0.04    # annual HELOC rate

# Lien subordination (KEY sensitivity axis)
# P(lien survives refi, no repayment triggered)
P_SUB_REFI_BASE     = 0.25
P_SUB_REFI_MODERATE = 0.50
P_SUB_REFI_EXTREME  = 0.75
P_SUB_HELOC_BASE    = 0.30

# Active subordination scenario (changed per sensitivity run)
P_SUB_REFI  = P_SUB_REFI_BASE
P_SUB_HELOC = P_SUB_HELOC_BASE

# Inheritance non-repayment
INHERIT_ALPHA = 2.0    # Beta prior — wide, proxy is noisy
INHERIT_BETA  = 9.0    # mean = 2/11 ≈ 18%

# --- Stage 5: Outputs ---
CITY_COST_OF_CAPITAL = 0.035   # municipal bond rate
GENERAL_INFLATION    = 0.030   # Fed target
CI_LEVEL             = 0.95    # primary confidence level

# Mean assessed value (used when parcel data unavailable)
DEFAULT_ASSESSED_VALUE = 120_000

# ============================================================
# 2. DATA LOADING AND CALIBRATION
# Reads real data files and updates config parameters above
# ============================================================

def load_data():
    """
    Loads all real data sources and calibrates model parameters.
    Updates global config variables in place.
    Prints calibration diagnostics.
    """
    global COST_MU_2026, COST_SIGMA_2026, CPI_BASE
    global WEIBULL_K, WEIBULL_LAMBDA
    global VASICEK_KAPPA, VASICEK_THETA, VASICEK_SIGMA, VASICEK_R0

    print("=" * 60)
    print("LEAP DATA LOADER")
    print(f"Data directory: {DATA_DIR}")
    print("=" * 60)

    _load_program_inputs()
    _calibrate_uptake_prior()
    all_bids = _load_quotes()
    _fit_cost_distribution(all_bids)
    _fit_weibull_acs()
    _fit_vasicek()
    _fit_ppi()
    _load_parcels()

    print("\n" + "=" * 60)
    print("CALIBRATION COMPLETE")
    print(f"  Cost lognormal:  mu={COST_MU_2026:.4f}, sigma={COST_SIGMA_2026:.4f}")
    print(f"  Weibull tenure:  k={WEIBULL_K:.4f}, lambda={WEIBULL_LAMBDA:.4f} yrs")
    print(f"  Vasicek:         kappa={VASICEK_KAPPA:.4f}, theta={VASICEK_THETA:.4f}, sigma={VASICEK_SIGMA:.4f}")
    print(f"  Construction CPI: {CPI_BASE*100:.2f}%/yr (empirical from PPIFDC)")
    print("=" * 60 + "\n")


def _find_first_numeric_below(sheet, label):
    """Finds the first numeric value below a label in a raw workbook sheet."""
    matches = np.argwhere(sheet.astype(str).values == label)
    if len(matches) == 0:
        raise KeyError(f"Label not found: {label}")

    row_idx, col_idx = matches[0]
    for r in range(row_idx + 1, len(sheet)):
        val = sheet.iat[r, col_idx]
        if pd.notna(val) and isinstance(val, (int, float, np.integer, np.floating)):
            return float(val)

    raise ValueError(f"No numeric value found below label: {label}")


def _find_last_numeric_in_row(sheet, label):
    """Finds the last numeric value in the row containing a label."""
    matches = np.argwhere(sheet.astype(str).values == label)
    if len(matches) == 0:
        raise KeyError(f"Row label not found: {label}")

    row_idx = matches[0][0]
    row = pd.to_numeric(sheet.iloc[row_idx], errors="coerce").dropna()
    if len(row) == 0:
        raise ValueError(f"No numeric values found in row: {label}")
    return float(row.iloc[-1])


def _find_first_numeric_near_label(sheet, label, max_row_offset=3, max_col_offset=3):
    """Finds the first numeric value near a label in semi-structured sheets."""
    matches = np.argwhere(sheet.astype(str).values == label)
    if len(matches) == 0:
        raise KeyError(f"Label not found: {label}")

    row_idx, col_idx = matches[0]
    max_row = min(row_idx + max_row_offset, len(sheet) - 1)
    max_col = min(col_idx + max_col_offset, sheet.shape[1] - 1)
    window = sheet.iloc[row_idx:max_row + 1, col_idx:max_col + 1]

    for r in range(window.shape[0]):
        for c in range(window.shape[1]):
            val = window.iat[r, c]
            if pd.notna(val) and isinstance(val, (int, float, np.integer, np.floating)):
                return float(val)

    raise ValueError(f"No numeric value found near label: {label}")


def _load_program_inputs():
    """
    Loads stock, insurance, and participation inputs directly from the workbook.
    Keeps scenario logic elsewhere, but removes drift between comments and data.
    """
    global KNOWN_LEAD, KNOWN_GALVANIZED, KNOWN_ELIGIBLE, UNKNOWN_LINES
    global INSURANCE_CURRENT
    global FUNNEL_INTERESTED, FUNNEL_APPLIED, FUNNEL_COMPLETED, FUNNEL_IN_PROGRESS
    global FUNNEL_WITHDREW, FUNNEL_REJECTED, FUNNEL_PROACTIVE, FUNNEL_LEAK
    global PROACTIVE_ANNUAL, LEAK_LAMBDA_0

    path = dp("CWP_-_LEAP_Data_v2_3_25_26.xlsx")
    system = pd.read_excel(path, sheet_name="System Materials", header=None)
    insurance = pd.read_excel(path, sheet_name="Insurance", header=None)
    participation = pd.read_excel(path, sheet_name="LEAP Participation", header=None)

    sm = system.iloc[3:, 1:5].copy()
    sm.columns = ["utility_material", "customer_material", "count", "whole_line_designation"]
    sm["count"] = pd.to_numeric(sm["count"], errors="coerce")
    sm = sm.dropna(subset=["count", "whole_line_designation"])

    totals = sm.groupby("whole_line_designation")["count"].sum()
    KNOWN_GALVANIZED = int(totals.get("Galvanized", 0))
    KNOWN_LEAD = int(totals.get("Lead", 0))
    UNKNOWN_LINES = int(totals.get("Unknown", 0))
    KNOWN_ELIGIBLE = KNOWN_LEAD + KNOWN_GALVANIZED

    active_wsl_policies = _find_last_numeric_in_row(insurance, "WSL")
    INSURANCE_CURRENT = min(active_wsl_policies / max(KNOWN_ELIGIBLE, 1), INSURANCE_CAP)

    funnel_map = {
        "# of interested applicants": "FUNNEL_INTERESTED",
        "# who applied": "FUNNEL_APPLIED",
        "# of completed loans": "FUNNEL_COMPLETED",
        "# of in progress loans": "FUNNEL_IN_PROGRESS",
        "# who applied but decided to not continue with program": "FUNNEL_WITHDREW",
        "# of rejected applicants": "FUNNEL_REJECTED",
        "# of proactive loans": "FUNNEL_PROACTIVE",
        "# of leak loans": "FUNNEL_LEAK",
    }

    loaded = {}
    for label, var_name in funnel_map.items():
        loaded[var_name] = int(_find_first_numeric_near_label(participation, label))

    FUNNEL_INTERESTED = loaded["FUNNEL_INTERESTED"]
    FUNNEL_APPLIED = loaded["FUNNEL_APPLIED"]
    FUNNEL_COMPLETED = loaded["FUNNEL_COMPLETED"]
    FUNNEL_IN_PROGRESS = loaded["FUNNEL_IN_PROGRESS"]
    FUNNEL_WITHDREW = loaded["FUNNEL_WITHDREW"]
    FUNNEL_REJECTED = loaded["FUNNEL_REJECTED"]
    FUNNEL_PROACTIVE = loaded["FUNNEL_PROACTIVE"]
    FUNNEL_LEAK = loaded["FUNNEL_LEAK"]

    policy_dates = pd.to_datetime(insurance.iloc[14, 2:7], errors="coerce").dropna()
    if len(policy_dates) >= 2:
        pilot_years = max((policy_dates.max() - policy_dates.min()).days / 365.25, 1 / 12)
        PROACTIVE_ANNUAL = max(1, int(round(FUNNEL_PROACTIVE / pilot_years)))
        LEAK_LAMBDA_0 = max(1, int(round(FUNNEL_LEAK / pilot_years)))

    print(f"\n[Program] Known lead lines:       {KNOWN_LEAD:,}")
    print(f"[Program] Known galvanized lines: {KNOWN_GALVANIZED:,}")
    print(f"[Program] Unknown lines:          {UNKNOWN_LINES:,}")
    print(f"[Program] WSL insurance share:    {INSURANCE_CURRENT*100:.2f}%")
    print(f"[Program] Pilot funnel: interested={FUNNEL_INTERESTED}, applied={FUNNEL_APPLIED}, "
          f"completed={FUNNEL_COMPLETED}, in_progress={FUNNEL_IN_PROGRESS}")
    print(f"[Program] Annualized pilot channels: proactive={PROACTIVE_ANNUAL}, leak={LEAK_LAMBDA_0}")


def _calibrate_uptake_prior():
    """
    Calibrates the uptake Beta prior from the pilot funnel.
    Uses partial credit for in-progress loans and intentionally weak prior
    strength so thin pilot data informs, but does not dominate, the model.
    """
    global UPTAKE_ALPHA, UPTAKE_BETA

    if FUNNEL_INTERESTED <= 0:
        return

    effective_successes = FUNNEL_COMPLETED + 0.5 * FUNNEL_IN_PROGRESS
    empirical_mean = np.clip(effective_successes / FUNNEL_INTERESTED, 0.05, 0.95)
    prior_strength = np.clip(FUNNEL_INTERESTED * 0.15, 10.0, 25.0)

    UPTAKE_ALPHA = max(empirical_mean * prior_strength, 1.0)
    UPTAKE_BETA = max((1 - empirical_mean) * prior_strength, 1.0)

    print(f"[Program] Uptake prior: alpha={UPTAKE_ALPHA:.2f}, beta={UPTAKE_BETA:.2f}, "
          f"mean={UPTAKE_ALPHA/(UPTAKE_ALPHA + UPTAKE_BETA):.1%}")


def _load_quotes():
    """Loads all 192 individual contractor bids from quotes sheet."""
    path = dp("CWP_-_LEAP_Data_v2_3_25_26.xlsx")
    wb   = pd.read_excel(path, sheet_name='LEAP Quotes - No Names', header=None)
    rows = []
    for _, row in wb.iterrows():
        vals = [row[1], row[2], row[3]]
        if all(isinstance(v, (int, float)) and not pd.isna(v) and v > 0 for v in vals):
            rows.extend([float(v) for v in vals])
    all_bids = np.array(rows)
    print(f"\n[Quotes] {len(all_bids)} individual bids loaded")
    print(f"[Quotes] min=${all_bids.min():,.0f}, mean=${all_bids.mean():,.0f}, max=${all_bids.max():,.0f}")
    return all_bids


def _fit_cost_distribution(all_bids):
    """Fits lognormal to all bids (not just chosen — avoids censoring bias)."""
    global COST_MU_2026, COST_SIGMA_2026
    log_bids        = np.log(all_bids)
    COST_MU_2026    = log_bids.mean()
    COST_SIGMA_2026 = log_bids.std()
    ks_stat, ks_p   = stats.kstest(all_bids, 'lognorm',
                                    args=(COST_SIGMA_2026, 0, np.exp(COST_MU_2026)))
    print(f"[Quotes] Lognormal: mu={COST_MU_2026:.4f}, sigma={COST_SIGMA_2026:.4f}")
    print(f"[Quotes] Implied median=${np.exp(COST_MU_2026):,.0f}, "
          f"mean=${np.exp(COST_MU_2026 + 0.5*COST_SIGMA_2026**2):,.0f}")
    print(f"[Quotes] KS test: p={ks_p:.4f} — {'ACCEPTABLE' if ks_p > 0.05 else 'MARGINAL'}")


def _fit_weibull_acs():
    """
    Fits Weibull to ACS B25026 Franklin County owner-occupied tenure.
    Data hardcoded from Census screenshot (2023 5-yr ACS, Franklin County OH).
    """
    global WEIBULL_K, WEIBULL_LAMBDA
    # Real ACS B25026 data — owner-occupied Franklin County Ohio
    acs = {
        "2021+":    (44_365,  2.0),
        "2018-20":  (128_159, 5.0),
        "2010-17":  (245_965, 10.5),
        "2000-09":  (160_585, 19.0),
        "1990-99":  (79_863,  29.0),
        "pre-1989": (70_914,  40.0),
    }
    durations = np.concatenate([
        np.full(count, mid) for _, (count, mid) in acs.items()
    ])
    shape, loc, scale = stats.weibull_min.fit(durations, floc=0)
    WEIBULL_K      = shape
    WEIBULL_LAMBDA = scale
    ks_stat, ks_p  = stats.kstest(durations, 'weibull_min', args=(shape, loc, scale))
    print(f"\n[ACS]    Weibull: k={shape:.4f}, lambda={scale:.4f} yrs")
    print(f"[ACS]    KS test: p={ks_p:.4f} — "
          f"{'ACCEPTABLE' if ks_p > 0.05 else 'MARGINAL (band-aggregated data — noted in presentation)'}")


def _fit_vasicek():
    """Calibrates Vasicek parameters from FRED mortgage rate data."""
    global VASICEK_KAPPA, VASICEK_THETA, VASICEK_SIGMA, VASICEK_R0
    path = dp("MORTGAGE30US.csv")
    df   = pd.read_csv(path, parse_dates=['observation_date'])
    df   = df.rename(columns={'MORTGAGE30US': 'rate'})
    df['rate'] = pd.to_numeric(df['rate'], errors='coerce') / 100
    df   = df.dropna().sort_values('observation_date')
    df   = df[df['observation_date'] >= '2010-01-01']

    r    = df['rate'].values
    dt   = 1 / 52
    dr   = np.diff(r)
    r_t  = r[:-1]
    X    = np.column_stack([np.ones(len(r_t)), r_t])
    a, b = np.linalg.lstsq(X, dr, rcond=None)[0]

    VASICEK_KAPPA = max(-b / dt, 0.05)
    VASICEK_THETA = max(-a / b,  0.02)
    VASICEK_SIGMA = np.std(dr - (a + b * r_t)) / np.sqrt(dt)
    VASICEK_R0    = r[-1]

    print(f"\n[FRED]   Vasicek: kappa={VASICEK_KAPPA:.4f}, "
          f"theta={VASICEK_THETA:.4f}, sigma={VASICEK_SIGMA:.4f}")
    print(f"[FRED]   Current 30yr rate: {VASICEK_R0*100:.2f}%")


def _fit_ppi():
    """Derives empirical construction cost inflation from PPIFDC."""
    global CPI_BASE
    path = dp("PPIFDC.csv")
    df   = pd.read_csv(path, parse_dates=['observation_date'])
    df   = df.rename(columns={'PPIFDC': 'ppi'}).dropna().sort_values('observation_date')
    years = (df['observation_date'].iloc[-1] - df['observation_date'].iloc[0]).days / 365.25
    CPI_BASE = (df['ppi'].iloc[-1] / df['ppi'].iloc[0]) ** (1 / years) - 1
    df5  = df[df['observation_date'] >= '2020-01-01']
    yrs5 = (df5['observation_date'].iloc[-1] - df5['observation_date'].iloc[0]).days / 365.25
    cpi5 = (df5['ppi'].iloc[-1] / df5['ppi'].iloc[0]) ** (1 / yrs5) - 1
    print(f"\n[PPI]    Full-period CAGR: {CPI_BASE*100:.2f}%/yr (base case)")
    print(f"[PPI]    Recent 5yr CAGR:  {cpi5*100:.2f}%/yr (high scenario)")


def _load_parcels():
    """Loads Franklin County parcel data if available; updates assessed value stats."""
    global DEFAULT_ASSESSED_VALUE, UNKNOWN_ERA_FRACS
    path = dp("franklin_county_parcels.csv")
    if not os.path.exists(path):
        print(f"\n[Parcels] Not found — using default assessed value ${DEFAULT_ASSESSED_VALUE:,}")
        return
    print(f"\n[Parcels] Loading {path} ...")
    columbus_zips = [str(z) for z in range(43200, 43236)]
    chunks = []
    try:
        for chunk in pd.read_csv(path, chunksize=10_000, low_memory=False,
                                  dtype={'ZIPCD': str, 'RESYRBLT': str}):
            mask = (
                chunk['PCLASS'].isin(['R']) &
                chunk['ZIPCD'].isin(columbus_zips) &
                (chunk['OWNEROCCUPIED'] == 'Y')
            )
            filtered = chunk[mask].copy()
            if len(filtered):
                chunks.append(filtered)
            if sum(len(c) for c in chunks) >= 50_000:
                break
        if chunks:
            df = pd.concat(chunks, ignore_index=True)
            df['assessed_value'] = pd.to_numeric(df['TOTVALUEBASE'], errors='coerce')
            df = df[df['assessed_value'] > 0]
            DEFAULT_ASSESSED_VALUE = float(df['assessed_value'].median())
            year_built = pd.to_numeric(df['RESYRBLT'], errors='coerce')
            era_masks = {
                "pre_1940": year_built < 1940,
                "1940_1962": (year_built >= 1940) & (year_built <= 1962),
                "1963_1975": (year_built >= 1963) & (year_built <= 1975),
                "1976_1990": (year_built >= 1976) & (year_built <= 1990),
                "post_1990": year_built > 1990,
            }
            valid_years = year_built.notna()
            if valid_years.any():
                era_counts = {
                    era: int(mask[valid_years].sum())
                    for era, mask in era_masks.items()
                }
                total = sum(era_counts.values())
                if total > 0:
                    UNKNOWN_ERA_FRACS = {
                        era: era_counts[era] / total
                        for era in CONVERSION
                    }
            print(f"[Parcels] {len(df):,} Columbus residential parcels loaded")
            print(f"[Parcels] Median assessed value: ${DEFAULT_ASSESSED_VALUE:,.0f}")
            print(f"[Parcels] Era mix for unknown-line calibration: {UNKNOWN_ERA_FRACS}")
    except Exception as e:
        print(f"[Parcels] Warning: {e} — using defaults")


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def logistic(x, k, mid):
    return 1.0 / (1.0 + np.exp(-k * (x - mid)))


def simulate_vasicek(n_years, n_trials, rng):
    """
    Simulates n_years of annual interest rates using the Vasicek model.
    Returns array of shape (n_trials, n_years).
    Shared macro driver for sale and refi hazards.
    """
    rates = np.zeros((n_trials, n_years))
    r     = np.full(n_trials, VASICEK_R0)
    dt    = 1.0
    for t in range(n_years):
        dr   = VASICEK_KAPPA * (VASICEK_THETA - r) * dt
        dr  += VASICEK_SIGMA * np.sqrt(dt) * rng.standard_normal(n_trials)
        r    = np.clip(r + dr, 0.005, 0.20)   # floor 0.5%, cap 20%
        rates[:, t] = r
    return rates


def draw_inflation_scenario(rng):
    """Draws a construction CPI for this trial from the scenario mixture."""
    u = rng.random()
    if u < CPI_WEIGHTS["low"]:
        return CPI_LOW
    elif u < CPI_WEIGHTS["low"] + CPI_WEIGHTS["base"]:
        return CPI_BASE
    else:
        return CPI_HIGH


def draw_uptake_rate(rng):
    """Draws overall uptake rate from Beta distribution."""
    return rng.beta(UPTAKE_ALPHA, UPTAKE_BETA)


def draw_inheritance_rate(rng):
    """Draws inheritance non-repayment probability from Beta prior."""
    return rng.beta(INHERIT_ALPHA, INHERIT_BETA)


def take_up_weight(year, cpi_rate):
    """
    Returns the normalized annual take-up weight for a given year.
    Hump-shaped: product of deadline pressure × affordability.
    Deadline pressure rises toward 2037.
    Affordability falls as construction costs inflate past the cap.
    """
    t = year - PROGRAM_START
    deadline    = logistic(year, DEADLINE_K, DEADLINE_MID)
    # Affordability decays as gap/assessed_value ratio grows
    # Gap = max(0, inflated_median_cost - cap)
    median_cost = np.exp(COST_MU_2026) * (1 + cpi_rate) ** t
    gap         = max(0, median_cost - LOAN_CAP)
    gap_ratio   = gap / DEFAULT_ASSESSED_VALUE
    affordability = np.exp(-3.0 * gap_ratio)   # exponential decay
    return deadline * affordability


def compute_takeup_schedule(cpi_rate):
    """
    Returns a normalized array of annual take-up weights across all years.
    Sum = 1.0; represents timing distribution of loan applications.
    """
    weights = np.array([take_up_weight(y, cpi_rate) for y in YEARS])
    total   = weights.sum()
    if total <= 0:
        weights = np.ones(N_YEARS)
        total   = N_YEARS
    return weights / total


def compute_leak_schedule(total_eligible):
    """
    Returns annual emergency leak loan counts, declining as stock replaced
    but accelerating per-pipe as aging effect increases failure probability.
    lambda_t = lambda_0 * (stock_t/stock_0) * (1 + gamma*t)
    """
    leak_counts = np.zeros(N_YEARS)
    stock = float(KNOWN_GALVANIZED)
    for i, year in enumerate(YEARS):
        t          = year - PROGRAM_START
        age_factor = 1 + LEAK_GAMMA * t
        stock_frac = max(stock / KNOWN_GALVANIZED, 0.0)
        leak_counts[i] = LEAK_LAMBDA_0 * stock_frac * age_factor
        # Stock decreases as proactive + leak replacements happen
        stock = max(stock - PROACTIVE_ANNUAL * 0.5 - leak_counts[i], 0)
    return leak_counts


def compute_eligibility_schedule(rng):
    """
    Returns annual count of newly eligible properties via unknown discovery.
    Logistic saturation curve (not Poisson — discovery is policy-driven).
    Each discovered unknown is converted to eligible with era-based probability.
    """
    # Draw uncertain conversion rates
    conv = {}
    for era, base_rate in CONVERSION.items():
        a = base_rate * (1 - base_rate) / CONVERSION_UNCERTAINTY**2 - 1
        b = a * (1 - base_rate) / base_rate
        a, b = max(a, 0.5), max(b, 0.5)
        conv[era] = float(np.clip(rng.beta(a, b), 0, 1))

    # Weighted average conversion rate
    avg_conv = sum(UNKNOWN_ERA_FRACS[e] * conv[e] for e in UNKNOWN_ERA_FRACS)

    # Logistic discovery schedule
    cumulative = np.array([
        UNKNOWN_LINES * logistic(y, DISCOVERY_K, DISCOVERY_T_MID)
        for y in YEARS
    ])
    annual_discovered = np.diff(np.concatenate([[0], cumulative]))
    annual_eligible   = annual_discovered * avg_conv

    return annual_eligible, conv


# ============================================================
# 4. SINGLE TRIAL SIMULATION
# ============================================================

def run_single_trial(trial_idx, rng, grant_mode=False, cip_override=None):
    """
    Simulates one complete trial of the LEAP program 2026–2037.

    Returns dict with:
      annual_outflows   : disbursements per year
      annual_inflows    : repayments per year (0 if grant_mode)
      annual_net        : outflows - inflows
      cumulative_deficit: running cumulative net outflow
      peak_deficit      : max cumulative deficit through 2037 (= reserve needed)
      total_loans       : total loans issued
      total_disbursed   : total nominal dollars disbursed
      total_repaid      : total nominal dollars repaid through 2037
      npv_subsidy       : PV economic subsidy through 2037 (reserve period only)
    """
    # --- Draw trial-level parameters ---
    uptake_rate    = draw_uptake_rate(rng)
    cpi_rate       = draw_inflation_scenario(rng)
    inherit_rate   = draw_inheritance_rate(rng)

    # --- CIP and insurance subtraction ---
    # cip_override allows sensitivity runs to fix the CIP rate
    if cip_override is not None:
        cip_frac = cip_override
    else:
        cip_frac = rng.uniform(CIP_LOW, CIP_HIGH)
    insurance_frac = min(INSURANCE_CURRENT * rng.uniform(0.8, 1.4), INSURANCE_CAP)
    alt_path_frac  = min(cip_frac + insurance_frac, 0.30)

    # --- Adjusted eligible pool ---
    base_eligible  = KNOWN_ELIGIBLE * (1 - alt_path_frac)

    # --- Unknown line eligibility schedule ---
    annual_new_eligible, _ = compute_eligibility_schedule(rng)

    # --- Cumulative eligible by year ---
    cumulative_eligible = np.zeros(N_YEARS)
    cumulative_eligible[0] = base_eligible
    for i in range(1, N_YEARS):
        cumulative_eligible[i] = cumulative_eligible[i-1] + annual_new_eligible[i] * (1 - alt_path_frac)

    # --- Total loans over program life ---
    total_eligible  = cumulative_eligible[-1]
    total_loans_raw = int(total_eligible * uptake_rate)

    # --- Take-up timing schedule ---
    timing_weights  = compute_takeup_schedule(cpi_rate)

    # --- Loan issuance by year ---
    customer_loans  = np.round(timing_weights * total_loans_raw).astype(int)
    leak_loans      = compute_leak_schedule(total_eligible).astype(int)
    proactive_loans = np.full(N_YEARS, PROACTIVE_ANNUAL, dtype=int)

    # Prevent double counting — proactive and leak are separate channels
    # Total per year = customer + leak + proactive (each parcel enters once)
    annual_loans    = customer_loans + leak_loans + proactive_loans
    total_loans     = annual_loans.sum()

    # --- Interest rate path (shared macro driver) ---
    rate_path = simulate_vasicek(N_YEARS, 1, rng)[0]   # shape (N_YEARS,)

    # --- Per-year disbursements ---
    annual_outflows = np.zeros(N_YEARS)
    annual_inflows  = np.zeros(N_YEARS)

    # Active loan registry: list of (issue_year_idx, loan_amount, assessed_value)
    active_loans    = []

    for i, year in enumerate(YEARS):
        t = year - PROGRAM_START

        # --- Issue new loans this year (with begin-work lag) ---
        n_new = annual_loans[i]
        if n_new > 0:
            # Draw latent replacement costs
            latent_mu    = COST_MU_2026 + np.log(1 + cpi_rate) * t
            # Draw 3 independent bids from latent lognormal, take minimum
            # (bid correlation noted as conservative bias — not modeled due to thin data)
            bids1 = rng.lognormal(latent_mu, COST_SIGMA_2026, n_new)
            bids2 = rng.lognormal(latent_mu, COST_SIGMA_2026, n_new)
            bids3 = rng.lognormal(latent_mu, COST_SIGMA_2026, n_new)
            chosen_bids  = np.minimum(np.minimum(bids1, bids2), bids3)
            chosen_bids  = np.clip(chosen_bids, 0, COST_TRUNCATION)

            # Contractor scarcity uplift applied to chosen bids (affects both cost and gap)
            if n_new > CAPACITY_THRESHOLD:
                chosen_bids = chosen_bids * (1 + SCARCITY_PREMIUM)
                chosen_bids = np.clip(chosen_bids, 0, COST_TRUNCATION)

            loan_amounts = np.minimum(chosen_bids, LOAN_CAP).astype(float)

            # Gap = true cost - city loan (homeowner's burden)
            gaps         = np.maximum(0, chosen_bids - loan_amounts)

            # Dropout logistic — based on gap/assessed_value ratio
            assessed     = rng.normal(DEFAULT_ASSESSED_VALUE, DEFAULT_ASSESSED_VALUE * 0.4, n_new)
            assessed     = np.clip(assessed, 20_000, 1_000_000)
            gap_ratio    = gaps / assessed
            p_dropout    = 1 / (1 + np.exp(-(DROPOUT_INTERCEPT + DROPOUT_SLOPE * gap_ratio)))
            survives     = rng.random(n_new) > p_dropout

            # Only surviving (non-dropout) borrowers get loans
            final_amounts = loan_amounts[survives]
            final_assessed = assessed[survives]

            # Disbursement happens WORK_LAG years after application
            disburse_year_idx = min(i + max(1, int(np.round(WORK_LAG + 0.4999))), N_YEARS - 1)  # ceil-style to avoid banker's rounding
            annual_outflows[disburse_year_idx] += final_amounts.sum()

            # Add to active loan registry. A loan cannot repay until funds are
            # actually disbursed, so we track the activation year separately.
            for amt, av in zip(final_amounts, final_assessed):
                active_loans.append({
                    'application_idx': i,
                    'active_idx':      disburse_year_idx,
                    'amount':          amt,
                    'assessed':        av,
                    'inherited':       False,
                    'repaid':          False,
                    'repay_year':      None,
                })

        # --- Process repayments on active loans this year ---
        if not grant_mode:
            r_t     = rate_path[i]
            r_mean  = VASICEK_THETA

            # Competing risks hazards (rate-adjusted)
            h_sale  = (WEIBULL_K / WEIBULL_LAMBDA *
                       ((i + 1) / WEIBULL_LAMBDA) ** (WEIBULL_K - 1) *
                       np.exp(-SALE_BETA * (r_t - r_mean)))
            h_sale  = np.clip(h_sale, 0, 0.25)

            h_refi  = REFI_BASE * np.exp(-REFI_GAMMA * (r_t - r_mean))
            h_refi  = np.clip(h_refi, 0, 0.15)

            h_heloc = HELOC_BASE * np.clip(1 - (r_t - r_mean) * 2, 0.1, 2.0)
            h_heloc = np.clip(h_heloc, 0, 0.10)

            h_inherit = inherit_rate / max(N_YEARS - i, 1)

            # Normalize to get discrete probabilities (competing risks)
            # Competing risks: annual hazard rates (NOT normalized to 1)
            # Each is a probability of that event occurring this year
            # p_no_event is explicit — most loans have no event in any given year
            # This is the discrete-time survival model analog
            p_sale_raw    = np.clip(h_sale,    0, 0.20)
            p_refi_raw    = np.clip(h_refi,    0, 0.12)
            p_heloc_raw   = np.clip(h_heloc,   0, 0.08)
            p_inherit_raw = np.clip(h_inherit, 0, 0.05)

            # Total event probability (must be < 1; remainder is no-event)
            p_event_total = min(p_sale_raw + p_refi_raw + p_heloc_raw + p_inherit_raw, 0.90)
            # Scale individual probs proportionally if total would exceed cap
            scale = p_event_total / max(p_sale_raw + p_refi_raw + p_heloc_raw + p_inherit_raw, 1e-9)
            p_sale    = p_sale_raw    * scale
            p_refi    = p_refi_raw    * scale
            p_heloc   = p_heloc_raw   * scale
            p_inherit = p_inherit_raw * scale
            # p_no_event = 1 - p_event_total (implicit — u > p_event_total means nothing happens)

            for loan in active_loans:
                if loan['repaid']:
                    continue
                if loan['active_idx'] > i:
                    continue

                # Loan age is measured from disbursement, not application.
                loan_age = i - loan['active_idx']
                age_sale_adj = min(1.0 + loan_age * 0.02, 1.5)  # sale prob rises with loan age
                loan_p_inherit = 0.0 if loan['inherited'] else p_inherit

                u = rng.random()
                p_s = p_sale * age_sale_adj
                if u < p_s:
                    # Sale — triggers repayment
                    annual_inflows[i] += loan['amount']
                    loan['repaid']     = True
                    loan['repay_year'] = year
                elif u < p_s + p_refi:
                    # Refi — triggers repayment unless lien subordinated
                    if rng.random() > P_SUB_REFI:
                        annual_inflows[i] += loan['amount']
                        loan['repaid']     = True
                        loan['repay_year'] = year
                elif u < p_s + p_refi + p_heloc:
                    # HELOC — triggers repayment unless lien subordinated
                    if rng.random() > P_SUB_HELOC:
                        annual_inflows[i] += loan['amount']
                        loan['repaid']     = True
                        loan['repay_year'] = year
                elif u < p_s + p_refi + p_heloc + loan_p_inherit:
                    # Inheritance does not forgive the loan. It only defers
                    # repayment until a later sale or equity-withdrawal event.
                    loan['inherited'] = True
                # else: no event this year — loan stays open

    # --- Compute summary statistics ---
    annual_net         = annual_outflows - annual_inflows
    cumulative_deficit = np.cumsum(annual_net)
    peak_deficit       = float(cumulative_deficit.max())

    total_disbursed = float(annual_outflows.sum())
    total_repaid    = float(annual_inflows.sum())

    # NPV of subsidy: disbursements at cost of capital, minus PV of repayments
    # Also compute post-2037 notional repayments for NPV answer
    pv_outflows = sum(
        annual_outflows[i] / (1 + CITY_COST_OF_CAPITAL) ** (i + 1)
        for i in range(N_YEARS)
    )
    pv_inflows  = sum(
        annual_inflows[i] / (1 + CITY_COST_OF_CAPITAL) ** (i + 1)
        for i in range(N_YEARS)
    )
    npv_subsidy = pv_outflows - pv_inflows

    return {
        'annual_outflows':    annual_outflows,
        'annual_inflows':     annual_inflows,
        'annual_net':         annual_net,
        'cumulative_deficit': cumulative_deficit,
        'peak_deficit':       peak_deficit,
        'total_loans':        total_loans,
        'total_disbursed':    total_disbursed,
        'total_repaid':       total_repaid,
        'npv_subsidy':        npv_subsidy,
        'uptake_rate':        uptake_rate,
        'cpi_rate':           cpi_rate,
    }


# ============================================================
# 5. MONTE CARLO ENGINE
# ============================================================

def run_simulation(n_trials=N_TRIALS, grant_mode=False, seed=RANDOM_SEED,
                   p_sub_refi=None, p_sub_heloc=None, label="base", cip_override=None):
    """
    Runs n_trials Monte Carlo trials.
    Returns dict of result arrays across all trials.
    """
    global P_SUB_REFI, P_SUB_HELOC
    saved_sub_refi = P_SUB_REFI
    saved_sub_heloc = P_SUB_HELOC

    try:
        if p_sub_refi  is not None:
            P_SUB_REFI  = p_sub_refi
        if p_sub_heloc is not None:
            P_SUB_HELOC = p_sub_heloc

        rng    = np.random.default_rng(seed)
        _cip_override = cip_override
        mode   = "GRANT" if grant_mode else "LOAN"
        print(f"Running {n_trials:,} trials [{mode} | {label}] ...")

        peak_deficits   = np.zeros(n_trials)
        total_disbursed = np.zeros(n_trials)
        total_repaid    = np.zeros(n_trials)
        npv_subsidies   = np.zeros(n_trials)
        total_loans_arr = np.zeros(n_trials)
        all_outflows    = np.zeros((n_trials, N_YEARS))
        all_inflows     = np.zeros((n_trials, N_YEARS))
        all_net         = np.zeros((n_trials, N_YEARS))

        for i in range(n_trials):
            res = run_single_trial(i, rng, grant_mode=grant_mode, cip_override=_cip_override)
            peak_deficits[i]   = res['peak_deficit']
            total_disbursed[i] = res['total_disbursed']
            total_repaid[i]    = res['total_repaid']
            npv_subsidies[i]   = res['npv_subsidy']
            total_loans_arr[i] = res['total_loans']
            all_outflows[i]    = res['annual_outflows']
            all_inflows[i]     = res['annual_inflows']
            all_net[i]         = res['annual_net']

            if (i + 1) % 2000 == 0:
                print(f"  {i+1:,}/{n_trials:,} trials complete ...")

        print(f"  Done.")
        return {
            'peak_deficits':   peak_deficits,
            'total_disbursed': total_disbursed,
            'total_repaid':    total_repaid,
            'npv_subsidies':   npv_subsidies,
            'total_loans':     total_loans_arr,
            'all_outflows':    all_outflows,
            'all_inflows':     all_inflows,
            'all_net':         all_net,
            'grant_mode':      grant_mode,
            'label':           label,
            'n_trials':        n_trials,
        }
    finally:
        P_SUB_REFI = saved_sub_refi
        P_SUB_HELOC = saved_sub_heloc


# ============================================================
# 6. OUTPUT COMPUTATIONS
# ============================================================

def compute_outputs(loan_results, grant_results):
    """Computes all summary statistics for both models."""

    def stats_for(arr):
        return {
            'mean':   np.mean(arr),
            'median': np.median(arr),
            'p05':    np.percentile(arr, 5),
            'p25':    np.percentile(arr, 25),
            'p75':    np.percentile(arr, 75),
            'p90':    np.percentile(arr, 90),
            'p95':    np.percentile(arr, 95),
            'p99':    np.percentile(arr, 99),
            'std':    np.std(arr),
        }

    loan_reserve  = stats_for(loan_results['peak_deficits'])
    grant_reserve = stats_for(grant_results['peak_deficits'])
    loan_npv      = stats_for(loan_results['npv_subsidies'])
    grant_npv     = stats_for(grant_results['npv_subsidies'])

    # Median annual cash flows
    median_outflows = np.median(loan_results['all_outflows'], axis=0)
    median_inflows  = np.median(loan_results['all_inflows'],  axis=0)
    median_net      = np.median(loan_results['all_net'],      axis=0)
    p95_net         = np.percentile(loan_results['all_net'],   95, axis=0)

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"\nLOAN MODEL — Required 2026 Reserve")
    print(f"  Mean:         ${loan_reserve['mean']/1e6:.2f}M")
    print(f"  Median:       ${loan_reserve['median']/1e6:.2f}M")
    print(f"  90th pct:     ${loan_reserve['p90']/1e6:.2f}M")
    print(f"  95th pct:     ${loan_reserve['p95']/1e6:.2f}M  <- PRIMARY ANSWER")
    print(f"  99th pct:     ${loan_reserve['p99']/1e6:.2f}M")
    print(f"\nGRANT MODEL — Required 2026 Reserve (no repayments)")
    print(f"  Mean:         ${grant_reserve['mean']/1e6:.2f}M")
    print(f"  95th pct:     ${grant_reserve['p95']/1e6:.2f}M")
    print(f"\nLOAN vs GRANT COMPARISON (NPV Economic Cost)")
    print(f"  Loan model NPV:   ${loan_npv['mean']/1e6:.2f}M mean")
    print(f"  Grant model NPV:  ${grant_npv['mean']/1e6:.2f}M mean")
    print(f"  Savings from repayments: "
          f"${(grant_npv['mean']-loan_npv['mean'])/1e6:.2f}M")
    print(f"  (smaller than naive estimate due to inflation eroding repaid dollars)")
    print("=" * 60)

    return {
        'loan_reserve':   loan_reserve,
        'grant_reserve':  grant_reserve,
        'loan_npv':       loan_npv,
        'grant_npv':      grant_npv,
        'median_outflows': median_outflows,
        'median_inflows':  median_inflows,
        'median_net':      median_net,
        'p95_net':         p95_net,
    }


# ============================================================
# 7. SENSITIVITY ANALYSIS
# ============================================================

def run_sensitivity(n_trials=2_000):
    """
    Runs sensitivity analysis across key parameters.
    Returns dict mapping parameter name to (low_result, high_result).
    """
    print("\nRunning sensitivity analysis ...")
    base = run_simulation(n_trials=n_trials, label="sensitivity_base")
    base_p95 = np.percentile(base['peak_deficits'], 95)

    sensitivities = {}

    # Uptake rate
    global UPTAKE_ALPHA, UPTAKE_BETA
    saved = (UPTAKE_ALPHA, UPTAKE_BETA)
    UPTAKE_ALPHA, UPTAKE_BETA = 2.0, 8.0   # low uptake ~20%
    low_r = run_simulation(n_trials=n_trials, label="uptake_low")
    UPTAKE_ALPHA, UPTAKE_BETA = 5.0, 5.0   # high uptake ~50%
    high_r = run_simulation(n_trials=n_trials, label="uptake_high")
    UPTAKE_ALPHA, UPTAKE_BETA = saved
    sensitivities['Uptake rate'] = (
        np.percentile(low_r['peak_deficits'], 95),
        np.percentile(high_r['peak_deficits'], 95)
    )

    # Construction inflation
    global CPI_BASE
    saved_cpi = CPI_BASE
    CPI_BASE = CPI_LOW
    low_r = run_simulation(n_trials=n_trials, label="cpi_low")
    CPI_BASE = CPI_HIGH
    high_r = run_simulation(n_trials=n_trials, label="cpi_high")
    CPI_BASE = saved_cpi
    sensitivities['Construction inflation'] = (
        np.percentile(low_r['peak_deficits'], 95),
        np.percentile(high_r['peak_deficits'], 95)
    )

    # Lien subordination
    low_r  = run_simulation(n_trials=n_trials,
                             p_sub_refi=P_SUB_REFI_BASE, label="sub_low")
    high_r = run_simulation(n_trials=n_trials,
                             p_sub_refi=P_SUB_REFI_EXTREME, label="sub_high")
    sensitivities['Lien subordination'] = (
        np.percentile(low_r['peak_deficits'], 95),
        np.percentile(high_r['peak_deficits'], 95)
    )

    # CIP subtraction
    # CIP sensitivity — use cip_override to properly fix the rate
    low_r  = run_simulation(n_trials=n_trials, label="cip_high", cip_override=CIP_HIGH)
    high_r = run_simulation(n_trials=n_trials, label="cip_low",  cip_override=CIP_LOW)
    sensitivities['CIP subtraction'] = (
        np.percentile(low_r['peak_deficits'], 95),
        np.percentile(high_r['peak_deficits'], 95)
    )

    # Unknown conversion rate
    global CONVERSION
    saved_conv = dict(CONVERSION)
    CONVERSION = {k: max(v * 0.5, 0.01) for k, v in CONVERSION.items()}
    low_r = run_simulation(n_trials=n_trials, label="conv_low")
    CONVERSION = {k: min(v * 1.5, 0.99) for k, v in saved_conv.items()}
    high_r = run_simulation(n_trials=n_trials, label="conv_high")
    CONVERSION = saved_conv
    sensitivities['Unknown line conversion'] = (
        np.percentile(low_r['peak_deficits'], 95),
        np.percentile(high_r['peak_deficits'], 95)
    )

    print("Sensitivity analysis complete.")
    return sensitivities, base_p95


# ============================================================
# 8. VISUALIZATIONS
# ============================================================

COLORS = {
    'loan':      '#1D6FA5',
    'grant':     '#C94A2A',
    'neutral':   '#5F5E5A',
    'positive':  '#1D9E75',
    'warning':   '#BA7517',
    'light':     '#E6F1FB',
    'light_red': '#FAECE7',
}

plt.rcParams.update({
    'font.family':        'sans-serif',
    'font.size':          11,
    'axes.titlesize':     13,
    'axes.titleweight':   'medium',
    'axes.spines.top':    False,
    'axes.spines.right':  False,
    'figure.facecolor':   'white',
    'axes.facecolor':     'white',
})


def plot_distribution(loan_results, grant_results, out):
    """Distribution of required 2026 reserve — loan vs grant."""
    fig, ax = plt.subplots(figsize=(10, 5))

    loan_vals  = loan_results['peak_deficits']  / 1e6
    grant_vals = grant_results['peak_deficits'] / 1e6

    ax.hist(grant_vals, bins=80, alpha=0.45, color=COLORS['grant'],
            label='Grant model (no repayments)', density=True)
    ax.hist(loan_vals,  bins=80, alpha=0.55, color=COLORS['loan'],
            label='Loan model', density=True)

    loan_p95  = np.percentile(loan_vals, 95)
    grant_p95 = np.percentile(grant_vals, 95)
    loan_mean = np.mean(loan_vals)

    ax.axvline(loan_p95,  color=COLORS['loan'],  lw=2, ls='--',
               label=f'Loan 95th pct: ${loan_p95:.1f}M')
    ax.axvline(grant_p95, color=COLORS['grant'], lw=2, ls='--',
               label=f'Grant 95th pct: ${grant_p95:.1f}M')
    ax.axvline(loan_mean, color=COLORS['neutral'], lw=1.5, ls=':',
               label=f'Loan mean: ${loan_mean:.1f}M')

    ax.set_xlabel('Required 2026 reserve ($M)')
    ax.set_ylabel('Probability density')
    ax.set_title('Distribution of required 2026 funding — loan vs grant model')
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved: {out}")


def plot_cashflows(outputs, out):
    """Median year-by-year cash flow projection."""
    fig, ax = plt.subplots(figsize=(11, 5))

    x         = np.arange(N_YEARS)
    outflows  = outputs['median_outflows'] / 1e6
    inflows   = outputs['median_inflows']  / 1e6
    net       = outputs['median_net']      / 1e6
    p95_net   = outputs['p95_net']         / 1e6
    cumul     = np.cumsum(net)

    ax.bar(x - 0.2, outflows, 0.35, label='Disbursements',
           color=COLORS['loan'], alpha=0.8)
    ax.bar(x + 0.2, inflows,  0.35, label='Repayments',
           color=COLORS['positive'], alpha=0.8)
    ax2 = ax.twinx()
    ax2.plot(x, cumul, color=COLORS['warning'], lw=2.5,
             marker='o', ms=5, label='Cumulative net outflow')
    ax2.fill_between(x, 0, cumul, alpha=0.08, color=COLORS['warning'])

    ax.set_xticks(x)
    ax.set_xticklabels(YEARS, rotation=45)
    ax.set_xlabel('Year')
    ax.set_ylabel('Annual cash flow ($M)')
    ax2.set_ylabel('Cumulative net outflow ($M)')
    ax.set_title('Median annual cash flows — loan model')

    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labs1 + labs2, fontsize=10, loc='upper left')

    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved: {out}")


def plot_tornado(sensitivities, base_p95, out):
    """Sensitivity tornado chart."""
    fig, ax = plt.subplots(figsize=(10, 5))

    base = base_p95 / 1e6
    params = list(sensitivities.keys())
    ranges = [(abs(h - base), abs(l - base), l/1e6, h/1e6)
              for l, h in sensitivities.values()]
    params = [p for _, p in sorted(zip(
        [r[0] + r[1] for r in ranges], params), reverse=True)]

    # Compute x-range to decide label placement
    all_vals = [v/1e6 for pair in sensitivities.values() for v in pair]
    x_min = min(all_vals) - 5

    for i, param in enumerate(params):
        lo, hi = sensitivities[param]
        lo /= 1e6
        hi /= 1e6
        ax.barh(i, hi - base, left=base, color=COLORS['loan'], alpha=0.7, height=0.6)
        ax.barh(i, lo - base, left=base, color=COLORS['grant'], alpha=0.7, height=0.6)
        # Right label — always outside bar on the right
        ax.text(max(hi, base) + 0.5, i, f'${hi:.1f}M', va='center', fontsize=9)
        # Left label — if bar extends far left, place it inside the bar
        # to avoid overlapping the y-axis tick labels
        bar_width = base - lo
        if bar_width > 15:  # wide bar — put label inside
            ax.text(lo + bar_width * 0.15, i, f'${lo:.1f}M',
                    va='center', ha='left', fontsize=9,
                    color='white', fontweight='bold')
        else:
            ax.text(min(lo, base) - 0.5, i, f'${lo:.1f}M',
                    va='center', ha='right', fontsize=9)

    ax.axvline(base, color=COLORS['neutral'], lw=1.5, ls='--')
    ax.set_yticks(range(len(params)))
    ax.set_yticklabels(params)
    ax.set_xlabel('Required reserve ($M)')
    ax.set_title(f'Sensitivity tornado — base case 95th pct: ${base:.1f}M')

    blue_patch = mpatches.Patch(color=COLORS['loan'],  alpha=0.7, label='High scenario')
    red_patch  = mpatches.Patch(color=COLORS['grant'], alpha=0.7, label='Low scenario')
    ax.legend(handles=[blue_patch, red_patch], fontsize=10)

    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved: {out}")


def plot_inflation_erosion(out):
    """Shows how the $10k cap becomes insufficient over time."""
    fig, ax = plt.subplots(figsize=(10, 4))

    years_arr  = np.array(YEARS)
    t_arr      = years_arr - PROGRAM_START

    for label, rate, color, ls in [
        ('Low inflation (2.0%/yr)',  0.020, COLORS['positive'], ':'),
        ('Base case (3.8%/yr)',      CPI_BASE, COLORS['neutral'], '--'),
        ('High inflation (5.9%/yr)', 0.059, COLORS['grant'],  '-'),
    ]:
        median_cost = np.exp(COST_MU_2026) * (1 + rate) ** t_arr
        gap         = np.maximum(0, median_cost - LOAN_CAP)
        ax.plot(years_arr, gap, lw=2, color=color, ls=ls, label=label)

    ax.axhline(0, color=COLORS['neutral'], lw=0.8, alpha=0.5)
    ax.fill_between(years_arr,
                    np.maximum(0, np.exp(COST_MU_2026) * (1 + CPI_BASE) ** t_arr - LOAN_CAP),
                    alpha=0.08, color=COLORS['warning'])

    ax.set_xlabel('Year')
    ax.set_ylabel('Homeowner out-of-pocket gap ($)')
    ax.set_title('Inflation erosion of the $10,000 cap — homeowner gap over time')
    ax.legend(fontsize=10)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))

    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved: {out}")


def plot_qq(out):
    """Q-Q plots validating fitted distributions against data."""
    all_bids = _load_quotes()
    log_bids = np.log(all_bids)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Q-Q: bid data vs lognormal
    (osm, osr), (slope, intercept, r) = stats.probplot(log_bids, dist='norm')
    axes[0].scatter(osm, osr, s=15, color=COLORS['loan'], alpha=0.6)
    axes[0].plot([osm.min(), osm.max()],
                 [slope * osm.min() + intercept, slope * osm.max() + intercept],
                 color=COLORS['neutral'], lw=1.5)
    axes[0].set_title('Q-Q plot: contractor bids vs lognormal')
    axes[0].set_xlabel('Theoretical quantiles')
    axes[0].set_ylabel('Sample quantiles (log scale)')

    # Q-Q: ACS tenure vs Weibull
    acs = {
        "2021+":    (44_365,  2.0),
        "2018-20":  (128_159, 5.0),
        "2010-17":  (245_965, 10.5),
        "2000-09":  (160_585, 19.0),
        "1990-99":  (79_863,  29.0),
        "pre-1989": (70_914,  40.0),
    }
    # Use band midpoints directly (not expanded — too large)
    band_mids   = np.array([v[1] for v in acs.values()])
    band_counts = np.array([v[0] for v in acs.values()])
    band_fracs  = band_counts / band_counts.sum()
    theoretical = stats.weibull_min.ppf(
        np.cumsum(band_fracs) - band_fracs / 2,
        WEIBULL_K, loc=0, scale=WEIBULL_LAMBDA
    )
    axes[1].scatter(theoretical, band_mids, s=60, color=COLORS['positive'],
                    alpha=0.8, zorder=3)
    lims = [0, max(theoretical.max(), band_mids.max()) * 1.05]
    axes[1].plot(lims, lims, color=COLORS['neutral'], lw=1.5)
    axes[1].set_title('Q-Q plot: ACS tenure bands vs Weibull')
    axes[1].set_xlabel('Weibull theoretical quantiles (yrs)')
    axes[1].set_ylabel('ACS band midpoints (yrs)')
    axes[1].set_xlim(lims); axes[1].set_ylim(lims)

    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved: {out}")


def plot_loan_vs_grant(outputs, out):
    """Bar chart comparing loan and grant model reserve and NPV."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # Reserve comparison
    cats   = ['Mean reserve', '95th pct reserve']
    loan_v = [outputs['loan_reserve']['mean'] / 1e6,
              outputs['loan_reserve']['p95']  / 1e6]
    grant_v = [outputs['grant_reserve']['mean'] / 1e6,
               outputs['grant_reserve']['p95']  / 1e6]

    x = np.arange(len(cats))
    axes[0].bar(x - 0.2, loan_v,  0.35, label='Loan model',
                color=COLORS['loan'],  alpha=0.85)
    axes[0].bar(x + 0.2, grant_v, 0.35, label='Grant model',
                color=COLORS['grant'], alpha=0.85)
    for i, (l, g) in enumerate(zip(loan_v, grant_v)):
        axes[0].text(i - 0.2, l + 0.3, f'${l:.1f}M', ha='center', fontsize=9)
        axes[0].text(i + 0.2, g + 0.3, f'${g:.1f}M', ha='center', fontsize=9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats)
    axes[0].set_ylabel('Required 2026 reserve ($M)')
    axes[0].set_title('Reserve requirement — loan vs grant')
    axes[0].legend(fontsize=10)

    # NPV comparison
    npv_cats = ['Mean NPV subsidy']
    npv_loan  = [outputs['loan_npv']['mean']  / 1e6]
    npv_grant = [outputs['grant_npv']['mean'] / 1e6]
    savings   = npv_grant[0] - npv_loan[0]

    axes[1].bar([0], npv_loan,  0.3, label='Loan model',  color=COLORS['loan'],  alpha=0.85)
    axes[1].bar([1], npv_grant, 0.3, label='Grant model', color=COLORS['grant'], alpha=0.85)
    axes[1].text(0, npv_loan[0]  + 0.3, f'${npv_loan[0]:.1f}M',  ha='center', fontsize=9)
    axes[1].text(1, npv_grant[0] + 0.3, f'${npv_grant[0]:.1f}M', ha='center', fontsize=9)
    axes[1].annotate(
        f'Repayment savings:\n${savings:.1f}M NPV\n(real value eroded by inflation)',
        xy=(0.5, max(npv_loan[0], npv_grant[0]) * 0.6),
        ha='center', fontsize=9, color=COLORS['neutral'],
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=COLORS['neutral'])
    )
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(['Loan model', 'Grant model'])
    axes[1].set_ylabel('NPV economic subsidy ($M)')
    axes[1].set_title('Lifetime economic cost — loan vs grant')
    axes[1].legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved: {out}")


def plot_subordination_sensitivity(out):
    """Shows how lien subordination assumption affects required reserve."""
    sub_levels = [0.0, 0.25, 0.50, 0.75]
    p95_values = []

    print("Running subordination sensitivity ...")
    for sub in sub_levels:
        res = run_simulation(n_trials=2_000, p_sub_refi=sub,
                             p_sub_heloc=sub * 1.2,
                             label=f"sub_{sub}")
        p95_values.append(np.percentile(res['peak_deficits'], 95) / 1e6)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot([s * 100 for s in sub_levels], p95_values,
            color=COLORS['loan'], lw=2.5, marker='o', ms=8)
    ax.fill_between([s * 100 for s in sub_levels], p95_values,
                    alpha=0.1, color=COLORS['loan'])

    for s, v in zip(sub_levels, p95_values):
        ax.annotate(f'${v:.1f}M', (s * 100, v), textcoords='offset points',
                    xytext=(0, 10), ha='center', fontsize=10)

    ax.set_xlabel('Lien subordination rate (% of refis that don\'t trigger repayment)')
    ax.set_ylabel('95th pct required reserve ($M)')
    ax.set_title('Impact of lien subordination assumption on required reserve')
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0f}%'))

    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved: {out}")


# ============================================================
# 9. MAIN
# ============================================================

def main():
    print("\n" + "=" * 60)
    print("LEAP QUANTITATIVE FUNDING MODEL")
    print("Ohio State University Quantathon 2026")
    print("=" * 60 + "\n")

    # Step 1: Load and calibrate all data
    load_data()

    # Step 2: Run main Monte Carlo — loan model
    loan_results  = run_simulation(n_trials=N_TRIALS, grant_mode=False,
                                    label="loan_base")

    # Step 3: Run Monte Carlo — grant model (no repayments)
    grant_results = run_simulation(n_trials=N_TRIALS, grant_mode=True,
                                    label="grant_base")

    # Step 4: Compute and print outputs
    outputs = compute_outputs(loan_results, grant_results)

    # Bootstrap CIs
    print("\nComputing bootstrap CIs ...")
    boot_rng = np.random.default_rng(42)
    idx = boot_rng.integers(0, N_TRIALS, size=(10000, N_TRIALS))
    samples = loan_results['peak_deficits'][idx]
    boot_means = samples.mean(axis=1)
    boot_p95 = np.percentile(samples, 95, axis=1)
    print(f"CI on mean:     [${np.percentile(boot_means,2.5)/1e6:.2f}M, ${np.percentile(boot_means,97.5)/1e6:.2f}M]")
    print(f"CI on 95th pct: [${np.percentile(boot_p95,2.5)/1e6:.2f}M, ${np.percentile(boot_p95,97.5)/1e6:.2f}M]")

    # Step 5: Sensitivity analysis — comment out to skip
    # sensitivities, base_p95 = run_sensitivity(n_trials=2_000)

    # Step 6: Generate all visualizations — comment out to skip
    # print("\nGenerating visualizations ...")
    # plot_distribution(loan_results, grant_results, op("1_distribution_loan_vs_grant.png"))
    # plot_cashflows(outputs, op("2_annual_cashflows.png"))
    # plot_tornado(sensitivities, base_p95, op("3_sensitivity_tornado.png"))
    # plot_inflation_erosion(op("4_inflation_cap_erosion.png"))
    # plot_qq(op("5_qq_plots.png"))
    # plot_loan_vs_grant(outputs, op("6_loan_vs_grant_comparison.png"))
    # plot_subordination_sensitivity(op("7_subordination_sensitivity.png"))

    # Step 7: Final recommendation
    loan_p95  = outputs['loan_reserve']['p95']
    loan_mean = outputs['loan_reserve']['mean']
    print("\n" + "=" * 60)
    print("FINAL FUNDING RECOMMENDATION")
    print("=" * 60)
    print("Recommended 2026 reserve (95th pct, loan model):")
    print(f"  ${loan_p95/1e6:,.2f}M")
    print("Expected reserve needed (mean, loan model):")
    print(f"  ${loan_mean/1e6:,.2f}M")
    print("Grant model equivalent (95th pct):")
    print(f"  ${outputs['grant_reserve']['p95']/1e6:,.2f}M")
    print(f"Outputs saved to: {OUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()