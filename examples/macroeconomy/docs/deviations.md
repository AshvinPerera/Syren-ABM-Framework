# Deviations from Wiese et al. (2024)

Everything in this file is a place where the model departs from the paper **and
the paper is coherent as printed**. Where the printed appendix is internally
inconsistent and the code has to pick a reading, that is an *erratum* and lives
in [errata.md](errata.md). Where the paper estimates a value from data this
example does not have, that is a *synthetic-data substitution* — §5 below.

Verified against the appendix on 2026-08-31. Of the 40 parameters the paper
states explicitly, **33 are reproduced exactly**; the seven that are not are in
§2.

---

## 1. Departures from the printed equations

### 1.1 A.69 wage rule — `wage_effort_on_base` (default `true`)

A.69 applies the work-effort factor `φ^WE` as a *growth factor* on the previous
wage:

```
w_i(t) = (1 + π̄^PPI)(1 + μ^WN) · φ^WE · w_i(t−1)
```

Poledna A.26, which A.69 cites as its source, applies the identical factor to a
*base* wage. `φ^WE` is a level — input capacity over labour, capped at `h^max` —
so applying it as a growth rate compounds it: ten quarters of 10% overtime leave
the wage at 1.10× base under Poledna and 1.10¹⁰ = 2.6× under Wiese.

The thesis concedes the problem in its own footnote 57: "The functional form
(6.70) does not include wage stickiness. This should be improved in further
iterations."

Revert with `--scenario wiese_exact` or `wage_effort_on_base: false`.

### 1.2 A.80 dividend — `theta_dividend` (default `0.7953`)

Wiese A.80 omits Poledna's dividend term `− θ^DIV (1 − τ^FIRM) max(0, Π)`.
Without it firm profits accumulate in deposits and never return to households as
income. Restored at Poledna Table 1's Austrian value. Both legs are present:
firms pay out and households receive it as investor income.

**The allocation rule is a further choice the paper cannot arbitrate**, because
Wiese has no dividend channel at all. The pool is split across households in
proportion to positive current income, following Poledna C.2's use of income as
the proxy for an ownership stake. Revert with `theta_dividend: 0.0`.

### 1.3 A.30 loan-to-income cap — annualised income base

A.30 is printed against `½(Y_h(t−2) + Y_h(t−1))`, the mean of two *quarterly*
incomes. Baptista et al. (2016) Eq. (13) — the source Wiese cites for the
housing block — reads `q ≤ Φ_i y` with `y` the household's gross **annual**
income, and `ρ^LTI-M = 4.5` is the ESRB annual multiple. Applied against annual
income (`4 ×` the quarterly mean).

Note A.28 uses the same quarterly base with `ρ^LTI-C = 0.36` and is left alone:
a consumption loan capped at a third of a quarter's income is coherent, a
mortgage capped at 1.1 years of income is not.

### 1.4 A.45 Taylor rule — lagged inflation and growth

A.45 prints contemporaneous `π^CPI(t)` and `γ(t)`. The central bank sets the
rate before this quarter's production exists, so the code uses the freshest
realised pair available, `t−1` over `t−2` — which is also what A.46's estimating
equation is fitted on. Reordering the tick so the contemporaneous values were
available would break that alignment.

### 1.5 A.105 / A.106 — synthetic saving- and investment-rate models

A.7.3 states that `φ^SR_h(t)` is "updated using a linear model estimated at
model initialisation using the Household Finance and Consumption Survey (HFCS)
data on household income, wealth, and debt". The functional form is not given
and there is no HFCS microdata here. Implemented as

```
φ^SR_h(t) = clamp(β₀ + β₁·ln Y_h + β₂·(W_h/Y_h) + β₃·(L_h/Y_h), 0, 0.95)
```

with `β₁..β₃` stated priors and `β₀` solved at initialisation so the aggregate
reproduces the input-output consumption column. The *shape* follows A.7.3; the
coefficients do not come from data.

### 1.6 A.119 / A.120 deposit split — a replication blocker

The paper says a positive surplus "is shared among deposits and other financial
assets in fixed fractions depending on current household income, wealth, and
debt" and **never gives the fractions**. Implemented as the single scalar
`deposit_share_of_saving` (0.6). This is not a calibration: it records a gap in
the paper. It must not be tuned to change a trajectory.

---

## 2. Paper-stated parameters that are not reproduced

| Symbol | Paper (A.7.2) | Code | Why |
|---|---|---|---|
| `σ^HP` | 0.1684 | **0.4104** | Carro et al. (2023) Table 10 gives `eps_sigma = 0.4104` for this draw, and 0.4104² = 0.1684. The paper appears to quote the variance where `normal_f64` needs a standard deviation. Every other Carro parameter in the chain transfers exactly. |
| `σ^PM` | 0.4889 | **0.7070** | Carro Table 11 gives 0.7070 and the two do **not** reconcile (0.7070² = 0.4998, so it is not the same variance/s.d. confusion). Carro is the primary source; the discrepancy is unexplained. |
| `μ^HP` | −0.0177 | −0.018 | silent rounding |
| `φ^HP` | 42.9036 | 42.90 | silent rounding |
| `β^HP` | 0.7892 | 0.79 | silent rounding |
| `φ^HR` | 17.2166 | 17.22 | silent rounding |
| `β^HR` | 0.3464 | 0.35 | silent rounding |

The five roundings have no defence and should be restored to full precision.

---

## 3. Numerical guards

Not equation changes, but they alter behaviour near their bounds and are stated
here rather than buried.

- **AR(1) stability constraint, `|ρ| ≤ 0.995`** (`forecasting.rs`). A.2 specifies
  "a deterministic autoregressive process with lag one", recalibrated every
  timestep, and places no constraint on the fitted root. An unconstrained OLS
  AR(1) in log levels is explosive whenever `ρ > 1`. This is not hypothetical:
  government consumption collapsed from 3,376 to zero over 29 quarters on a fit
  that settled at `ρ = 1.15`, and the same estimator previously produced a 239%
  growth forecast. The intercept is re-solved at the clamped root so the fitted
  mean is preserved. The guard binds only outside the stationary region.
- **Floors**: `previous_demand.max(1.0)` (A.60), `price.max(0.01)` (A.73),
  `income.max(1.0)` (A.107/A.111), lending-rate `clamp(0.0, 1.0)` (A.24), and
  `max(1e-9)` divide guards throughout.

---

## 4. Departures from the paper's initialisation *method*

Distinct from §5: here the paper specifies a **method** this example does not
follow, not merely a data source it lacks.

### 4.1 `sb^O` solved from the A.99 budget identity

A.6.1: "Initial social benefits are matched with OECD aggregates and distributed
according to Household Finance and Consumption Survey microdata."

The example instead **solves** the benefit level so the opening fiscal balance
lands at −2.5% of GDP, holding government consumption at the SAM's share. The
motivation is real — revenue uses Austria's statutory rates against synthetic
bases, and the two were never reconciled, leaving a permanent surplus of ~6% of
GDP — but the fix abandons the paper's method rather than reconciling the bases.
The target deficit is a stated figure, not one checked against a source in-tree.

### 4.2 Firm debt anchored to serviceability, not to OECD aggregates

A.5.2 rescales Compustat `dlttq` to OECD Quarterly Financial Balance Sheets,
loans (Code F4) of non-financial corporations — for Austria roughly **3.6×
quarterly gross output**. The example uses **0.8×**, about 22% of that.

The reason is a genuine tension inside the paper: A.3.2 gives long-term firm
loans a two-year maturity and A.92 amortises straight-line, so a stock at the
OECD anchor costs 45% of output a quarter in principal against a ~27% operating
surplus. Firms can only carry it by rolling continuously, and every rollover is
gated by A.25–A.27. Measured at the OECD-scale anchor the population spirals:
firms go overdrawn, A.61 turns predicted profits negative, A.27 refuses the
rollover. **Unresolved**, and the direct cause of the dormant credit market in
[limitations.md](limitations.md).

Opening debt is also placed entirely in long-term loans. A.5.2 says "total debt
(Code: `dlttq`)"; `dlttq` is Compustat's *long-term* debt total, so this follows
the code rather than the prose.

### 4.3 The capital-stock ratio value

A.5.1 pins the *construction*: `m`, `d` and `k` are all "obtained by dividing
each column … by the corresponding sectoral gross output", so `k/d` is net fixed
assets over capital compensation. The example follows that construction, which
is what makes A.5.1's `φ^M = φ^K = 1` usable. The **value** of that ratio (7.5)
is stated, not sourced: the paper reads it off the OECD annual fixed-assets
table and the ICIO capital-compensation row, and neither is available here. It
is the single number the firm capital structure rests on.

There is also a units subtlety the paper does not address: `m` and `d` are
flow/flow and period-invariant, but `k` is stock/flow and is not. A.56 applies
`k` to a quarterly `Y_f(0)` while the cited tables are annual, so `k` carries a
factor of four.

### 4.4 `HOUSE_PRICE_TO_INCOME` has no counterpart in the paper

A.7.1 draws property values from HFCS `DA1110` (value of main residence). The
synthetic generator needs *some* rule, and the only hard constraint is that it
must not coincide with `ρ^LTI-M = 4.5` — which it did, putting the median
buyer's requested mortgage within a few per cent of its own A.30 cap by
construction. Set to 4.0 to break the coincidence. The value is otherwise
arbitrary.

---

## 5. Synthetic-data substitutions

The paper estimates or draws these from sources this example does not have.
There is no faithful value to reproduce; what matters is that the *form* follows
the paper and the values are visible.

| What | Paper source | Here |
|---|---|---|
| ARDL coefficients (A.24) | ECB/BIS series, lag order by AIC | stated in `CountryParameters`, contemporaneous terms only |
| Taylor coefficients (A.46) | OLS on BIS/IMF series | stated |
| Opening lending and policy rates | BIS/ECB at initialisation | stated, **per quarter** — every rate is charged once per tick and a tick is a quarter (A.3.2's maturities are in quarters and years) |
| `m`, `d`, `k` matrices (A.5.1) | OECD ICIO + annual fixed assets | banded synthetic matrices; `k` anchored to `d` per §4.3 |
| Tax rates, sector weights | OECD | Poledna Table 1 (Austria) and the solved SAM |
| Firm / bank / household / individual populations | Compustat, HFCS | parametric generator, [synthetic-data.md](synthetic-data.md) |

---

## Scenarios

`config.yaml` carries each as a named block:

| Scenario | Effect |
|---|---|
| `wiese_exact` | A.69 verbatim and no dividend — reproduces the compounding wage |
| `wiese_wage_only` | Wage rule reverted, dividend kept |
| `no_dividend` | Dividend removed, wage rule kept |
| `no_overtime` | `h^max = 1.0` — diagnostic for the work-effort channel |
| `roa_quarterly` | Loosened A.27 threshold — records the units test |
| `low_ltv_squeeze` | `ρ^LTV = 0.25` — housing-credit stress |
| `wage_tightness_on` | `φ^WN > 0` — checks the A.70 channel is wired |
| `credit_default_cascade` | A.27 disabled and the wage rule compounding, so firms default *with debt outstanding* — the case A.12–A.14 exist for |
