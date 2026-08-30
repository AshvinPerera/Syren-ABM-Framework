# Deliberate deviations from the Wiese et al. paper

> **This file is being rewritten as the conformance pass lands.** Internally
> inconsistent equations the implementation corrects are now in
> [errata.md](errata.md); data-substitution gaps are in
> [limitations.md](limitations.md). What remains here is genuine modelling
> choices — a value or rule chosen differently from the paper on purpose.

Departures from the appendix as printed. Each is stated with the case for it;
items 1–2 are reversible from `config.yaml`.

## 1. Wage rule — `wage_effort_on_base` (default `true`)

**Wiese A.69** applies the work-effort factor `φ^WE` as a *growth factor* to the
previous wage:

```
w_i(t) = (1 + π̄^PPI)(1 + μ^WN) · φ^WE · w_i(t−1)
```

**Poledna A.26**, cited by Wiese as the source, applies the identical factor to
a *base* wage:

```
w_i(t) = w̄_i · min(1.5, min(Q^s, βM, κK)/(N_i ᾱ_i))
```

`φ^WE` is a level — input capacity over labour, capped at `h^max`. Applying a
level as a growth rate compounds it. Ten quarters of 10% overtime leaves the
wage at 1.10× base under Poledna, and 1.10¹⁰ = 2.6× under Wiese.

Revert with `--scenario wiese_exact` or `wage_effort_on_base: false`.

## 2. Dividend — `theta_dividend` (default `0.7953`)

Wiese A.80 omits Poledna's dividend term
`− θ^DIV (1 − τ^FIRM) max(0, Π)`. Without it, firm profits accumulate in
deposits and never return to households as income.

Set to Poledna Table 1's Austrian value, **0.7953**. Both legs are present:
firms pay out (A.33) and households receive it as investor income (A.53).

Revert with `theta_dividend: 0.0`.

## 3. A.30 income base — annualised

A.30's loan-to-income cap is printed against `½(Y_h(t−2) + Y_h(t−1))`, the mean
of two *quarterly* incomes.

Baptista et al. (2016) Eq. (13) — the source Wiese cites for the housing block —
reads `q ≤ Φ_i y` with `y` the household's gross **annual** income, and
`ρ^LTI-M = 4.5` is the ESRB annual multiple.

## 3. A.30 income base — annualised

(unchanged; kept for reference until the §E rewrite)

## 4. A.109 annuity exponent → moved to [errata.md](errata.md)

The printed positive exponent has no coherent reading; the correction is an
erratum, not a modelling choice.

## 5. `φ^K` (capital stock-influence) held at 0.25, not 1

**A.5.1:** "we assume `φ^M = φ^K = 1`". `φ^M = 1` is restored (`state.rs`).
`φ^K` is held at **0.25**.

`φ^K = 1` collapses the synthetic economy around t5 — production falls ~55 % and
does not recover — and this reproduces on a clean checkout of `master`, so it is
not an artefact of the conformance pass. The mechanism: the banded synthetic
`net_fixed_assets_matrix` and `capital_compensation_matrix` (there is no OECD
ICIO table to pin them) give a capital stock only about two quarters deep, so a
full-adjustment capital rule drains it faster than the `T^KD = 1` delivery lag
can refill it, A.64 then binds economy-wide, and the AR(1) growth forecast
amplifies the drop.

The paper's `φ^K = 1` assumes a Compustat-calibrated capital structure this
synthetic population does not reproduce. Highest stable value measured is ~0.5;
held at the pre-existing 0.25 rather than tuned. Override with
`firm_capital_adjustment` in a config file.

## 6. A.45 Taylor rule — lagged inflation and growth

**A.45 printed:** `r̄(t) = [ρ r̄(t−1) + (1−ρ)(r* + π* + ξ^π(π^CPI(t) − π*)
+ ξ^γ γ(t))]^+` — **contemporaneous** realised CPI inflation and growth.

The central bank sets the rate in `planning_and_production` (priority 50),
before this quarter's production and prices exist, so `π^CPI(t)` and `γ(t)` are
not available. The implementation uses `t−1` over `t−2` growth of the recorded
CPI and production series instead — which is also what A.46's estimating
equation is fitted on.

Moving the central-bank update to the start of the following tick would make the
contemporaneous values available but risks desynchronising it from A.46. Kept
lagged and declared. `systems.rs::planning_and_production`.

## Scenarios

`config.yaml` carries each as a named block:

| Scenario | Effect |
|---|---|
| `wiese_exact` | Both deviations reverted — reproduces the collapse |
| `wiese_wage_only` | Wage rule reverted, dividend kept |
| `no_dividend` | Dividend removed, wage rule kept |
| `no_overtime` | `h^max = 1.0` — diagnostic for the work-effort channel |
| `roa_quarterly` | Quarterly A.27 threshold — records the units test |
