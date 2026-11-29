# Known limitations and open work

Measured facts about the current build, seed 42 at `--firms-per-sector 33`
unless stated. Deliberate departures from the paper live in
[deviations.md](deviations.md); places where the printed appendix is incoherent
live in [errata.md](errata.md). This file is for things that are simply not
working, or not done.

> **The scale ladder and per-system timings below predate the conformance pass
> and have not been re-measured. Treat those absolute numbers as indicative.
> Everything else is post-pass.**

## Determinism

Runs are reproducible at any thread count: 1 and 8 threads produce an identical
hash over 20 quarters, and the 40-quarter trajectory is stable across seeds 1,
7, 42, 99 and 2024.

Two things make that true, and both are load-bearing:

- `collect_rows_by` sorts rows by model id. Rows are staged per worker and
  concatenated, and which worker sees which rows depends on work stealing, so
  the collected order is otherwise unstable. Every system that iterates a
  collected row set inherits it.
- Totals over agents are summed in model-id order. Systems that close agents in
  parallel stage one record per agent and sort the records by id before adding
  them up (`FirmFlows`, `drain_by_id`), because float addition is not
  associative and which worker visits which agent varies from run to run.
  Maxima use `AtomicMaxF64`, which is order-independent by construction.

Per-agent random draws are keyed on the agent (`rng_for_agent`), so a draw does
not depend on the position at which the agent is visited. Draws that shuffle a
whole collection — the labour market's hiring order, the credit market's arrival
order, the goods market's seller sampling — come from one sequential stream per
system, which is what those equations describe.

## Scale

Three ticks, one process, all cores (pre-pass measurement):

| Firms | Individuals | Elapsed | Ratio |
|---|---|---|---|
| 1,189 | 19,142 | 0.74 s | — |
| 2,377 | 38,284 | 1.07 s | 1.45× |
| 4,753 | 76,568 | 2.01 s | 1.88× |
| 9,505 | 153,270 | 4.14 s | 2.06× |

Fitted exponent **0.84** — linear within measurement noise. Composition at
`--firms-per-sector 33` is ~14,700 agents. Memory is uninstrumented.

---

# Open failures

## 1. The sector balance does not close — the primary issue

`realised_accounting` computes net financial assets by sector and their sum.
Every claim in the model is somebody's liability except household `W^OFA`
(A.120/A.124), which no agent issues, so `nfa_sum` should track that stock and
`nfa_residual` should stay flat. It does not:

| Tick | 1 | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|
| `nfa_residual` | −2,370 | −20,917 | −38,393 | −57,503 | −75,762 |

Three unfunded taxes have been closed — VAT, the export tax and the rental
income tax were each levied into government revenue and debited from no agent
— which removed roughly 97k of drift over 40 quarters. Something else still
credits one side of a flow without debiting the other.

**Stock-flow consistency is the defining correctness property for this class of
model.** Until this closes, no aggregate here should be quoted as a result. The
audit is per-quarter and per-sector (`nfa_firms`, `nfa_households`, `nfa_banks`,
`nfa_gov`, `nfa_cb`, `nfa_row` in `trace_aggregates.csv`), so the next step is
to bisect it by sector rather than by inspection.

## 2. The credit market is close to dormant

1,872 firm applications over 40 quarters and **408 of credit granted**. Firm
debt amortises to zero by t30 and stays there; firm deposits reach ~46,000.

This is not the A.27 screen — see [errata.md](errata.md) on `ρ^RoA`. It is the
firm debt anchor: the paper rescales Compustat `dlttq` to OECD F4 loans of
non-financial corporations (~3.6× quarterly output) and the example uses 0.8×,
because A.3.2's two-year maturity under A.92's straight-line amortisation makes
the OECD-scale stock cost 45% of output a quarter in principal against a ~27%
operating surplus. See [deviations.md](deviations.md) §4.2.

**Consequence:** the NPL → A.24 → A.33–A.36 chain, the A.44 bail-in, and bank
overdraft income are all correct in code and exercised only by targeted unit
tests. They carry no signal in a default run. Since the multi-bank credit block
is the paper's headline addition over the IIASA model (Table 3), this is the
largest single gap between this example and the paper's behaviour.

## 3. The government runs a widening surplus

| Tick | 1 | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|
| Revenue / GDP | 39.8% | 42.5% | 41.7% | 43.8% | 43.7% |
| Deficit / GDP | +2.9% | −15.0% | −15.4% | −16.4% | −15.1% |
| Debt / GDP | 0.83× | −0.21× | −1.70× | −3.18× | −4.64× |

Revenue lands near Austria's actual ~49% of GDP, which nothing was fitted to.
The opening balance is solved to −2.5% of GDP ([deviations.md](deviations.md)
§4.1), but revenue then tracks nominal bases while A.97 indexes spending to
*predicted real growth*, which the constrained AR(1) under-runs through the
transition. Debt going negative also flips A.99's `r(t)L^CG(t−1)` into income,
which compounds the surplus.

## 4. Excess demand does not clear

0% at t1, peaks at ~15% during the t2–t8 restocking transition, falls to 0.8% by
t10, then creeps back to ~6% by t40. Output is pinned at the A.66 `h^max = 1.5`
work-effort ceiling while household consumption keeps growing with income.

## 5. Mortgages block more often than they complete

1,284 completed sales against 3,238 blocked, with the A.30 LTI bound binding
2,987 times. Mean cap 51.3 against mean request 51.0 — the distributions now
overlap rather than being separated by construction, but the upper tail of the
lognormal property-value dispersion still sits beyond the cap.

---

# Inert by the paper's own calibration

Not defects. Recorded so results are not misread.

### No relative prices

Table 4 sets `φ^Q_F = φ^DP = φ^CP = 0` for all 38 countries under both NPE and
NRE. A.73 therefore reduces to `P_f(t) = (1 + π̄^PPI) P_f(t−1)` — the same
multiplier for every firm — and A.52 starts every price at 1. All firm and
sector prices stay identical forever, so **CPI ≡ PPI exactly** and there is no
relative price movement at all. State this whenever reporting results.

### House prices barely move

HPI runs 1.0000 → 0.9812 over 40 quarters. Wiese's housing block has exactly two
sale-price rules and both are implemented: an ask marked up by *predicted* HPI
inflation (A.112) and a random reduction while unsold (A.113). There is no
competitive bid-up anywhere in A.107–A.116, so with predicted inflation near
zero the only live rule is the markdown. Carro's double auction would break the
loop but is not in Wiese.

RPI is not stuck the same way (1.0139 at t40): A.116's CPI indexation of
tenanted properties is an external driver the sale side has no counterpart to.

---

# Fidelity gaps

- **Linear sum assignment** for the four initial matchings (bank–firm,
  bank–household, firm–employee, household–property) — simple assignments here.
  This is the only mechanism the paper specifies that is not implemented.
- **`SIM_SCALE_FACTOR`** is carried on the environment and settable from
  `config.yaml`, but no equation reads it.
- **Household cross-sectional heterogeneity** is generated parametrically
  ([synthetic-data.md](synthetic-data.md)). The marginal shapes are HFCS/ESA-like
  but the joint income–wealth–debt–tenure distribution is not an empirical copula.
- The A.105/A.106 rate models and the A.119/A.120 split are covered in
  [deviations.md](deviations.md) §1.5–1.6.

> Two gaps previously listed here **do not exist** and have been removed.
> The paper uses **18 NACE Rev. 2 industry sectors** (p. 23, Table A.6), which is
> what the code implements — it was recorded as "18 rather than 64". And
> household consumption weights are **not** differentiated by income group in the
> paper: A.4 and A.105 both describe `b_s^CPI` / `c_s^CPI` as *aggregate*
> household consumption weights, the word "quintile" does not appear in the
> paper, and the cited section "A.7.5.1" does not exist.

# Framework surface not used

- **`reduce_read` / `reduce_read2`** — parallel folds that never materialise a
  row set. `aggregate_previous_state` collects seven components purely to sum
  them, which is exactly the shape these are for.
- **`Bucket` and `Targeted` message specialisations** — all message types are
  `BruteForce`, so every consumer scans the whole buffer. Several are addressed
  to one agent and would suit `Bucket`.
- **`space`, `network`, `gpu`, `batching`** — no spatial dimension, no explicit
  agent graph, no GPU work attempted.

---

# What the model does do

40 quarters at 595 firms, seed 42:

| Tick | 1 | 5 | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|
| Production | 18,810 | 25,924 | 28,617 | 29,994 | 30,165 | 30,192 |
| PPI = CPI | 1.000 | 1.013 | 1.029 | 1.059 | 1.086 | 1.111 |
| HPI | 1.0000 | 0.9998 | 0.9991 | 0.9980 | 0.9879 | 0.9812 |
| Gov consumption | 3,376 | 3,420 | 3,473 | 3,574 | 3,668 | 3,754 |
| GDP identity gap | 0 | 0 | 0 | 0 | 0 | 0 |

**GDP by output, expenditure and income is identical every quarter from t1**,
with each leg computed from its own primary source rather than one being
assigned from another. The wage, full-wage, rent, social-benefit and
corporate-tax circuits each balance to 1e-6, and bank loan volumes equal the
loan book every quarter including through write-offs and sale discharges.
Employment reaches the full active population by t5 and holds. Zero
bankruptcies. Housing clears ~1,284 sales. 38/38 tests pass.

`φ^M = φ^K = 1`, both at A.5.1's value — the capital stock now follows A.5.1's
own `k`/`d` construction, which is what made `φ^K = 1` stable.

**Read §1 before quoting any aggregate from this table.**
