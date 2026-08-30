# Known limitations and open work

Measured facts about the current build.

> **The scale ladder and per-system timings below predate the Wiese conformance
> pass and have not been re-measured against the corrected model; treat those
> absolute numbers as indicative. The trajectory, identity, circuit and
> government-balance figures are post-conformance (seed 42).**

## Determinism

Runs are reproducible at any thread count. Verified over 40 quarters at 595
firms: 1, 2, 4 and 8 threads produce an identical hash.

Two things make that true, and both are load-bearing:

- `collect_rows_by` sorts rows by model id. Rows are staged per worker and
  concatenated, and which worker sees which rows depends on work stealing, so
  the collected order is otherwise unstable. Every system that iterates a
  collected row set inherits it.
- Systems that accumulate inside parallel iteration keep a partial per worker
  and add them back in worker order (`ParallelSumF64`). Float addition is not
  associative, so summing in completion order would drift with thread count.
  Maxima use `AtomicMaxF64`, which is order-independent by construction.

Per-agent random draws are keyed on the agent (`rng_for_agent`), so a draw does
not depend on the position at which the agent is visited. Draws that shuffle a
whole collection — the labour market's hiring order, the credit market's
arrival order, the goods market's seller sampling — still come from one
sequential stream per system, which is what those equations describe.

The model seed reaches those draws through `RunContext::simulation_seed`, which
`ModelBuilder::with_seed(config.seed)` sets on the root scheduler and every
shared sub-scheduler. `DetRng::from_context` keys each stream on
`(simulation_seed, tick, system_id, salt)`, so distinct seeds diverge and a
fixed seed reproduces exactly at any thread count.

## Scale

Three ticks, one process, all cores:

| Firms | Individuals | Elapsed | Ratio |
|---|---|---|---|
| 1,189 | 19,142 | 0.74 s | — |
| 2,377 | 38,284 | 1.07 s | 1.45× |
| 4,753 | 76,568 | 2.01 s | 1.88× |
| 9,505 | 153,270 | 4.14 s | 2.06× |

Fitted exponent **0.84** — linear within measurement noise.

Composition at `--firms-per-sector 33` is ~14,700 agents: 595 firms, 9,571
individuals, ~4,350 households (mean size ~2.2), ~4,350 properties, 149
government entities, 2 banks, a central bank and the rest of the world. Two
million total agents is ~136× that, i.e. roughly `--firms-per-sector 4500`,
giving ~81,000 firms and ~1.3M individuals. Extrapolating the ladder puts that
at roughly **half a minute for three ticks and six minutes for forty
quarters**, single process.

That extrapolation is 10× beyond the largest point measured and has not been
run. Memory is uninstrumented.

Where the time goes at 9,505 firms (`--profile`, Chrome Trace):

| | |
|---|---|
| goods market | 1.15 s |
| collect + write back | 1.14 s |
| planning and production | 0.75 s |
| realised accounting | 0.47 s |
| credit market | 0.40 s |

The goods market is per-transaction settlement — search, match, settle, emit.
Reducing it means changing what A.1 does, not how it is written.

The collect and write-back remain because four systems need a global view by
construction: the labour market matches firms to job seekers, the credit market
clears in the randomised arrival order A.36 specifies, the goods market depletes
sellers as it goes, and the housing market draws households one at a time
against remaining listings. None can be expressed as per-row iteration. The
cost is repetition rather than any single collect: `Household` is materialised
six times a tick, `Firm` eight, `Property` five.

The systems that *are* per-row — target setting, planning, accounting — iterate
ECS columns in place and never materialise a row set.

## Inert subsystems

### No relative prices

Under Table 4's Austrian calibration `φ^DP = φ^CP = 0`, so A.73 reduces to
`P_f(t) = (1 + π̄^PPI) P_f(t−1)` — the same multiplier for every firm — and A.52
starts every price at 1. All firm and sector prices stay identical forever, so
every price index coincides (CPI ≡ PPI exactly).

This is a property of the published calibration, not a defect, but it means the
model has **no relative price movement at all**. State it whenever reporting
results.

An earlier build carried a persistent economy-wide excess-demand gap (~5,000
units). It is gone: with `φ^M = 1` restored (A.5.1) and the `max_spend` clamp
removed from goods demand (C8), the unmet-demand hole is 0.00 at tick 1 and
stays below 0.1% of production for the whole run. What remains switched off is
relative-price *adjustment*, not market clearing.

### House prices barely move

HPI runs 1.000002 to 1.000538 over 40 quarters against 874 completed sales —
five basis points in ten years. Wiese's housing block has exactly two sale-price
rules, both implemented: an ask marked up by *predicted* HPI inflation (A.112)
and a random reduction while unsold (A.113). There is no competitive bid-up
anywhere in A.107–A.116.

Rents are not stuck the same way: the A.116 CPI indexation of tenanted
properties is an external driver the sale side has no counterpart to, and RPI
runs 0.9992 to 1.0430.

The loop is closed: ask = (1 + π̄^HPI) × value → sale = ask → value = sale →
π̄^HPI is an AR(1) on realised HPI. Once HPI settles at 1.0 the markup goes to
zero, and A.113 can only push down.

Carro's random markup and double-auction bid-up would break the loop, but they
are **not in Wiese** — adding them would be a new deviation, and unlike the
declared ones it would not be restoring a dropped term. Left as specified.

### Credit market switches itself off

Firm debt decays to almost nothing within ten quarters and interest costs go to
zero. In a converged steady state firms retain roughly 1,700 a quarter after
dividend and tax with no investment to fund, so they never hit A.81's financing
gap and the A.25–A.27 screens stop binding on anything.

Bank reserves are the A.43 residual, so with deposits rising and loans flat they
accumulate. Arithmetic downstream, not an independent defect.

## Government consumption drifts to zero — the primary open issue

Seed 42, `--firms-per-sector 33`, 40 quarters, post-conformance:

| Tick | 1 | 5 | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|
| Gov consumption demand | 3,376 | 2,234 | 1,223 | 233 | ~60 | ~60 |
| Revenue / GDP | 39.7% | 40.6% | 40.8% | 43.2% | 44.3% | 45.0% |
| Deficit / GDP | −1.0% | −13.5% | −21.9% | −27.7% | −25.8% | −24.7% |
| Debt / GDP | 0.79× | 0.28× | −0.66× | −3.07× | −5.57× | −7.91× |

A.95 forms government consumption as a **pure AR(1) on its own realised series**
— the forecast sets the target, the target is (fully) served on the goods
market, and the realised flow feeds the next fit. Production's A.2 AR(1) has the
same shape but is anchored by real capacity and demand; government consumption
has no external anchor, so once the realised series falls below the trend the
seed history implies, each quarter's fit revises the trend down and the
component spirals to zero. Household consumption absorbs the freed demand
(`d_cons` rises from ~10,900 to ~16,000 over the run), so GDP still grows, but
the public/private split and the fiscal balance are not Austria-plausible past
~t8.

On `master` this was masked: A.95 fitted the *nominal* series and the goods
market then settled `quantity × P` as well, double-counting the price level.
That accidental ~1%/quarter uplift held the realised series above the AR(1)
trend line and government consumption grew instead (to a +12%/GDP deficit and
debt/GDP ≈ 3× by t40 — wrong in the other direction). Removing the
double-count (the "government consumption is real, not price-compounded" fix)
was correct and is why the A.15 identity now closes exactly; it also removed the
stabiliser and exposed the underlying fragility.

The paper estimates A.95's coefficient once, at initialisation, on real OECD
data; the synthetic history here (a bare trend plus wobble) does not pin it.
A durable fix — anchoring A.95 to trend output, or fitting-and-holding the
coefficient on the seed history — is a modelling decision left open. `sb^O`
(A.97) has the same self-referential shape and the same risk, though it moves
more slowly.

## Framework surface not used

The example does not exercise everything the framework offers:

- **`reduce_read` / `reduce_read2`** — parallel folds that never materialise a
  row set. `aggregate_previous_state` collects seven components purely to sum
  them, which is exactly the shape these are for. Not converted:
  `compute_aggregates` would have to be restructured into folds for a system
  that costs 0.08 s.
- **`Bucket` and `Targeted` message specialisations** — all eleven message types
  are `BruteForce`, so every consumer scans the whole buffer. Several are
  addressed to one agent and would suit `Bucket`, keyed on the recipient.
- **`space`, `network`, `gpu`, `batching`** — no spatial dimension, no explicit
  agent graph, and no GPU work attempted.

## Fidelity gaps not yet closed

- Linear sum assignment matchings (bank–firm, bank–household, firm–employee,
  household–property) are simple assignments here.
- `SIM_SCALE_FACTOR` is carried on the environment and settable from
  `config.yaml`, but no equation reads it.
- Household consumption weights are not differentiated by income quintile
  (Wiese A.7.5.1).
- The A.105 saving-rate and A.106 investment-rate linear models are synthetic
  priors with the intercept solved to the SAM, not estimated on HFCS microdata
  ([deviations.md](deviations.md)).
- The A.119/A.120 split of household saving between deposits and other financial
  assets is a single config scalar — the paper never states the fractions.
- Household cross-sectional heterogeneity is generated parametrically
  ([synthetic-data.md](synthetic-data.md)); the marginal shapes are HFCS/ESA-like
  but the joint income–wealth–debt–tenure distribution is not an empirical copula.
- 18 sectors rather than 64 NACE-2 industries.

## What the model does do

40 quarters at 595 firms (`--seed 42`), post-conformance: zero bankruptcies,
output converging to a steady state, full employment of the active population
from t4, PPI 1.000 → 1.112 (~1.06%/yr), profits positive throughout, and
**GDP by output, expenditure and income identical to 1e-6 × output every
quarter from t1** — the primary stock-flow-consistency check, now exact rather
than approximate. The wage, full-wage, rent, social-benefit and corporate-tax
circuits each balance to 1e-6, and bank loan volumes equal the loan book every
quarter. The economy-wide excess-demand hole is gone (0.00 at t1, < 0.1% of
production thereafter). Housing clears ~1,290 sales. Determinism holds bit-for-bit
at 1/2/4/8 threads across seeds 1, 7, 42, 99, 2024.

| Tick | 1 | 5 | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|
| Production | 18,810 | 21,189 | 26,187 | 29,959 | 30,162 | 30,195 |
| PPI | 1.000 | 1.013 | 1.029 | 1.059 | 1.086 | 1.112 |
| HPI | 1.0000 | 1.0000 | 0.9991 | 0.9952 | 0.9919 | 0.9911 |
| GDP identity gap | 0 | 0 | 0 | 0 | 0 | 0 |

The main caveat is the government-consumption drift above; read it before
quoting the fiscal series.
