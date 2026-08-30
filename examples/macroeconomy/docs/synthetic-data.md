# The synthetic population

The paper initialises from OECD input-output tables, HFCS household microdata,
Compustat firm microdata, and BIS/IMF/World Bank series. This implementation has
none of those, so `data.rs` *solves* an initial state that satisfies the model's
own equations instead of fitting one to data.

The distinction matters: nothing here is tuned to make the simulation behave.
Every quantity is derived from an accounting identity or from an initial
condition the paper states.

## Why the initial state must be solved, not guessed

Several of the paper's equations are simultaneously binding at `t = 0`:

```
A.25:  L ≤ ρ^DtE · K                     (with ρ^DtE = 1, so L ≤ K)
A.26:  K − L + D ≥ Π̄ / ρ^RoE            (capital large relative to profit)
A.27:  D + S + M + K ≤ Π̄ / ρ^RoA        (assets small relative to profit)
```

An initial state that violates any of them refuses all firms credit on tick 1.
`capital_per_output` is solved from A.27 and `debt_to_capital` from A.26, so all
three hold jointly at initialisation.

## Construction order

1. **Social accounting matrix.** `solve_sam()` closes
   `Y_s = intermediates + capital + C + I + G + X − M` per sector using national
   accounting shares. Everything downstream that needs a sectoral weight —
   `cpi_weights`, government consumption weights, investment weights, trade
   weights — is a normalised column of this matrix, never a uniform `1/18`.

   Intermediate and capital demand are column sums over the technology matrices
   and are not proportional to gross output, so the identity is closed *per
   sector* by taking imports as the sectoral residual; gross exports stay at the
   calibrated share of output, and where domestic supply still exceeds every use
   the surplus is booked as extra exports rather than negative imports. The
   aggregate net trade position is the same either way. `max_identity_gap()` is
   asserted `< 1e-9` by the stock-flow-consistency test at five seeds.

2. **Saving and investment rates.** `ψ` and `ψ^H` are solved from A.101/A.102 so
   that initial consumption and investment match the SAM's final-demand columns.

3. **Firms.** Sizes are a Pareto draw normalised within each sector to hit the
   target headcount, giving employment heterogeneity (CV 0.63 at 33 firms per
   sector). Initial production, prices, demand, inventory, and input stocks come
   from A.50–A.56. Initial costs and profits are computed from A.57/A.58 — not
   assumed.

4. **Individuals and households.** Employed, unemployed at 7%, and inactive at
   46.6% (Poledna Table 5). The inactive supply no labour and earn no individual
   income; the household's `sb^O` supports them.

   The population carries cross-sectional dispersion so the distributional
   equations (A.105 saving rate, A.30 LTI cap, tenure) have structure to bite
   on. Every draw is rescaled to hold the aggregate it feeds, so the SAM and the
   A.23 reserve solve are untouched:

   | Draw | Shape | Rescaled to |
   |---|---|---|
   | Household size (1–5) | discrete, HFCS-like Austrian shares `[.37 .30 .15 .12 .06]` | population total (last household absorbs remainder) |
   | Labour status per household | shuffled E/U/N pool walked household by household | the aggregate E/U/N counts, exactly |
   | Worker wage | lognormal(σ=0.4) around the firm's per-worker wage | `Σ_{i∈I_f} w_i = w_f(0)`, per firm |
   | Deposits, other financial assets, consumption debt, mortgage LTV | lognormal(σ=0.4–0.5) multipliers | the homogeneous aggregate for each |
   | Tenure | ownership ranked by an income+wealth score with noise | exactly `OWNER_OCCUPIER_SHARE` own |
   | Property value | lognormal(σ=0.5) around the 4.5×-income anchor | the aggregate property value |
   | `sb^O` | base + inactive-member + size weight | `0.415 × wage bill` |

   The generator RNG (`GenRng`, a `data.rs`-local splitmix64) is kept separate
   from `MacroRng` so the population draws never perturb the simulation's own
   determinism keying.

5. **Banks.** Reserves from A.23; equity proportional to loans granted.
   Household deposits are topped up so that A.23 reserves are non-negative,
   which they otherwise are not.

6. **Government.** Consumption weights and the `sb^O` level from the SAM and
   from OECD social-expenditure shares. Both the history *and* the current
   aggregate are seeded — see below.

7. **History.** 52 quarters, the window A.2's AR(1) fits over, derived from
   `quarters_between(first_real_data_quarter, initialisation)` rather than
   chosen. Carries a trend and a small wobble: a flat history makes every AR(1)
   forecast zero change forever.

## Every AR(1) series needs an initial condition

Seven series are seeded: production, sectoral production, PPI, CPI, HPI, RPI,
and government consumption. Both the history and the current aggregate are set,
because A.95's fit reads both.

Government consumption is the one where this is easy to overlook, since the
model produces the series itself. It still needs a seed. An AR(1) fitted on an
empty history with a zero current level forecasts zero; the forecast sets the
target, the target determines the realised flow, and the realised flow feeds the
history. Left unseeded it is a self-sustaining zero, and government demand is
about 18% of final demand.

Endogenous propagation does not remove the need for an initial condition — A.2's
production AR(1) is seeded for exactly the same reason.

## What remains synthetic

- Sector count is 18 rather than the paper's 64 NACE-2 industries.
- The input-output, capital-compensation and net-fixed-asset matrices are banded
  synthetic matrices, not OECD ICIO tables.
- Household heterogeneity is generated parametrically (the table above), not
  drawn from HFCS microdata. The marginal shapes are HFCS/ESA-like but the
  joint distribution — the correlation between income, wealth, debt and tenure —
  is only what the ranking and the shared income scale induce, not an empirical
  copula. Consumption weights are not differentiated by income quintile as in
  Wiese A.7.5.1.
- The A.105 saving-rate and A.106 investment-rate coefficients are synthetic
  priors with the intercept solved to the SAM, not a linear model estimated on
  HFCS — see `deviations.md`.
- Bank-firm and bank-household matching is by simple assignment rather than the
  linear sum assignment problem the paper solves.
