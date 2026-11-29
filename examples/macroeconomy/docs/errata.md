# Errata — corrections to the appendix as printed

Wiese et al. (2024) appendix A prints a number of equations that are internally
inconsistent, contradicted by the surrounding prose, or contradicted by the
Poledna et al. (IIASA WP-20-001) online appendix that Wiese cites as the source.
This file lists every place the implementation departs from the *printed* symbols
because the printed symbols cannot be what was meant. These are distinct from the
deliberate modelling choices in [deviations.md](deviations.md) and the
data-substitution gaps in [limitations.md](limitations.md).

Referenced from `equations.rs` and `systems.rs`.

## A.59 — the idiosyncratic growth term is a ratio, not a growth rate

**Printed:** `γ̄_f(t) = Q_f(t−1) / (Y_f(t−1) + S_f(t−2))`.

**Applied:** `γ̄_f(t) = Q_f(t−1) / (Y_f(t−1) + S_f(t−2)) − 1`.

A.60 consumes this as `(1 + φ^Q_F γ̄_f)`, so the printed ratio — which sits near
1 in any balanced state — would roughly double predicted demand every quarter.
A.74 prints the *identical* ratio for demand-pull inflation **with** the `− 1`,
and consumes it the same way in A.73. The `− 1` is missing from A.59 only.

Inert under Table 4's calibration (`φ^Q_F = φ^DP = 0`), but live the moment
either is switched on. See `equations.rs::idiosyncratic_growth_a59`.

## A.59 — the case condition contradicts its own prose

**Printed:** the term applies "if there is either (real) excess demand
(`Y_f(t−1) + S_f(t−2) ≤ Q_f(t−1)`) and the firms' price is above the market
average (`P_f(t−1) ≥ P_s(t−1)`) or if there is (real) excess supply
(`Y_f(t−1) + S_f(t−2) ≥ Q_f(t−1)`) and the firms' price is **below** the market
average (`P_f(t−1) ≥ P_s(t−1)`)".

**Applied:** the second branch tests `P_f(t−1) ≤ P_s(t−1)`.

The prose says "below" and the symbol says `≥`. Taking the symbol literally
makes the two branches differ only in the demand test, which makes the price
test redundant. A.74/A.75 inherit the same condition and the same defect.

## A.66 — missing predicted-demand term in the work-effort ratio

**Printed:** `φ^WE = min(h^max, min(M_f, K_f) / (h_f(0) Σ_i H_i))`.

**Applied:** `φ^WE = min(h^max, min(Q̄_f, M_f, K_f) / (h_f(0) Σ_i H_i))`.

Poledna's online appendix A.25, cited by A.66 as its source, carries the firm's
desired supply `Q_i^s` inside the inner `min`. Wiese's own A.72 also carries the
demand term (`min(Ŷ_f, H_f, M_f, K_f)`); only A.66 drops it. Without it, A.55
opens every firm at `M_f(0) = Y_f(0)/ω^M` and A.78 with `φ^M = 1` restores that
ratio every quarter, so `φ^WE` is pinned at `1/ω^M = 1.176` forever and A.69
compounds wages ~17.6 %/quarter until the economy fails. `Q̄_f` (A.60 predicted
demand) is used rather than `Ŷ_f` (A.62 target production) because target
production depends on `H_f`, which depends on this factor — using it would be
circular. See `equations.rs::work_effort_a66_a67`.

## A.80 / A.89 — sign of interest received on positive deposits

**Printed (A.80):** `… − r(t) [D_f(t−1)]^+ …` inside the predicted deposit
*change*.

**Applied:** `… + r(t) [D_f(t−1)]^+ …`.

As printed, holding cash makes a firm poorer. Poledna's online appendix A.33 —
the cash-flow equation A.80 derives from — carries this term as
`+ r̄(t) max(0, D_i(t−1))`, labelled "interest received". A.89 in the same Wiese
paper carries the identical pair with the correct sign inside its cost block. The
overdraft term `+ r^{F-O}[D_f(t−1)]^−` keeps its printed sign (a firm *pays* on a
negative balance). See `systems.rs::planning_and_production`.

## A.25 / A.93 — the overdraft term

**A.93 printed:** `E_f(t) = D_f(t) + P_f S_f + Σ_{s'} P_{s'}(M_{fs'} + K_{fs'}) − L_f`.

`D_f` appears once; a negative `D_f` *is* the overdraft `[D_f]^-`. The example
kept a separate `Firm::overdraft` field and subtracted it *again* in A.93, so a
−10 deposit balance produced −20 of equity. Fixed: A.93 has no `− overdraft`
term, `Firm::overdraft` is a derived reporting field, and no other equation
subtracts it on top of a negative `firm.deposits`.

**A.25 printed:**
`V_l ≤ ρ^DtE Σ_s P_s K_fs − L_f(t−1) + [D_f(t−1)]^− + r^{F-O}(t)[D_f(t−1)]^− − Σ_l r_l V_l`
— the overdraft terms carry a **`+`** sign.

**Sign ambiguity.** For A.22/A.40's "interest received on overdrafts" to be
*income* to the bank, `[·]^-` must be a positive magnitude. Under that reading
A.25's `+[D]^-` *raises* a firm's borrowing capacity when it is overdrawn, which
is backwards — an overdraft is a liability. The implementation uses the
economically coherent form
`ρ^DtE Σ P_s K_fs − L_f − [D_f]^- − r^{F-O}[D_f]^- − Σ_l r_l V_l`
(overdraft and its interest both reduce capacity), with `L_f = short + long`.
See `systems.rs::borrower_credit_cap`. Both readings are recorded here; the
printed `+` is treated as a sign slip.

## A.101 — VAT wedge is `1/(1+τ^VAT)`, not `1/τ^VAT`

**Printed:** `C_hs(0) = (1/τ^VAT)(1 − φ^SR_h(0)) c^CPI_s Y_h(t)`.

**Applied:** `C_hs(0) = (1/(1+τ^VAT))(1 − φ^SR_h(0)) c^CPI_s Y_h(t)`.

`τ^VAT = 0.1529`; dividing by it multiplies consumption sevenfold and no initial
state closes. The VAT wedge on a gross-of-tax budget is `1/(1+τ^VAT)`, which is
also the form A.105 uses in the body of the model. See `data.rs`.

## A.109 — annuity denominator exponent sign

**Printed:** `4 r*(P_h − W^FA_h) / (1 − (1 + r*)^{m_l})`, a **positive** exponent.

**Applied:** `… / (1 − (1 + r*)^{−m_l})`, the standard annuity denominator.

With `r* > 0` over `m_l = 100` quarters the printed denominator is large and
negative, so the interest leg of the cost of buying comes out negative — buying
looks cheaper the higher mortgage rates go, and A.110 tips households into the
market exactly when credit is dearest. The surrounding text ("the second term
corresponds to interest") describes the standard form. See
`equations.rs::purchase_cost_a109`. (Also listed in deviations.md as historically
the fourth declared departure; it is an erratum correction, not a modelling
choice, so it lives here.)

## A.15 — `1/m_{s's}` in the stock-change and output legs

**Printed:** the "changes in stocks and inventories" and output blocks divide the
intermediate-use term by `1/m_{s's}`.

**Applied:** multiply by `m_{s's}` (the intermediate actually used per unit of
output).

`m_{s's}` is already a per-unit coefficient; `1/m` has no dimensional reading and
does not close the identity. The same misprint appears in both A.15 legs. See
`systems.rs::realised_accounting`.

## A.113 / A.115 — the random reduction is a percentage, not a fraction

**Printed:** `P_p(t) = (1 − exp ε) P_p(t−1)`, with `ε ~ N(μ^PM, σ^PM)` and
A.7.2 giving `μ^PM = 1.4531`.

**Applied:** `P_p(t) = (1 − exp(ε)/100) P_p(t−1)`, with the reduction clamped to
`[0, 0.95]`.

Taken literally the median draw is `exp(1.4531) = 4.28`, so the multiplier is
`1 − 4.28 = −3.28` and every unsold property flips to a negative price on its
first markdown. Read as a *percentage* the median haircut is 4.28%, which is
what the underlying Carro et al. (2023) estimates describe. The same applies to
A.115 with `μ^RM = 1.6559` (5.24%). The clamp guards the far tail: `exp ε ≥ 100`
needs `ε ≥ 4.6`, about 6.4σ out, but one such draw would poison every downstream
index. See `equations.rs::price_or_rent_reduction_a113_a115`.

## A.4.1 / A.45 — the inflation target is annual, the inflation rate is quarterly

**Printed (A.4.1):** "We assume target CPI inflation to be `π* = 0.02`."

**Applied:** `π*/4` wherever A.45 compares it against `π^CPI(t)`.

A.19 forms `π^CPI(t) = log(P^CPI(t)/P^CPI(t−1))` — a quarterly log-change — and
A.45 compares `π^CPI(t)` directly with `π*`. 0.02 is the ECB's *annual* target;
charged per quarter it aims the Taylor rule at 8.2% a year. The stored parameter
keeps the paper's printed 0.02 so the two can be compared side by side; the
conversion happens at the point of use in
`systems.rs::quarterly_inflation_target`.

The same units question arises for the opening interest rates, but there is no
erratum there: A.24 estimates every rate from ECB/BIS series at initialisation,
so the paper states no numeric value to be faithful to. Those are synthetic-data
choices ([deviations.md](deviations.md) §5) and are quarterly because a tick is
a quarter.

## A.98 — `τ^SIF` omitted from the revenue equation

**Printed:** revenue's labour term is
`P^CPI(t)(τ^SIW + τ^INC(1 − τ^SIW)) Σ_i w_i(t)` — employees' contribution only.

**Applied:** the term also carries employers' contributions `τ^SIF`, and
`firm.costs` carries the matching `τ^SIF · w_f` so the wage circuit stays closed.

The prose directly above A.98 reads "The government collects social contributions
(τ^SIF employers', τ^SIW employees')"; Table A.12 lists τ^SIF under Revenue;
footnote 66 sources it from OECD D611. A.50 sets `w_f(0)` from labour
*compensation* (ESA D.1 = wages + employers' social contributions), so the firm
is already paying it inside `w_f`. Poledna A.59 collects both legs. See
`systems.rs::update_government_accounts` and `data.rs`.

## Observed but deliberately **not** altered

These are anomalies in the printed model that the implementation reproduces
faithfully because there is no coherent alternative reading — they are recorded
here so a reader is not surprised by the behaviour.

- **A.110 buy probability is backwards.**
  `p^B_h = 1/(1 + exp(φ^B(C^R − C^B)))` makes a household *less* likely to buy
  when renting is expensive relative to buying. Reproduced verbatim
  (`equations.rs::buy_probability_a110`).

- **`ρ^RoA = 0.05` is applied to quarterly profit as printed.** A.3.2 states no
  period for it, and 0.05 against a quarterly `Π_f` is a 20% annual return on
  assets. An earlier pass reinterpreted it as annual and divided by four; that
  was reverted. A.28 applies `ρ^LTI-C = 0.36` to a quarterly income base, so the
  paper demonstrably does use quarterly bases for these ratios, and once the
  capital stock follows A.5.1's own construction the screen is no longer the
  binding constraint (measured: 408 vs 510 of credit granted across the two
  readings). The printed value stands.

- **CPI asymmetry between A.89 and A.133.** A.89's firm wage cost uses `w_f`
  (unindexed beyond A.69), while A.133's household wage income uses
  `P^CPI(t) w_i`. Household wage income therefore grows at roughly `(1+π)^2`
  against a firm wage cost at `(1+π)`. This asymmetry is in the paper, not
  introduced here.
