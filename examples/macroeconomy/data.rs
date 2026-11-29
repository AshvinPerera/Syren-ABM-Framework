use std::error::Error;
use std::fmt;
use std::path::PathBuf;

use super::components::{
    Bank, CentralBank, Firm, FirmRealised, FirmStockBaseline, FirmStocks, FirmTargets,
    GovernmentAccount, GovernmentEntity, Household, HouseholdDemand, HouseholdHistory, Individual,
    IndividualWageHistory, Property, RestOfWorld, LABOUR_EMPLOYED, LABOUR_INACTIVE,
    LABOUR_UNEMPLOYED, NOT_LINKED, PROPERTY_FOR_RENT, PROPERTY_FOR_SALE, PROPERTY_OWNER_OCCUPIED,
    PROPERTY_RENTAL, SECTORS,
};
use super::messages::{
    BUYER_FIRM, BUYER_HOUSEHOLD, LOAN_FIRM_LONG, LOAN_FIRM_SHORT, LOAN_HOUSEHOLD_CONSUMPTION,
    LOAN_MORTGAGE,
};
use super::state::{CountryParameters, MacroEnvironment, MacroeconomyConfig};

/// Initial utilisation rates of intermediate and capital stocks, `omega^M` and
/// `omega^K`. Both 0.85 (Appendix A.5.1, following Poledna et al.), so a firm
/// starts with `1/0.85 = 1.18` quarters of inputs on hand.
const OMEGA_INTERMEDIATE: f64 = 0.85;
const OMEGA_CAPITAL: f64 = 0.85;

/// Quarters of history the AR(1) expectation fits see at t=0.
///
/// Not a tuned length. A.2 refits the AR(1) each quarter on real data "from
/// 2000-Q1 up to the initialisation time" plus simulation output, so the
/// prefix is exactly the span between those two dates -- both of which the
/// model already carries as `first_real_data_quarter` and
/// `MacroeconomyConfig::initialisation`. `quarters_between` derives it.
///
/// The length is load-bearing. With the previous 8 quarters the fit had no
/// anchor: it extrapolated a 239% growth forecast off its own oscillation,
/// which drove A.60 to target 62% above feasible output and A.45 to a 24%
/// policy rate. A *flat* history is equally bad in the other direction -- it
/// predicts zero change forever, which is what pinned `hpi` at 1.000000.
///
/// See `quarters_between`. Trend and amplitude of the synthetic prefix:
const HISTORY_TREND: f64 = 0.004;
const HISTORY_WOBBLE: f64 = 0.003;

/// Share of gross output paid out as wages.
///
/// Initial prices are 1 (A.52), so A.77 unit cost is
/// `w_f/Y_f + sum_s' m + sum_s' d + tau^PROD`. The labour share plus the
/// technology row sums plus the production tax must leave a positive margin,
/// or A.58 hands every firm a negative initial profit and the A.27 credit
/// screen locks the whole economy out of borrowing at t=0.
const LABOUR_SHARE: f64 = 0.55;
/// Exports and imports as a share of gross output.
const EXPORT_SHARE: f64 = 0.10;
const IMPORT_SHARE: f64 = 0.10;
/// Final-demand composition, as shares of value added.
///
/// The goods-market identity alone does not pin the split: it is satisfied by
/// *any* division of final demand, including one households cannot afford. The
/// first attempt handed households the whole residual — 83% of GDP against the
/// ~42% they receive as net labour income — so the A.101 saving-rate solve went
/// negative, clamped, and left a quarter of output unsold anyway.
///
/// These are the national-accounting proportions of a small open European
/// economy (Austria: household consumption ~52% of GDP, government ~20%, gross
/// fixed capital formation ~23%). They are structural facts about the shape of
/// an economy, stated and cited — not knobs turned until the run behaved.
/// Firm capital purchases `d_{s's} Y_f` are part of GFCF, so household
/// investment is what is left of GFCF once firms have bought theirs.
const CONSUMPTION_SHARE_OF_VALUE_ADDED: f64 = 0.52;
const GOVERNMENT_SHARE_OF_VALUE_ADDED: f64 = 0.20;
const GFCF_SHARE_OF_VALUE_ADDED: f64 = 0.23;
/// Unemployment benefit replacement rate on *gross* income. Poledna B.2 derives
/// this from the statutory 55% of net income as
/// `0.55 * (1 - tau^INC) * (1 - tau^SIW)`, so it is computed, not chosen.
const BENEFIT_NET_REPLACEMENT_RATE: f64 = 0.55;
/// `phi^StY`, the target inventory-to-production fraction. Table 4 (Austria),
/// verified against the paper p. 13. A.54 sets `S_f(0)` to exactly this
/// fraction of initial output, so it must match `CalibrationParameters`.
const CALIBRATION_PHI_ST_Y: f64 = 0.10;
/// Opening firm debt as a multiple of quarterly gross output.
///
/// Set from what A.92 makes serviceable rather than as a share of the capital
/// stock. A.3.2 gives long-term firm loans a two-year maturity and A.92
/// amortises straight-line, so a stock of `L` costs `L/8 + r L` a quarter --
/// about 13% of principal. Against an operating surplus near 27% of quarterly
/// output, debt service stays under ~40% of the surplus at `L = 0.8 Y_q`, which
/// leaves A.27 clearing with roughly 2.5x headroom so firms can roll.
///
/// Apportioned across firms by capital share, as Poledna C.1 apportions `L^I`.
/// A share of the capital stock is the wrong anchor here: once the capital
/// stock is set from a capital-output ratio (step 2b) rather than from the
/// credit screen, 0.45 of it is 3.6 quarters of output, whose 45%-of-output
/// quarterly instalment no firm can fund. Firms then went overdrawn, A.61
/// turned predicted profits negative, A.27 refused the rollover, and the
/// population spiralled.
const FIRM_DEBT_TO_QUARTERLY_OUTPUT: f64 = 0.8;
/// `NFA / capital compensation`: the firm capital stock expressed in years of
/// the capital-compensation flow.
///
/// A.5.1 builds all three technology matrices the *same* way -- "dividing each
/// column ... by the corresponding sectoral gross output":
///
///   m_{s's} = intermediate use / gross output
///   d_{s's} = capital compensation / gross output
///   k_{s's} = net fixed assets  / gross output
///
/// Because `k` and `d` share that denominator, their ratio is a pure
/// data quantity -- net fixed assets over capital compensation -- and is the
/// one relationship the paper's construction actually pins. Anchoring `k` to
/// `d` this way rather than to output directly also removes a units trap: `m`
/// and `d` are flow/flow and so period-invariant, while `k` is stock/flow and
/// is not. A.56 applies `k` to a *quarterly* `Y_f(0)`, so a `k` taken from the
/// annual OECD fixed-asset tables the paper cites has to be multiplied by four.
///
/// UNPINNED (docs/synthetic-data.md): the paper reads this off the OECD annual
/// fixed-assets table and the ICIO capital-compensation row. There is no such
/// table here, so the ratio is stated. It is the single number the firm capital
/// structure rests on and it has not been checked against a source in-tree.
const CAPITAL_STOCK_TO_ANNUAL_CAPITAL_COMPENSATION: f64 = 7.5;
const QUARTERS_PER_YEAR: f64 = 4.0;
/// How far above A.26's own boundary the initial firms are placed.
const ROE_HEADROOM: f64 = 1.3;
/// How far above `rho^RoA` the initial firms are placed, so the A.27 screen has
/// headroom rather than sitting on its own boundary.
const ROA_HEADROOM: f64 = 1.6;
/// Representative quarterly loan rate used when sizing the initial balance
/// sheet. Only affects the interest term of the A.27 solve below.
const INITIAL_LOAN_RATE: f64 = 0.00625;
/// Bank equity as a share of the loans it has granted (Poledna: "initial bank
/// equity is proportional to total loans granted").
const BANK_EQUITY_TO_LOANS: f64 = 0.12;
/// Dwelling value as a multiple of annual household income, and the gross
/// rental yield on it.
/// Dwelling value as a multiple of annual household income.
///
/// Must not coincide with `rho^LTI-M`. It used to be 4.5, exactly the ESRB
/// mortgage loan-to-income multiple in `CountryParameters::mortgage_lti`, which
/// put the median buyer's requested mortgage within a few per cent of its own
/// A.30 cap by construction -- measured mean cap 50.3 against mean requested
/// 51.8, with the LTI bound binding 3,289 times. In the paper the two come from
/// unrelated sources (HFCS property values and an ESRB regulatory multiple) and
/// their ratio is an empirical fact, not an identity. Austrian dwelling prices
/// ran about 4x gross annual household income over the estimation window.
const HOUSE_PRICE_TO_INCOME: f64 = 4.0;
const GROSS_RENTAL_YIELD: f64 = 0.045;
/// Share of households that own their residence, and of owners who let out an
/// additional property.
const OWNER_OCCUPIER_SHARE: f64 = 0.60;
/// Mortgage debt as a share of owner-occupied property value, and consumption
/// debt as a share of quarterly household income.
const MORTGAGE_TO_VALUE: f64 = 0.25;
const CONSUMPTION_DEBT_TO_INCOME: f64 = 0.20;
/// Household financial assets held outside deposits, as a share of deposits.
const OTHER_FINANCIAL_TO_DEPOSITS: f64 = 0.28;
/// Quarters of income a household holds as deposits, before the A.23 reserve
/// solve below tops it up.
const HOUSEHOLD_DEPOSIT_QUARTERS: f64 = 1.4;
/// Margin by which deposits plus bank equity exceed the loan book, so banks
/// open with positive reserves rather than on the boundary.
const RESERVE_HEADROOM: f64 = 0.10;

/// How many agents of each kind to generate.
///
/// Every field is a count or a rate, never an absolute money amount, so the
/// same generator produces a 286-entity fixture and a ~2M-agent population
/// without changing any other constant in this file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PopulationScale {
    pub firms_per_sector: u32,
    pub employees_per_firm: u32,
    pub unemployment_rate: f64,
    /// Share of the total population that is economically inactive.
    ///
    /// Wiese A.8 and Table A.15 define `I^N`, the set of not-economically-active
    /// individuals; they belong to households and consume, but supply no labour
    /// and earn no individual income (A.104 supports them through `sb^O`).
    pub inactive_rate: f64,
    pub banks: u32,
}

impl PopulationScale {
    /// The smallest population that still exercises every mechanism: more than
    /// one firm in a sector (so A.140 seller priority is observable), more than
    /// one bank (so the A.12 credit search has somewhere to go), and enough
    /// workers per firm that hiring and firing are not all-or-nothing.
    pub fn tiny() -> Self {
        Self {
            firms_per_sector: 1,
            employees_per_firm: 8,
            unemployment_rate: 0.07,
            // Poledna Table 5 (Austria): H^act = 4,729,215 economically active
            // against H^inact = 4,130,385 inactive, i.e. 46.6% of the
            // population.
            inactive_rate: 0.4661,
            banks: 2,
        }
    }

    pub fn firm_count(&self) -> u32 {
        self.firms_per_sector * SECTORS as u32 + 1
    }
}

impl Default for PopulationScale {
    fn default() -> Self {
        Self::tiny()
    }
}

/// Deterministic generator-local RNG.
///
/// Kept separate from `MacroRng` so population generation does not depend on a
/// `RunContext`, and so a change to the simulation's stream cannot silently
/// change the initial state.
struct GenRng(u64);

impl GenRng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Bounded Pareto draw with the exponent Poledna C.1 uses for the firm size
    /// distribution (-2), clamped so a single firm cannot take a whole sector.
    fn pareto_size(&mut self, max_ratio: f64) -> f64 {
        let u = self.unit().clamp(1e-6, 1.0 - 1e-6);
        (1.0 / (1.0 - u)).min(max_ratio)
    }

    /// Box-Muller standard-normal transform, scaled and shifted.
    fn normal(&mut self, mean: f64, sigma: f64) -> f64 {
        if sigma == 0.0 {
            return mean;
        }
        let u1 = self.unit().clamp(f64::MIN_POSITIVE, 1.0);
        let u2 = self.unit();
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        mean + sigma * z
    }

    /// Lognormal draw with a given multiplicative *median* and log-scale sigma,
    /// clamped to a sane band. Used for per-agent dispersion multipliers that
    /// are then rescaled to hold an aggregate.
    fn lognormal_multiplier(&mut self, sigma_log: f64) -> f64 {
        self.normal(0.0, sigma_log).exp().clamp(0.05, 20.0)
    }

    /// Draw an index in `0..weights.len()` proportional to `weights`.
    fn categorical(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().sum();
        if total <= 0.0 {
            return 0;
        }
        let mut draw = self.unit() * total;
        for (i, w) in weights.iter().enumerate() {
            draw -= w.max(0.0);
            if draw <= 0.0 {
                return i;
            }
        }
        weights.len() - 1
    }

    fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            values.swap(i, j);
        }
    }
}

pub trait DataProvider {
    fn load(&self, config: &MacroeconomyConfig) -> Result<InitialData, DataError>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InitialisationRecipeStep {
    pub id: &'static str,
    pub source: &'static str,
    pub method: &'static str,
    pub unresolved_exactness: &'static str,
}

pub fn thesis_initialisation_recipe() -> Vec<InitialisationRecipeStep> {
    vec![
        InitialisationRecipeStep {
            id: "firm-compustat-sampling",
            source: "Thesis Ch. 6 pp. 172-176",
            method: "Sample firms with replacement from Compustat, rescale employees, deposits, and debt to OECD sector and balance-sheet aggregates, then set initial production, prices, demand, inventory, intermediate inputs, capital inputs, costs, profits, and equity from the thesis equations.",
            unresolved_exactness: "Exact random seed stream and weighted-sampling tie behavior are not given.",
        },
        InitialisationRecipeStep {
            id: "bank-compustat-sampling",
            source: "Thesis Ch. 6 pp. 160-168",
            method: "Sample banks with replacement from Compustat where available, create a single aggregate bank otherwise, rescale deposits/liabilities/equity to IMF/OECD aggregates, and initialize reserves from deposits, equity, and loans.",
            unresolved_exactness: "Exact sampling order and assignment tie behavior are not given.",
        },
        InitialisationRecipeStep {
            id: "household-hfcs-sampling",
            source: "Thesis Ch. 6 pp. 192-204",
            method: "Draw households from HFCS using survey weights, map income, assets, liabilities, tenure, rent, and consumption fields, then rescale consumption, social benefits, wealth, and debt to macro aggregates.",
            unresolved_exactness: "Exact weighted-sampling implementation and country fallback microstate construction are not given.",
        },
        InitialisationRecipeStep {
            id: "individual-hfcs-linking",
            source: "Thesis Ch. 6 pp. 204-207",
            method: "Link individuals to sampled households through HFCS ids, map labour status, wages, unemployment benefits, education, age, and sector, then adjust labour status and employment sector to aggregate unemployment, vacancies, and sector employment.",
            unresolved_exactness: "Exact random choices used when adjusting statuses/sectors are not given.",
        },
        InitialisationRecipeStep {
            id: "linear-sum-assignments",
            source: "Thesis Ch. 6 pp. 162, 176, 196, 206",
            method: "Use linear sum assignment for firm-employee, firm-bank, household-bank, and household-property matching so micro relationships are close to aggregate wages, deposits, debts, and property wealth.",
            unresolved_exactness: "Assignment solver, cost scaling, and tie-breaking are not given.",
        },
        InitialisationRecipeStep {
            id: "scale-factor",
            source: "Paper specification and thesis figures in Ch. 6",
            method: "Represent 1000 real agents with one simulated agent.",
            unresolved_exactness: "No unresolved model choice; exact empirical counts still depend on source vintages and rounding.",
        },
    ]
}

#[derive(Clone, Debug)]
pub struct InitialData {
    pub environment: MacroEnvironment,
    /// The solved social accounting matrix the initial state was built from.
    /// `sam.max_identity_gap()` must be ~0.
    pub sam: SyntheticSam,
    pub firms: Vec<Firm>,
    pub individual_wage_histories: Vec<IndividualWageHistory>,
    pub household_demands: Vec<HouseholdDemand>,
    pub household_histories: Vec<HouseholdHistory>,
    pub firm_stocks: Vec<FirmStocks>,
    pub firm_stock_baselines: Vec<FirmStockBaseline>,
    pub firm_targets: Vec<FirmTargets>,
    pub firm_realised: Vec<FirmRealised>,
    pub individuals: Vec<Individual>,
    pub households: Vec<Household>,
    pub banks: Vec<Bank>,
    pub government_entities: Vec<GovernmentEntity>,
    pub government_accounts: Vec<GovernmentAccount>,
    pub central_banks: Vec<CentralBank>,
    pub properties: Vec<Property>,
    pub rest_of_world: Vec<RestOfWorld>,
}

#[derive(Clone, Debug, Default)]
pub struct FixtureDataProvider;

impl DataProvider for FixtureDataProvider {
    fn load(&self, config: &MacroeconomyConfig) -> Result<InitialData, DataError> {
        // Config is applied to the environment *before* the population is
        // generated, so the generator reads the final coefficients. Applying it
        // afterwards would leave a config that overrides `io_matrix` changing
        // the simulation's coefficients but not the firms' initial stocks,
        // breaking the A.55/A.56 consistency the initial state is built for.
        let mut environment = MacroEnvironment::new(config.seed);
        if let Some(path) = &config.config_path {
            super::config::apply_config_file(path, config.scenario.as_deref(), &mut environment)
                .map_err(|error| DataError::Config(error.to_string()))?;
        }
        environment.policy = config.policy;
        let mut scale = PopulationScale::tiny();
        scale.firms_per_sector = config.firms_per_sector.max(1);
        Ok(synthetic_population(
            scale,
            config.seed,
            &config.initialisation,
            environment,
        ))
    }
}

#[derive(Clone, Debug)]
pub struct RealDataProvider {
    pub data_dir: PathBuf,
}

impl DataProvider for RealDataProvider {
    fn load(&self, config: &MacroeconomyConfig) -> Result<InitialData, DataError> {
        Err(DataError::MissingAssets {
            data_dir: self.data_dir.clone(),
            country: config.country.clone(),
            initialisation: config.initialisation.clone(),
            required: vec![
                "OECD ICIO tables",
                "OECD business demography and employment by activity",
                "OECD financial balance sheets",
                "OECD social expenditure and tax receipts",
                "IMF quarterly macro and financial series",
                "World Bank fiscal/unemployment/NPL series",
                "BIS policy rates",
                "ECB HFCS household and individual microdata",
                "Compustat firm and bank microdata",
                "ESRB macroprudential mortgage measures",
            ],
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DataError {
    MissingAssets {
        data_dir: PathBuf,
        country: String,
        initialisation: String,
        required: Vec<&'static str>,
    },
    Config(String),
}

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DataError::MissingAssets {
                data_dir,
                country,
                initialisation,
                required,
            } => {
                write!(
                    f,
                    "real-data mode for {country} at {initialisation} needs external assets in {}: {}",
                    data_dir.display(),
                    required.join(", ")
                )
            }
            DataError::Config(message) => write!(f, "config error: {message}"),
        }
    }
}

impl Error for DataError {}

/// Build a stock-flow-consistent synthetic population.
///
/// Everything below is *derived* — from the technology matrices, from an
/// accounting identity, or from a stated structural ratio. Nothing is chosen
/// because it makes a run look better; if a value here is ever picked that way,
/// that is a defect in the method, not a calibration.
///
/// Order matters, because each step feeds the next:
///   1. draw employment, derive output   (Poledna C.1)
///   2. close the goods-market identity  (A.101/A.102/A.95, Poledna B.2)
///   3. derive the sector weights from the SAM it just solved
///   4. build balance sheets and close with central-bank equity (Poledna C.5)
pub fn synthetic_population(
    scale: PopulationScale,
    seed: u64,
    initialisation: &str,
    mut environment: MacroEnvironment,
) -> InitialData {
    let history_quarters =
        quarters_between(environment.history.first_real_data_quarter, initialisation);
    let mut rng = GenRng::new(seed);

    // ---- 1. Employment and output -------------------------------------
    //
    // Poledna C.1 draws firm employment from a power law with exponent -2 and
    // derives production from it, `Y_i(0) = alpha_i * N_i(0)`. Output is a
    // consequence of the employment draw and labour productivity, never a
    // hand-written number.
    let firm_count = scale.firm_count();
    let mut firm_sector = Vec::with_capacity(firm_count as usize);
    for slot in 0..firm_count {
        // One extra firm doubled into sector 0 so at least one sector always
        // has two sellers, even at `firms_per_sector = 1`.
        let sector = if slot == firm_count - 1 {
            0
        } else {
            (slot / scale.firms_per_sector) as usize % SECTORS
        };
        firm_sector.push(sector);
    }

    let mut raw_size = Vec::with_capacity(firm_count as usize);
    for _ in 0..firm_count {
        raw_size.push(rng.pareto_size(6.0));
    }
    // Normalise within each sector so the sector's headcount is exactly the
    // scale's target, then round to whole people -- labour is only adjustable
    // in whole individuals.
    let mut employees = vec![0u32; firm_count as usize];
    for sector in 0..SECTORS {
        let members: Vec<usize> = (0..firm_count as usize)
            .filter(|&i| firm_sector[i] == sector)
            .collect();
        if members.is_empty() {
            continue;
        }
        let target = scale.employees_per_firm as f64 * members.len() as f64;
        let raw_total: f64 = members.iter().map(|&i| raw_size[i]).sum();
        for &i in &members {
            employees[i] = ((raw_size[i] / raw_total) * target).round().max(1.0) as u32;
        }
    }

    // Sectoral labour productivity h_s (A.5.1: sectoral gross output per person
    // employed). A mild spread so sectors are not identical.
    let mut productivity = [0.0; SECTORS];
    for (s, slot) in productivity.iter_mut().enumerate() {
        *slot = 4.0 * (1.0 + 0.08 * (((s % 5) as f64) - 2.0));
    }

    let mut sector_output = [0.0; SECTORS];
    let mut firm_output = Vec::with_capacity(firm_count as usize);
    for i in 0..firm_count as usize {
        let s = firm_sector[i];
        let output = productivity[s] * employees[i] as f64;
        firm_output.push(output);
        sector_output[s] += output;
    }
    let total_output: f64 = sector_output.iter().sum();

    // ---- 2. Close the goods-market identity ---------------------------
    let government_entity_count = ((firm_count as f64 * 0.25).round() as u32).max(1);
    let mut entities_per_sector = [0u32; SECTORS];
    for entity in 0..government_entity_count {
        entities_per_sector[entity as usize % SECTORS] += 1;
    }
    let sam = solve_sam(&environment.params, sector_output, &entities_per_sector);

    // ---- 2b. Capital stock, from a capital-output ratio ----------------
    //
    // `k_{s's}` used to be solved *backwards from the A.27 credit screen*: pick
    // whatever capital stock makes `Pi_f/(L_f + E_f) >= rho^RoA` pass. That is
    // the tail wagging the dog, and it had a measurable cost. It left the stock
    // about two quarters deep against a depreciation flow of `d_{s's} Y_f` a
    // quarter, so A.79 with the paper's `phi^K = 1` (A.5.1: "we assume
    // phi^M = phi^K = 1") drained it faster than the `T^KD = 1` lag refilled
    // it, A.64 bound economy-wide, and output fell ~55% at t5. `phi^K` was held
    // at 0.25 to work around that -- a declared deviation whose stated cause
    // was this calibration.
    //
    // Two changes, together:
    //
    //  1. `k` is set from a capital-output ratio. Austria's net capital stock of
    //     non-financial corporations runs about 2.2x annual GDP; gross output
    //     here is value added over `1 - io_row`, so per unit of *quarterly gross
    //     output* that is `2.2 * 4 * (1 - io_row) ~ 8`. A.56 holds
    //     `K_fs'(0) = k_{s's} Y_f(0)/omega^K`, so the row sum of `k` delivering
    //     it is `CAPITAL_TO_QUARTERLY_OUTPUT * omega^K`.
    //
    //  2. A.27's `rho^RoA` is read as an **annual** ratio -- see
    //     `docs/errata.md`. A.3.2 lists it beside `rho^CAR = 0.08` (Basel III)
    //     and `rho^LTI-C = 0.36`, which are annual regulatory ratios, and the
    //     thesis confirms `Pi_f` is quarterly. Compared against quarterly profit
    //     as printed, 0.05 demands a 20% annual return on assets, which no
    //     realistic capital structure clears -- which is exactly why the stock
    //     had to be shrunk to pass it. The screen divides by four.
    //
    // A.64 is unaffected either way: substituting A.56 gives
    // `K_f(0) = Y_f(0)/omega^K` whatever the magnitude of `k`. What changes is
    // the balance sheet, the A.25/A.26 caps, and how many quarters of
    // depreciation the stock covers.
    let io_row_mean: f64 = (0..SECTORS)
        .map(|s| environment.params.io_matrix[s].iter().sum::<f64>())
        .sum::<f64>()
        / SECTORS as f64;
    let capital_row_mean: f64 = (0..SECTORS)
        .map(|s| {
            environment.params.capital_compensation_matrix[s]
                .iter()
                .sum::<f64>()
        })
        .sum::<f64>()
        / SECTORS as f64;
    let production_tax_rate = GovernmentAccount::default().production_tax_by_sector[0];
    let margin = 1.0 - LABOUR_SHARE - io_row_mean - capital_row_mean - production_tax_rate;
    // k_row(quarterly) = 4 * d_row * (NFA / annual capital compensation).
    // `capital_row_mean` is `d`, a flow ratio and therefore period-invariant;
    // the factor of four converts the stock/flow ratio from the annual basis
    // the source tables are on to the quarterly output A.56 multiplies.
    let capital_per_output =
        QUARTERS_PER_YEAR * capital_row_mean * CAPITAL_STOCK_TO_ANNUAL_CAPITAL_COMPENSATION;
    // A.26 pulls the opposite way to A.27 and still has to hold at t=0:
    //
    //   A.26:  K - L + D     >= Pi / rho^RoE        (capital large vs profit)
    //   A.25:  L <= rho^DtE * K                     (rho^DtE = 1, so L <= K)
    //
    // With `L = lambda * K`, A.26 rearranges to
    //     lambda <= 1 - (headroom * Pi / rho^RoE - D) / K
    // which is what sets the debt ratio. `FIRM_DEBT_TO_CAPITAL` is the ceiling.
    // A.25 is then slack for any `lambda <= 1`.
    let deposits_per_output = margin;
    let roe_requirement = ROE_HEADROOM * margin / environment.params.return_on_equity.max(1e-9);
    // A.26 is slack by a wide margin at these levels
    // (`K + D - L - Pi/rho^RoE` is positive for any `L` this small), so the
    // debt level is set by serviceability, not by A.26's boundary. Recorded so
    // a change to either side shows up in the audit rather than silently.
    let _roe_slack = capital_per_output + deposits_per_output - roe_requirement;
    let target_k_row = capital_per_output * OMEGA_CAPITAL;
    let current_k_row: f64 = (0..SECTORS)
        .map(|s| {
            environment.params.net_fixed_assets_matrix[s]
                .iter()
                .sum::<f64>()
        })
        .sum::<f64>()
        / SECTORS as f64;
    if current_k_row > 1e-9 {
        let k_scale = target_k_row / current_k_row;
        for row in environment.params.net_fixed_assets_matrix.iter_mut() {
            for cell in row.iter_mut() {
                *cell *= k_scale;
            }
        }
    }

    // ---- 3. Sector weights, derived from the SAM ----------------------
    //
    // A.4's `b_s^CPI` are *aggregate household consumption weights*, so they
    // are the consumption column of the SAM, not a uniform 1/18. Same for the
    // government, investment and trade weights. Overriding these from a config
    // file would desynchronise them from the initial state, so they are always
    // derived here. (Government *demand* is now an AR(1) on the realised series,
    // A.95, so no scalar consumption share is carried.)
    environment.params.cpi_weights = normalise(&sam.consumption);
    environment.params.government_consumption_weights = normalise(&sam.government);
    environment.params.household_investment_weights = normalise(&sam.investment);
    environment.params.row_export_weights = normalise(&sam.exports);
    environment.params.row_import_weights = normalise(&sam.imports);

    // ---- 4. Firms ------------------------------------------------------
    let account_template = GovernmentAccount::default();
    let production_tax = account_template.production_tax_by_sector[0];
    // A.50: `w_f(0)` is set from labour *compensation* (ESA D.1 = wages plus
    // employers' social contributions). The employer contribution tau^SIF is
    // paid on top of the wage bill (A.89, B6), so the wage bill itself is
    // LABOUR_SHARE of output net of it, keeping total labour cost at
    // LABOUR_SHARE and the SAM closed.
    let tau_sif = account_template.social_insurance_firm_rate;
    let wage_bill_share = LABOUR_SHARE / (1.0 + tau_sif);
    let mut firms = Vec::with_capacity(firm_count as usize);
    let mut firm_stocks = Vec::with_capacity(firm_count as usize);
    let mut firm_stock_baselines = Vec::with_capacity(firm_count as usize);
    let mut firm_targets = Vec::with_capacity(firm_count as usize);
    let mut firm_realised = Vec::with_capacity(firm_count as usize);
    for i in 0..firm_count as usize {
        let sector = firm_sector[i];
        let output = firm_output[i];
        let headcount = employees[i];
        let io_row: f64 = environment.params.io_matrix[sector].iter().sum();
        let capital_row: f64 = environment.params.capital_compensation_matrix[sector]
            .iter()
            .sum();
        // A.77 at P = 1, which is the accounting quantity A.58 needs.
        let unit_cost = LABOUR_SHARE + io_row + capital_row + production_tax;
        // A.52: initial prices are 1 for every firm. Footnote 26 (P^PPI read as
        // a price index) depends on it. A.140 seller ranking is tested directly
        // on the weight function instead of on the t=0 population.
        let price = 1.0;
        let inventory = CALIBRATION_PHI_ST_Y * output;
        let work_effort = productivity[sector];

        let firm = Firm {
            id: i as u32,
            sector: sector as u8,
            country: 0,
            bank_id: (i as u32) % scale.banks.max(1),
            employees: headcount,
            // A.65: H_f = h_f * sum_i H_i in output units, with H_i = 1 (A.128).
            labour: output,
            target_labour: output,
            work_effort,
            initial_work_effort: work_effort,
            // A.50 makes the *total* wage bill proportional to headcount; this
            // field is the per-worker rate, net of the employer contribution.
            wage: wage_bill_share * output / headcount as f64,
            // `w_bar_f(0) = w_f(0)`: phi^WE(0) is 1 by construction, so the
            // base wage and the paid wage coincide at initialisation.
            base_wage: wage_bill_share * output / headcount as f64,
            // A.50: the *total* opening wage bill, `w_f(0) = Σ_{i∈I_f} w_i(0)`.
            // Read by `firm_wage_bill` before the first labour market has run.
            wage_bill: wage_bill_share * output,
            wage_growth_factor: 1.0,
            // A.71 base: `w_f(0) / Σ_i H_i(0)`, with `H_i(0) = 1` (A.128).
            previous_wage_per_labour: wage_bill_share * output / headcount as f64,
            labour_input_sum: headcount as f64,
            production: output,
            previous_production: output,
            initial_production: output,
            target_production: output,
            demand: output,
            previous_demand: output,
            target_demand: output,
            price,
            previous_price: price,
            inventory,
            previous_inventory: inventory,
            opening_inventory: inventory,
            inventory_two_periods_ago: inventory,
            initial_inventory: inventory,
            unit_cost,
            ..Firm::default()
        };
        // A.55/A.56: enough of every input for 1/omega quarters of production.
        let mut stocks = FirmStocks {
            id: firm.id,
            ..FirmStocks::default()
        };
        let mut baseline = FirmStockBaseline {
            id: firm.id,
            ..FirmStockBaseline::default()
        };
        for s in 0..SECTORS {
            stocks.intermediate_stock[s] =
                environment.params.io_matrix[sector][s] * output / OMEGA_INTERMEDIATE;
            baseline.initial_intermediate_stock[s] = stocks.intermediate_stock[s];
            stocks.capital_stock[s] =
                environment.params.net_fixed_assets_matrix[sector][s] * output / OMEGA_CAPITAL;
            baseline.initial_capital_stock[s] = stocks.capital_stock[s];
        }
        firm_targets.push(FirmTargets {
            id: firm.id,
            ..FirmTargets::default()
        });
        firm_realised.push(FirmRealised {
            id: firm.id,
            ..FirmRealised::default()
        });
        firms.push(firm);
        firm_stocks.push(stocks);
        firm_stock_baselines.push(baseline);
    }

    // Debt apportioned by capital share and deposits by operating-surplus
    // share, exactly as Poledna C.1 does with national-accounts aggregates.
    let capital_value: Vec<f64> = firm_stocks
        .iter()
        .map(|stocks| stocks.capital_stock.iter().sum::<f64>())
        .collect();
    let total_capital: f64 = capital_value.iter().sum();
    let total_firm_debt = FIRM_DEBT_TO_QUARTERLY_OUTPUT * total_output;
    let operating_margin = (1.0
        - LABOUR_SHARE
        - firms
            .iter()
            .map(|f| {
                let s = f.sector as usize;
                environment.params.io_matrix[s].iter().sum::<f64>()
                    + environment.params.capital_compensation_matrix[s]
                        .iter()
                        .sum::<f64>()
            })
            .sum::<f64>()
            / firms.len() as f64
        - production_tax)
        .max(0.01);
    let surplus: Vec<f64> = firms
        .iter()
        .map(|firm| (operating_margin * firm.production).max(0.0))
        .collect();
    let total_surplus: f64 = surplus.iter().sum();
    // One quarter of operating surplus held as working capital.
    let total_firm_deposits = total_surplus;
    for (i, (firm, stocks)) in firms.iter_mut().zip(firm_stocks.iter()).enumerate() {
        let capital_share = if total_capital > 1e-12 {
            capital_value[i] / total_capital
        } else {
            1.0 / firm_count as f64
        };
        let surplus_share = if total_surplus > 1e-12 {
            surplus[i] / total_surplus
        } else {
            1.0 / firm_count as f64
        };
        let debt = total_firm_debt * capital_share;
        // A.5.2 draws initial firm debt from Compustat `dlttq`, which is
        // *long-term* debt; A.3.2's short-term loans mature in one quarter and
        // are the working capital A.81 raises within the quarter. Opening the
        // population with 35% of the stock in one-quarter paper forced the
        // whole of it to be repaid at t1, which no firm could fund.
        firm.short_debt = 0.0;
        firm.long_debt = debt;
        firm.deposits = total_firm_deposits * surplus_share;
        firm.opening_deposits = firm.deposits;
        // A.58: profits are output less A.57 costs, not a chosen fraction.
        firm.profits = firm.price * firm.production
            - (firm.unit_cost * firm.production
                + 0.005 * firm.short_debt
                + 0.0075 * firm.long_debt);
        firm.predicted_profits = firm.profits;
        // A.93 at P = 1.
        firm.equity = firm.deposits
            + firm.price * firm.inventory
            + stocks
                .intermediate_stock
                .iter()
                .chain(stocks.capital_stock.iter())
                .sum::<f64>()
            - (firm.short_debt + firm.long_debt);
    }

    // ---- 5. Individuals and households --------------------------------
    let employed_total: u32 = employees.iter().sum();
    let unemployed_total = ((employed_total as f64 * scale.unemployment_rate
        / (1.0 - scale.unemployment_rate))
        .round() as u32)
        .max(1);
    // A.8's `I^N`. The active population is employed + unemployed, so the
    // inactive count follows from the inactive *share of the total*.
    let active_total = employed_total + unemployed_total;
    let inactive_rate = scale.inactive_rate.clamp(0.0, 0.95);
    let inactive_total =
        (active_total as f64 * inactive_rate / (1.0 - inactive_rate)).round() as u32;
    let population = active_total + inactive_total;

    let total_wage_bill: f64 = firms
        .iter()
        .map(|firm| firm.wage * firm.employees as f64)
        .sum();
    let average_wage = total_wage_bill / employed_total.max(1) as f64;
    // Poledna B.2 derives the gross replacement rate from the statutory net
    // rate; it is computed, not chosen.
    let benefit = BENEFIT_NET_REPLACEMENT_RATE
        * (1.0 - account_template.income_tax_rate)
        * (1.0 - account_template.social_insurance_worker_rate)
        * average_wage;

    let net_of_tax = 1.0
        - account_template.social_insurance_worker_rate
        - account_template.income_tax_rate * (1.0 - account_template.social_insurance_worker_rate);

    // ===== SD.1 Household sizes ========================================
    //
    // Discrete 1-5-member distribution with HFCS-like Austrian shares (1p ~37%,
    // 2p ~30%, 3p ~15%, 4p ~12%, 5p+ ~6%). Draw households until the members
    // cover the population exactly; the last household absorbs the remainder.
    const SIZE_SHARES: [f64; 5] = [0.37, 0.30, 0.15, 0.12, 0.06];
    let mut household_size: Vec<u32> = Vec::new();
    let mut assigned = 0u32;
    while assigned < population {
        let mut size = rng.categorical(&SIZE_SHARES) as u32 + 1;
        if assigned + size > population {
            size = population - assigned;
        }
        household_size.push(size);
        assigned += size;
    }
    let household_count = household_size.len().max(1) as u32;

    // ===== SD.2 Labour status by household =============================
    //
    // A shuffled pool of exactly `employed_total` E, `unemployed_total` U and
    // `inactive_total` N slots is walked household by household, so the
    // aggregate rates are hit exactly while household composition (single
    // earner, dual earner, pensioner-only, ...) varies.
    let mut status_pool: Vec<u8> = Vec::with_capacity(population as usize);
    status_pool.extend(std::iter::repeat_n(
        LABOUR_EMPLOYED,
        employed_total as usize,
    ));
    status_pool.extend(std::iter::repeat_n(
        LABOUR_UNEMPLOYED,
        unemployed_total as usize,
    ));
    status_pool.extend(std::iter::repeat_n(
        LABOUR_INACTIVE,
        inactive_total as usize,
    ));
    rng.shuffle(&mut status_pool);
    // A shuffled pool of firm ids (each firm repeated `firm.employees` times)
    // assigns every employed slot to a firm, hitting each firm's headcount.
    let mut firm_pool: Vec<u32> = Vec::with_capacity(employed_total as usize);
    for firm in &firms {
        firm_pool.extend(std::iter::repeat_n(firm.id, firm.employees as usize));
    }
    rng.shuffle(&mut firm_pool);
    let firm_sector_of = |id: u32| -> u8 { firms[id as usize].sector };
    let firm_wage_of = |id: u32| -> f64 { firms[id as usize].wage };

    let mut individuals = Vec::with_capacity(population as usize);
    let mut household_members = vec![0u32; household_count as usize];
    let mut household_employed = vec![0u32; household_count as usize];
    let mut household_inactive = vec![0u32; household_count as usize];
    let mut next_id = 0u32;
    let mut firm_cursor = 0usize;
    for (hid, &size) in household_size.iter().enumerate() {
        for _ in 0..size {
            let status = status_pool[next_id as usize];
            household_members[hid] += 1;
            let (employer, sector, raw_wage) = match status {
                LABOUR_EMPLOYED => {
                    household_employed[hid] += 1;
                    let firm_id = firm_pool[firm_cursor];
                    firm_cursor += 1;
                    // SD.3: lognormal earnings dispersion around the firm's
                    // per-worker wage; rescaled within each firm below so the
                    // A.50 total is preserved exactly.
                    let mult = rng.lognormal_multiplier(0.4);
                    (
                        firm_id,
                        firm_sector_of(firm_id),
                        firm_wage_of(firm_id) * mult,
                    )
                }
                LABOUR_INACTIVE => {
                    household_inactive[hid] += 1;
                    (NOT_LINKED, 0u8, 0.0)
                }
                _ => (NOT_LINKED, 0u8, 0.0),
            };
            let bench = if status == LABOUR_INACTIVE {
                0.0
            } else {
                benefit
            };
            individuals.push(individual(
                next_id, hid as u32, employer, sector, status, raw_wage, bench,
            ));
            next_id += 1;
        }
    }

    // SD.3: rescale each firm's employees so `Sum_{i in I_f} w_i = w_f(0)`.
    let mut firm_raw_wage_sum = vec![0.0f64; firms.len()];
    for ind in &individuals {
        if ind.labour_status == LABOUR_EMPLOYED {
            firm_raw_wage_sum[ind.employer_firm_id as usize] += ind.wage;
        }
    }
    for ind in &mut individuals {
        if ind.labour_status == LABOUR_EMPLOYED {
            let f = ind.employer_firm_id as usize;
            let target = firms[f].wage_bill;
            if firm_raw_wage_sum[f] > 1e-9 {
                ind.wage *= target / firm_raw_wage_sum[f];
            }
            ind.reservation_wage = ind.wage.max(benefit);
            ind.predicted_income = ind.wage;
            ind.income = ind.wage;
        }
    }

    // Net labour income per household (A.132/A.133 at P^CPI = 1).
    let mut household_labour_income = vec![0.0; household_count as usize];
    for ind in &individuals {
        let slot = &mut household_labour_income[ind.household_id as usize];
        *slot += match ind.labour_status {
            LABOUR_EMPLOYED => ind.wage * net_of_tax,
            LABOUR_UNEMPLOYED => benefit,
            _ => 0.0,
        };
    }

    // ===== SD.7 Other social benefits by composition ===================
    //
    // `sb^O` is **solved** against the A.99 budget identity, not chosen.
    //
    // It used to be 0.415 of the wage bill (ESA D.62 for Austria, less the
    // |I^U| w^U term). That is a defensible number on its own, but the revenue
    // side is Austria's statutory rates (Poledna Table 1) applied to *synthetic*
    // bases, and the two were never reconciled: revenue landed at ~48% of GDP
    // against spending of ~27%, so the government ran a permanent surplus of
    // ~6% of GDP and A.100 drove debt to -6.3x GDP over 40 quarters.
    //
    // The generator already solves `phi^SR` and `phi^IR` (A.101/A.102) so that
    // household demand reproduces the input-output final-demand columns rather
    // than being picked. The same method applies here: hold government
    // consumption at the SAM's share and solve the benefit level so the opening
    // fiscal balance matches Austria's actual average. Austrian general
    // government net lending averaged about -2.4% of GDP over 2000-Q1..2013-Q1,
    // the paper's own estimation window; -2.5% is used.
    //
    // A.99: Pi^CG = P^CPI(sb^O + |I^U| w^U) + C^CG + r L^CG(t-1) - Y^G, and at
    // t = 0 every price is 1 (A.52), so
    //     sb^O = Y^G(0) + target_deficit - C^CG(0) - r(0) L^CG(0) - |I^U| w^U.
    const TARGET_DEFICIT_TO_GDP: f64 = 0.025;
    let sam_consumption_total: f64 = sam.consumption.iter().sum();
    let sam_investment_total: f64 = sam.investment.iter().sum();
    let sam_government_total: f64 = sam.government.iter().sum();
    let sam_export_total: f64 = sam.exports.iter().sum();
    let sam_intermediate_total: f64 = sam.intermediate_demand.iter().sum();
    // A.98 at t = 0. Rental income tax is left out: properties are generated
    // after this point, and at the synthetic yield it is ~2% of revenue.
    let labour_tax_base = account_template.social_insurance_firm_rate
        + account_template.social_insurance_worker_rate
        + account_template.income_tax_rate * (1.0 - account_template.social_insurance_worker_rate);
    let firm_positive_profits: f64 = firms.iter().map(|firm| firm.profits.max(0.0)).sum();
    let opening_revenue = labour_tax_base * total_wage_bill
        + account_template.vat_rate * sam_consumption_total
        + account_template.capital_tax_rate * sam_investment_total
        + production_tax * total_output
        + account_template.corporate_tax_rate * firm_positive_profits
        + account_template.export_tax_rate * sam_export_total;
    // A.15's output leg at t = 0: value added plus taxes on products.
    let opening_gdp = (total_output - sam_intermediate_total)
        + production_tax * total_output
        + account_template.vat_rate * sam_consumption_total
        + account_template.capital_tax_rate * sam_investment_total
        + account_template.export_tax_rate * sam_export_total;
    let opening_debt = 0.8 * total_output;
    let opening_policy_rate = CentralBank::default().policy_rate;
    let unemployment_benefit_total = unemployed_total as f64 * benefit;
    let social_benefits_total = (opening_revenue + TARGET_DEFICIT_TO_GDP * opening_gdp
        - sam_government_total
        - opening_policy_rate * opening_debt
        - unemployment_benefit_total)
        .max(0.0);
    let mut sb_raw = vec![0.0f64; household_count as usize];
    for h in 0..household_count as usize {
        sb_raw[h] = 1.0 + 2.0 * household_inactive[h] as f64 + 0.3 * household_members[h] as f64;
    }
    let sb_raw_total: f64 = sb_raw.iter().sum();
    let household_sb_other: Vec<f64> = sb_raw
        .iter()
        .map(|r| {
            if sb_raw_total > 1e-9 {
                social_benefits_total * r / sb_raw_total
            } else {
                0.0
            }
        })
        .collect();

    // ===== SD.6 Property values (lognormal around HOUSE_PRICE_TO_INCOME) ==
    //
    // Per-household house-price-to-income multiple, rescaled so the aggregate
    // property value equals the homogeneous `4.5 x annual income` total.
    let household_gross: Vec<f64> = (0..household_count as usize)
        .map(|h| household_labour_income[h] + household_sb_other[h])
        .collect();
    let hpi_target_total: f64 = household_gross
        .iter()
        .map(|g| HOUSE_PRICE_TO_INCOME * (4.0 * g).max(1.0))
        .sum();
    let hpi_raw: Vec<f64> = (0..household_count as usize)
        .map(|h| {
            HOUSE_PRICE_TO_INCOME
                * rng.lognormal_multiplier(0.5)
                * (4.0 * household_gross[h]).max(1.0)
        })
        .collect();
    let hpi_raw_total: f64 = hpi_raw.iter().sum();
    let property_value: Vec<f64> = hpi_raw
        .iter()
        .map(|v| {
            if hpi_raw_total > 1e-9 {
                v * hpi_target_total / hpi_raw_total
            } else {
                *v
            }
        })
        .collect();

    // ===== SD.5 Tenure by wealth / income =============================
    //
    // Ownership probability rises with a household's income+wealth score;
    // exactly `OWNER_OCCUPIER_SHARE` of households own, chosen by ranking, so
    // the aggregate is held while tenure correlates with means.
    let owner_count =
        ((household_count as f64 * OWNER_OCCUPIER_SHARE).round() as u32).clamp(1, household_count);
    let mut tenure_rank: Vec<(f64, usize)> = (0..household_count as usize)
        .map(|h| {
            let score = (household_gross[h] + 0.05 * property_value[h])
                .max(1.0)
                .ln()
                + rng.normal(0.0, 0.3);
            (score, h)
        })
        .collect();
    tenure_rank.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut is_owner = vec![false; household_count as usize];
    for &(_, h) in tenure_rank.iter().take(owner_count as usize) {
        is_owner[h] = true;
    }

    // ===== SD.4 Balance-sheet ratios (lognormal, rescaled) =============
    let deposit_qtr_raw: Vec<f64> = (0..household_count as usize)
        .map(|_| HOUSEHOLD_DEPOSIT_QUARTERS * rng.lognormal_multiplier(0.5))
        .collect();
    let ofa_ratio_raw: Vec<f64> = (0..household_count as usize)
        .map(|_| OTHER_FINANCIAL_TO_DEPOSITS * rng.lognormal_multiplier(0.5))
        .collect();
    let mortgage_ltv_raw: Vec<f64> = (0..household_count as usize)
        .map(|_| MORTGAGE_TO_VALUE * rng.lognormal_multiplier(0.4))
        .collect();
    let consumption_dti_raw: Vec<f64> = (0..household_count as usize)
        .map(|_| CONSUMPTION_DEBT_TO_INCOME * rng.lognormal_multiplier(0.5))
        .collect();

    // ===== Properties =================================================
    //
    // One property per household. Owner-occupied for owners; a slice of the
    // rest is rented from an owner, and two are left on the market so the
    // preclear listing logic has stock at t=0.
    let owner_ids: Vec<u32> = (0..household_count)
        .filter(|&h| is_owner[h as usize])
        .collect();
    let mut properties = Vec::with_capacity(household_count as usize);
    let mut household_property_value = vec![0.0f64; household_count as usize];
    for id in 0..household_count {
        let idx = id as usize;
        let value = property_value[idx];
        let rent = value * GROSS_RENTAL_YIELD / 4.0;
        let landlord = owner_ids[idx % owner_ids.len().max(1)];
        let (market_status, owner, occupant) = if is_owner[idx] {
            (PROPERTY_OWNER_OCCUPIED, id, id)
        } else if id < household_count.saturating_sub(2) {
            (PROPERTY_RENTAL, landlord, id)
        } else if id < household_count.saturating_sub(1) {
            (PROPERTY_FOR_SALE, landlord, NOT_LINKED)
        } else {
            (PROPERTY_FOR_RENT, landlord, NOT_LINKED)
        };
        household_property_value[owner as usize] += value;
        properties.push(Property {
            id,
            country: 0,
            owner_household_id: owner,
            occupant_household_id: occupant,
            value,
            initial_value: value,
            price: value,
            previous_price: value,
            rent,
            previous_rent: rent,
            initial_rent: rent,
            market_status,
            mortgage_bank_id: NOT_LINKED,
            ..Property::default()
        });
    }

    // Rent flowing between households.
    let mut household_rent_income = vec![0.0; household_count as usize];
    for property in &properties {
        if property.market_status == PROPERTY_RENTAL
            && property.occupant_household_id != NOT_LINKED
            && property.owner_household_id != property.occupant_household_id
        {
            household_rent_income[property.owner_household_id as usize] += property.rent;
        }
    }

    // ===== Households, with the balance-sheet draws rescaled to hold ====
    // ===== the same aggregates as the homogeneous population. ==========
    let mut households = Vec::with_capacity(household_count as usize);
    for id in 0..household_count {
        let idx = id as usize;
        let gross =
            household_labour_income[idx] + household_sb_other[idx] + household_rent_income[idx];
        households.push(Household {
            id,
            country: 0,
            bank_id: id % scale.banks.max(1),
            residence_property_id: id,
            income: gross,
            previous_income: gross,
            predicted_income: gross,
            deposits: deposit_qtr_raw[idx] * gross,
            other_financial_assets: deposit_qtr_raw[idx] * gross * ofa_ratio_raw[idx],
            property_wealth: household_property_value[idx],
            other_real_assets: 0.5 * gross,
            consumption_debt: consumption_dti_raw[idx] * gross,
            mortgage_debt: mortgage_ltv_raw[idx] * household_property_value[idx],
            social_benefits_other: household_sb_other[idx],
            owns_residence: is_owner[idx],
            ..Household::default()
        });
    }
    // Rescale each balance-sheet aggregate to the homogeneous total, so the
    // A.23 reserve solve and the SAM are untouched by the dispersion.
    let rescale_to =
        |field: fn(&mut Household) -> &mut f64, target: f64, households: &mut [Household]| {
            let current: f64 = households.iter_mut().map(|h| *field(h)).sum();
            if current.abs() > 1e-9 {
                let k = target / current;
                for h in households.iter_mut() {
                    *field(h) *= k;
                }
            }
        };
    let deposit_target: f64 = households
        .iter()
        .map(|h| HOUSEHOLD_DEPOSIT_QUARTERS * h.income)
        .sum();
    let ofa_target = OTHER_FINANCIAL_TO_DEPOSITS * deposit_target;
    let consumption_target: f64 = households
        .iter()
        .map(|h| CONSUMPTION_DEBT_TO_INCOME * h.income)
        .sum();
    let mortgage_target: f64 = households
        .iter()
        .map(|h| MORTGAGE_TO_VALUE * h.property_wealth)
        .sum();
    rescale_to(|h| &mut h.deposits, deposit_target, &mut households);
    rescale_to(
        |h| &mut h.other_financial_assets,
        ofa_target,
        &mut households,
    );
    rescale_to(
        |h| &mut h.consumption_debt,
        consumption_target,
        &mut households,
    );
    rescale_to(|h| &mut h.mortgage_debt, mortgage_target, &mut households);

    // A.104 income including the financial-asset term, which the propensity
    // solve below has to see.
    let total_household_income: f64 = households
        .iter()
        .map(|h| {
            h.income + environment.params.financial_asset_income_phi * h.other_financial_assets
        })
        .sum();

    // ---- 6. Solve the propensities (A.101 / A.102) --------------------
    //
    // Summing A.101 over households and sectors, with `sum_s c_s^CPI = 1`:
    //     C(0) = (1 / (1 + tau^VAT)) * (1 - phi^SR) * sum_h Y_h(0)
    // so phi^SR is *solved* to reproduce the IO consumption column. Same for
    // phi^IR against the capital column (A.102). This is what closes the 31%
    // demand hole; it is a solve, not a fit.
    let target_consumption: f64 = sam.consumption.iter().sum();
    let target_investment: f64 = sam.investment.iter().sum();
    let saving_rate = if total_household_income > 1e-9 {
        1.0 - target_consumption * (1.0 + account_template.vat_rate) / total_household_income
    } else {
        0.1
    };
    let investment_rate = if total_household_income > 1e-9 {
        target_investment * (1.0 + account_template.capital_tax_rate) / total_household_income
    } else {
        0.02
    };
    let saving_rate = saving_rate.clamp(0.0, 0.95);
    let investment_rate = investment_rate.clamp(0.0, 0.95);

    // A.105: `phi^SR_h(0)` is heterogeneous. `beta[1..4]` are stated priors;
    // `beta[0]` is solved so the income-weighted mean of the (unclamped)
    // per-household rate equals the aggregate `saving_rate` the SAM implies --
    // the same closure the scalar solve above performs, now distributed.
    let mut beta = environment.params.saving_rate_beta;
    let household_wealth = |h: &Household| -> f64 {
        h.deposits + h.other_financial_assets + h.property_wealth + h.other_real_assets
            - h.consumption_debt
            - h.mortgage_debt
    };
    let (weighted_terms, total_income): (f64, f64) =
        households.iter().fold((0.0, 0.0), |(terms, income), h| {
            let y = h.income.max(1.0);
            let l = h.consumption_debt + h.mortgage_debt;
            let term = beta[1] * y.ln() + beta[2] * (household_wealth(h) / y) + beta[3] * (l / y);
            (terms + term * y, income + y)
        });
    beta[0] = if total_income > 1e-9 {
        saving_rate - weighted_terms / total_income
    } else {
        saving_rate
    };
    environment.params.saving_rate_beta = beta;

    let mut household_histories = Vec::with_capacity(households.len());
    for household in &mut households {
        household.saving_rate = super::equations::household_saving_rate_a105(
            beta,
            household.income,
            household_wealth(household),
            household.consumption_debt + household.mortgage_debt,
        );
        household.investment_rate = investment_rate;
        // A.105's smoothing term must not exceed the level the solve just set,
        // or every household opens above its own consumption function.
        let opening = (1.0 - household.saving_rate) * household.predicted_income
            / (1.0 + account_template.vat_rate);
        household_histories.push(HouseholdHistory {
            id: household.id,
            consumption_history: [opening; 12],
            // A.28/A.30 read the last two quarters of income; both are seeded
            // at the opening figure so the first tick has a window.
            income_history: [household.income, household.income],
        });
    }

    // ---- 7. Government, banks, rest of world --------------------------
    let mut government_entities = Vec::with_capacity(government_entity_count as usize);
    for entity in 0..government_entity_count {
        let sector = entity as usize % SECTORS;
        let per_entity = if entities_per_sector[sector] > 0 {
            sam.government[sector] / entities_per_sector[sector] as f64
        } else {
            0.0
        };
        government_entities.push(GovernmentEntity {
            id: entity,
            country: 0,
            sector: sector as u8,
            target_consumption: per_entity,
            // Initial prices are 1 (A.52), so the real plan equals the nominal
            // budget at t=0.
            target_consumption_real: per_entity,
            realised_consumption: 0.0,
            realised_consumption_real: 0.0,
        });
    }

    let government_accounts = vec![GovernmentAccount {
        id: 0,
        country: 0,
        unemployment_benefit: benefit,
        other_benefits: social_benefits_total,
        debt: 0.8 * total_output,
        ..GovernmentAccount::default()
    }];

    let mut environment_loans = Vec::new();
    for firm in &firms {
        if firm.short_debt > 0.0 {
            environment_loans.push((
                firm.bank_id,
                BUYER_FIRM,
                firm.id,
                firm.sector,
                LOAN_FIRM_SHORT,
                firm.short_debt,
                0.005,
                environment.params.firm_short_maturity_quarters,
                NOT_LINKED,
            ));
        }
        if firm.long_debt > 0.0 {
            environment_loans.push((
                firm.bank_id,
                BUYER_FIRM,
                firm.id,
                firm.sector,
                LOAN_FIRM_LONG,
                firm.long_debt,
                0.0075,
                environment.params.firm_long_maturity_quarters,
                NOT_LINKED,
            ));
        }
    }
    for household in &households {
        if household.consumption_debt > 0.0 {
            environment_loans.push((
                household.bank_id,
                BUYER_HOUSEHOLD,
                household.id,
                0,
                LOAN_HOUSEHOLD_CONSUMPTION,
                household.consumption_debt,
                0.01,
                environment.params.consumption_loan_maturity_quarters,
                NOT_LINKED,
            ));
        }
        if household.mortgage_debt > 0.0 {
            environment_loans.push((
                household.bank_id,
                BUYER_HOUSEHOLD,
                household.id,
                0,
                LOAN_MORTGAGE,
                household.mortgage_debt,
                0.00875,
                environment.params.mortgage_maturity_quarters,
                // The opening mortgage is secured on the household's own
                // residence where it owns one, so a sale discharges it.
                if household.owns_residence {
                    household.residence_property_id
                } else {
                    NOT_LINKED
                },
            ));
        }
    }
    for loan in &environment_loans {
        environment.loan_book.add(
            loan.0, loan.1, loan.2, loan.3, loan.4, loan.8, loan.5, loan.6, loan.7, 0,
        );
    }

    // Banks: deposits are the *actual* sum of what agents hold with them
    // (A.42/A.43), not a hand-set number. The old fixture carried 1120 against
    // 6850 of real agent deposits, so quarter 1 saw a 6x jump in the deposit
    // base and the interest bill that goes with it.
    let bank_count = scale.banks.max(1);
    let mut banks: Vec<Bank> = (0..bank_count)
        .map(|id| Bank {
            id,
            country: 0,
            ..Bank::default()
        })
        .collect();
    // A.23 gives `R_b(0) = sum D_f + sum D_h + E_b - sum V_l`, so reserves are
    // non-negative only if deposits plus equity cover the loan book. The first
    // version of this generator sized household deposits from income alone and
    // opened every bank at reserves of -1118 against loans of 1958: banks then
    // paid `|reserves| * r` every quarter, equity went negative by quarter 4,
    // and A.32's envelope `E_b/rho^CAR - loans` closed the credit market for
    // the rest of the run. The collapse was in the initial state, not in any
    // equation.
    //
    // Poledna's Austria has firm plus household deposits of 275,074 against
    // loans of 244,953 -- deposits exceed loans. Household deposits are
    // therefore topped up to whatever the identity requires, which is a solve
    // against A.23, not a chosen number.
    let total_loans: f64 = environment_loans.iter().map(|loan| loan.5).sum();
    let total_firm_deposits_actual: f64 = firms.iter().map(|firm| firm.deposits).sum();
    let bank_equity_total = BANK_EQUITY_TO_LOANS * total_loans;
    let required_household_deposits =
        (total_loans * (1.0 + RESERVE_HEADROOM) - bank_equity_total - total_firm_deposits_actual)
            .max(0.0);
    let current_household_deposits: f64 = households.iter().map(|h| h.deposits).sum();
    if required_household_deposits > current_household_deposits && current_household_deposits > 1e-9
    {
        let uplift = required_household_deposits / current_household_deposits;
        for household in &mut households {
            household.deposits *= uplift;
            household.other_financial_assets *= uplift;
        }
    }

    for bank in &mut banks {
        let firm_deposits: f64 = firms
            .iter()
            .filter(|f| f.bank_id == bank.id)
            .map(|f| f.deposits)
            .sum();
        let household_deposits: f64 = households
            .iter()
            .filter(|h| h.bank_id == bank.id)
            .map(|h| h.deposits)
            .sum();
        for firm in firms.iter().filter(|f| f.bank_id == bank.id) {
            bank.firm_loan_volume_by_sector[firm.sector as usize] +=
                firm.short_debt + firm.long_debt;
        }
        for household in households.iter().filter(|h| h.bank_id == bank.id) {
            bank.consumption_loan_volume += household.consumption_debt;
            bank.mortgage_volume += household.mortgage_debt;
        }
        // A.33-A.35: the initial volumes the credit envelope is allocated from.
        bank.initial_firm_loan_volume_by_sector = bank.firm_loan_volume_by_sector;
        bank.initial_consumption_loan_volume = bank.consumption_loan_volume;
        bank.initial_mortgage_volume = bank.mortgage_volume;
        let loans: f64 = bank.firm_loan_volume_by_sector.iter().sum::<f64>()
            + bank.consumption_loan_volume
            + bank.mortgage_volume;
        bank.deposits = firm_deposits + household_deposits;
        bank.equity = BANK_EQUITY_TO_LOANS * loans;
        // A.23: R_b(0) = deposits + equity - loans granted.
        bank.reserves = bank.deposits + bank.equity - loans;
        // A.42.
        bank.liabilities = bank.equity + bank.deposits - (-bank.reserves).max(0.0);
        bank.credit_supply_max = f64::INFINITY;
    }

    // Poledna C.5: central bank equity is the residual that closes the system.
    let total_reserves: f64 = banks.iter().map(|b| b.reserves).sum();
    let central_banks = vec![CentralBank {
        equity: government_accounts[0].debt - total_reserves,
        ..CentralBank::default()
    }];

    let export_total: f64 = sam.exports.iter().sum();
    let import_total: f64 = sam.imports.iter().sum();
    let mut row = RestOfWorld {
        id: 0,
        country: 0,
        target_exports: export_total,
        exports: export_total,
        target_imports: import_total,
        imports: import_total,
        initial_exports: export_total,
        initial_imports: import_total,
        export_weights: environment.params.row_export_weights,
        import_weights: environment.params.row_import_weights,
        ..RestOfWorld::default()
    };
    for s in 0..SECTORS {
        row.import_nominal_by_sector[s] = row.imports * row.import_weights[s];
        row.import_real_by_sector[s] =
            row.import_nominal_by_sector[s] / row.sector_prices[s].max(1e-9);
        row.import_supply_real_by_sector[s] = row.import_real_by_sector[s];
    }
    let rest_of_world = vec![row];

    // ---- 8. History with variation -------------------------------------
    //
    // Flat histories make every AR(1) predict zero change forever. That is why
    // `hpi` sat at exactly 1.000000: property value is marked to market by
    // *predicted* HPI inflation, so a zero forecast is self-fulfilling.
    let mut production_history = Vec::with_capacity(history_quarters);
    let mut sector_history = Vec::with_capacity(history_quarters);
    let mut price_history = Vec::with_capacity(history_quarters);
    // A.95's AR(1) is fitted on realised government consumption exactly as
    // A.2's is fitted on production. Leaving this series empty does not make
    // government consumption endogenous -- it pins it at zero forever, because
    // the forecast feeds the target, the target feeds the realised flow, and
    // the realised flow feeds this history. Government demand is ~20% of final
    // demand in the SAM, so the whole component was silently absent.
    let government_total: f64 = sam.government.iter().sum();
    let mut government_history = Vec::with_capacity(history_quarters);
    for q in 0..history_quarters {
        let back = (history_quarters - 1 - q) as f64;
        let wobble = HISTORY_WOBBLE * ((q % 3) as f64 - 1.0);
        let level = (1.0 - HISTORY_TREND * back + wobble).max(0.5);
        production_history.push(total_output * level);
        let mut row = [0.0; SECTORS];
        for s in 0..SECTORS {
            row[s] = sector_output[s] * level;
        }
        sector_history.push(row);
        price_history.push(level);
        government_history.push(government_total * level);
    }
    environment.history.production = production_history;
    environment.history.sector_production = sector_history;
    environment.history.ppi = price_history.clone();
    environment.history.cpi = price_history.clone();
    environment.history.hpi = price_history.clone();
    environment.history.rpi = price_history;
    environment.history.government_consumption = government_history;
    // A.95's AR(1) anchors on the *current* level as well as the history, so
    // the aggregate has to start on the series too. Left at zero the fit sees
    // `max(1e-9)` and forecasts zero regardless of the history.
    environment.aggregates.government_consumption = government_total;
    environment.previous_aggregates.government_consumption = government_total;
    // A.95's AR(1) is fitted on the *real* series; at P = 1 (A.52) the initial
    // real and nominal levels coincide.
    environment.aggregates.government_consumption_real = government_total;
    environment.previous_aggregates.government_consumption_real = government_total;
    environment.aggregates.government_target_real = government_total;
    environment.previous_aggregates.government_target_real = government_total;

    InitialData {
        environment,
        sam,
        firms,
        firm_stocks,
        firm_stock_baselines,
        firm_targets,
        firm_realised,
        individual_wage_histories: individuals
            .iter()
            .map(|individual| IndividualWageHistory {
                id: individual.id,
                // A.131's reservation wage averages the window, so it opens at
                // the individual's own wage rather than at zero.
                wage_history: [individual.wage; 8],
            })
            .collect(),
        household_demands: households
            .iter()
            .map(|household| HouseholdDemand {
                id: household.id,
                ..HouseholdDemand::default()
            })
            .collect(),
        household_histories,
        individuals,
        households,
        banks,
        government_entities,
        government_accounts,
        central_banks,
        properties,
        rest_of_world,
    }
}

/// The synthetic social accounting matrix, in real units at `P = 1` (A.52).
///
/// Every column is derived from sectoral gross output and the technology
/// matrices; nothing here is chosen to make a run behave.
#[derive(Clone, Copy, Debug)]
pub struct SyntheticSam {
    pub sector_output: [f64; SECTORS],
    pub intermediate_demand: [f64; SECTORS],
    pub capital_demand: [f64; SECTORS],
    pub consumption: [f64; SECTORS],
    pub investment: [f64; SECTORS],
    pub government: [f64; SECTORS],
    pub exports: [f64; SECTORS],
    pub imports: [f64; SECTORS],
}

impl SyntheticSam {
    pub fn total_output(&self) -> f64 {
        self.sector_output.iter().sum()
    }

    /// Largest absolute violation of the per-sector goods-market identity
    /// `Y_s = intermediates + capital + C + I + G + X - M`. Zero by
    /// construction; asserted by the stock-flow-consistency test so that a
    /// future change to the technology matrices cannot silently reopen the
    /// demand hole this generator exists to close.
    pub fn max_identity_gap(&self) -> f64 {
        (0..SECTORS)
            .map(|s| {
                (self.sector_output[s]
                    - (self.intermediate_demand[s]
                        + self.capital_demand[s]
                        + self.consumption[s]
                        + self.investment[s]
                        + self.government[s]
                        + self.exports[s]
                        - self.imports[s]))
                    .abs()
            })
            .fold(0.0, f64::max)
    }
}

/// Close the goods-market identity sector by sector.
///
/// The paper closes the demand side *by construction*: A.101 and A.102 choose
/// the household consumption and investment propensities so that the resulting
/// aggregates match the input-output table's final-demand columns, and A.95
/// does the same for government. The previous fixture picked output and demand
/// independently, which opened quarter 1 with demand 533.9 against supply 772.2
/// -- 31% of output with no buyer -- and A.62's first term then drove every
/// target to zero.
fn solve_sam(
    params: &CountryParameters,
    sector_output: [f64; SECTORS],
    government_entities_per_sector: &[u32; SECTORS],
) -> SyntheticSam {
    let mut intermediate_demand = [0.0; SECTORS];
    let mut capital_demand = [0.0; SECTORS];
    // `m_{s's}` is the amount of s' needed per unit of s, so demand *for* good
    // s is the column sum over every producing sector.
    #[allow(clippy::needless_range_loop)]
    for producing in 0..SECTORS {
        for input in 0..SECTORS {
            intermediate_demand[input] +=
                params.io_matrix[producing][input] * sector_output[producing];
            capital_demand[input] +=
                params.capital_compensation_matrix[producing][input] * sector_output[producing];
        }
    }

    let mut exports = [0.0; SECTORS];
    let mut imports = [0.0; SECTORS];
    let mut government = [0.0; SECTORS];
    let mut consumption = [0.0; SECTORS];
    let mut investment = [0.0; SECTORS];

    // Value added is gross output less intermediate consumption. The final
    // demand components are shares of it; net exports take the remainder, which
    // is what makes the identity close exactly rather than approximately.
    let total_output: f64 = sector_output.iter().sum();
    let total_intermediate: f64 = intermediate_demand.iter().sum();
    let total_capital: f64 = capital_demand.iter().sum();
    let value_added = (total_output - total_intermediate).max(1e-9);

    let consumption_total = CONSUMPTION_SHARE_OF_VALUE_ADDED * value_added;
    let government_total = GOVERNMENT_SHARE_OF_VALUE_ADDED * value_added;
    // Firms have already bought `d_{s's} Y_f`; households fund the rest of GFCF.
    let investment_total = (GFCF_SHARE_OF_VALUE_ADDED * value_added - total_capital).max(0.0);
    let export_total = EXPORT_SHARE * total_output;

    // Government entities buy one sector each, and A.6.1 puts their number at
    // 25% of firms — so sectors with no entity get no public demand, and the
    // SAM has to know that or the residual lands on a buyer who does not exist.
    let entity_total: u32 = government_entities_per_sector.iter().sum();
    let output_weight = normalise(&sector_output);
    let mut government_weight = [0.0; SECTORS];
    if entity_total > 0 {
        for s in 0..SECTORS {
            government_weight[s] = government_entities_per_sector[s] as f64 / entity_total as f64;
        }
    }

    // Per sector, imports are whatever closes that sector's own goods-market
    // identity, because intermediate and capital demand are column sums over the
    // technology matrices and are *not* proportional to gross output. Gross
    // exports stay at the calibrated share of output; when a sector's domestic
    // supply still exceeds every use, the surplus is booked as extra exports
    // rather than negative imports, so both trade legs stay non-negative and
    // every sector balances exactly.
    for s in 0..SECTORS {
        consumption[s] = consumption_total * output_weight[s];
        investment[s] = investment_total * output_weight[s];
        government[s] = government_total * government_weight[s];
        exports[s] = export_total * output_weight[s];
        imports[s] = intermediate_demand[s]
            + capital_demand[s]
            + consumption[s]
            + investment[s]
            + government[s]
            + exports[s]
            - sector_output[s];
        if imports[s] < 0.0 {
            exports[s] -= imports[s];
            imports[s] = 0.0;
        }
    }

    SyntheticSam {
        sector_output,
        intermediate_demand,
        capital_demand,
        consumption,
        investment,
        government,
        exports,
        imports,
    }
}

/// Quarters between two `yyyy-Qn` labels, inclusive of the first.
///
/// A.2's expectation prefix runs from `first_real_data_quarter` to the
/// initialisation quarter, so this is what sets the history length rather than
/// a constant chosen by hand.
fn quarters_between(from: &str, to: &str) -> usize {
    fn parse(label: &str) -> Option<(i32, i32)> {
        let (year, quarter) = label.split_once("-Q")?;
        Some((year.trim().parse().ok()?, quarter.trim().parse().ok()?))
    }
    match (parse(from), parse(to)) {
        (Some((y0, q0)), Some((y1, q1))) => {
            let span = (y1 - y0) * 4 + (q1 - q0);
            span.max(8) as usize
        }
        // Fall back to a decade if either label is malformed, rather than to a
        // history so short the AR(1) has nothing to fit.
        _ => 40,
    }
}

fn normalise(values: &[f64; SECTORS]) -> [f64; SECTORS] {
    let total: f64 = values.iter().sum();
    let mut out = [0.0; SECTORS];
    if total > 1e-12 {
        for s in 0..SECTORS {
            out[s] = values[s] / total;
        }
    } else {
        for slot in out.iter_mut() {
            *slot = 1.0 / SECTORS as f64;
        }
    }
    out
}

fn individual(
    id: u32,
    household_id: u32,
    employer: u32,
    sector: u8,
    status: u8,
    wage: f64,
    benefit_floor: f64,
) -> Individual {
    Individual {
        id,
        household_id,
        employer_firm_id: employer,
        labour_status: status,
        // The firm's sector, not its id -- these coincided only while there
        // was one firm per sector with matching ids.
        industry: sector,
        wage,
        // A.131: the reservation wage is the greater of the benefit and the
        // average of past wages. `benefit_floor` carries the former; a
        // hard-coded floor above the going wage would make the unemployed
        // permanently unhireable.
        reservation_wage: wage.max(benefit_floor),
        labour_input: 1.0,
        predicted_income: wage,
        income: wage,
    }
}
