pub const SECTORS: usize = 18;
pub const SIM_SCALE_FACTOR: f64 = 1_000.0;
pub const NOT_LINKED: u32 = u32::MAX;

pub const LABOUR_INACTIVE: u8 = 0;
pub const LABOUR_UNEMPLOYED: u8 = 1;
pub const LABOUR_EMPLOYED: u8 = 2;

pub const PROPERTY_OWNER_OCCUPIED: u8 = 0;
pub const PROPERTY_RENTAL: u8 = 1;
pub const PROPERTY_FOR_SALE: u8 = 2;
pub const PROPERTY_FOR_RENT: u8 = 3;
pub const PROPERTY_TENTATIVE_SALE: u8 = 4;
pub const PROPERTY_TENTATIVE_RENT: u8 = 5;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Firm {
    pub id: u32,
    pub sector: u8,
    pub country: u16,
    pub bank_id: u32,
    pub employees: u32,
    pub labour: f64,
    pub target_labour: f64,
    pub wage: f64,
    /// `w_bar_f`: the wage before the A.66 work-effort factor is applied.
    ///
    /// Only read when `CountryParameters::wage_effort_on_base` selects the
    /// Poledna A.26 form, where work effort scales a base wage instead of
    /// compounding onto the previous one.
    pub base_wage: f64,
    /// `w_i(t) / w_i(t-1)`: the multiplier A.69 actually applied to the wage this
    /// quarter. Broadcast to every employed individual so each worker's own wage
    /// compounds by the same factor (A.69 is per-individual, on `w_i(t-1)`).
    pub wage_growth_factor: f64,
    /// `w_f(t) = Σ_{i∈I_f(t)} w_i(t)`: the firm's **total** wage bill (A.50, A.77,
    /// A.89), summed from the `WagePayment` messages the labour market emits.
    pub wage_bill: f64,
    /// `Σ_{i∈I_f(t−1)} w_{i'}(t−1) / Σ_{i'∈I_f(t−1)} H_{i'}(t−1)`: last quarter's
    /// workforce wage per unit of labour, the base A.71 scales a prospective
    /// hire's offer from. Set at the close of `realised_accounting`.
    pub previous_wage_per_labour: f64,
    /// `Σ_{i∈I_f} H_i`: the summed individual labour inputs of the current
    /// workforce (A.65, A.66, A.71). Maintained by the labour market; distinct
    /// from `employees` once any `H_i ≠ 1`.
    pub labour_input_sum: f64,
    pub reservation_wage_anchor: f64,
    pub production: f64,
    pub previous_production: f64,
    pub initial_production: f64,
    pub target_production: f64,
    pub demand: f64,
    pub previous_demand: f64,
    pub target_demand: f64,
    pub price: f64,
    pub previous_price: f64,
    pub inventory: f64,
    pub previous_inventory: f64,
    /// `S_f(t-1)` snapshotted at the start of `realised_accounting`, before the
    /// quarter's inventory is closed. A.3/A.5 weight on `Y_f(t) + S_f(t-1)`.
    pub opening_inventory: f64,
    pub inventory_two_periods_ago: f64,
    pub initial_inventory: f64,
    pub target_short_loan: f64,
    pub target_long_loan: f64,
    pub granted_short_loan: f64,
    pub granted_long_loan: f64,
    pub deposits: f64,
    /// `D_f(t−1)`: the deposit balance snapshotted at the start of the quarter
    /// (priority 30), before the credit market and loan settlement touch it.
    /// A.80's prediction and A.89's realised deposit/overdraft interest both
    /// read this.
    pub opening_deposits: f64,
    pub short_debt: f64,
    pub long_debt: f64,
    pub overdraft: f64,
    pub equity: f64,
    pub profits: f64,
    pub predicted_profits: f64,
    pub costs: f64,
    pub unit_cost: f64,
    pub work_effort: f64,
    pub initial_work_effort: f64,
    pub target_labour_gap_history: [f64; 8],
    pub sales_quantity: f64,
    pub sales_revenue: f64,
    /// Sales revenue from `BUYER_ROW` this quarter.
    ///
    /// A.98 levies `tau^EXP EXP(t)` and A.15 books exports as
    /// `(1 + tau^EXP) EXP(t)`, so the tax is remitted by the exporting firm out
    /// of the sale. Charging it needs the export share of each firm's turnover,
    /// which only the goods market sees.
    pub export_sales_revenue: f64,
    pub excess_demand: f64,
    pub bankrupt: bool,
}

/// The input stocks a firm produces from: `M_{fs'}` and `K_{fs'}`.
///
/// Split from the other per-sector vectors because these two are read by
/// almost every system -- production limits (A.63/A.64), the capital value in
/// A.25/A.26, and the A.93 balance sheet -- while the rest are needed by one or
/// two. The framework stores one column per component, so a system pays only
/// for the vectors it names.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FirmStocks {
    /// Mirrors [`Firm::id`] so the columns can be joined.
    pub id: u32,
    pub intermediate_stock: [f64; SECTORS],
    pub capital_stock: [f64; SECTORS],
}

/// Opening stocks and the A.87 capital-installation queue.
///
/// Read when setting targets (A.78/A.79 compare against the opening ratio) and
/// when installing delivered capital; nothing else touches them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FirmStockBaseline {
    pub id: u32,
    pub initial_intermediate_stock: [f64; SECTORS],
    pub initial_capital_stock: [f64; SECTORS],
    /// `T^KD` delay queue: capital bought but not yet usable.
    pub capital_to_install: [f64; SECTORS],
}

/// `M_hat_{fs'}` and `K_hat_{fs'}` from A.78 and A.79: what the firm intends to
/// buy this quarter, before credit constraints scale it back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FirmTargets {
    pub id: u32,
    pub target_intermediate: [f64; SECTORS],
    pub target_capital: [f64; SECTORS],
}

/// What the goods market actually delivered this quarter.
///
/// Written per transaction by the goods market and read once by accounting, so
/// it is kept apart from the stocks the market never touches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FirmRealised {
    pub id: u32,
    pub realised_intermediate: [f64; SECTORS],
    pub realised_capital: [f64; SECTORS],
}

impl Default for FirmStocks {
    fn default() -> Self {
        Self {
            id: 0,
            intermediate_stock: [0.0; SECTORS],
            capital_stock: [0.0; SECTORS],
        }
    }
}

impl Default for FirmStockBaseline {
    fn default() -> Self {
        Self {
            id: 0,
            initial_intermediate_stock: [0.0; SECTORS],
            initial_capital_stock: [0.0; SECTORS],
            capital_to_install: [0.0; SECTORS],
        }
    }
}

impl Default for FirmTargets {
    fn default() -> Self {
        Self {
            id: 0,
            target_intermediate: [0.0; SECTORS],
            target_capital: [0.0; SECTORS],
        }
    }
}

impl Default for FirmRealised {
    fn default() -> Self {
        Self {
            id: 0,
            realised_intermediate: [0.0; SECTORS],
            realised_capital: [0.0; SECTORS],
        }
    }
}

/// `T^RW`'s window of past wages, used to set a reservation wage.
///
/// Kept out of [`Individual`] because the labour market -- the system that
/// iterates individuals most -- never reads it, and it is 64 of the 120 bytes
/// a combined struct would occupy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IndividualWageHistory {
    /// Mirrors [`Individual::id`] so the columns can be joined.
    pub id: u32,
    pub wage_history: [f64; 8],
}

impl Default for IndividualWageHistory {
    fn default() -> Self {
        Self {
            id: 0,
            wage_history: [0.0; 8],
        }
    }
}

/// A household's sectoral demand: `C_hat_{hs}` from A.105 and `K_hat_{hs}` from
/// A.106.
///
/// The housing and goods markets read neither, so they are held apart from the
/// scalars those systems do read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HouseholdDemand {
    pub id: u32,
    pub consumption_target: [f64; SECTORS],
    pub investment_target: [f64; SECTORS],
}

impl Default for HouseholdDemand {
    fn default() -> Self {
        Self {
            id: 0,
            consumption_target: [0.0; SECTORS],
            investment_target: [0.0; SECTORS],
        }
    }
}

/// The windows A.105 smooths consumption over and A.28/A.30 assess income on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HouseholdHistory {
    pub id: u32,
    pub consumption_history: [f64; 12],
    pub income_history: [f64; 2],
}

impl Default for HouseholdHistory {
    fn default() -> Self {
        Self {
            id: 0,
            consumption_history: [0.0; 12],
            income_history: [0.0; 2],
        }
    }
}

impl Default for Firm {
    fn default() -> Self {
        Self {
            id: 0,
            sector: 0,
            country: 0,
            bank_id: NOT_LINKED,
            employees: 0,
            labour: 0.0,
            target_labour: 0.0,
            wage: 0.0,
            base_wage: 0.0,
            wage_growth_factor: 1.0,
            wage_bill: 0.0,
            previous_wage_per_labour: 0.0,
            labour_input_sum: 0.0,
            reservation_wage_anchor: 0.0,
            production: 0.0,
            previous_production: 0.0,
            initial_production: 1.0,
            target_production: 0.0,
            demand: 0.0,
            previous_demand: 0.0,
            target_demand: 0.0,
            price: 1.0,
            previous_price: 1.0,
            inventory: 0.0,
            previous_inventory: 0.0,
            opening_inventory: 0.0,
            inventory_two_periods_ago: 0.0,
            initial_inventory: 0.0,
            target_short_loan: 0.0,
            target_long_loan: 0.0,
            granted_short_loan: 0.0,
            granted_long_loan: 0.0,
            deposits: 0.0,
            opening_deposits: 0.0,
            short_debt: 0.0,
            long_debt: 0.0,
            overdraft: 0.0,
            equity: 0.0,
            profits: 0.0,
            predicted_profits: 0.0,
            costs: 0.0,
            unit_cost: 1.0,
            work_effort: 1.0,
            initial_work_effort: 1.0,
            target_labour_gap_history: [0.0; 8],
            sales_quantity: 0.0,
            sales_revenue: 0.0,
            export_sales_revenue: 0.0,
            excess_demand: 0.0,
            bankrupt: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Individual {
    pub id: u32,
    pub household_id: u32,
    pub employer_firm_id: u32,
    pub labour_status: u8,
    pub industry: u8,
    pub wage: f64,
    pub reservation_wage: f64,
    pub labour_input: f64,
    pub predicted_income: f64,
    pub income: f64,
}

impl Default for Individual {
    fn default() -> Self {
        Self {
            id: 0,
            household_id: NOT_LINKED,
            employer_firm_id: NOT_LINKED,
            labour_status: LABOUR_INACTIVE,
            industry: 0,
            wage: 0.0,
            reservation_wage: 0.0,
            labour_input: 1.0,
            predicted_income: 0.0,
            income: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Household {
    pub id: u32,
    pub country: u16,
    pub bank_id: u32,
    pub residence_property_id: u32,
    pub income: f64,
    pub previous_income: f64,
    pub predicted_income: f64,
    pub saving_rate: f64,
    pub investment_rate: f64,
    pub deposits: f64,
    pub other_financial_assets: f64,
    pub property_wealth: f64,
    pub other_real_assets: f64,
    pub consumption_debt: f64,
    pub mortgage_debt: f64,
    pub net_wealth: f64,
    pub desired_consumption_loan: f64,
    pub granted_consumption_loan: f64,
    pub desired_mortgage: f64,
    pub granted_mortgage: f64,
    /// `[C_hat_h(t) - Y^-r_h(t)]^+` before any wealth is applied. A.117 nets
    /// financial wealth off this; A.118 subtracts the same quantity from the
    /// mortgage down-payment.
    pub consumption_gap: f64,
    pub consumption_gap_after_financial_assets: f64,
    pub disposable_income_after_rent: f64,
    pub desired_house_price: f64,
    pub desired_rent: f64,
    /// Dividends received last quarter (see `CountryParameters::theta_dividend`).
    pub dividend_income: f64,
    pub social_benefits_other: f64,
    pub owns_residence: bool,
    pub bankrupt: bool,
}

impl Default for Household {
    fn default() -> Self {
        Self {
            id: 0,
            country: 0,
            bank_id: NOT_LINKED,
            residence_property_id: NOT_LINKED,
            income: 0.0,
            previous_income: 0.0,
            predicted_income: 0.0,
            saving_rate: 0.1,
            investment_rate: 0.05,
            deposits: 0.0,
            other_financial_assets: 0.0,
            property_wealth: 0.0,
            other_real_assets: 0.0,
            consumption_debt: 0.0,
            mortgage_debt: 0.0,
            net_wealth: 0.0,
            desired_consumption_loan: 0.0,
            granted_consumption_loan: 0.0,
            desired_mortgage: 0.0,
            granted_mortgage: 0.0,
            consumption_gap: 0.0,
            consumption_gap_after_financial_assets: 0.0,
            disposable_income_after_rent: 0.0,
            desired_house_price: 0.0,
            desired_rent: 0.0,
            dividend_income: 0.0,
            social_benefits_other: 0.0,
            owns_residence: false,
            bankrupt: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bank {
    pub id: u32,
    pub country: u16,
    pub reserves: f64,
    pub equity: f64,
    pub liabilities: f64,
    pub profit: f64,
    pub deposits: f64,
    pub firm_loan_volume_by_sector: [f64; SECTORS],
    pub consumption_loan_volume: f64,
    pub mortgage_volume: f64,
    /// `V^F_bs(0)`, `V^C_b(0)`, `V^M_b(0)`: the bank's loan volumes at
    /// initialisation. A.33-A.35 allocate the credit envelope in proportion to
    /// these *initial* volumes (decayed by the lagged NPL ratio), not the
    /// current outstanding book.
    pub initial_firm_loan_volume_by_sector: [f64; SECTORS],
    pub initial_consumption_loan_volume: f64,
    pub initial_mortgage_volume: f64,
    pub credit_supply_max: f64,
    /// A.24 firm loan rates, one per sector: `ν^F_s` enters the rate for loans
    /// to sector `s`.
    pub short_firm_rate: [f64; SECTORS],
    pub long_firm_rate: [f64; SECTORS],
    pub household_rate: f64,
    pub mortgage_rate: f64,
    pub deposit_rate: f64,
    pub household_overdraft_rate: f64,
    pub firm_overdraft_rate: f64,
    pub npl_firm_by_sector: [f64; SECTORS],
    pub npl_consumption: f64,
    pub npl_mortgage: f64,
    pub insolvent: bool,
}

impl Default for Bank {
    fn default() -> Self {
        Self {
            id: 0,
            country: 0,
            reserves: 0.0,
            equity: 0.0,
            liabilities: 0.0,
            profit: 0.0,
            deposits: 0.0,
            firm_loan_volume_by_sector: [0.0; SECTORS],
            consumption_loan_volume: 0.0,
            mortgage_volume: 0.0,
            initial_firm_loan_volume_by_sector: [0.0; SECTORS],
            initial_consumption_loan_volume: 0.0,
            initial_mortgage_volume: 0.0,
            // No cap beyond the regulatory one. `bank_credit_supply` already
            // binds lending to `equity / CAR` less outstanding loans; this
            // field is an *additional* institution-specific ceiling. Defaulting
            // it to 0.0 meant any bank not explicitly given a value lent
            // nothing at all, silently.
            credit_supply_max: f64::INFINITY,
            // Opening lending rates, **per quarter**.
            //
            // A.24 estimates these from ECB/BIS series at initialisation; with
            // no real data they are stated here. They used to carry 2%, 3%, 4%,
            // 3.5% and 1% -- plausible *annual* euro-area rates for firms,
            // households and deposits -- charged once per quarter, i.e. 8% to
            // 17% a year. Against a capital structure carrying any realistic
            // leverage that makes debt service unpayable: interest plus the
            // A.3.2 one-quarter short-loan maturity ate the whole operating
            // surplus, A.61 turned predicted profits negative, and the A.27
            // screen then refused every application, which is what kept the
            // credit block switched off. Divided by four.
            short_firm_rate: [0.005; SECTORS],
            long_firm_rate: [0.0075; SECTORS],
            household_rate: 0.01,
            mortgage_rate: 0.00875,
            deposit_rate: 0.0025,
            household_overdraft_rate: 0.01,
            firm_overdraft_rate: 0.005,
            npl_firm_by_sector: [0.0; SECTORS],
            npl_consumption: 0.0,
            npl_mortgage: 0.0,
            insolvent: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GovernmentEntity {
    pub id: u32,
    pub country: u16,
    pub sector: u8,
    /// A.95 **nominal** sectoral consumption budget for the quarter.
    pub target_consumption: f64,
    /// The same budget expressed as a real quantity -- the entity's fiscal
    /// *plan*, which is what A.95's AR(1) extrapolates.
    ///
    /// Fitting on realised purchases instead makes the plan shrink whenever the
    /// goods market rations the government, and the loop is self-reinforcing.
    pub target_consumption_real: f64,
    /// Realised government consumption this quarter: the nominal payments made
    /// (for the A.15 identity) and the real quantities bought (for the A.95
    /// AR(1), which must be fitted on a real series or it compounds the price
    /// level every quarter).
    pub realised_consumption: f64,
    pub realised_consumption_real: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GovernmentAccount {
    pub id: u32,
    pub country: u16,
    pub unemployment_benefit: f64,
    pub other_benefits: f64,
    pub revenue: f64,
    pub deficit: f64,
    pub debt: f64,
    pub vat_rate: f64,
    pub income_tax_rate: f64,
    pub social_insurance_worker_rate: f64,
    pub social_insurance_firm_rate: f64,
    pub capital_tax_rate: f64,
    pub corporate_tax_rate: f64,
    pub export_tax_rate: f64,
    pub production_tax_rate: f64,
    pub production_tax_by_sector: [f64; SECTORS],
}

impl Default for GovernmentAccount {
    fn default() -> Self {
        Self {
            id: 0,
            country: 0,
            unemployment_benefit: 1.0,
            other_benefits: 0.0,
            revenue: 0.0,
            deficit: 0.0,
            debt: 0.0,
            // Wiese A.6.2: "The income tax rate, corporate tax rate, export
            // taxes, value-added tax rate, and social insurance rates are taken
            // directly from the OECD database." These were round-number
            // placeholders; the values are Poledna Table 1 for Austria.
            vat_rate: 0.1529,
            income_tax_rate: 0.2134,
            social_insurance_worker_rate: 0.1711,
            social_insurance_firm_rate: 0.2122,
            capital_tax_rate: 0.2521,
            corporate_tax_rate: 0.0779,
            export_tax_rate: 0.003,
            production_tax_rate: 0.02,
            production_tax_by_sector: [0.02; SECTORS],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CentralBank {
    pub id: u32,
    pub country: u16,
    /// `E^CB(0)`. The residual that closes the initial balance sheet: central
    /// bank assets (government debt) less reserves held for banks and the net
    /// position with the rest of the world (Poledna Appendix C.5). Without it
    /// there is nowhere for the stock-flow closure to land, which is why the
    /// hand-written fixture could carry bank deposits of 1120 against 6850 of
    /// actual agent deposits and nothing complained.
    pub equity: f64,
    pub policy_rate: f64,
    pub predicted_policy_rate: f64,
    pub inflation_target: f64,
    pub natural_rate: f64,
    pub rho: f64,
    pub xi_pi: f64,
    pub xi_gamma: f64,
}

impl Default for CentralBank {
    fn default() -> Self {
        Self {
            id: 0,
            country: 0,
            equity: 0.0,
            // Opening policy and natural rates, **per quarter**. A.24 takes the
            // policy rate from the BIS series at initialisation, so there is no
            // paper value to reproduce; what the model does fix is that every
            // rate is charged once per tick, and a tick is a quarter (A.3.2's
            // maturities are in quarters and years).
            policy_rate: 0.0025,
            predicted_policy_rate: 0.0025,
            natural_rate: 0.0025,
            // A.4.1 verbatim: "We assume target CPI inflation to be pi* = 0.02."
            // Kept at the paper's number and converted where it is used, rather
            // than storing a converted value that no longer matches the text --
            // see `quarterly_inflation_target` in `systems.rs`.
            inflation_target: 0.02,
            rho: 0.8,
            xi_pi: 1.5,
            xi_gamma: 0.5,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Property {
    pub id: u32,
    pub country: u16,
    pub owner_household_id: u32,
    pub occupant_household_id: u32,
    pub value: f64,
    pub initial_value: f64,
    pub price: f64,
    pub previous_price: f64,
    pub rent: f64,
    pub previous_rent: f64,
    pub initial_rent: f64,
    pub predicted_annual_rent_price: f64,
    pub predicted_annual_buy_price: f64,
    pub predicted_rental_yield: f64,
    pub market_status: u8,
    pub quarters_on_sale: u32,
    pub quarters_on_rent_market: u32,
    pub mortgage_bank_id: u32,
}

impl Default for Property {
    fn default() -> Self {
        Self {
            id: 0,
            country: 0,
            owner_household_id: NOT_LINKED,
            occupant_household_id: NOT_LINKED,
            value: 0.0,
            initial_value: 1.0,
            price: 0.0,
            previous_price: 0.0,
            rent: 0.0,
            previous_rent: 0.0,
            initial_rent: 1.0,
            predicted_annual_rent_price: 0.0,
            predicted_annual_buy_price: 0.0,
            predicted_rental_yield: 0.0,
            market_status: PROPERTY_FOR_SALE,
            quarters_on_sale: 0,
            quarters_on_rent_market: 0,
            mortgage_bank_id: NOT_LINKED,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RestOfWorld {
    pub id: u32,
    pub country: u16,
    pub target_exports: f64,
    pub exports: f64,
    pub target_imports: f64,
    pub imports: f64,
    /// `Y^ROW(0)` and `C^ROW(0)`. A.137 and A.138 index target trade to these
    /// initial levels, not to the previous quarter's realised flow.
    pub initial_exports: f64,
    pub initial_imports: f64,
    /// **Realised** imports this quarter, per sector: the nominal payments and
    /// real quantities the rest of the world actually sold on the goods market
    /// (A.10: "the rest of the world sells goods"). Feed next quarter's A.3/A.5
    /// price indices and the A.15 import term.
    pub import_nominal_by_sector: [f64; SECTORS],
    pub import_real_by_sector: [f64; SECTORS],
    /// The real import supply the rest of the world *offers* to the goods market
    /// this quarter, `Ĉ^ROW_s(t) / P_s(t)` from the A.138 target. The goods
    /// market depletes a copy of this as ROW sells, ranked after domestic firms.
    pub import_supply_real_by_sector: [f64; SECTORS],
    pub export_weights: [f64; SECTORS],
    pub import_weights: [f64; SECTORS],
    pub sector_prices: [f64; SECTORS],
    pub net_exports: f64,
    pub adjustment_speed: f64,
}

impl Default for RestOfWorld {
    fn default() -> Self {
        Self {
            id: 0,
            country: 0,
            target_exports: 0.0,
            exports: 0.0,
            target_imports: 0.0,
            imports: 0.0,
            initial_exports: 0.0,
            initial_imports: 0.0,
            import_nominal_by_sector: [0.0; SECTORS],
            import_real_by_sector: [0.0; SECTORS],
            import_supply_real_by_sector: [0.0; SECTORS],
            export_weights: [1.0 / SECTORS as f64; SECTORS],
            import_weights: [1.0 / SECTORS as f64; SECTORS],
            sector_prices: [1.0; SECTORS],
            net_exports: 0.0,
            adjustment_speed: 1.0,
        }
    }
}
