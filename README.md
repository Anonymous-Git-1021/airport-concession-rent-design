# Airport Concession Rent under Demand Disruptions: A Contract Stress Test

**Replication materials, version 2.0.3**

Store-level point-of-sale (POS) records from three Korean airports are linked to official
airport–route passenger counts and evaluated under two declared targets: a tenant-burden cap
and an airport-payment floor. The framework shows which rent forms meet both targets, in which
months, over which settlement period, in which route segment and under which payment base.

---

## Table of contents

1. [Highlights of this release](#1-highlights-of-this-release)
2. [Version history](#2-version-history)
3. [What is new compared with v1.0.0](#3-what-is-new-compared-with-v100)
4. [Repository tree](#4-repository-tree)
5. [Quick start](#5-quick-start)
6. [Data](#6-data)
7. [Method](#7-method)
8. [Expected headline values](#8-expected-headline-values)
9. [Table-to-code index](#9-table-to-code-index)
10. [Verification](#10-verification)
11. [Scope and extensions](#11-scope-and-extensions)
12. [Responsible use](#12-responsible-use)
13. [License and citation](#13-license-and-citation)

---

## 1. Highlights of this release

- Official passenger counts are linked to store sales, so passenger-linked and sales-linked
  payments are evaluated on a common sample.
- Closed-form conditions state when each rent form is compatible with the declared targets.
- A sales-linked share, `w_s = c(1 − h)/(c − h)`, can be fixed before sales are observed.
- Settlement windows, route segments, airports, individual stores and store cohorts are
  analyzed alongside the payment base.
- Alternative estimators, price adjustment, resampling and sensitivity analyses accompany
  the main results.

## 2. Version history

| Tag | Content |
|---|---|
| `v1.0.0` | Previous repository version, preserved for reference |
| `v2.0.0` | Revised analysis: passenger matching, feasibility conditions, extended analyses |
| `v2.0.1` | Version notes clarified |
| `v2.0.2` | Table-to-code index for the revised manuscript |
| `v2.0.3` | Expanded documentation |

## 3. What is new compared with v1.0.0

| Area | v1.0.0 | v2.x |
|---|---|---|
| Framework | Scenario-based contract simulation | Closed-form feasibility conditions on fitted paths |
| Policy inputs | Scenario weights | Two declared targets: cap `c` and floor `h` |
| Passenger evidence | Conceptual payment form | 318 official airport–route–month cells linked to POS records |
| Decomposition | Transactions × ticket | Passengers × transactions per passenger × ticket |
| Rent forms | Fixed to revenue-linked mix | Fixed, sales-linked, mixed, guarantee and passenger-linked |
| Time dimension | Annual indices | Monthly paths and rolling settlement windows |
| Heterogeneity | Three categories | Categories, route segments, airports, stores and cohorts |
| Estimators | Log fixed effects | Log fixed effects, PPML, ratio of sums, paired and balanced samples |
| Inference | Two-way clustered errors | Adds wild cluster bootstrap, store-cluster bootstrap and simultaneous ranges |
| Code | `src/` | `src/` retained, plus the complete `extended/` pipeline |

## 4. Repository tree

Legend: `[NEW]` added in v2.x, `[UPDATED]` revised in v2.x, `[RETAINED]` carried over from v1.0.0.

```text
.
├── .gitignore                                                   [RETAINED]
├── LICENSE                                                      [RETAINED]
├── README.md                                                    [UPDATED]
├── requirements.txt                                             [RETAINED]
│
├── data/                                                        [RETAINED]
│   └── store_month_panel_deidentified.csv
├── docs/                                                        [RETAINED]
│   ├── README.md
│   └── full_pipeline_reference_raw_to_regression.py
├── figures/                                                     [RETAINED]  previous-version figures
│   ├── Figure1_framework.png
│   ├── Figure2_sample_flow.png
│   ├── Figure3_recovery_paths.png
│   ├── Figure4_passenger_burden.png
│   ├── Figure5_annual_feasible_intervals.png
│   ├── Figure6_FB_map.png
│   ├── Figure7_retail_map.png
│   ├── Figure8_frontiers.png
│   ├── Figure9_worst_month_window.png
│   ├── Figure10_passenger_linked_region.png
│   ├── Figure11_envelope.png
│   └── FigureD1_dutyfree_map.png
├── outputs/tables/                                              [RETAINED]  previous-version tables
│   ├── table1_sample_summary.csv
│   ├── table2_hdfe_year_indices.csv
│   ├── table3_contract_risk_parameters.csv
│   ├── table3a_tail_robust_burden_risk.csv
│   ├── table4_normal_period_rent_burden.csv
│   ├── table5_policy_constraints.csv
│   ├── table6_model_implied_revenue_linked_share.csv
│   └── reproduction_checks.csv
├── src/                                                         [RETAINED]  previous-version pipeline
│   ├── analysis_core.py
│   ├── deidentify_data.py
│   └── run_analysis.py
│
└── extended/                                                    [NEW]  revised analysis
    ├── run.py
    ├── run_public.py
    ├── requirements.txt
    ├── followup4.py
    ├── followup5.py
    ├── followup_g2.py
    │
    ├── src/
    │   ├── baseline.py
    │   ├── check_monthly.py
    │   ├── check_zero.py
    │   ├── estimation.py
    │   ├── figure_bands.py
    │   ├── figures.py
    │   ├── frontiers.py
    │   ├── holm.py
    │   ├── match.py
    │   ├── monthly.py
    │   ├── prepare.py
    │   ├── prices.py
    │   ├── sample.py
    │   ├── selection.py
    │   ├── source_counts.py
    │   ├── tables.py
    │   ├── traffic.py
    │   ├── traffic_data.py
    │   ├── traffic_totals.py
    │   ├── uncertainty.py
    │   ├── validate.py
    │   └── zero_sales.py
    │
    ├── data/
    │   ├── analysis_panel.csv
    │   ├── id_map.csv
    │   ├── cpi/
    │   │   ├── cpi_source_manifest.json
    │   │   ├── ecos_cpi_201801_201810.json
    │   │   ├── ecos_cpi_201811_201908.json
    │   │   ├── ecos_cpi_201909_202006.json
    │   │   ├── ecos_cpi_202007_202104.json
    │   │   ├── ecos_cpi_202105_202202.json
    │   │   ├── ecos_cpi_202203_202205.json
    │   │   └── korea_cpi_monthly_201801_202205_ECOS.csv
    │   ├── indices/
    │   │   ├── original_monthly_hdfe_stress_indices.csv
    │   │   └── original_year_estimates.csv
    │   ├── panel/
    │   │   ├── regression_sample.csv
    │   │   └── store_month_panel.csv
    │   ├── selection/
    │   │   ├── all_store_month_anonymized.csv
    │   │   ├── identity_metadata_anonymized.csv
    │   │   ├── original_regression_keys.csv
    │   │   └── original_rent_baseline.csv
    │   ├── sources/
    │   │   └── passengers_jan_may_2018_2022_official_extract.csv
    │   ├── traffic/
    │   │   ├── matched_positive_analysis_sample.csv
    │   │   ├── passenger_monthly_2018_2022.csv
    │   │   ├── pos_passenger_merged_audit.csv
    │   │   ├── pos_regression_input_anonymized.csv
    │   │   └── raw_same_month_contract_ratios.csv
    │   └── weekly/
    │       ├── id_crosswalk_r1_to_full_panel.csv
    │       ├── matched_positive_analysis_sample.csv
    │       └── weekly_anonymized.csv
    │
    ├── metadata/
    │   ├── data_dictionary.csv
    │   ├── source_log.csv
    │   ├── sources.json
    │   ├── table_to_code.csv
    │   └── table_to_code_revised.csv
    │
    ├── figures/
    │   ├── Figure_1_food_beverage.pdf / .png
    │   ├── Figure_2_retail.pdf / .png
    │   ├── Figure_3_duty_free.pdf / .png
    │   ├── Figure_4_frontiers.pdf / .png
    │   └── Figure_5_uncertainty.pdf / .png
    │
    ├── followup/
    │   ├── followup.py
    │   ├── summary.txt
    │   ├── linked_ids_REVIEW.csv
    │   ├── fig_settlement.pdf
    │   ├── fig_settlement.png
    │   ├── t1_mag_counts.csv
    │   ├── t1_mag_lowest.csv
    │   ├── t1_mag_window.csv
    │   ├── t2_blocks.csv
    │   ├── t2_hstar.csv
    │   ├── t2_rolling_all_H.csv
    │   ├── t2_rolling_selected.csv
    │   ├── t3_link_diag.csv
    │   ├── t3_scenarios.csv
    │   ├── t4_bootstrap.csv
    │   └── t5_response.csv
    ├── followup2/
    │   ├── followup2.py
    │   ├── summary2.txt
    │   ├── a1_gap_types.csv
    │   ├── a2_exit_timing.csv
    │   ├── a3_breaks.csv
    │   ├── a3_missing_share_by_airport_month.csv
    │   ├── b_scenarios.csv
    │   ├── c_threshold_grid.csv
    │   ├── d_robustness.csv
    │   ├── d5_leave_one_out.csv
    │   └── e_placebo.csv
    ├── followup3/
    │   ├── followup3.py
    │   ├── summary3.txt
    │   ├── f_airport.csv
    │   ├── g1_intervals.csv
    │   ├── g2_hstar_share.csv
    │   ├── g2_route_store_level.csv
    │   ├── h1_store_months.csv
    │   ├── h2_store_dist.csv
    │   └── h3_store_blocks.csv
    ├── followup4/
    │   ├── summary4.txt
    │   └── table14_intervals.csv
    ├── followup5/
    │   ├── summary5.txt
    │   ├── 1_estimators.csv
    │   ├── 1_monthly_paths.csv
    │   ├── 2a_cohort.csv
    │   ├── 2b_crossing.csv
    │   ├── 2b_retail_S2_S3.csv
    │   ├── 2c_mean.csv
    │   ├── 3a_rent_pattern.csv
    │   └── 3d_dictionary.csv
    │
    └── results/
        ├── fe/
        │   ├── all_annual_estimates.csv
        │   ├── all_monthly_simultaneous_bands.csv
        │   ├── all_observed_nonnegative_ppml_airport_category_support.csv
        │   ├── all_observed_nonnegative_ppml_diagnostics.csv
        │   ├── all_observed_nonnegative_ppml_estimates.csv
        │   ├── all_observed_nonnegative_ppml_exclusions.csv
        │   ├── all_observed_nonnegative_ppml_iteration_log.csv
        │   ├── all_observed_nonnegative_ppml_support.csv
        │   ├── all_ppml_diagnostics.csv
        │   ├── all_ppml_estimates.csv
        │   ├── analysis_manifest.json
        │   ├── feasibility_band_propagation.csv
        │   ├── numerical_checks.csv
        │   ├── original_annual_contrasts.csv
        │   ├── original_annual_covariance.npz
        │   ├── original_annual_covariance_audit.csv
        │   ├── original_annual_estimates.csv
        │   ├── original_annual_joint_tests.csv
        │   ├── original_coefficient_reproduction.csv
        │   ├── original_monthly_covariance_audit.csv
        │   ├── original_monthly_estimates.csv
        │   ├── original_monthly_simultaneous_bands.csv
        │   ├── original_positive_ppml_airport_category_support.csv
        │   ├── original_positive_ppml_diagnostics.csv
        │   ├── original_positive_ppml_estimates.csv
        │   ├── original_positive_ppml_exclusions.csv
        │   ├── original_positive_ppml_iteration_log.csv
        │   ├── original_positive_ppml_support.csv
        │   ├── passenger_matched_annual_contrasts.csv
        │   ├── passenger_matched_annual_covariance.npz
        │   ├── passenger_matched_annual_covariance_audit.csv
        │   ├── passenger_matched_annual_estimates.csv
        │   ├── passenger_matched_annual_joint_tests.csv
        │   ├── passenger_matched_monthly_covariance_audit.csv
        │   ├── passenger_matched_monthly_estimates.csv
        │   ├── passenger_matched_monthly_simultaneous_bands.csv
        │   ├── passenger_matched_positive_ppml_airport_category_support.csv
        │   ├── passenger_matched_positive_ppml_diagnostics.csv
        │   ├── passenger_matched_positive_ppml_estimates.csv
        │   ├── passenger_matched_positive_ppml_exclusions.csv
        │   ├── passenger_matched_positive_ppml_iteration_log.csv
        │   ├── passenger_matched_positive_ppml_support.csv
        │   ├── passenger_matched_reproduction.csv
        │   ├── retained_IDs_observed_nonnegative_ppml_airport_category_support.csv
        │   ├── retained_IDs_observed_nonnegative_ppml_diagnostics.csv
        │   ├── retained_IDs_observed_nonnegative_ppml_estimates.csv
        │   ├── retained_IDs_observed_nonnegative_ppml_exclusions.csv
        │   ├── retained_IDs_observed_nonnegative_ppml_iteration_log.csv
        │   └── retained_IDs_observed_nonnegative_ppml_support.csv
        ├── holm/
        │   ├── calendar_alignment_holm_six.csv
        │   ├── holm_audit_summary.json
        │   ├── holm_six_comparisons.csv
        │   ├── independent_allocation_checks.csv
        │   ├── independent_monthly_counts.csv
        │   └── independent_monthly_verification.json
        ├── maps/
        │   ├── analysis_manifest.json
        │   ├── annual_feasibility_map_grid.csv
        │   ├── annual_selected_with_uncertainty.csv
        │   ├── denominator_floor_diagnostics.csv
        │   ├── feasibility_map_grid.csv
        │   ├── floor_attenuation_warning.csv
        │   ├── full_path_frontiers.csv
        │   ├── monthly_paths.csv
        │   ├── operating_context_existing_estimates.csv
        │   ├── path_summaries.csv
        │   └── selected_policy_combinations.csv
        ├── monthly/
        │   ├── allocation_audit.csv
        │   ├── analysis_metadata.json
        │   ├── analysis_sample_original_common.csv
        │   ├── analysis_sample_original_common_to_apr2022.csv
        │   ├── analysis_sample_original_main.csv
        │   ├── analysis_sample_weighted_common.csv
        │   ├── analysis_sample_weighted_common_to_apr2022.csv
        │   ├── analysis_sample_weighted_lastweek_truncated.csv
        │   ├── analysis_sample_weighted_native.csv
        │   ├── annual_estimates.csv
        │   ├── classification_changes.csv
        │   ├── comparison_original_common_to_apr2022_vs_weighted_common_to_apr2022.csv
        │   ├── comparison_original_common_vs_weighted_common.csv
        │   ├── comparison_weighted_common_vs_weighted_lastweek_truncated.csv
        │   ├── input_manifest.csv
        │   ├── monthly_contract_paths.csv
        │   ├── monthly_estimates.csv
        │   ├── monthly_feasibility_summary.csv
        │   ├── panel_lastweek_closes_may31.csv
        │   ├── panel_uniform_7day.csv
        │   ├── panel_week_start.csv
        │   ├── sample_flow.csv
        │   └── validation_checks.csv
        ├── prices/
        │   ├── cpi_fixed_effects_results.csv
        │   ├── cpi_sensitivity_summary.csv
        │   └── price_method.json
        ├── sample/
        │   ├── aggregate_monthly_recovery_indices.csv
        │   ├── aggregate_nine_period_cells_by_method.csv
        │   ├── aggregate_path_feasibility_diagnostics.csv
        │   ├── aggregate_period_recovery_indices.csv
        │   ├── audit_summary.json
        │   ├── balanced_Jan_May_aggregate_indices.csv
        │   ├── balanced_sample_anonymized_keys.csv
        │   ├── balanced_sample_eligibility.csv
        │   ├── category_year_support_coverage.csv
        │   ├── first_last_positive_record_boundaries.csv
        │   ├── id_inclusion_status_by_airport_category.csv
        │   ├── identity_calendar_coverage_summary.csv
        │   ├── input_manifest.json
        │   ├── rent_baseline_quantile_sensitivity.csv
        │   ├── rent_monthly_field_audit.csv
        │   ├── rent_positive_monthly_ratio_distribution.csv
        │   ├── sample_flow_by_airport_category.csv
        │   └── strict_balanced_log_FE_point_estimates.csv
        ├── selection/
        │   ├── administrative_id_candidates.csv
        │   ├── analysis_summary.json
        │   ├── annual_observed_sales_coverage.csv
        │   ├── baseline_balance_categories.csv
        │   ├── baseline_balance_numeric.csv
        │   ├── baseline_only_record_history.csv
        │   ├── baseline_store_characteristics.csv
        │   ├── calendar_coverage.csv
        │   ├── dutyfree_id_support.csv
        │   ├── dutyfree_leave_one_out.csv
        │   ├── dutyfree_leave_one_out_summary.csv
        │   ├── dutyfree_route_sensitivity.csv
        │   ├── input_manifest.json
        │   ├── nonpositive_record_audit.csv
        │   ├── observed_total_recovery_diagnostic.csv
        │   ├── original_point_reproduction_check.csv
        │   ├── passenger_extension_flow.csv
        │   ├── reestimated_sample_sensitivity.csv
        │   ├── retained_annual_support.csv
        │   ├── retained_calendar_coverage.csv
        │   ├── sample_flow_by_category.csv
        │   ├── selection_counts_by_category.csv
        │   └── store_selection_audit.csv
        ├── traffic/
        │   ├── acquisition_summary.json
        │   ├── analysis_summary.json
        │   ├── annual_validation.csv
        │   ├── cumulative_validation.csv
        │   ├── merge_audit_summary.csv
        │   ├── monthly_fixed_effects_results.csv
        │   ├── official_traffic_recovery.csv
        │   ├── old_point_estimate_reproduction_check.csv
        │   ├── raw_contract_ratio_summary.csv
        │   ├── sample_counts.csv
        │   ├── source_discrepancy.csv
        │   ├── source_discrepancy_sensitivity.csv
        │   ├── source_overlap_check.csv
        │   ├── year_fixed_effects_results.csv
        │   └── zero_traffic_positive_pos_audit.csv
        ├── uncertainty/
        │   ├── diagnostic_uncertainty.csv
        │   ├── feasibility_uncertainty_grid.csv
        │   └── feasibility_uncertainty_selected.csv
        └── zero/
            ├── analysis_manifest.json
            ├── baseline_only_14_identity_audit.csv
            ├── baseline_references_and_cohort_members.csv
            ├── cohort_and_missingness_audit.csv
            ├── definitions.csv
            ├── input_manifest.csv
            ├── key_2022_results.csv
            ├── monthly_zero_sales_scenarios.csv
            ├── period_zero_sales_scenarios.csv
            ├── scenario_id_month_grid.csv
            └── terminal_zero_cells.csv
```

## 5. Quick start

Requirements: Python 3.12 and the packages in `extended/requirements.txt`.
No proprietary software is needed.

```bash
cd extended
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run the stages in this order, because later stages use earlier outputs.

| Step | Command | Produces |
|---|---|---|
| 1 | `python run_public.py` | Core pipeline: analysis panel, passenger matching, estimation, maps, monthly paths |
| 2 | `python followup/followup.py` | Guarantee comparison, settlement windows, linked identifiers, resampling, sales response |
| 3 | `python followup2/followup2.py` | Cohort scenarios, thresholds, robustness, normal-period comparison |
| 4 | `python followup3/followup3.py` | Airport, store-level and settlement-window analyses |
| 5 | `python followup_g2.py` | Route composition at store level |
| 6 | `python followup4.py` | Route-segment estimates and intervals |
| 7 | `python followup5.py` | Alternative estimators, cohort reference construction, rent-field patterns |

Steps with resampling take longer than the others.
`run_public.py` runs every stage that works from the released files. Stages that compare values
with the manuscript file, and the raw-field audit that uses the raw extract, are intended for
the authors' restricted environment.

## 6. Data

### 6.1 Coverage

| Item | Value |
|---|---|
| Period | January 2018 – May 2022 |
| Baseline | 2018–2019 |
| Stress window | January 2020 – May 2022 (29 months) |
| Airports | Three, labelled `Airport_A`, `Airport_B`, `Airport_C` |
| Categories | Duty-free, food and beverage (F&B), retail |
| Raw POS-week records / main-category records | 148,305 / 93,361 |
| Store-months / administrative identifiers | 5,012 / 248 |
| Regression sample | 3,426 rows, 113 identifiers |
| Passenger-matched sample | 3,285 rows, 106 identifiers |
| Passenger cells | 318 (3 airports × 2 route classes × 53 months) |

### 6.2 Field codes

| Field | Stored values | Meaning |
|---|---|---|
| `industry` | 면세점업, 식음료업, 판매업 | Duty-free, F&B, retail |
| `route` | 국내선, 국제선 and other designations | Domestic, international, other |
| `zone` | 일반구역, 보호구역, 기타 | Landside, airside, other |
| `bid_type` | 경쟁, 수의 | Competitive, negotiated |
| `in_log` | 0 / 1 | Member of the regression sample |
| `in_matched` | 0 / 1 | Member of the passenger-matched sample |

See `extended/metadata/data_dictionary.csv` for definitions, units, construction and
interpretation notes.

### 6.3 Sources

- **Passengers:** official monthly aviation statistics. Fare-paying passengers; domestic counts
  are departures and international counts are departures plus arrivals. The source log records
  report issue, table identifier, URL and printed value.
- **Consumer prices:** Bank of Korea ECOS series 901Y009, item 0 (2020 = 100).
- **Rent field:** the recorded annual amount, converted to a monthly equivalent.

## 7. Method

### 7.1 Notation

| Symbol | Meaning |
|---|---|
| `x` | Sales relative to the 2018–2019 reference |
| `n` | Passengers relative to the 2018–2019 reference |
| `c ≥ 1` | Cap on the tenant rent-to-sales multiplier |
| `0 ≤ h ≤ 1` | Floor on the airport-payment index |
| `w` | Sales-linked share of reference rent |

Airport-payment index: `a = 1 − w + wx`. Tenant multiplier: `b = a/x`.

### 7.2 Feasibility conditions

| Rule | Both targets are met if and only if |
|---|---|
| Fixed rent | `x ≥ 1/c` |
| Fully sales-linked rent | `x ≥ h` |
| Some fixed–sales mix | `x ≥ h/c` |
| Predetermined share `w_s = c(1 − h)/(c − h)`, `c > h` | `x ≥ h/c` |
| Guarantee `max{hR, ρS}` | `x ≥ h/c` |
| Passenger-linked rent | `h ≤ n ≤ cx` |
| Common mix for all months | `c·x_min ≥ h` |
| Settlement over window H | `c·x̄_H ≥ h` |

The illustration uses `c = 1.5` and `h = 0.8`, giving `h/c = 0.533` and `w_s = 3/7`.
Users can substitute their own targets.

### 7.3 Estimation

`ln Y_it = α_i + δ_month(t) + Σ β_gy D_igyt + u_it`, with identifier and month-of-year effects.
Category–month indicators give the monthly paths. PPML, ratio-of-sums, paired-identifier and
balanced-panel constructions provide complementary views.

## 8. Expected headline values

Targets `c = 1.5`, `h = 0.8`; counts are compatible months out of 29.

| Quantity | F&B | Retail |
|---|---|---|
| Predetermined share or guarantee, log fixed effects | 23 | 25 |
| Predetermined share, PPML / ratio of sums | 25 / 24 | 24 / 25 |
| Fixed rent, log fixed effects | 15 | 21 |
| Passenger-linked rent, log / PPML / ratio of sums | 2 / 18 / 22 | 16 / 21 / 20 |
| All rolling windows pass from (months), log / PPML / ratio of sums | 7 / 7 / 5 | 5 / 6 / 5 |
| Domestic routes | 26 | 27 |
| International routes (setting for complementary instruments) | 1 | 2 (indicative) |
| Store-months meeting both targets | 74.1% | 85.1% |
| Store-cluster bootstrap 95% interval | 14–25 | 21–28 |
| Cohort, observed months | 25 | 24 |
| Cohort, gaps through within-lease stops as zero sales | 5 | 24 |
| Cohort, all gaps as zero sales | 2 | 13 |
| Passenger-linked burden, January–May 2022 | 0.992 | 1.019 |
| Lowest monthly sales index | 0.273 | 0.200 |

Domestic F&B passenger-linked burden, January–May 2022: 1.235.
Normal-period comparison (2019 against 2018): 12 of 12 months for every category.

## 9. Table-to-code index

Paths are relative to `extended/`. The machine-readable version is
`metadata/table_to_code_revised.csv`; `metadata/table_to_code.csv` follows the previous numbering.

| Table | Script | Main output |
|---|---|---|
| 2, B1 | `src/sample.py` | `results/sample/sample_flow_by_airport_category.csv` |
| 3 | `src/selection.py` | `results/selection/selection_counts_by_category.csv` |
| 4, C2 | `src/estimation.py` | `results/fe/` annual and PPML estimates |
| 5 | `src/traffic.py`, `src/estimation.py` | `results/traffic/`, `results/fe/` |
| 6 | `src/monthly.py`, `src/holm.py` | `results/monthly/`, `results/holm/` |
| 7 | `followup5.py`, `src/estimation.py`, `src/sample.py` | `followup5/1_estimators.csv` |
| 8 | `followup/followup.py`, `followup5.py` | `followup/t1_mag_counts.csv`, `followup/t2_hstar.csv` |
| 9 | `followup/followup.py` | `followup/t1_mag_lowest.csv` |
| 10 | `followup/followup.py` | `followup/t3_scenarios.csv` |
| 11 | `followup/followup.py` | `followup/t2_rolling_selected.csv` |
| 12 | `followup5.py`, `followup2/followup2.py` | `followup5/2a_cohort.csv`, `followup2/b_scenarios.csv` |
| 13 | `followup2/followup2.py` | `followup2/d_robustness.csv` |
| 14 | `followup4.py` | `followup4/table14_intervals.csv` |
| B2 | `src/sample.py` | `results/sample/category_year_support_coverage.csv` |
| B3, B4 | `src/selection.py` | `results/selection/` |
| B5 | `followup2/followup2.py` | `followup2/a1_gap_types.csv` |
| C1 | `src/sample.py` | `results/sample/aggregate_period_recovery_indices.csv` |
| C3, C4 | `src/estimation.py` | `results/fe/*_annual_contrasts.csv` |
| D1 | `src/prices.py` | `results/prices/cpi_sensitivity_summary.csv` |
| D2 | `src/sample.py` | `results/sample/rent_monthly_field_audit.csv` |
| E1, E2, E3 | `src/monthly.py`, `src/uncertainty.py` | `results/monthly/` |
| E4 | `src/uncertainty.py` | `results/uncertainty/feasibility_uncertainty_selected.csv` |
| F1 | `src/frontiers.py` | `results/maps/annual_selected_with_uncertainty.csv` |
| F2, F6 | `followup/followup.py` | `followup/t5_response.csv`, `followup/t1_mag_window.csv` |
| F3 | `followup2/followup2.py` | `followup2/c_threshold_grid.csv` |
| F4 | `followup5.py` | `followup5/1_monthly_paths.csv` |
| F5 | `src/frontiers.py` | `results/maps/feasibility_map_grid.csv` |
| F7 | `src/traffic.py`, `src/monthly.py` | `results/traffic/`, `results/monthly/` |
| G1, G3–G5, G7 | `followup3/followup3.py` | `followup3/` |
| G2 | `followup_g2.py` | `followup3/g2_route_store_level.csv` |
| G6 | `followup3/followup3.py`, `followup/followup.py` | `followup3/g1_intervals.csv` |

## 10. Verification

- Reference comparison: 31 of 31 result files match the stored reference values within
  numerical tolerance.
- Follow-up scripts report `PASS` for their reproduction checks.
- Passenger series reconcile with 30 cumulative values and 24 annual totals.
- Bootstrap seeds are fixed in the scripts.

## 11. Scope and extensions

- The analysis is a decision-support stress test that evaluates declared targets on recorded
  activity paths, and it complements models of optimal contract design.
- Sales paths are taken as given in the main results; sales-response scenarios extend them.
- Category paths describe typical trading stores; store, route and cohort analyses add detail.
- Targets are illustrative and can be replaced with an airport's own values.
- Natural extensions include post-2022 records, linked contract terms, cost and margin data
  and transaction-level ticket distributions.

## 12. Responsible use

Store, operator, customer and contract identifiers are coded, and airports carry neutral labels.
Please use the data for verification and academic research, respect the data provider's
conditions, and refrain from attempting to identify airports, operators or stores.
The raw POS extract is available from the corresponding author upon reasonable request.

## 13. License and citation

Code is released under the MIT License (see `LICENSE`). The de-identified data are shared for
verification and academic use, subject to the data provider's permission.
A full citation will be added upon publication.
