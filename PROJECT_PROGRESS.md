# Project progress

- Step 01 was completed before handover. Python 3.14.6 and dependency consistency reconfirmed locally.
- Step 02 is provisional pending independent boundary verification. Raw and processed boundary files and reports are present.
- Steps 03_01, 03_02 and 04_01 have existing outputs. Local reconciliation is underway.
- Step 04_02 is active. Legacy outputs exist for 557 acquisitions and 279 monsoon events. Rainfall diagnostics and spatial reference observation counts are missing from those outputs.
- Step 05 and later depend on validated Step 04_02 output.

## Local reconciliation

- Step 01. Python 3.14.6, every listed package and dependency consistency verified. Earth Engine smoke test returned 1 with network access.
- Step 02. All 60 ward features and the extended AOI passed geometry checks. The municipal dissolve contained a collapsed component. The Step 04_02 working repair preserved 176.055 km² and differs from the union of the wards by approximately 0.003 m² after reprojection. The extended AOI measures 565.498 km². Administrative verification remains pending.
- Step 03_01. Confirmed 86,760 contiguous hourly records with all eight raw variables populated, and 3,615 daily records.
- Step 03_02. Verified 21 readable rainfall rasters with consistent grids and masks within each product, and finite nonnegative values at unmasked pixels. CHIRPS had 29 unmasked pixels per band and GPM had 10.
- Step 04_01. Confirmed 577 unique scene assets across 557 orbit-date acquisitions and exactly 279 matching monsoon inventory rows.
- Step 04_02. Validated ten existing annual caches against acquisition IDs, scene IDs and percentage ranges. Local antecedent rainfall diagnostics flagged 28 of 278 candidate reference acquisitions above the pooled 72-hour p90 of 22.04 mm. All candidates had a 72-hour rainfall window. These flags are review aids. Earth Engine support results are required before promoting the new matching output.

## Step 04_02 validated

Earth Engine processed all 30 same-year orbit reference groups. Checked all six deliverables against the inventories and reference-group links. Of 279 monsoon acquisitions, 187 have near-complete joint municipal coverage and 92 have limited joint coverage. Joint municipal coverage for orbit 150 spans 19.45–21.31%, with extended AOI coverage of 27.55–29.17%. Every acquisition has at least three reference observations on part of its valid footprint. Per-acquisition support is assessed at 100 m and must be recomputed on the flood analysis grid. Step 05 is now active.

## Step 05_01 historical flood pilot

Implemented a 2022 pilot with one high-antecedent-rainfall monsoon acquisition and one withheld low-rainfall reference per orbit. It exports separate radar-observed and mappable masks and three nested candidate flood masks on a common 10 m UTM grid. The classifier derives orbit-specific water darkness from persistent-water reference pixels and tests dual-polarization decreases below the reference 10th percentile. The 0.75, 1.5 and 2.25 dB sensitivity margins, 5° slope and eight-pixel connectivity settings are pilot parameters. Independent spatial validation remains pending before a full archive run.

The June 16 orbit-41 pilot recovered 9.85% of published MBRSC positive pixels within the mappable municipality at the nominal setting and 10.16% at the loose setting. These are shared-sensor agreement values on a positives-only benchmark. The nominal candidate municipal area is 0.4335 km² and the mappable municipal area is 111.8679 km². The low agreement warrants diagnosing the detection method before generating the full historical archive. The June 16 NRSC district report provides independent event context, without a municipal-resolution spatial accuracy benchmark.

### Step 05_01 technical validation complete

Earth Engine exported six aligned GeoTIFFs after tiling. Numerical checks covered mask containment, agreement across threshold settings, three wet/dry orbit pairs and exact reconciliation of aggregate values with 360 ward rows. The wet nominal municipal candidates were 0.4335, 0.3474 and 0.5309 km² for orbits 41, 77 and 150 respectively. Dry holdout candidates were 0.0059, 0 and 0.0070 km². The six-panel quicklook confirmed visible limited orbit-150 coverage, wet-event candidate patches and sparse dry control detections. The 9.85% shared-sensor municipal agreement remains an explicit limitation. The elapsed time for the successful run was approximately seven minutes from its observed start through the final raster writes, excluding earlier recovery attempts.

Outputs live in `data/historical/05_01_pilot-v1/2022/`, `outputs/reports/05_01_pilot_*.csv`, `outputs/reports/05_01_01_mbrsc_positive_agreement.csv` and `outputs/maps/05_01_02_pilot_coverage_quicklook.png`.

### Step 05_02 running

Started a single 279-acquisition conservative candidate archive run after pilot technical validation, in keeping with the instruction to continue where independent validation is unavailable. Live status is `outputs/progress.json`, and its log path is relative to `outputs/`. Step 06 depends on the validated archive. The source review includes newer official 2024–2026 documentary evidence and distinguishes validation candidates from production datasets.

Step 05_02's acquisition checkpoints, ward counts and annual-union assembly passed an offline integration test with the three real monsoon pilot rasters. Verified the live progress counter and its timestamped log. The latest source audit cached three official documentary references and five native 20 m Copernicus GFM flood/exclusion pairs across 2024, 2025 and 2026. STAC observation times match Sentinel-1 assets in the event inventory. These products are ready for same-sensor agreement checks when the archive produces their corresponding rasters.

The three fully validated major milestones are Steps 01, 03 and 04. Step 02 remains provisional and Step 05 is processing the archive. See the live progress file for run counts and elapsed time.

## Step 05 scientific quality-control hold

The 05_02 archive remains a provisional candidate run. Step 05 is open, and its outputs are ineligible for Step 06 recurrence and Step 10 susceptibility labels pending a justified detection method. Step 05_03 examines the 2022 wet and dry pilots across three orbits and the three newer acquisitions with five matching GFM slice pairs. It uses a separate progress file so the archive can continue publishing its own status.

Step 05_03 completed nine acquisitions and 54 case-by-method sensitivity checks in 5 minutes 40 seconds for the successful run. All five 2024–2026 GFM slice pairs were assessed, with acquisition-union and per-slice precision, recall, F1, IoU and area comparisons. The 2022 VH darkness screen was the dominant measured bottleneck. Removing it increased same-sensor positive recovery from 9.85% to 39.87% but yielded 9.76–11.57 times GFM candidate area on newer shared footprints. The VH-only alternative increased recall and lowered IoU in all three newer nominal comparisons. See `outputs/reports/05_03_qc/assessment.md`. Step 05 is unfinalized and the Step 06 and Step 10 adoption hold remains in force.

## 2 December 2026 IST continuation

Step 05_04 completed a bounded independent optical availability screen of the four SAR benchmark acquisitions. Sentinel-2 SR offered no scene within ±24 hours for three events and zero usable municipal pixels in the available 2025 granules. The screen produced `outputs/reports/05_04_optical_reference_screen.csv` and its separate progress and log. It does not supply independent labels or change the adoption hold.

Step 05_02 technical archive assembly is complete. The 2 December resume reused 278 acquisition rasters and recovered the single July 2023 acquisition that failed with Earth Engine HTTP 503. A separate reconciliation verified all 279 acquisition IDs, 16,740 acquisition–ward records, ten aligned annual candidate unions, matching ward and municipal areas, and an empty failure ledger. The archive's metadata now explicitly marks its scientific status as provisional. Step 05 scientific adoption remains on hold and Steps 06 and 10 remain gated.
