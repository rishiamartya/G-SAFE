# Historical flood detection quality control

## Adoption decision

Step 05 remains open. The archive is a provisional collection of Sentinel-1 open-water candidates. Recurrence and susceptibility-label use remain gated. Shallow street flooding, inundated vegetation, layover, shadow and building–water double bounce can all weaken or reverse the response expected from open water. An intensity-only map lacks a reliable urban absence label.

## Reproduction of the June 2022 discrepancy

The cached nominal candidate raster recovered 2,817 of 28,589 published MBRSC flood-positive pixels in the mappable municipality on 16 June 2022 (9.85%). All 30,508 published municipal positives had radar coverage and at least three references. Terrain and static permanent-water screens together left 28,589 positives, or 93.71%. Removing eight-pixel connected-component filtering recovered 3,179 of those 28,589 pixels (11.12%). One-cell cardinal shifts on the 10 m grid yielded 9.18–10.13% recovery, using the common mappable footprint for each shift. Neither small registration shifts nor patch filtering explain the low recovery by themselves.

The Sentinel Asia publication matches the 16 June acquisition date. The published polygons are positive-only. Exact scene time, surveyed negatives and an independent sensor reference are unavailable for that benchmark.

## Bounded comparison

Three newer acquisitions have five verified GFM slice pairs with exact Sentinel-1 source-time matches. The diagnostic evaluates each slice and its acquisition union, along with the 2022 wet and withheld dry acquisitions across orbits 41, 77 and 150. GFM labels are categorical and evaluated on a 20 m sample after nearest-neighbour alignment, using only common eligible areas. The MBRSC check stays at 10 m and only estimates positive recovery. Zero-denominator scores remain undefined. GFM and MBRSC are shared-sensor comparisons.

The fixed test values are 0.75, 1.5 and 2.25 dB below the same-year, same-orbit dry-reference 10th percentile. The existing rule requires both VV and VH to pass the change and local persistent-water darkness tests. The alternative uses VH alone with the same observed-support, water, terrain and eight-pixel screens. It tests the cost of requiring a matching VV response while keeping the rule anchored in change detection and observed local water backscatter. The margins are sensitivity settings, with no fitting against any of the comparison labels. The dry controls measure apparent candidate detections and have no confirmed negative labels. Per-reference rainfall is a contextual check, with no proof of dry ground conditions.

- [Same-orbit reference-change approach](https://onlinelibrary.wiley.com/doi/10.1111/jfr3.12303)
- [Guwahati SAR polarization study](https://onlinelibrary.wiley.com/doi/full/10.1111/jfr3.70186)
- [GFM product and exclusion definitions](https://extwiki.eodc.eu/GFM/PUM/Products)
- [Urban radar backscatter and coherence](https://repositum.tuwien.ac.at/bitstream/20.500.12708/91419/1/Zhao-2022-IEEE%20Transactions%20on%20Geoscience%20and%20Remote%20Sensing-vor.pdf)

## Results across the five newer GFM slices

The table shows the union of matched eligible slices per acquisition. The detailed agreement CSV contains each slice, all six threshold scenarios, and four 10 m registration perturbations for the nominal dual-pol rule. Each event comparison covers about 36.5–36.7 km² of the municipality. Agreement outside those shared footprints remains unassessed.

| Year | 1.5 dB method | Precision | Recall | F1 | IoU/CSI | Candidate to GFM positive area |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2024 | VV and VH | 0.124 | 0.638 | 0.207 | 0.116 | 5.16× |
| 2024 | VH only | 0.054 | 0.707 | 0.100 | 0.052 | 13.17× |
| 2025 | VV and VH | 0.036 | 0.202 | 0.060 | 0.031 | 5.68× |
| 2025 | VH only | 0.033 | 0.223 | 0.057 | 0.029 | 6.80× |
| 2026 | VV and VH | 0.021 | 0.106 | 0.036 | 0.018 | 4.98× |
| 2026 | VH only | 0.019 | 0.112 | 0.033 | 0.017 | 5.77× |

VH-only increased nominal recall in all three matched acquisitions, with lower precision and IoU each time. The dual-pol rule itself flagged about five times the GFM positive area on the common support. Given the small reference-positive areas and shared source imagery, this difference is evidence of cross-product disagreement. One 2025 slice had no eligible positives, so recall is undefined there.

## Main cause of the 2022 omission

Among the 28,589 mappable MBRSC positives, 17,616 (61.6%) passed the 1.5 dB VH-change screen, while 3,550 (12.4%) passed the VH darkness screen by itself. VV darkness admitted 13,837 (48.4%). The actual water-derived VH cutoff was −26.19 dB. This makes the absolute VH darkness screen the largest measured bottleneck in this case. The steep-or-missing terrain screen intersected 1,917 published positives and the permanent-water screen only three, with one overlap. Changing the relative margin alone left nominal-family recovery between 9.50% and 10.16%. Nominal VH-only recovery was 10.70%, and even the loose VH-only setting reached only 10.93%.

The June 2022 case used ten January–April orbit-41 references. ERA5 72-hour rainfall before those acquisitions had a median of 2.6 mm and a maximum of 20.1 mm, compared with 90.7 mm before the monsoon acquisition. Seasonal surface changes and wet reference dates can change the background backscatter. The rainfall separation and three-reference screen establish the intended baseline context. They cannot establish actual dry soil or stable urban scattering, and this bounded trial held the baseline reference selection fixed.

### Removing just the VH darkness screen

A one-factor ablation from the cached diagnostic rasters retained the VV darkness screen, both 1.5 dB change tests and all spatial screens. It increased 2022 MBRSC positive recovery to 39.87%. Across the three newer acquisitions it also increased recall, with IoU improving in two events and falling in 2024. Its mapped positive area was 9.76–11.57 times GFM's on shared support. This supports the darkness screen diagnosis and reveals a large coverage trade-off. The ablation provides no basis to replace the operating rule or infer accuracy.

The justified use of the current method is limited to provisional open-water candidate mapping with explicit coverage masks. The tested methods leave archive adoption on hold. Flood susceptibility is a separate, modelled inference and will require suitable training and validation information.

## Limits of inference

The FloodWatch slope screen uses SRTM terrain and the water screen uses JRC persistent water. GFM also applies its own land-cover, shadow, hydrological and reference-water criteria. Its seasonal reference water can be encoded as a non-flood pixel. The downloaded flood and exclusion pairs cannot isolate how much of the area disagreement comes from those different water definitions. The FloodWatch terrain screen is a slope proxy and does not model acquisition-specific layover or building geometry. The newer pixel benchmarks cover orbits 41 and 77, while the orbit-150 assessment relies on the representative wet and dry candidate-area sensitivity checks.

## Dry holdout check

| Orbit | Dual-pol candidate km² | VH-only candidate km² |
| --- | ---: | ---: |
| 41 | 0.0059 | 0.0437 |
| 77 | 0.0000 | 0.0086 |
| 150 | 0.0070 | 0.0314 |

Nine acquisition checks and 54 case-by-method sensitivity results completed. The successful diagnostic pass took about 5 minutes 40 seconds.

### Independent optical availability, 2 December 2026

Step 05_04 found no usable Sentinel-2 municipal pixels within ±24 hours of the four SAR benchmark starts. Three cases had no matching Sentinel-2 SR granule. Both intersecting 2025 granules were about 19 hours earlier with zero usable municipal coverage under the SCL screen. This check supplies no independent flood labels. See `outputs/reports/05_04_optical_reference_screen.csv`. [Sentinel-2 SR catalog](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED)
