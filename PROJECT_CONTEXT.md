# FloodWatch Guwahati

Build an interactive urban flood decision-support platform with Live Surveillance, Monsoon Time Machine and Spatial Analytics modules. Historical analysis covers 2017–2026, with June–September monsoons and January–April radar references. The provisional 2022 municipal boundary has 60 wards and spans 176.06 km². The 5 km buffer extends the study area to 565.50 km². Use EPSG:4326 for interchange, EPSG:32646 for projected processing and Asia/Kolkata for local reporting.

Match Sentinel-1 acquisitions to same-year, same-direction, same-relative-orbit references. Track valid observations separately from detected flood extent. Downstream recurrence uses observed-pixel denominators. Model susceptibility with Random Forest and spatial block validation, with temporal holdout where feasible. Report present-day infrastructure exposure separately from dated infrastructure evidence.

The handover cites Roy & Roy (2026) for study-area context and the conditioning factors. The cited PDF was absent from the inspected workspace.

The historical module currently exposes research-stage SAR water-change candidates with a radar-observed and a mappable mask. Urban flood susceptibility estimates are a future, separate inference product. The Step 05 archive adoption gate governs whether candidate rasters may inform recurrence or training labels. Shared-scene Sentinel-1 products support algorithm agreement checks with explicit eligibility masks and cannot establish independent detection accuracy.
