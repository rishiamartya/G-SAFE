# Error log

- Step 02 handover reports a 74.58 km² OSM boundary and HTTP 403 from OpenCity. Existing outputs use BharatAtlas.
- Step 03_01 handover reports four entirely missing ERA5-Land variables. Existing outputs combine supported ERA5-Land variables with ERA5 precipitation, surface pressure, wind and reference evapotranspiration.
- Step 04_02 legacy selection excluded orbit 150 at the 50% municipal floor. Existing outputs reported 92 insufficient-reference events. Assess common spatial support before ruling out these acquisitions.
- Sandboxed Earth Engine initialization could not resolve oauth2.googleapis.com. Requested network escalation and kept existing credentials in place.
- Local validation found a collapsed ring in the processed municipal dissolve. Step 04_02 extracts the valid polygon from an in-memory repair and retains the original source. The area agrees with the independently dissolved wards to within 0.004 m².
- Earth Engine smoke test succeeded. A subsequent Step 04_02 run stalled during Cloud API discovery and was interrupted before it touched the caches. The resumed run uses an explicit connection timeout.
- Step 04_02 resumed successfully. The final pass computes per-event intersection with pixels supported by at least three same-orbit reference acquisitions. All 30 group checkpoints completed.
- Step 05_01 calibrated the first orbit group but the direct full-grid classification response returned HTTP 400. Retried with the Earth Engine error body enabled to identify the cause.
- The 22 June 2022 ALOS-2 flood polygons covered areas east of Guwahati. Local intersection checks returned zero, so these polygons cannot serve as local validation labels.
- Earth Engine reported a user memory limit on the full-grid classification download. The pilot now requests packed masks on smaller aligned tiles and applies the connected-component filter after stitching, so components can cross tile boundaries. Synthetic validation retained a component spanning two tiles and removed isolated pixels.
- Step 05_01 tiled download succeeded for the first acquisition after moving connected-component filtering to the stitched grid.
- Step 05_01_01 quantified low same-sensor positive agreement for the June 16 pilot. The nominal rule overlapped 0.2817 of 2.8589 km² published positive area inside the mappable municipal footprint. Keep the output as a pilot while investigating detection sensitivity and obtaining suitable independent labels.
- The GMC notification, Assam Gazette mirror and ASDMA memorandum endpoints failed in direct local downloads. Cached and verified the public NESAC, NRSC and parliamentary PDFs independently. The administrative geometry and absence of a matching newer local validation layer remain recorded in DATA_INVENTORY.md.

- Step 05_03 initially stalled during two concurrent Earth Engine download URL requests sharing the same HTTP transport and raised a bad file descriptor. Stopped only that diagnostic instance and resumed with serialized Earth Engine URL requests. The separate archive and its cache were unaffected.

- The overnight Step 05_02 run checkpointed 278 acquisitions and reported HTTP 503 Earth Engine memory capacity on `20230707_A_DESCENDING_77_49324`. The 2 December 2026 resume reused the valid cached tile for that acquisition, downloaded the missing tiles with the current retry-aware loader, and validated the assembled raster on the original grid. No method or coverage rule changed.
