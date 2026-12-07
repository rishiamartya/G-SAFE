# FloodWatch Guwahati development instructions

Read PROJECT_CONTEXT.md, PROJECT_PROGRESS.md, ROADMAP.md, ERROR_LOG.md and DATA_INVENTORY.md at the start of each session and reconcile them with the workspace. Work in the existing project and use .venv/bin/python. Preserve raw files, existing valid work and source provenance.

Keep independently rerunnable, numbered processing scripts inside scripts/. Display the step number, progress, validation, failures and completion in the terminal. Cache validated results, checkpoint expensive work, and resume interrupted processing. Execute and validate each step before starting the next. Update project memory after each validated step, significant methodological change or error. Automate data acquisition where practical, protect credentials and keep chart and map titles free of figure numbers.

Keep coverage and missingness explicit. Preserve native resolution and document resampling, source, units, temporal coverage and limitations. Use spatial and temporal validation to prevent leakage. Distinguish satellite observations, susceptibility and forecast risk. Describe scenarios as indicative unless supported by a validated hydraulic model. Build the analytical backend before dashboard design.

## Live execution and progress

Use `.venv/bin/python -u scripts/<script_name>.py` for numbered processing, with immediately flushed output. Use tqdm for measurable acquisition, raster, Earth Engine, API, yearly, geospatial, feature-engineering, training, SHAP and exposure tasks. Provide completed and total work, remaining work, elapsed time, estimated remaining time, speed, step and task, and relevant dataset, acquisition and year. Track successful, failed, cached and retry counts. Report status and elapsed time for work with unknown totals. Use nested progress bars when helpful and avoid terminal clutter.

Use `modules/progress.py` to write timestamped logs under `outputs/logs/` and atomically update `outputs/progress.json` at processing checkpoints. Include step, substep, task, status, start and update timestamps, counters, percentage, elapsed time, estimate, current dataset and latest error. Follow the active log in the VS Code terminal when the execution interface cannot show it. Keep one processing instance for a given step and preserve valid checkpoints. After validation, document generated files, duration, results, issues, the next step and overall validated milestones.

## Dataset currency

Check for newer authoritative boundaries, flood products, land cover, population, buildings, roads and drainage when each processing stage needs them. Prioritize suitable 2024–2026 flood references, record acquisition and publication dates separately, and verify coverage, native resolution, licensing and permissible reuse. Preserve historical and latest-available datasets with separate provenance. Record why an older or less complete source is retained. Continue candidate processing with documented limitations when independent validation data are unavailable.

Keep historical SAR archive products provisional while `outputs/reports/05_adoption_gate.json` holds adoption. Step 06 and Step 10 must require recorded approval of the detection method before reading those outputs as analytical inputs.
