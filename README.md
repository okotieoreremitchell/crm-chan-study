# spe-crm-chan-study

**Title:** Coupled CRM–Chan Diagnostics Under Stress-Dependent Transmissibility and Network Backpressure

## Study Classification
Numerical and stochastic simulation study only. No physical laboratory experiments or proprietary field data are claimed.

## Units & Symbol Lock (1:1 Parity)
- Units: SPE customary oilfield units (`stb/d`, `psia`, `bbl/stb`, `day`, `USD`)
- `lambda_ij`: inter-well CRM connectivity weight (dimensionless)
- `tau_ij`: CRM time constant (`day`)
- `P_wf`: bottomhole flowing pressure (`psia`)
- `WOR`, `WOR'`: water-oil ratio (`stb/stb`) and time derivative
- `PNR`: pressure-normalized rate (`stb/d/psia`)
- `NPV`: net present value (`USD`)

## Planned Artifacts (Paper <-> Deck Parity)
- `Table 1`: Case matrix & economics
- `Fig. 1`: Synthetic failure modes (channeling, coning, mechanical leak)
- `Fig. 2`: Denoised `WOR'` vs. `lambda_ij` diagnostic matrix
- `Fig. 3`: Intervention `NPV` & misdiagnosis regret

## Planned Scripts
- `01_generate_cases.py`: Generates Cases 1–3 with documented noise seed and choke schedule.
