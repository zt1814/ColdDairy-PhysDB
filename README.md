# ColdDairy-PhysDB

**Knowledge Mining with Symbolic Physics Checks Delineates Overwinter and Freeze–Thaw Dairy Wastewater Reuse Boundaries in Inner Mongolia**

[![License: MIT](https://img.shields.io/badge/Code_License-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data_License-CC_BY_4.0-green.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-informational.svg)](requirements.txt)

Open-source dataset, deterministic 21-rule symbolic physics verification engine, modeling pipelines, and reproducibility files supporting our *Water Research* submission (Zhang, T., Zhang, M., & Zhang, Y., Tongji University).

> **Copyright & Privacy Notice:** No copyrighted full-text journal PDFs, parsed full-text articles, internal SQLite indexes, or model weights are included in this repository. Only structured numeric records extracted into schema tables, figure source CSVs, verification scripts, and locked protocol files are released. Prospective facility configurations are anonymized as **Archetype I, Archetype II, and Archetype III** (*prospective engineering design archetypes containing zero field observations*, excluded from all validation metrics).

---

## Repository Structure

```text
ColdDairy-PhysDB/
├── README.md
├── LICENSE
├── requirements.txt
├── reproduce_key_results.py          # One-command integrity & 120-fault benchmark verifier
├── protocol/
│   ├── PREREG.md                     # Byte-exact locked protocol (SHA-256: 66cf2ee6...)
│   └── prereg_shap_signs.csv         # Byte-exact expected SHAP signs (SHA-256: e5713871...)
├── data/
│   ├── ColdDairy_PhysDB_v1_clean.csv         # 1,690 clean records (59.28% retention)
│   ├── ColdDairy_PhysDB_v1_quarantine.csv    # 1,161 quarantined records w/ rule tags
│   ├── external_validation_45pts.csv         # 45 real observations from 16 independent papers
│   ├── param_provenance_archetypes.csv       # Full parameter ledger (Archetypes I–III)
│   ├── published_key_anchors.json            # Summary anchors reported in the manuscript
│   └── figure_source_data/                   # Source CSVs for Fig. 1–6 and Tables 1–2
├── src/
│   ├── schema/                       # Three-layer Guided-JSON schema definitions (U1–U7)
│   ├── physics_qc/                   # SI standardization (S1–S8) & 21-rule symbolic engine
│   ├── evaluation/                   # 120-case synthetic fault-injection benchmark
│   ├── modeling/                     # Split 1–4 grouped CV, hybrid models & TreeSHAP audit
│   └── scenarios/                    # Gaussian Copula–Sobol, heat balance & AR6 GHG model
└── figures/                          # Matplotlib plotting scripts for Fig. 2–6
```

---

## Quick Start

Install dependencies (CPU only, runs in seconds):

```bash
pip install -r requirements.txt
python reproduce_key_results.py
```

### Verify Locked Protocol Checksums

On Linux / macOS:

```bash
sha256sum protocol/PREREG.md protocol/prereg_shap_signs.csv
```

On Windows PowerShell:

```powershell
Get-FileHash protocol/PREREG.md, protocol/prereg_shap_signs.csv -Algorithm SHA256
```

Expected SHA-256 prefixes:
- `protocol/PREREG.md`: `66cf2ee628377b9b9d4c084b5952ad6c4a43aa435d767e0e0e8ce2a6d48905cf`
- `protocol/prereg_shap_signs.csv`: `e571387178138a8a48fd69606f089440cc6931c605ce26c6e3ae99ce28b8e895`

---

## Key Summary Statistics

- **Corpus scope:** 742 bilingual peer-reviewed papers (662 EN, 80 ZH), 2,108 structured tables, 2,851 process records across 7 sequential units.
- **Symbolic verification:** 100.0% recall and 0.0% FPR across 120 synthetic fault injections (`Youden's J = 1.000`); 27.01% physical/chemical flag rate (40.72% total including verbatim provenance), retaining 1,690 Clean-DB records.
- **Empirical gap:** Only 0.11% (3/2,851) of published records jointly capture water temperatures < 10 °C and TDS ≥ 3,000 mg L⁻¹; Chinese engineering studies increase cold-region clean coverage by +96.4%.
- **Validation diagnostics:** Random record splitting inflated ML `R²` by +0.34 to +0.52 vs. publication-grouped CV (Arrhenius baseline: +0.06 pp). H1 Split 2 outcome: `p = 0.191` (*inconclusive*). H2 < 10 °C extrapolation: *unestimable* (`n = 0`).
- **Agronomic & GHG boundaries:** Spring freeze–thaw cuts the median flood critical TDS/TN ratio by −41.5% (9.024 to 5.281; paired draw-wise median contraction −40.9% across 10,000 Copula realizations), while drip fertigation buffers the median limit to 9.952 (−40.6% marginal; paired −40.7%). Integrated heated AD + covered storage + drip/SRB desalination delivers a paired median net abatement of 19.82 kg CO₂-eq m⁻³ (70.4%; marginal medians 28.01 to 8.17).
- **TreeSHAP physical sign concordance (7 locked expectations):** `M-mono` 71.4% (5/7 strict; 5/6 active with variance), `M-xgb` 57.1% (4/7; 4/5 active), `M-hyb` 42.9% (3/7; 3/4 active).
- **External validation:** 95.6% (43/45) empirical 90% prediction-interval coverage across 16 independent peer-reviewed engineering studies (`data/external_validation_45pts.csv`).

---

## Licensing

- **Source code (`src/`, `figures/`, `reproduce_key_results.py`):** [MIT License](LICENSE).
- **Structured data tables (`data/`):** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Contact & Funding

Corresponding author: **Yalei Zhang**, State Key Laboratory of Pollution Control and Resource Reuse, College of Environmental Science and Engineering, Tongji University, Shanghai 200092, China (`zhangyalei@tongji.edu.cn`).  
Supported by the Inner Mongolia Autonomous Region Science and Technology Major Demonstration Project (Grant No. 2025ZDSF0027, Sub-project No. 2025ZDSF0027-05-01).
