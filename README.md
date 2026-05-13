# Screening 474 PFAS for risk priority exposes pervasive data gaps behind substitution policy

**Zhang J. et al.** | *Nature Sustainability* (under review)

---

## Overview

This repository contains all data and code supporting the manuscript. We audited 474 PFAS on the US EPA master list and found that 263 (56%) lack any experimental fate or toxicity data. By integrating physicochemical property predictions, a cross-validated soil-sorption model and high-throughput in vitro pathway screening, we built a two-dimensional risk-screening framework that identified **16 overlooked high-risk PFAS** absent from any current regulatory priority list.

---

## Repository structure

```
pfas-risk-screening/
├── scripts/          Python scripts for all analysis steps
├── data/
│   ├── raw/          Input data: soil Kd experiments, ToxCast matrices, EPA lists
│   └── processed/    Intermediate processed datasets (CSV)
├── results/
│   ├── tables/       Output tables organised by figure (CSV)
│   │   ├── master/
│   │   ├── figure1/
│   │   ├── figure2_sorption/
│   │   ├── figure3_toxicity/
│   │   ├── figure4_risk/
│   │   └── applicability_domain/
│   └── figures/      Final manuscript figures (PDF)
│       ├── Fig1.pdf  — Chemical space and data coverage
│       ├── Fig2.pdf  — Soil-sorption model performance and SHAP
│       ├── Fig3.pdf  — Toxicity pathway matrix
│       └── Fig4.pdf  — Two-dimensional risk matrix
└── requirements.txt
```

---

## Reproducing the analysis

### 1. Install dependencies

```bash
conda create -n pfas python=3.11
conda activate pfas
pip install -r requirements.txt
```

> RDKit is best installed via conda:
> ```bash
> conda install -c conda-forge rdkit
> ```

### 2. Run scripts in order

Each script is self-contained and reads from `data/` and writes to `results/`. The intended execution order follows the prefixes:

| Step | Script | Output |
|------|--------|--------|
| 1 | `build_initial_pfas_master.py` | PFAS inventory with data coverage labels |
| 2 | `build_pfas_descriptor_master_v1.py` | 17 RDKit molecular descriptors |
| 3 | `build_pfas_cluster_classes_v1.py` | k-medoids clustering (k=6) |
| 4 | `build_natsustain_backbone_v1.py` | Principal component space |
| 5 | `run_phase1_review_grade_no_concentration_v1.py` | Soil-sorption model (ElasticNet/SVR/RF/XGBoost) |
| 6 | `build_applicability_domain_v1.py` | AD threshold (95th-pct pairwise distance) |
| 7 | `build_exposure_potential_score_v2.py` | OPERA-based exposure scores |
| 8 | `build_toxcast_pathway_matrix_v1.py` | ToxCast pathway grouping |
| 9 | `build_toxicity_potential_score_v1.py` | Pathway-weighted toxicity scores |
| 10 | `build_risk_matrix_v1.py` | 2D risk matrix + quadrant assignment |
| 11 | `build_risk_matrix_sensitivity_v1.py` | Three sensitivity scenarios |
| 12 | `export_figure*.py` | Manuscript figures |

### 3. External data sources (not bundled)

| Dataset | Source | Access |
|---------|--------|--------|
| EPA PFAS master list | CompTox Chemicals Dashboard | https://comptox.epa.gov |
| ToxCast/Tox21 (invitroDBv4.1) | CompTox Dashboard | https://comptox.epa.gov |
| OPERA v2.9 predictions | NIEHS | https://github.com/NIEHS/OPERA |
| Soil Kd experimental data | Fabregat-Palau et al. 2021; Higgins & Luthy 2006 | See manuscript references 17–19 |

---

## Key outputs

### Overlooked high-risk PFAS (Fig. 4, Tier 1 — experimentally corroborated)

| Compound | CAS | Exposure score | Toxicity score |
|----------|-----|---------------|----------------|
| Perfluorodecanoic acid (PFDA) | 335-76-2 | High | High |
| Perfluorooctane sulfonamide (PFOSA) | 754-91-6 | High | High |
| 7:3 Fluorotelomer alcohol | 812-70-4 | High | High |
| N-ethyl perfluorooctane sulfonamide | 4151-50-2 | High | High |
| 9-Chloro-perfluorononanoic acid | 68227-73-6 | High | High |
| Perfluoro-3,6,9-trioxatridecanoic acid | 39492-88-1 | High | High |

See `results/tables/figure4_risk/figure4_overlooked_high_risk_v1.csv` for the full list of 16 compounds with evidence tiers.

---

## Data availability

Raw ToxCast/Tox21 data: [EPA CompTox Chemicals Dashboard](https://comptox.epa.gov)  
OPERA predictions: [NIEHS OPERA](https://github.com/NIEHS/OPERA)  
All processed data and code: this repository

---

## Citation

> Zhang J. et al. Screening 474 PFAS for risk priority exposes pervasive data gaps behind substitution policy. *Nature Sustainability* (under review, 2026).

---

## License

Code: MIT License  
Data: CC BY 4.0

---

## Contact

Corresponding author: **Juan Zhang**  
State Key Laboratory of Digital Medical Engineering, Southeast University, Nanjing 211189, China  
101011288@seu.edu.cn
