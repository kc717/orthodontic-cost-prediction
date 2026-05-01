# Feature Metadata — Stem Patients Multi-Year Dataset

Reference guide for all columns in `stem_patients_multiyear.csv` (552 patients, 2021-2023).

---

## Identifier

| Column | Description |
|--------|-------------|
| `DUPERSID` | Unique person ID assigned by MEPS. Links dental visits to person demographics. |

---

## Target Variable (What We're Predicting)

| Column | Description | Range |
|--------|-------------|-------|
| `DVXP` | **Total orthodontic expenditure** — sum of ALL payment sources for this person's stem visit(s). This is the full treatment cost. | $0 – $17,000 |

## Payment Breakdown (NOT used as predictors — target leakage)

| Column | Description | Notes |
|--------|-------------|-------|
| `DVSF` | Self/family out-of-pocket payment | 61.8% of total on average |
| `DVPV` | Private insurance payment | 54.2% of patients have $0 (insurance didn't pay) |

---

## Predictor Variables

### Demographics

| Column | Description | Codes | Distribution |
|--------|-------------|-------|-------------|
| `AGE` | Patient age (continuous) | 6 – 81 | Median=15, 65.4% are under 18 |
| `SEX` | Biological sex | 1=Male (41.1%), 2=Female (58.9%) | — |
| `RACETHX` | Race/Ethnicity | 1=Hispanic (18.7%), 2=NH White (59.4%), 3=NH Black (10.1%), 4=NH Asian (6.9%), 5=NH Other/Multiple (4.9%) | — |

### Insurance & Income

| Column | Description | Codes | Distribution |
|--------|-------------|-------|-------------|
| `INSCOV` | Insurance coverage type | 1=Any Private (81.0%), 2=Public Only (17.6%), 3=Uninsured (1.4%) | — |
| `POVCAT` | Poverty category (FPL = Federal Poverty Level) | 1=Poor <100% FPL (8.2%), 2=Near Poor 100-124% (2.7%), 3=Low Income 125-199% (9.4%), 4=Middle 200-399% (24.8%), 5=High ≥400% (54.9%) | — |
| `POVLEV` | Poverty level as % of FPL (continuous) | 0 – 2,465% | More granular than POVCAT. **Drop one to avoid multicollinearity.** |

### Geographic

| Column | Description | Codes |
|--------|-------------|-------|
| `REGION` | Census region | 1=Northeast (17.2%), 2=Midwest (20.3%), 3=South (34.2%), 4=West (28.3%) |

### Family / Social

| Column | Description | Codes |
|--------|-------------|-------|
| `MARRY` | Marital status | 1=Married (15.2%), 2=Widowed (0.9%), 3=Divorced (3.3%), 4=Separated (0.5%), 5=Never Married (27.7%), 6=Under 16 (52.4%) |

### Education

| Column | Description | Codes |
|--------|-------------|-------|
| `EDUCYR` | Years of education completed (continuous) | -8 to 17. **⚠️ Contains 2 special codes (-1, -8). 65% are children — value reflects current grade, not completed education.** |
| `HIDEG` | Highest degree earned | 1=No degree (6.5%), 2=GED (0.4%), 3=HS Diploma (9.6%), 4=Bachelor's (11.2%), 5=Master's (5.4%), 6=Doctorate (2.0%), 7=Other (3.6%), 8=Under 16/N/A (61.1%) |

### Survey / Administrative

| Column | Description | Notes |
|--------|-------------|-------|
| `data_year` | Survey year | 2021 (40.2%), 2022 (32.8%), 2023 (27.0%) |
| `PERWT` | Person-level survey weight | Used for nationally representative estimates, NOT for predictive modeling |

---

## ⚠️ Data Issues Found

| Issue | Details | Action |
|-------|---------|--------|
| `EDUCYR` has special codes | -1 (1 patient), -8 (1 patient) | Replace with NaN, then decide: impute or use HIDEG instead |
| `HIDEG` has special code | -8 (1 patient) | Replace with NaN |
| `MARRY` = 6 for 52.4% | "Under 16" — children don't have marital status | This IS valid data, just means most patients are kids |
| `HIDEG` = 8 for 61.1% | "Under 16/Inapplicable" — kids don't have degrees | Same — valid, reflects that orthodontics is mostly for children |
| 1 patient with $0 cost | DVXP = 0 | Investigate or drop — stem visits should have payment |
