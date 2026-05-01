"""
Configuration settings for Orthodontic Cost Prediction project
"""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
DENTAL_DIR = DATA_DIR / "Dental"
DEMOGRAPHIC_DIR = DATA_DIR / "Demographic"
DOCUMENTATION_DIR = PROJECT_ROOT / "documentation"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"
RESULTS_DIR = OUTPUT_DIR / "results"
PROCESSED_DATA_DIR = OUTPUT_DIR / "processed_data"

# Data files
DENTAL_FILE = DENTAL_DIR / "h248b.xlsx"
PERSON_FILE = DEMOGRAPHIC_DIR / "h251.xlsx"

# Key variables
# =============================================================================
# Outcome variable
OUTCOME_VAR = "DVXP23X"  # Total orthodontic expenditure

# Orthodontic visit filter
ORTHO_FILTER_VAR = "ORTHDONX"  # Orthodontic visit indicator (1=yes, 2=no)
ORTHO_FILTER_VALUE = 1

# Merge key
MERGE_KEY = "DUPERSID"  # Person ID for merging datasets

# Payment source variables
PAYMENT_SOURCES = {
    'Self/Family': 'DVSF23X',
    'Private Insurance': 'DVPV23X',
    'Medicaid': 'DVMD23X',
    'Medicare': 'DVMR23X',
    'TRICARE': 'DVTR23X',
    'VA/CHAMPVA': 'DVVA23X',
    'Other Federal': 'DVOF23X',
    'State/Local': 'DVSL23X',
    'Workers Comp': 'DVWC23X',
    'Other Insurance': 'DVOT23X'
}

# Weighting variable
WEIGHT_VAR = "PERWT23F"  # Person-level weight for national estimates

# Variance estimation variables
VARIANCE_VARS = ["VARSTR", "VARPSU"]

# =============================================================================
# Predictor variables (to be selected from h251)
# =============================================================================

# Demographic variables
DEMOGRAPHIC_VARS = [
    'AGE23X',      # Age as of 12/31/23
    'SEX',         # Gender
    'RACETHX',     # Race/ethnicity
    'HISPANX',     # Hispanic origin
    'MARRY23X',    # Marital status
    'EDUCYR',      # Years of education
    'REGION23',    # Census region
    'MSA23'        # Metropolitan Statistical Area
]

# Insurance coverage variables
INSURANCE_VARS = [
    'INSCOV23',    # Insurance coverage status
    'PRVEV23',     # Ever had private insurance in 2023
    'MCDEV23',     # Ever had Medicaid in 2023
    'MCRЕВ23',     # Ever had Medicare in 2023
    'TRIEV23',     # Ever had TRICARE in 2023
    'UNINS23',     # Uninsured in 2023
]

# Socioeconomic variables
SOCIOECONOMIC_VARS = [
    'POVCAT23',    # Poverty category
    'POVLEV23',    # Poverty level percentage
    'FAMINC23',    # Family income
    'FTSTU23X',    # Student status
    'EMPST23',     # Employment status
]

# Geographic variables
GEOGRAPHIC_VARS = [
    'REGION23',    # Census region (NE, MW, S, W)
    'MSA23',       # MSA status
]

# Health status variables
HEALTH_STATUS_VARS = [
    'RTHLTH31',    # Self-rated health Round 3/1
    'RTHLTH42',    # Self-rated health Round 4/2
    'RTHLTH53',    # Self-rated health Round 5/3
    'PHQ242',      # PHQ-2 depression screening
    'HIBPDX',      # High blood pressure diagnosis
    'DIABDX_M18',  # Diabetes diagnosis
    'ASTHDX',      # Asthma diagnosis
]

# All predictor variables
PREDICTOR_VARS = (
    DEMOGRAPHIC_VARS + 
    INSURANCE_VARS + 
    SOCIOECONOMIC_VARS + 
    GEOGRAPHIC_VARS + 
    HEALTH_STATUS_VARS
)

# =============================================================================
# Model parameters
# =============================================================================

# Train/validation/test split
TRAIN_SIZE = 0.6
VAL_SIZE = 0.2
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Cross-validation
CV_FOLDS = 5

# Model evaluation thresholds
DOLLAR_THRESHOLD = 500  # ±$500 accuracy for patient counseling
PERCENT_THRESHOLD = 0.20  # ±20% accuracy for benefit design

# =============================================================================
# Visualization settings
# =============================================================================

FIGURE_DPI = 300
FIGURE_FORMAT = 'png'
SEABORN_STYLE = 'seaborn-v0_8-darkgrid'
COLOR_PALETTE = 'husl'

# Age groups for analysis
AGE_BINS = [0, 12, 18, 25, 35, 50, 100]
AGE_LABELS = ['0-12', '13-18', '19-25', '26-35', '36-50', '50+']

# =============================================================================
# Reserved codes in MEPS data
# =============================================================================

MEPS_MISSING_CODES = {
    -1: 'Inapplicable',
    -7: 'Refused',
    -8: 'Don\'t know',
    -15: 'Cannot be computed'
}
