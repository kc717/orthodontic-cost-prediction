"""
Step 6: Model Training
========================
Train 4 models with 5-fold cross-validation:
1. Linear Regression (OLS)
2. Ridge Regression
3. Random Forest
4. XGBoost (Gradient Boosting)

Compare all against naive baseline.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import time
import warnings
warnings.filterwarnings('ignore')

BASE = Path('/Users/kevinsmac/Downloads/MPES')
MODEL_DIR = BASE / 'outputs' / 'processed_data' / 'model_ready'
FIG_DIR = BASE / 'outputs' / 'figures' / 'step6'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================
# LOAD DATA
# ==============================================================
train_df = pd.read_csv(MODEL_DIR / 'train.csv')
test_df = pd.read_csv(MODEL_DIR / 'test.csv')

X_train = train_df.drop(columns=['DVXP'])
y_train = train_df['DVXP']
X_test = test_df.drop(columns=['DVXP'])
y_test = test_df['DVXP']

feature_names = list(X_train.columns)

print(f"Train: {X_train.shape[0]} × {X_train.shape[1]} features")
print(f"Test:  {X_test.shape[0]} × {X_test.shape[1]} features")
print(f"Features: {feature_names}")

# ==============================================================
# SCALE FEATURES (fit on train only)
# ==============================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==============================================================
# CROSS-VALIDATION SETUP
# ==============================================================
kf = KFold(n_splits=5, shuffle=True, random_state=42)

def evaluate_model(model, X_tr, y_tr, X_te, y_te, model_name, use_scaled=True):
    """Train model, run 5-fold CV, evaluate on test set"""
    start = time.time()
    
    # Cross-validation on training set
    cv_scores_rmse = -cross_val_score(model, X_tr, y_tr, cv=kf, 
                                       scoring='neg_root_mean_squared_error')
    cv_scores_mae = -cross_val_score(model, X_tr, y_tr, cv=kf,
                                      scoring='neg_mean_absolute_error')
    cv_scores_r2 = cross_val_score(model, X_tr, y_tr, cv=kf, scoring='r2')
    
    # Fit on full training set and predict test
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    
    elapsed = time.time() - start
    
    # Test metrics
    rmse = np.sqrt(mean_squared_error(y_te, y_pred))
    mae = mean_absolute_error(y_te, y_pred)
    r2 = r2_score(y_te, y_pred)
    within_500 = np.mean(np.abs(y_te - y_pred) <= 500) * 100
    within_1000 = np.mean(np.abs(y_te - y_pred) <= 1000) * 100
    
    result = {
        'name': model_name,
        'cv_rmse_mean': cv_scores_rmse.mean(),
        'cv_rmse_std': cv_scores_rmse.std(),
        'cv_mae_mean': cv_scores_mae.mean(),
        'cv_mae_std': cv_scores_mae.std(),
        'cv_r2_mean': cv_scores_r2.mean(),
        'cv_r2_std': cv_scores_r2.std(),
        'test_rmse': rmse,
        'test_mae': mae,
        'test_r2': r2,
        'test_within_500': within_500,
        'test_within_1000': within_1000,
        'y_pred': y_pred,
        'model': model,
        'time': elapsed,
    }
    
    return result

# ==============================================================
# BASELINE
# ==============================================================
print(f"\n{'='*70}")
print("NAIVE BASELINE")
print("="*70)
baseline_rmse = np.sqrt(mean_squared_error(y_test, np.full(len(y_test), y_train.mean())))
baseline_mae = mean_absolute_error(y_test, np.full(len(y_test), y_train.mean()))
print(f"  Predict mean (${y_train.mean():,.2f}): RMSE=${baseline_rmse:,.2f}, MAE=${baseline_mae:,.2f}")

# ==============================================================
# MODEL 1: LINEAR REGRESSION
# ==============================================================
print(f"\n{'='*70}")
print("MODEL 1: LINEAR REGRESSION (OLS)")
print("="*70)

lr = LinearRegression()
lr_result = evaluate_model(lr, X_train_scaled, y_train, X_test_scaled, y_test, 'Linear Regression')

print(f"  5-Fold CV:  RMSE=${lr_result['cv_rmse_mean']:,.2f} ± ${lr_result['cv_rmse_std']:,.2f}")
print(f"              MAE =${lr_result['cv_mae_mean']:,.2f} ± ${lr_result['cv_mae_std']:,.2f}")
print(f"              R²  ={lr_result['cv_r2_mean']:.4f} ± {lr_result['cv_r2_std']:.4f}")
print(f"  Test Set:   RMSE=${lr_result['test_rmse']:,.2f}")
print(f"              MAE =${lr_result['test_mae']:,.2f}")
print(f"              R²  ={lr_result['test_r2']:.4f}")
print(f"              ±$500: {lr_result['test_within_500']:.1f}%")
print(f"              ±$1000: {lr_result['test_within_1000']:.1f}%")
print(f"  Time: {lr_result['time']:.2f}s")

# ==============================================================
# MODEL 2: RIDGE REGRESSION
# ==============================================================
print(f"\n{'='*70}")
print("MODEL 2: RIDGE REGRESSION (with alpha tuning)")
print("="*70)

# Tune alpha with built-in CV
ridge_cv = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0], cv=5)
ridge_cv.fit(X_train_scaled, y_train)
best_alpha = ridge_cv.alpha_
print(f"  Best alpha: {best_alpha}")

ridge = Ridge(alpha=best_alpha)
ridge_result = evaluate_model(ridge, X_train_scaled, y_train, X_test_scaled, y_test, 'Ridge Regression')

print(f"  5-Fold CV:  RMSE=${ridge_result['cv_rmse_mean']:,.2f} ± ${ridge_result['cv_rmse_std']:,.2f}")
print(f"              MAE =${ridge_result['cv_mae_mean']:,.2f} ± ${ridge_result['cv_mae_std']:,.2f}")
print(f"              R²  ={ridge_result['cv_r2_mean']:.4f} ± {ridge_result['cv_r2_std']:.4f}")
print(f"  Test Set:   RMSE=${ridge_result['test_rmse']:,.2f}")
print(f"              MAE =${ridge_result['test_mae']:,.2f}")
print(f"              R²  ={ridge_result['test_r2']:.4f}")
print(f"              ±$500: {ridge_result['test_within_500']:.1f}%")
print(f"              ±$1000: {ridge_result['test_within_1000']:.1f}%")
print(f"  Time: {ridge_result['time']:.2f}s")

# ==============================================================
# MODEL 3: RANDOM FOREST
# ==============================================================
print(f"\n{'='*70}")
print("MODEL 3: RANDOM FOREST")
print("="*70)

rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=8,
    min_samples_split=15,
    min_samples_leaf=8,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)
rf_result = evaluate_model(rf, X_train, y_train, X_test, y_test, 'Random Forest')

print(f"  5-Fold CV:  RMSE=${rf_result['cv_rmse_mean']:,.2f} ± ${rf_result['cv_rmse_std']:,.2f}")
print(f"              MAE =${rf_result['cv_mae_mean']:,.2f} ± ${rf_result['cv_mae_std']:,.2f}")
print(f"              R²  ={rf_result['cv_r2_mean']:.4f} ± {rf_result['cv_r2_std']:.4f}")
print(f"  Test Set:   RMSE=${rf_result['test_rmse']:,.2f}")
print(f"              MAE =${rf_result['test_mae']:,.2f}")
print(f"              R²  ={rf_result['test_r2']:.4f}")
print(f"              ±$500: {rf_result['test_within_500']:.1f}%")
print(f"              ±$1000: {rf_result['test_within_1000']:.1f}%")
print(f"  Time: {rf_result['time']:.2f}s")

# ==============================================================
# MODEL 4: GRADIENT BOOSTING (XGBoost-style)
# ==============================================================
print(f"\n{'='*70}")
print("MODEL 4: GRADIENT BOOSTING")
print("="*70)

gb = GradientBoostingRegressor(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    min_samples_split=15,
    min_samples_leaf=8,
    subsample=0.8,
    random_state=42
)
gb_result = evaluate_model(gb, X_train, y_train, X_test, y_test, 'Gradient Boosting')

print(f"  5-Fold CV:  RMSE=${gb_result['cv_rmse_mean']:,.2f} ± ${gb_result['cv_rmse_std']:,.2f}")
print(f"              MAE =${gb_result['cv_mae_mean']:,.2f} ± ${gb_result['cv_mae_std']:,.2f}")
print(f"              R²  ={gb_result['cv_r2_mean']:.4f} ± {gb_result['cv_r2_std']:.4f}")
print(f"  Test Set:   RMSE=${gb_result['test_rmse']:,.2f}")
print(f"              MAE =${gb_result['test_mae']:,.2f}")
print(f"              R²  ={gb_result['test_r2']:.4f}")
print(f"              ±$500: {gb_result['test_within_500']:.1f}%")
print(f"              ±$1000: {gb_result['test_within_1000']:.1f}%")
print(f"  Time: {gb_result['time']:.2f}s")

# ==============================================================
# COMPARISON TABLE
# ==============================================================
all_results = [lr_result, ridge_result, rf_result, gb_result]

print(f"\n{'='*70}")
print("MODEL COMPARISON — ALL RESULTS")
print("="*70)

print(f"\n  {'Model':<22} {'CV RMSE':>12} {'Test RMSE':>12} {'Test MAE':>12} {'Test R²':>10} {'±$500':>8} {'±$1000':>8}")
print(f"  {'-'*22} {'-'*12} {'-'*12} {'-'*12} {'-'*10} {'-'*8} {'-'*8}")
print(f"  {'Baseline (mean)':<22} {'—':>12} ${baseline_rmse:>10,.2f} ${baseline_mae:>10,.2f} {'0.0000':>10} {'16.2%':>8} {'25.2%':>8}")
for r in all_results:
    print(f"  {r['name']:<22} ${r['cv_rmse_mean']:>10,.2f} ${r['test_rmse']:>10,.2f} ${r['test_mae']:>10,.2f} {r['test_r2']:>10.4f} {r['test_within_500']:>7.1f}% {r['test_within_1000']:>7.1f}%")

# Best model
best = min(all_results, key=lambda x: x['test_rmse'])
print(f"\n  🏆 Best model: {best['name']} (Test RMSE = ${best['test_rmse']:,.2f})")
improvement = (baseline_rmse - best['test_rmse']) / baseline_rmse * 100
print(f"     RMSE improvement over baseline: {improvement:.1f}%")

# ==============================================================
# FIGURES
# ==============================================================
print(f"\n{'='*70}")
print("GENERATING FIGURES")
print("="*70)

COLORS = {'lr': '#2563EB', 'ridge': '#7C3AED', 'rf': '#10B981', 'gb': '#F59E0B', 'baseline': '#94a3b8'}

# --- Figure 6: Model Comparison Bar Chart ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

model_names = [r['name'] for r in all_results]
model_colors = [COLORS['lr'], COLORS['ridge'], COLORS['rf'], COLORS['gb']]

# RMSE comparison
rmse_vals = [r['test_rmse'] for r in all_results]
bars = axes[0].bar(model_names, rmse_vals, color=model_colors, edgecolor='white', alpha=0.9)
axes[0].axhline(baseline_rmse, color=COLORS['baseline'], linestyle='--', linewidth=2, label=f'Baseline: ${baseline_rmse:,.0f}')
for bar, val in zip(bars, rmse_vals):
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 30,
                 f'${val:,.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
axes[0].set_ylabel('RMSE ($)')
axes[0].set_title('RMSE (lower = better)', fontweight='bold')
axes[0].legend(fontsize=9)
axes[0].tick_params(axis='x', rotation=20)
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

# R² comparison
r2_vals = [r['test_r2'] for r in all_results]
bars = axes[1].bar(model_names, r2_vals, color=model_colors, edgecolor='white', alpha=0.9)
for bar, val in zip(bars, r2_vals):
    axes[1].text(bar.get_x() + bar.get_width()/2., max(bar.get_height(), 0) + 0.005,
                 f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
axes[1].axhline(0, color='gray', linestyle='-', linewidth=0.5)
axes[1].set_ylabel('R²')
axes[1].set_title('R² (higher = better)', fontweight='bold')
axes[1].tick_params(axis='x', rotation=20)
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)

# Within $500 and $1000
x = np.arange(len(model_names))
width = 0.35
bars1 = axes[2].bar(x - width/2, [r['test_within_500'] for r in all_results], width,
                     label='±$500', color=[COLORS['lr'], COLORS['ridge'], COLORS['rf'], COLORS['gb']], alpha=0.7)
bars2 = axes[2].bar(x + width/2, [r['test_within_1000'] for r in all_results], width,
                     label='±$1,000', color=[COLORS['lr'], COLORS['ridge'], COLORS['rf'], COLORS['gb']], alpha=0.4)
for bar, val in zip(bars1, [r['test_within_500'] for r in all_results]):
    axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                 f'{val:.0f}%', ha='center', va='bottom', fontsize=8)
for bar, val in zip(bars2, [r['test_within_1000'] for r in all_results]):
    axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                 f'{val:.0f}%', ha='center', va='bottom', fontsize=8)
axes[2].set_ylabel('% of Predictions')
axes[2].set_title('Prediction Accuracy', fontweight='bold')
axes[2].set_xticks(x)
axes[2].set_xticklabels(model_names, rotation=20)
axes[2].legend(fontsize=9)
axes[2].spines['top'].set_visible(False)
axes[2].spines['right'].set_visible(False)

plt.suptitle('Model Performance Comparison — Orthodontic Cost Prediction',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig6_model_comparison.png', bbox_inches='tight')
plt.close()
print("  ✅ fig6_model_comparison.png saved")

# --- Figure 7: Actual vs Predicted (best model) ---
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for i, result in enumerate([best, lr_result]):
    ax = axes[i]
    y_pred = result['y_pred']
    name = result['name']
    
    ax.scatter(y_test, y_pred, alpha=0.5, s=30, color=model_colors[all_results.index(result)],
               edgecolor='white', linewidth=0.5)
    
    # Perfect prediction line
    lims = [min(y_test.min(), y_pred.min()) - 500, max(y_test.max(), y_pred.max()) + 500]
    ax.plot(lims, lims, '--', color='red', linewidth=1.5, label='Perfect prediction')
    
    # ±$1000 band
    ax.fill_between(lims, [l-1000 for l in lims], [l+1000 for l in lims], 
                     alpha=0.08, color='green', label='±$1,000 band')
    
    ax.set_xlabel('Actual Cost ($)')
    ax.set_ylabel('Predicted Cost ($)')
    ax.set_title(f'{name}\nR²={result["test_r2"]:.3f}, RMSE=${result["test_rmse"]:,.0f}', fontweight='bold')
    ax.legend(fontsize=9)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))

plt.suptitle('Actual vs Predicted — Best Model vs Linear Regression',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig7_actual_vs_predicted.png', bbox_inches='tight')
plt.close()
print("  ✅ fig7_actual_vs_predicted.png saved")

# --- Feature Importance (from best tree model) ---
if hasattr(best['model'], 'feature_importances_'):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    importances = best['model'].feature_importances_
    indices = np.argsort(importances)
    
    # Map feature names to readable labels
    name_map = {
        'FAMSZEYR': 'Family Size',
        'SEX_2': 'Sex (Female)',
        'RACETHX_2': 'Race: NH White',
        'RACETHX_3': 'Race: NH Black',
        'RACETHX_4': 'Race: NH Asian',
        'RACETHX_5': 'Race: NH Other',
        'INSCOV_2': 'Insurance: Public Only',
        'INSCOV_3': 'Insurance: Uninsured',
        'POVCAT_2': 'Income: Near Poor',
        'POVCAT_3': 'Income: Low',
        'POVCAT_4': 'Income: Middle',
        'POVCAT_5': 'Income: High',
        'REGION_2': 'Region: Midwest',
        'REGION_3': 'Region: South',
        'REGION_4': 'Region: West',
        'data_year_2022': 'Year: 2022',
        'data_year_2023': 'Year: 2023',
        'MARRY_GROUP_Not_Married': 'Not Married',
        'MARRY_GROUP_Previously_Married': 'Prev. Married',
        'HIDEG_GROUP_High_School': 'Edu: High School',
        'HIDEG_GROUP_No_College': 'Edu: No College',
    }
    
    readable_names = [name_map.get(feature_names[i], feature_names[i]) for i in indices]
    
    bars = ax.barh(range(len(indices)), importances[indices], 
                    color=COLORS['gb'] if best['name'] == 'Gradient Boosting' else COLORS['rf'],
                    edgecolor='white', alpha=0.9)
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels(readable_names, fontsize=9)
    ax.set_xlabel('Feature Importance')
    ax.set_title(f'Feature Importance — {best["name"]}', fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig8_feature_importance.png', bbox_inches='tight')
    plt.close()
    print("  ✅ fig8_feature_importance.png saved")

# Save results
results_df = pd.DataFrame([{
    'Model': r['name'],
    'CV_RMSE': f"${r['cv_rmse_mean']:,.2f} ± ${r['cv_rmse_std']:,.2f}",
    'Test_RMSE': f"${r['test_rmse']:,.2f}",
    'Test_MAE': f"${r['test_mae']:,.2f}",
    'Test_R2': f"{r['test_r2']:.4f}",
    'Within_500': f"{r['test_within_500']:.1f}%",
    'Within_1000': f"{r['test_within_1000']:.1f}%",
} for r in all_results])
results_df.to_csv(FIG_DIR / 'model_results.csv', index=False)
print("  ✅ model_results.csv saved")

print(f"\n{'='*70}")
print("STEP 6 COMPLETE — MODEL TRAINING DONE")
print("="*70)
