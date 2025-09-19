# -*- coding: utf-8 -*-
"""
XGBoost for soil erosion prediction - Phiên bản cải thiện tránh overfitting
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import os
import shap
from sklearn.inspection import permutation_importance

# Thiết lập đường dẫn
input_csv = r"D:\CVDHDTVTVGIS\data\final3.csv"
output_dir = r"D:\CVDHDTVTVGIS\output\XGBoost"

# Tạo thư mục output nếu chưa tồn tại
os.makedirs(output_dir, exist_ok=True)

# 1. Đọc dữ liệu từ file CSV
data = pd.read_csv(input_csv)
print("Dữ liệu đã được đọc thành công!")
print(f"Số lượng mẫu: {len(data)}")

# 2. Chuẩn bị dữ liệu cho mô hình (KHÔNG dùng TWI)
features = ['C', 'K', 'LS', 'P', 'R', 'roads_dis', 'river_dis', 'NDVI', 'EVI']  # Đã loại bỏ TWI
X = data[features]
y = data['soil_loss']

# 3. Chuẩn hóa dữ liệu
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=features)

# 4. Chia dữ liệu thành tập train và test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
print(f"\nKích thước tập train: {X_train.shape}")
print(f"Kích thước tập test: {X_test.shape}")

# 5. Xây dựng mô hình XGBoost với các biện pháp tránh overfitting
model = xgb.XGBRegressor(
    n_estimators=80,           # Giảm số cây
    max_depth=4,               # Giới hạn độ sâu
    learning_rate=0.05,        # Tốc độ học nhỏ hơn
    subsample=0.7,             # Chỉ sử dụng 70% mẫu cho mỗi cây
    colsample_bytree=0.7,      # Chỉ sử dụng 70% feature cho mỗi cây
    gamma=0.1,                 # Tăng regularization
    reg_alpha=0.1,             # L1 regularization
    reg_lambda=0.1,            # L2 regularization
    random_state=42,
    objective='reg:squarederror',
    model = xgb.XGBRegressor(
    n_estimators=80,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.7,
    colsample_bytree=0.7,
    gamma=0.1,
    reg_alpha=0.1,
    reg_lambda=0.1,
    random_state=42,
    objective='reg:squarederror'
)
)

# 6. Đánh giá chéo (cross-validation)
cv = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='neg_mean_squared_error')
print(f"\nCross-validation RMSE: {np.sqrt(-cv_scores).mean():.2f} ± {np.sqrt(-cv_scores).std():.2f}")

# 7. Huấn luyện mô hình với early stopping
model.fit(X_train, y_train, 
          eval_set=[(X_test, y_test)],
          verbose=False)

# 8. Đánh giá mô hình
y_pred = model.predict(X_test)

# Tính các chỉ số đánh giá
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

metrics_df = pd.DataFrame({
    'Metric': ['R-squared (R²)', 'RMSE', 'MAE'],
    'Value': [r2, rmse, mae]
})

print("\nĐánh giá mô hình trên test set:")
print(metrics_df)

# 9. Lưu các chỉ số đánh giá
metrics_df.to_csv(os.path.join(output_dir, 'model_metrics.csv'), index=False)
print("\nĐã lưu các chỉ số đánh giá vào file CSV")

# 10. Feature importance (sử dụng permutation importance để đáng tin cậy hơn)
result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
perm_importance = pd.DataFrame({
    'Feature': features,
    'Importance': result.importances_mean,
    'Std': result.importances_std
}).sort_values(by='Importance', ascending=False)

print("\nPermutation Importance (đáng tin cậy hơn):")
print(perm_importance)

# Lưu feature importance
perm_importance.to_csv(os.path.join(output_dir, 'permutation_importance.csv'), index=False)
print("Đã lưu permutation importance vào file CSV")

# 11. SHAP values (Giải thích mô hình)
explainer = shap.Explainer(model)
shap_values = explainer(X_train)

# Lưu biểu đồ SHAP summary
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_train, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'shap_feature_importance.png'), dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_train, show=False)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'shap_summary_plot.png'), dpi=300, bbox_inches='tight')
plt.close()
print("Đã lưu biểu đồ SHAP values")

# 12. Lưu kết quả actual vs predicted và residuals
results_df = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_pred,
    'Residuals': y_test - y_pred
})
results_df.to_csv(os.path.join(output_dir, 'actual_vs_predicted_with_residuals.csv'), index=False)
print("Đã lưu kết quả actual vs predicted và residuals vào file CSV")

# 13. Dự đoán soil_loss cho toàn bộ dữ liệu
data['predicted_soil_loss'] = model.predict(X_scaled)

# Lưu kết quả dự đoán
output_csv = os.path.join(output_dir, 'predicted_soil_loss.csv')
data.to_csv(output_csv, index=False)
print(f"\nĐã lưu kết quả dự đoán vào file: {output_csv}")

# 14. Tạo và lưu biểu đồ đánh giá mô hình
plt.figure(figsize=(14, 12))

# Biểu đồ Actual vs Predicted
plt.subplot(2, 2, 1)
sns.regplot(x='Actual', y='Predicted', data=results_df, scatter_kws={'alpha':0.4})
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
plt.xlabel('Giá trị thực tế (tấn/ha/năm)')
plt.ylabel('Giá trị dự đoán (tấn/ha/năm)')
plt.title(f'Actual vs Predicted\nR² = {r2:.2f}, RMSE = {rmse:.2f}')

# Biểu đồ Residuals
plt.subplot(2, 2, 2)
sns.scatterplot(x='Predicted', y='Residuals', data=results_df, alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Giá trị dự đoán (tấn/ha/năm)')
plt.ylabel('Sai số (Residuals)')
plt.title('Phân bố sai số')

# Biểu đồ phân phối Residuals
plt.subplot(2, 2, 3)
sns.histplot(results_df['Residuals'], kde=True, bins=30)
plt.xlabel('Sai số (Residuals)')
plt.ylabel('Tần suất')
plt.title('Phân phối sai số')

# Biểu đồ feature importance
plt.subplot(2, 2, 4)
sns.barplot(x='Importance', y='Feature', data=perm_importance, palette='viridis', xerr=perm_importance['Std'])
plt.title('Permutation Importance (độ quan trọng đặc trưng)')
plt.xlabel('Mức độ quan trọng')
plt.ylabel('Đặc trưng')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'comprehensive_model_evaluation.png'), dpi=300, bbox_inches='tight')
plt.close()
print("Đã lưu biểu đồ đánh giá mô hình tổng hợp")

# 15. Learning curve
eval_results = model.evals_result()
plt.figure(figsize=(10, 6))
plt.plot(eval_results['validation_0']['rmse'], label='Test RMSE')
plt.xlabel('Số vòng lặp')
plt.ylabel('RMSE')
plt.title('Learning Curve')
plt.legend()
plt.savefig(os.path.join(output_dir, 'learning_curve.png'), dpi=300, bbox_inches='tight')
plt.close()

print("\nQUÁ TRÌNH HOÀN TẤT!")