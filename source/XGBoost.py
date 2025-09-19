# -*- coding: utf-8 -*-
"""
XGBoost for soil erosion prediction - Bao gồm TWI
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import os
import shap

# Thiết lập đường dẫn
input_csv = r"D:\CVDHDTVTVGIS\data\final3.csv"
output_dir = r"D:\CVDHDTVTVGIS\output\XGBoost"

# Tạo thư mục output nếu chưa tồn tại
os.makedirs(output_dir, exist_ok=True)

# 1. Đọc dữ liệu từ file CSV
data = pd.read_csv(input_csv)
print("Dữ liệu đã được đọc thành công!")
print(f"Số lượng mẫu: {len(data)}")

# 2. Chuẩn bị dữ liệu cho mô hình (bao gồm TWI)
features = ['C', 'K', 'LS', 'P', 'R', 'roads_dis', 'river_dis', 'NDVI', 'EVI']
X = data[features]
y = data['soil_loss']

# 3. Chia dữ liệu thành tập train và test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print(f"\nKích thước tập train: {X_train.shape}")
print(f"Kích thước tập test: {X_test.shape}")

# 4. Xây dựng mô hình XGBoost
model = xgb.XGBRegressor(
    n_estimators=100,
    max_depth=2,
    learning_rate=0.06,
    subsample=0.7,
    colsample_bytree=0.7,
    random_state=42,
    objective='reg:squarederror'
)

model.fit(X_train, y_train)

# 5. Đánh giá mô hình
y_pred = model.predict(X_test)

# Tính các chỉ số đánh giá
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

metrics_df = pd.DataFrame({
    'Metric': ['R-squared (R²)', 'RMSE', 'MAE'],
    'Value': [r2, rmse, mae]
})

print("\nĐánh giá mô hình:")
print(metrics_df)

# 6. Lưu các chỉ số đánh giá
metrics_df.to_csv(os.path.join(output_dir, 'model_metrics.csv'), index=False)
print("\nĐã lưu các chỉ số đánh giá vào file CSV")

# 7. Feature importance
feature_importance = pd.DataFrame({
    'Feature': features,
    'Importance': model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\nFeature Importance:")
print(feature_importance)

# Lưu feature importance
feature_importance.to_csv(os.path.join(output_dir, 'feature_importance.csv'), index=False)
print("Đã lưu feature importance vào file CSV")

# 8. SHAP values (Giải thích mô hình)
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

# 9. Lưu kết quả actual vs predicted và residuals
results_df = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_pred,
    'Residuals': y_test - y_pred
})
results_df.to_csv(os.path.join(output_dir, 'actual_vs_predicted_with_residuals.csv'), index=False)
print("Đã lưu kết quả actual vs predicted và residuals vào file CSV")

# 10. Dự đoán soil_loss cho toàn bộ dữ liệu
data['predicted_soil_loss'] = model.predict(X)

# Lưu kết quả dự đoán
output_csv = os.path.join(output_dir, 'predicted_soil_loss.csv')
data.to_csv(output_csv, index=False)
print(f"\nĐã lưu kết quả dự đoán vào file: {output_csv}")

# 11. Tạo và lưu biểu đồ đánh giá mô hình
plt.figure(figsize=(12, 10))

# Biểu đồ Actual vs Predicted
plt.subplot(2, 2, 1)
sns.scatterplot(x='Actual', y='Predicted', data=results_df, alpha=0.6)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
plt.xlabel('Giá trị thực tế')
plt.ylabel('Giá trị dự đoán')
plt.title(f'Actual vs Predicted\nR² = {r2:.2f}')

# Biểu đồ Residuals
plt.subplot(2, 2, 2)
sns.scatterplot(x='Predicted', y='Residuals', data=results_df, alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Giá trị dự đoán')
plt.ylabel('Residuals')
plt.title('Biểu đồ Residuals')

# Biểu đồ phân phối Residuals
plt.subplot(2, 2, 3)
sns.histplot(results_df['Residuals'], kde=True, bins=30)
plt.xlabel('Residuals')
plt.ylabel('Tần suất')
plt.title('Phân phối Residuals')

# Biểu đồ feature importance
plt.subplot(2, 2, 4)
sns.barplot(x='Importance', y='Feature', data=feature_importance, palette='viridis')
plt.title('Feature Importance (XGBoost)')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'model_evaluation_plots.png'), dpi=300, bbox_inches='tight')
plt.close()
print("Đã lưu biểu đồ đánh giá mô hình tổng hợp")

print("\nQUÁ TRÌNH HOÀN TẤT!")