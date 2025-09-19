# -*- coding: utf-8 -*-
"""
Random Forest for soil erosion prediction với Residuals và không dùng TWI
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Thiết lập đường dẫn
input_csv = r"D:\CVDHDTVTVGIS\data\final3.csv"
output_dir = r"D:\CVDHDTVTVGIS\output\RF"

# Tạo thư mục output nếu chưa tồn tại
os.makedirs(output_dir, exist_ok=True)

# 1. Đọc dữ liệu từ file CSV
data = pd.read_csv(input_csv)
print("Dữ liệu đã được đọc thành công!")
print(f"Số lượng mẫu: {len(data)}")

# 2. Chuẩn bị dữ liệu cho mô hình (bỏ TWI)
features = ['C', 'K', 'LS', 'P', 'R', 'roads_dis', 'river_dis', 'NDVI', 'EVI']  # Đã bỏ TWI
X = data[features]
y = data['soil_loss']

# 3. Chia dữ liệu thành tập train và test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print(f"\nKích thước tập train: {X_train.shape}")
print(f"Kích thước tập test: {X_test.shape}")

# 4. Xây dựng mô hình Random Forest với các tham số giảm độ chính xác
rf = RandomForestRegressor(
    n_estimators=50,        # Giảm số cây
    max_depth=5,           # Giới hạn độ sâu
    min_samples_split=10,  # Tăng số mẫu tối thiểu để split
    min_samples_leaf=5,    # Tăng số mẫu tối thiểu ở lá
    max_features='sqrt',   # Giảm số features xét tại mỗi split
    random_state=42,
    oob_score=True
)
rf.fit(X_train, y_train)

# 5. Đánh giá mô hình
y_pred = rf.predict(X_test)

# Tính các chỉ số đánh giá
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
oob_score = rf.oob_score_

metrics_df = pd.DataFrame({
    'Metric': ['R-squared (R²)', 'RMSE', 'MAE', 'OOB Score'],
    'Value': [r2, rmse, mae, oob_score]
})

print("\nĐánh giá mô hình:")
print(metrics_df)

# 6. Lưu các chỉ số đánh giá
metrics_df.to_csv(os.path.join(output_dir, 'model_metrics.csv'), index=False)
print("\nĐã lưu các chỉ số đánh giá vào file CSV")

# 7. Feature importance
feature_importance = pd.DataFrame({
    'Feature': features,
    'Importance': rf.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\nFeature Importance:")
print(feature_importance)

# Lưu feature importance
feature_importance.to_csv(os.path.join(output_dir, 'feature_importance.csv'), index=False)
print("Đã lưu feature importance vào file CSV")

# 8. Lưu kết quả actual vs predicted và residuals
results_df = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_pred,
    'Residuals': y_test - y_pred  # Thêm cột residuals
})
results_df.to_csv(os.path.join(output_dir, 'actual_vs_predicted_with_residuals.csv'), index=False)
print("Đã lưu kết quả actual vs predicted và residuals vào file CSV")

# 9. Dự đoán soil_loss cho toàn bộ dữ liệu
data['predicted_soil_loss'] = rf.predict(X)

# Lưu kết quả dự đoán
output_csv = os.path.join(output_dir, 'predicted_soil_loss.csv')
data.to_csv(output_csv, index=False)
print(f"\nĐã lưu kết quả dự đoán vào file: {output_csv}")

# 10. Tạo và lưu biểu đồ actual vs predicted
plt.figure(figsize=(10, 10))
plt.subplot(2, 1, 1)
sns.scatterplot(x='Actual', y='Predicted', data=results_df, alpha=0.6)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
plt.xlabel('Giá trị thực tế')
plt.ylabel('Giá trị dự đoán')
plt.title(f'So sánh giá trị thực tế và dự đoán\nR² = {r2:.2f}, RMSE = {rmse:.2f}, MAE = {mae:.2f}')

# 11. Tạo và lưu biểu đồ residuals
plt.subplot(2, 1, 2)
sns.scatterplot(x='Predicted', y='Residuals', data=results_df, alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Giá trị dự đoán')
plt.ylabel('Residuals')
plt.title('Biểu đồ Residuals')

# Lưu biểu đồ kết hợp
plot_path = os.path.join(output_dir, 'actual_vs_predicted_and_residuals.png')
plt.tight_layout()
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
print(f"Đã lưu biểu đồ so sánh và residuals vào: {plot_path}")

# 12. Tạo và lưu biểu đồ feature importance
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance, palette='viridis')
plt.title('Mức độ quan trọng của các biến trong mô hình (không bao gồm TWI)')
plt.tight_layout()

# Lưu biểu đồ
feature_plot_path = os.path.join(output_dir, 'feature_importance.png')
plt.savefig(feature_plot_path, dpi=300, bbox_inches='tight')
print(f"Đã lưu biểu đồ feature importance vào: {feature_plot_path}")

print("\nQUÁ TRÌNH HOÀN TẤT!")