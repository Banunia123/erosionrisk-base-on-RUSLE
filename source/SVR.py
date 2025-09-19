# -*- coding: utf-8 -*-
"""
Support Vector Regression (SVR) for soil erosion prediction
"""

import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Thiết lập đường dẫn
input_csv = r"D:\CVDHDTVTVGIS\data\final3.csv"
output_dir = r"D:\CVDHDTVTVGIS\output\SVR"

# Tạo thư mục output nếu chưa tồn tại
os.makedirs(output_dir, exist_ok=True)

# 1. Đọc dữ liệu từ file CSV
data = pd.read_csv(input_csv)
print("Dữ liệu đã được đọc thành công!")
print(f"Số lượng mẫu: {len(data)}")

# 2. Chuẩn bị dữ liệu cho mô hình (không dùng TWI)
features = ['C', 'K', 'LS', 'P', 'R', 'roads_dis', 'river_dis', 'NDVI', 'EVI', 'TWI']
X = data[features]
y = data['soil_loss']

# 3. Chuẩn hóa dữ liệu (rất quan trọng với SVR)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=features)

# 4. Chia dữ liệu thành tập train và test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
print(f"\nKích thước tập train: {X_train.shape}")
print(f"Kích thước tập test: {X_test.shape}")

# 5. Tìm tham số tối ưu bằng GridSearchCV
param_grid = {
    'kernel': ['rbf', 'linear'],
    'C': [0.1, 1, 10],
    'epsilon': [0.01, 0.1, 0.5]
}

kfold = KFold(n_splits=5, shuffle=True, random_state=42)
svr = SVR()

grid_search = GridSearchCV(
    estimator=svr,
    param_grid=param_grid,
    cv=kfold,
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    verbose=1
)

print("\nĐang tìm kiếm tham số tối ưu...")
grid_search.fit(X_train, y_train)

print("\nTham số tốt nhất:")
print(grid_search.best_params_)

# 6. Xây dựng mô hình SVR với tham số tối ưu
best_svr = grid_search.best_estimator_
best_svr.fit(X_train, y_train)

# 7. Đánh giá mô hình
y_pred = best_svr.predict(X_test)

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

# 8. Lưu các chỉ số đánh giá
metrics_df.to_csv(os.path.join(output_dir, 'model_metrics.csv'), index=False)
print("\nĐã lưu các chỉ số đánh giá vào file CSV")

# 9. Lưu kết quả actual vs predicted và residuals
results_df = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_pred,
    'Residuals': y_test - y_pred
})
results_df.to_csv(os.path.join(output_dir, 'actual_vs_predicted_with_residuals.csv'), index=False)
print("Đã lưu kết quả actual vs predicted và residuals vào file CSV")

# 10. Dự đoán soil_loss cho toàn bộ dữ liệu
data['predicted_soil_loss'] = best_svr.predict(X_scaled)

# Lưu kết quả dự đoán
output_csv = os.path.join(output_dir, 'predicted_soil_loss.csv')
data.to_csv(output_csv, index=False)
print(f"\nĐã lưu kết quả dự đoán vào file: {output_csv}")

# 11. Tạo và lưu biểu đồ đánh giá mô hình
plt.figure(figsize=(14, 6))

# Biểu đồ Actual vs Predicted
plt.subplot(1, 2, 1)
sns.regplot(x='Actual', y='Predicted', data=results_df, scatter_kws={'alpha':0.4})
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
plt.xlabel('Giá trị thực tế (tấn/ha/năm)')
plt.ylabel('Giá trị dự đoán (tấn/ha/năm)')
plt.title(f'Actual vs Predicted\nR² = {r2:.2f}, RMSE = {rmse:.2f}')

# Biểu đồ Residuals
plt.subplot(1, 2, 2)
sns.scatterplot(x='Predicted', y='Residuals', data=results_df, alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Giá trị dự đoán (tấn/ha/năm)')
plt.ylabel('Sai số (Residuals)')
plt.title('Phân bố sai số')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'svr_model_evaluation.png'), dpi=300, bbox_inches='tight')
plt.close()
print("Đã lưu biểu đồ đánh giá mô hình")

print("\nQUÁ TRÌNH HOÀN TẤT!")