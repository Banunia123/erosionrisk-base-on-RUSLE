import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Thiết lập đường dẫn
input_file = r"D:\CVDHDTVTVGIS\data\final3.csv"
output_dir = r"D:\CVDHDTVTVGIS\output\XGBoost"
os.makedirs(output_dir, exist_ok=True)

# Đọc dữ liệu
data = pd.read_csv(input_file)

# Chuẩn bị dữ liệu
features = ['C', 'K', 'LS', 'P', 'R', 'roads_dis', 'river_dis', 'NDVI', 'EVI', 'TWI']
X = data[features]
y = data['soil_loss']
coords = data[['lat', 'lon']]

# Chia dữ liệu
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Xây dựng mô hình XGBoost với tham số chống overfit
model = XGBRegressor(
    n_estimators=50,           # Số cây
    max_depth=6,              # Giới hạn độ sâu
    min_child_weight=10,      # Tương tự min_samples_leaf
    subsample=0.8,            # Tỷ lệ mẫu được sử dụng
    colsample_bytree=0.6,     # Tương tự max_features
    learning_rate=0.1,        # Tốc độ học
    random_state=42
)
model.fit(X_train, y_train)

# Dự đoán trên tập train và test
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Tính toán các chỉ số đánh giá
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
train_mae = mean_absolute_error(y_train, y_train_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)

# Cross-validation
cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2')
cv_r2_mean = cv_scores.mean()
cv_r2_std = cv_scores.std()

# Lưu các chỉ số đánh giá vào CSV
metrics_df = pd.DataFrame({
    'Metric': ['Train R^2', 'Test R^2', 'Train RMSE', 'Test RMSE', 'Train MAE', 'Test MAE', 'CV R^2 Mean', 'CV R^2 Std'],
    'Value': [train_r2, test_r2, train_rmse, test_rmse, train_mae, test_mae, cv_r2_mean, cv_r2_std]
})
metrics_df.to_csv(os.path.join(output_dir, 'model_metrics.csv'), index=False)

# Tính feature importance
feature_importance = pd.DataFrame({
    'Feature': features,
    'Importance': model.feature_importances_
}).sort_values(by='Importance', ascending=False)

# In kết quả
print("Feature Importance:")
print(feature_importance)
print("\nTrain R^2:", train_r2)
print("Test R^2:", test_r2)
print("Train RMSE:", train_rmse)
print("Test RMSE:", test_rmse)
print("Train MAE:", train_mae)
print("Test MAE:", test_mae)
print("Cross-Validation R^2: Mean =", cv_r2_mean, ", Std =", cv_r2_std)

# Lưu feature importance
feature_importance.to_csv(os.path.join(output_dir, 'feature_importance.csv'), index=False)

# Vẽ biểu đồ actual vs predicted cho tập test
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_test_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Soil Loss')
plt.ylabel('Predicted Soil Loss')
plt.title('Actual vs Predicted Soil Loss (Test Set)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'actual_vs_predicted.png'))
plt.close()

# Vẽ biểu đồ residuals
residuals = y_test - y_test_pred
plt.figure(figsize=(10, 6))
plt.scatter(y_test_pred, residuals, alpha=0.5)
plt.axhline(y=0, color='r', linestyle='--', lw=2)
plt.xlabel('Predicted Soil Loss')
plt.ylabel('Residuals (Actual - Predicted)')
plt.title('Residuals Plot (Test Set)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'residuals_plot.png'))
plt.close()

# Tạo file dự đoán soil_loss
pred_all = model.predict(X)
output_df = pd.DataFrame({
    'lat': coords['lat'],
    'lon': coords['lon'],
    'actual_soil_loss': y,
    'predicted_soil_loss': pred_all
})
output_df.to_csv(os.path.join(output_dir, 'predicted_soil_loss.csv'), index=False)

# Tạo bản đồ nguy cơ xói mòn
plt.figure(figsize=(12, 8))
scatter = plt.scatter(output_df['lon'], output_df['lat'], c=output_df['predicted_soil_loss'], 
                    cmap='RdYlGn_r', s=50, alpha=0.6)
plt.colorbar(scatter, label='Predicted Soil Loss')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Erosion Risk Map')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'erosion_risk_map.png'))
plt.close()