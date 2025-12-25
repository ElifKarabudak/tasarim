import numpy as np 
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

def model_egit(X_train, y_train):
    # Random Forest Regressor oluştur 
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Modeli kaydet 
    joblib.dump(model, 'models/random_forest_model.pkl')
    return model

def performans_olc(model, X_test, y_test):
    tahminler = model.predict(X_test)
    mae = mean_absolute_error(y_test, tahminler)
    rmse = np.sqrt(mean_squared_error(y_test, tahminler))
    
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}") 