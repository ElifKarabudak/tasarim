from preprocessing import veriyi_hazirla
from train_model import model_egit, performans_olc

# 1. Veriyi hazırla
# Dosya yolunun (data/stokGecmisi.csv) doğru olduğundan emin ol
X_train, X_test, y_train, y_test = veriyi_hazirla('data/stokGecmisi.csv')

# 2. Modeli eğit (Random Forest)
model = model_egit(X_train, y_train)

# 3. Performansı ölç
print("Model Performans Sonuçları:")
performans_olc(model, X_test, y_test)