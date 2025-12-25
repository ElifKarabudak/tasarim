import pandas as pd
from sklearn.model_selection import train_test_split

def veriyi_hazirla(dosya_yolu):
    # Veriyi yükle 
    df = pd.read_csv(dosya_yolu)
    
    # Tarih verilerini Ay ve Yıl olarak böl 
    df['tarih'] = pd.to_datetime(df['tarih'])
    df['yil'] = df['tarih'].dt.year
    df['ay'] = df['tarih'].dt.month
    
    # Eksik verileri doldur 
    df['tuketim'] = df['tuketim'].fillna(df['tuketim'].mean())
    
    # Özellikler ve Hedef (Talep Tahmini) 
    X = df[['malzeme_id', 'yil', 'ay', 'stok']]
    y = df['tuketim']
    
    # %80 Eğitim, %20 Test ayrımı 
    return train_test_split(X, y, test_size=0.2, random_state=42)