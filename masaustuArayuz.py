import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
# Kendi modüllerini içe aktar
from preprocessing import veriyi_hazirla
from train_model import model_egit

class StokTahminApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Makine Öğrenmesi Tabanlı Stok Tahmin Sistemi") 
        self.root.geometry("1100x750")

        # Sol Panel (Kontroller) [cite: 262]
        self.sidebar = tk.Frame(self.root, width=250, bg="#2c3e50")
        self.sidebar.pack(expand=False, fill="both", side="left")

        tk.Label(self.sidebar, text="KONTROL PANELİ", font=("Arial", 14, "bold"), 
                 bg="#2c3e50", fg="white").pack(pady=20)

        # Malzeme Seçimi [cite: 264]
        tk.Label(self.sidebar, text="Malzeme ID Seçiniz:", bg="#2c3e50", fg="white").pack(pady=5)
        self.malzeme_combo = ttk.Combobox(self.sidebar, state="readonly")
        self.malzeme_combo.pack(pady=5, padx=20, fill="x")

        # Modeli Eğit Butonu [cite: 266]
        self.btn_egit = tk.Button(self.sidebar, text="Modeli Eğit ve Tahmin Et", command=self.tahmin_uret,
                                  bg="#3498db", fg="white", font=("Arial", 10, "bold"))
        self.btn_egit.pack(pady=20, padx=20, fill="x")

        # Sağ Panel (Grafik Alanı) [cite: 263]
        self.main_frame = tk.Frame(self.root, bg="#ecf0f1")
        self.main_frame.pack(expand=True, fill="both", side="right")
        
        self.canvas_frame = tk.Frame(self.main_frame, bg="white")
        self.canvas_frame.pack(expand=True, fill="both", padx=20, pady=20)

        self.veriyi_yukle()

    def veriyi_yukle(self):
        try:
            # Raporundaki veri yolu [cite: 32]
            df = pd.read_csv(r'C:\Users\ElifKarabudak\Desktop\tasarımDeneme\data\stokGecmisi.csv')
            self.malzeme_combo['values'] = list(df['malzeme_id'].unique())
            self.df = df
        except Exception as e:
            messagebox.showerror("Hata", f"Veri dosyası (data/stokGecmisi.csv) bulunamadı!")

    def tahmin_uret(self):
        mid = self.malzeme_combo.get()
        if not mid:
            messagebox.showwarning("Uyarı", "Lütfen bir malzeme seçin!")
            return

        # Model Eğitimi (Random Forest) [cite: 65]
        X_train, X_test, y_train, y_test = veriyi_hazirla('data/stokGecmisi.csv')
        model = model_egit(X_train, y_train)
        
        # Grafik Çizimi [cite: 75]
        self.grafik_ciz(mid)

    def grafik_ciz(self, mid):
        for widget in self.canvas_frame.winfo_children():
            widget.destroy()

        fig, ax = plt.subplots(figsize=(7, 5))
        data = self.df[self.df['malzeme_id'] == int(mid)]
        ax.plot(data['tuketim'].values, marker='o', label="Geçmiş Tüketim")
        ax.set_title(f"Malzeme {mid} Tüketim Trendi") 
        ax.legend()

        canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(expand=True, fill="both")

if __name__ == "__main__":
    root = tk.Tk()
    app = StokTahminApp(root)
    root.mainloop()