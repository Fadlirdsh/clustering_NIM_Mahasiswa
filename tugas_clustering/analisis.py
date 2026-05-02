import pandas as pd
import requests
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# --- 1. AMBIL DATA DARI LINK ---
url_lulusan = "https://is3.cloudhost.id/pilotprojectadi/dataset/ms_lulusan_202404300933.json"
url_transkrip = "https://is3.cloudhost.id/pilotprojectadi/dataset/transkip_nilai_202404300933.json"

def download_json(url):
    response = requests.get(url)
    return response.json()

try:
    data_l_raw = download_json(url_lulusan)
    data_t_raw = download_json(url_transkrip)

    df_lulusan = pd.DataFrame(data_l_raw['ms_lulusan'])
    
    # Menangani data transkrip (asumsi list langsung)
    if isinstance(data_t_raw, dict):
        key_t = list(data_t_raw.keys())[0]
        df_transkrip = pd.DataFrame(data_t_raw[key_t])
    else:
        df_transkrip = pd.DataFrame(data_t_raw)

    # --- 2. PREPROCESSING ---
    # Hitung Lama Studi
    df_lulusan['tgl_masuk'] = pd.to_datetime(df_lulusan['tgl_masuk'])
    df_lulusan['tanggal_lulus'] = pd.to_datetime(df_lulusan['tanggal_lulus'])
    df_lulusan['lama_studi'] = (df_lulusan['tanggal_lulus'] - df_lulusan['tgl_masuk']).dt.days / 365.25

    # Hitung Rata-rata IPS
    df_transkrip['bobot'] = df_transkrip['nilai_grade'] * df_transkrip['sks_mk']
    df_ips = df_transkrip.groupby('nim').agg({'bobot':'sum', 'sks_mk':'sum'}).reset_index()
    df_ips['ips_rata'] = df_ips['bobot'] / df_ips['sks_mk']

    # Merge Data
    df_final = pd.merge(df_lulusan, df_ips[['nim', 'ips_rata']], on='nim')
    df_final = df_final.dropna(subset=['lama_studi', 'ips_rata'])

    # --- 3. SCALING & ELBOW METHOD (📊 1) ---
    X = df_final[['lama_studi', 'ips_rata']]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, 11), wcss, marker='o', color='blue', linestyle='--')
    plt.title('1. Grafik Elbow Method (K Optimal)')
    plt.xlabel('Jumlah Cluster')
    plt.ylabel('WCSS')
    plt.grid(True)
    plt.savefig('1_elbow_method.png')
    plt.show()

    # --- 4. EKSEKUSI K-MEANS (Asumsi K=3 berdasarkan Elbow) ---
    k_opt = 3 
    kmeans = KMeans(n_clusters=k_opt, init='k-means++', random_state=42)
    df_final['cluster'] = kmeans.fit_predict(X_scaled)

    # --- 5. SCATTER PLOT (📊 2) ---
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df_final, x='lama_studi', y='ips_rata', hue='cluster', palette='viridis', s=100, edgecolor='black')
    plt.title(f'2. Scatter Plot: Lama Studi vs IPS (K={k_opt})')
    plt.xlabel('Lama Studi (Tahun)')
    plt.ylabel('Rata-rata IPS')
    plt.grid(True)
    plt.savefig('2_scatter_clustering.png')
    plt.show()

    # --- 6. TABEL RINGKASAN CLUSTER (📊 3) ---
    # Menghitung Rata-rata dan Jumlah Mahasiswa per Cluster
   # --- 6. TABEL RINGKASAN CLUSTER (📊 3) ---
    # Menghitung Rata-rata dan Jumlah Mahasiswa per Cluster
    summary_table = df_final.groupby('cluster').agg({
        'ips_rata': 'mean',
        'lama_studi': 'mean',
        'nim': 'count'
    }).rename(columns={'nim': 'Jumlah Mahasiswa'}).reset_index()
    
    # Cetak di terminal
    print("\n" + "="*30)
    print("📊 3. TABEL RINGKASAN CLUSTER")
    print("="*30)
    print(summary_table.to_string(index=False))
    print("="*30)

    # SIMPAN TABEL KE FILE (Biar lo tinggal buka di Excel)
    summary_table.to_csv('3_tabel_ringkasan.csv', index=False)
    print("📂 Tabel ringkasan disimpan sebagai '3_tabel_ringkasan.csv'")

    # --- 7. DISTRIBUSI MAHASISWA (📊 4) ---
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df_final, x='cluster', palette='magma')
    plt.title('4. Distribusi Jumlah Mahasiswa per Cluster')
    plt.xlabel('Cluster')
    plt.ylabel('Jumlah Mahasiswa')
    plt.savefig('4_distribusi_cluster.png')
    plt.show()

    print("\n✅ Analisis Selesai! Semua file gambar telah disimpan di folder kodingan lo.")

except Exception as e:
    print(f"❌ Error: {e}")