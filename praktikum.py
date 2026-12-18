#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

HASIL = "hasil"; os.makedirs(HASIL, exist_ok=True)

def simpan(fig, nama):
    """Simpan grafik ke folder hasil lalu tutup agar memori bebas."""
    fig.tight_layout()
    fig.savefig(os.path.join(HASIL, nama), dpi=120)
    plt.close(fig)

# ============= TAHAP 1: ADVANCED DATA CLEANING =============
def cleaning(df):
    # 1. Eksplorasi awal: mengenali bentuk data sebelum diubah
    print("Shape:", df.shape)
    print(df.dtypes)
    print(df.head(10).to_string())
    axes = df.select_dtypes("number").hist(figsize=(16, 12), bins=30)
    simpan(axes.ravel()[0].figure, "T01_eksplorasi.png")

    # 2. Analisis missing: kolom >90% kosong tidak informatif, jadi dibuang
    persen = df.isna().mean() * 100
    print(pd.DataFrame({"jumlah": df.isna().sum(), "persen": persen.round(2)}))
    fig, ax = plt.subplots(figsize=(10, 5))
    persen.plot.bar(ax=ax); ax.set_ylabel("% kosong")
    simpan(fig, "T02_missing.png")
    buang = persen[persen > 90].index.tolist()
    df = df.drop(columns=buang)
    print("Kolom dibuang:", buang)

    # 3. Duplikat: baris ganda membuat pola terhitung dua kali
    sebelum = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Duplikat: {sebelum - len(df)} | baris {sebelum} -> {len(df)}")

    # 4. Standardisasi label: satu makna harus satu penulisan
    for kolom in ["gender", "prodi", "status"]:
        df[kolom] = df[kolom].str.strip()
    df["gender"] = df["gender"].replace({"Pria": "Laki-laki"})
    df["prodi"] = df["prodi"].replace({
        "Teknik Info": "Teknik Informatika", "SI": "Sistem Informasi",
        "manajemen": "Manajemen", "AKUNTANSI": "Akuntansi"})
    print(df["gender"].value_counts()); print(df["prodi"].value_counts())
    fig, ax = plt.subplots(figsize=(9, 5))
    df["prodi"].value_counts().plot.bar(ax=ax); ax.set_ylabel("jumlah")
    simpan(fig, "T03_prodi.png")

    # 5. Koreksi tipe: placeholder seperti "?" diubah menjadi NaN
    for kolom in ["semester", "umur"]:
        df[kolom] = pd.to_numeric(df[kolom], errors="coerce")

    # 6. Outlier: batas IQR dilaporkan, tetapi yang dikoreksi hanya nilai mustahil
    #    agar nilai ekstrem yang masih wajar tidak ikut hilang
    numerik = df.select_dtypes("number").columns
    q1, q3 = df[numerik].quantile(0.25), df[numerik].quantile(0.75)
    bawah, atas = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    luar = (df[numerik].lt(bawah) | df[numerik].gt(atas)).sum()
    print(pd.DataFrame({"batas_bawah": bawah, "batas_atas": atas, "di_luar": luar}))
    axes = df[numerik].plot.box(subplots=True, layout=(3, 5), figsize=(16, 10))
    simpan(axes.iloc[0].figure, "T04_boxplot.png")

    batas_wajar = {
        "jam_belajar_per_hari": (0, 24), "jam_sosmed_per_hari": (0, 24),
        "jam_tidur_mlm": (0, 16), "pct_kehadiran": (0, 100),
        "ipk": (0, 4), "ipk_smt_lalu": (0, 4), "lama_studi_tahun": (0.5, 14)}
    for kolom, (mini, maks) in batas_wajar.items():
        salah = df[kolom].notna() & ~df[kolom].between(mini, maks)
        print(f"{kolom}: {salah.sum()} nilai mustahil")
        df.loc[salah, kolom] = np.nan

    # 7. Imputasi: median tahan terhadap outlier, modus untuk kategori
    for kolom in df.columns:
        if df[kolom].isna().any():
            if pd.api.types.is_numeric_dtype(df[kolom]):
                df[kolom] = df[kolom].fillna(df[kolom].median())
            else:
                df[kolom] = df[kolom].fillna(df[kolom].mode()[0])
    print("Missing tersisa:", df.isna().sum().sum())

    # 8. Validasi dan korelasi
    # Sebagian baris baru terlihat kembar setelah label dirapikan dan diimputasi
    sebelum = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print("Duplikat tambahan yang dihapus:", sebelum - len(df))
    print("Shape akhir:", df.shape, "| duplikat:", df.duplicated().sum())
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(df.select_dtypes("number").corr(), annot=True, fmt=".2f",
                cmap="coolwarm", center=0, ax=ax)
    simpan(fig, "T05_korelasi.png")
    df.to_csv(os.path.join(HASIL, "T06_data_bersih.csv"), index=False)
    return df

# ============= TAHAP 2: K-MEANS + ELBOW =============
def clustering(df):
    # Hanya kolom perilaku: hasil akhir (ipk, lama studi, status) tidak boleh ikut
    fitur = ["jam_belajar_per_hari", "jam_sosmed_per_hari", "jam_tidur_mlm",
             "jam_olahraga_minggu", "pct_kehadiran", "jml_tugas_smt",
             "jml_praktikum_smt", "kegiatan_organisasi", "akses_lms_minggu",
             "stress_level"]
    # Standardisasi agar kolom berskala besar tidak mendominasi jarak
    X = StandardScaler().fit_transform(df[fitur])

    daftar_k, wcss, sil = range(2, 11), [], []
    for k in daftar_k:
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        wcss.append(model.inertia_)
        # Silhouette memakai sampel karena 50 ribu baris terlalu berat
        sil.append(silhouette_score(X, model.labels_, sample_size=10000,
                                    random_state=42))
        print(f"k={k} | WCSS={wcss[-1]:.0f} | silhouette={sil[-1]:.4f}")

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))
    a.plot(daftar_k, wcss, marker="o"); a.set(title="Elbow", xlabel="k", ylabel="WCSS")
    b.plot(daftar_k, sil, marker="o"); b.set(title="Silhouette", xlabel="k")
    simpan(fig, "T07_elbow.png")

    # k diambil dari silhouette tertinggi, lalu dicocokkan dengan siku elbow
    k_opt = daftar_k[int(np.argmax(sil))]
    print("k terpilih:", k_opt)
    df["klaster"] = KMeans(n_clusters=k_opt, n_init=10,
                           random_state=42).fit_predict(X)

    # PCA meringkas fitur menjadi 2 sumbu agar klaster bisa digambar
    pca = PCA(n_components=2, random_state=42)
    xy = pca.fit_transform(X)
    print("Variansi dijelaskan PCA:", pca.explained_variance_ratio_.round(3))
    fig, ax = plt.subplots(figsize=(8, 6))
    titik = ax.scatter(xy[:, 0], xy[:, 1], c=df["klaster"], s=3, cmap="tab10",
                       vmin=0, vmax=9)
    ax.legend(*titik.legend_elements(), title="klaster")
    ax.set(xlabel="PC1", ylabel="PC2")
    simpan(fig, "T08_klaster.png")

    profil = df.groupby("klaster")[fitur + ["ipk", "lama_studi_tahun"]].mean()
    profil["jumlah"] = df["klaster"].value_counts()
    profil.round(3).to_csv(os.path.join(HASIL, "T09_profil_klaster.csv"))
    print(profil.round(2).T)

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(data=df, x="klaster", y="ipk", ax=a)
    sns.boxplot(data=df, x="klaster", y="lama_studi_tahun", ax=b)
    simpan(fig, "T10_klaster_ipk.png")
    return df

# ============= TAHAP 3: APRIORI & FP-GROWTH =============
def asosiasi(df):
    # Diskritisasi: nama kolom : (prefix, batas, label)
    inf = np.inf
    aturan_bin = {
        "jam_belajar_per_hari": ("belajar=", [-inf, 3, 6, inf], ["Rendah", "Sedang", "Tinggi"]),
        "jam_sosmed_per_hari": ("sosmed=", [-inf, 3, 6, inf], ["Rendah", "Sedang", "Tinggi"]),
        "jam_tidur_mlm": ("tidur=", [-inf, 6, 8, inf], ["Kurang", "Cukup", "Lebih"]),
        "pct_kehadiran": ("hadir=", [-inf, 75, 90, inf], ["Rendah", "Sedang", "Tinggi"]),
        "stress_level": ("stres=", [-inf, 3, 6, inf], ["Rendah", "Sedang", "Tinggi"]),
        "ipk": ("ipk=", [-inf, 2.75, 3.5, inf], ["Rendah", "Sedang", "Tinggi"]),
        "lama_studi_tahun": ("lama=", [-inf, 4.5, 5, inf], ["Cepat", "Sedang", "Lama"])}
    kategori = pd.DataFrame({
        prefix: pd.cut(df[kolom], bins=batas, labels=label)
        for kolom, (prefix, batas, label) in aturan_bin.items()})
    # Transaksi one-hot Boolean: tiap baris mahasiswa = satu transaksi
    transaksi = pd.get_dummies(kategori, prefix=list(kategori.columns),
                               prefix_sep="").astype(bool)

    hasil = {}
    for nama, fungsi in [("apriori", apriori), ("fpgrowth", fpgrowth)]:
        itemset = fungsi(transaksi, min_support=0.10, use_colnames=True)
        rules = association_rules(itemset, metric="lift", min_threshold=1.0)
        rules = rules[rules["confidence"] >= 0.55].sort_values(
            ["lift", "support"], ascending=False)
        hasil[nama] = (itemset, rules)
        print(f"{nama}: {len(itemset)} itemset, {len(rules)} aturan")
        keluaran = rules[["antecedents", "consequents", "support",
                          "confidence", "lift"]].head(30).copy()
        for kolom in ["antecedents", "consequents"]:
            keluaran[kolom] = keluaran[kolom].apply(lambda x: ", ".join(sorted(x)))
        keluaran.to_csv(os.path.join(HASIL, f"T11_rules_{nama}.csv"), index=False)
        if nama == "apriori":
            print(keluaran.head(5).to_string(index=False))
            atas = keluaran.head(15)

    # Dua metode disebut sama bila kumpulan aturannya identik
    himpunan = [set(zip(r["antecedents"], r["consequents"]))
                for _, r in hasil.values()]
    sama = himpunan[0] == himpunan[1]
    print("Hasil Apriori dan FP-Growth sama:", sama)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(atas["antecedents"] + " -> " + atas["consequents"], atas["lift"])
    ax.invert_yaxis(); ax.set_xlabel("lift")
    simpan(fig, "T12_top_rules.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for ax, (nama, (_, r)) in zip(axes, hasil.items()):
        titik = ax.scatter(r["support"], r["confidence"], c=r["lift"], s=15)
        ax.set(title=nama, xlabel="support", ylabel="confidence")
        fig.colorbar(titik, ax=ax, label="lift")
    simpan(fig, "T13_support_conf.png")
    return hasil, sama

# ============= TAHAP 4: PREDIKSI =============
def prediksi(df):
    # Hanya perilaku sebagai X, agar target tidak bocor ke fitur
    fitur = ["jam_belajar_per_hari", "jam_sosmed_per_hari", "jam_tidur_mlm",
             "jam_olahraga_minggu", "pct_kehadiran", "jml_tugas_smt",
             "jml_praktikum_smt", "kegiatan_organisasi", "akses_lms_minggu",
             "stress_level"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    penting = pd.DataFrame(index=fitur)
    model_akhir, metrik = {}, {}
    for ax, target in zip(axes, ["ipk", "lama_studi_tahun"]):
        X_latih, X_uji, y_latih, y_uji = train_test_split(
            df[fitur], df[target], test_size=0.3, random_state=42)
        # min_samples_leaf membatasi pohon agar tidak terlalu menghafal data
        model = RandomForestRegressor(n_estimators=100, min_samples_leaf=10,
                                      random_state=42, n_jobs=-1)
        model.fit(X_latih, y_latih)
        tebak = model.predict(X_uji)
        mae = mean_absolute_error(y_uji, tebak)
        rmse = np.sqrt(mean_squared_error(y_uji, tebak))
        r2 = r2_score(y_uji, tebak)
        print(f"{target}: MAE={mae:.3f} | RMSE={rmse:.3f} | R2={r2:.3f}")
        penting[target] = model.feature_importances_
        model_akhir[target] = model
        metrik[target] = (mae, rmse, r2)

        ax.scatter(y_uji, tebak, s=3, alpha=0.2)
        batas = [y_uji.min(), y_uji.max()]
        ax.plot(batas, batas, "r--")  # garis prediksi sempurna
        ax.set(title=f"{target} (R2={r2:.2f})", xlabel="aktual", ylabel="prediksi")
    simpan(fig, "T14_prediksi.png")

    penting = penting.sort_values("ipk", ascending=False)
    print(penting.round(3))
    penting.to_csv(os.path.join(HASIL, "T16_importance.csv"), index_label="fitur")
    fig, ax = plt.subplots(figsize=(10, 6))
    penting.plot.barh(ax=ax); ax.invert_yaxis(); ax.set_xlabel("importance")
    simpan(fig, "T15_feature_importance.png")
    return model_akhir, metrik, penting, fitur

# ============= BONUS: PREDIKSI SKENARIO =============
def skenario(df, model_akhir, fitur):
    # Fitur yang tidak disebut pada profil diisi median data bersih
    dasar = df[fitur].median()
    profil = {
        "Disiplin": {"jam_belajar_per_hari": 8, "jam_sosmed_per_hari": 1,
                     "jam_tidur_mlm": 7, "pct_kehadiran": 98, "stress_level": 4},
        "Candu sosmed": {"jam_belajar_per_hari": 2, "jam_sosmed_per_hari": 9,
                         "jam_tidur_mlm": 5, "pct_kehadiran": 62, "stress_level": 8},
        "Umum/rata-rata": {}}
    baris = []
    for nama, isi in profil.items():
        x = dasar.copy()
        for kolom, nilai in isi.items():
            x[kolom] = nilai
        x = x.to_frame().T
        baris.append({"profil": nama,
                      "ipk_prediksi": model_akhir["ipk"].predict(x)[0],
                      "lama_studi_prediksi": model_akhir["lama_studi_tahun"].predict(x)[0]})
    hasil = pd.DataFrame(baris).round(2)
    print(hasil.to_string(index=False))
    hasil.to_csv(os.path.join(HASIL, "T17_skenario.csv"), index=False)
    return hasil

# ============= TAHAP 5: LAPORAN KESIMPULAN =============
def laporan(df, hasil_asosiasi, sama, metrik, penting, skenario_df):
    baris_rule = hasil_asosiasi["apriori"][1].head(3)
    teks = ["LAPORAN KESIMPULAN - PRAKTIKUM 8 DATA MINING", "=" * 45,
            f"1. Data bersih: {df.shape[0]} baris, {df.shape[1] - 1} kolom "
            f"(belum termasuk kolom klaster).",
            f"2. Jumlah klaster K-Means terpilih: {df['klaster'].nunique()}",
            f"3. Apriori : {len(hasil_asosiasi['apriori'][0])} itemset, "
            f"{len(hasil_asosiasi['apriori'][1])} aturan",
            f"   FP-Growth: {len(hasil_asosiasi['fpgrowth'][0])} itemset, "
            f"{len(hasil_asosiasi['fpgrowth'][1])} aturan",
            f"   Hasil kedua metode sama: {'Ya' if sama else 'Tidak'}",
            "4. Tiga aturan asosiasi terkuat (urut lift):"]
    for _, r in baris_rule.iterrows():
        teks.append(f"   - {', '.join(sorted(r['antecedents']))} -> "
                    f"{', '.join(sorted(r['consequents']))} (lift={r['lift']:.2f})")
    teks.append("5. Akurasi model prediksi:")
    for target, (mae, rmse, r2) in metrik.items():
        teks.append(f"   - {target}: MAE={mae:.3f}, RMSE={rmse:.3f}, R2={r2:.3f}")
    tiga = penting.sort_values("ipk", ascending=False).head(3)
    teks.append("6. Fitur paling berpengaruh (importance untuk IPK): " +
                ", ".join(f"{i} ({v:.2f})" for i, v in tiga["ipk"].items()))
    teks.append("   Catatan: importance menunjukkan seberapa membantu fitur untuk "
                "menebak target, bukan bukti sebab-akibat.")
    teks.append("7. Kesimpulan perilaku: (TULIS DENGAN BAHASAMU SENDIRI berdasarkan "
                "T09, T11 dan T16; data ini hasil simulasi.)")
    teks.append("8. Prediksi skenario (bonus):")
    teks.append(skenario_df.to_string(index=False))
    with open(os.path.join(HASIL, "laporan_kesimpulan.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(teks) + "\n")
    print("\n".join(teks))

# ============= TAHAP 6: FORECASTING FILE KEDUA =============
def forecasting(df, berkas="forecasting_mahasiswa.csv"):
    """Memprediksi ipk, lama_studi_semester, lulus_tepat_waktu untuk data baru."""
    if not os.path.exists(berkas):
        print(f"[PERINGATAN] {berkas} tidak ditemukan, tahap forecasting dilewati.")
        return None
    # index_col=False: header berakhir koma, tanpa ini kolom pertama (nim)
    # bisa terbaca sebagai indeks dan semua kolom bergeser
    baru = pd.read_csv(berkas, index_col=False)
    baru = baru.loc[:, ~baru.columns.str.startswith("Unnamed")]
    print("Data forecasting:", baru.shape)

    # Memetakan kolom file kedua ke fitur yang dipelajari model (data latih).
    # Hanya 5 fitur yang bisa dipadankan; kolom lain (nilai uts/uas, dll.)
    # tidak ada di data latih sehingga tidak dipakai.
    kolom_angka = ["studi_jam_per_minggu", "jam_sosmed_per_hari",
                   "jam_tidur_per_malam", "tingkat_kehadiran_persen", "ikut_ekskul"]
    for k in kolom_angka:
        baru[k] = pd.to_numeric(baru[k], errors="coerce")
    batas = {"studi_jam_per_minggu": (0, 100), "jam_sosmed_per_hari": (0, 24),
             "jam_tidur_per_malam": (0, 16), "tingkat_kehadiran_persen": (0, 100)}
    for k, (mini, maks) in batas.items():
        baru.loc[~baru[k].between(mini, maks), k] = np.nan  # nilai mustahil
    baru[kolom_angka] = baru[kolom_angka].fillna(baru[kolom_angka].median())

    X_baru = pd.DataFrame({
        "jam_belajar_per_hari": baru["studi_jam_per_minggu"] / 7,
        "jam_sosmed_per_hari": baru["jam_sosmed_per_hari"],
        "jam_tidur_mlm": baru["jam_tidur_per_malam"],
        "pct_kehadiran": baru["tingkat_kehadiran_persen"],
        "ikut_organisasi": (baru["ikut_ekskul"] > 0).astype(int)})

    # Data latih dengan fitur yang sama
    X = df[["jam_belajar_per_hari", "jam_sosmed_per_hari", "jam_tidur_mlm",
            "pct_kehadiran"]].copy()
    X["ikut_organisasi"] = (df["kegiatan_organisasi"] > 0).astype(int)
    tepat = (df["status"] == "Tepat Waktu").astype(int)

    hasil = baru[["nim", "gender", "prodi", "semester"]].copy()
    for nama, y, model in [
            ("ipk", df["ipk"], RandomForestRegressor(n_estimators=100, min_samples_leaf=10, random_state=42, n_jobs=-1)),
            ("lama_studi_tahun", df["lama_studi_tahun"], RandomForestRegressor(n_estimators=100, min_samples_leaf=10, random_state=42, n_jobs=-1)),
            ("tepat_waktu", tepat, RandomForestClassifier(n_estimators=100, min_samples_leaf=10, random_state=42, n_jobs=-1))]:
        X_l, X_u, y_l, y_u = train_test_split(X, y, test_size=0.3, random_state=42)
        model.fit(X_l, y_l)
        if nama == "tepat_waktu":
            print(f"{nama}: akurasi uji = {model.score(X_u, y_u):.3f}")
            peluang = model.predict_proba(X_baru)[:, 1]
            hasil["peluang_tepat_waktu"] = peluang.round(3)
            hasil["lulus_tepat_waktu"] = (peluang >= 0.5).astype(int)
        else:
            print(f"{nama}: R2 uji = {model.score(X_u, y_u):.3f}")
            hasil[nama] = model.predict(X_baru)
    hasil["ipk"] = hasil["ipk"].round(2)
    # 1 tahun = 2 semester
    hasil["lama_studi_semester"] = (hasil.pop("lama_studi_tahun") * 2).round(1)
    hasil = hasil[["nim", "gender", "prodi", "semester", "ipk",
                   "lama_studi_semester", "lulus_tepat_waktu", "peluang_tepat_waktu"]]
    print(hasil.to_string(index=False))
    hasil.to_csv(os.path.join(HASIL, "T18_forecasting.csv"), index=False)
    return hasil

if __name__ == "__main__":
    df = pd.read_csv("perilaku_mahasiswa.csv")
    df = cleaning(df)
    df = clustering(df)
    hasil_asosiasi, sama = asosiasi(df)
    model_akhir, metrik, penting, fitur = prediksi(df)
    skenario_df = skenario(df, model_akhir, fitur)
    laporan(df, hasil_asosiasi, sama, metrik, penting, skenario_df)
    forecasting(df)
