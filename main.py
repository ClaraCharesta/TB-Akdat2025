import os
import re
import io
import streamlit as st
import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
from typing import Optional, Tuple
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import joblib

# import helper functions
from helpers.parsing import flatten_multiindex_columns, detect_provinsi_column, parse_pivot_bps, generic_long_parser
from helpers.preprocess import auto_preprocess
from helpers.modeling import train_model

st.set_page_config(page_title="RLS — Analisis Pemerataan (Random Forest)", layout="wide")
sns.set(style="whitegrid")

# ---------------- UI ----------------
st.title("Analisis Pemerataan Pendidikan — RLS")
st.write("Upload CSV → preprocessing otomatis → analisis Random Forest → visualisasi & ekspor")

# Sidebar
with st.sidebar:
    st.header("Sumber Data & Pengaturan")
    source = st.selectbox("Sumber data", ["Upload CSV/Excel", "Contoh Sintetis"])  # ← BPS DIHAPUS
    uploaded = st.file_uploader("Upload CSV/XLSX", type=["csv","xlsx"]) 
    st.markdown("---")
    task = st.radio("Jenis Analisis", ["Regresi (prediksi RLS)","Klasifikasi (rendah/sedang/tinggi)"])
    test_size = st.slider("Proporsi test", 0.05, 0.5, 0.2)
    use_scaler = st.checkbox("Gunakan StandardScaler", value=False)
    st.markdown("---")
    n_estimators = int(st.number_input("n_estimators", min_value=10, max_value=1000, value=200, step=10))
    max_depth_in = int(st.number_input("max_depth (0 = None)", min_value=0, max_value=50, value=0, step=1))
    max_depth = None if max_depth_in == 0 else max_depth_in
    random_state = int(st.number_input("Random state", min_value=0, max_value=9999, value=42, step=1))
    do_grid = st.checkbox("Lakukan GridSearch (bisa lama)", value=False)
    st.markdown("---")
    st.write("Peta opsional")
    geo_upload = st.file_uploader("Upload GeoJSON (opsional)", type=["geojson","json"]) 

    st.markdown("---")
    reset_when_removed = st.checkbox("Reset saat file dihapus", value=True)


# Session state
if 'df_raw' not in st.session_state:
    st.session_state['df_raw'] = pd.DataFrame()
if 'df_clean' not in st.session_state:
    st.session_state['df_clean'] = pd.DataFrame()

# Tabs
tab_data, tab_prep, tab_vis, tab_model = st.tabs([
    "📥 Data Source", "🧹 Preprocessing", "📊 Visualisasi", "🤖 Modeling"
])

# ============================
# GLOBAL RESET FUNCTION
# ============================
def reset_all_data():
    st.session_state['df_raw'] = pd.DataFrame()
    st.session_state['df_clean'] = pd.DataFrame()
    st.session_state['df_processed'] = pd.DataFrame()
    st.session_state['df_model'] = None
    st.session_state['visual_data'] = None
    st.session_state['plot_ready'] = None
    st.session_state['prediction_result'] = None


# ============================
# RESET DATA SAAT SOURCE BERUBAH
# ============================
if "last_source" not in st.session_state:
    st.session_state.last_source = None

if st.session_state.last_source != source:
    reset_all_data()
    st.session_state.last_source = source


# ---------------- TAB DATA ----------------
with tab_data:

    st.header("📥 Data Source")
    st.write("Upload file atau gunakan contoh sintetis.")

    # Track file terakhir
    if "last_file" not in st.session_state:
        st.session_state.last_file = None

    uploaded_local = uploaded

    # ========= RESET KETIKA FILE DIHAPUS =========
    if source == "Upload CSV/Excel" and reset_when_removed:
        if uploaded_local is None and st.session_state.get("last_file") is not None:
            reset_all_data()
            st.session_state.last_file = None
            st.info("File dihapus dari uploader — data telah di-reset.")

    # ========= UPLOAD CSV / EXCEL =========
    if source == "Upload CSV/Excel":

        st.subheader("Upload File")

        if uploaded is not None:
            uploaded_local = uploaded
            st.session_state.last_file = uploaded_local.name

            try:
                # -- baca tanpa header --
                dfu_raw = pd.read_csv(
                    uploaded_local,
                    header=None,
                    sep=",",
                    engine="python",
                    on_bad_lines="skip",
                    keep_default_na=False
                )

                # -- deteksi header --
                header_row = None
                for i in range(min(10, len(dfu_raw))):
                    row_lower = dfu_raw.iloc[i].astype(str).str.lower().tolist()
                    row_join = " ".join(row_lower)
                    if "laki" in row_join and "perempuan" in row_join:
                        header_row = i
                        break

                if header_row is None:
                    st.error("❌ Tidak ditemukan header berisi 'Laki-laki' & 'Perempuan'. Dataset salah.")
                    st.session_state['df_raw'] = pd.DataFrame()
                    st.stop()

                # -- baca ulang menggunakan header --
                uploaded_local.seek(0)
                dfu = pd.read_csv(
                    uploaded_local,
                    header=header_row,
                    sep=",",
                    engine="python",
                    on_bad_lines="skip"
                )

                # -- validasi kolom wajib --
                required_cols = ["Laki-laki", "Perempuan"]
                missing = [c for c in required_cols if c not in dfu.columns]

                if missing:
                    st.error(f"❌ Dataset tidak valid. Kolom wajib hilang: {missing}")
                    st.session_state['df_raw'] = pd.DataFrame()
                    st.stop()

                st.success(f"Dataset valid ✓ (Header ditemukan di baris ke-{header_row + 1})")
                st.session_state['df_raw'] = dfu

            except Exception as e:
                st.error(f"❌ Gagal membaca file: {e}")
                st.session_state['df_raw'] = pd.DataFrame()
                st.stop()

    # ========= CONTOH SINTETIS =========
    elif source == "Contoh Sintetis":

        st.subheader("Contoh Sintetis")

        if st.button("Buat Contoh Sintetis"):
            reset_all_data()

            rng = np.random.default_rng(42)
            rows = []
            years = np.arange(2010, 2024)
            provinsi_list = [
                'Aceh','Sumatera Utara','Sumatera Barat','Riau','Jambi',
                'Bengkulu','Lampung','DKI Jakarta','Jawa Barat','Jawa Tengah'
            ]

            for y in years:
                for prov in provinsi_list:
                    for g in ["Laki-laki", "Perempuan", "Total"]:
                        base = 7 + (y - 2010) * 0.02
                        base += (0.2 if g == "Laki-laki" else -0.1 if g == "Perempuan" else 0)
                        val = base + rng.normal(scale=0.2)
                        rows.append({
                            "Provinsi": prov,
                            "Tahun": y,
                            "Jenis Kelamin": g,
                            "RLS": round(float(val), 2)
                        })

            df_synth = pd.DataFrame(rows)
            st.session_state['df_raw'] = df_synth
            st.success("Dataset sintetis berhasil dibuat.")

    # ========= PREVIEW DATA (HANYA DI TAB DATA SOURCE) =========
    st.markdown("---")
    st.subheader("Preview Data Mentah")

    df_preview = st.session_state.get('df_raw')
    if df_preview is None or df_preview.empty:
        st.info("Belum ada data mentah.")
    else:
        with st.expander("Lihat sample data mentah (raw)"):
            st.dataframe(df_preview.head(50))


# ---------------- TAB PREPROCESSING ----------------
with tab_prep:
    st.header("🧹 Preprocessing")
    if st.session_state['df_raw'].empty:
        st.info("Belum ada data mentah.")
    else:
        if st.button("Jalankan Preprocessing Sekarang"):
            with st.spinner("Memproses data..."):
                # First attempt: run auto_preprocess (user-provided helper)
                df_clean = pd.DataFrame()
                try:
                    df_clean = auto_preprocess(st.session_state['df_raw'])
                except Exception as e:
                    df_clean = pd.DataFrame()
                    st.warning(f"auto_preprocess error: {e} — mencoba strategi fallback parsing...")

                # If auto_preprocess returned empty or missing required cols, try fallback parsing strategies
                def has_required_long_cols(df):
                    if df is None or df.empty:
                        return False
                    req = {"Provinsi", "Jenis Kelamin", "RLS"}
                    return req.issubset(set(df.columns.str.strip()))

                # Attempt fallback 1: parse_pivot_bps (specialized)
                if not has_required_long_cols(df_clean):
                    try:
                        df_try = parse_pivot_bps(st.session_state['df_raw'])
                        if has_required_long_cols(df_try):
                            df_clean = df_try
                            st.info("Fallback parse_pivot_bps berhasil mengubah format menjadi long.")
                    except Exception:
                        pass

                # Attempt fallback 2: generic_long_parser
                if not has_required_long_cols(df_clean):
                    try:
                        df_try = generic_long_parser(st.session_state['df_raw'])
                        if has_required_long_cols(df_try):
                            df_clean = df_try
                            st.info("Fallback generic_long_parser berhasil mengubah format menjadi long.")
                    except Exception:
                        pass

                # Attempt fallback 3: flatten multiindex columns -> try to melt
                if not has_required_long_cols(df_clean):
                    try:
                        df_tmp = flatten_multiindex_columns(st.session_state['df_raw'])
                        # if flatten returns wide with gender columns, try to melt by detecting gender-like columns
                        if df_tmp is not None and not df_tmp.empty:
                            # try to detect gender columns
                            cols = [c for c in df_tmp.columns if isinstance(c, str)]
                            gender_cols = [c for c in cols if re.search(r'laki|perempuan|laki-laki|laki laki|Laki|Perempuan|Pria|Wanita', c, flags=re.I)]
                            # also detect year row as numeric in first rows?
                            if gender_cols:
                                id_cols = [c for c in df_tmp.columns if c not in gender_cols]
                                try:
                                    df_melt = df_tmp.melt(id_vars=id_cols, value_vars=gender_cols, var_name='Jenis Kelamin', value_name='RLS')
                                    # rename first id col to Provinsi if needed
                                    if 'Provinsi' not in df_melt.columns and len(id_cols) > 0:
                                        df_melt = df_melt.rename(columns={id_cols[0]: 'Provinsi'})
                                    df_clean = df_melt
                                    st.info("Fallback melt after flatten_multiindex_columns berhasil.")
                                except Exception:
                                    pass
                    except Exception:
                        pass

                # After attempts, final check: ensure columns exist and types ok
                # Normalize column names by stripping whitespace
                if not df_clean.empty:
                    df_clean.columns = df_clean.columns.astype(str).str.strip()

                # Required columns for downstream: Provinsi (optional but preferred), Jenis Kelamin, RLS, Tahun (if available)
                required_cols_post = ["Jenis Kelamin", "RLS"]
                missing_after = [c for c in required_cols_post if c not in (df_clean.columns if not df_clean.empty else [])]

                if df_clean.empty or missing_after:
                    # Show helpful diagnostics: first rows of raw and columns
                    st.error(
                        "❌ Preprocessing gagal menghasilkan format long yang diharapkan.\n\n"
                        "Aplikasi mengharapkan kolom minimal: ['Jenis Kelamin', 'RLS'] setelah preprocessing.\n\n"
                    )
                    st.markdown("**Diagnostik:**")
                    st.markdown(f"- Kolom pada data mentah: `{list(st.session_state['df_raw'].columns.astype(str))}`")
                    if not df_clean.empty:
                        st.markdown(f"- Kolom hasil preprocessing: `{list(df_clean.columns.astype(str))}`")
                        with st.expander("Lihat sample hasil preprocessing (jika ada)"):
                            st.dataframe(df_clean.head(50))
                    else:
                        st.markdown("- Hasil preprocessing kosong.")
                    st.session_state['df_clean'] = pd.DataFrame()
                    st.stop()

                # Ensure RLS is numeric
                if not pd.api.types.is_numeric_dtype(df_clean["RLS"]):
                    coerced = pd.to_numeric(df_clean["RLS"], errors='coerce')
                    non_convert = coerced[coerced.isna()].index.tolist()
                    if len(non_convert) > 0:
                        sample_bad = df_clean.loc[non_convert].head(5)
                        bad_vals = sample_bad["RLS"].astype(str).unique().tolist()
                        st.error(
                            "❌ Kolom 'RLS' pada hasil preprocessing mengandung nilai yang bukan angka.\n\n"
                            f"Contoh nilai bermasalah: {bad_vals}\n"
                            "Periksa kembali format sumber data atau buka file CSV untuk melihat isi kolom 'RLS'."
                        )
                        st.session_state['df_clean'] = pd.DataFrame()
                        st.stop()
                    else:
                        df_clean["RLS"] = coerced

                # Validate Jenis Kelamin values (lenient)
                if df_clean["Jenis Kelamin"].isnull().any() or (df_clean["Jenis Kelamin"].astype(str).str.strip() == "").any():
                    st.error("❌ Kolom 'Jenis Kelamin' pada hasil preprocessing mengandung nilai kosong.")
                    st.session_state['df_clean'] = pd.DataFrame()
                    st.stop()

                # Normalize some variants to consistent labels if possible
                def normalize_gender(v):
                    s = str(v).strip()
                    s_low = s.lower()
                    if re.match(r'^(l|laki)', s_low):
                        return "Laki-laki"
                    if re.match(r'^(p|perempuan|wanita)', s_low):
                        return "Perempuan"
                    return s

                df_clean['Jenis Kelamin'] = df_clean['Jenis Kelamin'].astype(str).apply(normalize_gender)

                # Final small check: now must contain required columns
                if not {"Jenis Kelamin", "RLS"}.issubset(set(df_clean.columns.astype(str))):
                    st.error("❌ Setelah upaya parsing, kolom yang dibutuhkan tetap tidak lengkap.")
                    st.session_state['df_clean'] = pd.DataFrame()
                    st.stop()

                # If Provinsi missing but first column looks like region, try to set it
                if "Provinsi" not in df_clean.columns:
                    # try detect provinsi-like column
                    possible = [c for c in df_clean.columns if re.search(r'provinsi|kabupaten|kota|wilayah|region|area', c, flags=re.I)]
                    if possible:
                        df_clean = df_clean.rename(columns={possible[0]: "Provinsi"})
                    else:
                        # fallback: if there's any unnamed first column in original raw, try to use index mapping
                        # we keep it optional; not fatal
                        pass

                # If 'Tahun' missing try to infer a year column or constant year
                if "Tahun" not in df_clean.columns:
                    # try to infer single year present in data (sometimes year is in header rows)
                    # attempt to detect year-like column
                    year_cols = [c for c in df_clean.columns if re.search(r'^\d{4}$', str(c))]
                    if year_cols:
                        # if found a column whose name is year and values may be RLS, skip
                        # otherwise no change
                        pass
                    else:
                        # attempt to detect a column that contains only 4-digit years
                        for c in df_clean.columns:
                            try:
                                vals = df_clean[c].dropna().astype(str).unique()
                                if all(re.match(r'^\d{4}$', v) for v in vals[:10]):
                                    df_clean = df_clean.rename(columns={c: "Tahun"})
                                    break
                            except Exception:
                                continue
                        # if still not found, leave Tahun absent (visualizations will warn)

                # finalize: assign to session state
                # drop fully-empty columns and reset index
                df_clean = df_clean.dropna(axis=1, how='all').reset_index(drop=True)
                st.session_state['df_clean'] = df_clean
                st.success(f"Data diproses: {len(df_clean)} baris (format long siap dipakai).")

        # show preview if available
        if not st.session_state['df_clean'].empty:
            with st.expander("Lihat data bersih (sample)"):
                st.dataframe(st.session_state['df_clean'].head(200))

            df_clean = st.session_state['df_clean']
            if 'Jenis Kelamin' in df_clean.columns and 'RLS' in df_clean.columns:
                st.subheader("Ringkasan")
                summary = df_clean.groupby('Jenis Kelamin')['RLS'].agg(
                    ['count','mean','std']
                ).rename(columns={'count':'Jumlah','mean':'Rata-rata','std':'StdDev'})
                st.dataframe(summary.round(3))


# ---------------- TAB VISUALISASI ----------------
with tab_vis:
    st.header("📊 Visualisasi")

    if st.session_state['df_clean'].empty:
        st.info("Data bersih belum tersedia — jalankan preprocessing di tab sebelumnya.")
        st.stop()
    else:
        df_clean = st.session_state['df_clean'].copy()

        # 1) Distribusi RLS
        st.subheader("Distribusi RLS")
        if 'RLS' in df_clean.columns:
            fig = px.histogram(df_clean, x="RLS", nbins=30, title="Distribusi RLS")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Kolom 'RLS' tidak ditemukan untuk membuat distribusi.")

        # 2) Tren RLS per Jenis Kelamin
        st.subheader("Tren RLS menurut Jenis Kelamin (Line)")
        try:
            if 'Tahun' in df_clean.columns and df_clean['Tahun'].notna().any():
                fig_line = px.line(
                    df_clean.sort_values("Tahun"),
                    x="Tahun",
                    y="RLS",
                    color="Jenis Kelamin",
                    markers=True,
                    title="Tren RLS per Jenis Kelamin"
                )
                st.plotly_chart(fig_line, use_container_width=True)
            else:
                st.info("Data tidak mengandung informasi tahun untuk plot tren.")
        except Exception as e:
            st.info(f"Gagal membuat tren: {e}")

        # 3) Perbandingan Provinsi per Tahun
        st.subheader("Perbandingan RLS per Provinsi (Bar)")
        years_available = sorted(df_clean['Tahun'].dropna().unique()) if 'Tahun' in df_clean.columns else []
        if len(years_available) > 0:
            sel_year = st.selectbox(
                "Pilih Tahun untuk perbandingan provinsi",
                options=[int(y) for y in years_available],
                index=max(0, len(years_available)-1)
            )
            df_year = df_clean[df_clean['Tahun'] == int(sel_year)]

            if not df_year.empty:
                try:
                    df_pivot = df_year.pivot_table(
                        index='Provinsi',
                        columns='Jenis Kelamin',
                        values='RLS',
                        aggfunc='mean'
                    ).reset_index().fillna(0)

                    possible_genders = [c for c in df_pivot.columns if c != 'Provinsi']
                    sort_col = possible_genders[0] if possible_genders else None

                    top_n = st.number_input(
                        "Tampilkan top N provinsi",
                        min_value=5, max_value=50, value=10
                    )

                    if sort_col:
                        df_sort = df_pivot.sort_values(by=sort_col, ascending=False).head(top_n)
                        df_melt = df_sort.melt(
                            id_vars='Provinsi',
                            var_name='Jenis Kelamin',
                            value_name='RLS'
                        )
                        fig_bar = px.bar(
                            df_melt,
                            x='Provinsi',
                            y='RLS',
                            color='Jenis Kelamin',
                            barmode='group',
                            title=f'Perbandingan RLS per Provinsi ({sel_year})'
                        )
                        st.plotly_chart(fig_bar, use_container_width=True)
                except Exception as e:
                    st.info(f"Gagal membuat plot provinsi: {e}")
            else:
                st.info("Tidak ada data untuk tahun terpilih.")
        else:
            st.info("Tidak ada informasi tahun untuk perbandingan provinsi.")

        # 4) Heatmap Korelasi
        st.subheader("Heatmap Korelasi Fitur")
        try:
            if 'Jenis Kelamin' in df_clean.columns and 'RLS' in df_clean.columns:
                corr_df = df_clean.copy()
                le_tmp = LabelEncoder()
                corr_df['Gender_Code_tmp'] = le_tmp.fit_transform(corr_df['Jenis Kelamin'].astype(str))

                cols_for_corr = []
                if 'Tahun' in corr_df.columns:
                    cols_for_corr.append('Tahun')
                cols_for_corr.append('Gender_Code_tmp')
                cols_for_corr.append('RLS')

                corr_mat = corr_df[cols_for_corr].corr()
                fig_h, ax_h = plt.subplots(figsize=(4,3))
                sns.heatmap(corr_mat, annot=True, fmt='.2f', cmap='coolwarm', ax=ax_h)
                ax_h.set_title("Korelasi Tahun / Gender_Code / RLS")
                st.pyplot(fig_h)
            else:
                st.info("Kolom yang dibutuhkan untuk heatmap belum lengkap.")
        except Exception as e:
            st.info(f"Gagal membuat heatmap: {e}")

        # 5) Peta jika GeoJSON tersedia
        st.subheader("Peta Pemerataan RLS per Provinsi (Static)")
        geo_df = None
        geo_error = None
        use_geo = False

        if geo_upload is not None:
            try:
                import geopandas as gpd
                geo_df = gpd.read_file(geo_upload)
                use_geo = True
            except Exception as e:
                geo_error = f"Gagal membaca file geojson: {e}"
        else:
            local_geo = os.path.join("data", "indonesia_provinces.geojson")
            if os.path.exists(local_geo):
                try:
                    import geopandas as gpd
                    geo_df = gpd.read_file(local_geo)
                    use_geo = True
                except Exception as e:
                    geo_error = f"Gagal membaca GeoJSON lokal: {e}"
            else:
                geo_error = "Tidak ada GeoJSON."

        if use_geo and geo_df is not None:
            try:
                import geopandas as gpd
                name_col = None
                for c in geo_df.columns:
                    if 'name' in c.lower() or 'prov' in c.lower():
                        name_col = c
                        break
                if name_col is None:
                    name_col = geo_df.columns[0]

                # normalisasi
                geo_df['prov_key'] = geo_df[name_col].astype(str).str.lower().str.replace(r'[\s\.]', '', regex=True)
                df_clean['prov_key'] = df_clean['Provinsi'].astype(str).str.lower().str.replace(r'[\s\.]', '', regex=True)

                years_available = sorted(df_clean['Tahun'].dropna().unique()) if 'Tahun' in df_clean.columns else []
                if len(years_available) > 0:
                    map_year = int(years_available[-1])
                    df_map = df_clean[df_clean['Tahun'] == map_year].groupby('prov_key')['RLS'].mean().reset_index()
                else:
                    df_map = df_clean.groupby('prov_key')['RLS'].mean().reset_index()
                    map_year = None

                merged = geo_df.merge(df_map, on='prov_key', how='left')

                fig_map, ax_map = plt.subplots(1,1, figsize=(8,8))
                merged.plot(
                    column='RLS',
                    ax=ax_map,
                    legend=True,
                    cmap='viridis',
                    missing_kwds={"color":"lightgrey","label":"No data"}
                )
                ax_map.set_title(
                    f"RLS per Provinsi (Tahun {map_year})" if map_year else "RLS per Provinsi (Rata-rata)"
                )
                ax_map.axis('off')
                st.pyplot(fig_map)

            except Exception as e:
                st.info(f"Gagal membuat peta: {e}")
                if geo_error:
                    st.info(geo_error)
        else:
            st.info(geo_error)

# ---------------- TAB MODELING ----------------
with tab_model:
    st.header("🤖 Modeling")

    # Stop jika belum preprocessing
    if st.session_state['df_clean'].empty:
        st.info("Data bersih belum tersedia — jalankan preprocessing di tab Preprocessing.")
        st.stop()

    df_clean = st.session_state['df_clean'].copy()

    # Encode gender
    le = LabelEncoder()
    if 'Jenis Kelamin' in df_clean.columns:
        try:
            df_clean['Gender_Code'] = le.fit_transform(df_clean['Jenis Kelamin'].astype(str))
        except Exception:
            df_clean['Gender_Code'] = 0
    else:
        df_clean['Gender_Code'] = 0

    # Fitur default
    default_features = ['Tahun', 'Gender_Code']
    available_features = list(df_clean.columns)

    if 'Gender_Code' not in available_features:
        available_features.append('Gender_Code')

    # Pilih fitur
    features = st.multiselect(
        "Pilih fitur untuk model",
        options=available_features,
        default=[f for f in default_features if f in available_features]
    )

    if not features:
        st.error("Pilih minimal satu fitur.")
        st.stop()

    # Siapkan X
    X_all = df_clean[features].copy()
    X_all_encoded = X_all.copy()

    encoders = {}
    for col in X_all.columns:
        if X_all[col].dtype == 'object':
            le_col = LabelEncoder()
            try:
                X_all_encoded[col] = le_col.fit_transform(X_all[col].astype(str))
                encoders[col] = le_col
            except Exception:
                X_all_encoded[col] = X_all[col].astype('category').cat.codes

    X_all = X_all_encoded

    # Target RLS
    if 'RLS' not in df_clean.columns:
        st.error("Kolom target 'RLS' tidak ditemukan pada data bersih.")
        st.stop()

    y_all = df_clean['RLS'].copy()

    # Klasifikasi / Regresi
    is_regression = task.startswith("Regresi")

    if not is_regression:
        if y_all.nunique() < 3:
            st.error("Data tidak cukup beragam untuk klasifikasi.")
            st.stop()
        else:
            try:
                y_all = pd.qcut(y_all, q=3, labels=["Rendah", "Sedang", "Tinggi"])
            except Exception as e:
                st.error(f"Gagal membuat label klasifikasi: {e}")
                st.stop()

    # Validasi kosong
    if X_all.empty or y_all.empty:
        st.error("Fitur atau target kosong.")
        st.stop()

    # Cek jumlah sampel
    n_samples = X_all.shape[0]
    if n_samples < 2:
        st.error("Data kurang untuk pelatihan.")
        st.stop()

    # Split
    max_test = (n_samples - 1) / n_samples
    if test_size >= max_test:
        test_size = max(0.1, max_test)
        st.warning(f"Test size disesuaikan menjadi {test_size:.2f}")

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all,
            test_size=test_size,
            random_state=random_state
        )
    except Exception as e:
        st.error(f"Gagal split data: {e}")
        st.stop()

    # Scaling opsional
    if use_scaler and not X_train.empty:
        try:
            scaler = StandardScaler()
            X_train = pd.DataFrame(
                scaler.fit_transform(X_train),
                columns=X_train.columns,
                index=X_train.index
            )
            X_test = pd.DataFrame(
                scaler.transform(X_test),
                columns=X_test.columns,
                index=X_test.index
            )
        except Exception as e:
            st.warning(f"Gagal melakukan scaling: {e}")

    # ---------------- BUTTON LATIH MODEL ----------------
    if st.button("Latih Model Random Forest", key="train_model_btn"):
        try:
            model = train_model(
                X_train, y_train,
                is_regression,
                n_estimators,
                max_depth,
                random_state,
                do_grid
            )
            st.success("Model berhasil dilatih.")
        except Exception as e:
            st.error(f"Gagal melatih model: {e}")
            model = None

        # Prediksi
        if model is not None:
            try:
                y_pred = model.predict(X_test)
            except Exception as e:
                st.error(f"Gagal prediksi: {e}")
                y_pred = None

            st.subheader("Hasil Evaluasi")

            # ===== REGRESI =====
            if is_regression and y_pred is not None:
                try:
                    mae = mean_absolute_error(y_test, y_pred)
                    mse = mean_squared_error(y_test, y_pred)
                    rmse = np.sqrt(mse)
                    r2 = r2_score(y_test, y_pred)

                    c1, c2, c3 = st.columns(3)
                    c1.metric("MAE", f"{mae:.3f}")
                    c2.metric("RMSE", f"{rmse:.3f}")
                    c3.metric("R²", f"{r2:.3f}")

                    fig, ax = plt.subplots(figsize=(6, 4))
                    sns.scatterplot(x=y_test, y=y_pred, ax=ax, alpha=0.7)
                    low = min(
                        np.nanmin(np.asarray(y_test, dtype=float)),
                        np.nanmin(np.asarray(y_pred, dtype=float))
                    )
                    high = max(
                        np.nanmax(np.asarray(y_test, dtype=float)),
                        np.nanmax(np.asarray(y_pred, dtype=float))
                    )
                    ax.plot([low, high], [low, high], linestyle='--', color='gray')
                    ax.set_xlabel("Actual RLS")
                    ax.set_ylabel("Predicted RLS")
                    ax.set_title("Actual vs Predicted")
                    st.pyplot(fig)

                except Exception as e:
                    st.info(f"Gagal menghitung metrik regresi: {e}")

            # ===== KLASIFIKASI =====
            elif (not is_regression) and y_pred is not None:
                try:
                    acc = accuracy_score(y_test, y_pred)
                    st.metric("Accuracy", f"{acc:.3f}")
                    st.text("Classification Report:")
                    st.text(classification_report(y_test, y_pred))

                    cm = confusion_matrix(y_test, y_pred)
                    fig, ax = plt.subplots(figsize=(5, 4))
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                    ax.set_xlabel("Predicted")
                    ax.set_ylabel("True")
                    st.pyplot(fig)

                except Exception as e:
                    st.info(f"Gagal menghitung metrik klasifikasi: {e}")

            # ---------------- FEATURE IMPORTANCE ----------------
            st.subheader("Feature Importance")
            try:
                if hasattr(model, "feature_importances_"):
                    fi = pd.Series(
                        model.feature_importances_,
                        index=X_train.columns
                    ).sort_values(ascending=False)

                    fig2, ax2 = plt.subplots(figsize=(6, max(3, 0.4 * len(fi))))
                    sns.barplot(x=fi.values, y=fi.index, ax=ax2)
                    ax2.set_xlabel("Importance")
                    st.pyplot(fig2)
                else:
                    st.info("Model tidak memiliki atribut feature_importances_.")
            except Exception:
                st.info("Feature importance tidak tersedia.")

            # ---------------- TABEL HASIL PREDIKSI ----------------
            st.subheader("Tabel Hasil (Test Set)")
            try:
                res = X_test.reset_index(drop=True).copy()
                res["Actual"] = y_test.reset_index(drop=True)
                res["Predicted"] = pd.Series(y_pred).reset_index(drop=True)

                st.dataframe(res)

                csv = res.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "Download hasil (CSV)",
                    data=csv,
                    file_name="hasil_rls.csv",
                    mime="text/csv"
                )
            except Exception as e:
                st.info(f"Gagal membuat tabel hasil: {e}")

            # ---------------- SIMPAN MODEL ----------------
            if st.button("Simpan model ke file (joblib)", key="save_model_btn"):
                os.makedirs("models", exist_ok=True)
                model_path = os.path.join("models", "rf_rls_model.joblib")

                try:
                    joblib.dump(model, model_path)
                    st.success(f"Model tersimpan: {model_path}")

                    with open(model_path, "rb") as f:
                        model_bytes = f.read()

                    st.download_button(
                        "Download model",
                        data=model_bytes,
                        file_name="rf_rls_model.joblib",
                        mime="application/octet-stream"
                    )
                except Exception as e:
                    st.error(f"Gagal menyimpan model: {e}")

# =========================================================
# =====================   FOOTER   ========================
# =========================================================

st.markdown("---")
st.caption("Kelompok 5 :")
st.caption("Clara Charesta 2311521005")
st.caption("Alfarino Svedrillio 2311522005")
st.caption("Naisya Harjimen 2311523025")
st.caption("Aplikasi modular: bila ada format CSV spesifik, upload contoh CSV nya.")
