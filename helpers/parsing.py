import re
import pandas as pd
import numpy as np
from typing import Optional

def flatten_multiindex_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        new_cols = []
        for col in df.columns:
            parts = [str(p).strip() for p in col if str(p).strip() and str(p) != 'nan']
            new_cols.append(" ".join(parts) if parts else "")
        df.columns = new_cols
    return df


def detect_provinsi_column(df: pd.DataFrame) -> Optional[str]:
    candidates = [c for c in df.columns if any(k in str(c).lower() for k in ['provinsi','kabupaten','kota','wilayah','daerah','region','nama provinsi'])]
    return candidates[0] if candidates else None


def parse_pivot_bps(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = flatten_multiindex_columns(df)

    prov_col = detect_provinsi_column(df)
    if prov_col is None:
        prov_col = df.columns[0]
    df = df.rename(columns={prov_col: 'Provinsi'})

    pattern = re.compile(r'(?P<gender>laki[\w\-]*|lk|laki-laki|laki|male|perempuan|perempunan|perempuan|female)[\s\-_]*(?P<year>\d{4})?', flags=re.IGNORECASE)
    gender_year_cols = []

    for col in df.columns:
        if col == 'Provinsi':
            continue
        m = pattern.search(str(col))
        if m:
            gender = m.group('gender')
            year = m.group('year')
            gender_norm = None
            if gender:
                g = gender.lower()
                if 'laki' in g or g in ['l','lk','male']:
                    gender_norm = 'Laki-laki'
                elif 'perempuan' in g or g in ['p','pr','female']:
                    gender_norm = 'Perempuan'
            if gender_norm:
                if year:
                    gender_year_cols.append((col, gender_norm, int(year)))
                else:
                    gender_year_cols.append((col, gender_norm, None))

    if not gender_year_cols:
        for col in df.columns:
            if col == 'Provinsi':
                continue
            c = str(col).lower()
            if 'laki' in c or c == 'l' or c == 'lk':
                gender_year_cols.append((col, 'Laki-laki', None))
            elif 'perempuan' in c or c == 'p' or c == 'pr':
                gender_year_cols.append((col, 'Perempuan', None))

    if not gender_year_cols:
        numeric_cols = [c for c in df.columns if re.search(r'\d{4}', str(c))]
        if numeric_cols and df.shape[1] >= 2:
            for col in numeric_cols:
                gender_year_cols.append((col, None, int(re.search(r'(\d{4})', str(col)).group(1))))

    if not gender_year_cols:
        if df.shape[1] >= 3:
            cols = [c for c in df.columns if c != 'Provinsi']
            gender_year_cols = [(cols[-2], 'Laki-laki', None), (cols[-1], 'Perempuan', None)]

    records = []
    for _, row in df.iterrows():
        prov = row['Provinsi']
        for col, gender, year in gender_year_cols:
            val = row.get(col, None)
            if year is None:
                y_match = re.search(r'(\d{4})', str(col))
                year = int(y_match.group(1)) if y_match else None
            records.append({'Provinsi': prov, 'Tahun': year, 'Jenis Kelamin': gender, 'RLS_raw': val, 'ColName': col})

    df_long = pd.DataFrame(records)

    if df_long.empty:
        return pd.DataFrame()

    if df_long['Tahun'].isna().all():
        for c in df.columns:
            if re.search(r'\d{4}', str(c)):
                df_long['Tahun'] = int(re.search(r'(\d{4})', str(c)).group(1))
                break

    df_long['RLS'] = df_long['RLS_raw'].astype(str).str.replace('\u00a0', ' ', regex=False)
    df_long['RLS'] = df_long['RLS'].str.replace('%', '', regex=False)
    df_long['RLS'] = df_long['RLS'].str.replace(',', '.', regex=False)
    df_long['RLS'] = df_long['RLS'].str.replace(r'[^0-9.\-]', '', regex=True)
    df_long['RLS'] = pd.to_numeric(df_long['RLS'], errors='coerce')

    df_long = df_long.dropna(subset=['RLS']).reset_index(drop=True)

    if df_long.empty:
        return pd.DataFrame()

    return df_long[['Provinsi', 'Tahun', 'Jenis Kelamin', 'RLS']]


def generic_long_parser(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = flatten_multiindex_columns(df)
    cols = [c.lower().strip() for c in df.columns]

    map_col = {}
    for i, c in enumerate(cols):
        if any(k in c for k in ['provinsi','kabupaten','kota','wilayah','daerah']):
            map_col['Provinsi'] = df.columns[i]
        if any(k in c for k in ['tahun','year']):
            map_col['Tahun'] = df.columns[i]
        if any(k in c for k in ['jenis','kelamin','gender']):
            map_col['Jenis Kelamin'] = df.columns[i]
        if any(k in c for k in ['rls','rata','lama']):
            map_col['RLS'] = df.columns[i]

    if 'Provinsi' in map_col and 'RLS' in map_col:
        out = pd.DataFrame()
        out['Provinsi'] = df[map_col['Provinsi']]
        out['RLS'] = pd.to_numeric(df[map_col['RLS']].astype(str).str.replace(',','.'), errors='coerce')
        if 'Tahun' in map_col:
            out['Tahun'] = pd.to_numeric(df[map_col['Tahun']], errors='coerce')
        else:
            out['Tahun'] = np.nan
        if 'Jenis Kelamin' in map_col:
            out['Jenis Kelamin'] = df[map_col['Jenis Kelamin']].astype(str)
        else:
            out['Jenis Kelamin'] = 'Total'
        out = out.dropna(subset=['RLS']).reset_index(drop=True)
        return out[['Provinsi','Tahun','Jenis Kelamin','RLS']]
    else:
        return pd.DataFrame()
