import pandas as pd
import numpy as np
import re
from .parsing import generic_long_parser, parse_pivot_bps, flatten_multiindex_columns, detect_provinsi_column

def auto_preprocess(df: pd.DataFrame) -> pd.DataFrame:
    long_df = generic_long_parser(df)
    if not long_df.empty:
        return long_df

    pivot_df = parse_pivot_bps(df)
    if not pivot_df.empty:
        return pivot_df

    df2 = flatten_multiindex_columns(df).copy()
    if df2.shape[1] >= 3:
        prov_col = detect_provinsi_column(df2) or df2.columns[0]
        cols = [c for c in df2.columns if c != prov_col]
        if len(cols) >= 2:
            col_l = cols[-2]
            col_p = cols[-1]
            records = []
            for _, row in df2.iterrows():
                prov = row[prov_col]
                val_l = row[col_l]
                val_p = row[col_p]
                year_match = re.search(r'(\d{4})', f"{col_l} {col_p}")
                year = int(year_match.group(1)) if year_match else None
                records.append({'Provinsi': prov, 'Tahun': year, 'Jenis Kelamin': 'Laki-laki', 'RLS': pd.to_numeric(str(val_l).replace(',','.'), errors='coerce')})
                records.append({'Provinsi': prov, 'Tahun': year, 'Jenis Kelamin': 'Perempuan', 'RLS': pd.to_numeric(str(val_p).replace(',','.'), errors='coerce')})
            fallback_df = pd.DataFrame(records).dropna(subset=['RLS']).reset_index(drop=True)
            return fallback_df[['Provinsi','Tahun','Jenis Kelamin','RLS']]
    return pd.DataFrame()
