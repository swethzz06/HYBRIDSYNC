import pandas as pd
import re

def is_matrix_format(df):
    cols = list(df.columns)
    if len(cols) < 3:
        return False
    # heuristic: many day-like headers
    day_like = 0
    non_id_name_cols = len(cols) - 2
    for c in cols:
        s = str(c).strip().lower()
        if s.isdigit() and 1 <= int(s) <= 31:
            day_like += 1
            continue
        if any(m in s for m in ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec']):
            day_like += 1
            continue
        if re.search(r'\d', s) and not any(x in s for x in ('employee','emp','id','name')):
            day_like += 0.5
    return day_like >= 7 and day_like >= max(4, non_id_name_cols/2)
