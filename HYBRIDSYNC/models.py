import pandas as pd
import numpy as np
import re
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from joblib import dump, load
import os
from calendar import monthrange

MODEL_PATH = "rf_model.joblib"
ENC_PATH = "encoders.joblib"

# ---------- Matrix -> Vertical conversion (robust) ----------
def matrix_to_vertical(df_matrix, default_year=2025, default_month=6):
    df = df_matrix.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # identify id/name columns (robust search)
    id_col = None
    name_col = None
    for c in df.columns:
        lc = c.lower()
        if id_col is None and ("employee_id" in lc or lc == "employee id" or lc == "emp id" or lc == "emp_id" or lc == "id"):
            id_col = c
        if name_col is None and ("employee_name" in lc or "employee name" in lc or "name" in lc):
            name_col = c
    if id_col is None:
        id_col = df.columns[0]
    if name_col is None:
        name_col = df.columns[1] if len(df.columns) > 1 else id_col

    day_cols = [c for c in df.columns if c not in (id_col, name_col)]
    # melt to long
    long = df.melt(id_vars=[id_col, name_col], value_vars=day_cols, var_name="DayHeader", value_name="Work_Mode")

    # parse DayHeader into date
    def parse_date(header):
        header = str(header).strip()
        # try parse directly
        dt = pd.to_datetime(header, dayfirst=True, errors='coerce')
        if not pd.isna(dt):
            return dt
        # try add default year
        dt = pd.to_datetime(header + f" {default_year}", dayfirst=True, errors='coerce')
        if not pd.isna(dt):
            return dt
        # fallback: extract digits
        digits = re.findall(r'\d+', header)
        if digits:
            day = int(digits[0])
            return pd.Timestamp(default_year, default_month, max(1, min(day,31)))
        return pd.NaT

    long['Date'] = long['DayHeader'].apply(parse_date)
    long = long[long['Date'].notna()].copy()
    long['Date'] = pd.to_datetime(long['Date']).dt.date

    # Normalize Work_Mode strings
    long['Work_Mode'] = long['Work_Mode'].fillna("").astype(str).str.strip().str.upper()
    def normalize_mode(x):
        s = str(x).upper()
        if s == "" or s in ("NA","N/A"): return ""
        if "HOLIDAY" in s or "OFF" in s: return "HOLIDAY"
        if "WFH" in s or "REMOTE" in s or "HOME" in s: return "WFH"
        if "WFO" in s or "OFFICE" in s or "ONSITE" in s: return "WFO"
        if "HYBRID" in s: return "HYBRID"
        return s
    long['Work_Mode'] = long['Work_Mode'].apply(normalize_mode)

    # final rename safe
    long = long.rename(columns={id_col: 'Employee_ID', name_col: 'Employee_Name'})
    long = long[['Employee_ID', 'Employee_Name', 'Date', 'Work_Mode']]
    return long

# ---------- Feature preparation ----------
def prepare_features(df):
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(['Employee_ID','Date']).reset_index(drop=True)
    df['day'] = df['Date'].dt.day
    df['dow'] = df['Date'].dt.weekday
    df['month'] = df['Date'].dt.month
    if 'Public_Holiday' in df.columns and hasattr(df['Public_Holiday'],'fillna'):
        df['Public_Holiday'] = df['Public_Holiday'].fillna(0).astype(int)
    else:
        df['Public_Holiday'] = 0
    df['is_wfo'] = (df['Work_Mode']=='WFO').astype(int)
    df['prev_wfo_14d'] = df.groupby('Employee_ID')['is_wfo'].transform(lambda s: s.shift(1).rolling(14, min_periods=1).mean()).fillna(0)
    df.fillna(0, inplace=True)
    return df

# ---------- Encoding & X,y ----------
def encode_and_get_Xy(df, encoders=None, fit_encoders=False):
    df2 = prepare_features(df)
    cat_cols = ['Role','Preference']
    num_cols = ['day','dow','month','Public_Holiday','prev_wfo_14d']
    X = df2[num_cols + cat_cols].copy()

    if fit_encoders:
        encoders = {}
        for c in cat_cols:
            le = LabelEncoder()
            X[c] = le.fit_transform(X[c].astype(str))
            encoders[c] = le
        dump(encoders, ENC_PATH)
    else:
        if encoders is None and os.path.exists(ENC_PATH):
            encoders = load(ENC_PATH)
        if encoders is None:
            encoders = {}
        for c in cat_cols:
            le = encoders.get(c)
            if le is None:
                le = LabelEncoder()
                X[c] = le.fit_transform(X[c].astype(str))
                encoders[c] = le
            else:
                vals = X[c].astype(str).unique()
                unseen = [v for v in vals if v not in le.classes_]
                if len(unseen):
                    new_classes = np.concatenate([le.classes_, unseen])
                    le2 = LabelEncoder()
                    le2.classes_ = new_classes
                    X[c] = le2.transform(X[c].astype(str))
                    encoders[c] = le2
                else:
                    X[c] = le.transform(X[c].astype(str))

    y = (df2['Work_Mode'] == 'WFO').astype(int)
    return X, y, encoders

# ---------- Train ----------
def train_model(df):
    X, y, enc = encode_and_get_Xy(df, encoders=None, fit_encoders=True)
    if len(X) >= 2 and len(np.unique(y)) > 1:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    else:
        X_train, X_test, y_train, y_test = X, X, y, y
    clf = RandomForestClassifier(n_estimators=150, random_state=42)
    clf.fit(X_train, y_train)
    acc = clf.score(X_test, y_test) if len(X_test) > 0 else 0.0
    dump(clf, MODEL_PATH)
    return clf, enc, acc

# ---------- Load ----------
def load_model():
    clf = None; enc = None
    if os.path.exists(MODEL_PATH):
        clf = load(MODEL_PATH)
    if os.path.exists(ENC_PATH):
        enc = load(ENC_PATH)
    return clf, enc

# ---------- Predict for month ----------
def predict_for_month(df_history, target_dates):
    clf, enc = load_model()
    if clf is None or enc is None:
        clf, enc, _ = train_model(df_history)

    hist = df_history.copy()
    hist['Date'] = pd.to_datetime(hist['Date'])
    hist = hist.sort_values(['Employee_ID', 'Date']).reset_index(drop=True)

    meta = hist.groupby('Employee_ID').apply(lambda g: g.tail(1)).reset_index(drop=True)
    meta = meta.set_index('Employee_ID')[[c for c in meta.columns if c not in ('Date','Work_Mode')]]

    rows = []
    employees = hist['Employee_ID'].unique()
    for emp in employees:
        emp_rows = hist[hist['Employee_ID'] == emp]
        last_role = emp_rows['Role'].iloc[-1] if 'Role' in emp_rows.columns else 'Engineer'
        last_pref = emp_rows['Preference'].iloc[-1] if 'Preference' in emp_rows.columns else 'No_pref'
        for d in target_dates:
            rows.append({'Employee_ID': emp, 'Date': pd.to_datetime(d), 'Role': last_role, 'Preference': last_pref, 'Public_Holiday': 0, 'Work_Mode': 'WFH'})

    df_future = pd.DataFrame(rows)
    combined = pd.concat([hist[['Employee_ID','Date','Role','Preference','Public_Holiday','Work_Mode']], df_future], sort=False).reset_index(drop=True)
    combined = prepare_features(combined)
    feature_rows = combined.tail(len(df_future)).copy()
    X_pred = feature_rows[['day','dow','month','Public_Holiday','prev_wfo_14d','Role','Preference']].copy()

    for c in ['Role','Preference']:
        le = enc.get(c)
        if le is None:
            tmp = LabelEncoder()
            X_pred[c] = tmp.fit_transform(X_pred[c].astype(str))
        else:
            vals = X_pred[c].astype(str).unique()
            unseen = [v for v in vals if v not in le.classes_]
            if len(unseen):
                new_classes = np.concatenate([le.classes_, unseen])
                le2 = LabelEncoder()
                le2.classes_ = new_classes
                X_pred[c] = le2.transform(X_pred[c].astype(str))
            else:
                X_pred[c] = le.transform(X_pred[c].astype(str))

    probs = clf.predict_proba(X_pred)[:,1]
    df_future = df_future.reset_index(drop=True)
    df_future['WFO_prob'] = probs
    df_future['Predicted_Mode'] = df_future['WFO_prob'].apply(lambda p: 'WFO' if p >= 0.5 else 'WFH')

    meta = meta.reset_index()
    df_out = df_future.merge(meta, on='Employee_ID', how='left')
    meta_cols = [c for c in meta.columns if c != 'Employee_ID']
    cols = ['Employee_ID','Date'] + [c for c in meta_cols if c in df_out.columns] + ['WFO_prob','Predicted_Mode']
    cols = [c for c in cols if c in df_out.columns]
    return df_out[cols]

# ---------- Matrix-based workflow ----------
def matrix_predict_workflow(df_matrix, target_year, target_month):
    df_vert = matrix_to_vertical(df_matrix, default_year=target_year, default_month=(target_month-1 if target_month>1 else 12))
    df_train = df_vert[df_vert['Work_Mode'] != 'HOLIDAY'].copy()
    df_train = df_train[df_train['Work_Mode'] != ""].copy()
    for col, val in [('Role','Engineer'),('Preference','No_pref'),('Public_Holiday',0)]:
        if col not in df_train.columns:
            df_train[col] = val

    days = monthrange(target_year, target_month)[1]
    target_dates = [pd.Timestamp(target_year, target_month, d).date() for d in range(1, days+1)]

    clf, enc, acc = train_model(df_train)
    preds = predict_for_month(df_train, target_dates)

    # weekends -> HOLIDAY
    preds['weekday'] = pd.to_datetime(preds['Date']).dt.weekday
    preds.loc[preds['weekday'] >= 5, 'Predicted_Mode'] = 'HOLIDAY'
    preds.drop(columns=['weekday'], inplace=True)
    return preds

def predict_from_matrix(df_matrix, year, month):
    return matrix_predict_workflow(df_matrix, year, month)

# ---------- Calendar builder ----------
def long_to_matrix(df_long):
    df = df_long.copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df['dstr'] = df['Date'].dt.strftime('%d-%b')
    df['id_name'] = df['Employee_ID'].astype(str) + " - " + df.get('Employee_Name', df['Employee_ID']).astype(str)
    pivot = df.pivot_table(index='id_name', columns='dstr', values='Predicted_Mode', aggfunc=lambda s: s.iloc[0] if len(s) else "")
    pivot = pivot.reset_index().rename(columns={'id_name':'Employee'})
    cols = pivot.columns.tolist()
    first = cols[0]; rest = cols[1:]
    rest_sorted = sorted(rest, key=lambda c: pd.to_datetime(c, format='%d-%b').day if isinstance(c,str) else 999)
    return pivot[[first] + rest_sorted]
