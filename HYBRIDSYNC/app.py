import os
from flask import Flask, render_template, request, redirect, url_for, send_file, flash, session
import pandas as pd
from models import predict_from_matrix, long_to_matrix
from utils import is_matrix_format

# ---------- CONFIG ----------
USERNAME = "admin"
PASSWORD = "admin123"
SAMPLE_FILE_PATH = "/mnt/data/June2025_WorkMode_50Employees_WithNames_WeekendsHoliday.xlsx"
# ----------------------------

app = Flask(__name__)
app.secret_key = "hybridsync_secret_2025"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
PRED_FOLDER = os.path.join(BASE_DIR, "predictions")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PRED_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['PRED_FOLDER'] = PRED_FOLDER

# ----------------- Helpers -----------------
def logged_in():
    return session.get("logged_in", False)

# --------------- Routes --------------------
@app.route('/')
def root():
    if not logged_in():
        return redirect(url_for('login'))
    return redirect(url_for('index'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    # simple hardcoded login
    if request.method == 'POST':
        u = request.form.get('username')
        p = request.form.get('password')
        if u == USERNAME and p == PASSWORD:
            session['logged_in'] = True
            flash("Logged in successfully", "success")
            return redirect(url_for('index'))
        else:
            flash("Invalid credentials", "error")
            return render_template('login.html')
    return render_template('login.html')


@app.route('/logout')
def logout():
    session.clear()
    flash("Logged out", "success")
    return redirect(url_for('login'))


@app.route('/index')
def index():
    if not logged_in():
        return redirect(url_for('login'))
    # show sample file path so user can quickly test
    sample_exists = os.path.exists(SAMPLE_FILE_PATH)
    return render_template('index.html', sample_path=SAMPLE_FILE_PATH if sample_exists else None)


@app.route('/upload', methods=['GET', 'POST'])
def upload_page():
    if not logged_in():
        return redirect(url_for('login'))

    if request.method == 'POST':
        file = request.files.get('file')
        if not file or file.filename == '':
            flash("Please select an Excel (.xlsx/.xls) file.", "error")
            return redirect(request.url)
        if not file.filename.lower().endswith(('.xls', '.xlsx')):
            flash("Only Excel (.xls/.xlsx) files are supported for this matrix flow.", "error")
            return redirect(request.url)

        filename = file.filename
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(save_path)

        # quick check
        try:
            df = pd.read_excel(save_path, sheet_name=0, engine='openpyxl')
        except Exception:
            df = pd.read_excel(save_path, sheet_name=0)

        if not is_matrix_format(df):
            flash("Uploaded file doesn't appear to be matrix/calendar format. Expect columns: Employee_ID, Employee_Name, day-columns.", "error")
            return redirect(request.url)

        flash("File uploaded successfully.", "success")
        return render_template('predict.html', filename=filename)

    return render_template('upload.html')


@app.route('/predict', methods=['POST'])
def predict():
    if not logged_in():
        return redirect(url_for('login'))

    filename = request.form.get('filename')
    year = int(request.form.get('year'))
    month = int(request.form.get('month'))

    if not filename:
        return "<h3>No file specified</h3>", 400

    input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(input_path):
        return f"<h3>Uploaded file missing: {filename}</h3>", 404

    # Read matrix file
    try:
        df_matrix = pd.read_excel(input_path, sheet_name=0, engine='openpyxl')
    except Exception as exc:
        return f"<h3>Unable to read file: {exc}</h3>", 400

    # enforce matrix format
    if not is_matrix_format(df_matrix):
        return "<h3>Input isn't recognized as matrix calendar format. Ensure Employee_ID, Employee_Name and day columns exist.</h3>", 400

    # Run prediction workflow (matrix -> train internally -> predict -> vertical output)
    try:
        df_pred = predict_from_matrix(df_matrix, year, month)  # vertical predictions
    except Exception as exc:
        return f"<h3>Prediction failed: {exc}</h3>", 500

    # Build calendar matrix from vertical predictions
    try:
        cal = long_to_matrix(df_pred)
    except Exception as exc:
        return f"<h3>Failed to build calendar sheet: {exc}</h3>", 500

    # Save outputs
    try:
        out_base = f"pred_{os.path.splitext(filename)[0]}_{year}_{month:02d}"
        xlsx_out = os.path.join(app.config['PRED_FOLDER'], out_base + ".xlsx")

        with pd.ExcelWriter(xlsx_out, engine='openpyxl', datetime_format='yyyy-mm-dd') as writer:
            df_pred.to_excel(writer, index=False, sheet_name='Predictions')
            cal.to_excel(writer, index=False, sheet_name='Calendar')
    except Exception as exc:
        return f"<h3>Failed to save outputs: {exc}</h3>", 500

    # summary for UI
    try:
        summary = df_pred.groupby('Employee_ID')['Predicted_Mode'].apply(lambda s: (s == 'WFO').sum()).reset_index()
        summary.columns = ['Employee_ID', 'WFO_days']
        summary_html = summary.to_html(index=False)
    except Exception:
        summary_html = None

    return render_template('result.html', table_html=summary_html, csv_path=os.path.basename(xlsx_out))


@app.route('/download/<path:filename>')
def download(filename):
    if not logged_in():
        return redirect(url_for('login'))
    path = os.path.join(app.config['PRED_FOLDER'], filename)
    if not os.path.exists(path):
        return "File not found", 404
    return send_file(path, as_attachment=True)


@app.route('/about')
def about():
    if not logged_in():
        return redirect(url_for('login'))
    return render_template('about.html')


@app.route('/contact')
def contact():
    if not logged_in():
        return redirect(url_for('login'))
    return render_template('contact.html')


if __name__ == '__main__':
    app.run(debug=True)
 