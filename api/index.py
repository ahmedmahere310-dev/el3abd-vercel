import os
import json
import base64
import re
import io
import tempfile
from datetime import datetime
from typing import Optional, List, Dict, Any

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.io import to_image
from fastapi import FastAPI, File, UploadFile, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
import requests
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA


# ============================================================
# APP SETUP
# ============================================================
app = FastAPI(title="EL3ABD AI", version="2.0")

# ============================================================
# GEMINI API
# ============================================================
GEMINI_MODEL = "gemini-3.5-flash"

def call_gemini(prompt: str, api_key: str, max_tokens: int = 2000, temperature: float = 0.5) -> tuple:
    if not api_key or len(api_key) < 10:
        return None, "مفتاح API غير صحيح"

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key
    }
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens
        }
    }

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        if resp.status_code != 200:
            return None, f"خطأ Gemini ({resp.status_code}): {resp.text[:200]}"
        data = resp.json()
        text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
        return text, None
    except Exception as e:
        return None, f"خطأ: {str(e)}"


# ============================================================
# DATA PROCESSING
# ============================================================
def load_data_file(file_bytes: bytes, filename: str) -> Optional[pd.DataFrame]:
    name = filename.lower()
    try:
        if name.endswith(('.xlsx', '.xls', '.xlsm')):
            engine = 'xlrd' if name.endswith('.xls') else 'openpyxl'
            return pd.read_excel(io.BytesIO(file_bytes), engine=engine)
        elif name.endswith('.csv'):
            for enc in ['utf-8', 'utf-8-sig', 'cp1256', 'iso-8859-1']:
                try:
                    return pd.read_csv(io.BytesIO(file_bytes), encoding=enc)
                except:
                    continue
            return pd.read_csv(io.BytesIO(file_bytes), encoding='utf-8', errors='replace')
        elif name.endswith('.tsv'):
            return pd.read_csv(io.BytesIO(file_bytes), sep='\t')
        elif name.endswith('.json'):
            return pd.read_json(io.BytesIO(file_bytes))
        elif name.endswith('.parquet'):
            return pd.read_parquet(io.BytesIO(file_bytes))
        else:
            return pd.read_csv(io.BytesIO(file_bytes), sep=None, engine='python')
    except Exception as e:
        return None


def classify_columns(df: pd.DataFrame) -> tuple:
    numeric, categorical, datetime, text = [], [], [], []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            datetime.append(col)
        elif pd.api.types.is_numeric_dtype(s):
            numeric.append(col)
        elif s.nunique(dropna=True) <= 50:
            categorical.append(col)
        else:
            text.append(col)
    return numeric, categorical, datetime, text




# ============================================================
# CLUSTERING
# ============================================================
def build_feature_matrix(df, numeric_cols, categorical_cols):
    transformers = []
    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))
    if categorical_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols))
    if not transformers:
        return None, None
    ct = ColumnTransformer(transformers, remainder='drop')
    work = df[numeric_cols + categorical_cols].copy()
    for c in numeric_cols:
        work[c] = work[c].fillna(work[c].median())
    for c in categorical_cols:
        work[c] = work[c].fillna("Missing").astype(str)
    X = ct.fit_transform(work)
    return X, ct


def choose_k_and_cluster(X, k_min=2, k_max=8):
    n = X.shape[0]
    k_max = max(k_min, min(k_max, n - 1, 10))
    if n < 4 or k_max < 2:
        return [0] * n, None, {}
    scores = {}
    best_k, best_score, best_labels = None, -1, None
    for k in range(k_min, k_max + 1):
        try:
            km = KMeans(n_clusters=k, n_init=10, random_state=42, max_iter=300)
            labels = km.fit_predict(X)
            if len(set(labels)) < 2:
                continue
            score = silhouette_score(X, labels)
            scores[k] = score
            if score > best_score:
                best_score, best_k, best_labels = score, k, labels
        except Exception:
            continue
    if best_labels is None:
        best_labels = [0] * n
    return best_labels.tolist(), best_k, scores


def chart_pca_scatter(X, labels):
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    df_pca = pd.DataFrame({'PC1': coords[:, 0], 'PC2': coords[:, 1], 'Cluster': labels})
    fig = px.scatter(df_pca, x='PC1', y='PC2', color='Cluster',
                     title=f"PCA Scatter ({pca.explained_variance_ratio_.sum()*100:.1f}%)",
                     template='plotly_dark', opacity=0.7)
    return fig


def build_data_summary(df: pd.DataFrame, numeric_cols, categorical_cols, datetime_cols, text_cols) -> str:
    lines = ["📊 ملخص البيانات:"]
    lines.append(f"عدد الصفوف: {len(df):,} | عدد الأعمدة: {len(df.columns)}")
    lines.append(f"أنواع الأعمدة: رقمي({len(numeric_cols)}) | تصنيفي({len(categorical_cols)}) | تاريخ({len(datetime_cols)}) | نص({len(text_cols)})")

    if numeric_cols:
        lines.append("\n📈 الأعمدة الرقمية:")
        for c in numeric_cols[:10]:
            s = df[c].describe()
            lines.append(f"- {c}: متوسط={s.get('mean', 0):.2f}, وسيط={df[c].median():.2f}, "
                        f"أدنى={s.get('min', 0):.2f}, أعلى={s.get('max', 0):.2f}")

    if categorical_cols:
        lines.append("\n🏷️ الأعمدة التصنيفية:")
        for c in categorical_cols[:8]:
            vc = df[c].value_counts(normalize=True).head(3)
            top = ", ".join(f"{i} ({v*100:.0f}%)" for i, v in vc.items())
            lines.append(f"- {c}: {df[c].nunique()} قيمة فريدة، الأكثر: {top}")

    return "\n".join(lines)


# ============================================================
# CHART GENERATION
# ============================================================
def generate_chart(df: pd.DataFrame, chart_type: str, columns: List[str]) -> Optional[str]:
    try:
        fig = None
        if chart_type == "bar" and columns:
            vc = df[columns[0]].value_counts().head(20)
            fig = px.bar(x=vc.index.astype(str), y=vc.values, 
                        title=f"Bar Chart — {columns[0]}", template="plotly_dark")
        elif chart_type == "pie" and columns:
            vc = df[columns[0]].value_counts().head(15)
            fig = px.pie(values=vc.values, names=vc.index.astype(str),
                        title=f"Pie Chart — {columns[0]}", template="plotly_dark")
        elif chart_type == "histogram" and columns:
            fig = px.histogram(df, x=columns[0], nbins=30,
                             title=f"Histogram — {columns[0]}", template="plotly_dark")
        elif chart_type == "scatter" and len(columns) >= 2:
            fig = px.scatter(df, x=columns[0], y=columns[1],
                           title=f"Scatter — {columns[0]} vs {columns[1]}", template="plotly_dark")
        elif chart_type == "pca":
            session = sessions.get(session_id)
            if session and session.get("X"):
                X = np.array(session["X"])
                labels = session.get("labels", [0] * len(X))
                fig = chart_pca_scatter(X, labels)

        elif chart_type == "heatmap":
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_cols) >= 2:
                corr = df[numeric_cols].corr()
                fig = px.imshow(corr, text_auto='.2f', aspect='auto',
                              title="Correlation Heatmap", template="plotly_dark")
        elif chart_type == "box" and columns:
            fig = go.Figure()
            colors = px.colors.qualitative.Set1
            for i, col in enumerate(columns[:10]):
                fig.add_trace(go.Box(y=df[col].dropna(), name=col,
                                   marker_color=colors[i % len(colors)]))
            fig.update_layout(title="Box Plot", template="plotly_dark")

        if fig:
            img_bytes = to_image(fig, format="png", width=1200, height=800, scale=2)
            return base64.b64encode(img_bytes).decode()
    except Exception as e:
        print(f"Chart error: {e}")
    return None


# ============================================================
# AI COMMAND PARSER
# ============================================================
def parse_ai_commands(ai_response: str, df: pd.DataFrame) -> tuple:
    changes = []
    modified_df = df.copy()
    response_text = ai_response
    charts = []

    # Parse COMMANDs
    cmd_pattern = r'\[COMMAND:([^\]]+)\]'
    commands = re.findall(cmd_pattern, ai_response)
    response_text = re.sub(cmd_pattern, '', response_text).strip()

    for cmd_str in commands:
        parts = cmd_str.split('|')
        action = parts[0].strip().lower() if parts else ""

        if action == "fill_missing" and len(parts) >= 2:
            col = parts[1].strip()
            if col in modified_df.columns:
                old_missing = modified_df[col].isna().sum()
                if pd.api.types.is_numeric_dtype(modified_df[col]):
                    modified_df[col] = modified_df[col].fillna(modified_df[col].median())
                else:
                    mode = modified_df[col].mode(dropna=True)
                    modified_df[col] = modified_df[col].fillna(mode.iloc[0] if len(mode) else "غير محدد")
                if old_missing > modified_df[col].isna().sum():
                    changes.append(f"✅ تم ملء القيم الفارغة في '{col}'")

        elif action == "drop_column" and len(parts) >= 2:
            col = parts[1].strip()
            if col in modified_df.columns:
                modified_df = modified_df.drop(columns=[col])
                changes.append(f"✅ تم حذف العمود '{col}'")

        elif action == "rename_column" and len(parts) >= 3:
            old_name, new_name = parts[1].strip(), parts[2].strip()
            if old_name in modified_df.columns:
                modified_df = modified_df.rename(columns={old_name: new_name})
                changes.append(f"✅ تم إعادة تسمية '{old_name}' إلى '{new_name}'")

        elif action == "drop_duplicates":
            old_count = len(modified_df)
            modified_df = modified_df.drop_duplicates()
            dropped = old_count - len(modified_df)
            if dropped > 0:
                changes.append(f"✅ تم حذف {dropped} صف مكرر")

        elif action == "convert_type" and len(parts) >= 3:
            col, target_type = parts[1].strip(), parts[2].strip().lower()
            if col in modified_df.columns:
                try:
                    if target_type == "numeric":
                        modified_df[col] = pd.to_numeric(modified_df[col], errors='coerce')
                    elif target_type == "datetime":
                        modified_df[col] = pd.to_datetime(modified_df[col], errors='coerce')
                    changes.append(f"✅ تم تحويل '{col}' إلى {target_type}")
                except Exception as e:
                    changes.append(f"⚠️ فشل تحويل '{col}': {e}")

        elif action == "filter_outliers" and len(parts) >= 2:
            col = parts[1].strip()
            if col in modified_df.columns and pd.api.types.is_numeric_dtype(modified_df[col]):
                q1, q3 = modified_df[col].quantile([0.25, 0.75])
                iqr = q3 - q1
                old_count = len(modified_df)
                modified_df = modified_df[
                    (modified_df[col] >= q1 - 1.5*iqr) & 
                    (modified_df[col] <= q3 + 1.5*iqr) | modified_df[col].isna()
                ]
                dropped = old_count - len(modified_df)
                if dropped > 0:
                    changes.append(f"✅ تم حذف {dropped} قيمة شاذة من '{col}'")

    # Parse CHARTs
    chart_pattern = r'\[CHART:([^\]]+)\]'
    chart_cmds = re.findall(chart_pattern, ai_response)
    response_text = re.sub(chart_pattern, '', response_text).strip()

    for chart_str in chart_cmds:
        parts = chart_str.split('|')
        chart_type = parts[0].strip().lower() if parts else "bar"
        columns = [p.strip() for p in parts[1:]] if len(parts) > 1 else []
        img_b64 = generate_chart(modified_df, chart_type, columns)
        if img_b64:
            charts.append({"type": chart_type, "columns": columns, "image": img_b64})

    return modified_df, changes, charts, response_text


# ============================================================
# STATELESS DATA ROUND-TRIP (Vercel serverless has no shared memory
# across function instances, so we can't rely on `sessions` alone —
# the client holds the source of truth and resends it each request)
# ============================================================
def df_to_csv_b64(df: pd.DataFrame) -> str:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return base64.b64encode(buf.getvalue().encode('utf-8-sig')).decode('ascii')


def csv_b64_to_df(data_csv_b64: str) -> pd.DataFrame:
    raw = base64.b64decode(data_csv_b64)
    return pd.read_csv(io.BytesIO(raw), encoding='utf-8-sig')


# ============================================================
# IN-MEMORY STORAGE (best-effort cache only — a warm serverless
# instance may reuse this, but it must never be the only source
# of truth; every endpoint below also accepts data_csv from the
# client so it still works correctly on a cold instance)
# ============================================================
sessions = {}



# ============================================================
# HTML TEMPLATE
# ============================================================
HTML_TEMPLATE = """
<!DOCTYPE html>
<html dir="rtl" lang="ar">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>EL3ABD AI — تحليل بيانات المقاولات</title>
    <link href="https://fonts.googleapis.com/css2?family=Noto+Sans+Arabic:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; font-family: 'Noto Sans Arabic', 'Segoe UI', sans-serif; }
        body { background: #0e1117; color: #e0e0e0; min-height: 100vh; direction: rtl; }

        .header { text-align: center; padding: 40px 20px 20px; background: linear-gradient(180deg, rgba(99,110,250,0.1), transparent); }
        .header h1 { font-size: 3.2rem; font-weight: 800; background: linear-gradient(90deg, #636EFA, #EF553B, #c9a227); background-size: 200% auto; -webkit-background-clip: text; -webkit-text-fill-color: transparent; animation: gradientShift 6s ease-in-out infinite; }
        @keyframes gradientShift { 0% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } 100% { background-position: 0% 50%; } }
        .header p { color: #888; font-size: 1.2rem; margin-top: 8px; }

        .container { max-width: 1200px; margin: 0 auto; padding: 20px; }

        .card { background: #1c1f26; border: 1px solid rgba(201,162,39,0.15); border-radius: 16px; padding: 24px; margin-bottom: 20px; }
        .card-title { font-size: 1.2rem; font-weight: 700; color: #c9a227; margin-bottom: 16px; }

        .upload-box { border: 2px dashed rgba(201,162,39,0.4); border-radius: 16px; padding: 50px 30px; text-align: center; background: linear-gradient(145deg, rgba(99,110,250,0.05), rgba(201,162,39,0.03)); transition: all 0.3s ease; cursor: pointer; }
        .upload-box:hover { border-color: #c9a227; transform: translateY(-2px); }
        .upload-box h3 { font-size: 1.3rem; margin-bottom: 15px; color: #c9a227; }
        .upload-box input[type="file"] { display: none; }
        .btn { display: inline-block; padding: 12px 30px; background: linear-gradient(135deg, #636EFA, #c9a227); border: none; border-radius: 10px; color: white; font-size: 1rem; font-weight: 600; cursor: pointer; transition: all 0.2s; }
        .btn:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(99,110,250,0.4); }
        .btn:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }

        .input { width: 100%; padding: 12px 16px; background: #1c1f26; border: 1px solid rgba(201,162,39,0.3); border-radius: 10px; color: white; font-size: 0.95rem; }
        .input:focus { outline: none; border-color: #c9a227; }

        .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin-bottom: 25px; }
        .metric-card { background: linear-gradient(145deg, rgba(99,110,250,0.1), rgba(201,162,39,0.05)); border: 1px solid rgba(201,162,39,0.2); border-radius: 14px; padding: 20px; text-align: center; transition: all 0.2s; }
        .metric-card:hover { transform: translateY(-3px); border-color: rgba(201,162,39,0.5); }
        .metric-value { font-size: 2rem; font-weight: 700; color: #c9a227; }
        .metric-label { font-size: 0.9rem; color: #888; margin-top: 4px; }

        .tabs { display: flex; gap: 5px; margin-bottom: 20px; border-bottom: 1px solid rgba(201,162,39,0.2); }
        .tab { padding: 12px 24px; background: none; border: none; color: #888; font-size: 0.95rem; font-weight: 600; cursor: pointer; border-bottom: 2px solid transparent; transition: all 0.2s; }
        .tab:hover { color: #c9a227; }
        .tab.active { color: #c9a227; border-bottom-color: #c9a227; }

        .tab-content { display: none; }
        .tab-content.active { display: block; }

        .chat-container { background: #1c1f26; border: 1px solid rgba(201,162,39,0.15); border-radius: 16px; padding: 20px; margin-bottom: 25px; }
        .chat-header { font-size: 1.2rem; font-weight: 700; margin-bottom: 15px; color: #c9a227; }
        .chat-messages { max-height: 400px; overflow-y: auto; margin-bottom: 15px; }
        .message { padding: 12px 16px; margin: 8px 0; border-radius: 12px; line-height: 1.6; }
        .message.user { background: rgba(99,110,250,0.15); margin-left: 50px; }
        .message.ai { background: rgba(201,162,39,0.08); margin-right: 50px; }
        .message .role { font-size: 0.75rem; font-weight: 700; margin-bottom: 4px; color: #888; }
        .message .content { font-size: 0.95rem; }
        .message .changes { margin-top: 8px; padding: 8px; background: rgba(74,222,128,0.1); border-radius: 6px; font-size: 0.85rem; }

        .chat-input-area { display: flex; gap: 10px; }
        .quick-actions { display: flex; flex-wrap: wrap; gap: 8px; margin: 15px 0; }
        .quick-btn { padding: 8px 16px; background: linear-gradient(135deg, rgba(99,110,250,0.15), rgba(201,162,39,0.1)); border: 1px solid rgba(201,162,39,0.25); border-radius: 20px; color: #c9a227; font-size: 0.85rem; cursor: pointer; transition: all 0.2s; }
        .quick-btn:hover { background: linear-gradient(135deg, rgba(99,110,250,0.25), rgba(201,162,39,0.2)); transform: translateY(-1px); }

        .charts-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 20px; margin-top: 20px; }
        .chart-card { background: #1c1f26; border: 1px solid rgba(201,162,39,0.15); border-radius: 12px; padding: 15px; text-align: center; }
        .chart-card img { max-width: 100%; border-radius: 8px; }

        .change-log { margin: 15px 0; }
        .change-item { background: rgba(99,110,250,0.05); border-right: 3px solid #636EFA; padding: 8px 12px; margin: 4px 0; border-radius: 0 8px 8px 0; font-size: 0.85rem; }

        .loading { display: none; text-align: center; padding: 20px; }
        .loading.active { display: block; }
        .spinner { width: 40px; height: 40px; border: 3px solid rgba(201,162,39,0.3); border-top-color: #c9a227; border-radius: 50%; animation: spin 1s linear infinite; margin: 0 auto 10px; }
        @keyframes spin { to { transform: rotate(360deg); } }

        .data-table { overflow-x: auto; margin: 20px 0; }
        .data-table table { width: 100%; border-collapse: collapse; }
        .data-table th, .data-table td { padding: 10px; text-align: right; border-bottom: 1px solid rgba(201,162,39,0.1); }
        .data-table th { background: rgba(99,110,250,0.1); font-weight: 600; }
        .data-table tr:hover { background: rgba(99,110,250,0.03); }

        .export-section { margin: 20px 0; text-align: center; }

        .status { padding: 10px 16px; border-radius: 8px; margin: 10px 0; font-size: 0.9rem; }
        .status.success { background: rgba(74,222,128,0.1); color: #4ade80; }
        .status.error { background: rgba(239,68,68,0.1); color: #ef4444; }
        .status.info { background: rgba(99,110,250,0.1); color: #636EFA; }

        @media (max-width: 768px) {
            .header h1 { font-size: 2rem; }
            .metrics { grid-template-columns: repeat(2, 1fr); }
            .charts-grid { grid-template-columns: 1fr; }
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>🏗️ EL3ABD AI</h1>
        <p>مساعدك الذكي لتحليل بيانات المقاولات والإنشاءات</p>
    </div>

    <div class="container">
        <!-- API Key Section -->
        <div class="card" id="apiKeySection">
            <div class="card-title">🔑 مفتاح Gemini API</div>
            <input type="password" class="input" id="apiKeyInput" placeholder="أدخل مفتاح Gemini API..." />
            <button class="btn" onclick="saveApiKey()" style="margin-top: 10px;">💾 حفظ المفتاح</button>
            <div id="keyStatus" class="status info" style="margin-top: 10px;">ℹ️ المفتاح مطلوب للمحادثة الذكية</div>
        </div>

        <!-- Upload Section -->
        <div class="card" id="uploadSection">
            <div class="upload-box" onclick="document.getElementById('fileInput').click()">
                <h3>📁 ارفع ملف البيانات</h3>
                <p>CSV, Excel, JSON, Parquet وأكتر</p>
                <button class="btn">اختر الملف</button>
                <input type="file" id="fileInput" accept=".csv,.xlsx,.xls,.json,.parquet,.tsv" onchange="handleFileUpload(event)" />
            </div>
        </div>

        <!-- Dashboard -->
        <div id="dashboard" style="display: none;">
            <!-- Metrics -->
            <div class="metrics" id="metrics"></div>

            <!-- Change Log -->
            <div id="changeLog"></div>

            <!-- Tabs -->
            <div class="tabs">
                <button class="tab active" onclick="switchTab('overview')">📊 نظرة عامة</button>
                <button class="tab" onclick="switchTab('data')">📋 البيانات</button>
                <button class="tab" onclick="switchTab('charts')">📈 الرسوم</button>
                <button class="tab" onclick="switchTab('chat')">💬 المحادثة</button>
                <button class="tab" onclick="switchTab('export')">📥 التصدير</button>
            </div>

            <!-- Overview Tab -->
            <div class="tab-content active" id="tab-overview">
                <div class="card">
                    <div class="card-title">📊 ملخص البيانات</div>
                    <div id="overviewContent"></div>
                </div>
            </div>

            <!-- Data Tab -->
            <div class="tab-content" id="tab-data">
                <div class="card">
                    <div class="card-title">📋 معاينة البيانات</div>
                    <div class="data-table" id="dataTable"></div>
                </div>
            </div>

            <!-- Charts Tab -->
            <div class="tab-content" id="tab-charts">
                <div class="card">
                    <div class="card-title">📈 الرسوم البيانية</div>
                    <div class="charts-grid" id="chartsGrid"></div>
                </div>
            </div>

            <!-- Chat Tab -->
            <div class="tab-content" id="tab-chat">
                <div class="chat-container">
                    <div class="chat-header">💬 المحادثة الذكية</div>
                    <div class="chat-messages" id="chatMessages"></div>
                    <div class="quick-actions" id="quickActions"></div>
                    <div class="chat-input-area">
                        <input type="text" class="input" id="chatInput" placeholder="اسألني عن البيانات..." onkeydown="if(event.key==='Enter')sendMessage()" />
                        <button class="btn" id="sendBtn" onclick="sendMessage()">إرسال</button>
                    </div>
                </div>
                <div class="loading" id="loading">
                    <div class="spinner"></div>
                    <p>🤖 بيفكر...</p>
                </div>
            </div>

            <!-- Export Tab -->
            <div class="tab-content" id="tab-export">
                <div class="card">
                    <div class="card-title">📥 تصدير البيانات</div>
                    <div class="export-section">
                        <button class="btn" onclick="exportCSV()">📥 تحميل CSV</button>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        let sessionId = null;
        let apiKey = localStorage.getItem('el3abd_api_key') || '';
        let currentData = null;
        let currentDataCSV = null;
        let messageHistory = [];

        // Initialize
        if (apiKey) {
            document.getElementById('apiKeyInput').value = apiKey;
            document.getElementById('keyStatus').textContent = '✅ مفتاح API محفوظ';
            document.getElementById('keyStatus').className = 'status success';
        }

        function saveApiKey() {
            const key = document.getElementById('apiKeyInput').value.trim();
            if (key.length < 20) {
                showStatus('⚠️ المفتاح قصير جداً', 'error');
                return;
            }
            localStorage.setItem('el3abd_api_key', key);
            apiKey = key;
            document.getElementById('keyStatus').textContent = '✅ تم حفظ المفتاح بنجاح!';
            document.getElementById('keyStatus').className = 'status success';
        }

        function showStatus(msg, type) {
            const status = document.getElementById('keyStatus');
            status.textContent = msg;
            status.className = 'status ' + type;
        }

        async function handleFileUpload(event) {
            const file = event.target.files[0];
            if (!file) return;

            const formData = new FormData();
            formData.append('file', file);

            document.getElementById('uploadSection').style.display = 'none';
            document.getElementById('dashboard').style.display = 'block';

            try {
                const response = await fetch('/upload', { method: 'POST', body: formData });
                const data = await response.json();

                if (data.error) {
                    showStatus('❌ ' + data.error, 'error');
                    return;
                }

                sessionId = data.session_id;
                currentData = data;
                currentDataCSV = data.data_csv;

                // Show metrics
                document.getElementById('metrics').innerHTML = `
                    <div class="metric-card"><div class="metric-value">${data.rows.toLocaleString()}</div><div class="metric-label">الصفوف</div></div>
                    <div class="metric-card"><div class="metric-value">${data.columns}</div><div class="metric-label">الأعمدة</div></div>
                    <div class="metric-card"><div class="metric-value">${data.numeric_cols}</div><div class="metric-label">رقمية</div></div>
                    <div class="metric-card"><div class="metric-value">${data.categorical_cols}</div><div class="metric-label">تصنيفية</div></div>
                `;

                // Show overview
                document.getElementById('overviewContent').innerHTML = `
                    <p><strong>📁 الملف:</strong> ${data.filename}</p>
                    <p><strong>📊 الأنواع:</strong> رقمي(${data.numeric_cols}) | تصنيفي(${data.categorical_cols}) | تاريخ(${data.datetime_cols}) | نص(${data.text_cols})</p>
                `;

                // Show data preview
                let tableHtml = '<table><thead><tr>';
                data.preview.columns.forEach(col => tableHtml += `<th>${col}</th>`);
                tableHtml += '</tr></thead><tbody>';
                data.preview.data.forEach(row => {
                    tableHtml += '<tr>';
                    row.forEach(cell => tableHtml += `<td>${cell !== null ? cell : ''}</td>`);
                    tableHtml += '</tr>';
                });
                tableHtml += '</tbody></table>';
                document.getElementById('dataTable').innerHTML = tableHtml;

                // Setup quick actions
                const quickActions = [
                    '📊 حلللي البيانات',
                    '🔍 اكتشف المشاكل',
                    '📈 اقترح رسوم بيانية',
                    '💡 اقترح تحسينات',
                    '🧹 نظف البيانات',
                    '📉 شوف الاتجاهات'
                ];
                document.getElementById('quickActions').innerHTML = quickActions.map(q => 
                    `<button class="quick-btn" onclick="sendQuickMessage('${q}')">${q}</button>`
                ).join('');

                addMessage('ai', '✅ تم تحميل البيانات بنجاح! اسألني أي حاجة عنها.');

                // Auto-generate some charts
                generateInitialCharts(data);

            } catch (e) {
                showStatus('❌ خطأ في رفع الملف: ' + e.message, 'error');
            }
        }

        async function generateInitialCharts(data) {
            // Request some default charts
            const chartsGrid = document.getElementById('chartsGrid');
            chartsGrid.innerHTML = '<p>⏳ جاري إنشاء الرسوم البيانية...</p>';
        }

        function switchTab(tabName) {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
            event.target.classList.add('active');
            document.getElementById('tab-' + tabName).classList.add('active');
        }

        function addMessage(role, content, changes) {
            const div = document.createElement('div');
            div.className = `message ${role}`;
            let html = `<div class="role">${role === 'user' ? '👤 أنت' : '🤖 EL3ABD AI'}</div>`;
            html += `<div class="content">${content.replace(/\n/g, '<br>')}</div>`;
            if (changes && changes.length > 0) {
                html += `<div class="changes">${changes.map(c => `<div class="change-item">${c}</div>`).join('')}</div>`;
            }
            div.innerHTML = html;
            document.getElementById('chatMessages').appendChild(div);
            document.getElementById('chatMessages').scrollTop = document.getElementById('chatMessages').scrollHeight;
            messageHistory.push({ role: role === 'user' ? 'user' : 'ai', content: content });
        }

        async function sendMessage() {
            const input = document.getElementById('chatInput');
            const message = input.value.trim();
            if (!message || !sessionId) return;
            if (!apiKey) { showStatus('🔑 أدخل مفتاح API الأول', 'error'); return; }
            if (!currentDataCSV) { addMessage('ai', '❌ البيانات مش محمّلة، ارفع الملف تاني'); return; }

            input.value = '';
            addMessage('user', message);

            document.getElementById('loading').classList.add('active');
            document.getElementById('sendBtn').disabled = true;

            try {
                const response = await fetch('/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        session_id: sessionId,
                        message: message,
                        api_key: apiKey,
                        data_csv: currentDataCSV,
                        history: messageHistory.slice(-6)
                    })
                });

                const data = await response.json();

                if (data.error) {
                    addMessage('ai', '❌ ' + data.error);
                } else {
                    addMessage('ai', data.response, data.changes);

                    // Keep our local copy of the data in sync with any changes the AI made
                    if (data.data_csv) {
                        currentDataCSV = data.data_csv;
                    }
                    if (data.rows !== undefined && data.columns !== undefined) {
                        const rowsEl = document.querySelector('#metrics .metric-card:nth-child(1) .metric-value');
                        const colsEl = document.querySelector('#metrics .metric-card:nth-child(2) .metric-value');
                        if (rowsEl) rowsEl.textContent = data.rows.toLocaleString();
                        if (colsEl) colsEl.textContent = data.columns;
                    }

                    // Render charts
                    if (data.charts && data.charts.length > 0) {
                        const chartsGrid = document.getElementById('chartsGrid');
                        chartsGrid.innerHTML = '';
                        data.charts.forEach(chart => {
                            const div = document.createElement('div');
                            div.className = 'chart-card';
                            div.innerHTML = `<img src="data:image/png;base64,${chart.image}" alt="${chart.type}" />`;
                            chartsGrid.appendChild(div);
                        });
                    }

                    // Update change log
                    if (data.changes && data.changes.length > 0) {
                        const logDiv = document.getElementById('changeLog');
                        logDiv.innerHTML = '<div class="card"><div class="card-title">📋 سجل التعديلات</div>' + 
                            data.changes.map(c => `<div class="change-item">${c}</div>`).join('') + '</div>';
                    }
                }
            } catch (e) {
                addMessage('ai', '❌ خطأ: ' + e.message);
            } finally {
                document.getElementById('loading').classList.remove('active');
                document.getElementById('sendBtn').disabled = false;
            }
        }

        function sendQuickMessage(message) {
            document.getElementById('chatInput').value = message;
            sendMessage();
        }

        async function exportCSV() {
            if (!currentDataCSV) return;

            try {
                const response = await fetch('/export', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ data_csv: currentDataCSV, filename: 'EL3ABD_Data.csv' })
                });
                const blob = await response.blob();
                const url = window.URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = 'EL3ABD_Data.csv';
                a.click();
            } catch (e) {
                showStatus('❌ خطأ في التصدير: ' + e.message, 'error');
            }
        }
    </script>
</body>
</html>
"""


# ============================================================
# API ENDPOINTS
# ============================================================
@app.get("/", response_class=HTMLResponse)
async def home():
    return HTML_TEMPLATE

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        df = load_data_file(contents, file.filename)

        if df is None:
            return JSONResponse({"error": "فشل في قراءة الملف"}, status_code=400)

        df = df.dropna(axis=1, how='all')

        numeric_cols, categorical_cols, datetime_cols, text_cols = classify_columns(df)

        session_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')

        sessions[session_id] = {
            "df": df,
            "filename": file.filename,
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "datetime_cols": datetime_cols,
            "text_cols": text_cols,
            "change_log": [],
            "messages": []
        }

        preview_df = df.head(10)
        preview_data = []
        for _, row in preview_df.iterrows():
            preview_data.append([str(v) if pd.notna(v) else None for v in row.values])

        return {
            "session_id": session_id,
            "filename": file.filename,
            "rows": len(df),
            "columns": len(df.columns),
            "numeric_cols": len(numeric_cols),
            "categorical_cols": len(categorical_cols),
            "datetime_cols": len(datetime_cols),
            "text_cols": len(text_cols),
            "data_csv": df_to_csv_b64(df),
                    
        # Clustering
        X, ct = build_feature_matrix(df, numeric_cols, categorical_cols)
        if X is not None and len(df) >= 4:
            labels, best_k, sil_scores = choose_k_and_cluster(X)
            df['Cluster'] = labels
        else:
            labels = [0] * len(df)
            best_k = None

"labels": labels,
            "best_k": best_k,
            "X": X.tolist() if X is not None else None,
            "preview": {
                "columns": list(df.columns),
                "data": preview_data
            }
        }

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/chat")
async def chat_endpoint(request: Request):
    try:
        data = await request.json()
        session_id = data.get("session_id")
        message = data.get("message")
        api_key = data.get("api_key")
        data_csv = data.get("data_csv")
        client_history = data.get("history", [])

        if not data_csv:
            return JSONResponse({"error": "البيانات مش موجودة، جرب ترفع الملف تاني"}, status_code=400)

        try:
            df = csv_b64_to_df(data_csv)
        except Exception:
            return JSONResponse({"error": "تعذر قراءة البيانات المرسلة من المتصفح"}, status_code=400)

        numeric_cols, categorical_cols, datetime_cols, text_cols = classify_columns(df)

        data_summary = build_data_summary(df, numeric_cols, categorical_cols, datetime_cols, text_cols)

        history = "\n".join([f"{'المستخدم' if m.get('role')=='user' else 'المساعد'}: {m.get('content','')}"
                             for m in client_history[-6:]])

        prompt = f"""أنت محلل بيانات محترف لشركة مقاولات. بتتكلم بالعربي المصري.

بيانات الشركة:
{data_summary}

سجل المحادثة:
{history}

السؤال: {message}

=== أوامر التحكم ===
[COMMAND:fill_missing|اسم_العمود] - ملء القيم الفارغة
[COMMAND:drop_column|اسم_العمود] - حذف عمود
[COMMAND:rename_column|قديم|جديد] - إعادة تسمية
[COMMAND:drop_duplicates] - حذف التكرار
[COMMAND:convert_type|عمود|numeric/datetime/category] - تحويل نوع
[COMMAND:filter_outliers|عمود] - حذف القيم الشاذة
[COMMAND:create_column|جديد|صيغة] - إنشاء عمود جديد

=== أوامر الرسوم ===
[CHART:bar|عمود] - رسم أعمدة
[CHART:pie|عمود] - رسم دائري
[CHART:histogram|عمود] - توزيع تكراري
[CHART:scatter|x|y] - مخطط مبعثر
[CHART:heatmap] - خريطة حرارية
[CHART:box|عمود1,عمود2] - صندوق وبيانات

رد باختصار ووضوح:"""

        ai_response, error = call_gemini(prompt, api_key, max_tokens=2000)

        if error:
            return JSONResponse({"error": error}, status_code=400)

        modified_df, changes, charts, clean_text = parse_ai_commands(ai_response, df)

        # best-effort cache; not relied upon for correctness
        if session_id:
            sessions[session_id] = {
                "df": modified_df,
                "numeric_cols": numeric_cols,
                "categorical_cols": categorical_cols,
                "datetime_cols": datetime_cols,
                "text_cols": text_cols,
            }

        return {
            "response": clean_text,
            "changes": changes,
            "charts": charts,
            "data_csv": df_to_csv_b64(modified_df),
            "rows": len(modified_df),
            "columns": len(modified_df.columns)
        }

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/export")
async def export_csv(request: Request):
    try:
        data = await request.json()
        data_csv = data.get("data_csv")
        filename = data.get("filename") or "EL3ABD_Data.csv"
        if not data_csv:
            return JSONResponse({"error": "مفيش بيانات للتصدير — ارفع ملف الأول"}, status_code=400)
        raw = base64.b64decode(data_csv)
        return Response(
            content=raw,
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
