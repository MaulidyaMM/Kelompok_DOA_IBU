import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve
)

# ------------------------------------------------------------
# KONFIGURASI HALAMAN & TEMA
# ------------------------------------------------------------
st.set_page_config(
    page_title="Dashboard Analisis DND",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');

:root {
    --cream: #F8F5EF;
    --paper: #FFFEFA;
    --brown: #745743;
    --brown-dark: #49372D;
    --sage: #829581;
    --sage-light: #E8EEE5;
    --sand: #E9DDCE;
    --ink: #28352F;
}
.stApp { background: var(--cream); color: var(--ink); font-family: 'DM Sans', sans-serif; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#E9E2D7 0%,#F1EDE5 100%); border-right: 1px solid #D9CBBB; }
[data-testid="stSidebar"] * { color: #49372D; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1450px; }
h1,h2,h3 { color: var(--brown-dark) !important; font-family: 'DM Sans', sans-serif !important; }
h1 { font-weight: 800 !important; letter-spacing: -1.2px; }
h2 { font-weight: 750 !important; letter-spacing: -.5px; }
p, label, span, div { font-family: 'DM Sans', sans-serif; }
.hero {
    background: linear-gradient(120deg,#FDFBF6 0%,#E9EEE5 100%);
    border: 1px solid #D8DFD3; border-left: 7px solid #829581;
    border-radius: 22px; padding: 27px 30px; margin: 5px 0 22px 0;
    box-shadow: 0 8px 24px rgba(78,64,48,.05);
}
.eyebrow { color:#829581; font-weight:800; letter-spacing:2px; font-size:11px; text-transform:uppercase; }
.hero-title { color:#49372D; font-family:'Playfair Display',serif; font-size:34px; line-height:1.2; font-weight:700; margin:7px 0; }
.hero-sub { color:#6F7168; font-size:15px; line-height:1.7; }
.section-kicker { color:#829581; font-size:11px; font-weight:800; letter-spacing:1.5px; text-transform:uppercase; margin-bottom:5px; }
.metric-card {
    background:#FFFEFA; border:1px solid #E6DED2; border-radius:17px;
    padding:17px 18px; min-height:115px; box-shadow:0 5px 18px rgba(75,58,43,.045);
}
.metric-label { color:#827568; font-size:12px; font-weight:700; letter-spacing:.4px; text-transform:uppercase; }
.metric-value { color:#49372D; font-size:29px; font-weight:800; margin-top:8px; }
.metric-note { color:#829581; font-size:12px; margin-top:2px; }
.note-card {
    background:#EAF0E7; border:1px solid #D4E0D0; border-radius:16px;
    padding:17px 20px; color:#425342; line-height:1.65; margin:12px 0 18px 0;
}
.soft-card {
    background:#FFFEFA; border:1px solid #E6DED2; border-radius:18px;
    padding:18px 20px; margin-bottom:12px;
}
div[data-testid="stMetric"] {
    background:#FFFEFA; border:1px solid #E6DED2; border-left:5px solid #829581;
    padding:14px 16px; border-radius:15px; box-shadow:0 4px 14px rgba(75,58,43,.04);
}
.stButton > button, .stDownloadButton > button {
    background:#745743; color:white; border:0; border-radius:12px;
    padding:.55rem 1rem; font-weight:700;
}
.stButton > button:hover, .stDownloadButton > button:hover { background:#5D4637; color:white; border:0; }
div[data-testid="stTabs"] button[aria-selected="true"] { color:#745743; border-bottom-color:#829581; }
hr { border-color:#E2D8CB; }
.small-muted { color:#827568; font-size:12px; }
</style>
""", unsafe_allow_html=True)


# Tipografi grafik agar angka, label, dan judul konsisten serta mudah dibaca
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.autolayout": True,
})

# ------------------------------------------------------------
# DATASET
# ------------------------------------------------------------
FILE_NAME = "Data Set Kelompok Doa Ibu FIKS.xlsx"
SHEET_NAME = "Form Responses 1"

@st.cache_data(show_spinner=False)
def load_data():
    return pd.read_excel(FILE_NAME, sheet_name=SHEET_NAME)

try:
    df = load_data()
except Exception:
    st.error("Dataset belum ditemukan. Pastikan file Excel berada di folder yang sama dengan app.py.")
    st.stop()

if df.shape[1] < 22:
    st.error("Struktur dataset tidak sesuai. Dataset membutuhkan minimal 22 kolom.")
    st.stop()

# Mengikuti struktur notebook penelitian
X_all = df.iloc[:, 7:21].copy()
y_raw = pd.to_numeric(df.iloc[:, 21], errors="coerce")
numeric_positions = [0, 1, 2, 3, 7, 9]
X = X_all.iloc[:, numeric_positions].copy()
X.columns = [
    "Durasi fokus (jam)",
    "Pemakaian perangkat (jam/hari)",
    "Frekuensi aktivasi DND",
    "Durasi DND aktif (jam)",
    "Cek notifikasi sebelum DND (kali/jam)",
    "Fokus tanpa cek notifikasi saat DND (jam)"
]
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors="coerce")

valid = y_raw.isin([1, 2, 3, 4, 5])
X = X.loc[valid].reset_index(drop=True)
y_raw = y_raw.loc[valid].reset_index(drop=True)
y = y_raw.map({1: 0, 2: 0, 3: 0, 4: 1, 5: 1}).astype(int)
target_names = {0: "Tidak Efektif", 1: "Efektif"}
target_label = y.map(target_names)

if len(X) != 150:
    st.warning(f"Jumlah data valid saat ini {len(X)} responden. Angka hasil dapat berbeda jika dataset yang diunggah berbeda.")

# ------------------------------------------------------------
# MODEL: 70:30, STRATIFIED, PIPELINE
# ------------------------------------------------------------
preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

@st.cache_resource(show_spinner="Sedang melatih tiga model klasifikasi...")
def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    log_model = Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("classifier", LogisticRegression(max_iter=1500, random_state=42))
    ])
    log_model.fit(X_train, y_train)

    knn_pipe = Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("classifier", KNeighborsClassifier())
    ])
    knn_grid = GridSearchCV(
        knn_pipe,
        {
            "classifier__n_neighbors": [3, 5, 7, 9, 11, 13],
            "classifier__weights": ["uniform", "distance"],
            "classifier__metric": ["euclidean", "manhattan"]
        },
        cv=cv, scoring="roc_auc", n_jobs=1
    )
    knn_grid.fit(X_train, y_train)
    knn_model = knn_grid.best_estimator_

    tree_pipe = Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("classifier", DecisionTreeClassifier(random_state=42))
    ])
    tree_grid = GridSearchCV(
        tree_pipe,
        {
            "classifier__criterion": ["gini", "entropy"],
            "classifier__max_depth": [2, 3, 4, 5, 6, None],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [2, 4, 8]
        },
        cv=cv, scoring="roc_auc", n_jobs=1
    )
    tree_grid.fit(X_train, y_train)
    tree_model = tree_grid.best_estimator_

    models = {
        "Logistic Regression": log_model,
        "KNN (Tuned)": knn_model,
        "Decision Tree (Tuned)": tree_model
    }

    probs = {}
    metrics = {}
    for name, model in models.items():
        p = model.predict_proba(X_test)[:, 1]
        probs[name] = p
        pred = (p >= 0.5).astype(int)
        metrics[name] = {
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1-Score": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, p)
        }

    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"ROC-AUC": "roc_auc", "F1-Score": "f1", "Accuracy": "accuracy"}
    cv_scores = {}
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv5, scoring=scoring, n_jobs=1)
        cv_scores[name] = {
            "ROC-AUC": scores["test_ROC-AUC"].mean(),
            "F1-Score": scores["test_F1-Score"].mean(),
            "Accuracy": scores["test_Accuracy"].mean()
        }
    ranking = pd.DataFrame(cv_scores).T.sort_values(
        ["ROC-AUC", "F1-Score"], ascending=False
    )
    return (X_train, X_test, y_train, y_test, models, metrics, probs,
            ranking, knn_grid.best_params_, tree_grid.best_params_)

try:
    (X_train, X_test, y_train, y_test, models, metrics, probabilities,
     ranking, best_knn, best_tree) = train_models(X, y)
except Exception as e:
    st.error("Model belum dapat dilatih. Periksa format dataset dan distribusi target.")
    st.exception(e)
    st.stop()

# ------------------------------------------------------------
# SIDEBAR NAVIGASI
# ------------------------------------------------------------
page = st.sidebar.radio(
    "JELAJAHI DASHBOARD",
    ["🏡 Beranda", "🗂️ Data Penelitian", "🔎 Eksplorasi Data",
     "🧠 Logistic Regression", "📍 K-Nearest Neighbors",
     "🌳 Decision Tree", "⚖️ Perbandingan Model", "✨ Simulasi Prediksi"],
    label_visibility="visible"
)
st.sidebar.markdown("---")
st.sidebar.markdown("### Tentang data")
st.sidebar.write(f"👥 **{len(X)}** responden valid")
st.sidebar.write(f"🧪 **{len(X_train)}** data training")
st.sidebar.write(f"🎯 **{len(X_test)}** data testing")
st.sidebar.caption("Pembagian 70:30 • random_state 42 • stratified")
st.sidebar.markdown("---")
st.sidebar.caption("Analisis fokus dan produktivitas mahasiswa")

# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------
def hero(kicker, title, subtitle):
    st.markdown(f"""
    <div class="hero">
      <div class="eyebrow">{kicker}</div>
      <div class="hero-title">{title}</div>
      <div class="hero-sub">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)

def metric_card(label, value, note=""):
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">{label}</div>
      <div class="metric-value">{value}</div>
      <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)

def section(title, desc=None):
    st.markdown(f"## {title}")
    if desc:
        st.caption(desc)

def styled_fig(fig):
    fig.patch.set_facecolor("#FFFEFA")
    return fig

# ------------------------------------------------------------
# PAGE: BERANDA
# ------------------------------------------------------------
if page == "🏡 Beranda":
    hero("ANALISIS DATA EKSPLORASI",
         "Analisis Penggunaan Fitur Do Not Disturb",
         "Analisis penggunaan fitur Do Not Disturb (DND) terhadap fokus dan produktivitas mahasiswa UPN “Veteran” Jawa Timur.")
    st.markdown("""
    <div class="note-card">
    🌱 <b>Selamat datang!</b> Dashboard ini menyajikan eksplorasi data responden,
    penerapan tiga algoritma klasifikasi, evaluasi performa, serta simulasi prediksi
    berdasarkan pola pada dataset penelitian.
    </div>
    """, unsafe_allow_html=True)

    a,b,c,d = st.columns(4)
    with a: metric_card("Total responden", f"{len(X)}", "Data valid")
    with b: metric_card("Data training", f"{len(X_train)}", "70% dari data")
    with c: metric_card("Data testing", f"{len(X_test)}", "30% dari data")
    with d: metric_card("Variabel prediktor", "6", "Fitur numerik")

    section("Gambaran penelitian", "Gunakan menu navigasi untuk melihat data, eksplorasi, pemodelan, dan evaluasi hasil analisis.")
    left,right = st.columns([1.1,1])
    with left:
        st.markdown("""
        <div class="soft-card">
        <h3>🎯 Tujuan analisis</h3>
        Mengelompokkan efektivitas penggunaan DND menjadi dua kategori berdasarkan
        enam karakteristik penggunaan perangkat dan kebiasaan fokus responden.
        <hr>
        <b>Target klasifikasi</b><br>
        0 · Tidak Efektif &nbsp;&nbsp; | &nbsp;&nbsp; 1 · Efektif
        </div>
        """, unsafe_allow_html=True)
    with right:
        dist = target_label.value_counts().reindex(["Efektif","Tidak Efektif"]).fillna(0)
        fig,ax=plt.subplots(figsize=(5,3))
        bars=ax.bar(dist.index,dist.values,color=["#829581","#B99A7C"],width=.55)
        ax.set_ylabel("Jumlah responden")
        ax.set_title("Komposisi kategori efektivitas",color="#49372D",weight="bold")
        ax.spines[["top","right"]].set_visible(False)
        ax.bar_label(bars,padding=4)
        st.pyplot(styled_fig(fig), use_container_width=True)
        plt.close(fig)

    section("Tiga metode yang digunakan")
    cards=st.columns(3)
    descriptions=[
        ("📈 Logistic Regression","Memperkirakan probabilitas responden termasuk kategori Efektif."),
        ("📍 K-Nearest Neighbors","Menentukan kelas berdasarkan tetangga terdekat dalam data."),
        ("🌳 Decision Tree","Membentuk aturan keputusan melalui percabangan fitur.")
    ]
    for col,(title,desc) in zip(cards,descriptions):
        with col:
            st.markdown(f'<div class="soft-card"><h3>{title}</h3><p>{desc}</p></div>',unsafe_allow_html=True)

# ------------------------------------------------------------
# PAGE: DATA RESPONDEN
# ------------------------------------------------------------
elif page == "🗂️ Data Penelitian":
    hero("01 • DATA PENELITIAN", "Data dalam penelitian", "Ringkasan jumlah responden, komposisi variabel respons, dan variabel prediktor yang digunakan dalam analisis.")
    a,b,c=st.columns(3)
    a.metric("Responden valid",len(X))
    b.metric("Tidak Efektif",int((y==0).sum()))
    c.metric("Efektif",int((y==1).sum()))
    section("Distribusi target")
    dist=pd.DataFrame({"Kategori": ["Tidak Efektif","Efektif"],
                       "Jumlah": [(y==0).sum(),(y==1).sum()]})
    dist["Persentase"]=(dist["Jumlah"]/len(y)*100).round(1)
    l,r=st.columns([1,1.2])
    with l: st.dataframe(dist,use_container_width=True,hide_index=True)
    with r:
        fig,ax=plt.subplots(figsize=(5,3))
        ax.pie(dist["Jumlah"],labels=dist["Kategori"],autopct="%1.1f%%",
               colors=["#B99A7C","#829581"],startangle=90,
               wedgeprops={"width":.42,"edgecolor":"#FFFEFA"})
        ax.set_title("Proporsi kategori target",color="#49372D",weight="bold")
        st.pyplot(styled_fig(fig),use_container_width=True); plt.close(fig)
    section("Definisi variabel")
    variable_info=pd.DataFrame([
        ["Durasi fokus (jam)","Lama mempertahankan fokus."],
        ["Pemakaian perangkat (jam/hari)","Durasi penggunaan perangkat per hari."],
        ["Frekuensi aktivasi DND","Frekuensi mengaktifkan fitur DND."],
        ["Durasi DND aktif (jam)","Lama fitur DND aktif."],
        ["Cek notifikasi sebelum DND (kali/jam)","Kebiasaan memeriksa notifikasi sebelum DND."],
        ["Fokus tanpa cek notifikasi saat DND (jam)","Durasi fokus tanpa memeriksa notifikasi."]
    ],columns=["Variabel prediktor","Keterangan"])
    st.dataframe(variable_info,use_container_width=True,hide_index=True)

# ------------------------------------------------------------
# PAGE: EKSPLORASI
# ------------------------------------------------------------
elif page == "🔎 Eksplorasi Data":
    hero("02 • EKSPLORASI DATA", "Eksplorasi data", "Amati sebaran, variasi, dan hubungan antara variabel prediktor serta variabel respons.")
    st.markdown("**Variabel prediktor (X)** merupakan enam karakteristik penggunaan perangkat dan fitur DND. **Variabel respons/target (Y)** adalah kategori efektivitas penggunaan DND: Efektif atau Tidak Efektif.")
    tab_x,tab_y=st.tabs(["Variabel prediktor (X)","Variabel respons (Y)"])
    with tab_x:
        col1,col2=st.columns([1,1])
        with col1: selected=st.selectbox("Pilih variabel prediktor",list(X.columns))
        with col2: chart_type=st.selectbox("Jenis visualisasi",["Histogram","Boxplot"])
        bins=st.slider("Jumlah interval histogram",5,30,12)
        fig,ax=plt.subplots(figsize=(10,4.4),constrained_layout=True)
        if chart_type=="Histogram":
            sns.histplot(X[selected].dropna(),bins=bins,kde=True,color="#829581",ax=ax)
            ax.set_ylabel("Jumlah responden",fontsize=10,labelpad=9)
            ax.set_xlabel(selected,fontsize=10,labelpad=9)
        else:
            sns.boxplot(x=X[selected],color="#C9B49C",width=.42,ax=ax)
            ax.set_xlabel(selected,fontsize=10,labelpad=9)
            ax.set_ylabel("Sebaran data",fontsize=10,labelpad=9)
        ax.set_title(f"{chart_type} — {selected}",color="#49372D",weight="bold",fontsize=12,pad=14)
        ax.tick_params(axis="both",labelsize=9,pad=6)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        st.pyplot(styled_fig(fig),use_container_width=True); plt.close(fig)
    with tab_y:
        target_dist=target_label.value_counts().reindex(["Tidak Efektif","Efektif"]).fillna(0)
        fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
        bars=ax.bar(target_dist.index,target_dist.values,color=["#B99A7C","#829581"],width=.5)
        ax.set_title("Distribusi variabel respons",fontsize=12,weight="bold",color="#49372D",pad=14)
        ax.set_ylabel("Jumlah responden",fontsize=10,labelpad=9)
        ax.tick_params(axis="both",labelsize=10,pad=7)
        ax.bar_label(bars,padding=5,fontsize=10,fontweight="bold")
        ax.margins(y=.16); ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        st.pyplot(styled_fig(fig),use_container_width=True); plt.close(fig)
        st.dataframe(pd.DataFrame({"Kategori":target_dist.index,"Jumlah responden":target_dist.values,"Persentase":(target_dist.values/len(y)*100).round(1)}),use_container_width=True,hide_index=True)

    section("Statistik deskriptif")
    st.dataframe(X.describe().T.round(2),use_container_width=True)
    section("Hubungan antarvariabel")
    corr_method=st.radio("Metode korelasi",["pearson","spearman"],horizontal=True)
    fig,ax=plt.subplots(figsize=(10,5))
    sns.heatmap(X.corr(method=corr_method),annot=True,cmap="BrBG",center=0,
                fmt=".2f",linewidths=.5,ax=ax)
    ax.set_title(f"Heatmap korelasi ({corr_method})",color="#49372D",weight="bold")
    st.pyplot(styled_fig(fig),use_container_width=True); plt.close(fig)

    section("Eksplorasi hubungan dua variabel")
    xvar,yvar=st.columns(2)
    with xvar: x_choice=st.selectbox("Sumbu X",list(X.columns),index=0)
    with yvar: y_choice=st.selectbox("Sumbu Y",list(X.columns),index=2)
    fig,ax=plt.subplots(figsize=(8,4))
    plot_df=X.copy(); plot_df["Kategori"]=target_label
    sns.scatterplot(data=plot_df,x=x_choice,y=y_choice,hue="Kategori",
                    palette={"Efektif":"#829581","Tidak Efektif":"#B77D69"},
                    alpha=.8,ax=ax)
    ax.set_title("Scatter plot berdasarkan kategori efektivitas",color="#49372D",weight="bold")
    ax.spines[["top","right"]].set_visible(False)
    st.pyplot(styled_fig(fig),use_container_width=True); plt.close(fig)

# ------------------------------------------------------------
# PAGE: EVALUASI PER MODEL
# ------------------------------------------------------------
elif page in ["🧠 Logistic Regression","📍 K-Nearest Neighbors","🌳 Decision Tree"]:
    model_key={
        "🧠 Logistic Regression":"Logistic Regression",
        "📍 K-Nearest Neighbors":"KNN (Tuned)",
        "🌳 Decision Tree":"Decision Tree (Tuned)"
    }[page]
    model=models[model_key]
    hero("03 • PEMODELAN", model_key, {
        "Logistic Regression":"Model probabilistik untuk mengestimasi peluang kelas Efektif.",
        "KNN (Tuned)":"Klasifikasi berdasarkan kedekatan karakteristik responden.",
        "Decision Tree (Tuned)":"Model berbasis aturan percabangan yang mudah divisualisasikan."
    }[model_key])

    threshold=0.50
    st.info("Ambang klasifikasi ditetapkan sebesar 0,50. Probabilitas ≥ 0,50 diklasifikasikan sebagai Efektif; probabilitas < 0,50 diklasifikasikan sebagai Tidak Efektif.")
    prob=probabilities[model_key]
    pred=(prob>=threshold).astype(int)
    m={
        "Accuracy":accuracy_score(y_test,pred),
        "Precision":precision_score(y_test,pred,zero_division=0),
        "Recall":recall_score(y_test,pred,zero_division=0),
        "F1-Score":f1_score(y_test,pred,zero_division=0),
        "ROC-AUC":roc_auc_score(y_test,prob)
    }
    metric_cols=st.columns(5)
    for col,(name,value) in zip(metric_cols,m.items()):
        col.metric(name,f"{value:.3f}")
    st.caption(f"Threshold aktif: {threshold:.2f} • Evaluasi menggunakan {len(X_test)} data testing.")
    left,right=st.columns(2)
    with left:
        section("Confusion matrix")
        cm=confusion_matrix(y_test,pred,labels=[0,1])
        fig,ax=plt.subplots(figsize=(5,4))
        sns.heatmap(cm,annot=True,fmt="d",cmap=sns.light_palette("#829581",as_cmap=True),
                    xticklabels=["Tidak Efektif","Efektif"],
                    yticklabels=["Tidak Efektif","Efektif"],ax=ax)
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
        st.pyplot(styled_fig(fig),use_container_width=True); plt.close(fig)
    with right:
        section("ROC curve")
        fpr,tpr,_=roc_curve(y_test,prob)
        fig,ax=plt.subplots(figsize=(5,4))
        ax.plot(fpr,tpr,color="#829581",lw=2,label=f"AUC = {m['ROC-AUC']:.3f}")
        ax.plot([0,1],[0,1],"--",color="#B99A7C",label="Tebakan acak")
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.legend(); ax.grid(alpha=.2)
        st.pyplot(styled_fig(fig),use_container_width=True); plt.close(fig)

    section("Laporan klasifikasi")
    report=classification_report(y_test,pred,labels=[0,1],
              target_names=["Tidak Efektif","Efektif"],zero_division=0,output_dict=True)
    report_df=pd.DataFrame(report).T.rename(index={"accuracy":"Akurasi","macro avg":"Rata-rata makro","weighted avg":"Rata-rata tertimbang"})
    report_df=report_df.rename(columns={"precision":"Presisi","recall":"Recall","f1-score":"Skor F1","support":"Jumlah data"})
    st.dataframe(report_df.style.format({"Presisi":"{:.3f}","Recall":"{:.3f}","Skor F1":"{:.3f}","Jumlah data":"{:.0f}"},na_rep="—"),use_container_width=True)
    if model_key=="Logistic Regression":
        section("Koefisien dan Odds Ratio")
        clf=model.named_steps["classifier"]
        coef=pd.Series(clf.coef_[0],index=X.columns)
        coef_df=pd.DataFrame({"Koefisien":coef,"Odds Ratio":np.exp(coef)}).sort_values("Koefisien",ascending=False)
        st.dataframe(coef_df.round(4),use_container_width=True)
        fig,ax=plt.subplots(figsize=(8,3.8))
        coef.sort_values().plot(kind="barh",color=["#B99A7C" if v<0 else "#829581" for v in coef.sort_values()],ax=ax)
        ax.axvline(0,color="#49372D",lw=.8)
        ax.set_title("Arah koefisien Logistic Regression")
        st.pyplot(styled_fig(fig),use_container_width=True); plt.close(fig)
        st.info("Interpretasi: koefisien positif berkaitan dengan kenaikan log-odds kelas Efektif. Karena fitur distandardisasi, satu unit berarti satu unit skala standar, bukan otomatis satu jam atau satu kali aktivasi.")
    elif model_key=="KNN (Tuned)":
        section("Konfigurasi KNN terbaik")
        st.json({k.replace("classifier__",""):v for k,v in best_knn.items()})
        st.info("KNN menentukan kelas dari tetangga terdekat. StandardScaler penting karena algoritma ini menggunakan perhitungan jarak.")
    else:
        section("Aturan dan feature importance")
        st.json({k.replace("classifier__",""):v for k,v in best_tree.items()})
        clf=model.named_steps["classifier"]
        importance=pd.Series(clf.feature_importances_,index=X.columns).sort_values()
        fig,ax=plt.subplots(figsize=(8,3.8))
        importance.plot(kind="barh",color="#829581",ax=ax)
        ax.set_xlabel("Feature importance")
        st.pyplot(styled_fig(fig),use_container_width=True); plt.close(fig)
        st.caption(f"Kedalaman pohon: {clf.get_depth()} • Jumlah leaf: {clf.get_n_leaves()}")
        with st.expander("Lihat visualisasi pohon keputusan"):
            fig,ax=plt.subplots(figsize=(18,8))
            plot_tree(clf,feature_names=list(X.columns),
                      class_names=["Tidak Efektif","Efektif"],
                      filled=True,rounded=True,fontsize=8,ax=ax)
            st.pyplot(fig,use_container_width=True); plt.close(fig)

    st.markdown("""
    <div class="note-card">
    <b>Interpretasi evaluasi:</b> Accuracy menunjukkan proporsi prediksi yang benar. Presisi mengukur ketepatan prediksi pada suatu kelas, sedangkan recall menunjukkan kemampuan model menemukan anggota kelas tersebut. Skor F1 merupakan rata-rata harmonis presisi dan recall. ROC-AUC menggambarkan kemampuan model membedakan kedua kelas berdasarkan probabilitas prediksi. Seluruh metrik klasifikasi menggunakan ambang tetap 0,50.
    </div>
    """,unsafe_allow_html=True)

# ------------------------------------------------------------
# PAGE: PERBANDINGAN
# ------------------------------------------------------------
elif page == "⚖️ Perbandingan Model":
    hero("04 • PERBANDINGAN MODEL", "Perbandingan tiga metode klasifikasi", "Bandingkan performa pada data testing dan kestabilan berdasarkan cross-validation.")
    metrics_df=pd.DataFrame(metrics).T
    section("Perbandingan pada data testing")
    st.dataframe(metrics_df.style.format("{:.3f}"),use_container_width=True)
    selected_metric=st.selectbox("Pilih metrik untuk dibandingkan",list(metrics_df.columns),index=0)
    fig,ax=plt.subplots(figsize=(9,4))
    colors=["#829581","#B99A7C","#9A8BB5"]
    bars=ax.bar(metrics_df.index,metrics_df[selected_metric],color=colors,width=.55)
    ax.set_ylim(0,1.05); ax.set_ylabel(selected_metric)
    ax.set_title(f"Perbandingan {selected_metric}",color="#49372D",weight="bold")
    ax.bar_label(bars,fmt="%.3f",padding=4)
    ax.tick_params(axis="x",rotation=10)
    ax.spines[["top","right"]].set_visible(False)
    st.pyplot(styled_fig(fig),use_container_width=True); plt.close(fig)

    section("Cross-validation")
    st.dataframe(ranking.style.format("{:.3f}"),use_container_width=True)
    best_name=ranking.index[0]
    st.markdown(f'<div class="note-card">🏆 Berdasarkan rata-rata <b>ROC-AUC cross-validation</b>, model dengan nilai tertinggi adalah <b>{best_name}</b>. Tetap periksa performa per kelas dan hasil testing sebelum menetapkan model akhir.</div>',unsafe_allow_html=True)

    section("ROC curve ketiga model")
    fig,ax=plt.subplots(figsize=(8,5))
    palette=["#829581","#B99A7C","#9A8BB5"]
    for (name,p),color in zip(probabilities.items(),palette):
        fpr,tpr,_=roc_curve(y_test,p)
        auc=roc_auc_score(y_test,p)
        ax.plot(fpr,tpr,label=f"{name} (AUC {auc:.3f})",lw=2,color=color)
    ax.plot([0,1],[0,1],"--",color="#A99C8D")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.legend(); ax.grid(alpha=.2)
    st.pyplot(styled_fig(fig),use_container_width=True); plt.close(fig)

# ------------------------------------------------------------
# PAGE: SIMULASI PREDIKSI
# ------------------------------------------------------------
elif page == "✨ Simulasi Prediksi":
    hero("05 • SIMULASI PREDIKSI", "Simulasi prediksi", "Ubah nilai enam karakteristik responden dan lihat bagaimana model memberikan prediksi.")
    st.markdown("""
    <div class="note-card">
    ✨ Simulasi ini menggunakan model yang dilatih dari dataset penelitian. Hasilnya merupakan
    prediksi berdasarkan pola data, bukan penilaian pasti terhadap individu.
    </div>
    """,unsafe_allow_html=True)
    defaults=X.median()
    values={}
    left,right=st.columns(2)
    for i,feature in enumerate(X.columns):
        col=left if i%2==0 else right
        with col:
            max_value=max(float(X[feature].max()),float(defaults[feature])+1,1.0)
            values[feature]=st.number_input(
                feature,min_value=0.0,max_value=max_value*1.5,
                value=float(defaults[feature]),step=0.5,key=f"sim_{i}"
            )
    chosen=st.selectbox("Pilih algoritma",list(models.keys()))
    threshold=0.50
    st.caption("Ambang klasifikasi tetap: 0,50.")
    if st.button("✨ Jalankan simulasi",type="primary",use_container_width=True):
        sample=pd.DataFrame([values],columns=X.columns)
        p=float(models[chosen].predict_proba(sample)[0,1])
        pred=int(p>=threshold)
        c1,c2=st.columns(2)
        c1.metric("Probabilitas Efektif",f"{p*100:.1f}%")
        c2.metric("Threshold",f"{threshold*100:.0f}%")
        if pred==1:
            st.success("🌿 Prediksi model: EFEKTIF")
        else:
            st.warning("🍂 Prediksi model: TIDAK EFEKTIF")
        st.progress(min(max(p,0.0),1.0))
        st.caption(f"Model: {chosen}. Prediksi ditentukan dengan membandingkan probabilitas kelas Efektif terhadap threshold.")

st.markdown("---")
st.markdown('<p class="small-muted" style="text-align:center;">Analisis penggunaan fitur Do Not Disturb • UPN “Veteran” Jawa Timur</p>',unsafe_allow_html=True)
