
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ML
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, r2_score, silhouette_score

# Classification
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression

# Clustering
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering

# إعداد الصفحة
st.set_page_config(page_title="No-Code Data Mining Platform", layout="wide")
st.title("📊 No-Code Data Mining Platform")
st.write("قم بتحميل ملف البيانات (CSV أو Excel) للبدء")

# تحميل الملف
uploaded_file = st.file_uploader("اختر ملف البيانات", type=["csv", "xls", "xlsx"])

if uploaded_file is not None:
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.success("✅ تم تحميل البيانات بنجاح")
    st.subheader("🔍 معاينة البيانات")
    st.dataframe(df.head())
    st.subheader("ℹ️ معلومات عن البيانات")
    st.write(f"عدد الصفوف: {df.shape[0]}, عدد الأعمدة: {df.shape[1]}")

    # EDA
    st.subheader("📊 استكشاف البيانات (EDA)")
    st.dataframe(df.dtypes.rename("Type").to_frame())
    st.write("⚠️ عدد القيم الناقصة:")
    st.dataframe(df.isnull().sum())
    numeric_columns = df.select_dtypes(include=['float64','int64']).columns.tolist()
    if numeric_columns:
        col_hist = st.selectbox("اختر عمود لرسم Histogram:", numeric_columns)
        st.bar_chart(df[col_hist])

    # تنظيف البيانات
    st.subheader("🧹 تنظيف البيانات")
    if st.checkbox("تحقق من وجود قيم ناقصة"):
        st.dataframe(df.isnull().sum())
    clean_option = st.selectbox("اختر طريقة معالجة القيم الناقصة:", ["لا شيء", "حذف الصفوف", "تعويض بالمتوسط", "تعويض بالوسيط"])
    if clean_option == "حذف الصفوف": df = df.dropna()
    elif clean_option == "تعويض بالمتوسط": df = df.fillna(df.mean())
    elif clean_option == "تعويض بالوسيط": df = df.fillna(df.median())
    if st.checkbox("إزالة الصفوف المكررة"):
        before = df.shape[0]; df = df.drop_duplicates(); after = df.shape[0]
        st.success(f"تم إزالة {before-after} صفوف مكررة")

    # اختيار نوع المهمة
    st.subheader("🧠 اختر نوع المهمة")
    task_type = st.selectbox("نوع المهمة:", ["Supervised", "Unsupervised"])

    # ----------------- Supervised -----------------
    if task_type == "Supervised":
        supervised_task = st.selectbox("نوع التعلم:", ["Classification", "Regression"])

        if supervised_task == "Classification":
            # اختيار العمود الهدف
            target_col = st.selectbox("اختر العمود الهدف (Target):", df.columns)
            X = df.drop(columns=[target_col])
            y = df[target_col]
            # تحويل النصوص لأرقام
            if y.dtype == 'object': y = LabelEncoder().fit_transform(y)
            X = pd.get_dummies(X)

            classifier = st.selectbox("اختر الخوارزمية:", ["Decision Tree", "Random Forest", "KNN"])
            if st.button("تشغيل Classification"):
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                if classifier == "Decision Tree": model = DecisionTreeClassifier()
                elif classifier == "Random Forest": model = RandomForestClassifier()
                else: model = KNeighborsClassifier()
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                acc = accuracy_score(y_test, y_pred)
                st.success(f"✅ دقة النموذج: {acc*100:.2f}%")
                cm = confusion_matrix(y_test, y_pred)
                st.write("📊 Confusion Matrix")
                fig, ax = plt.subplots()
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
                st.pyplot(fig)

        else:  # Regression
            target_col = st.selectbox("اختر العمود الهدف Regression:", numeric_columns)
            X = df.drop(columns=[target_col])
            y = df[target_col]
            X = pd.get_dummies(X)
            regressor = st.selectbox("اختر نموذج Regression:", ["Linear Regression", "Decision Tree Regressor", "Random Forest Regressor"])
            if st.button("تشغيل Regression"):
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                if regressor == "Linear Regression": model = LinearRegression()
                elif regressor == "Decision Tree Regressor": model = DecisionTreeRegressor()
                else: model = RandomForestRegressor()
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                mse = mean_squared_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                st.success(f"✅ MSE: {mse:.2f} | R²: {r2:.2f}")
                fig, ax = plt.subplots()
                ax.scatter(y_test, y_pred, color='blue', alpha=0.6)
                ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
                ax.set_xlabel("Actual"); ax.set_ylabel("Predicted"); ax.set_title(f"{regressor} Results")
                st.pyplot(fig)

    # ----------------- Unsupervised -----------------
    else:
        st.subheader("🧩 Clustering (Unsupervised)")
        cluster_algo = st.selectbox("اختر خوارزمية Clustering:", ["K-Means", "Hierarchical", "DBSCAN"])
        cluster_cols = st.multiselect("اختر الأعمدة الرقمية لاستخدامها في clustering:", numeric_columns)
        if st.button("تشغيل Clustering") and len(cluster_cols) >= 2:
            X = df[cluster_cols]
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            if cluster_algo == "K-Means":
                n_clusters = st.slider("عدد clusters:", 2, 10, 3)
                model = KMeans(n_clusters=n_clusters, random_state=42)
                labels = model.fit_predict(X_scaled)
            elif cluster_algo == "Hierarchical":
                n_clusters = st.slider("عدد clusters:", 2, 10, 3)
                model = AgglomerativeClustering(n_clusters=n_clusters)
                labels = model.fit_predict(X_scaled)
            else:  # DBSCAN
                eps = st.slider("EPS:", 0.1, 5.0, 0.5)
                model = DBSCAN(eps=eps, min_samples=3)
                labels = model.fit_predict(X_scaled)

            df_cluster = X.copy()
            df_cluster['Cluster'] = labels
            sil_score = silhouette_score(X_scaled, labels) if len(set(labels)) > 1 else np.nan
            st.success(f"✅ Silhouette Score: {sil_score:.2f}" if not np.isnan(sil_score) else "Silhouette Score غير متوفر")
            st.write("📊 بيانات مع Cluster Labels")
            st.dataframe(df_cluster.head())

            # رسم scatter
            fig, ax = plt.subplots()
            if len(cluster_cols) >= 2:
                ax.scatter(df_cluster[cluster_cols[0]], df_cluster[cluster_cols[1]], c=labels, cmap='tab10', alpha=0.6)
                ax.set_xlabel(cluster_cols[0]); ax.set_ylabel(cluster_cols[1]); ax.set_title(f"{cluster_algo} Clustering")
                st.pyplot(fig)
