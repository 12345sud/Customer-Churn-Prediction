import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Customer Churn Prediction",page_icon="📉",layout="wide")
st.title("📉 Customer Churn Prediction")
st.write("Upload customer data, compare classification models, understand churn drivers, and export predictions.")
st.caption("Educational estimates only—not guarantees about customer behaviour.")

@st.cache_data
def demo_data():
    return pd.read_csv("data/sample_telco_churn.csv")

def build_pipeline(name,numeric,categorical):
    transformers=[]
    if numeric:
        transformers.append(("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),numeric))
    if categorical:
        transformers.append(("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),categorical))
    prep=ColumnTransformer(transformers)
    models={
      "Logistic Regression":LogisticRegression(max_iter=2000,class_weight="balanced"),
      "Random Forest":RandomForestClassifier(n_estimators=250,min_samples_leaf=2,class_weight="balanced",random_state=42,n_jobs=-1),
      "Extra Trees":ExtraTreesClassifier(n_estimators=250,min_samples_leaf=2,class_weight="balanced",random_state=42,n_jobs=-1)}
    return Pipeline([("prep",prep),("model",models[name])])

with st.sidebar:
    st.header("Data")
    file=st.file_uploader("Upload customer CSV",type=["csv"])
    test_pct=st.slider("Test set (%)",10,40,20,5)
    seed=st.number_input("Random seed",0,9999,42)

try:
    data=pd.read_csv(file) if file else demo_data()
except Exception as e:
    st.error(f"Could not read CSV: {e}"); st.stop()
if data.empty or len(data.columns)<2:
    st.error("CSV needs feature columns and a target column."); st.stop()
st.info("Uploaded data loaded." if file else "Using included synthetic Telco-style demo data. Upload real data in the sidebar.")
with st.expander("Preview data"):
    st.dataframe(data.head(20),use_container_width=True)
a,b,c=st.columns(3); a.metric("Customers",f"{len(data):,}"); b.metric("Columns",len(data.columns)); c.metric("Missing cells",f"{data.isna().sum().sum():,}")

st.header("1. Configure target")
target=st.selectbox("Target column",data.columns,index=list(data.columns).index("Churn") if "Churn" in data.columns else len(data.columns)-1)
vals=data[target].dropna().unique().tolist()
if len(vals)<2: st.error("Target must have at least two classes."); st.stop()
positive=st.selectbox("Positive class to detect",vals,index=vals.index("Yes") if "Yes" in vals else 0)
drop_candidates=[x for x in data.columns if x!=target]
default_drop=[x for x in ["customerID","CustomerID","customer_id","id"] if x in drop_candidates]
drop_cols=st.multiselect("Columns to exclude (IDs usually excluded)",drop_candidates,default=default_drop)
clean=data.dropna(subset=[target]).copy()
X=clean.drop(columns=[target]+drop_cols); y=clean[target].astype(str)
for col in X.select_dtypes(include="object"):
    converted=pd.to_numeric(X[col],errors="coerce")
    if converted.notna().mean()>=.85: X[col]=converted
if X.shape[1]==0: st.error("Keep at least one feature."); st.stop()
if y.value_counts().min()<2: st.error("Each class needs at least two records."); st.stop()
st.plotly_chart(px.bar(y.value_counts().rename_axis("Class").reset_index(name="Customers"),x="Class",y="Customers",color="Class",title="Target class distribution"),use_container_width=True)

st.header("2. Train and compare")
names=st.multiselect("Models",["Logistic Regression","Random Forest","Extra Trees"],default=["Logistic Regression","Random Forest","Extra Trees"])
if not names: st.warning("Select at least one model.")
elif st.button("🚀 Train models and evaluate",type="primary",use_container_width=True):
    try:
        numeric=X.select_dtypes(include=np.number).columns.tolist()
        categorical=[x for x in X.columns if x not in numeric]
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_pct/100,random_state=int(seed),stratify=y)
        fitted={}; preds={}; probs={}; rows=[]
        bar=st.progress(0)
        for i,name in enumerate(names):
            pipe=build_pipeline(name,numeric,categorical); pipe.fit(Xtr,ytr)
            pred=pipe.predict(Xte); pos_idx=list(pipe.classes_).index(str(positive))
            prob=pipe.predict_proba(Xte)[:,pos_idx]
            truth=(yte==str(positive)).astype(int); binary=(pred==str(positive)).astype(int)
            row={"Model":name,"Accuracy":accuracy_score(yte,pred),"Precision":precision_score(truth,binary,zero_division=0),"Recall":recall_score(truth,binary,zero_division=0),"F1-score":f1_score(truth,binary,zero_division=0)}
            if len(pipe.classes_)==2: row["ROC-AUC"]=roc_auc_score(truth,prob)
            rows.append(row); fitted[name]=pipe; preds[name]=pred; probs[name]=prob; bar.progress((i+1)/len(names))
        result=pd.DataFrame(rows).sort_values("F1-score",ascending=False)
        st.subheader("Model comparison")
        st.dataframe(result.style.format({x:"{:.3f}" for x in result.columns if x!="Model"}),use_container_width=True)
        best=result.iloc[0]["Model"]; st.success(f"Best model by F1-score: {best}")
        st.caption("F1 balances precision and recall. Choose evaluation metrics based on the cost of missed churners versus unnecessary retention offers.")
        labels=list(fitted[best].classes_); bestpred=preds[best]
        cm=confusion_matrix(yte,bestpred,labels=labels)
        st.subheader("Confusion matrix")
        cm_df=pd.DataFrame(cm,index=[f"Actual {v}" for v in labels],columns=[f"Predicted {v}" for v in labels])
        st.plotly_chart(px.imshow(cm_df,text_auto=True,aspect="auto",title="Confusion matrix",color_continuous_scale="Blues"),use_container_width=True)
        if len(labels)==2:
            st.subheader("ROC curves")
            fig,ax=plt.subplots()
            for name in names:
                fpr,tpr,_=roc_curve((yte==str(positive)).astype(int),probs[name])
                ax.plot(fpr,tpr,label=f"{name} (AUC={roc_auc_score((yte==str(positive)).astype(int),probs[name]):.3f})")
            ax.plot([0,1],[0,1],"--"); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend()
            st.pyplot(fig); plt.close(fig)
        st.subheader("Feature importance")
        sample=Xte.sample(min(350,len(Xte)),random_state=42)
        sample_y=yte.loc[sample.index]
        imp=permutation_importance(fitted[best],sample,sample_y,scoring="f1_weighted",n_repeats=3,random_state=42,n_jobs=-1)
        imp_df=pd.DataFrame({"Feature":X.columns,"Importance":imp.importances_mean}).sort_values("Importance").tail(15)
        st.plotly_chart(px.bar(imp_df,x="Importance",y="Feature",orientation="h",title="Permutation importance"),use_container_width=True)
        st.caption("Importance measures model reliance, not causation.")
        output=Xte.copy(); output.insert(0,"Actual",yte); output["Predicted"]=bestpred
        output[f"Probability_{positive}"]=probs[best]
        st.subheader("Test-set predictions")
        st.dataframe(output.head(30),use_container_width=True)
        st.download_button("⬇️ Download test predictions",output.to_csv(index=True).encode(), "churn_test_predictions.csv","text/csv")
        st.subheader("Predict new customers")
        newfile=st.file_uploader("Upload new customers CSV (same feature columns)",type=["csv"],key="new")
        if newfile:
            new=pd.read_csv(newfile); missing=[x for x in X.columns if x not in new.columns]
            if missing: st.error("Missing columns: "+", ".join(missing))
            else:
                newX=new[X.columns].copy()
                for col in numeric: newX[col]=pd.to_numeric(newX[col],errors="coerce")
                pred=fitted[best].predict(newX); prob=fitted[best].predict_proba(newX)[:,list(fitted[best].classes_).index(str(positive))]
                out=new.copy(); out["Predicted"]=pred; out[f"Probability_{positive}"]=prob
                st.dataframe(out.head(50),use_container_width=True)
                st.download_button("Download new customer predictions",out.to_csv(index=False).encode(),"new_customer_predictions.csv","text/csv")
    except Exception as e: st.exception(e)

st.divider()
st.caption("The bundled demo data is synthetic, not real customer information. Validate on representative data before using any model in a business setting.")
