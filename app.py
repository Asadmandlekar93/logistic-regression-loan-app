import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Loan Approval AI", page_icon="💳", layout="wide")

st.markdown("""
<style>
.main-title{font-size:2.3rem;font-weight:800;margin-bottom:0}
.sub{color:#64748b;font-size:1rem;margin-bottom:1.5rem}
.card{padding:1.2rem;border-radius:16px;border:1px solid #e2e8f0;background:#f8fafc}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">💳 Loan Approval Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">Logistic Regression • Salary-based educational ML demonstration</div>', unsafe_allow_html=True)

data={"Salary":[20000,30000,40000,50000,60000,70000],"Loan":[0,0,0,1,1,1]}
df=pd.DataFrame(data)
model=LogisticRegression()
model.fit(df[["Salary"]], df["Loan"])

c1,c2,c3=st.columns(3)
c1.metric("Training Records", len(df))
c2.metric("Model", "Logistic Regression")
c3.metric("Input Feature", "Salary")

st.divider()
left,right=st.columns([1,1.35])

with left:
    st.subheader("Applicant Details")
    salary=st.number_input("Annual / Monthly Salary (₹)", min_value=0, value=55000, step=1000)
    if st.button("🔍 Predict Loan Status", type="primary", use_container_width=True):
        pred=int(model.predict([[salary]])[0])
        prob=float(model.predict_proba([[salary]])[0][1])
        st.session_state["loan_pred"]=(pred,prob,salary)

    if "loan_pred" in st.session_state:
        pred,prob,sal=st.session_state["loan_pred"]
        st.subheader("Prediction Result")
        if pred:
            st.success(f"Loan Approved\n\nEstimated approval probability: {prob:.1%}")
        else:
            st.error(f"Loan Rejected\n\nEstimated approval probability: {prob:.1%}")
        st.progress(prob, text=f"Approval probability: {prob:.1%}")

with right:
    st.subheader("Training Data")
    fig=px.scatter(df,x="Salary",y="Loan",color=df["Loan"].map({0:"Rejected",1:"Approved"}),
                   labels={"color":"Class","Loan":"Loan Status"}, title="Salary vs Loan Status")
    fig.update_yaxes(tickvals=[0,1],ticktext=["Rejected","Approved"])
    st.plotly_chart(fig,use_container_width=True)

st.subheader("Dataset Preview")
st.dataframe(df.assign(Loan=df["Loan"].map({0:"Rejected",1:"Approved"})),use_container_width=True,hide_index=True)

st.warning("Educational prototype: the model uses salary as the only feature and must not be used for real lending decisions.")
