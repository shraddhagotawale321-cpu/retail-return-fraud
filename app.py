
import streamlit as st
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Retail Return Fraud Review Queue",
    page_icon="🛒",
    layout="wide"
)

# Website styling
st.markdown("""
<style>
    .stApp {
        background-color: #f5f7fb;
    }
    [data-testid="stMetric"] {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #dce3ed;
    }
    [data-testid="stMetric"] label,
    [data-testid="stMetricValue"] {
        color: #172554;
    }
    h1, h2, h3 {
        color: #172554;
    }
</style>
""", unsafe_allow_html=True)

st.title("🛒 Retail Return Fraud Review Queue")
st.caption("Explainable Risk Analysis and Human Investigation System")

# 1. Sample retailer dataset
data = {
    "Return_ID": [
        "R101", "R102", "R103",
        "R104", "R105", "R106"
    ],
    "Order_ID": [
        "O101", "O102", "O102",
        "O104", "O105", "O106"
    ],
    "Customer_ID": [
        "C01", "C02", "C02",
        "C03", "C02", "C04"
    ],
    "Product": [
        "Shoes", "Phone", "Phone",
        "Watch", "Bag", "Shirt"
    ],
    "Payment": [
        2000, 15000, 15000, 3000, 1200, 800
    ],
    "Refund": [
        2000, 15000, 15000, 3500, 1200, 800
    ],
    "Order_Date": [
        "2026-11-01", "2026-11-02",
        "2026-11-02", "2026-11-04",
        "2026-11-05", "2026-11-06"
    ],
    "Shipping_Date": [
        "2026-11-02", "2026-11-03",
        "2026-11-03", "2026-11-03",
        "2026-11-06", "2026-11-07"
    ],
    "Delivery_Date": [
        "2026-11-05", "2026-11-07",
        "2026-11-07", "2026-11-08",
        "2026-11-09", "2026-11-10"
    ],
    "Return_Date": [
        "2026-11-08", "2026-11-05",
        "2026-11-09", "2026-11-10",
        "2026-11-12", "2026-11-13"
    ],
    "Return_Reason": [
        "Wrong size", "Damaged", "Defective",
        "Damaged", "Not satisfied", "Wrong size"
    ],
    "Customer_Support": [
        "Verified", "Pending",
        "Repeated complaint", "Pending",
        "Complaint received", "Verified"
    ]
}

df = pd.DataFrame(data)

# 2. Sidebar and CSV upload
st.sidebar.title("Retail Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Review Queue",
        "Investigation",
        "Transaction Records",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.header("Dataset Management")

uploaded_file = st.sidebar.file_uploader(
    "Upload retailer CSV",
    type=["csv"]
)

st.sidebar.download_button(
    "Download Sample Dataset",
    pd.DataFrame(data).to_csv(index=False),
    file_name="retail_sample_data.csv",
    mime="text/csv"
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success("Dataset uploaded successfully")
    except Exception:
        st.error("Unable to read CSV file.")
        st.stop()
else:
    st.sidebar.info("Using synthetic sample dataset")

# 3. Dataset validation
required_columns = list(data.keys())

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(
        "Missing columns: " + ", ".join(missing_columns)
    )
    st.stop()

if df.empty:
    st.error("The dataset is empty.")
    st.stop()

if df["Return_ID"].isna().any() or df["Return_ID"].duplicated().any():
    st.error("Return IDs must be unique and non-empty.")
    st.stop()

if df[["Order_ID", "Customer_ID"]].isna().any().any():
    st.error("Order and customer IDs cannot be empty.")
    st.stop()

# 4. Data preprocessing
date_columns = [
    "Order_Date",
    "Shipping_Date",
    "Delivery_Date",
    "Return_Date"
]

for col in date_columns:
    df[col] = pd.to_datetime(
        df[col], errors="coerce"
    )

for col in ["Payment", "Refund"]:
    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    )

# 5. Calculate return indicators
df["Duplicate_Claims"] = df.groupby(
    "Order_ID"
)["Return_ID"].transform("size")

df["Customer_Returns"] = df.groupby(
    "Customer_ID"
)["Return_ID"].transform("size")

df["Total_Order_Refund"] = df.groupby(
    "Order_ID"
)["Refund"].transform("sum")

df["Return_Days"] = (
    df["Return_Date"] - df["Delivery_Date"]
).dt.days

# 6. Risk scoring algorithm
def calculate_risk(row):

    score = 0
    evidence = []

    # Duplicate return detection
    if row["Duplicate_Claims"] > 1:
        score += 35
        evidence.append(
            "Multiple return claims for the same order (+35)"
        )

    # Repeated customer returns
    if row["Customer_Returns"] >= 3:
        score += 15
        evidence.append(
            "Customer has repeated return claims (+15)"
        )

    # Return before delivery
    if row["Return_Date"] < row["Delivery_Date"]:
        score += 35
        evidence.append(
            "Return requested before delivery (+35)"
        )

    # Shipment before order
    if row["Shipping_Date"] < row["Order_Date"]:
        score += 30
        evidence.append(
            "Shipment recorded before order placement (+30)"
        )

    # Delivery before shipment
    if row["Delivery_Date"] < row["Shipping_Date"]:
        score += 30
        evidence.append(
            "Delivery recorded before shipment (+30)"
        )

    # Excessive refund detection
    if row["Total_Order_Refund"] > row["Payment"]:
        score += 30
        evidence.append(
            "Total refund exceeds original payment (+30)"
        )

    # Late return detection
    if row["Return_Days"] > 30:
        score += 15
        evidence.append(
            "Return exceeds 30-day review threshold (+15)"
        )

    # Missing or invalid records
    if row[date_columns + ["Payment", "Refund"]].isna().any():
        score += 20
        evidence.append(
            "Missing or invalid transaction data (+20)"
        )

    # Negative payment or refund
    if row["Payment"] < 0 or row["Refund"] < 0:
        score += 20
        evidence.append(
            "Invalid negative monetary amount (+20)"
        )

    return (
        min(score, 100),
        "; ".join(evidence) or "No unusual indicators"
    )

results = df.apply(calculate_risk, axis=1)

df["Risk_Score"] = results.apply(lambda x: x[0])
df["Evidence"] = results.apply(lambda x: x[1])

# 7. Priority classification
def classify_priority(score):

    if score >= 60:
        return "High"
    elif score >= 30:
        return "Medium"
    elif score > 0:
        return "Low"
    else:
        return "Normal"

df["Priority"] = df["Risk_Score"].apply(
    classify_priority
)

df = df.sort_values(
    "Risk_Score", ascending=False
)

# 8. Investigation session storage
if "reviews" not in st.session_state:
    st.session_state.reviews = {}

# Separate investigation records for different datasets
dataset_key = str(
    pd.util.hash_pandas_object(df, index=True).sum()
)

reviews = st.session_state.reviews.setdefault(
    dataset_key, {}
)

df["Investigation_Status"] = df["Return_ID"].map(
    lambda x: reviews.get(x, {}).get(
        "status", "Pending"
    )
)

# 9. Dashboard page
if page == "Dashboard":

    st.header("📊 Analytics Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Orders in Dataset",
        df["Order_ID"].nunique()
    )

    col2.metric(
        "Return Claims",
        len(df)
    )

    col3.metric(
        "Flagged Claims",
        int((df["Risk_Score"] > 0).sum())
    )

    col4.metric(
        "High Priority",
        int((df["Priority"] == "High").sum())
    )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Risk Distribution")

        distribution = df["Priority"].value_counts().reindex(
            ["High", "Medium", "Low", "Normal"],
            fill_value=0
        )

        st.bar_chart(distribution)

    with right:
        st.subheader("Customer Return Frequency")

        customer_returns = df.groupby(
            "Customer_ID"
        )["Return_ID"].count()

        st.bar_chart(customer_returns)

    st.subheader("Highest Priority Returns")

    st.dataframe(
        df[
            [
                "Return_ID",
                "Product",
                "Risk_Score",
                "Priority",
                "Investigation_Status"
            ]
        ].head(5),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Risk scores indicate investigation priority, "
        "not confirmed fraud."
    )

# 10. Review Queue page
elif page == "Review Queue":

    st.header("📋 Prioritized Return Review Queue")

    col1, col2 = st.columns(2)

    with col1:
        priority = st.selectbox(
            "Filter by priority",
            ["All", "High", "Medium", "Low", "Normal"]
        )

    with col2:
        search = st.text_input(
            "Search by Return ID or Customer ID"
        )

    filtered_df = df.copy()

    if priority != "All":
        filtered_df = filtered_df[
            filtered_df["Priority"] == priority
        ]

    if search:
        filtered_df = filtered_df[
            filtered_df["Return_ID"].astype(str).str.contains(
                search, case=False, regex=False
            )
            |
            filtered_df["Customer_ID"].astype(str).str.contains(
                search, case=False, regex=False
            )
        ]

    st.dataframe(
        filtered_df[
            [
                "Return_ID",
                "Order_ID",
                "Customer_ID",
                "Product",
                "Risk_Score",
                "Priority",
                "Evidence",
                "Investigation_Status"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.write("Matching records:", len(filtered_df))

    st.download_button(
        "Download Review Queue",
        filtered_df.to_csv(index=False),
        file_name="review_queue.csv",
        mime="text/csv"
    )

# 11. Investigation page
elif page == "Investigation":

    st.header("🔍 Return Investigation")

    selected_return = st.selectbox(
        "Select Return ID",
        df["Return_ID"].unique()
    )

    record = df[
        df["Return_ID"] == selected_return
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Risk Score",
        str(record["Risk_Score"]) + "/100"
    )

    col2.metric(
        "Original Payment",
        f"₹{record['Payment']:,.2f}"
    )

    col3.metric(
        "Total Order Refund",
        f"₹{record['Total_Order_Refund']:,.2f}"
    )

    st.progress(int(record["Risk_Score"]))

    st.subheader("Transaction Details")

    left, right = st.columns(2)

    with left:
        st.write("**Order ID:**", record["Order_ID"])
        st.write("**Customer ID:**", record["Customer_ID"])
        st.write("**Product:**", record["Product"])
        st.write("**Priority:**", record["Priority"])

    with right:
        st.write("**Return Reason:**", record["Return_Reason"])
        st.write("**Customer Support:**", record["Customer_Support"])
        st.write("**Claims for Order:**", record["Duplicate_Claims"])
        st.write("**Customer Returns:**", record["Customer_Returns"])

    st.subheader("Order-to-Return Lifecycle")

    lifecycle = pd.DataFrame({
        "Event": [
            "Order Placed",
            "Product Shipped",
            "Product Delivered",
            "Return Requested"
        ],
        "Date": [
            record[col] for col in date_columns
        ]
    })

    st.dataframe(
        lifecycle,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Supporting Evidence")

    if record["Risk_Score"] > 0:

        for reason in record["Evidence"].split("; "):
            st.warning(reason)

    else:
        st.success("No unusual indicators detected.")

    st.divider()

    st.subheader("Human Investigation")

    previous = reviews.get(selected_return, {})

    statuses = [
        "Pending",
        "Under Investigation",
        "Resolved - Legitimate",
        "Escalated for Further Review"
    ]

    status = st.selectbox(
        "Investigation Status",
        statuses,
        index=statuses.index(
            previous.get("status", "Pending")
        ),
        key=f"status_{dataset_key}_{selected_return}"
    )

    notes = st.text_area(
        "Investigator Notes",
        value=previous.get("notes", ""),
        key=f"notes_{dataset_key}_{selected_return}"
    )

    if st.button(
        "Save Investigation",
        type="primary"
    ):

        reviews[selected_return] = {
            "status": status,
            "notes": notes
        }

        st.success(
            "Investigation saved for this session."
        )

    st.info(
        "Final decisions must be made by a human investigator."
    )

# 12. Transaction Records page
elif page == "Transaction Records":

    st.header("📁 Reconciled Transaction Records")

    st.write(
        "Combined order, payment, shipping, "
        "return, refund and customer support records."
    )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    export_df = df.copy()

    export_df["Investigator_Notes"] = export_df[
        "Return_ID"
    ].map(
        lambda x: reviews.get(x, {}).get("notes", "")
    )

    st.download_button(
        "Download Complete Investigation Report",
        export_df.to_csv(index=False),
        file_name="retail_return_report.csv",
        mime="text/csv"
    )

# 13. About Project page
elif page == "About Project":

    st.header("ℹ️ About the Project")

    st.subheader("Problem Statement")

    st.write(
        "Retailers manage large volumes of orders, "
        "payments, shipping records and return claims. "
        "Duplicate returns and inconsistent transaction "
        "dates make manual investigation difficult."
    )

    st.subheader("Proposed Solution")

    st.write(
        "An explainable rule-based system that identifies "
        "unusual return activities, calculates risk scores, "
        "and prioritizes cases for human investigation."
    )

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Streamlit
    - Pandas
    - GitHub
    - Streamlit Community Cloud
    - Rule-Based Risk Scoring
    """)

    st.subheader("Risk Scoring Rules")

    rules = pd.DataFrame({
        "Indicator": [
            "Duplicate return claims",
            "Repeated customer returns",
            "Return before delivery",
            "Shipment before order",
            "Delivery before shipment",
            "Excessive refund",
            "Late return",
            "Missing or invalid data",
            "Negative monetary values"
        ],
        "Risk Points": [
            35, 15, 35, 30, 30, 30, 15, 20, 20
        ]
    })

    st.table(rules)

    st.subheader("Priority Classification")

    st.markdown("""
    - High: 60–100
    - Medium: 30–59
    - Low: 1–29
    - Normal: 0
    """)

    st.subheader("Expected Outcome")

    st.write(
        "An efficient and transparent review queue "
        "that supports evidence-based human decisions "
        "without automatically declaring fraud."
    )

    st.warning(
        "This prototype uses synthetic sample data "
        "and illustrative risk thresholds. Investigation "
        "decisions are stored temporarily during the session."
    )

# Footer
st.sidebar.divider()

st.sidebar.caption(
    "Retail Return Fraud Review Queue | Academic Project"
)
