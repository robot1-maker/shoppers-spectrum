# 🛒 Shopper Spectrum: Customer Segmentation and Product Recommendations in E-Commerce

An end-to-end machine learning project that analyzes online retail transaction data to **segment customers using RFM (Recency, Frequency, Monetary) analysis** and **recommend similar products using item-based collaborative filtering**, deployed as an interactive **Streamlit** web app.

---

## 📌 Problem Statement

E-commerce platforms generate huge volumes of transaction data every day. This project uses that data to:
- Group customers into meaningful segments based on their **Recency, Frequency and Monetary** behavior
- Recommend **5 similar products** for any product, based on customer purchase history

## 💼 Business Use Cases

- Targeted marketing campaigns for each customer segment
- Personalized product recommendations
- Identifying at-risk customers for retention programs
- Dynamic pricing based on purchase behavior
- Inventory and stock optimization based on demand patterns

---

## 📂 Dataset

- **Source:** [Online Retail dataset (Google Drive)](https://drive.google.com/file/d/1rzRwxm_CJxcRzfoo9Ix37A2JTlMummY-/view?usp=sharing). It is downloaded automatically in the notebook with `gdown`.
- **Size:** 541,909 rows × 8 columns

| Column | Description |
|---|---|
| `InvoiceNo` | Transaction number |
| `StockCode` | Unique product/item code |
| `Description` | Product name |
| `Quantity` | Number of products purchased |
| `InvoiceDate` | Date and time of transaction |
| `UnitPrice` | Price per product |
| `CustomerID` | Unique customer identifier |
| `Country` | Customer's country |

---

## 🔧 Project Workflow

### 1. Data Understanding
| Issue found | Count |
|---|---|
| Missing `CustomerID` | 135,080 |
| Missing `Description` | 1,454 |
| Duplicate rows | 5,268 |
| Cancelled invoices (`InvoiceNo` starting with `C`) | 9,288 |
| `Quantity ≤ 0` | 10,624 |
| `UnitPrice ≤ 0` | 2,517 |

### 2. Data Preprocessing
- Removed rows with missing `CustomerID`
- Removed cancelled invoices
- Kept only rows with `Quantity > 0` and `UnitPrice > 0`
- Dropped duplicate rows
- Converted `InvoiceDate` to datetime, `CustomerID` to int, and stripped spaces from `Description`
- Created `TotalPrice = Quantity × UnitPrice`

**Result:** 541,909 → **392,692 clean transactions**

### 3. Exploratory Data Analysis
- Top 10 countries by number of invoices
- Top 10 best-selling products by quantity
- Monthly revenue trend
- Distribution of invoice value and customer spend (log scale)
- RFM distributions
- Product similarity heatmap for the top 15 products

### 4. Customer Segmentation (RFM + KMeans)

**Feature engineering (per customer):**
- **Recency**: days between the customer's last purchase and the latest date in the dataset
- **Frequency**: number of unique invoices
- **Monetary**: total amount spent

**Preprocessing:** `log1p` transformation (RFM values are heavily skewed) followed by `StandardScaler`, combined with KMeans in a single scikit-learn **Pipeline**.

**Choosing the number of clusters (k = 2 to 10):**

| k | Inertia | Silhouette Score |
|---|---|---|
| 2 | 6502 | 0.434 |
| 3 | 4893 | 0.339 |
| **4** | **3988** | **0.336** |
| 5 | 3372 | 0.315 |
| 6 | 2896 | 0.314 |

**k = 4** was selected. The elbow curve flattens after k = 4, and its silhouette score (0.336) is almost the same as k = 3's. k = 2 scores the highest silhouette, but it only splits customers into "good" and "bad", which is too coarse for targeted marketing. Four clusters give actionable business segments.

**Cluster profiles (average values):**

| Segment | Recency (days) | Frequency | Monetary | Customers |
|---|---|---|---|---|
| 🟢 **High-Value** | 10.4 | 14.0 | 8,290.4 | 685 |
| 🔵 **Regular** | 67.8 | 4.2 | 1,829.6 | 1,203 |
| 🟡 **Occasional** | 17.1 | 2.1 | 540.3 | 808 |
| 🔴 **At-Risk** | 179.4 | 1.3 | 347.6 | 1,642 |

- **High-Value**: bought very recently, buy very often and spend the most
- **Regular**: steady buyers with moderate spend
- **Occasional**: recent but infrequent, low-spend buyers
- **At-Risk**: haven't bought in about 6 months and spent little. This is the largest group and the target for retention campaigns

Clusters are visualized in an interactive **3D Plotly scatter plot** of Recency, Frequency and Monetary.

### 5. Product Recommendation System (Item-based Collaborative Filtering)
- Built a **Customer × Product** matrix in binary form (1 = the customer bought the product), so bulk buyers don't dominate the similarity
- Computed **cosine similarity** between all products
- Precomputed the **top 5 most similar products** for every product and saved them for fast lookup in the app

**Example:** `WHITE HANGING HEART T-LIGHT HOLDER` →
1. RED HANGING HEART T-LIGHT HOLDER
2. CANDLEHOLDER PINK HANGING HEART
3. HEART OF WICKER LARGE
4. HEART OF WICKER SMALL
5. WOODEN PICTURE FRAME WHITE FINISH

---

## 📱 Streamlit App

### 🎯 Product Recommendation Module
Enter a product name → click **Get Recommendations** → see 5 similar products.

### 🎯 Customer Segmentation Module
Enter **Recency**, **Frequency** and **Monetary** → click **Predict Cluster** → see the segment (High-Value / Regular / Occasional / At-Risk).

---

## 🗂️ Project Structure

```
Shopper-Spectrum/
├── shoppers-spectrum-tgayathri.ipynb   # Data cleaning, EDA, clustering, recommendations
├── app.py                              # Streamlit application
├── rfm_model.pkl                       # Pipeline: log1p → StandardScaler → KMeans (k=4)
├── cluster_labels.pkl                  # Cluster number → segment name mapping
├── product_recs.pkl                    # Precomputed top-5 recommendations per product
├── requirements.txt
└── README.md
```

> The dataset (`online_retail.csv`, ~48 MB) is not included in the repo. The notebook downloads it with `gdown`.

---

## ⚙️ Installation and Usage

## ⚙️ How to Run the App

**Prerequisites:** Python 3.9 or above

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Shopper-Spectrum.git
cd Shopper-Spectrum

# 2. (Optional) Create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Streamlit app
streamlit run shoppers.py
```

The app opens in your browser at **http://localhost:8501**.

**Using the app:**
- **Product Recommendation:** type a product name (e.g. `WHITE HANGING HEART T-LIGHT HOLDER`) and click **Get Recommendations**
- **Customer Segmentation:** enter Recency (days), Frequency (number of purchases) and Monetary (total spend), then click **Predict Cluster**

> Make sure `rfm_model.pkl`, `cluster_labels.pkl` and `product_recs.pkl` are in the same folder as `shoppers.py`.

**To re-run the notebook:** open `shoppers-spectrum-tgayathri.ipynb` in Kaggle, Colab or Jupyter and run all cells. The dataset downloads automatically with `gdown`.


## 📊 Key Results

- Cleaned **392,692 transactions** from **4,338 customers**
- **4 customer segments** using KMeans, with a **silhouette score of 0.336**
- **At-Risk** customers are the largest segment (1,642, about 38%), a clear retention opportunity
- **High-Value** customers (685, about 16%) spend about **24× more** than At-Risk customers on average
- The recommender returns relevant, co-purchased products (e.g. similar hanging-heart decor items)

---

## 🛠️ Tech Stack

**Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Plotly · Joblib · Streamlit · Kaggle Notebooks**

**Concepts:** Data Cleaning · Feature Engineering · EDA · RFM Analysis · KMeans Clustering · Elbow Method · Silhouette Score · Collaborative Filtering · Cosine Similarity

---

## 👤 Author

T Gayathri
[LinkedIn]www.linkedin.com/in/gayathri-t-59bb8138a · [GitHub](<your-github-url>) · [Kaggle Notebook]https://www.kaggle.com/code/flowerbot/shoppers-spectrum-tgayathri
