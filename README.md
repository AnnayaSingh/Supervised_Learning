<div align="center">

<!-- Animated Header Banner -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=220&section=header&text=Supervised%20Learning&fontSize=62&fontAlignY=36&desc=From%20Labeled%20Data%20to%20Intelligent%20Predictions&descAlignY=56&descAlign=50&animation=twinkling&fontColor=ffffff" width="100%"/>

<!-- Typing SVG — emoji-free, URL-encoded arrows only -->
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=20&duration=2800&pause=900&color=00D4FF&center=true&vCenter=true&width=650&height=60&lines=Learning+from+labeled+examples...;Classification+%7C+Regression+%7C+Prediction;Training+%E2%86%92+Validation+%E2%86%92+Testing;Generalize.+Predict.+Deploy." alt="Typing SVG" />

<br/>

<!-- Badges -->
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-337AB7?style=for-the-badge&logoColor=white)


</div>

---

## 📌 Table of Contents

- [What is Supervised Learning?](#-what-is-supervised-learning)
- [How It Works](#️-how-it-works)
- [Types of Problems](#-types-of-problems)
- [Key Algorithms](#-key-algorithms)
- [The ML Pipeline](#-the-ml-pipeline)
- [Evaluation Metrics](#-evaluation-metrics)
- [Quick Start](#-quick-start)
- [Code Examples](#-code-examples)
- [Performance Comparison](#-performance-comparison)
- [Common Pitfalls](#️-common-pitfalls)
- [Resources](#-resources)


---

## 🧠 What is Supervised Learning?

<div align="center">

```
    INPUT SPACE              FEATURE SPACE (higher-dim)
  ┌─────────────┐           ┌──────────────────────────┐
  │  ● ●        │           │    ○ ○ ○                 │
  │ ●  ○ ○      │  φ(x) ──► │  ○       ●●●            │
  │  ○ ● ○      │           │      ─────────           │
  │   ○  ●●     │           │   ○○   decision boundary │
  └─────────────┘           └──────────────────────────┘
  Not linearly separable       Linearly separable ✓
```

</div>

> The **kernel trick** avoids explicitly computing the high-dimensional mapping — it only needs the inner product `K(x, x') = φ(x)·φ(x')`, keeping computation tractable.


<br/>

> **Supervised Learning** is a type of machine learning where a model is trained on **labeled data** — pairs of inputs `(X)` and known outputs `(y)` — to learn a mapping function `f: X → y`.

```
Input (Features)  ──►  [  MODEL  ]  ──►  Output (Label / Value)
       X                 f(X) = y                  y
```

The model learns from examples **with correct answers**, then generalizes to unseen data.

---

## ⚙️ How It Works

<div align="center">

```mermaid
flowchart TD
    A[📁 Raw Data] --> B[🔧 Preprocessing]
    B --> C[🏷️ Labeled Dataset]
    C --> D{Train / Test Split}
    D -->|80%| E[🎓 Training Set]
    D -->|20%| F[🧪 Test Set]
    E --> G[🤖 Train Model]
    G --> H[📈 Evaluate on Validation]
    H --> I{Good Enough?}
    I -->|No| J[🔁 Tune Hyperparameters]
    J --> G
    I -->|Yes| K[✅ Test on Test Set]
    K --> L[🚀 Deploy Model]

    style A fill:#1a1a2e,stroke:#00d4ff,color:#fff
    style L fill:#0d7377,stroke:#00d4ff,color:#fff
    style G fill:#14213d,stroke:#fca311,color:#fff
    style I fill:#2d2d2d,stroke:#ff6b6b,color:#fff
```

</div>

### Step-by-Step Breakdown

| Step | Description | Tools |
|------|-------------|-------|
| 1️⃣ **Collect Data** | Gather labeled examples | Pandas, SQL, APIs |
| 2️⃣ **Preprocess** | Clean, encode, normalize | Scikit-learn, NumPy |
| 3️⃣ **Split** | Train / Validation / Test | `train_test_split` |
| 4️⃣ **Train** | Fit model to training data | Scikit-learn, PyTorch |
| 5️⃣ **Evaluate** | Measure performance | Metrics, confusion matrix |
| 6️⃣ **Tune** | Optimize hyperparameters | GridSearchCV, Optuna |
| 7️⃣ **Deploy** | Serve predictions | FastAPI, Flask, AWS |

---

## 📂 Types of Problems

### 🔵 Classification — Predict a Discrete Label

<div align="center">
  <img src="https://upload.wikimedia.org/wikipedia/commons/thumb/e/e5/KNN_decision_surface_animation.gif/440px-KNN_decision_surface_animation.gif" width="440" alt="KNN Classification Decision Boundary Animation"/>
  <br/><sub><i>K-Nearest Neighbors building a classification decision surface in real time</i></sub>
</div>

<br/>

```python
# Example: Email Spam Detection
Input:  ["Buy now! Limited offer!!!"]   →   Output: "SPAM"
Input:  ["Meeting at 3pm tomorrow"]     →   Output: "NOT SPAM"
```

**Real-world examples:**
- 🩺 Disease diagnosis (cancer / no cancer)
- 📧 Email spam filtering
- 🖼️ Image recognition (cat / dog / bird)
- 💳 Fraud detection

---

### 🟠 Regression — Predict a Continuous Value

<div align="center">
  <img src="https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Linear_regression.svg/1200px-Linear_regression.svg.png" width="460" alt="Linear Regression best fit line"/>
  <br/><sub><i>Linear regression fitting the best line through labeled training points</i></sub>
</div>

<br/>

```python
# Example: House Price Prediction
Input:  [3 bedrooms, 1500 sqft, downtown]   →   Output: $485,000
Input:  [5 bedrooms, 3200 sqft, suburbs]    →   Output: $720,000
```

**Real-world examples:**
- 🏠 House price prediction
- 📈 Stock price forecasting
- 🌡️ Temperature prediction
- ⚡ Energy consumption estimation

---

## 🤖 Key Algorithms

<div align="center">
  <img src="https://upload.wikimedia.org/wikipedia/commons/thumb/1/19/Overfitting.svg/600px-Overfitting.svg.png" width="420" alt="Underfitting vs Good Fit vs Overfitting"/>
  <br/><sub><i>Model complexity spectrum: underfitting → optimal fit → overfitting</i></sub>
</div>

<br/>

| Algorithm | Type | Pros | Cons | Best For |
|-----------|------|------|------|----------|
| **Linear Regression** | Regression | Simple, interpretable | Assumes linearity | Continuous targets |
| **Logistic Regression** | Classification | Probabilistic output | Linear boundary only | Binary classification baseline |
| **Decision Trees** | Both | Interpretable, no scaling | Overfits easily | Rule-based decisions |
| **Random Forest** | Both | Robust, high accuracy | Slower on large data | Tabular data |
| **SVM** | Both | Effective in high dims | Slow on large datasets | Text, images |
| **KNN** | Both | Simple, zero training | Slow at inference | Small datasets |
| **Gradient Boosting** | Both | State-of-the-art accuracy | Needs careful tuning | Tabular data (XGBoost) |
| **Neural Networks** | Both | Universal approximator | Black box, needs data | Images, NLP, complex tasks |

### 🌳 Decision Tree Visualization

```
                    [Age > 30?]
                   /           \
              YES /             \ NO
                 /               \
         [Income > 50k?]     [Student?]
         /          \        /        \
       YES          NO     YES         NO
        |            |      |           |
     BUY 🟢      SKIP ❌  SKIP ❌    BUY 🟢
```

---

## 🔄 The ML Pipeline

<div align="center">
  <img src="https://upload.wikimedia.org/wikipedia/commons/thumb/0/09/Supervised_machine_learning_in_a_nutshell.svg/1200px-Supervised_machine_learning_in_a_nutshell.svg.png" width="600" alt="Supervised ML Pipeline — training and inference phases"/>
  <br/><sub><i>Training phase (left) vs Inference phase (right) — the full supervised learning loop</i></sub>
</div>

<br/>

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Full ML Pipeline — fit once, predict cleanly
pipeline = Pipeline([
    ('scaler',     StandardScaler()),          # Step 1: Normalize features
    ('classifier', RandomForestClassifier())   # Step 2: Classify
])

pipeline.fit(X_train, y_train)
predictions = pipeline.predict(X_test)
```

---

## 📊 Evaluation Metrics

### For Classification

<div align="center">

```
  ┌──────────────────────────────────────────────┐
  │                                              │
  │   ╔══════════════╗   ╔══════════════╗        │
  │   ║  Retrieved   ║   ║   Relevant   ║        │
  │   ║              ║   ║              ║        │
  │   ║   FP  ║▓▓▓▓▓▓║TP ║▓▓▓▓▓▓║  FN  ║        │
  │   ║       ║▓▓▓▓▓▓║   ║▓▓▓▓▓▓║      ║        │
  │   ╚══════════════╝   ╚══════════════╝        │
  │          ↑                  ↑                │
  │       Precision           Recall             │
  │     TP/(TP+FP)          TP/(TP+FN)           │
  └──────────────────────────────────────────────┘
```

</div>

<div align="center">
  <img src="https://scikit-learn.org/stable/_images/sphx_glr_plot_precision_recall_001.png" width="520" alt="Precision-Recall curve"/>
  <br/><sub><i>Precision-Recall curve: the higher the area under the curve, the better the model</i></sub>
</div>


<br/>

```
                    Predicted
                  Positive | Negative
               ┌──────────┬──────────┐
Actual Positive│    TP    │    FN    │
               ├──────────┼──────────┤
Actual Negative│    FP    │    TN    │
               └──────────┴──────────┘
```

| Metric | Formula | Use When |
|--------|---------|----------|
| **Accuracy** | `(TP+TN)/(TP+TN+FP+FN)` | Balanced classes |
| **Precision** | `TP/(TP+FP)` | False positives are costly |
| **Recall** | `TP/(TP+FN)` | False negatives are costly |
| **F1-Score** | `2 × (P×R)/(P+R)` | Imbalanced classes |
| **ROC-AUC** | Area under ROC curve | Binary classification ranking |

### For Regression

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **MAE** | `mean(\|y − ŷ\|)` | Average absolute error |
| **MSE** | `mean((y − ŷ)²)` | Penalizes large errors |
| **RMSE** | `√MSE` | Same units as target |
| **R²** | `1 − SS_res/SS_tot` | 1.0 = perfect fit |

---

## 🚀 Quick Start

```bash
# Clone the repository
git clone https://github.com/AnnayaSingh/supervised-learning.git
cd supervised-learning

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

```txt
# requirements.txt
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.4.0
matplotlib>=3.7.0
seaborn>=0.12.0
tensorflow>=2.13.0
torch>=2.1.0
xgboost>=2.0.0
lightgbm>=4.0.0
optuna>=3.0.0
jupyter>=1.0.0
```

---

## 💡 Code Examples

### 1. 🔵 Classification — Random Forest on Iris

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# ── Load ─────────────────────────────────────────────────────
iris = load_iris()
X, y = iris.data, iris.target

# ── Split ────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Scale ────────────────────────────────────────────────────
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── Train ────────────────────────────────────────────────────
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ── Evaluate ─────────────────────────────────────────────────
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# ── Confusion Matrix ─────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=iris.target_names,
            yticklabels=iris.target_names)
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()
```

**Sample Output:**
```
              precision    recall  f1-score   support
      setosa       1.00      1.00      1.00        10
  versicolor       1.00      0.90      0.95        10
   virginica       0.91      1.00      0.95        10
    accuracy                           0.97        30
```

---

### 2. 🟠 Regression — Gradient Boosting on Housing Data

```python
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# ── Load & Split ─────────────────────────────────────────────
housing = fetch_california_housing()
X_train, X_test, y_train, y_test = train_test_split(
    housing.data, housing.target, test_size=0.2, random_state=42
)

# ── Train ────────────────────────────────────────────────────
model = GradientBoostingRegressor(
    n_estimators=200, learning_rate=0.1,
    max_depth=4, random_state=42
)
model.fit(X_train, y_train)

# ── Evaluate ─────────────────────────────────────────────────
y_pred = model.predict(X_test)
print(f"RMSE : {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
print(f"R²   : {r2_score(y_test, y_pred):.4f}")
# RMSE : 0.4521
# R²   : 0.8237
```

---

### 3. 🧠 Neural Network — PyTorch Classifier

```python
import torch
import torch.nn as nn
import torch.optim as optim

class SupervisedNet(nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, out_dim)
        )
    def forward(self, x):
        return self.net(x)

def train(model, loader, optimizer, criterion, epochs=50):
    model.train()
    for epoch in range(epochs):
        total = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}  Loss: {total/len(loader):.4f}")

model     = SupervisedNet(13, 128, 2)
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
train(model, train_loader, optimizer, nn.CrossEntropyLoss(), epochs=50)
```

---

## 📈 Performance Comparison

<div align="center">
  <img src="https://scikit-learn.org/stable/_images/sphx_glr_plot_classifier_comparison_001.png" width="760" alt="scikit-learn classifier comparison across datasets"/>
  <br/><sub><i>Official scikit-learn comparison: decision boundaries of 10 classifiers across 3 toy datasets</i></sub>
</div>

<br/>

```
Algorithm Benchmark Accuracy (UCI / Kaggle tabular tasks)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Gradient Boosting  ████████████████████████████████  96.2%
Random Forest      ███████████████████████████████   94.8%
Neural Network     ██████████████████████████████    93.1%
SVM                █████████████████████████████     91.5%
Decision Tree      ████████████████████████          79.3%
Logistic Reg.      ███████████████████████           76.8%
KNN                ██████████████████████            74.2%
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

---

## ⚠️ Common Pitfalls

### 🔴 Overfitting — Memorizing Instead of Learning

<div align="center">
  <img src="https://upload.wikimedia.org/wikipedia/commons/thumb/1/19/Overfitting.svg/600px-Overfitting.svg.png" width="440" alt="Overfitting vs good fit curve"/>
  <br/><sub><i>The green overfit line nails every training point but will fail on new data</i></sub>
</div>

<br/>

```python
# ❌ Overfitting: Train 99% / Test 65%
model = DecisionTreeClassifier(max_depth=None)     # Unlimited depth!

# ✅ Regularize
model = DecisionTreeClassifier(max_depth=5, min_samples_leaf=10)
```

### 🟡 Data Leakage — Contaminated Metrics

```python
# ❌ Wrong: fit scaler on full data before split
X_scaled = scaler.fit_transform(X)
X_train, X_test = train_test_split(X_scaled)       # Leaks test stats!

# ✅ Correct: fit scaler only on training fold
X_train, X_test = train_test_split(X)
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)
```

### 🟠 Class Imbalance — Biased Toward Majority

```python
# ✅ SMOTE: synthesize minority samples
from imblearn.over_sampling import SMOTE
X_res, y_res = SMOTE(random_state=42).fit_resample(X_train, y_train)

# ✅ Or use balanced class weights
model = RandomForestClassifier(class_weight='balanced')
```

---

## 📚 Resources

### 📖 Books

| Book | Author | Level |
|------|--------|-------|
| Hands-On Machine Learning (3rd ed.) | Aurélien Géron | Beginner–Intermediate |
| Pattern Recognition and ML | Christopher Bishop | Advanced |
| The Elements of Statistical Learning | Hastie, Tibshirani, Friedman | Advanced |
| Deep Learning | Goodfellow, Bengio, Courville | Advanced |

### 🎓 Courses
- 🌐 [Andrew Ng — ML Specialization](https://www.coursera.org/specializations/machine-learning-introduction) (Coursera)
- 🌐 [fast.ai — Practical Deep Learning](https://www.fast.ai/)
- 🌐 [Google ML Crash Course](https://developers.google.com/machine-learning/crash-course)

### 🛠️ Tools & Libraries

![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-337AB7?style=flat&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-4B8BBE?style=flat&logo=python&logoColor=white)

---


<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=100&section=footer" width="100%"/>


</div>
