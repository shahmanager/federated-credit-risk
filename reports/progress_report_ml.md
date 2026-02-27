# ML Progress Report
### Subject: Machine Learning
### Project: Credit Risk Prediction Using Neural Networks
### Date: February 27, 2026
### Status: In Progress (Phase 2 of 4)

---

## 1. What Are We Doing?

We are building a computer program that **predicts whether a bank should give a loan to a person or not** — based on their financial history.

When someone applies for a loan, the bank needs to decide:  
- Is this person likely to repay? → **Good credit risk → Approve**
- Is this person likely to default? → **Bad credit risk → Reject**

Right now, banks use simple score-based systems (like CIBIL score) that are rigid and outdated. Our project uses a **Neural Network** — a type of machine learning model — to make this prediction more accurately by learning from historical data.

---

## 2. Why Are We Doing This?

Banks approve or reject thousands of loans every day. Even a **1% better prediction accuracy** can save crores of rupees in bad loans.

Problems with current approaches:
- **Rule-based systems** (e.g., "reject if salary < ₹20,000") are too rigid — they miss patterns
- **Simple statistical models** (like logistic regression) cannot understand complex relationships between factors like age, loan purpose, and income together
- They require manual updates whenever the economy changes

Our **neural network learns these patterns automatically** from past loan data and generalizes to new applicants.

---

## 3. What Have Others Done Before Us? (Literature Review)

Many researchers have tried to solve credit risk prediction:

| What They Used | What's Good About It | What's Missing |
|---|---|---|
| **Logistic Regression** (1980s) | Simple, interpretable | Can't learn complex patterns |
| **Decision Trees** (1990s) | Easy to explain | Overfits small datasets |
| **Random Forests** (2000s) | Very accurate on tabular data | Too complex to explain to regulators |
| **Neural Networks** (2010s) | Learns deep patterns automatically | Earlier work lacked proper regularization |
| **Our approach** | Modern neural network with proper regularization + can work across banks (federated) | Novel combination |

**The gap we fill:** No prior work has tested a properly regularized neural network specifically designed to work across multiple banks simultaneously (without sharing private customer data).

---

## 4. What Dataset Are We Using?

**German Credit Dataset** — from UCI Machine Learning Repository (publicly available)

- **1,000 loan applicants** from a German bank
- **20 pieces of information** per applicant: age, loan duration, loan amount, employment status, savings, credit history, etc.
- **Label:** Good credit (70%) or Bad credit (30%)
- We convert this to: **1 = Bad (risky), 0 = Good (safe)** — we want to detect the risky ones

### How We Clean the Data

Raw data is messy — we prepare it step by step:

1. **Fix missing values** → fill blanks with the average (for numbers) or most common value (for categories)
2. **Convert categories** → "Self-employed" becomes a 0/1 column; same for "Married", "Renting house", etc.
3. **Normalize numbers** → Scale all numbers so they're in a similar range (prevents big numbers like "loan amount = ₹50,000" from dominating small ones like "age = 28")
4. **Split data** → 800 samples for training, 200 for testing (model never sees the test set during training)

After cleaning: each person is represented as **61 numbers** fed into our model.

---

## 5. Our Model — How the Neural Network Works

Think of our neural network as a **chain of filters**:

```
Person's 61 features
    ↓
Filter 1: Find basic patterns   (128 neurons)
    ↓
Filter 2: Combine patterns      (64 neurons)
    ↓
Filter 3: Refine               (32 neurons)
    ↓
Answer: Good or Bad credit?    (1 output — probability)
```

Each "filter" is a layer that learns which features matter. After training on 800 examples, the model learns things like: *"People with short employment history + high loan amount + no savings → high risk."*

### Why We Made These Choices

| What We Used | Plain English Reason |
|---|---|
| **3 layers (128→64→32)** | Small enough to learn from 800 samples without memorizing them; big enough to find patterns |
| **Dropout** (randomly turn off neurons during training) | Forces the model to not rely on just one feature — like studying without being able to look at specific notes |
| **Batch Normalization** | Keeps the math stable during training — like keeping all ingredients in a recipe at the same scale |
| **Adam Optimizer** | The smartest way to adjust model weights — learns fast at first, carefully later |
| **Class weight adjustment** | We have 700 good and 300 bad credit samples. Without adjustment, model just says "everyone is good" and gets 70% accuracy by doing nothing. We fix this by penalizing missed bad-credit predictions more |
| **Loss function (BCE)** | The mathematical score that tells the model how wrong it was — it's minimized during training |

---

## 6. How We Measure Success

A bank cares more about **missing a bad borrower (false negative)** than **wrongly rejecting a good one** — because approving a defaulter costs much more.

We measure:

| Metric | What It Means |
|---|---|
| **Accuracy** | % of all predictions that are correct |
| **Precision** | Of those we predicted as "bad", how many actually were? |
| **Recall** | Of all actual bad credit people, how many did we correctly catch? |
| **F1-Score** | Balance between precision and recall |
| **ROC-AUC** | Overall ability to separate good from bad at any threshold |
| **Confusion Matrix** | Visual table: how many we got right/wrong in each category |

---

## 7. What We Plan to Compare

We will run two versions and compare:

| Version | What It Is |
|---|---|
| **Centralized Baseline** | All 1000 samples trained together on one machine |
| **Federated Learning** | 5 banks each train on their private portion; model is combined without sharing raw data |

Expected result: Federated model achieves within 2-3% of the centralized model's accuracy — while providing full data privacy.

---

## 8. Current Progress

| Phase | Task | Status |
|---|---|---|
| **Phase 1** | Data loading, cleaning, preparation | ✅ Done |
| **Phase 2** | Neural network model implementation | ✅ Done |
| **Phase 3** | Running experiments, comparing models | 🔄 In Progress |
| **Phase 4** | Final analysis, plots, report | ⏳ Planned |

---

## 9. What We Expect to Find

- Our neural network will outperform simple models (logistic regression) by **3-5% accuracy**
- The federated version will achieve **within 2% of centralized** accuracy
- We'll show which features matter most (age, savings level, loan duration)
- We'll demonstrate that neural networks can serve as an interpretable, fair credit scoring tool

---

## References (Key Papers)

1. Baesens et al. (2003) — Compared 8 ML models on credit data; neural networks ranked in top 3
2. Brown & Mues (2012) — Credit scoring with class imbalance; showed importance of cost-sensitive learning
3. McMahan et al. (2017) — Federated Averaging algorithm (FedAvg) — the basis of our distributed approach
4. Srivastava et al. (2014) — Dropout regularization
5. Ioffe & Szegedy (2015) — Batch Normalization
