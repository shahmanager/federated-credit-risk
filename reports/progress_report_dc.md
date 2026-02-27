# Distributed Computing Progress Report
### Subject: Distributed Computing (DC)
### Project: Federated Credit Risk Analysis — A Privacy-Preserving Distributed System
### Date: February 27, 2026
### Status: In Progress (Phase 2 of 4)

---

## 1. What Are We Building?

We are building a **distributed system where multiple banks can collaborate to train one shared AI model — without ever sharing their customer data with each other.**

Here's the core scenario:
- **Bank A** has loan data for 10,000 customers
- **Bank B** has loan data for 15,000 customers
- **Bank C** has loan data for 8,000 customers

If all three trained together, their combined AI model would be much more accurate. But they **legally cannot share customer data** — RBI regulations, GDPR, and data privacy laws prevent it.

**Our solution:** Each bank trains a model on its own data privately. They only share the *learned model weights* (the math — not the data) with a central coordinator. The coordinator combines these into one improved global model. This process repeats 30 times.

---

## 2. A Simple Analogy

Imagine 5 teachers each have a different set of practice exam papers.

- They each teach their students based on their own papers
- At the end of every week, each teacher shares their **teaching notes** (not the exam papers) with a principal
- The principal merges all the teaching notes into one improved set of notes
- Every teacher gets the updated notes to start the next week
- Repeat 30 times → everyone becomes a better teacher, and no student's exam paper was ever shared

In our project:
- **Teachers** = Banks
- **Students** = Loan applicants' data (private)
- **Teaching notes** = Neural network weights
- **Principal** = Our central server
- **Weekly meeting** = One communication round

---

## 3. Why Is This a Distributed Computing Problem?

It's distributed because:
1. **Data is spread** across 5 separate locations (banks) — it's never in one place
2. **Computation is parallel** — all 5 banks train their models at the same time
3. **Communication is the bottleneck** — banks need to send/receive model updates efficiently
4. **Failures happen** — some banks might be slow or unreachable (we simulate this too)
5. **No global state** — no single computer ever sees all the data

This mirrors real distributed systems like WhatsApp (messages processed across thousands of servers) or Google Search (queries handled across data centers worldwide).

---

## 4. What Have Others Done Before Us? (Literature Review)

| Approach | What It Does | Problem With It |
|---|---|---|
| **Traditional ML (centralized)** | All data collected on one server, model trained there | Requires raw data sharing — illegal for banks |
| **Parameter Server** (Google, 2012) | Workers compute, server aggregates | Still requires centralized data access |
| **MapReduce** (Google, 2004) | Splits computation across nodes | Designed for batch processing, not privacy-sensitive training |
| **Federated Averaging — FedAvg** (Google, 2017) | Each node trains locally, only model weights shared | ✅ Our approach — best balance of privacy + accuracy |
| **FedProx** (2020) | Improved FedAvg for unequal data | More complex; future extension |
| **Split Learning** (MIT, 2018) | Split the network between client and server | Less efficient communication |
| **Gossip Learning** (2019) | No central server — banks share directly | Slower, harder to analyze |

**Why we chose FedAvg:** It's the most well-studied, simplest to implement, and proven to work within 1-3% of centralized performance. It's the standard algorithm in academic federated learning research.

---

## 5. How Our System Works (Step by Step)

### The Big Picture

```
         ┌──────────────────────────────────┐
         │         CENTRAL SERVER           │
         │  (does NOT have any customer     │
         │   data — only the model)         │
         └───────────────┬──────────────────┘
                         │
         Step 1: Server sends current model to all banks
                         │
          ┌──────────────┼──────────────┐
          ↓              ↓              ↓
      [Bank 1]       [Bank 2]       [Bank 3]  ...
      Trains on      Trains on      Trains on
      own data       own data       own data
          │              │              │
          └──────────────┼──────────────┘
                         │
         Step 2: Banks send back updated model (not data)
                         │
         Step 3: Server averages all models together
                         │
         Step 4: Repeat 30 times
```

### One Round In Detail

1. **Server broadcasts** the current global model to all 5 banks (73 KB sent to each)
2. **Each bank trains** their local copy for 3 epochs on their private data
3. **Each bank sends back** their updated model (73 KB each)
4. **Server combines** all 5 models using weighted averaging:
   - Bank with more data gets more influence in the final combined model
   - Formula: `new_model = (bank1_model × bank1_size + bank2_model × bank2_size + ...) ÷ total_data`
5. **Server tests** the new combined model on a held-out test set
6. Repeat from Step 1

---

## 6. How We Split the Data Across Banks

Since we only have one dataset (German Credit — 1000 samples), we simulate 5 banks by splitting it:

**Method 1 — IID (Identical Distribution):**  
Each bank gets a random 200 samples. All banks see a similar mix of good/bad credit customers.  
→ *Like 5 bank branches in the same city — similar customer types*

**Method 2 — Non-IID (Different Distribution):**  
Each bank gets a skewed portion — Bank 1 might see mostly bad credit customers, Bank 2 mostly good.  
→ *Like comparing a rural cooperative bank vs. a corporate bank in Mumbai — very different customer profiles*

We test both and compare how the system performs. Non-IID is harder for the algorithm — it takes more rounds to converge.

---

## 7. Handling Slow Banks (Straggler Simulation)

In real-world distributed systems, some nodes are slower than others — network issues, outdated hardware, etc.

We simulate this by randomly making **1 out of 5 banks** respond slowly each round (with a random delay of 0.05–0.3 seconds). This is called a **straggler**.

We measure how much this slows down the total system and report this as part of our DC analysis.

---

## 8. What We Measure (DC Performance Metrics)

| What We Measure | Why It Matters |
|---|---|
| **Time per round** | How long each training cycle takes |
| **Total time for 30 rounds** | How long the full system runs |
| **How much data gets transmitted** | Model is 73 KB — so 30 rounds × 5 banks × 2 directions = ~21 MB total |
| **Straggler delay** | How much slow banks hurt total time |
| **How distributed helps** | Comparing Non-IID vs IID accuracy to show heterogeneity effects |

---

## 9. How DC Concepts Are Used in Our Project

| Distributed Computing Concept | How We Use It |
|---|---|
| **Client-Server Architecture** | Server coordinates; 5 bank clients train independently |
| **Parallelism** | All 5 banks train their models simultaneously |
| **Message Passing** | Model weights sent between server and clients each round |
| **Fault Tolerance** | System continues even if a client is slow (straggler simulation) |
| **Scalability** | System tested with 2, 3, 5, 7, 10 banks to see how it scales |
| **Data Distribution** | Data explicitly divided across nodes, never centralized |
| **Consistency** | All clients sync to same global model after each round |

---

## 10. How Our Solution Is Better Than Existing Approaches

| Problem | Traditional Solution | Our Solution |
|---|---|---|
| Banks can't share data | Can't train a shared model at all | ✅ FedAvg — train without sharing data |
| One bank's data is too small | Small datasets → poor model | ✅ Combined knowledge from 5 banks |
| Central server is a breach target | All data in one place = big risk | ✅ No raw data ever leaves each bank |
| Regulatory compliance | Violates GDPR/RBI data sharing rules | ✅ Only model weights shared — fully compliant |

---

## 11. Current Progress

| Phase | Task | Status |
|---|---|---|
| **Phase 1** | System design, data partitioning | ✅ Done |
| **Phase 2** | Client training module, FedAvg aggregator | ✅ Done |
| **Phase 3** | Full 30-round training loop, timing, straggler simulation | 🔄 In Progress |
| **Phase 4** | Scalability analysis, plots, final report | ⏳ Planned |

---

## 12. What We Expect to Show

By the end of the project:
1. **The federated model achieves nearly the same accuracy** as training on all data together (within 1-2%)
2. **Non-IID data makes convergence slower** — more rounds needed when banks have different customer types
3. **Straggler banks add measurable overhead** to each training round
4. **More banks → more time per round**, but also better model diversity — a clear tradeoff
5. **This system can realistically be deployed** in a multi-bank setting in India under current data privacy laws

---

## References

1. McMahan et al. (2017) — *Communication-Efficient Learning of Deep Networks from Decentralized Data* — the FedAvg paper we implement
2. Li et al. (2020) — *Federated Optimization in Heterogeneous Networks (FedProx)* — our future extension
3. Zhao et al. (2018) — *Federated Learning with Non-IID Data* — motivation for our Non-IID simulation
4. Dean et al. (2012) — *Large Scale Distributed Deep Networks* — foundational distributed ML work
5. Li et al. (2014) — *Scaling Distributed ML with the Parameter Server* — what we improve upon
