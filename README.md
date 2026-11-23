# 5G Power Consumption Forecasting

AI-driven power consumption forecasting framework for 5G base stations and network infrastructure.

## Project Structure
- `data/`: Raw and processed telemetry/power datasets
- `notebooks/`: Exploratory Data Analysis (EDA) and experimentation notebooks
- `src/`: Core preprocessing, feature engineering, and training pipelines
- `models/`: Saved model checkpoints and serialized weights
- `app/`: Inference service / dashboard application
- `reports/`: Technical documentation, evaluation metrics, and figures

## Getting Started
1. Clone the repository:
   ```bash
   git clone [https://github.com/amrsz1/5g-Power-consumption-Forecasting.git](https://github.com/amrsz1/5g-Power-consumption-Forecasting.git)
   cd 5g-Power-consumption-Forecasting




## Git Workflow & Branching Rules

To maintain code stability and prevent merge conflicts, all team members must adhere to the following branching strategy:

1. **Protected `main` Branch:**
   - The `main` branch holds only tested, stable, and production-ready code.
   - **Direct `push` to `main` is strictly prohibited.**

2. **Personal Member Branches:**
   - Every team member must work exclusively on a dedicated branch named after them (e.g., `ziad`, `mina`, `amr`) or prefixed with their name (e.g., `ziad/lstm-model`).
   - Always create your branch from the latest version of `main`.

3. **Pull Requests & Code Review:**
   - Once a feature or task is tested on your personal branch, push it to GitHub and open a **Pull Request (PR)** targeting `main`.
   - At least one other team member (or the team lead) must review and approve the PR before merging into `main`.

### Quick Command Reference for Team Members
```bash
# 1. Switch to main and pull latest updates
git checkout main
git pull origin main

# 2. Create and switch to your personal branch (first time)
git checkout -b <your-name>

# 3. Stage, commit, and push changes to your branch
git add .
git commit -m "Clear description of changes"
git push -u origin <your-name>










## Forecast Task Specification (Problem Formulation)

To ensure full alignment across data preprocessing, model architectures, and evaluation pipelines, the team has agreed on the following time-series forecasting formulation:

| Parameter | Agreed Value | Engineering & Modeling Justification |
| :--- | :--- | :--- |
| **Target Variable ($y$)** | `Energy` (Base Station level) | Total electrical energy consumption per Base Station (`BS`). |
| **Sampling Frequency ($\Delta t$)** | **1 Hour (`1H`)** | Matches the native granularity of `ECdata` and `CLdata` telemetry logs. |
| **Input Window / Lookback ($L$)** | **48 Hours (`48` steps)** | Captures two full diurnal (day/night) traffic cycles and weekday-to-weekend transitions. |
| **Forecast Horizon ($H$)** | **24 Hours (`24` steps)** | Enables day-ahead energy planning and proactive Energy Saving (ES) mode scheduling. |
| **Forecasting Strategy** | **Multi-Step Direct / Seq2Seq** | Given historical observations $X_{t-47:t}$, predict the next 24-hour trajectory $\hat{y}_{t+1:t+24}$ per Base Station. |
| **Train / Val / Test Split** | **Chronological Split (No Shuffling)** | Prevents data leakage; future windows are strictly evaluated out-of-time. |
| **Primary Evaluation Metrics** | **RMSE, MAE, and MAPE / sMAPE** | Evaluates both absolute energy error (kWh) and percentage accuracy across stations of varying capacity. |

### Tensor Shape Standard for Modeling
All preprocessing pipelines in `src/` must output sliding-window tensors adhering to:
* **Input Tensor ($X$):** `(Batch_Size, 48, Num_Features)`
* **Target Tensor ($Y$):** `(Batch_Size, 24)`
