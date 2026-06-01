Dataset: https://www.kaggle.com/datasets/sudhaveerapaneni/oxford-dataset

What this project is

  A battery State-of-Health (SOH) prediction pipeline with a web dashboard.
  It takes raw electrochemical cycling data from lithium-ion batteries, runs
  physics-informed signal processing (dQ/dV incremental capacity analysis),
  and uses an ElasticNet regression model to predict how much capacity a cell
  has retained (SOH = 1.0 = fully healthy, 0.8 = end-of-life threshold).

  The dataset is the Oxford Battery Degradation Dataset
  (Oxford_Battery_Degradation_Dataset_1.mat, 8 graphite/NMC pouch cells).

  There are two primary user flows:

  - Flow 1: Batch training — upload cycle data for multiple cells, train an
    ElasticNet model via leave-one-cell-out cross-validation, get a full SOH
    trajectory and degradation mechanism report for each cell.
  - Flow 2: Single-cell prediction — provide discharge cycle measurements for
    a new cell, run the trained model, and get an SOH estimate + plain-language
    explanation of which degradation mechanism is active.

  ---
  Running the dashboard

  Local:
    pip install -r requirements.txt
    python server.py
    open http://localhost:5000
