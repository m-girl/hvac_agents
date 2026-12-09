# HVAC Agents - Area 6: Data, Models and Evaluation

**Course:** ITAI 2376 Deep Learning, Houston Community College
**Group:** 2, Section 14562
**Team:** Mary Ann Mastri, Luiz Paludo, Cesar Antonio Noriega Martinez
**Project:** AI-powered HVAC operations assistant for cruise ships (Option 3, Multi-Agent Collaborative System)

## What this repository contains
This repository holds Mary Ann Mastri's part of the group project: the data checks, the anomaly detection models and the evaluation (Area 6).
The full multi-agent application (Coordinator, Analyst, Knowledge and Safety Reviewer agents, Input Guard, demo and tests) is in the team repository:
https://github.com/Luizpaludo/hvac-agents

Mary Ann's reflection is in the group Project Report (Section 6).

## Contents
```
README.md              this file
requirements.txt       Python packages
area6/
  README.md            method, run order, outputs and limits
  area6_step1_data_check.ipynb
  area6_step2_isolation_forest.ipynb
  area6_step3_autoencoder.ipynb
  outputs/             result tables and the learning curve
```

## How to run (Google Colab)
1. Download the LBNL FDD single-duct AHU data set (DOI 10.25984/1881324) and place the files in Google Drive under `MyDrive/hvac_data`. The data is not included in this repository because of its size.
2. Open and run the notebooks in order: Step 1, then Step 2, then Step 3.
3. Results are saved to `MyDrive/hvac_data/area6_outputs`.

## What the notebooks do
- **Step 1:** loads the 21 files, builds a data dictionary, validates the data (columns, timestamps, gaps, ranges) and measures how visible each fault is.
- **Step 2:** Isolation Forest baseline on 60-minute windows from occupied hours, with reward-based threshold tuning.
- **Step 3:** PyTorch autoencoder (28-64-32-8-32-64-28) and the comparison with the Isolation Forest.

## Main results (held-out fault files, simulated building data)
| Model | Threshold | Recall (visible faults) | Recall (all windows) | False alarms |
| --- | --- | --- | --- | --- |
| Isolation Forest | tuned (90th pct) | 0.12 | 0.11 | 10.4% |
| Autoencoder | default (99th pct) | 0.69 | 0.55 | 1.1% |
| Autoencoder | tuned (90th pct) | 0.92 | 0.75 | 11.0% |

## Data findings
- Six of the 20 fault files are exact duplicates (4 oa_bias, 4 coi_leakage files identical), so they were excluded from tuning to avoid leakage.
- The supply pressure set point (SA_SP) is in different units in the fault-free and faulty files, so that residual feature was removed.
- The four supply-side bias files are named coi_bias, not sa_bias as in the data documentation.

## Limits
Results are validation on simulated building data, not cruise ship data. Labels are by file, not by window. Results come from one training run with one random seed. The system is advisory only; a human approves every recommendation.
