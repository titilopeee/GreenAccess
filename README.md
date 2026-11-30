# 🌱 GreenAccess: Inclusive & Green Finance Explorer

**10Alytics Data Hackathon 2026, Finance track**

How can fintech expand access to financial services while steering capital toward sustainable businesses?
GreenAccess scores people and businesses on two axes:

1. **Financial inclusion likelihood:** a machine-learning model trained on the World Bank **Global Findex 2025**
   microdata (144,090 adults, 141 economies).
2. **Green practice score:** a transparent checklist of 8 resource-efficiency practices.

Together they place each business in the **Green Inclusion Matrix**:

| | Low green score | High green score |
|---|---|---|
| **High inclusion likelihood** | Bankable, needs a green nudge | Green champion |
| **Low inclusion likelihood** | Long-term development | **Hidden green opportunity** (priority segment) |

## App features
- **Global overview:** world map of account ownership, the gap between actual and expected inclusion, drivers of inclusion, and the largest pools of "reachable unbanked" adults
- **Country explorer:** who is left out (gender, income, education, location, phone) and regional comparison
- **Green Inclusion check:** score a business owner, see why (factor contributions), their quadrant, and recommended fintech products
- **Method:** data, validation, fairness check, limitations

## Model results (5-fold cross-validation)
| Model | ROC-AUC | PR-AUC | Accuracy | F1 |
|---|---|---|---|---|
| Logistic regression (deployed) | 0.875 | 0.951 | 82.2% | 0.883 |
| Gradient boosting (benchmark) | 0.887 | 0.956 | 83.2% | 0.889 |
| Demographics only (no country) | 0.792 | 0.908 | 77.8% | 0.860 |

The transparent logistic regression is deployed: it is only ~1 point of AUC behind gradient boosting, and every prediction
can be explained factor by factor.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Retrain the model
```bash
pip install scikit-learn pandas numpy
python training/train_model.py path/to/WLD_2024_FINDEX_v02_M_CSV.zip
```

## Data
World Bank, *The Global Findex Database 2025*, microdata WLD_2024_FINDEX_v02_M (World Bank Microdata Library).
