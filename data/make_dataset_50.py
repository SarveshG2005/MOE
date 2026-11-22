"""Create router_data_50.csv — 50-example subset for comparison study."""

import pandas as pd

data = [
    # ── Clear medical — 20 examples ──────────────────────────────────────
    ("What are the symptoms of diabetes?", 0),
    ("How is hypertension treated?", 0),
    ("What causes chest pain?", 0),
    ("What is the dosage of paracetamol?", 0),
    ("How does chemotherapy work?", 0),
    ("What are signs of pneumonia?", 0),
    ("How is blood pressure measured?", 0),
    ("What is insulin resistance?", 0),
    ("How do vaccines work?", 0),
    ("What causes anaemia?", 0),
    ("What is the treatment for tuberculosis?", 0),
    ("How is cancer diagnosed?", 0),
    ("What are symptoms of malaria?", 0),
    ("How does dialysis work?", 0),
    ("What is the function of the liver?", 0),
    ("What causes kidney failure?", 0),
    ("How is asthma managed?", 0),
    ("What is the difference between virus and bacteria?", 0),
    ("How do antibiotics work?", 0),
    ("What is a normal blood sugar level?", 0),

    # ── Clear finance — 20 examples ──────────────────────────────────────
    ("What is a P/E ratio?", 1),
    ("How does compound interest work?", 1),
    ("What is a hedge fund?", 1),
    ("How do I calculate portfolio risk?", 1),
    ("What is a margin call?", 1),
    ("How does a bond yield work?", 1),
    ("What is diversification in investing?", 1),
    ("How is inflation measured?", 1),
    ("What is a bull market?", 1),
    ("How does short selling work?", 1),
    ("What is dollar cost averaging?", 1),
    ("How do mutual funds work?", 1),
    ("What is a stock dividend?", 1),
    ("How is return on investment calculated?", 1),
    ("What is market capitalisation?", 1),
    ("How does an IPO work?", 1),
    ("What is quantitative easing?", 1),
    ("How do interest rates affect bonds?", 1),
    ("What is a credit default swap?", 1),
    ("How does venture capital work?", 1),

    # ── Ambiguous — 10 examples ───────────────────────────────────────────
    ("What is the risk of this exposure?", 0),
    ("What is our market exposure?", 1),
    ("What is the current bond yield?", 1),
    ("What is the drug yield in this synthesis?", 0),
    ("What is the patient discharge plan?", 0),
    ("What is the discharge of funds?", 1),
    ("What is the stress test result for the patient?", 0),
    ("What is the bank stress test result?", 1),
    ("What is the surgical margin?", 0),
    ("What is the profit margin?", 1),
]

df = pd.DataFrame(data, columns=["query", "label"])
df.to_csv("data/router_data_50.csv", index=False)
print(f"Total examples : {len(df)}")
print(f"Medical    (0) : {len(df[df.label == 0])}")
print(f"Finance    (1) : {len(df[df.label == 1])}")