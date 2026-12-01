# 📊 Quantitative Econometrics & Volatility Terminal

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](CANLI-DEMO-LINKI)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![Statsmodels](https://img.shields.io/badge/Statsmodels-Econometrics-0F172A?style=flat-square)
![Arch](https://img.shields.io/badge/ARCH-Volatility-1E293B?style=flat-square)

An interactive financial econometrics terminal built with **Streamlit, Statsmodels, Arch, and Plotly**. Designed for real-time time-series diagnostics, crash probability estimation, asymmetric volatility modeling, and regime-switching analysis across equities, indices, and crypto assets.

*Streamlit, Statsmodels, Arch ve Plotly ile geliştirilmiş etkileşimli finansal ekonometri terminali. Hisse senedi, endeks ve kripto varlıklar üzerinde gerçek zamanlı zaman serisi teşhisi, çöküş olasılığı tahmini, asimetrik volatilite ve rejim değişimi analizleri sunar.*

---

## 🚀 Key Modules / Temel Modüller

| Tab | Econometric Models | Financial Application |
| :--- | :--- | :--- |
| **1. Data & Relations** | Log-Returns, Rolling Statistics, Correlation | Asset dynamics and preliminary data diagnostics |
| **2. Crash Probability** | **Logit & Probit** (Marginal Effects) | Next-day panic sell-off probability estimation |
| **3. Cointegration & VAR** | **Engle-Granger**, Spread Z-Score, **VAR**, Granger Causality, **IRF** | Long-run equilibrium and shock transmission analysis |
| **4. Volatility & Regimes** | **GARCH(1,1)**, **GJR-GARCH**, **EGARCH**, **Markov Switching** | Leverage effect testing and calm vs. stress regime detection |

---

## 📸 Terminal Preview / Ekran Görüntüleri

![LOGİT-PROBİT MODEL](assets/logit-probit-modelleme.png)

---

## ⚙️ Local Installation / Kurulum

```bash
git clone [https://github.com/utku-gumus/quant-econometrics-terminal.git](https://github.com/utku-gumus/quant-econometrics-terminal.git)
cd quant-econometrics-terminal
pip install -r requirements.txt
streamlit run app.py
