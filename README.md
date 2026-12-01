<div align="center">

# 📊 Quantitative Econometrics & Volatility Terminal

**Developed & Maintained by [Utku Gümüş](https://github.com/utku-gumus)**  
*Economics Undergraduate | Quantitative Finance, Applied Econometrics & Financial Data Science*

<br/>

[![Live Terminal](https://img.shields.io/badge/🚀_Live_Terminal-Streamlit_App-FF4B4B?style=for-the-badge)](https://utku-quant-terminal.streamlit.app)
[![GitHub](https://img.shields.io/badge/Author-Utku_Gümüş-181717?style=for-the-badge&logo=github)](https://github.com/utku-gumus)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Econometrics](https://img.shields.io/badge/Engine-Statsmodels_%7C_ARCH-0F172A?style=for-the-badge)](https://www.statsmodels.org/)

<br/>

**[🇬🇧 English](#-overview)**  •  **[🇹🇷 Türkçe](#-genel-bakış)**  •  **[🧠 Models](#-econometric-architecture)**  •  **[📸 Preview](#-terminal-preview)**  •  **[⚙️ Setup](#-local-installation)**

</div>

---

## 🇬🇧 Overview

**Quantitative Econometrics & Volatility Terminal** is an interactive, multi-asset financial research platform built by **Utku Gümüş**. Designed to bridge econometric theory with real-time market data (`yfinance`), the terminal automates stationarity diagnostics, tail-risk crash probability estimation, multivariate shock transmission, and regime-dependent volatility modeling through a dark-mode **Plotly & Streamlit** interface.

## 🇹🇷 Genel Bakış

**Utku Gümüş** tarafından geliştirilen bu terminal; ekonometri teorisini canlı piyasa verileriyle (`yfinance`) birleştiren etkileşimli bir kantitatif finans araştırma platformudur. Tek bir arayüz üzerinden varlıklar arası eşbütünleşme ilişkilerini, ertesi gün piyasa çöküş olasılıklarını, asimetrik volatilite kümelenmesini ve kriz/sakin piyasa rejimlerini gerçek zamanlı olarak modeller.

---

## 🧠 Econometric Architecture / Ekonometrik Mimari

| Module / Sekme | Models & Statistical Tests | Financial Objective / Finansal Amaç |
| :--- | :--- | :--- |
| **01. Econometric Relations** | Log-Returns, Rolling Volatility, Cross-Correlation | Analyzing return distributions, stylized facts, and inter-market dynamics |
| **02. Logit & Probit** | Binary **Logit & Probit** (MLE, Marginal Effects $dy/dx$) | Estimating next-day sharp drawdown / panic sell-off probabilities |
| **03. Cointegration & VAR** | **Engle-Granger**, Spread Z-Score, **VAR(p)**, Granger Causality, **IRF** | Testing long-run equilibrium and dynamic shock propagation between assets |
| **04. GARCH & Markov** | **GARCH(1,1)**, **GJR-GARCH**, **EGARCH** (Student-t), **Markov Switching** | Measuring asymmetric leverage effects ($\gamma$) and detecting calm vs. crisis regimes |

---

## 📸 Terminal Preview / Ekran Görüntüleri

> 🔴 **Live Interactive App / Canlı Uygulama:** [utku-quant-terminal.streamlit.app](https://quant-econometrics-terminal.streamlit.app/)

<!-- Ekran görüntülerini assets/ klasörüne yükledikten sonra aşağıdaki iki satırın başındaki ve sonundaki yorum işaretlerini kaldır:
![Logit & Probit Crash Probability](assets/logit_probit.png)
![GARCH & Markov Regime Switching](assets/garch_markov.png)
-->

---

## 📂 Repository Structure / Proje Yapısı

```text
quant-econometrics-terminal/
├── app.py               # Main Streamlit & Plotly quantitative terminal application
├── requirements.txt     # Production dependencies (statsmodels, arch, yfinance, plotly)
├── assets/              # Dashboard screenshots & visual previews
└── README.md            # Bilingual documentation
