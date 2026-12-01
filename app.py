import pandas as pd 
import numpy  as np 
import streamlit as st 
import yfinance as yf 
import statsmodels.api as sm 
import statsmodels.formula.api as smf 
import plotly 
import matplotlib.pyplot as plt 
import plotly.graph_objects as go
from statsmodels.stats.outliers_influence import variance_inflation_factor , OLSInfluence
from statsmodels.stats.stattools import jarque_bera
from scipy import stats 
from statsmodels.stats.diagnostic import het_breuschpagan, het_white, acorr_breusch_godfrey
from statsmodels.stats.stattools import durbin_watson
from statsmodels.regression.rolling import RollingOLS
from arch import arch_model
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.api import VAR
from arch import arch_model
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression


st.set_page_config(
    page_title="STATSMODELS KUR 2-3-4 TERMİNAL",
    layout="wide",
)

st.title("STATSMODEL İLERİ DÜZEY EKONOMETRİ KUR 2-3-4 TERMİNAL")    

havuz= {
    "THYAO": "THYAO.IS",
    "PGSUS": "PGSUS.IS",
    "AKBNK": "AKBNK.IS",
    "TUPRS": "TUPRS.IS",
    "FROTO": "FROTO.IS",
    "BIST100": "XU100.IS",
    "USD": "TRY=X",
    "GOLD": "GC=F",
    "BRENT": "BZ=F",
    "BTC": "BTC-USD"    
}

st.sidebar.header("----EKONOMETRİK İFADELER----")

başlangıç_tarihi = st.sidebar.date_input("BAŞLANGIÇ TARİHİNİ GİRİNİZ :  " , pd.to_datetime("2022-10-01"))
bitiş_tarihi = st.sidebar.date_input("BİTİŞ TARİHİ GİRİNİZ : " , pd.to_datetime("2026-01-01"))
bagımlı = st.sidebar.selectbox("BAĞIMLI DEĞİŞKENİ GİRİNİZ (Y) " , key="BAĞIMLI",options=havuz)
bagımsız = st.sidebar.multiselect("BAĞIMSIZ DEĞİŞKENİ GİRİNİZ (X)", key="BAĞIMSIZ", options=havuz,default=["BIST100","USD"])
st.sidebar.subheader("LOGİT VE PROBİT GİRDİLERİ")
model_seç = st.sidebar.radio("MODEL TÜRÜNÜ SEÇİNİZ " , ["LOGİT","PROBİT"])
cokus_esigi = st.sidebar.slider("ÇÖKÜŞ EĞİŞİNİ GİRİNİZ" , -10.0,-1.0,-3.0,-0.1)
st.sidebar.subheader("EŞ BÜTÜNLEŞME - VAR")
var_lag = st.sidebar.slider("VaR GECİKME SAYISI / LAG ", 1,10,1 )
st.sidebar.subheader("SPREAD - Z_SCORE Girdileri")
spread_score = st.sidebar.slider("SPREAD - Z_SCORE", 1.5,3.0,2.0)
st.sidebar.subheader("GARCH & MARKOV")
with st.sidebar.expander("GARCH & MARKOV"):
    vol_model = st.radio("VOLATİLİTE MODELİ" , ["GARCH","EGARCH"])
    hata_model = st.radio("HATA DAĞILIMI" , ["t","Normal","SKEWT"])
    rejim_sayısı = st.radio("MARKOV REJİM SAYISI",[2,3])

if bagımlı == bagımsız:
    st.warning("LÜTFEN AYNI GÖSTERGELERİ SEÇMEYİNİZ !!")
    st.stop()

st.markdown("İLERİ EKONOMETRİK ANALİZ PANELİ")
st.markdown("---")

tab1,tab2,tab3,tab4 = st.tabs([
    "EKONOMETRİK İLİŞKİ",
    "LOGİT & PROBİT ",
    "EŞ BÜTÜNLEŞME & VAR",
    "GARCH & MARKOV",
    ])

##  VERİLERİ YAHOO FİNANCE ARACILIĞI İLE ÇEKTİK 
@st.cache_data(ttl=3600)
def veri_getir(secilen_semboller,başlangıç_tarihi , bitiş_tarihi):
    df = yf.download(tickers=secilen_semboller,start=başlangıç_tarihi,end=bitiş_tarihi,progress=False)["Close"]
    if isinstance(df.columns , pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)


    ters_havuz = {v: k for k, v in havuz.items()}
    df = df.rename(columns=ters_havuz)
    df = df.ffill().dropna()
    return df

secilen_semboller = [havuz[k] for k in [bagımlı] + bagımsız]
data = veri_getir(secilen_semboller, başlangıç_tarihi, bitiş_tarihi)

if data.empty:
    st.error("VERİ ÇEKİLİRKEN HATA MEYDANA GELDİ LÜTFEN TEKRAR DENEYİNİZ !!!")
    st.stop()


with tab1 : 
    st.subheader("EKONOMETRİK İLİŞKİ - NORMALİZE FİYAT HAREKETLERİ")
    st.markdown("---")
    x_terimleri = " + ".join([rf"\beta_{{{i+1}}} \text{{{x}}}_t" for i, x in enumerate(bagımsız)])
    denklem = rf"$$\text{{{bagımlı}}}_t = \beta_0 + {x_terimleri} + u_t$$"
    st.info(denklem)
    norm_df = (data / data.iloc[0])*100
    
    fig_norm = go.Figure()

    fig_norm.add_trace(
        go.Scatter(
            x=norm_df.index,
            y=norm_df[bagımlı],
            name=f"BAĞIMLI (Y): {bagımlı}",
            line=dict(color="blue",width=2.5)
        )
    )

    for x_hisse in bagımsız:
        fig_norm.add_trace(
            go.Scatter(
                x=norm_df.index,
                y=norm_df[x_hisse],
                name=f"BAĞIMSIZ (X) : {x_hisse}"
            )
        )

    fig_norm.update_layout(
        template="plotly_dark",
        height=450,
        margin= dict(l=20,r=20,t=40,b=20),
        hovermode="x unified",
        yaxis_title="NORMALİZE FİYAT"
    )
    st.plotly_chart(fig_norm , use_container_width=True)


with tab2: 
    st.subheader("LOGİT (LOJİSTİK) VE PROBİT MODELLER ")
    st.markdown("---")

    with st.expander("📘 Logit & Probit Modelleri Nedir? (Teori ve Yorumlama)"):
        st.markdown(r"""
        Bağımlı değişkenin **ikili (0 veya 1)** olduğu durumlarda (örneğin *çöküş günü = 1, normal gün = 0*) klasik OLS regresyonu 0'ın altında veya 1'in üstünde anlamsız olasılıklar üretebilir. **Logit** ve **Probit** modelleri, doğrusal birleşimi $S$-şeklinde bir fonksiyonla her zaman **$[0, 1]$ aralığına** sıkıştırır.
        """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**1. Logit Modeli (Lojistik Dağılım)**")
        st.latex(r"P(Y_t = 1 \mid X_t) = \frac{1}{1 + e^{-(\beta_0 + \beta_1 X_{1,t} + \dots + \beta_k X_{k,t})}}")
        st.markdown("""
        * Kuyrukları Normal dağılıma göre **biraz daha kalındır** (aşırı piyasa hareketlerine/uç olaylara karşı daha esnektir).
        * Katsayılar üzerinden **Odds Ratio (Bahis Oranı)** yorumu yapılabilir ($e^{\\beta}$).
        """)

    with col2:
        st.markdown("**2. Probit Modeli (Standart Normal CDF)**")
        st.latex(r"P(Y_t = 1 \ mid X_t) = \ Phi(\beta_0 + \beta_1 X_{1,t} + \dots + \beta_k X_{k,t})")
        st.markdown("""
        * Hata teriminin **Standart Normal** dağıldığını varsayar ($\ Phi$: Normal birikimli dağılım fonksiyonu).
        * Kuyruklar daha hızlı sıfıra iner; gizli bir eşik değişkeni (*latent variable*) varsayımına dayanır.
        """)

    st.info(
        "**Önemli Yorumlama Kuralı:** Logit ve Probit katsayıları ($\ beta$) OLS'deki gibi doğrudan *'X 1 birim artarsa olasılık şu kadar artar'* şeklinde okunmaz. "
        "Katsayının sadece **işareti** (artırıcı/azaltıcı yönü) ve **p-değeri** doğrudan yorumlanır; kesin olasılık etkisi için **Marjinal Etkilere (Marginal Effects)** bakılır."
    )

    getiriler = (100 * np.log(data / data.shift(1))).replace([np.inf, -np.inf], np.nan).dropna()    
    y_cokus = (getiriler[bagımlı] < cokus_esigi).astype(int)

    X = sm.add_constant(getiriler[bagımsız])

    if model_seç == "LOGİT":
        model = sm.Logit(y_cokus, X).fit(disp=False)
    else:
        model = sm.Probit(y_cokus, X).fit(disp=False)


    mfx = model.get_margeff(at="mean").summary_frame()
    st.subheader(f"ÇOKLU {model_seç} MARJİNAL ETKİLER (HER X'İN ÇÖKÜŞ OLASILIĞINA ETKİSİ)")
    st.dataframe(mfx.style.format("{:.4f}"),use_container_width=True)

    olasilik = model.predict(X) * 100
    gercek_cokus = olasilik[y_cokus == 1]

    fig_prob = go.Figure()

    fig_prob.add_trace(
        go.Scatter(
            x=olasilik.index,
            y=olasilik,
            name=f"{model_seç} ÇÖKÜŞ OLASILIĞI (%)",
            line=dict(color="red",width=2),
            fill="tozeroy",
            fillcolor="rgba(56,189,248,0.15)"
        ))

    fig_prob.add_trace(go.Scatter(
        x=gercek_cokus.index,
        y=gercek_cokus,
        mode="markers",
        name=f"GERÇEK ÇÖKÜŞ (< %{cokus_esigi})",
        marker=dict(color="blue",size=7,symbol="circle")
    ))
    fig_prob.add_hline(y=50, line_dash="dash", line_color="orange",annotation_text="%50 Eşiği")
    fig_prob.update_layout(
        title=f"{bagımlı}- {model_seç} GÜNLÜK ÇÖKÜŞ OLASLIĞI (%)",
        xaxis_title="TARİH",
        yaxis_title="OLASILIK (%)",
        yaxis=dict(range=[0,105]),
        template="plotly_dark",
        hovermode="x unified",
        height=450,
    )

    st.plotly_chart(fig_prob , use_container_width=True)

    # 2. MARJİNAL ETKİLER BAR GRAFİĞİ (Hangi X riski artırıyor/azaltıyor?)
    etkiler = mfx["dy/dx"] * 100  # Yüzde puan etkisi
    renkler = ["#EF4444" if val > 0 else "#10B981" for val in etkiler]

    fig_mfx = go.Figure(go.Bar(
    x=etkiler.index,
    y=etkiler.values,
    marker_color=renkler,
    text=[f"{v:+.2f}%" for v in etkiler.values],
    textposition="outside"
    ))

    fig_mfx.update_layout(
    title="Bağımsız Değişkenlerin Çöküş Olasılığına Marjinal Etkisi (dy/dx)",
    xaxis_title="Değişkenler (X)",
    yaxis_title="Olasılık Değişimi (Yüzde Puan)",
    template="plotly_dark",
    height=380
    )
    st.plotly_chart(fig_mfx, use_container_width=True)


with tab3:
    st.subheader("EŞ BÜTÜNLEŞME (PAIRS TRADING) & VAR ANALİZİ")
    st.markdown("---")

    with st.expander("📘 Eşbütünleşme & VAR Nedir? (Teori ve Yorumlama)"):
        st.markdown(r"""
        * **Eşbütünleşme (Engle-Granger):** İki varlığın fiyatları tek başına durağan olmasa da ($I(1)$), aralarındaki doğrusal kombinasyon (Spread) durağansa ($I(0)$) bu ikili uzun vadede birlikte hareket eder. $p < 0.05$ ise eşbütünleşme vardır ve **Z-Skoru** eşiği aştığında ortalamaya dönüş (*mean reversion*) fırsatı doğar.
        * **VAR & Granger Nedensellik:** Tüm varlıkların logaritmik getirilerinin (durağan seri) birbirinin geçmiş değerlerinden nasıl etkilendiğini inceler. *Granger $p < 0.05$* ise X'in geçmişi, Y'nin geleceğini öngörmede istatistiksel olarak bilgi taşır.
        """)

    # --- 1. BÖLÜM: ENGLE-GRANGER EŞBÜTÜNLEŞME & SPREAD Z-SKORU ---
    es_x = st.selectbox("Eşbütünleşme ve Etki-Tepki (IRF) İçin Karşılaştırma Varlığı (X):", bagımsız)

    log_y = np.log(data[bagımlı])
    log_x = np.log(data[es_x])

    t_stat, p_val, _ = coint(log_y, log_x)
    ols_pair = sm.OLS(log_y, sm.add_constant(log_x)).fit()
    hedge_ratio = ols_pair.params[es_x]
    spread = ols_pair.resid
    z_score = (spread - spread.mean()) / spread.std()

    c1, c2, c3 = st.columns(3)
    c1.metric("Engle-Granger p-değeri", f"{p_val:.4f}")
    c2.metric("Eşbütünleşme Durumu (α=0.05)", "VAR (Durağan Spread)" if p_val < 0.05 else "YOK")
    c3.metric("Hedge Oranı (β)", f"{hedge_ratio:.4f}")

    fig_z = go.Figure()
    fig_z.add_trace(go.Scatter(
        x=z_score.index, y=z_score,
        name=f"Spread Z-Skoru ({bagımlı} - {es_x})",
        line=dict(color="#38BDF8", width=1.8)
    ))
    fig_z.add_hline(y=spread_score, line_dash="dash", line_color="#EF4444", annotation_text=f"+{spread_score} (Short Spread)")
    fig_z.add_hline(y=-spread_score, line_dash="dash", line_color="#10B981", annotation_text=f"-{spread_score} (Long Spread)")
    fig_z.add_hline(y=0, line_dash="dot", line_color="gray")

    fig_z.update_layout(
        title=f"{bagımlı} vs {es_x} — Spread Z-Skoru",
        xaxis_title="Tarih",
        yaxis_title="Z-Skoru (σ)",
        template="plotly_dark",
        hovermode="x unified",
        height=400
    )
    st.plotly_chart(fig_z, use_container_width=True)

    st.markdown("---")

    # --- 2. BÖLÜM: VAR MODELİ, GRANGER NEDENSELLİK & ETKİ-TEPKİ (IRF) ---
    st.subheader(f"VAR({var_lag}) MODELİ — GRANGER NEDENSELLİK & ETKİ-TEPKİ (IRF)")

    ret_var = (100 * np.log(data / data.shift(1))).replace([np.inf, -np.inf], np.nan).dropna()
    var_fit = VAR(ret_var).fit(var_lag)

    # Granger Nedensellik Tablosu (Her X -> Y)
    granger_list = []
    for x_col in bagımsız:
        g_test = var_fit.test_causality(caused=bagımlı, causing=[x_col], kind="f")
        granger_list.append({
            "Neden (X)": x_col,
            "Sonuç (Y)": bagımlı,
            "F-İstatistiği": g_test.test_statistic,
            "p-değeri": g_test.pvalue,
            "Granger Nedensellik (α=0.05)": "VAR" if g_test.pvalue < 0.05 else "YOK"
        })

    granger_df = pd.DataFrame(granger_list)
    st.dataframe(
        granger_df.style.format({"F-İstatistiği": "{:.4f}", "p-değeri": "{:.4f}"}),
        use_container_width=True
    )

    # 10 Günlük Etki-Tepki Grafiği (es_x şokuna bagımlı tepkisi)
    irf = var_fit.irf(10)
    idx_y = ret_var.columns.get_loc(bagımlı)
    idx_x = ret_var.columns.get_loc(es_x)
    tepki = irf.orth_irfs[:, idx_y, idx_x]

    fig_irf = go.Figure()
    fig_irf.add_trace(go.Scatter(
        x=list(range(len(tepki))),
        y=tepki,
        mode="lines+markers",
        name=f"{es_x} → {bagımlı} Tepkisi",
        line=dict(color="#F59E0B", width=2.5)
    ))
    fig_irf.add_hline(y=0, line_dash="dash", line_color="gray")
    fig_irf.update_layout(
        title=f"Etki-Tepki (IRF): {es_x}'deki 1 Std. Şoka {bagımlı}'nun 10 Günlük Tepkisi",
        xaxis_title="Gün (Gecikme)",
        yaxis_title="Getiri Tepkisi (%)",
        template="plotly_dark",
        height=380
    )
    st.plotly_chart(fig_irf, use_container_width=True)



with tab4 :
    st.subheader("GARCH & MARKOV")
    st.markdown("---")

    
    getiriler = (100 * np.log(data / data.shift(1))).replace([np.inf, -np.inf], np.nan).dropna()    

    m_garch = arch_model(getiriler[bagımlı], vol="GARCH", p=1,q=1,dist="t").fit(disp="off")
    m_gjr = arch_model(getiriler[bagımlı] , vol="GARCH" , p=1,o=1,q=1,dist="t").fit(disp="off")
    m_egarch = arch_model(getiriler[bagımlı] , vol="EGARCH", p=1,o=1,q=1,dist="t").fit(disp="off")

    m1, m2, m3 = st.columns(3)

    m1.metric("GARCH(1,1)-t (AIC)", f"{m_garch.aic:.2f}", f"BIC: {m_garch.bic:.2f}", delta_color="off")
    m2.metric("GJR-GARCH(1,1,1)-t (AIC)", f"{m_gjr.aic:.2f}", f"BIC: {m_gjr.bic:.2f}", delta_color="off")
    m3.metric("EGARCH(1,1,1)-t (AIC)", f"{m_egarch.aic:.2f}", f"BIC: {m_egarch.bic:.2f}", delta_color="off")


    gamma = m_gjr.params["gamma[1]"]
    gamma_p = m_gjr.pvalues["gamma[1]"]

    if gamma > 0 and gamma_p < 0.05:
        st.info(f"-> p < 0.05 ve Gamma > 0: Kötü haberler {bagımlı} volatilitesini iyi haberlerden anlamlı ölçüde daha sert patlatıyor!")
    else:
        st.warning("-> Asimetrik kaldıraç etkisi istatistiksel olarak baskın değil.")


    gamma_fig = go.Figure()

    gamma_fig.add_trace(
        go.Scatter(
            x=getiriler.index,
            y=m_garch.conditional_volatility,
            name="GARCH (1,1)",
            opacity=0.6,
        )
    )
    gamma_fig.add_trace(
        go.Scatter(
            x=getiriler.index,
            y=m_gjr.conditional_volatility,
            name="GJR-GARCH(1,1,1)-t (Asimetrik)",
            line=dict(width=1.5),
        )
    )

    gamma_fig.update_layout(
        template="plotly_dark",
        title="NVDA — Simetrik GARCH vs. Asimetrik GJR-GARCH Koşullu Volatilite (%)",
        yaxis_title="Günlük Volatilite (%)",
        height=380,
        hovermode="x unified")
    
    st.plotly_chart(gamma_fig , use_container_width=True)

    st.subheader("MARKOV")
    st.markdown("---")

    ms_model = MarkovRegression(
        getiriler[bagımlı].squeeze(),
        k_regimes=2,
        trend="c",
        switching_variance=True
    )
    ms_res = ms_model.fit(disp=False)

    s0, s1 = ms_res.params["sigma2[0]"], ms_res.params["sigma2[1]"]
    stres_idx = 1 if s1 > s0 else 0
    sakin_idx = 1 - stres_idx

    durations = ms_res.expected_durations
    stres_prob = ms_res.smoothed_marginal_probabilities[stres_idx]
    son_olasilik = stres_prob.iloc[-1] * 100

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Sakin Rejim (Günlük Vol.)",
        f"%{np.sqrt(ms_res.params[f'sigma2[{sakin_idx}]']):.2f}",
        f"Ort. Süre: {durations[sakin_idx]:.1f} gün",
        delta_color="off"
    )
    m2.metric(
        "Stres Rejimi (Günlük Vol.)",
        f"%{np.sqrt(ms_res.params[f'sigma2[{stres_idx}]']):.2f}",
        f"Ort. Süre: {durations[stres_idx]:.1f} gün",
        delta_color="off"
    )
    m3.metric(
        "Son Gün Stres Olasılığı",
        f"%{son_olasilik:.1f}",
        "STRES / KRİZ" if son_olasilik > 50 else "SAKİN PİYASA",
        delta_color="off"
    )

    # Stres Rejimi Olasılık Grafiği
    fig_ms = go.Figure()
    fig_ms.add_trace(go.Scatter(
        x=stres_prob.index,
        y=stres_prob * 100,
        name="Stres Rejimi Olasılığı (%)",
        line=dict(color="#EF4444", width=1.8),
        fill="tozeroy",
        fillcolor="rgba(239, 68, 68, 0.2)"
    ))
    fig_ms.add_hline(y=50, line_dash="dash", line_color="orange", annotation_text="%50 Eşiği")
    fig_ms.update_layout(
        title=f"{bagımlı} — Yüksek Volatilite (Stres / Kriz) Rejimi Olasılığı (%)",
        yaxis_title="Olasılık (%)",
        yaxis=dict(range=[0, 105]),
        template="plotly_dark",
        hovermode="x unified",
        height=380
    )
    st.plotly_chart(fig_ms, use_container_width=True)

    # Ham özet tablolarını da görmek istersen:
    with st.expander("Markov Switching Model Özet Tabloları"):
        st.text(ms_res.summary().tables[1])
        st.text(ms_res.summary().tables[2])            
