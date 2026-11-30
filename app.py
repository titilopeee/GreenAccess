"""GreenAccess: financial inclusion + sustainability explorer (10Alytics Hackathon 2026, Finance track)."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from scoring import (MODEL, EDUCATION, INCOME, GREEN_PRACTICES, RECOMMENDATIONS,
                     inclusion_score, green_score, quadrant)

st.set_page_config(page_title="GreenAccess: Inclusive & Green Finance", page_icon="🌱", layout="wide")

GREEN, BLUE, ORANGE, GREY = "#2d6a4f", "#457b9d", "#e76f51", "#6c757d"


@st.cache_data
def load():
    cs = pd.read_csv("data/country_stats.csv")
    br = pd.read_csv("data/country_breakdowns.csv")
    return cs, br


cs, br = load()
pct = lambda x: f"{x:.0%}"

st.title("🌱 GreenAccess")
st.caption("Who can fintech bring into the formal financial system, and which of them should green capital reach first? "
           f"Built on {MODEL['source']} ({MODEL['n_train']:,} adults, {len(cs)} economies).")

tab1, tab2, tab3, tab4 = st.tabs(["🌍 Global overview", "🔎 Country explorer", "🌱 Green Inclusion check", "ℹ️ Method"])

# ---------------------------------------------------------------- Global overview
with tab1:
    w = cs["pop_adult"]
    world_rate = (cs["account"] * w).sum() / w.sum()
    total_unbanked = (cs["unbanked"] * w).sum()
    total_reachable = cs["reachable_unbanked_adults"].sum()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Adults with an account (covered economies)", pct(world_rate))
    c2.metric("Unbanked adults", f"{total_unbanked / 1e9:.2f} bn")
    c3.metric("'Reachable' unbanked adults", f"{total_reachable / 1e6:,.0f} m",
              help="Unbanked adults whose profile looks like people who DO have accounts (model probability ≥ 60%). "
                   "These are the easiest wins for fintech onboarding.")
    c4.metric("Model accuracy (ROC-AUC)", f"{MODEL['performance']['Logistic regression (deployed)']['roc_auc']:.3f}")

    metric_choice = st.radio("Map indicator", ["Account ownership", "Gap vs. expected", "Reachable unbanked (share of adults)"],
                             horizontal=True)
    col = {"Account ownership": "account", "Gap vs. expected": "gap_vs_expected",
           "Reachable unbanked (share of adults)": "reachable_unbanked"}[metric_choice]
    scale = "RdYlGn" if col != "reachable_unbanked" else "Oranges"
    fig = px.choropleth(cs, locations="iso3", color=col, hover_name="economy", color_continuous_scale=scale,
                        color_continuous_midpoint=0 if col == "gap_vs_expected" else None,
                        hover_data={"iso3": False, "account": ":.0%", "expected_from_demographics": ":.0%",
                                    "reachable_unbanked_adults": ":,.0f"})
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=430, coloraxis_colorbar=dict(tickformat=".0%"))
    st.plotly_chart(fig, use_container_width=True)
    if col == "gap_vs_expected":
        st.caption("Gap vs. expected = actual account ownership minus what the country's population profile "
                   "(age, gender, education, income, phone, internet…) predicts. Red = underperforming: "
                   "barriers beyond demographics (regulation, trust, infrastructure).")

    left, right = st.columns(2)
    with left:
        st.subheader("What drives account ownership?")
        coef = MODEL["coef"]
        drivers = pd.DataFrame({
            "factor": ["Owns a mobile phone", "Uses the internet", "Tertiary education", "Secondary education",
                       "Richest 20% (vs poorest)", "In the workforce", "Lives in urban area", "Is a woman"],
            "log_odds": [coef["has_phone"], coef["internet"], coef["educ_3"], coef["educ_2"], coef["inc_q5"],
                         coef["in_workforce"], coef["urban"], coef["female"]]})
        import math
        drivers["odds_ratio"] = drivers["log_odds"].apply(math.exp)
        drivers = drivers.sort_values("odds_ratio")
        f2 = px.bar(drivers, x="odds_ratio", y="factor", orientation="h", text=drivers["odds_ratio"].map("×{:.1f}".format),
                    color=drivers["odds_ratio"] > 1, color_discrete_map={True: GREEN, False: ORANGE})
        f2.add_vline(x=1, line_dash="dash", line_color="grey")
        f2.update_layout(showlegend=False, height=360, margin=dict(l=0, r=0, t=10, b=0),
                         xaxis_title="Odds multiplier of having an account (same country, all else equal)", yaxis_title="")
        st.plotly_chart(f2, use_container_width=True)
    with right:
        st.subheader("Biggest pools of reachable unbanked")
        top = cs.nlargest(12, "reachable_unbanked_adults").sort_values("reachable_unbanked_adults")
        f3 = px.bar(top, x="reachable_unbanked_adults", y="economy", orientation="h", color_discrete_sequence=[ORANGE],
                    text=(top["reachable_unbanked_adults"] / 1e6).map("{:.1f}m".format))
        f3.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Adults", yaxis_title="")
        st.plotly_chart(f3, use_container_width=True)

    st.subheader("Actual vs. expected inclusion by country")
    f4 = px.scatter(cs, x="expected_from_demographics", y="account", color="region", hover_name="economy",
                    size="pop_adult", size_max=40, labels={"expected_from_demographics": "Expected from population profile",
                                                           "account": "Actual account ownership"})
    f4.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), showlegend=False))
    f4.update_layout(height=480, xaxis_tickformat=".0%", yaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(f4, use_container_width=True)
    st.caption("Above the line: doing better than demographics predict (e.g. strong mobile-money ecosystems). "
               "Below: structural barriers worth investigating.")

# ---------------------------------------------------------------- Country explorer
with tab2:
    countries = sorted(cs["economy"])
    country = st.selectbox("Choose a country", countries,
                           index=countries.index("Nigeria") if "Nigeria" in countries else 0)
    r = cs.set_index("economy").loc[country]
    a, b, c, d = st.columns(4)
    a.metric("Account ownership", pct(r["account"]),
             delta=f"{r['gap_vs_expected'] * 100:+.0f} pts vs expected")
    b.metric("…of which mobile money", pct(r["account_mob"]))
    c.metric("Unbanked adults", pct(r["unbanked"]))
    d.metric("Reachable unbanked adults", f"{r['reachable_unbanked_adults'] / 1e6:,.1f} m")
    e, f, g, _ = st.columns(4)
    e.metric("Borrowed (any source)", pct(r["borrowed"]))
    f.metric("Saved (any method)", pct(r["saved"]))
    g.metric("Made/received a digital payment", pct(r["anydigpayment"]))

    st.subheader(f"Who is left out in {country}?")
    sub = br[br["economy"] == country]
    cols = st.columns(len(sub["dimension"].unique()))
    for colw, (dim, t) in zip(cols, sub.groupby("dimension", sort=False)):
        t = t.sort_values("order")
        fig = px.bar(t, x="group", y="account", text=t["account"].map(pct), color_discrete_sequence=[BLUE])
        fig.update_layout(title=dim, height=300, yaxis_tickformat=".0%", yaxis_range=[0, 1],
                          xaxis_title="", yaxis_title="", margin=dict(l=0, r=0, t=40, b=0))
        colw.plotly_chart(fig, use_container_width=True)

    peers = cs[cs["region"] == r["region"]].sort_values("account")
    fig = px.bar(peers, x="account", y="economy", orientation="h",
                 color=peers["economy"] == country, color_discrete_map={True: ORANGE, False: "#adb5bd"})
    fig.update_layout(title=f"Regional comparison: {r['region']}", showlegend=False, height=max(300, 18 * len(peers)),
                      xaxis_tickformat=".0%", xaxis_title="Account ownership", yaxis_title="",
                      margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- Green Inclusion check
with tab3:
    st.markdown("Score a business owner on **two axes**: how likely they are to be financially included "
                "(machine-learning model trained on Findex 2025) and how sustainable their business practices are "
                "(transparent checklist). The combination places them in the **Green Inclusion Matrix**.")
    form_l, form_r = st.columns(2)
    with form_l:
        st.subheader("1 · Business owner profile")
        economy = st.selectbox("Country", sorted(cs["economy"]),
                               index=sorted(cs["economy"]).index("Nigeria") if "Nigeria" in set(cs["economy"]) else 0,
                               key="score_country")
        gender = st.radio("Gender", ["Woman", "Man"], horizontal=True)
        age = st.slider("Age", 15, 80, 32)
        educ = st.selectbox("Education", list(EDUCATION), index=1)
        inc = st.selectbox("Household income (within the country)", list(INCOME), index=1)
        urban = st.radio("Location", ["Urban", "Rural"], horizontal=True)
        phone = st.checkbox("Owns a mobile phone", True)
        internet = st.checkbox("Uses the internet", False)
    with form_r:
        st.subheader("2 · Business practices")
        checked = {k: st.checkbox(v, key=k) for k, v in GREEN_PRACTICES.items()}

    profile = {"economy": economy, "female": gender == "Woman", "age": age, "educ": EDUCATION[educ],
               "inc_q": INCOME[inc], "in_workforce": True, "urban": urban == "Urban",
               "has_phone": phone, "internet": internet}
    p, contrib = inclusion_score(profile)
    g = green_score(checked)
    q = quadrant(p, g)
    rec = RECOMMENDATIONS[q]

    st.divider()
    m1, m2, m3 = st.columns([1, 1, 2])
    m1.metric("Financial inclusion likelihood", pct(p))
    m2.metric("Green practice score", pct(g), help="Share of the 8 practices adopted")
    m3.markdown(f"<div style='padding:10px 16px;border-radius:8px;background:{rec['color']};color:white'>"
                f"<b style='font-size:1.2em'>{q}</b><br>{rec['summary']}</div>", unsafe_allow_html=True)

    v1, v2 = st.columns(2)
    with v1:
        fig = go.Figure()
        for (x0, x1, y0, y1, name, colr) in [(0, .5, .5, 1, "Bankable, needs a green nudge", BLUE),
                                              (.5, 1, .5, 1, "Green champion", GREEN),
                                              (0, .5, 0, .5, "Long-term development", GREY),
                                              (.5, 1, 0, .5, "Hidden green opportunity", ORANGE)]:
            fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=colr, opacity=.18, line_width=0)
            fig.add_annotation(x=(x0 + x1) / 2, y=y1 - .04, text=name, showarrow=False, font=dict(size=11, color=colr))
        fig.add_trace(go.Scatter(x=[g], y=[p], mode="markers", marker=dict(size=18, color="black", symbol="star"),
                                 name="This business"))
        fig.update_layout(title="Green Inclusion Matrix", height=380, showlegend=False,
                          xaxis=dict(title="Green practice score", range=[0, 1], tickformat=".0%"),
                          yaxis=dict(title="Inclusion likelihood", range=[0, 1], tickformat=".0%"),
                          margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)
    with v2:
        cdf = pd.DataFrame({"factor": list(contrib), "effect": list(contrib.values())}).sort_values("effect")
        fig = px.bar(cdf, x="effect", y="factor", orientation="h", color=cdf["effect"] > 0,
                     color_discrete_map={True: GREEN, False: ORANGE})
        fig.add_vline(x=0, line_color="grey")
        fig.update_layout(title="Why this inclusion score? (factor contributions)", showlegend=False, height=380,
                          xaxis_title="← lowers likelihood · raises likelihood →", yaxis_title="",
                          margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Recommended fintech products")
    for prod in rec["products"]:
        st.markdown(f"- {prod}")
    missing = [v for k, v in GREEN_PRACTICES.items() if not checked[k]]
    if missing:
        st.markdown("**Next green steps to unlock better terms:** " + "; ".join(missing[:3]).lower() + ".")

# ---------------------------------------------------------------- Method
with tab4:
    st.subheader("Data")
    st.markdown(f"""
* **World Bank Global Findex 2025** individual microdata: {MODEL['n_train']:,} adults, {len(cs)} economies, survey year 2024.
* Country figures use the survey weights, so they represent each country's adult population.
""")
    st.subheader("Model")
    st.markdown("""
* **Target:** owns an account at a financial institution or a mobile-money account.
* **Features:** gender, age, education, within-country income quintile, workforce participation, urban/rural,
  mobile-phone ownership, internet use, and country. No other financial-behaviour questions are used, so there is no target leakage.
* **Deployed model:** logistic regression. It was benchmarked against gradient boosting; we chose the transparent model
  because every prediction can be explained factor by factor, which matters for fair lending decisions.
* **Validation:** 5-fold stratified cross-validation.
""")
    st.dataframe(pd.DataFrame(MODEL["performance"]).T, use_container_width=True)
    st.subheader("Fairness check")
    st.markdown("Accuracy (ROC-AUC) is similar across genders and income groups, so the model is not markedly worse for women or the poorest.")
    st.dataframe(pd.DataFrame(MODEL["fairness"]), use_container_width=True, hide_index=True)
    st.subheader("Expected inclusion & reachable unbanked")
    st.markdown("""
* **Expected** = a demographics-only model (no country information) predicts each adult's chance of having an account;
  the weighted average is what the country 'should' have given its population. **Gap** = actual − expected.
* **Reachable unbanked** = adults without an account whose demographic profile gives ≥ 60% predicted probability:
  people who look like account holders but aren't. Counts use the adult population from Findex.
""")
    st.subheader("Green practice score: limitations")
    st.markdown("""
Findex does not measure environmental behaviour, so the sustainability axis is a **transparent, equal-weighted checklist**
of 8 practices, not a trained model. The checklist is aligned with the World Bank Enterprise Survey Green Economy module
(energy monitoring, energy-efficient equipment, waste and water management), and the next step is to calibrate it on that firm-level data.
""")
