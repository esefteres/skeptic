"""Skeptic web app.  Run locally with:  streamlit run app.py"""
from __future__ import annotations

import os

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Skeptic", page_icon="🔎", layout="wide")

# On Streamlit Cloud, keys live in the app's Secrets; expose them as environment variables
# before anything reads them. Locally there is usually no secrets file, which is fine.
try:
    for k, v in st.secrets.items():
        if isinstance(v, str):
            os.environ.setdefault(k, v)
except Exception:
    pass

from skeptic.attacks import ATTACKS                     # noqa: E402  (must follow the secrets step)
from skeptic.config import TRACE_DB                     # noqa: E402
from skeptic.glossary import GLOSSARY, lookup           # noqa: E402
from skeptic.llm import get_llm                         # noqa: E402
from skeptic.orchestrator import Orchestrator, State    # noqa: E402
from skeptic.tracing import TraceStore                  # noqa: E402

STRATEGY_COLOR, BENCHMARK_COLOR = "#257de0", "#f47230"    # validated categorical slots 1-2
EXAMPLES = [
    "Buy Reliance when the 50-day average crosses above the 200-day",
    "RSI on TCS: buy below 30, sell above 70",
    "Trade HDFC Bank with a 20 and 100 day moving average crossover since 2018",
    "Buy cheap stocks that will go up",
]
STRATEGY_NAMES = {"ma_crossover": "Moving-average crossover",
                  "rsi_reversion": "RSI mean reversion", "buy_and_hold": "Buy and hold"}

# Plain-language versions of each attack, for the interface. (The agents see the
# technical descriptions in attacks.py.)
ATTACK_PLAIN = {
    "delay_one_day": "Acts one day late. If results collapse, the rule was secretly "
                     "using future prices.",
    "double_costs": "Doubles the fees. If results vanish, fees were eating the profit.",
    "time_split": "Tests each half of history on its own. Catches rules that only "
                  "worked in one lucky stretch.",
    "parameter_sensitivity": "Nudges the settings a little. Catches settings picked "
                             "because they happened to fit the past.",
    "other_stocks": "Tries the same rule on other big NSE stocks. Catches rules that only "
                    "worked on one company.",
    "random_entries": "Compares with random timing. Catches rules no better than chance.",
}

# Progress bar: how far along each finished step puts us, and what happens next.
PROGRESS = {
    "parse": (15, "Loading price data…"),
    "fetch": (25, "Running the backtest…"),
    "backtest": (35, "Skeptic agent is choosing its first attacks…"),
    "skeptic": (90, "Writing the verdict…"),
    "verdict": (100, "Done"),
}
STEP_LABELS = {
    "parse": "Understood your idea",
    "fetch": "Loaded price data",
    "backtest": "Tested it on past prices",
    "skeptic_round": "Skeptic finished a round",
    "skeptic": "Skeptic finished",
    "verdict": "Verdict written",
}


def nice(name: str) -> str:
    return STRATEGY_NAMES.get(name) or name.replace("_", " ").capitalize()


def set_example(text: str) -> None:
    st.session_state["request"] = text


# ---------------------------------------------------------------- sidebar

llm = get_llm()
with st.sidebar:
    st.header("🔎 Skeptic")
    st.caption("Tests a trading idea, then tries to prove it wrong.")
    if llm.name == "mock":
        st.warning("Using the built-in rule-based stand-in, not a real AI model.", icon="⚠️")
    else:
        st.success(f"AI model: `{llm.name}`", icon="🤖")
    st.subheader("Try an example")
    for ex in EXAMPLES:
        st.button(ex, key=f"ex-{ex}", on_click=set_example, args=(ex,), width="stretch")
    st.subheader("How it tries to break your idea")
    for name in ATTACKS:
        st.markdown(f"**{nice(name)}**: {ATTACK_PLAIN.get(name, ATTACKS[name].description)}")
    st.subheader("Recent runs")
    try:
        for run in TraceStore(TRACE_DB).recent_runs(8):
            st.caption(f"`{run['status']}` {run['request'][:60]}")
    except Exception:
        st.caption("No runs yet.")


st.title("Is your trading idea real, or just luck?")
tab_test, tab_guide = st.tabs(["🧪 Test an idea", "📘 Beginner's guide"])

# ---------------------------------------------------------------- beginner's guide
# Rendered first, so it is always there even when the results tab stops early.

with tab_guide:
    st.write("New to investing or quant terms? Here is what the words on the results page "
             "mean, in plain language. Hover over any number on the results page to see "
             "its explanation too.")
    for section, terms in GLOSSARY.items():
        st.subheader(section)
        for term, (meaning, why) in terms.items():
            with st.expander(term):
                st.write(meaning)
                st.caption(f"Why it matters: {why}")

# ---------------------------------------------------------------- test an idea

with tab_test:
    st.write("Describe a trading rule in your own words. Skeptic tests it on past prices "
             "of Indian stocks, then a second AI agent tries hard to break the result and "
             "tells you what held up.")

    request = st.text_area("Your trading idea", key="request", height=80,
                           placeholder=EXAMPLES[0])
    run_clicked = st.button("Test it", type="primary", disabled=not request.strip())

    if run_clicked:
        bar = st.progress(0, text="Reading your idea…")
        log = st.status("What's happening", expanded=True)
        progress = {"pct": 0}

        def show_step(state, step_status, duration_ms, detail):
            # Progress bar: move forward and say what happens next.
            if state == "skeptic_round":
                pct = min(85, max(progress["pct"], 35) + 15)
                nxt = ("Skeptic is reviewing the results and deciding what to try next…"
                       if detail.get("attacks") else "Writing the verdict…")
            else:
                pct, nxt = PROGRESS.get(state, (progress["pct"], "Working…"))
            if step_status == "error":
                nxt = "Stopped: see below"
            progress["pct"] = max(progress["pct"], pct)
            bar.progress(progress["pct"], text=nxt)

            # Step log.
            icon = {"ok": "✅", "error": "❌"}.get(step_status, "•")
            line = f"{icon} {STEP_LABELS.get(state, state)} ({duration_ms / 1000:.1f}s)"
            if state == "skeptic_round" and detail.get("attacks"):
                line += f": tried {', '.join(nice(a).lower() for a in detail['attacks'])}"
            elif state == "skeptic_round":
                line += ": decided it had enough evidence"
            log.write(line)

        orch = Orchestrator(llm=llm, store=TraceStore(TRACE_DB, listeners=[show_step]))
        result = orch.run(request)
        st.session_state["result"] = result
        st.session_state["steps"] = orch.store.steps(result.run_id)
        bar.progress(100, text={State.DONE: "Done", State.CLARIFY: "Needs more detail",
                                State.FAILED: "Stopped"}.get(result.status, "Finished"))
        log.update(label="What happened", state="error" if result.status == State.FAILED
                   else "complete", expanded=False)

    r = st.session_state.get("result")
    if r is None:
        st.stop()

    if r.status == State.CLARIFY:
        st.info(f"**I need a bit more detail.** {r.question}", icon="💬")
        st.stop()
    if r.status == State.FAILED:
        st.error(f"**Something went wrong.** {r.error}", icon="❌")
        for w in dict.fromkeys(r.warnings):
            st.caption(f"⚠️ {w}")
        st.stop()

    b, s = r.baseline, r.spec
    params = ", ".join(f"{k} {v:g}" for k, v in s.params.items()) or "no settings"
    st.subheader(f"{s.symbol} · {nice(s.strategy)} ({params})")
    st.caption(f"Tested {b.returns.index[0]:%d %b %Y} to {b.returns.index[-1]:%d %b %Y} · "
               f"fees {s.cost_bps:g} bps per trade · run `{r.run_id}` · "
               "unfamiliar terms are explained in the Beginner's guide tab")

    # Verdict (technical). Status colour always comes with an icon and words.
    col_score, col_verdict = st.columns([1, 3])
    col_score.metric("Robustness score", f"{r.score}/100", help=lookup("Robustness score"))
    with col_verdict:
        if r.label.startswith("survived"):
            st.success(f"**Verdict: {r.label}**", icon="✅")
        elif r.label.startswith("fragile"):
            st.warning(f"**Verdict: {r.label}**", icon="⚠️")
        else:
            st.error(f"**Verdict: {r.label}**", icon="❌")
        st.write(r.verdict.summary)
    if r.verdict.key_findings:
        st.markdown("**Key findings**\n" + "\n".join(f"- {f}" for f in r.verdict.key_findings))

    # Headline numbers vs buy-and-hold over the same days.
    m, k = b.metrics, b.benchmark
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sharpe ratio", f"{m['sharpe']:.2f}",
              f"{m['sharpe'] - k['sharpe']:+.2f} vs buy & hold", help=lookup("Sharpe ratio"))
    c2.metric("Yearly growth (CAGR)", f"{m['cagr']:.1%}",
              f"{m['cagr'] - k['cagr']:+.1%} vs buy & hold", help=lookup("CAGR (yearly growth)"))
    c3.metric("Worst drawdown", f"{m['max_drawdown']:.1%}",
              f"{m['max_drawdown'] - k['max_drawdown']:+.1%} vs buy & hold",
              help=lookup("Max drawdown"))
    c4.metric("Trades", f"{m['trades']}", f"invested {m['exposure']:.0%} of days",
              delta_color="off", help=lookup("Exposure"))

    # Charts: one measure per chart, the same two colours throughout.
    equity = pd.DataFrame({"Strategy": b.equity,
                           "Buy and hold": (1 + b.benchmark_returns).cumprod()})
    drawdown = equity / equity.cummax().clip(lower=1.0) - 1
    left, right = st.columns(2)
    with left:
        st.markdown("**What ₹1 would have grown to**")
        st.line_chart(equity, color=[STRATEGY_COLOR, BENCHMARK_COLOR], y_label="₹", height=300)
    with right:
        st.markdown("**How far below its high point (drawdown)**")
        st.line_chart(drawdown * 100, color=[STRATEGY_COLOR, BENCHMARK_COLOR],
                      y_label="% below high", height=300)

    # The skeptic's investigation, round by round, with its reasons.
    st.subheader("How the skeptic tried to break it")
    for rd in r.rounds:
        tag = " · fixed order (AI planner unavailable)" if rd.get("fallback") else ""
        st.markdown(f"**Round {rd['round']}{tag}.** Why: *{rd['reason']}*")
        if not rd["attacks"]:
            continue
        cols = st.columns(len(rd["attacks"]))
        for col, name in zip(cols, rd["attacks"]):
            a = r.attacks[name]
            mark = {True: "✅ Held up", False: "❌ Broke", None: "⏭️ Skipped"}[a.passed]
            with col.container(border=True):
                st.markdown(f"**{nice(name)}** · {mark}")
                st.caption(ATTACK_PLAIN.get(name, ATTACKS[name].description))
                st.write(a.detail)

    for w in dict.fromkeys(r.warnings):
        st.warning(w, icon="⚠️")

    with st.expander("Agent trace: every step, timed"):
        steps = st.session_state.get("steps", [])
        st.dataframe(pd.DataFrame([{k: v for k, v in x.items() if k != "detail"}
                                   for x in steps]), hide_index=True, width="stretch")
        for x in steps:
            st.markdown(f"`{x['seq']}` **{x['state']}** ({x['status']}, {x['duration_ms']} ms)")
            st.json(x["detail"], expanded=False)
    with st.expander("Strategy spec (what the parser agent produced, after validation)"):
        st.json(s.model_dump())

    st.caption("Not investment advice. A test on past data with simplifying assumptions "
               "(trades at the day's close, fixed fees, no taxes), not a prediction.")
