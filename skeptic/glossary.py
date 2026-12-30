"""Plain-language explanations of the terms Skeptic uses. Shown in the app's
beginner's guide and as tooltips on the numbers."""

# term -> (what it means, why it matters here)
GLOSSARY: dict[str, dict[str, tuple[str, str]]] = {
    "The basics": {
        "Backtest": (
            "Testing a trading rule on past prices, as if you had followed it at the time.",
            "It shows what would have happened, not what will happen. Past results can be "
            "luck, which is what the skeptic checks."),
        "Buy and hold": (
            "Buying once at the start and never selling.",
            "It is the benchmark: a strategy that can't beat simply holding the stock "
            "isn't worth the effort, the risk or the fees."),
        "Benchmark": (
            "The thing a strategy is compared against. Here it is buy-and-hold of the same "
            "stock over the same days.",
            "A strategy that made 10% a year sounds good, until you learn holding made 15%."),
        "Ticker": (
            "A short code for a stock. RELIANCE.NS is Reliance on the NSE; ^NSEI is the "
            "NIFTY 50 index.",
            "You can name companies in plain words; Skeptic converts them to tickers."),
        "Basis point (bps)": (
            "One hundredth of a percent. 10 bps = 0.10%.",
            "Trading costs are charged in bps on every buy and sell, and they add up fast "
            "for strategies that trade often."),
        "Exposure": (
            "The share of days the strategy was invested rather than sitting in cash.",
            "A strategy invested 40% of the time can't be expected to earn as much as "
            "holding 100% of the time, but it may take less risk."),
    },
    "Measuring results": {
        "Return": (
            "How much money was made or lost, as a percentage.",
            "Total return covers the whole test; daily returns are the day-to-day changes."),
        "CAGR (yearly growth)": (
            "Compound annual growth rate: the steady yearly growth that would turn the "
            "starting money into the final amount.",
            "It makes tests of different lengths comparable: 21% over 2 years is about 10% a "
            "year."),
        "Volatility": (
            "How much the value swings around from day to day, scaled to a year.",
            "It is the standard measure of risk: high volatility means a bumpier ride."),
        "Sharpe ratio": (
            "Return earned per unit of risk: yearly return divided by yearly volatility.",
            "It is the main score here. Roughly: below 0.5 is weak, 0.5 to 1 decent, 1 to 2 "
            "very good, and above 2 in a backtest is suspicious."),
        "Excess Sharpe": (
            "The strategy's Sharpe ratio minus buy-and-hold's.",
            "Positive means the strategy did better than simply holding, after adjusting "
            "for risk. This is the claim the skeptic tries to break."),
        "Drawdown": (
            "How far the value has fallen below its highest point so far.",
            "It measures pain: people often abandon strategies in the middle of a deep "
            "drawdown, even ones that recover later."),
        "Max drawdown": (
            "The worst drawdown during the whole test.",
            "A -30% max drawdown means someone who started at the worst moment was down "
            "30% before things improved. Recovering from -30% needs +43%."),
    },
    "The strategies": {
        "Moving average": (
            "The average closing price over the last N days, recalculated every day.",
            "It smooths out daily noise so the trend is easier to see."),
        "Moving-average crossover": (
            "Be invested while a short average (say 50 days) is above a long one (say 200 "
            "days); move to cash when it falls below.",
            "A trend-following rule: it tries to ride long rises and avoid long falls."),
        "Golden cross": (
            "The popular name for the 50-day average crossing above the 200-day.",
            "One of the most widely quoted trading signals, which makes it a good test case."),
        "RSI (Relative Strength Index)": (
            "A number from 0 to 100 measuring how strongly the price has risen or fallen "
            "recently (usually over 14 days).",
            "Below 30 is called 'oversold' (fell a lot), above 70 'overbought' (rose a lot)."),
        "Mean reversion": (
            "The idea that prices that moved too far tend to come back toward normal.",
            "The RSI strategy buys after big falls, betting on a bounce."),
        "Trend following": (
            "The idea that prices that are rising tend to keep rising for a while.",
            "The moving-average crossover is a trend-following rule."),
    },
    "How the skeptic attacks": {
        "Lookahead bias": (
            "Accidentally using information that wasn't available yet at the time, such as "
            "tomorrow's price.",
            "It makes backtests look amazing and is a common bug. The 'delay one day' attack "
            "catches it: an honest strategy barely changes when it acts a day late."),
        "Overfitting": (
            "Tuning a strategy's settings until they fit the past perfectly, including its "
            "random noise.",
            "Overfit settings stop working on new data. The 'parameter sensitivity' attack "
            "checks whether nearby settings work too."),
        "Out-of-sample test": (
            "Checking a result on data it wasn't developed on.",
            "The 'time split' attack checks each half of history separately, and 'other "
            "stocks' checks different companies."),
        "p-value (random timing)": (
            "The share of random timings that did at least as well as the strategy.",
            "A low value (10% or less) suggests the timing really matters; a high value "
            "suggests random entries would have done about as well."),
        "Robustness score": (
            "The share of the skeptic's attacks the result survived, from 0 to 100.",
            "It is calculated by code, never by the AI. A high score means the result held "
            "up under pressure, not that it will work in the future."),
        "Agent": (
            "An AI component that makes decisions and uses tools. Skeptic has three: one "
            "reads your idea, one chooses attacks, one writes the verdict.",
            "The agents decide what to do; ordinary code does all the maths."),
    },
}


def lookup(term: str) -> str:
    """'What it means' text for a term, for tooltips."""
    for section in GLOSSARY.values():
        if term in section:
            meaning, why = section[term]
            return f"{meaning} {why}"
    return ""
