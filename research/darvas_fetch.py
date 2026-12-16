"""다비스 B안(시총 상위 50) 백테스트용 데이터 받기.

후보군: 2004년 이후 한 번이라도 미국 시총 상위 50 근처였던 종목(현재 Yahoo에서 받을 수 있는 것만).
저장: research/data/darvas_weekly.csv.gz (주봉, 수정 OHLC + 비수정 종가 + 거래량),
      research/data/darvas_shares.csv.gz (Yahoo 발행주식수 이력), darvas_meta.csv (현재 주식수).
"""
import io
import numpy as np
import pandas as pd
import yfinance as yf

POOL = """AAPL MSFT NVDA GOOGL AMZN META AVGO TSLA BRK-B LLY JPM V WMT ORCL MA XOM NFLX COST JNJ HD PLTR ABBV
BAC PG UNH CVX KO GE AMD CSCO WFC IBM TMUS MS GS PM CRM AXP LIN ABT MCD MU INTU APP DIS RTX T UBER CAT NOW
ISRG PEP VZ TMO BKNG ADBE QCOM TXN AMGN PFE MRK BMY MDT WBA CVS TGT LOW MO MDLZ KHC BA UPS C USB AIG MET BK
SLB COP OXY HAL DVN EOG F GM GILD BIIB INTC HPQ EBAY CMCSA HON MMM DD DOW UNP LMT DHR ACN NKE SBUX NEE PYPL
AMAT LRCX KLAC ANET SCHW BLK SPGI CB PGR MMC ELV CI HCA VRTX REGN SYK BSX ZTS DE GD NOC EMR SO DUK D EXC AMT
PLD CCI CHTR COF PNC MSI DELL FCX MRVL ADP CL KMB GIS HPE TWX FNMA FMCC LEH WB MER WYE SGP CELG AGN MON EMC
YHOO ABX""".split()
EXTRA = ["SPY", "QQQ", "^IRX"]


def main():
    tick = list(dict.fromkeys(POOL + EXTRA))
    d = yf.download(tick, start="2003-01-01", auto_adjust=False, group_by="ticker",
                    threads=True, progress=False)
    rows, miss = [], []
    for t in tick:
        if t not in d.columns.get_level_values(0):
            miss.append(t); continue
        x = d[t].dropna(subset=["Close"])
        if len(x) < 100:
            miss.append(t); continue
        f = x["Adj Close"] / x["Close"]
        w = pd.DataFrame({
            "open": (x["Open"] * f).resample("W-FRI").first(),
            "high": (x["High"] * f).resample("W-FRI").max(),
            "low": (x["Low"] * f).resample("W-FRI").min(),
            "close": x["Adj Close"].resample("W-FRI").last(),
            "rawclose": x["Close"].resample("W-FRI").last(),
            "volume": x["Volume"].resample("W-FRI").sum(),
        }).dropna(subset=["close"])
        w["ticker"] = t
        rows.append(w)
    wk = pd.concat(rows)
    wk.index.name = "date"
    wk.to_csv("research/data/darvas_weekly.csv.gz", float_format="%.6g")

    sh_rows, meta = [], []
    for t in POOL:
        if t in miss:
            continue
        tk = yf.Ticker(t)
        try:
            s = tk.get_shares_full(start="2003-01-01")
            if s is not None and len(s):
                s.index = pd.to_datetime(s.index).tz_localize(None)
                s = s[~s.index.duplicated(keep="last")]
                sh_rows.append(pd.DataFrame({"date": s.index, "ticker": t, "shares": s.values}))
        except Exception as e:  # noqa
            pass
        try:
            cur = tk.fast_info.get("shares")
        except Exception:
            cur = None
        meta.append({"ticker": t, "shares_now": cur})
    if sh_rows:
        pd.concat(sh_rows).to_csv("research/data/darvas_shares.csv.gz", index=False)
    pd.DataFrame(meta).to_csv("research/data/darvas_meta.csv", index=False)

    print("# 다비스 데이터 받기\n")
    print(f"받은 종목 {wk.ticker.nunique()}개, 못 받은 종목: {' '.join(miss)}\n")
    first = wk.reset_index().groupby("ticker").date.min()
    print("시작일 분포:", first.dt.year.value_counts().sort_index().to_dict(), "\n")
    if sh_rows:
        s = pd.concat(sh_rows)
        print("주식수 이력 시작연도:", s.groupby("ticker").date.min().dt.year.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
