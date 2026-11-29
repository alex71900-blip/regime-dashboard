"""레버리지 없는 B2 변형을 2008년 금융위기를 포함한 기간으로 재검증한다 (EDV 대신 TLT, GLD 상장 이후).

no_leverage.py와 같은 규칙. 판정은 결과를 보기 전에 고정:
V3(SMH)를 쓰려면 V1보다 연평균이 높고, 최대 낙폭이 -35%보다 작아야 한다.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import yfinance as yf

import build
import no_leverage as nl


def main():
    cols = {}
    for t in ["QQQ", "TLT", "GLD", "SMH", "SPY"]:
        for _ in range(3):  # 일시적 다운로드 실패 대비 재시도
            s = yf.Ticker(t).history(period="max", auto_adjust=True)["Close"]
            if len(s):
                break
        s.index = s.index.tz_localize(None)
        cols[t] = s
        print(f"<!-- {t}: {len(s)}행, 시작 {s.index[0]:%Y-%m-%d} -->")
    px = pd.DataFrame(cols).dropna()
    cash = (build.fred("DTB3") / 100 / 252).reindex(px.index).ffill().fillna(0.0)
    V = {
        "V0 기준(2배 ETF, 상한 2.0)": nl.make(px, cash, "QQQ", ["QQQ", "TLT", "GLD"], 2.0),
        "V1 레버리지 없음": nl.make(px, cash, "QQQ", ["QQQ", "TLT", "GLD"], 1.0),
        "V3' D 바구니 SMH (장기채 TLT)": nl.make(px, cash, "SMH", ["QQQ", "TLT", "GLD"], 1.0),
    }
    ix = V["V1 레버리지 없음"].index
    V["QQQ 보유"] = px["QQQ"].pct_change().reindex(ix).fillna(0.0)
    V["SMH 보유"] = px["SMH"].pct_change().reindex(ix).fillna(0.0)
    V["SPY 보유"] = px["SPY"].pct_change().reindex(ix).fillna(0.0)
    print(f"# 레버리지 없는 B2, 금융위기 포함 ({ix[0]:%Y-%m} ~ {ix[-1]:%Y-%m-%d})\n")
    print("| 전략 | 연평균 | 최대 낙폭 | ~2012 | 2013~ | 2008 낙폭 | 2020 낙폭 | 2022 낙폭 |")
    print("|---|---|---|---|---|---|---|---|")
    res = {}
    for k, x in V.items():
        cg, md = nl.stats(x); a, _ = nl.stats(x.loc[:"2012-12-31"]); b, _ = nl.stats(x.loc["2013-01-01":])
        res[k] = (cg, md)
        print(f"| {k} | {cg:.1%} | {md:.1%} | {a:.1%} | {b:.1%} | {nl.mdd(x,'2007-10','2009-06'):.1%} | {nl.mdd(x,'2020-01','2020-06'):.1%} | {nl.mdd(x,'2022-01','2022-12'):.1%} |")
    v1, v3 = res["V1 레버리지 없음"], res["V3' D 바구니 SMH (장기채 TLT)"]
    ok = v3[0] > v1[0] and v3[1] > -0.35
    print(f"\n판정(V3 연평균 > V1 그리고 V3 최대 낙폭 > -35%): {'V3 채택' if ok else 'V1 채택'}")


if __name__ == "__main__":
    main()
