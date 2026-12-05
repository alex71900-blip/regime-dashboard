"""가정 계산: 2026-11-30(월) 시가에 배분 목표대로 샀다면 지금 평가금액은?

목표(11/27 종가 기준 대시보드): SMH $1,572 + SGOV $8,428 (기준 금액 $10,000).
체결 가정: 월요일 시가, 수수료·환전·스프레드 제외. 이후 12/4 종가까지 일별 평가.
SGOV는 분배금(배당)이 있어서 수정종가(auto_adjust) 기준으로 계산한다.
"""
import pandas as pd
import yfinance as yf

BUY = pd.Timestamp("2026-11-30")
PLAN = {"SMH": 1572.0, "SGOV": 8428.0}


def main():
    rows = {}
    for t in PLAN:
        h = yf.Ticker(t).history(start="2026-11-20", auto_adjust=True)
        h.index = h.index.tz_localize(None).normalize()
        rows[t] = h
        print(f"<!-- {t}: {h.index[0]:%Y-%m-%d} ~ {h.index[-1]:%Y-%m-%d}, {len(h)}행 -->")
    days = [d for d in rows["SMH"].index if d >= BUY]
    sh = {t: PLAN[t] / rows[t].at[BUY, "Open"] for t in PLAN}
    print("# 11/30(월) 시가 매수 가정\n")
    print("| 종목 | 매수가(시가) | 수량 | 매수금액 | 최근 종가 | 평가금액 | 손익 |")
    print("|---|---|---|---|---|---|---|")
    last = days[-1]
    tot = 0
    for t in PLAN:
        px = rows[t].at[last, "Close"]
        v = sh[t] * px
        tot += v
        print(f"| {t} | ${rows[t].at[BUY,'Open']:.2f} | {sh[t]:.2f} | ${PLAN[t]:,.0f} | ${px:.2f} ({last:%m/%d}) | ${v:,.0f} | {v-PLAN[t]:+,.0f} ({v/PLAN[t]-1:+.1%}) |")
    print(f"| **합계** | | | $10,000 | | **${tot:,.0f}** | **{tot-10000:+,.0f} ({tot/10000-1:+.2%})** |\n")
    print("## 일별 평가금액\n")
    print("| 날짜 | SMH 종가 | SMH 평가 | SGOV 평가 | 합계 | 누적 손익 |")
    print("|---|---|---|---|---|---|")
    for d in days:
        a = sh["SMH"] * rows["SMH"].at[d, "Close"]
        b = sh["SGOV"] * rows["SGOV"].at[d, "Close"]
        print(f"| {d:%m/%d} | ${rows['SMH'].at[d,'Close']:.2f} | ${a:,.0f} | ${b:,.0f} | ${a+b:,.0f} | {a+b-10000:+,.0f} |")
    print("\n## 비교: 같은 기간 SMH에 만 달러를 전부 넣었다면")
    r = rows["SMH"].at[last, "Close"] / rows["SMH"].at[BUY, "Open"] - 1
    print(f"\nSMH 단독 {r:+.1%} → $10,000 기준 {10000*r:+,.0f}")
    print(f"11/27 종가 → 12/4 종가: SMH {rows['SMH'].at[last,'Close']/rows['SMH'].at[pd.Timestamp('2026-11-27'),'Close']-1:+.1%}")


if __name__ == "__main__":
    main()
