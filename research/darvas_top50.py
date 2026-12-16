"""다비스 B안: 미국 시총 상위 50 종목만 주봉 다비스 박스로 매매하는 백테스트.

규칙(주봉):
- 유니버스: 매월 말 시총(비수정 종가 x 발행주식수) 상위 50. 다음 달 동안 신규 매수 후보.
- 박스: 52주 신고가에서 박스 상단 후보 시작, 3주 동안 고가 경신 없으면 상단 확정.
  상단 확정 뒤 최저가를 하단 후보로, 3주 동안 저가 이탈 없으면 하단 확정(박스 완성).
  하단 확정 전 상단을 넘으면 상단을 다시 잡고, 완성 뒤 하단 아래로 마감하면 박스 무효.
- 매수: 완성된 박스 상단 위로 주봉 종가 마감 + 그 주 거래량 > 직전 10주 평균 x VOL_K. 종가 매수.
- 손절: 박스 하단. 주중 저가가 닿으면 min(시가, 손절가)에 청산. 새 박스가 완성되면 손절을 그 하단으로 올림.
- 비중: 슬롯 N개 균등(매수 시점 자산의 1/N). 남는 돈은 3개월 국채 금리.
- 비용: 편도 0.1%.
필터 변형: 시장(SPY 종가 > 40주 평균일 때만 신규 매수), RS(26주 수익률 > SPY), 약세 청산(시장 약세 주 종가에 전량 매도).
"""
import sys
import numpy as np
import pandas as pd

D = "research/data/"
COST = 0.001
START = "2005-01-01"
# Yahoo에서 같은 티커가 다른 회사로 재사용된 것(와코비아→웨이보 등): 제외
BAD = ["WB", "SGP", "EMC", "ABX"]
# 여러 종류 주식 회사 배수 (Alphabet, Berkshire는 필요 없음)
MULTI_CLASS = {}  # Yahoo 이력이 이미 전체 주식수 기준(확인함)


def load():
    w = pd.read_csv(D + "darvas_weekly.csv.gz", parse_dates=["date"])
    w = w[~w.ticker.isin(BAD)]
    P = {c: w.pivot(index="date", columns="ticker", values=c).sort_index()
         for c in ["open", "high", "low", "close", "rawclose", "volume"]}
    try:
        s = pd.read_csv(D + "darvas_shares.csv.gz", parse_dates=["date"])
    except FileNotFoundError:
        s = pd.DataFrame(columns=["date", "ticker", "shares"])
    meta = pd.read_csv(D + "darvas_meta.csv").set_index("ticker")["shares_now"]
    idx = P["close"].index
    sh = pd.DataFrame(index=idx, columns=P["close"].columns, dtype=float)
    for t in sh.columns:
        x = s[s.ticker == t].set_index("date")["shares"].sort_index()
        x = x[(x > 0)]
        if len(x) > 3:
            sh[t] = split_adjust(x).resample("W-FRI").last().reindex(idx).ffill().bfill()
        elif t in meta and pd.notna(meta[t]):
            sh[t] = float(meta[t])
    # 여러 종류 주식: Yahoo 주식수가 한 종류만 세므로 전체 시총에 맞게 배수(대략값)
    for t, k in MULTI_CLASS.items():
        if t in sh:
            sh[t] *= k
    cap = P["rawclose"] * sh
    return P, cap, sh


def split_adjust(x):
    """Yahoo 주식수 이력은 액면분할 전 값이 그대로라 분할 뒤 기준으로 맞춘다. 튀는 값은 이동 중앙값으로 걸러낸다."""
    x = x.sort_index()
    x = x.rolling(5, center=True, min_periods=1).median()
    v = x.values.copy()
    for i in range(len(v) - 2, -1, -1):
        r = v[i + 1] / v[i]
        if r > 1.45 or r < 0.69:
            v[: i + 1] *= r
    return pd.Series(v, index=x.index)


def universe(cap, n=50):
    """매월 마지막 주 시총 상위 n을 다음 달 신규 매수 후보로 쓴다."""
    U = pd.DataFrame(False, index=cap.index, columns=cap.columns)
    ends = cap.index.to_series().groupby(cap.index.to_period("M")).max().values
    for a, b in zip(ends[:-1], ends[1:]):
        top = cap.loc[a].dropna().nlargest(n).index
        U.loc[(U.index > a) & (U.index <= b), top] = True
    return U


def boxes(h, l, c, v, vol_k):
    """한 종목의 박스 상태기계. 반환: 돌파 신호, 돌파 박스 하단, 최근 완성 박스 하단."""
    n = len(c)
    sig = np.zeros(n, bool); sig_bot = np.full(n, np.nan); last_bot = np.full(n, np.nan)
    hh52 = pd.Series(h).shift(1).rolling(51, min_periods=40).max().values
    va = pd.Series(v).shift(1).rolling(10, min_periods=8).mean().values
    st = 0; top = bot = np.nan; cnt = 0; cur_lb = np.nan
    box_top = box_bot = np.nan  # 완성 박스
    for i in range(n):
        if np.isnan(c[i]):
            continue
        # 완성된 박스 돌파/무효 검사
        if not np.isnan(box_top):
            if c[i] > box_top:
                if not np.isnan(va[i]) and v[i] > vol_k * va[i]:
                    sig[i] = True; sig_bot[i] = box_bot
                box_top = box_bot = np.nan
            elif c[i] < box_bot:
                box_top = box_bot = np.nan
        if st == 0:
            if not np.isnan(hh52[i]) and h[i] >= hh52[i]:
                st, top, cnt = 1, h[i], 0
        elif st == 1:  # 상단 만들기
            if h[i] > top:
                top, cnt = h[i], 0
            else:
                cnt += 1
                if cnt >= 3:
                    st, bot, cnt = 2, l[i], 0
                    # 상단 확정 이후 구간 최저
        elif st == 2:  # 하단 만들기
            if h[i] > top:
                st, top, cnt = 1, h[i], 0
            elif l[i] < bot:
                bot, cnt = l[i], 0
            else:
                cnt += 1
                if cnt >= 3:
                    box_top, box_bot = top, bot
                    cur_lb = bot
                    st = 0
        last_bot[i] = cur_lb
    return sig, sig_bot, last_bot


def precompute(P, vol_k):
    cols = P["close"].columns
    S, SB, LB = {}, {}, {}
    for t in cols:
        s, sb, lb = boxes(P["high"][t].values, P["low"][t].values, P["close"][t].values,
                          P["volume"][t].values.astype(float), vol_k)
        S[t], SB[t], LB[t] = s, sb, lb
    idx = P["close"].index
    return (pd.DataFrame(S, index=idx), pd.DataFrame(SB, index=idx), pd.DataFrame(LB, index=idx))


def simulate(P, U, sig, sigb, lastb, spy, cash_r, slots=10, mkt=True, rs=True, bear_exit=False,
             start=START, idle="cash"):
    idx = P["close"].index
    O, H, L, C = (P[k] for k in ["open", "high", "low", "close"])
    ma40 = spy.rolling(40).mean()
    up = spy > ma40
    spy_r = spy.pct_change().fillna(0)
    r26 = C / C.shift(26) - 1
    s26 = spy / spy.shift(26) - 1
    eq = 1.0; cash = 1.0; pos = {}  # t -> [shares, stop, entry_px, entry_eq]
    curve, expo, trades = [], [], []
    dates = idx[idx >= start]
    for d in dates:
        i = idx.get_loc(d)
        if idle == "spy" and i > 0 and up.iloc[i - 1]:
            cash *= 1 + spy_r.iloc[i]  # 빈 돈을 SPY에(직전 주 시장 강세일 때만)
        else:
            cash *= 1 + cash_r.iloc[i]
        # 손절
        for t in list(pos):
            q, stop, ep, _ = pos[t]
            if np.isnan(C.at[d, t]):
                continue
            if L.at[d, t] <= stop:
                px = min(O.at[d, t], stop) if not np.isnan(O.at[d, t]) else stop
                cash += q * px * (1 - COST); trades.append(px / ep - 1); del pos[t]
        # 약세 청산
        if bear_exit and not up.iloc[i]:
            for t in list(pos):
                px = C.at[d, t]
                if np.isnan(px):
                    continue
                cash += pos[t][0] * px * (1 - COST); trades.append(px / pos[t][2] - 1); del pos[t]
        # 손절 올리기
        for t in pos:
            lb = lastb.at[d, t]
            if not np.isnan(lb) and lb > pos[t][1] and lb < C.at[d, t]:
                pos[t][1] = lb
        val = cash + sum(q * (C.at[d, t] if not np.isnan(C.at[d, t]) else pos[t][2]) for t, (q, *_r) in pos.items())
        # 신규 매수
        ok = (not mkt) or bool(up.iloc[i])
        if ok and len(pos) < slots:
            cand = [t for t in sig.columns[sig.loc[d].values] if U.at[d, t] and t not in pos]
            if rs:
                cand = [t for t in cand if r26.at[d, t] > s26.iloc[i]]
            cand.sort(key=lambda t: -(r26.at[d, t] if not np.isnan(r26.at[d, t]) else -9))
            for t in cand[: slots - len(pos)]:
                px = C.at[d, t]; stop = sigb.at[d, t]
                amt = min(val / slots, cash)
                if amt <= 0 or np.isnan(stop) or stop >= px:
                    continue
                cash -= amt; pos[t] = [amt * (1 - COST) / px, stop, px, val]
        val = cash + sum(q * (C.at[d, t] if not np.isnan(C.at[d, t]) else pos[t][2]) for t, (q, *_r) in pos.items())
        curve.append(val); expo.append(1 - cash / val)
    return pd.Series(curve, index=dates), pd.Series(expo, index=dates), np.array(trades)


def stats(s, cash_r=None):
    r = s.pct_change().dropna()
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(52)
    dd = (s / s.cummax() - 1).min()
    ex = r - (cash_r.reindex(r.index).fillna(0) if cash_r is not None else 0)
    sh = ex.mean() / r.std() * np.sqrt(52)
    return cagr, vol, dd, sh


def ew_top50(P, U, start=START):
    C = P["close"]; R = C.pct_change()
    w = U.shift(1).fillna(False).astype(float)
    w = w.div(w.sum(axis=1), axis=0)
    r = (w * R.fillna(0)).sum(axis=1)
    r = r[r.index >= start]
    return (1 + r).cumprod()


def main():
    P, cap, sh = load()
    U = universe(cap)
    spy = P["close"]["SPY"]; qqq = P["close"]["QQQ"]
    irx = P["close"].get("^IRX")
    cash_r = (irx.ffill().fillna(0) / 100 / 52) if irx is not None else pd.Series(0.0, index=spy.index)
    for k in ["SPY", "QQQ", "^IRX"]:
        U[k] = False
    print("# 다비스 B안: 미국 시총 상위 50 주봉 백테스트\n")
    print(f"기간 {START[:4]}-01 ~ {P['close'].index[-1]:%Y-%m-%d}, 후보군 {U.any().sum()}종목이 한 번 이상 상위 50에 들어감\n")

    tbl = []
    def row(name, s, ex=None, tr=None):
        c, v, d, shp = stats(s, cash_r)
        x = f"{ex.mean():.0%}" if ex is not None else "100%"
        if tr is not None and len(tr):
            w = tr[tr > 0]; lo = tr[tr <= 0]
            t = f"{len(tr)} | {len(w)/len(tr):.0%} | {w.mean():+.1%} / {lo.mean():+.1%} | {tr.mean():+.2%}"
        else:
            t = "- | - | - | -"
        tbl.append(f"| {name} | {c:.1%} | {v:.1%} | {d:.1%} | {shp:.2f} | {x} | {t} |")

    base = {}
    for vk in [1.0, 1.5]:
        sig, sigb, lastb = precompute(P, vk)
        base[vk] = (sig, sigb, lastb)
    variants = [
        ("필터 없음", dict(mkt=False, rs=False)),
        ("시장 필터", dict(mkt=True, rs=False)),
        ("시장+RS", dict(mkt=True, rs=True)),
        ("시장+RS+약세 청산", dict(mkt=True, rs=True, bear_exit=True)),
    ]
    curves = {}
    for vk in [1.5, 1.0]:
        sig, sigb, lastb = base[vk]
        for name, kw in variants:
            s, e, tr = simulate(P, U, sig, sigb, lastb, spy, cash_r, slots=10, **kw)
            curves[(vk, name)] = (s, e, tr)
            row(f"{name}, 거래량 {vk}배, 10슬롯", s, e, tr)
    sig, sigb, lastb = base[1.5]
    for sl in [5, 20]:
        s, e, tr = simulate(P, U, sig, sigb, lastb, spy, cash_r, slots=sl, mkt=True, rs=True)
        row(f"시장+RS, 거래량 1.5배, {sl}슬롯", s, e, tr)
    sig1 = base[1.0]
    core = {}
    for vk, (sg, sb, lb) in [(1.0, sig1), (1.5, base[1.5])]:
        s, e, tr = simulate(P, U, sg, sb, lb, spy, cash_r, slots=10, mkt=True, rs=True, idle="spy")
        core[vk] = s
        row(f"시장+RS, 거래량 {vk}배, 빈 돈은 SPY(약세 땐 국채)", s, e, tr)
    st = curves[(1.5, "시장 필터")][0].index[0]
    up = (spy > spy.rolling(40).mean()).shift(1).fillna(False)
    tim = (1 + np.where(up, spy.pct_change().fillna(0), cash_r)).cumprod()
    tim = pd.Series(tim, index=spy.index)
    tim = tim[tim.index >= st] / tim[tim.index >= st].iloc[0]
    row("벤치: SPY 40주선 타이밍만(다비스 없이)", tim)
    ew = ew_top50(P, U)
    row("벤치: 상위 50 동일가중 보유", ew)
    row("벤치: SPY", spy[spy.index >= st] / spy[spy.index >= st].iloc[0])
    row("벤치: QQQ", qqq[qqq.index >= st] / qqq[qqq.index >= st].iloc[0])
    print("| 전략 | 연수익 | 변동성 | 최대낙폭 | 샤프 | 평균 투자비중 | 거래 수 | 승률 | 평균 이익/손실 | 거래당 평균 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(tbl))

    # 기간별
    print("\n## 기간별 연수익 (최대낙폭)\n")
    keys = [("다비스 시장+RS 1.0배", curves[(1.0, "시장+RS")][0]),
            ("다비스 시장+RS 1.5배", curves[(1.5, "시장+RS")][0]),
            ("다비스 시장+RS+약세청산 1.5배", curves[(1.5, "시장+RS+약세 청산")][0]),
            ("다비스 1.0배+빈 돈 SPY", core[1.0]), ("SPY 40주선 타이밍", tim),
            ("상위50 동일가중", ew), ("SPY", spy), ("QQQ", qqq)]
    pers = [("2005-01-01", "2009-12-31"), ("2010-01-01", "2014-12-31"), ("2015-01-01", "2019-12-31"),
            ("2020-01-01", "2026-12-31")]
    print("| 전략 | " + " | ".join(f"{a[:4]}~{b[:4]}" for a, b in pers) + " |")
    print("|---|" + "---|" * len(pers))
    for nm, s in keys:
        cells = []
        for a, b in pers:
            x = s[(s.index >= a) & (s.index <= b)]
            c, v, d, _ = stats(x)
            cells.append(f"{c:.1%} ({d:.0%})")
        print(f"| {nm} | " + " | ".join(cells) + " |")

    print("\n## 연도별 수익\n")
    yr = pd.DataFrame({nm: s.resample("YE").last().pct_change() for nm, s in keys})
    first = {nm: s[s.index >= START].resample("YE").last().iloc[0] / s[s.index >= START].iloc[0] - 1 for nm, s in keys}
    yr.iloc[0] = pd.Series(first)
    yr = yr[yr.index >= START]
    print("| 연도 | " + " | ".join(yr.columns) + " |")
    print("|---|" + "---|" * len(yr.columns))
    for d, r in yr.iterrows():
        print(f"| {d.year} | " + " | ".join(f"{v:+.0%}" for v in r) + " |")

    print("\n## 유니버스 점검\n")
    for y in [2005, 2008, 2012, 2016, 2020, 2024, 2026]:
        d = U.index[U.index.year == y][-1]
        names = sorted(U.columns[U.loc[d].values])
        print(f"- {y}: {len(names)}종목. {' '.join(names)}")
    print("\n한계: 리먼·메릴린치·와코비아·와이어스·셀진 등 상장폐지·피인수 대형주는 Yahoo에 없어 빠짐(생존편향 일부 남음). "
          "주식수 이력은 2015년부터라 그 전은 2015년 주식수로 시총을 추정(자사주 매입이 많은 종목은 과거 시총이 작게 잡힘).")


if __name__ == "__main__":
    main()
