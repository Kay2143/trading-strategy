"""
주식천재 신호 검증 (연구용, 매매 조언 아님).

봇이 쓰는 신호(돌파 / 반등 / 추세템플릿 / 일일 리서치 엄격 후보)가 과거에
실제로 통했는지를 거래 비용을 빼고, 코스피와 비교해서 측정한다.

- 진입: 신호가 뜬 날(t) 다음 거래일 시가
- 청산: t+h 거래일 종가 (h = 5, 10, 20)
- 비용: 매수 수수료+슬리피지, 매도 수수료+거래세+슬리피지 (아래 상수)
- 비교: 같은 기간 코스피 수익률, 그리고 같은 유니버스의 '아무 날이나 산 경우'(기준선)
- 같은 날 여러 종목이 함께 뜨면 서로 독립이 아니므로, t-값은 신호 날짜별 평균으로 계산

이 스크립트는 텔레그램을 보내지 않고, 저장소의 다른 파일도 바꾸지 않는다.
결과는 --out 폴더(기본 validation_output/)에 마크다운과 CSV로 남긴다.

사용 예:
    python validate_signals.py --top-n 300 --start 2012-01-01
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from swing_indicators import compute_indicators
from trend_template import compute_trend_template_fields

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

HORIZONS = [5, 10, 20]
MAIN_H = 10
BUY_COST = 0.00015 + 0.0010            # 수수료 0.015% + 슬리피지 0.10%
SELL_COST = 0.00015 + 0.0020 + 0.0010  # 수수료 0.015% + 거래세 0.20% + 슬리피지 0.10%
GLITCH_MOVE = 0.32                      # 하루 ±32% 넘는 움직임은 액면분할 등 데이터 오류로 보고 제외
ERAS = [(2013, 2016), (2017, 2019), (2020, 2022), (2023, 2026)]
MAX_ALERTS = 8          # swing_screener.py 기본값
STRICT_TOP = 3          # research_agent.py MAX_CANDIDATES
STRICT_RS = 80.0
STRICT_TURNOVER = 1_000_000_000
NEW_SIGNAL_GAP = 10     # 최근 10거래일 안에 같은 신호가 없었을 때만 '새 신호'


# ---------------------------------------------------------------- 신호 계산

def stock_frame(code: str, df: pd.DataFrame) -> pd.DataFrame:
    """종목 하나의 일봉에서 신호 판정에 필요한 열만 남긴 표."""
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    ind = compute_indicators(df)
    tt = compute_trend_template_fields(df)
    out = pd.DataFrame(index=df.index)
    out["code"] = code
    for col in ["Open", "Close", "Volume"]:
        out[col] = df[col]
    for col in ["RSI", "BB_percent", "Volume_ratio", "MACD_hist", "Pct_from_52w_high"]:
        out[col] = ind[col]
    for col in ["MA50", "MA150", "MA200", "MA200_1m_ago", "High_52w", "Low_52w", "Return_252d"]:
        out["tt_" + col] = tt[col]
    out["turnover20"] = (df["Close"] * df["Volume"]).rolling(20).mean()
    out["ret_126"] = df["Close"].pct_change(126) * 100

    out["breakout"] = (
        (out["Pct_from_52w_high"] > -3) & (out["BB_percent"] > 1.0)
        & (out["Volume_ratio"] > 2.0) & (out["MACD_hist"] > 0)
    ).fillna(False)
    # classify_signal()은 돌파를 먼저 보므로 반등은 돌파가 아닐 때만
    out["bounce"] = (
        (out["RSI"] < 32) & (out["BB_percent"] < 0.15) & (out["Volume_ratio"] > 0.8)
    ).fillna(False) & ~out["breakout"]

    c = out["Close"]
    t = {k: out["tt_" + k] for k in ["MA50", "MA150", "MA200", "MA200_1m_ago", "High_52w", "Low_52w"]}
    tt7 = (
        (c > t["MA150"]) & (c > t["MA200"])
        & (t["MA150"] > t["MA200"])
        & (t["MA200"] > t["MA200_1m_ago"])
        & (t["MA50"] > t["MA150"]) & (t["MA150"] > t["MA200"])
        & (c > t["MA50"])
        & (c >= t["Low_52w"] * 1.25)
        & (c >= t["High_52w"] * 0.75)
    )
    out["tt7"] = tt7.fillna(False) & t["MA200"].notna()

    # 진입/청산 가격 (다음날 시가 진입, t+h 종가 청산)
    nxt_open = df["Open"].shift(-1)
    daily_move = df["Close"].pct_change().abs()
    halted = (df["Volume"] <= 0) | (df["Open"] <= 0)
    out["entry_date"] = pd.Series(df.index, index=df.index).shift(-1)
    for h in HORIZONS:
        exit_close = df["Close"].shift(-h)
        # 진입일 ~ 청산일 사이 이상치/거래정지 여부
        bad = (
            daily_move.rolling(h).max().shift(-h).gt(GLITCH_MOVE)
            | halted.shift(-1).fillna(True).astype(bool)
            | halted.astype(int).rolling(h).max().shift(-h).fillna(1).astype(bool)
        )
        gross = exit_close / nxt_open - 1
        net = exit_close * (1 - SELL_COST) / (nxt_open * (1 + BUY_COST)) - 1
        ok = nxt_open.gt(0) & exit_close.gt(0) & ~bad
        out[f"gross_{h}"] = gross.where(ok) * 100
        out[f"net_{h}"] = net.where(ok) * 100
    return out


def add_cross_sectional(panel: pd.DataFrame) -> pd.DataFrame:
    """날짜별 상대강도(RS) 백분위와, 봇이 실제로 보내던 '상위 N개' 선택을 붙인다."""
    panel = panel.copy()
    panel["rs_pct"] = panel.groupby(level=0)["tt_Return_252d"].rank(pct=True) * 100
    panel["trend8"] = panel["tt7"] & panel["rs_pct"].ge(70)
    panel["strict_pool"] = (
        panel["trend8"] & panel["rs_pct"].ge(STRICT_RS) & panel["turnover20"].ge(STRICT_TURNOVER)
    )

    def top_n(mask_col, score, n, ascending):
        r = panel[score].where(panel[mask_col]).groupby(level=0).rank(method="first", ascending=ascending)
        return r.le(n)

    panel["breakout_sent"] = top_n("breakout", "Volume_ratio", MAX_ALERTS, ascending=False)
    panel["bounce_sent"] = top_n("bounce", "RSI", MAX_ALERTS, ascending=True)
    panel["trend8_sent"] = top_n("trend8", "rs_pct", MAX_ALERTS, ascending=False)
    # research_agent: RS 내림차순, 동률이면 6개월 수익률
    panel["_strict_score"] = panel["rs_pct"] * 1e4 + panel["ret_126"].fillna(-1e3).clip(-999, 999)
    panel["strict_sent"] = top_n("strict_pool", "_strict_score", STRICT_TOP, ascending=False)

    # 같은 종목에서 최근 10거래일 안에 신호가 없다가 새로 뜬 경우
    def first_signal(col):
        s = panel[col].astype(int)
        prev = s.groupby(panel["code"]).transform(
            lambda x: x.shift(1).rolling(NEW_SIGNAL_GAP, min_periods=1).max()
        ).fillna(0)
        return panel[col] & prev.eq(0)

    panel["trend8_new"] = first_signal("trend8")
    panel["strict_new"] = first_signal("strict_sent")
    return panel


SIGNALS = [
    ("breakout_sent", "돌파 (봇 발송 기준, 하루 최대 8개)"),
    ("bounce_sent", "반등 (봇 발송 기준, 하루 최대 8개)"),
    ("trend8_sent", "추세템플릿 8/8 (봇 발송 기준, 하루 최대 8개)"),
    ("strict_sent", "일일 리서치 엄격 후보 (RS 80+, 거래대금 10억+, 하루 3개)"),
    ("breakout", "돌파 (조건 충족 전부)"),
    ("bounce", "반등 (조건 충족 전부)"),
    ("trend8", "추세템플릿 8/8 (조건 충족 전부)"),
    ("trend8_new", "추세템플릿 8/8 새로 진입한 날만"),
    ("strict_new", "일일 리서치 엄격 후보 새로 진입한 날만"),
]


# ---------------------------------------------------------------- 통계

def summarize(events: pd.DataFrame, h: int, baseline_mean: float | None = None) -> dict:
    net = events[f"net_{h}"]
    ex = events[f"excess_{h}"]
    vu = events[f"vsuni_{h}"] if f"vsuni_{h}" in events else pd.Series(np.nan, index=events.index)
    valid = net.notna() & ex.notna()
    net, ex, vu = net[valid], ex[valid], vu[valid]
    dates = events.loc[valid, "date"]
    n = len(net)
    if n == 0:
        return {"표본": 0}
    test = vu if vu.notna().any() else ex
    nd = dates.nunique()
    # 보유 기간이 겹치는 신호끼리는 독립이 아니므로, 달(月) 단위로 묶어 평균낸 뒤 t값 계산
    tv = test.dropna()
    months = pd.DatetimeIndex(dates[test.notna()].values).to_period("M")
    by_month = tv.groupby(months).mean()
    nm = len(by_month)
    t = by_month.mean() / (by_month.std(ddof=1) / np.sqrt(nm)) if nm > 2 and by_month.std() > 0 else np.nan
    row = {
        "표본": n,
        "신호일수": nd,
        "승률(비용후>0)": (net > 0).mean() * 100,
        "평균(비용후)": net.mean(),
        "중앙값(비용후)": net.median(),
        "코스피 대비 평균": ex.mean(),
        "코스피 이긴 비율": (ex > 0).mean() * 100,
        "같은날 유니버스 대비": vu.mean(),
        "t값(월별묶음)": t,
    }
    if baseline_mean is not None:
        row["기준선 대비"] = net.mean() - baseline_mean
    return row


def fmt_table(rows: list[dict], first_col: str) -> str:
    if not rows:
        return "(표본 없음)\n"
    cols = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else f"{v:+.2f}" if c not in ("승률(비용후>0)", "코스피 이긴 비율", "t값(월별묶음)") else f"{v:.1f}" if c != "t값(월별묶음)" else f"{v:+.2f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def attach_benchmark(events: pd.DataFrame, bench: pd.DataFrame) -> pd.DataFrame:
    """같은 진입일 시가(없으면 전일 종가) ~ 같은 청산일 종가의 코스피 수익률."""
    bench = bench[~bench.index.duplicated(keep="last")].sort_index()
    prev_close = bench["Close"].shift(1)
    if "Open" in bench:
        # 시가가 없거나 전일 종가와 10% 넘게 다르면(데이터 이상) 전일 종가로 대신함
        b_open = bench["Open"].where((bench["Open"] / prev_close - 1).abs() < 0.10)
    else:
        b_open = pd.Series(np.nan, index=bench.index)
    b_entry = b_open.fillna(prev_close).shift(-1)
    events = events.copy()
    for h in HORIZONS:
        b_ret = (bench["Close"].shift(-h) / b_entry - 1) * 100
        events[f"kospi_{h}"] = events["date"].map(b_ret)
        events[f"excess_{h}"] = events[f"net_{h}"] - events[f"kospi_{h}"]
    ma200 = bench["Close"].rolling(200).mean()
    events["kospi_up"] = events["date"].map(bench["Close"] > ma200)
    return events


def add_vs_universe(events: pd.DataFrame, day_base: dict) -> pd.DataFrame:
    """같은 날 유니버스 전체를 샀을 때의 평균 대비 초과수익 (시장 흐름과 생존 편향을 함께 걷어냄)."""
    events = events.copy()
    for h in HORIZONS:
        events[f"vsuni_{h}"] = events[f"net_{h}"] - events["date"].map(day_base[h])
    return events


# ---------------------------------------------------------------- 실제 발송 기록

def evaluate_live(picks: pd.DataFrame, frames: dict, bench: pd.DataFrame, date_col: str,
                  cat_col: str | None, signal_is_prev_day: bool = False) -> tuple[pd.DataFrame, dict]:
    """signal_is_prev_day: 옛 스윙 스크리너는 장중(한국시간 오전~오후)에 돌면서 미완성 당일 봉을 빼고
    전 거래일 종가로 판단했음. 그래서 기록 날짜의 '전 거래일'이 신호일이고, 다음 날(=기록 날짜) 시가에 진입."""
    rows = []
    price_match = []
    for _, r in picks.iterrows():
        code = str(r["code"]).zfill(6)
        f = frames.get(code)
        d = pd.Timestamp(r[date_col]).normalize()
        if f is None:
            continue
        if signal_is_prev_day:
            before = f.index[f.index < d]
            if len(before) == 0:
                continue
            d = before[-1]
        if d not in f.index:
            continue
        rec = {"date": d, "code": code, "cat": r[cat_col] if cat_col else "엄격 후보"}
        for h in HORIZONS:
            rec[f"net_{h}"] = f.loc[d, f"net_{h}"]
            rec[f"gross_{h}"] = f.loc[d, f"gross_{h}"]
        logged = r.get("price", r.get("entry_price"))
        if pd.notna(logged) and f.loc[d, "Close"] > 0:
            price_match.append(abs(float(logged) / f.loc[d, "Close"] - 1) < 0.005)
        rows.append(rec)
    ev = attach_benchmark(pd.DataFrame(rows), bench) if rows else pd.DataFrame()
    info = {"기록 건수": len(picks), "가격 데이터로 맞춘 건수": len(rows),
            "기록 가격이 그날 종가와 일치한 비율": (np.mean(price_match) * 100) if price_match else np.nan}
    return ev, info


def fmt_info(info: dict) -> str:
    return "\n".join(f"- {k}: {v:.1f}" if isinstance(v, (float, np.floating)) else f"- {k}: {v}"
                     for k, v in info.items()) + "\n"


# ---------------------------------------------------------------- 메인

def build_report(panel: pd.DataFrame, bench: pd.DataFrame, live_fn, meta: dict) -> tuple[str, pd.DataFrame]:
    events_all = panel.reset_index()
    events_all = events_all[events_all["date"].dt.year >= ERAS[0][0]]
    valid_base = events_all["RSI"].notna() & events_all["tt_MA200"].notna()
    events_all = attach_benchmark(events_all, bench)
    base = events_all[valid_base]
    day_base = {h: base.groupby("date")[f"net_{h}"].mean() for h in HORIZONS}
    events_all = add_vs_universe(events_all, day_base)
    base = events_all[valid_base]

    md = []
    md.append("# 주식천재 신호 검증 결과\n")
    md.append("과거 데이터로 계산한 연구 결과예요. 과거 승률이 앞으로의 수익을 보장하지 않고, 매매 권유가 아니에요.\n")
    md.append("## 조건\n")
    for k, v in meta.items():
        md.append(f"- {k}: {v}")
    md.append(f"- 진입: 신호 다음 거래일 시가, 청산: 신호일 기준 h거래일 뒤 종가")
    md.append(f"- 비용: 매수 {BUY_COST*100:.3f}%, 매도 {SELL_COST*100:.3f}% (수수료, 거래세 0.20%, 슬리피지 포함, 왕복 약 {(BUY_COST+SELL_COST)*100:.2f}%)")
    md.append("- 기준선: 같은 종목들을 아무 날에나 산 경우 (지표 계산 가능한 모든 날)")
    md.append("- t값: '같은날 유니버스 대비' 초과수익을 달마다 평균낸 뒤 계산 (보유 기간이 겹치는 신호를 독립으로 세지 않으려고). 2 이상이면 우연일 가능성이 낮은 편")
    md.append("- 주의: 유니버스가 '오늘의' 시총 상위 종목이라 과거에 망해서 빠진 종목이 없어요(생존 편향). 절대 수익은 실제보다 좋게 나오고, 기준선과의 차이를 더 믿어야 해요.\n")

    summary_rows = []
    for h in HORIZONS:
        bm = base[f"net_{h}"].mean()
        md.append(f"## {h}거래일 보유\n")
        rows = []
        r = {"신호": "기준선(아무 날이나)"}
        r.update(summarize(base, h))
        rows.append(r)
        for col, label in SIGNALS:
            ev = events_all[events_all[col]]
            r = {"신호": label}
            r.update(summarize(ev, h, bm))
            rows.append(r)
            s = dict(r)
            s["보유일"] = h
            summary_rows.append(s)
        md.append(fmt_table(rows, "신호"))

    md.append(f"## 시대별 코스피 대비 평균 ({MAIN_H}거래일, 괄호는 표본)\n")
    era_rows = []
    for col, label in [("기준선", "기준선")] + SIGNALS:
        ev = base if col == "기준선" else events_all[events_all[col]]
        row = {"신호": label}
        for a, b in ERAS:
            sub = ev[ev["date"].dt.year.between(a, b)][f"excess_{MAIN_H}"].dropna()
            row[f"{a}~{b}"] = f"{sub.mean():+.2f}% ({len(sub)})" if len(sub) else "-"
        era_rows.append(row)
    md.append(fmt_table(era_rows, "신호"))

    md.append(f"## 시장 상황별 ({MAIN_H}거래일, 코스피 200일선 위/아래)\n")
    reg_rows = []
    for col, label in [("기준선", "기준선")] + SIGNALS:
        ev = base if col == "기준선" else events_all[events_all[col]]
        row = {"신호": label}
        for flag, name in [(True, "200일선 위"), (False, "200일선 아래")]:
            sub = ev[ev["kospi_up"] == flag]
            net = sub[f"net_{MAIN_H}"].dropna()
            ex = sub[f"excess_{MAIN_H}"].dropna()
            row[name] = (f"승률 {(net>0).mean()*100:.0f}%, 평균 {net.mean():+.2f}%, 코스피대비 {ex.mean():+.2f}% ({len(net)})"
                         if len(net) else "-")
        reg_rows.append(row)
    md.append(fmt_table(reg_rows, "신호"))

    md.append(f"## 연도별 코스피 대비 평균 ({MAIN_H}거래일)\n")
    years = sorted(events_all["date"].dt.year.unique())
    yr_rows = []
    for col, label in [("기준선", "기준선")] + SIGNALS[:4]:
        ev = base if col == "기준선" else events_all[events_all[col]]
        row = {"신호": label}
        for y in years:
            sub = ev[ev["date"].dt.year == y][f"excess_{MAIN_H}"].dropna()
            row[str(y)] = f"{sub.mean():+.1f} ({len(sub)})" if len(sub) else "-"
        yr_rows.append(row)
    md.append(fmt_table(yr_rows, "신호"))

    md.extend(live_fn(day_base))
    return "\n".join(md), pd.DataFrame(summary_rows)


def main():
    import FinanceDataReader as fdr
    from market_data import fetch_all, get_universe

    p = argparse.ArgumentParser()
    p.add_argument("--top-n", type=int, default=300)
    p.add_argument("--start", default="2012-01-01")
    p.add_argument("--out", default="validation_output")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    universe = get_universe(args.top_n)
    codes = universe["Code"].astype(str).tolist()
    picks = pd.read_csv("picks_log.csv", dtype={"code": str})
    ledger_path = Path("agents/주식천재stock-research-agent/decisions/candidate_ledger.csv")
    ledger = pd.read_csv(ledger_path, dtype={"code": str}) if ledger_path.exists() else pd.DataFrame()
    extra = sorted(set(picks["code"].str.zfill(6)) | set(ledger.get("code", pd.Series(dtype=str)).astype(str).str.zfill(6)))
    extra = [c for c in extra if c not in set(codes)]

    print(f"유니버스 {len(codes)}개 + 발송 기록에만 있는 {len(extra)}개 시세 수집 중...")
    data = fetch_all(codes + extra, start=args.start)
    bench = fdr.DataReader("KS11", args.start)
    print(f"{len(data)}개 종목, 코스피 {len(bench)}일 수집 완료 (마지막 {bench.index[-1].date()})")

    frames = {c: stock_frame(c, df) for c, df in data.items()}
    panel = pd.concat([frames[c] for c in codes if c in frames])
    panel.index.name = "date"
    panel = add_cross_sectional(panel)

    saved = {}

    def live_fn(day_base):
        live = ["## 실제로 받은 후보의 성과 (2026년 9월 이후, 생존 편향 없음)\n"]
        ev_p, info_p = evaluate_live(picks, frames, bench, "pick_date", "category", signal_is_prev_day=True)
        if not ev_p.empty:
            ev_p = add_vs_universe(ev_p, day_base)
            saved["picks"] = ev_p
        live.append("### 스윙 스크리너 기록 (picks_log.csv)\n")
        live.append(fmt_info(info_p))
        rows = []
        if not ev_p.empty:
            for cat in ["돌파", "반등", "추세템플릿", "전체"]:
                sub = ev_p if cat == "전체" else ev_p[ev_p["cat"] == cat]
                for h in HORIZONS:
                    r = {"분류": cat, "보유일": h}
                    r.update(summarize(sub, h))
                    rows.append(r)
        live.append(fmt_table(rows, "분류"))
        if not ledger.empty:
            ev_l, info_l = evaluate_live(ledger, frames, bench, "analysis_date", None)
            live.append("### 일일 리서치 후보 기록 (candidate_ledger.csv)\n")
            live.append(fmt_info(info_l))
            rows = []
            if not ev_l.empty:
                ev_l = add_vs_universe(ev_l, day_base)
                saved["ledger"] = ev_l
                for h in HORIZONS:
                    r = {"보유일": h}
                    r.update(summarize(ev_l, h))
                    rows.append(r)
            live.append(fmt_table(rows, "보유일"))
        return live

    meta = {
        "유니버스": f"실행일 기준 시총 상위 {args.top_n}개 보통주 중 시세를 받은 {sum(c in frames for c in codes)}개",
        "기간": f"{ERAS[0][0]}년 ~ {bench.index[-1].date()} (지표 계산용 데이터는 {args.start}부터)",
        "데이터": "FinanceDataReader 일봉, 코스피 KS11",
    }
    report, summary = build_report(panel, bench, live_fn, meta)
    (out / "report.md").write_text(report, encoding="utf-8")
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    for name, ev in saved.items():
        cols = ["date", "code", "cat"] + [c for c in ev.columns if c.split("_")[0] in ("gross", "net", "kospi", "excess", "vsuni")]
        ev[cols].to_csv(out / f"live_{name}_outcomes.csv", index=False, encoding="utf-8-sig")
    print(report)


if __name__ == "__main__":
    main()
