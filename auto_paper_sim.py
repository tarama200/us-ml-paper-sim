"""Automated $10,000 US Stock Paper-Trading Simulator — LONG & SHORT Edition (2-3 Month Forward Test).

Features:
  - Simulates TWO parallel $10,000 Long+Short portfolios + $10,000 SPY Buy&Hold benchmark:
      Portfolio A: High-Conviction Long+Short (|edge| 12.5%-17.5%) + Kelly sizing + 1:1 RSP Hedge
      Portfolio B: Standard Long+Short (|edge| >= 10%) + Kelly sizing (Unhedged)
  - Separate Long vs Short stats in the dashboard so you can objectively compare both sides live.
  - Realistic fills: signals at Close[t], entered at Open[t+1], closed at Close[t+5],
    0.2% cost per leg (0.4% round-trip), idle cash earns 4% annualized T-bill yield.
"""
import datetime as dt
import json
import os
import pathlib
import pickle
import shutil
import sys
import tempfile
import time

import certifi
import lightgbm as lgb
import numpy as np
import pandas as pd

_ascii_ca = pathlib.Path(tempfile.gettempdir()) / "yf_cacert.pem"
shutil.copyfile(certifi.where(), _ascii_ca)
os.environ["CURL_CA_BUNDLE"] = str(_ascii_ca)
os.environ["SSL_CERT_FILE"] = str(_ascii_ca)

import yfinance as yf

HERE = pathlib.Path(__file__).parent
DATA_PKL = HERE / "data" / "daily_ohlcv.pkl"
SIM_DIR = HERE / "paper_sim"
MODEL_DIR = HERE / "paper_trading"
STATE_JSON = SIM_DIR / "state.json"
LOG_TXT = SIM_DIR / "run_log.txt"
DASH_HTML = SIM_DIR / "dashboard.html"
REPORT_XLSX = SIM_DIR / "paper_sim_report.xlsx"

INIT_CASH = 10_000.0
H = 5
LEG_COST = 0.002          # 0.2% per leg (0.4% round-trip)
RSP_LEG_COST = 0.00025    # 0.05% round-trip on RSP hedge
DAILY_CASH_RATE = (1.04) ** (1.0 / 252.0) - 1.0
KELLY_SCALE = 0.45
MAX_POS_WEIGHT = 0.15
MIN_POS_WEIGHT = 0.03
TRAIN_FROM = "2016-01-01"
SAMPLE_EVERY = 3


def log(msg):
    SIM_DIR.mkdir(exist_ok=True)
    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_TXT, "a", encoding="utf-8") as fp:
        fp.write(line + "\n")


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def update_yahoo_data():
    if not DATA_PKL.exists():
        raise SystemExit("[ERROR] data/daily_ohlcv.pkl missing. Run fetch_ohlcv.py first.")
    df_old = pd.read_pickle(DATA_PKL)
    last_dt = df_old["bar_date"].max()
    start_fetch = (last_dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    tickers = sorted(df_old["ticker"].unique().tolist())
    log(f"Updating Yahoo Finance bars from {start_fetch} ({len(tickers)} tickers)...")

    rows = []
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        try:
            x = yf.download(chunk, start=start_fetch, auto_adjust=True, progress=False, group_by="ticker", threads=True)
        except Exception as e:
            log(f"Warning: chunk {i} download error: {e}")
            continue
        for t in chunk:
            try:
                s = (x[t] if len(chunk) > 1 else x).dropna(subset=["Close", "Open"])
            except KeyError:
                continue
            if len(s) == 0:
                continue
            rows.append(
                pd.DataFrame({
                    "ticker": t,
                    "bar_date": s.index,
                    "adj_open": s["Open"].values.astype("float32"),
                    "adj_close": s["Close"].values.astype("float32"),
                    "volume": s["Volume"].fillna(0).values.astype("float32"),
                })
            )
    if rows:
        df_new = pd.concat(rows, ignore_index=True)
        df_new["bar_date"] = pd.to_datetime(df_new["bar_date"]).dt.tz_localize(None)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
        df_all = df_all.drop_duplicates(subset=["ticker", "bar_date"], keep="last").sort_values(["bar_date", "ticker"])
        df_all.to_pickle(DATA_PKL)
        log(f"Data updated through {df_all['bar_date'].max().date()} ({len(df_all):,} rows)")
        return df_all
    return df_old


def compute_features(c, v, spy_c):
    r = c.pct_change(fill_method=None)
    f = {}
    for k in (1, 5, 20, 60, 250):
        f[f"r{k}"] = c / c.shift(k) - 1
    for k in (5, 20):
        f[f"xr{k}"] = f[f"r{k}"].sub(spy_c / spy_c.shift(k) - 1, axis=0)
    for k in (20, 50, 100, 200):
        f[f"dma{k}"] = c / c.rolling(k).mean() - 1
    f["ma20_50"] = c.rolling(20).mean() / c.rolling(50).mean() - 1
    f["rsi14"] = rsi(c)
    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = e12 - e26
    f["mhist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std()
    f["bbpos"] = (c - m20) / (2 * s20)
    f["vol20"] = r.rolling(20).std()
    f["vol_ratio"] = r.rolling(5).std() / r.rolling(60).std()
    vm = v.rolling(20).mean()
    f["volr1"] = v / vm
    f["volr5"] = v.rolling(5).mean() / vm
    f["hi252"] = c / c.rolling(252).max() - 1
    f["lo252"] = c / c.rolling(252).min() - 1
    f["rank_r5"] = f["r5"].rank(axis=1, pct=True)
    f["rank_r20"] = f["r20"].rank(axis=1, pct=True)
    f["rank_volr1"] = f["volr1"].rank(axis=1, pct=True)
    return f


def get_monthly_model(c, f, target_dt):
    MODEL_DIR.mkdir(exist_ok=True)
    ym = target_dt.strftime("%Y-%m")
    model_path = MODEL_DIR / f"model_{ym}.pkl"
    if model_path.exists():
        with open(model_path, "rb") as fp:
            return pickle.load(fp)

    log(f"Training monthly LightGBM model for {ym}...")
    t0 = time.time()
    spy_c = c["SPY"]
    stock_cols = [col for col in c.columns if col not in ("SPY", "RSP")]
    c_s = c[stock_cols]
    fwd = (c_s.shift(-H) / c_s - 1).sub(spy_c.shift(-H) / spy_c - 1, axis=0)

    month_start = pd.Timestamp(target_dt.year, target_dt.month, 1)
    days = c.index
    fwd_end = pd.Series(days[np.minimum(np.arange(len(days)) + H, len(days) - 1)], index=days)
    valid_days = days[(days >= TRAIN_FROM) & (fwd_end < month_start)]

    long = pd.concat({k: x.loc[valid_days, stock_cols].stack(future_stack=True) for k, x in f.items()}, axis=1)
    long["fwd"] = fwd.loc[valid_days].stack(future_stack=True)
    long.index.names = ["date", "ticker"]
    long = long.reset_index().dropna(subset=["r250", "dma200", "rsi14", "fwd"])
    long["fwd"] = long["fwd"] - long.groupby("date")["fwd"].transform("mean")

    dayn = long["date"].rank(method="dense").astype(int)
    tick_id = long["ticker"].astype("category").cat.codes
    tr = long[(dayn + tick_id) % SAMPLE_EVERY == 0]
    feats = [col for col in tr.columns if col not in ("date", "ticker", "fwd")]
    y = (tr["fwd"] > 0).astype(int)

    model = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=500,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.7,
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )
    model.fit(tr[feats].astype("float32"), y)
    bundle = {"model": model, "base": float(y.mean()), "feats": feats, "trained_ym": ym}
    with open(model_path, "wb") as fp:
        pickle.dump(bundle, fp)
    log(f"Trained {ym} model on {len(tr):,} rows in {time.time()-t0:.1f}s")
    return bundle


def init_portfolio(name, hedge_rsp, edge_min, edge_max):
    return {
        "name": name,
        "hedge_rsp": hedge_rsp,
        "edge_min": edge_min,
        "edge_max": edge_max,
        "cash": INIT_CASH,
        "positions": [],
        "pending_orders": [],
        "closed_trades": [],
        "equity_curve": [],
    }


def load_or_init_state(start_date_str, spy_start_price):
    if STATE_JSON.exists():
        with open(STATE_JSON, "r", encoding="utf-8") as fp:
            st = json.load(fp)
            if st.get("mode") == "long_short":
                return st
    return {
        "mode": "long_short",
        "created_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "start_date": start_date_str,
        "last_processed_date": None,
        "spy_start_price": float(spy_start_price),
        "portfolios": {
            "A_HighConv_Hedged": init_portfolio("方案A: 高置信多空(12.5-17.5%) + 凯利 + RSP对冲", True, 0.125, 0.175),
            "B_Standard_Unhedged": init_portfolio("方案B: 全信号多空(|edge|>=10%) + 凯利 + 不对冲", False, 0.10, 1.0),
        },
    }


def step_portfolio_day(port, cur_dt, c, o, today_signals, spy_eq):
    """Process one trading day chronologically for Long & Short positions."""
    date_str = cur_dt.strftime("%Y-%m-%d")
    rsp_o = float(o.loc[cur_dt, "RSP"])
    rsp_c = float(c.loc[cur_dt, "RSP"])

    # 1) Idle cash interest
    if port["cash"] > 0:
        port["cash"] *= (1.0 + DAILY_CASH_RATE)

    # 2) Fill pending_orders at today's Open (both Long and Short, 100% cash-backed)
    held_tickers = {pos["ticker"] for pos in port["positions"]}
    cur_eq_est = port["cash"] + sum(
        pos["cost_basis"] + pos["side"] * pos["shares"] * (float(o.loc[cur_dt, pos["ticker"]]) - pos["entry_price"])
        for pos in port["positions"]
        if pos["ticker"] in o.columns and pd.notna(o.loc[cur_dt, pos["ticker"]])
    )

    for order in port["pending_orders"]:
        tkr = order["ticker"]
        if tkr in held_tickers or tkr not in o.columns:
            continue
        op = o.loc[cur_dt, tkr]
        if pd.isna(op) or op <= 0:
            continue
        op = float(op)
        side = int(order["side"])
        target_usd = min(cur_eq_est * order["weight"], port["cash"] / (1.0 + LEG_COST + (RSP_LEG_COST if port["hedge_rsp"] else 0.0)))
        if target_usd < 50.0:
            continue
        fee = target_usd * LEG_COST
        rsp_fee = (target_usd * RSP_LEG_COST) if port["hedge_rsp"] else 0.0
        shares = target_usd / op
        rsp_shares = (target_usd / rsp_o) if (port["hedge_rsp"] and rsp_o > 0) else 0.0
        port["cash"] -= (target_usd + fee + rsp_fee)
        port["positions"].append({
            "ticker": tkr,
            "side": side,
            "signal_date": order["signal_date"],
            "entry_date": date_str,
            "entry_price": round(op, 4),
            "shares": shares,
            "cost_basis": round(target_usd, 2),
            "rsp_entry_price": round(rsp_o, 4) if port["hedge_rsp"] else 0.0,
            "rsp_shares": rsp_shares,
            "edge_pct": order["edge_pct"],
            "weight_pct": round(order["weight"] * 100, 2),
            "days_held": 0,
            "last_price": round(op, 4),
            "unrealized_pnl": 0.0,
            "unrealized_pct": 0.0,
        })
        held_tickers.add(tkr)
    port["pending_orders"] = []

    # 3) Update holdings & exit positions reaching H=5 trading days at today's Close
    still_open = []
    for pos in port["positions"]:
        tkr = pos["ticker"]
        side = int(pos["side"])
        cl = float(c.loc[cur_dt, tkr]) if (tkr in c.columns and pd.notna(c.loc[cur_dt, tkr])) else pos["last_price"]
        pos["last_price"] = round(cl, 4)
        pos["days_held"] += 1

        stock_pnl = side * pos["shares"] * (cl - pos["entry_price"])
        hedge_pnl = ((-side) * pos["rsp_shares"] * (rsp_c - pos["rsp_entry_price"])) if port["hedge_rsp"] else 0.0
        gross_pnl = stock_pnl + hedge_pnl
        pos["unrealized_pnl"] = round(gross_pnl, 2)
        pos["unrealized_pct"] = round(gross_pnl / pos["cost_basis"] * 100, 2)

        if pos["days_held"] >= H:
            exit_fee = (pos["shares"] * cl) * LEG_COST + ((pos["rsp_shares"] * rsp_c * RSP_LEG_COST) if port["hedge_rsp"] else 0.0)
            entry_fees = pos["cost_basis"] * (LEG_COST + (RSP_LEG_COST if port["hedge_rsp"] else 0.0))
            net_proceeds = pos["cost_basis"] + gross_pnl - exit_fee
            net_pnl = gross_pnl - entry_fees - exit_fee
            port["cash"] += net_proceeds
            port["closed_trades"].append({
                "ticker": tkr,
                "side": side,
                "signal_date": pos["signal_date"],
                "entry_date": pos["entry_date"],
                "exit_date": date_str,
                "entry_price": pos["entry_price"],
                "exit_price": round(cl, 4),
                "cost_basis": pos["cost_basis"],
                "edge_pct": pos["edge_pct"],
                "net_pnl_usd": round(net_pnl, 2),
                "net_ret_pct": round(net_pnl / pos["cost_basis"] * 100, 2),
            })
        else:
            still_open.append(pos)
    port["positions"] = still_open

    # 4) Mark-to-market total equity
    invested_val = sum(
        pos["cost_basis"]
        + int(pos["side"]) * pos["shares"] * (pos["last_price"] - pos["entry_price"])
        + ((-int(pos["side"])) * pos["rsp_shares"] * (rsp_c - pos["rsp_entry_price"]) if port["hedge_rsp"] else 0.0)
        for pos in port["positions"]
    )
    total_eq = port["cash"] + invested_val
    port["equity_curve"].append({
        "date": date_str,
        "equity": round(total_eq, 2),
        "cash": round(port["cash"], 2),
        "invested": round(invested_val, 2),
        "n_pos": len(port["positions"]),
        "spy_eq": round(spy_eq, 2),
    })

    # 5) Queue new Long & Short signals for NEXT trading day's Open
    held_now = {pos["ticker"] for pos in port["positions"]}
    eligible = [
        s for s in today_signals
        if port["edge_min"] <= abs(s["edge"]) < port["edge_max"] and s["ticker"] not in held_now
    ]
    eligible.sort(key=lambda x: abs(x["edge"]), reverse=True)
    port["pending_orders"] = [
        {
            "signal_date": date_str,
            "ticker": s["ticker"],
            "side": s["side"],
            "edge_pct": round(s["edge"] * 100, 2),
            "weight": s["kelly_w"],
            "close": round(s["close"], 2),
            "adv20_m": round(s["adv20_m"], 1),
            "ann_vol_pct": round(s["ann_vol"] * 100, 1),
        }
        for s in eligible
    ]


def build_svg_chart(eq_a, eq_b):
    if len(eq_a) < 2:
        return "<p style='color:#94a3b8;padding:16px'>多空模拟盘刚启动第 1 天，明天起将自动绘制净值对比曲线。</p>"
    w, h, pad = 820, 240, 38
    vals = [x["equity"] for x in eq_a] + [x["equity"] for x in eq_b] + [x["spy_eq"] for x in eq_a]
    ymin, ymax = min(vals) * 0.995, max(vals) * 1.005
    if ymax <= ymin:
        ymax = ymin + 100
    n = len(eq_a)

    def poly(series, key, color):
        pts = []
        for i, row in enumerate(series):
            x = pad + i * (w - 2 * pad) / max(1, n - 1)
            y = h - pad - (row[key] - ymin) / (ymax - ymin) * (h - 2 * pad)
            pts.append(f"{x:.1f},{y:.1f}")
        return f"<polyline fill='none' stroke='{color}' stroke-width='2.4' points='{' '.join(pts)}'/>"

    return (
        f"<svg viewBox='0 0 {w} {h}' style='width:100%;max-width:860px;height:auto;background:#0f172a;border-radius:10px'>"
        f"<line x1='{pad}' y1='{h-pad}' x2='{w-pad}' y2='{h-pad}' stroke='#334155'/>"
        f"<text x='{pad}' y='20' fill='#94a3b8' font-size='12'>最高 ${ymax:,.0f} | 最低 ${ymin:,.0f} | "
        f"蓝=方案A(高置信多空对冲)  绿=方案B(全信号多空)  灰=SPY基准</text>"
        + poly(eq_a, "spy_eq", "#64748b")
        + poly(eq_b, "equity", "#22c55e")
        + poly(eq_a, "equity", "#38bdf8")
        + "</svg>"
    )


def side_badge(side):
    if int(side) > 0:
        return "<span style='background:#14532d;color:#86efac;padding:2px 6px;border-radius:4px;font-weight:600'>做多 LONG</span>"
    return "<span style='background:#7f1d1d;color:#fca5a5;padding:2px 6px;border-radius:4px;font-weight:600'>做空 SHORT</span>"


def render_dashboard(state):
    pa = state["portfolios"]["A_HighConv_Hedged"]
    pb = state["portfolios"]["B_Standard_Unhedged"]
    last_dt = state["last_processed_date"] or state["start_date"]

    def card_html(port, accent):
        eq = port["equity_curve"][-1]["equity"] if port["equity_curve"] else INIT_CASH
        spy_eq = port["equity_curve"][-1]["spy_eq"] if port["equity_curve"] else INIT_CASH
        pnl = eq - INIT_CASH
        pnl_pct = pnl / INIT_CASH * 100
        spy_pct = (spy_eq / INIT_CASH - 1.0) * 100
        closed = port["closed_trades"]
        win_pct = (sum(1 for t in closed if t["net_pnl_usd"] > 0) / len(closed) * 100) if closed else 0.0
        l_pnl = sum(t["net_pnl_usd"] for t in closed if int(t.get("side", 1)) > 0)
        s_pnl = sum(t["net_pnl_usd"] for t in closed if int(t.get("side", 1)) < 0)
        n_l_open = sum(1 for pos in port["positions"] if int(pos.get("side", 1)) > 0)
        n_s_open = sum(1 for pos in port["positions"] if int(pos.get("side", 1)) < 0)
        color = "#22c55e" if pnl >= 0 else "#ef4444"
        return f"""
        <div class='card' style='border-top:4px solid {accent}'>
          <h3>{port['name']}</h3>
          <div class='big'>${eq:,.2f} <span style='color:{color};font-size:18px'>({pnl:+,.2f} / {pnl_pct:+.2f}%)</span></div>
          <div class='meta'>
            剩余现金: <b>${port['cash']:,.2f}</b> | 持仓: <b>{n_l_open}多 / {n_s_open}空</b> |
            明日待开: <b>{len(port['pending_orders'])}只</b><br/>
            已平仓: <b>{len(closed)}笔</b> (胜率 {win_pct:.1f}%) | 做多累计: <b>${l_pnl:+,.0f}</b> / 做空累计: <b>${s_pnl:+,.0f}</b> | 同期 SPY: <b>{spy_pct:+.2f}%</b>
          </div>
        </div>"""

    def rows_pending(port, label):
        if not port["pending_orders"]:
            return f"<tr><td colspan='7' style='color:#94a3b8'>{label}: 明日无新开仓信号（现金继续吃 4% 年化息）</td></tr>"
        out = []
        for o in port["pending_orders"]:
            out.append(
                f"<tr><td>{label}</td><td>{side_badge(o['side'])}</td><td><b>{o['ticker']}</b></td><td>${o['close']:.2f}</td>"
                f"<td>{o['edge_pct']:+.2f}%</td><td>{o['weight']*100:.1f}% (~${o['weight']*INIT_CASH:,.0f})</td>"
                f"<td>波动 {o['ann_vol_pct']:.0f}% / 均额 ${o['adv20_m']:.0f}M</td></tr>"
            )
        return "".join(out)

    def rows_open(port, label):
        out = []
        for pos in port["positions"]:
            c_col = "#22c55e" if pos["unrealized_pnl"] >= 0 else "#ef4444"
            out.append(
                f"<tr><td>{label}</td><td>{side_badge(pos['side'])}</td><td><b>{pos['ticker']}</b></td><td>{pos['entry_date']}</td>"
                f"<td>${pos['entry_price']:.2f}</td><td>${pos['last_price']:.2f}</td>"
                f"<td>${pos['cost_basis']:,.0f}</td><td>{pos['days_held']}/{H}天</td>"
                f"<td style='color:{c_col}'><b>${pos['unrealized_pnl']:+,.2f} ({pos['unrealized_pct']:+.2f}%)</b></td></tr>"
            )
        return "".join(out)

    def rows_closed(port, label):
        out = []
        for t in reversed(port["closed_trades"][-30:]):
            c_col = "#22c55e" if t["net_pnl_usd"] >= 0 else "#ef4444"
            out.append(
                f"<tr><td>{label}</td><td>{side_badge(t.get('side', 1))}</td><td><b>{t['ticker']}</b></td><td>{t['entry_date']} → {t['exit_date']}</td>"
                f"<td>${t['entry_price']:.2f} → ${t['exit_price']:.2f}</td><td>${t['cost_basis']:,.0f}</td>"
                f"<td style='color:{c_col}'><b>${t['net_pnl_usd']:+,.2f} ({t['net_ret_pct']:+.2f}%)</b></td></tr>"
            )
        return "".join(out)

    open_html = rows_open(pa, "方案A") + rows_open(pb, "方案B")
    if not open_html:
        open_html = "<tr><td colspan='9' style='color:#94a3b8'>当前暂无持仓（等待下一交易日开盘自动成交）</td></tr>"
    closed_html = rows_closed(pa, "方案A") + rows_closed(pb, "方案B")
    if not closed_html:
        closed_html = "<tr><td colspan='7' style='color:#94a3b8'>暂无已平仓记录（持满 5 个交易日后自动平仓结算）</td></tr>"

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1.0"><title>美股 $10,000 多空自动模拟盘看板</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; background:#0b1120; color:#e2e8f0; margin:0; padding:16px; }}
  h1 {{ margin:0 0 6px 0; font-size:22px; }}
  .sub {{ color:#94a3b8; margin-bottom:16px; font-size:12px; line-height:1.5; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(290px, 1fr)); gap:14px; margin-bottom:18px; }}
  .card {{ background:#1e293b; padding:16px; border-radius:10px; }}
  .card h3 {{ margin:0 0 8px 0; font-size:14px; color:#cbd5e1; }}
  .big {{ font-size:24px; font-weight:700; margin-bottom:8px; }}
  .meta {{ font-size:12px; color:#94a3b8; line-height:1.7; }}
  h2 {{ font-size:15px; margin:20px 0 8px 0; color:#38bdf8; }}
  .wrap {{ overflow-x:auto; -webkit-overflow-scrolling:touch; border-radius:8px; }}
  table {{ width:100%; min-width:600px; border-collapse:collapse; background:#1e293b; font-size:12px; }}
  th, td {{ padding:8px 10px; text-align:left; border-bottom:1px solid #334155; white-space:nowrap; }}
  th {{ background:#0f172a; color:#94a3b8; font-weight:600; }}
</style></head><body>
<h1>美股 LightGBM 错配反转 — $10,000 多空自动模拟盘</h1>
<div class="sub">模式: <b>多空双做 (Long & Short)</b> | 启动日: {state['start_date']} | 最新行情日: <b>{last_dt}</b> | 更新时间: {dt.datetime.now().strftime('%Y-%m-%d %H:%M')} | 次日开盘成交，持满5天收盘平仓，双边0.4%成本</div>
<div class="grid">{card_html(pa, "#38bdf8")}{card_html(pb, "#22c55e")}</div>
<h2>净值曲线对比（$10,000 起步）</h2>
{build_svg_chart(pa["equity_curve"], pb["equity_curve"])}
<h2>下一交易日开盘待自动开仓清单</h2>
<div class="wrap"><table><tr><th>组合</th><th>方向</th><th>代码</th><th>最新收盘</th><th>模型偏离</th><th>凯利仓位</th><th>特征备注</th></tr>
{rows_pending(pa, "方案A")}{rows_pending(pb, "方案B")}</table></div>
<h2>当前模拟持仓（实时盯市）</h2>
<div class="wrap"><table><tr><th>组合</th><th>方向</th><th>代码</th><th>开仓日</th><th>开仓开盘价</th><th>最新收盘</th><th>投入本金</th><th>持有天数</th><th>浮动盈亏</th></tr>
{open_html}</table></div>
<h2>最近已平仓记录（近 30 笔）</h2>
<div class="wrap"><table><tr><th>组合</th><th>方向</th><th>代码</th><th>持有区间</th><th>开→平价格</th><th>投入本金</th><th>净盈亏（扣0.4%成本）</th></tr>
{closed_html}</table></div>
</body></html>"""
    DASH_HTML.write_text(html, encoding="utf-8")
    docs_dir = HERE / "docs"
    docs_dir.mkdir(exist_ok=True)
    (docs_dir / "index.html").write_text(html, encoding="utf-8")


def export_excel(state):
    pa = state["portfolios"]["A_HighConv_Hedged"]
    pb = state["portfolios"]["B_Standard_Unhedged"]
    with pd.ExcelWriter(REPORT_XLSX) as xw:
        pd.DataFrame(pa["equity_curve"]).to_excel(xw, sheet_name="Equity_A_Hedged", index=False)
        pd.DataFrame(pb["equity_curve"]).to_excel(xw, sheet_name="Equity_B_Unhedged", index=False)
        pd.DataFrame(pa["positions"]).to_excel(xw, sheet_name="Open_A", index=False)
        pd.DataFrame(pb["positions"]).to_excel(xw, sheet_name="Open_B", index=False)
        pd.DataFrame(pa["closed_trades"]).to_excel(xw, sheet_name="Closed_A", index=False)
        pd.DataFrame(pb["closed_trades"]).to_excel(xw, sheet_name="Closed_B", index=False)


def main():
    SIM_DIR.mkdir(exist_ok=True)
    do_fetch = "--no-fetch" not in sys.argv
    df = update_yahoo_data() if do_fetch else pd.read_pickle(DATA_PKL)

    c = df.pivot_table(index="bar_date", columns="ticker", values="adj_close").sort_index()
    o = df.pivot_table(index="bar_date", columns="ticker", values="adj_open").reindex_like(c)
    v = df.pivot_table(index="bar_date", columns="ticker", values="volume").reindex_like(c)
    c = c.loc[:, c.count() >= 500]
    o = o[c.columns]
    v = v[c.columns]

    latest_dt = c.index[-1]
    state = load_or_init_state(latest_dt.strftime("%Y-%m-%d"), c.loc[latest_dt, "SPY"])

    if state["last_processed_date"] is None:
        days_to_run = [latest_dt]
    else:
        last_done = pd.Timestamp(state["last_processed_date"])
        days_to_run = [d for d in c.index if d > last_done]

    if not days_to_run:
        log(f"Already up to date through {latest_dt.date()}. Refreshing dashboard only.")
        render_dashboard(state)
        export_excel(state)
        return

    spy_c = c["SPY"]
    f = compute_features(c, v, spy_c)
    stock_cols = [col for col in c.columns if col not in ("SPY", "RSP")]
    adv20_all = (c[stock_cols] * v[stock_cols]).rolling(20).mean()
    ann_vol_all = c[stock_cols].pct_change(fill_method=None).rolling(20).std() * np.sqrt(252)

    for cur_dt in days_to_run:
        bundle = get_monthly_model(c, f, cur_dt)
        today_f = pd.DataFrame({k: x.loc[cur_dt, stock_cols] for k, x in f.items()})
        today_f = today_f.dropna(subset=["r250", "dma200", "rsi14"])

        probs = bundle["model"].predict_proba(today_f[bundle["feats"]].astype("float32"))[:, 1]
        edges = probs - bundle["base"]

        today_signals = []
        for tkr, edge in zip(today_f.index, edges):
            if abs(edge) < 0.10:
                continue
            cl = float(c.loc[cur_dt, tkr])
            adv = float(adv20_all.loc[cur_dt, tkr])
            av = float(ann_vol_all.loc[cur_dt, tkr])
            if np.isnan(cl) or cl < 5.0 or np.isnan(adv) or adv < 10_000_000:
                continue
            side = 1 if edge > 0 else -1
            av_clean = max(av, 0.20) if not np.isnan(av) else 0.50
            kw = float(np.clip(KELLY_SCALE * (abs(float(edge)) / (av_clean ** 2)), MIN_POS_WEIGHT, MAX_POS_WEIGHT))
            today_signals.append({
                "ticker": tkr,
                "side": side,
                "edge": float(edge),
                "close": cl,
                "adv20_m": adv / 1e6,
                "ann_vol": av_clean,
                "kelly_w": kw,
            })

        spy_eq = INIT_CASH * (float(c.loc[cur_dt, "SPY"]) / state["spy_start_price"])
        for port in state["portfolios"].values():
            step_portfolio_day(port, cur_dt, c, o, today_signals, spy_eq)

        state["last_processed_date"] = cur_dt.strftime("%Y-%m-%d")
        n_l = sum(1 for s in today_signals if s["side"] > 0)
        n_s = sum(1 for s in today_signals if s["side"] < 0)
        log(f"Processed {cur_dt.date()} | Eligible signals (|edge|>=10%): {n_l} Long / {n_s} Short")

    with open(STATE_JSON, "w", encoding="utf-8") as fp:
        json.dump(state, fp, ensure_ascii=False, indent=2)
    render_dashboard(state)
    export_excel(state)
    log(f"Dashboard updated -> {DASH_HTML}")


if __name__ == "__main__":
    main()
