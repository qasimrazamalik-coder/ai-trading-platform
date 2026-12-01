# ruff: noqa: E501  (the embedded HTML page keeps its own line lengths)
"""The dashboard's single page: overview, charts, depth, quant metrics, calculators, assistant,
journal, ledger and zakat, manual practice backtest, rulebook, settings and setup guide. Labels come from ``GET /api/i18n`` (English, Urdu, Arabic); the English text in the
markup is the fallback when scripts do not run."""

PAGE = """<!doctype html><html lang="en" dir="ltr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Halal Desk</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;600;750&family=Noto+Naskh+Arabic:wght@400;600;700&family=Noto+Nastaliq+Urdu:wght@400;600;700&display=swap" rel="stylesheet">
<script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
<style>
:root{--bg:#eef1f3;--panel:#fff;--ink:#1b2a33;--soft:#5b6b74;--line:#d5dde1;--up:#1f7a6b;--down:#b4442e;--act:#3b4ba8;--gold:#9a7622;--banner:#b4442e;--r:6px}
@media (prefers-color-scheme:dark){:root{--bg:#15212a;--panel:#1c2b35;--ink:#e3e9ec;--soft:#9aabb4;--line:#2c3e49;--up:#4cb8a3;--down:#e0775f;--act:#8f9cf0;--gold:#d8b35a;--banner:#a63d29}}
*{box-sizing:border-box}html,body{margin:0}
body{background:var(--bg);color:var(--ink);font:15px/1.5 "Public Sans",system-ui,sans-serif;font-variant-numeric:tabular-nums}
html[lang=ar] body{font-family:"Noto Naskh Arabic","Public Sans",system-ui,sans-serif;line-height:1.75}
html[lang=ur] body{font-family:"Noto Nastaliq Urdu","Noto Naskh Arabic","Public Sans",serif;line-height:2.1}
html[lang=ur] h2,html[lang=ur] h3,html[lang=ur] nav h1{line-height:2}
.app{display:grid;grid-template-columns:210px minmax(0,1fr);min-height:100vh}
nav{padding:20px 14px;border-inline-end:1px solid var(--line);position:sticky;top:0;height:100vh;overflow-y:auto}
nav h1{font-size:19px;font-weight:750;margin:0 0 4px}nav p{color:var(--soft);font-size:13px;margin:0 0 20px}nav p.banner{background:var(--banner);color:#fff;font-weight:650;padding:6px 8px;border-radius:6px}nav p.banner[hidden]{display:none}
nav button{display:block;width:100%;text-align:start;background:none;border:0;color:var(--ink);font:inherit;padding:9px 10px;border-radius:var(--r);cursor:pointer}
nav button[aria-current=page]{background:var(--panel);font-weight:600;box-shadow:inset 3px 0 0 var(--act)}
[dir=rtl] nav button[aria-current=page]{box-shadow:inset -3px 0 0 var(--act)}
nav button:focus-visible,main button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--act);outline-offset:2px}
.prefs{margin-top:20px;display:grid;gap:8px;font-size:13px;color:var(--soft)}.prefs label{display:grid;gap:3px}.prefs select{width:100%}
#rate{font-size:12px;color:var(--soft);min-height:1em}
main{padding:24px clamp(16px,3vw,36px);max-width:1200px;width:100%;min-width:0}
section[hidden],[hidden]{display:none!important}
h2{font-size:24px;font-weight:750;margin:0 0 4px}h3{font-size:16px;margin:0 0 10px}
.lede{color:var(--soft);margin:0 0 20px;max-width:70ch}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,170px),1fr));background:var(--panel);border:1px solid var(--line);border-radius:var(--r);overflow:hidden;margin-bottom:20px}
.kpi{padding:14px 16px;box-shadow:inset -1px -1px 0 var(--line)}.kpi{min-width:0}.kpi b{display:block;font-size:clamp(17px,1.5vw,22px);font-weight:750;overflow-wrap:break-word}.kpi span{color:var(--soft);font-size:13px}.kpi small.tip{display:block;color:var(--soft);font-size:12px;line-height:1.35;margin-top:2px}
.pos{color:var(--up)}.neg{color:var(--down)}
bdi.n,code{direction:ltr;unicode-bidi:isolate}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:16px;margin-bottom:20px;min-width:0}
.scroll{overflow-x:auto}
.chart{height:320px}.chart.sm{height:140px}
.ladder{display:flex;gap:0;overflow-x:auto}
.rung{flex:1;min-width:110px;padding:12px;border-inline-start:4px solid var(--line)}
.rung strong{display:block;font-size:20px}.rung small{color:var(--soft)}
.rung.hit{border-inline-start-color:var(--gold)}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:start;padding:7px 8px;border-bottom:1px solid var(--line)}th{color:var(--soft);font-weight:600}
code{background:var(--bg);padding:1px 5px;border-radius:4px;font-size:13px;overflow-wrap:anywhere}
.toolbar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
select,.btn,input{font:inherit;padding:7px 10px;border-radius:var(--r);border:1px solid var(--line);background:var(--panel);color:var(--ink);max-width:100%}
.btn{cursor:pointer}.btn.primary{background:var(--act);border-color:var(--act);color:#fff}
.btn.danger{background:var(--down);color:#fff;border-color:var(--down);cursor:pointer}
.grow{flex:1 1 220px;min-width:0}
.legend{display:flex;gap:14px;color:var(--soft);font-size:13px;flex-wrap:wrap}.legend i{display:inline-block;width:14px;height:3px;vertical-align:middle;margin-inline-end:5px}
ol.steps{padding-inline-start:20px;max-width:75ch}ol.steps li{margin-bottom:14px}
.note{border-inline-start:4px solid var(--gold);padding:8px 12px;background:var(--panel);max-width:75ch}
.empty{color:var(--soft);padding:24px 0}
.calcs{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,330px),1fr));gap:16px;align-items:start}
.calcs .panel{margin:0}.calcs p{color:var(--soft);font-size:13px;margin:0 0 12px}
.fields{display:grid;gap:10px;margin-bottom:12px}.fields label{display:grid;gap:3px;font-size:13px;color:var(--soft)}.fields input,.fields select{width:100%}
.out table{margin-top:10px}.out td:last-child{text-align:end;font-weight:600}.err{color:var(--down)}
.mic{display:inline-flex;align-items:center;gap:6px}.mic[aria-pressed=true]{background:var(--down);border-color:var(--down);color:#fff}
#answer{white-space:pre-wrap;margin-top:12px;overflow-wrap:anywhere}#answer ul{white-space:normal;color:var(--soft);font-size:13px}
.forms{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,300px),1fr));gap:16px;align-items:start;margin-bottom:20px}.forms .panel{margin:0}
textarea{font:inherit;padding:7px 10px;border-radius:var(--r);border:1px solid var(--line);background:var(--panel);color:var(--ink);width:100%;min-height:64px;resize:vertical}
.check{display:flex!important;gap:8px;align-items:center}.check input{width:auto}
.ok{color:var(--up)}.muted{color:var(--soft);font-size:13px}
.set{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:6px 16px;padding:12px 0;border-bottom:1px solid var(--line)}.set:last-child{border-bottom:0}
.set p{margin:2px 0 0;color:var(--soft);font-size:13px}.set .ctl{display:grid;gap:4px;align-content:start}.set input,.set select{width:100%}
.set.locked .ctl{color:var(--soft)}.lock{display:inline-flex;gap:6px;align-items:center;font-size:13px;color:var(--gold)}
.multi{display:flex;flex-wrap:wrap;gap:4px 12px}.multi label{display:flex;gap:4px;align-items:center;font-size:13px}
.rule{padding:12px 0;border-bottom:1px solid var(--line)}.rule:last-child{border-bottom:0}.rule p{margin:4px 0}.rule code{font-size:12px}
.btbar{display:flex;gap:8px;flex-wrap:wrap;align-items:end}.btbar label{display:grid;gap:3px;font-size:13px;color:var(--soft)}.btbar input{width:110px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:16px;margin-bottom:20px}.grid2 .panel{margin:0}
.bars{display:grid;gap:7px}.brow{display:grid;grid-template-columns:minmax(64px,140px) minmax(0,1fr) auto;gap:10px;align-items:center;font-size:13px}.brow>span:first-child{overflow-wrap:anywhere}
.btrack{height:10px;background:var(--bg);border-radius:3px;overflow:hidden}.bfill{display:block;height:100%;background:var(--act);border-radius:3px}.bfill.pos{background:var(--up)}.bfill.neg{background:var(--down)}
.link{background:none;border:0;padding:0;font:inherit;color:var(--act);cursor:pointer;text-decoration:underline;text-underline-offset:2px;text-align:start}
tr[aria-current=true] td{background:var(--bg)}td>bdi.n{white-space:nowrap}
footer{color:var(--soft);font-size:13px;border-top:1px solid var(--line);padding-top:12px;margin-top:8px;max-width:75ch}
@media (max-width:760px){.app{grid-template-columns:minmax(0,1fr)}nav{position:static;height:auto;border-inline-end:0;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:4px;align-items:center}nav h1,nav p{width:100%}nav p{margin-bottom:8px}nav button{width:auto}nav button[aria-current=page],[dir=rtl] nav button[aria-current=page]{box-shadow:inset 0 -3px 0 var(--act)}.prefs{width:100%;grid-template-columns:1fr 1fr;margin-top:8px}#rate{grid-column:1/-1}.chart{height:260px}.set{grid-template-columns:minmax(0,1fr)}.btbar input{width:96px}}
@media (prefers-reduced-motion:reduce){*{scroll-behavior:auto}}
</style></head><body><div class="app">
<nav aria-label="Sections" data-ia="nav_label"><h1 data-i="app_title">Halal Desk</h1><p id="mode">Paper trading</p><p id="banner" class="banner" role="status" data-i="banner_unrestricted" hidden>Unrestricted — not halal, paper only</p>
<button data-tab="overview" aria-current="page" data-i="tab_overview">Overview</button>
<button data-tab="backtests" data-i="tab_backtests">Backtests</button>
<button data-tab="charts" data-i="tab_charts">Charts</button>
<button data-tab="depth" data-i="tab_depth">Order book</button>
<button data-tab="quant" data-i="tab_quant">Quant metrics</button>
<button data-tab="calc" data-i="tab_calc">Calculators</button>
<button data-tab="ask" data-i="tab_ask">Assistant</button>
<button data-tab="journal" data-i="tab_journal">Journal</button>
<button data-tab="ledger" data-i="tab_ledger">Ledger &amp; Zakat</button>
<button data-tab="practice" data-i="tab_practice">Manual backtest</button>
<button data-tab="rules" data-i="tab_rules">Rulebook</button>
<button data-tab="settings" data-i="tab_settings">Settings</button>
<button data-tab="guide" data-i="tab_guide">Setup guide</button>
<div class="prefs"><label><span data-i="lang_label">Language</span><select id="lang"><option value="en" lang="en">English</option><option value="ur" lang="ur">اردو</option><option value="ar" lang="ar">العربية</option></select></label>
<label><span data-i="currency_label">Currency</span><select id="cur"><option>USD</option></select></label><div id="rate" aria-live="polite"></div></div>
</nav><main>

<section id="overview"><h2 data-i="h_account">Account</h2><p class="lede" data-i="lede_account">Refreshes every 15 seconds from the bot's state file.</p>
<div class="kpis" id="kpis"></div>
<div class="panel"><h3 data-i="h_ladder">Where trade ideas stop</h3><p class="lede" data-i="lede_ladder">Every idea passes these checks in order. A number is how many ideas each check stopped.</p><div class="ladder" id="ladder"></div></div>
<div class="panel"><h3 data-i="h_equity">Equity</h3><div class="chart" id="eq"></div><h3 style="margin-top:14px" data-i="h_drawdown">Drawdown from the last high</h3><div class="chart sm" id="dd"></div></div>
<div class="panel"><h3 data-i="h_positions">Open positions</h3><div id="positions" class="scroll"></div></div>
<div class="grid2"><div class="panel"><h3 data-i="h_by_symbol">Results by symbol</h3><div id="psym" class="scroll"></div></div>
<div class="panel"><h3 data-i="h_by_reason">How trades ended</h3><div id="preason"></div></div>
<div class="panel"><h3 data-i="h_dist">Spread of trade results</h3><div id="pdist"></div></div></div>
<div class="panel"><h3 data-i="h_closed_trades">Closed trades</h3><div id="pclosed" class="scroll"></div></div>
<div class="panel"><h3 data-i="h_events">Recent events</h3><div id="events" class="scroll"></div></div>
<div class="panel"><h3 data-i="h_kill">Kill switch</h3><p class="lede" data-i="lede_kill">Stops all new trades and closes open positions on the next step. Needs your dashboard token.</p>
<div class="toolbar"><input id="tok" class="btn tok" type="password" placeholder="Dashboard token" aria-label="Dashboard token" data-ip="token_ph" autocomplete="off">
<button class="btn danger" id="kill" data-i="btn_kill_on">Turn kill switch on</button><button class="btn" id="unkill" data-i="btn_kill_off">Turn kill switch off</button><span id="ks"></span></div></div>
</section>

<section id="backtests" hidden><h2 data-i="h_backtests">Backtests</h2><p class="lede" data-ih="lede_backtests_html">Runs saved by <code>ops.bot_backtest</code> in <code>reports/backtests</code>. A new run shows up here by itself within 20 seconds.</p>
<div class="toolbar"><label for="bsel" data-i="run_label">Run</label><select id="bsel" class="grow"></select><label class="check"><input type="checkbox" id="bfollow" checked><span data-i="follow_newest">Follow the newest run</span></label><span id="bstat" class="muted" aria-live="polite"></span></div>
<div class="kpis" id="bkpis"></div>
<div class="panel"><h3 data-i="h_equity">Equity</h3><div class="chart" id="beq"></div><h3 style="margin-top:14px" data-i="h_drawdown">Drawdown from the last high</h3><div class="chart sm" id="bdd"></div></div>
<div class="panel"><h3 data-i="h_monthly">Monthly returns</h3><div class="chart sm" id="bmon"></div><div id="byear" class="scroll" style="margin-top:12px"></div></div>
<div class="grid2"><div class="panel"><h3 data-i="h_by_symbol">Results by symbol</h3><div id="bsym" class="scroll"></div></div>
<div class="panel"><h3 data-i="h_by_reason">How trades ended</h3><div id="breason"></div></div>
<div class="panel"><h3 data-i="h_dist">Spread of trade results</h3><div id="bdist"></div></div>
<div class="panel"><h3 data-i="h_vs_hold">Against buy and hold</h3><div id="bhold"></div></div></div>
<div class="panel"><h3 data-i="h_ladder">Where trade ideas stop</h3><div class="ladder" id="bladder"></div></div>
<div class="panel"><h3 data-i="h_closed_trades">Closed trades</h3><div id="btrades" class="scroll"></div></div>
<div class="panel"><h3 data-i="h_all_runs">All runs</h3><div id="bruns" class="scroll"></div></div>
</section>

<section id="charts" hidden><h2 data-i="h_charts">Charts</h2><p class="lede" data-ih="lede_charts_html">Daily bars from the <code>data/ohlc</code> folder, with 50 and 200-day averages, Bollinger bands (20 days, 2 deviations) and RSI (14).</p>
<div class="toolbar"><label for="sym" data-i="symbol_label">Symbol</label><select id="sym"></select>
<span class="legend"><span><i style="background:#3b4ba8"></i><span data-i="legend_sma50">SMA 50</span></span><span><i style="background:#9a7622"></i><span data-i="legend_sma200">SMA 200</span></span><span><i style="background:#8a9aa3"></i><span data-i="legend_bb">Bollinger</span></span></span></div>
<div class="panel"><div class="chart" id="px" style="height:420px"></div><h3 style="margin-top:14px" data-i="h_rsi">RSI (14): above 70 stretched up, below 30 stretched down</h3><div class="chart sm" id="rsi"></div></div>
</section>

<section id="depth" hidden><h2 data-i="h_depth">Order book depth</h2><p class="lede" data-i="lede_depth">Live crypto order book from Alpaca market data. Green is buyers waiting below the price, red is sellers waiting above. A wide gap in the middle means trading costs more. Shows orders within 0.5% of the price.</p>
<div class="toolbar"><label for="dsym" data-i="pair_label">Pair</label><select id="dsym"><option>BTC/USD</option><option>ETH/USD</option></select><button class="btn" id="dref" data-i="btn_refresh">Refresh</button><span id="spread"></span></div>
<div class="panel"><svg id="book" viewBox="0 0 800 320" width="100%" role="img" aria-label="Cumulative order book depth" direction="ltr"></svg></div>
</section>

<section id="quant" hidden><h2 data-i="h_quant">Quant metrics</h2><p class="lede" data-i="lede_quant">Computed from the bot's equity curve and closed trades. Blank means not enough history yet.</p>
<div class="panel scroll"><table><thead><tr><th data-i="th_metric">Metric</th><th data-i="th_val">Value</th><th data-i="th_formula">Formula</th><th data-i="th_meaning">What it tells you</th></tr></thead><tbody id="qt"></tbody></table></div>
<div class="note" data-i="note_quant">Backtests in this project (2005 to 2026) found no signal that beats diversified holding after costs. Read these numbers as risk control, not as a forecast of profit.</div>
</section>

<section id="calc" hidden><h2 data-i="h_calc">Calculators</h2><p class="lede" data-i="lede_calc">Worked out on the server with exact decimal arithmetic. Illustrations, not forecasts.</p>
<div class="calcs" id="calcs"></div>
</section>

<section id="ask" hidden><h2 data-i="h_ask">Assistant</h2><p class="lede" data-i="lede_ask">Ask about trading, risk or halal rules. Answers come only from the project's knowledge files and cite them. It never gives buy or sell calls.</p>
<div class="panel"><form id="askf" class="toolbar">
<button type="button" class="btn mic" id="mic" aria-pressed="false"><svg width="16" height="16" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/></svg><span id="micl" data-i="btn_mic">Ask by voice</span></button>
<input id="q" class="grow" maxlength="1000" placeholder="Type your question" aria-label="Type your question" data-ip="ask_ph" dir="auto">
<button class="btn primary" type="submit" data-i="btn_ask">Ask</button><button type="button" class="btn" id="hush" hidden data-i="btn_stop_voice">Stop speaking</button></form>
<p id="nospeech" class="note" hidden data-i="no_speech">Your browser has no speech recognition, so the microphone is hidden. Type your question instead (Chrome and Edge support voice).</p>
<div id="answer" aria-live="polite" dir="auto"></div></div>
</section>

<section id="journal" hidden><h2 data-i="h_journal">Trading journal</h2><p class="lede" data-i="lede_journal">Write down why you took each trade, how you felt and what you learned. Link ledger fills to score the setup.</p>
<div class="kpis" id="jkpis"></div>
<div class="forms"><form class="panel" id="jform" novalidate><h3 data-i="h_new_entry">New entry</h3><div class="fields">
<label><span data-i="th_symbol">Symbol</span><input name="symbol" dir="ltr" autocomplete="off" maxlength="20" required></label>
<label><span data-i="f_setup">Setup</span><input name="setup" maxlength="60" dir="auto" placeholder="breakout" required></label>
<label><span data-i="f_emotion">Emotion</span><select name="emotion" id="jemo"></select></label>
<label class="check"><input type="checkbox" name="rule_followed" value="yes" checked><span data-i="f_rule_followed">I followed my rules</span></label>
<label><span data-i="f_reason">Why I took it</span><textarea name="reason" maxlength="2000" dir="auto"></textarea></label>
<label><span data-i="f_lesson">Lesson</span><textarea name="lesson" maxlength="2000" dir="auto"></textarea></label>
<label><span data-i="f_tags">Tags (comma separated)</span><input name="tags" dir="auto" autocomplete="off"></label>
<label><span data-i="f_fill_ids">Ledger fill ids (comma separated)</span><input name="fill_ids" dir="ltr" inputmode="numeric" autocomplete="off"></label>
<label><span data-i="f_screenshot">Screenshot path (optional)</span><input name="screenshot" dir="ltr" maxlength="260" autocomplete="off"></label>
<label><span data-i="token_ph">Dashboard token</span><input class="tok" type="password" autocomplete="off"></label>
</div><button class="btn primary" data-i="btn_save">Save</button><div class="out" aria-live="polite"></div></form>
<div class="panel"><h3 data-i="h_by_setup">Win rate by setup</h3><div id="jsetup" class="scroll"></div></div></div>
<div class="panel"><h3 data-i="h_entries">Entries</h3><div id="jlist" class="scroll"></div></div>
</section>

<section id="ledger" hidden><h2 data-i="h_ledger">Ledger and zakat</h2><p class="lede" data-i="lede_ledger">Every fill, fee, deposit, withdrawal and dividend, with realized profit (first in, first out), zakat and dividend purification.</p>
<div class="toolbar"><label for="lyear" data-i="f_year">Year</label><input id="lyear" type="number" min="1900" max="2200" inputmode="numeric" dir="ltr" style="width:110px"><a class="btn" id="lcsv" href="/api/ledger/export.csv" download data-i="btn_export">Export CSV</a></div>
<div class="kpis" id="lkpis"></div>
<div class="forms" id="lforms"></div>
<div class="forms"><form class="panel" id="zform" novalidate><h3 data-i="h_zakat_year">Zakat for the year</h3><p class="muted" data-i="d_zakat_year">2.5% of zakatable wealth once it reaches the nisab. Give the nisab, or the gold price per gram (nisab = 87.48 g).</p><div class="fields">
<label><span data-i="f_zakatable_wealth">Zakatable wealth</span><input name="zakatable_wealth" inputmode="decimal" dir="ltr" value="1500000"></label>
<label><span data-i="f_nisab">Nisab</span><input name="nisab" inputmode="decimal" dir="ltr"></label>
<label><span data-i="f_gold_price_per_gram">Gold price per gram</span><input name="gold_price_per_gram" inputmode="decimal" dir="ltr"></label>
</div><button class="btn primary" data-i="btn_calc">Calculate</button><div class="out" aria-live="polite"></div></form>
<div class="panel"><h3 data-i="h_purify">Dividend purification</h3><p class="muted" data-i="d_purify_fund">Dividends x the fund's non-compliant revenue share, read from financials in the paper config.</p><div id="lpur" class="scroll"></div></div></div>
<div class="panel"><h3 data-i="h_fills">Fills</h3><div id="lfills" class="scroll"></div></div>
<div class="panel"><h3 data-i="h_cash_div">Cash, dividends and payments</h3><div id="lcash" class="scroll"></div></div>
</section>

<section id="practice" hidden><h2 data-i="h_practice">Manual backtest</h2><p class="lede" data-i="lede_practice">Practise on past bars, one bar at a time. Buys are long only and need a stop and a target. Costs are charged on every buy and sell. Nothing here can place a real order.</p>
<div class="panel"><div class="btbar"><label><span data-i="symbol_label">Symbol</span><select id="btsym"></select></label>
<label><span data-i="f_cash">Practice cash</span><input id="btcash" value="10000" inputmode="decimal" dir="ltr"></label>
<label><span data-i="f_cost_bps">Cost per side (bps)</span><input id="btcost" value="10" inputmode="decimal" dir="ltr"></label>
<button class="btn primary" id="btstart" data-i="btn_start">Start</button></div></div>
<div class="kpis" id="btkpis"></div>
<div class="panel"><div class="chart" id="btc"></div>
<div class="btbar" style="margin-top:12px"><button class="btn" id="btnext" data-i="btn_next">Next bar</button><button class="btn" id="btnext5" data-i="btn_next5">Next 5 bars</button>
<label><span data-i="th_stop">Stop</span><input id="btstop" inputmode="decimal" dir="ltr"></label>
<label><span data-i="f_target">Target price</span><input id="bttarget" inputmode="decimal" dir="ltr"></label>
<label><span data-i="f_fraction">Share of cash</span><input id="btfrac" value="1" inputmode="decimal" dir="ltr"></label>
<button class="btn primary" id="btbuy" data-i="btn_buy">Buy</button><button class="btn" id="btsell" data-i="btn_sell">Sell</button></div>
<p id="btmsg" aria-live="polite"></p></div>
<div class="panel"><h3 data-i="h_trades">Practice trades</h3><div id="bttrades" class="scroll"></div></div>
</section>

<section id="rules" hidden><h2 data-i="h_rules">Rulebook</h2><p class="lede" data-i="lede_rules">Every hard rule the bot enforces, its source and the code that enforces it. Read-only: rules cannot be changed from the dashboard.</p>
<div id="rlist"></div>
</section>

<section id="settings" hidden><h2 data-i="h_settings">Settings</h2><p class="lede" data-i="lede_settings">Tune the bot within safe ranges. Locked settings are hard limits: shown for reference, never editable. Saving needs your dashboard token.</p>
<div class="toolbar"><input id="sq" class="grow" type="search" placeholder="Search settings" aria-label="Search settings" data-ip="search_ph" dir="auto">
<input class="tok btn" type="password" placeholder="Dashboard token" aria-label="Dashboard token" data-ip="token_ph" autocomplete="off"><button class="btn primary" id="ssave" data-i="btn_save">Save</button></div>
<p id="smsg" aria-live="polite"></p><div id="slist"></div>
</section>

<section id="guide" hidden><h2 data-i="h_guide">Setup guide</h2><p class="lede" data-ih="lede_guide_html">From a fresh Windows laptop to a running paper bot. Full version: <code>docs/SETUP_GUIDE.md</code>.</p>
<ol class="steps">
<li data-ih="g1_html"><b>Install Python 3.12</b> from python.org, ticking "Add to PATH".</li>
<li data-ih="g2_html"><b>Install the bot.</b> In PowerShell, in the project folder: <code>python -m venv .venv</code>, then <code>.venv\\Scripts\\pip install -e ".[dev,ml]"</code>.</li>
<li data-ih="g3_html"><b>Check it works:</b> <code>.venv\\Scripts\\python -m pytest -q</code> should end with "passed".</li>
<li data-ih="g4_html"><b>Get Alpaca paper keys.</b> Sign up at alpaca.markets, open the Paper dashboard, generate keys. Turn on "no shorting" in the paper account settings.</li>
<li data-ih="g5_html"><b>Choose a config.</b> Copy <code>examples\\paper_core.json</code> (Shariah ETFs) to <code>paper_core.json</code>. Add each fund's screening ratios under <code>financials</code>; without them the Shariah check blocks the fund.</li>
<li data-ih="g6_html"><b>Set your keys</b> for this window: <code>$env:APCA_API_KEY_ID="..."</code> and <code>$env:APCA_API_SECRET_KEY="..."</code>.</li>
<li data-ih="g7_html"><b>Run one step:</b> <code>.venv\\Scripts\\python -m quant_os_core.ops.run_paper --config paper_core.json --once</code>. Schedule it daily after the US close with Task Scheduler.</li>
<li data-ih="g8_html"><b>Open this dashboard:</b> set <code>$env:QUANT_OS_DASHBOARD_TOKEN</code> to a long random string, then run <code>.venv\\Scripts\\python -m quant_os_core.ops.dashboard --state state\\core.db --data data\\ohlc</code>.</li>
</ol>
<div class="note" data-i="note_guide">Paper only. Live trading stays locked behind the two-key interlock. Futures, margin and short selling stay blocked except in the unrestricted paper mode.</div>
</section>
<footer data-i="disclaimer">Educational paper-trading tool, not financial or religious advice. Ask a qualified scholar about zakat and purification for your own case.</footer>
</main></div>
<script>
const $=id=>document.getElementById(id);const LC=window.LightweightCharts;
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const N=v=>`<bdi class="n">${esc(v)}</bdi>`;
const pct=x=>x==null||isNaN(x)?"\\u2013":(x*100).toFixed(1)+"%";const num=x=>x==null||x===""||isNaN(x)?"\\u2013":Number(x).toFixed(2);
const store={get:k=>{try{return localStorage.getItem(k)}catch(e){return null}},set:(k,v)=>{try{localStorage.setItem(k,v)}catch(e){}}};
const EN={kpi_mode:"Mode",mode_halal:"Halal",mode_conventional:"Conventional (not halal)",mode_unrestricted:"Unrestricted (not halal)",kpi_cautious_mean:"Cautious mean trade",kpi_fees_paid:"Fees paid",tip_cautious:"spread and slippage taken off both fills; judge the strategy on this"};
let I={lang:"en",dir:"ltr",speech:"en-US",strings:{}};const t=(k,v)=>{let s=I.strings[k]??EN[k]??k;for(const n in v||{})s=s.split("{"+n+"}").join(v[n]);return s};
const GATES=["plan","edge","sizing","cost_guard","shariah","protections","governor","council","risk"];
const charts={};let last=null,FX=null,cur=store.get("qos.cur")||"PKR";
function locale(){return {en:"en-US",ur:"ur-PK",ar:"ar-SA"}[I.lang]+"-u-nu-latn"}
function money(usd){if(usd==null)return"\\u2013";let code="USD",v=usd;if(FX&&cur!=="USD"&&FX.rates[cur]){code=cur;v=usd*Number(FX.rates[cur])}
 try{return new Intl.NumberFormat("en-US",{style:"currency",currency:code,minimumFractionDigits:0,maximumFractionDigits:code==="BTC"?8:Math.abs(v)>=100000?0:2}).format(v).replace(/\\u00a0/g," ")}catch(e){return code+" "+v.toFixed(2)}}
function group(s){if(s==null)return"\\u2013";if(s===true)return t("yes");if(s===false)return t("no");const[a,b]=String(s).split(".");return a.replace(/\\B(?=(\\d{3})+(?!\\d))/g,",")+(b!=null?"."+b:"")}
const made={};
function mk(id,h){if(!LC)return null;const el=$(id);if(made[id]){made[id].ro.disconnect();made[id].c.remove();delete made[id]}el.innerHTML="";const c=LC.createChart(el,{height:h||el.clientHeight,layout:{background:{color:"transparent"},textColor:css("--soft"),fontFamily:"Public Sans"},grid:{vertLines:{color:css("--line")},horzLines:{color:css("--line")}},rightPriceScale:{borderColor:css("--line")},timeScale:{borderColor:css("--line")}});const ro=new ResizeObserver(()=>c.applyOptions({width:el.clientWidth}));ro.observe(el);made[id]={c,ro};return c}
function noLib(id){$(id).innerHTML=`<p class="empty">${esc(t("no_lib"))}</p>`}
const day=iso=>iso.slice(0,10);
function dedupe(rows){const m=new Map();rows.forEach(r=>m.set(r.time,r));return [...m.values()]}
function state(s){last=s;
 $("mode").textContent=s.kill_switch?t("mode_kill"):t("mode_paper");
 const m=s.metrics||{};const eq=s.equity.length?s.equity[s.equity.length-1][1]:null;
 const tone=x=>x==null?"":x>=0?"pos":"neg";
 $("banner").hidden=s.shariah_mode!=="unrestricted";const md=s.shariah_mode==="unrestricted"||s.shariah_mode==="conventional"?s.shariah_mode:"halal";const k=[["kpi_mode",t("mode_"+md),md==="halal"?"pos":"neg"],["kpi_equity",money(eq),""],["kpi_total_return",pct(m.total_return),tone(m.total_return)],["kpi_worst_drop",pct(s.max_drawdown),"neg"],["kpi_sharpe",num(m.sharpe),""],["kpi_win_rate",pct(s.win_rate),""],["kpi_cautious_mean",pct(s.cautious_mean_trade),tone(s.cautious_mean_trade),"tip_cautious"],["kpi_fees_paid",s.fees_paid==null?"\\u2013":money(Number(s.fees_paid)),""],["kpi_open_positions",String(s.positions.length),""]];
 $("kpis").innerHTML=k.map(([l,v,c,tip])=>`<div class="kpi"${tip?` title="${esc(t(tip))}"`:""}><b class="${c}">${N(v)}</b><span>${esc(t(l))}</span>${tip?`<small class="tip">${esc(t(tip))}</small>`:""}</div>`).join("");
 const b=s.blocked_by||{};$("ladder").innerHTML=GATES.filter(g=>g in b||["shariah","risk","protections"].includes(g)).map(g=>`<div class="rung ${b[g]?"hit":""}"><strong>${N(b[g]||0)}</strong><small>${esc(t("gate_"+g))}</small></div>`).join("");
 if(LC&&s.equity.length>1){charts.eq=charts.eq||mk("eq");charts.dd=charts.dd||mk("dd");
  if(!charts.eqs){charts.eqs=charts.eq.addAreaSeries({lineColor:css("--act"),topColor:"rgba(59,75,168,.25)",bottomColor:"rgba(59,75,168,0)"});charts.dds=charts.dd.addAreaSeries({lineColor:css("--down"),topColor:"rgba(180,68,46,0)",bottomColor:"rgba(180,68,46,.3)",invertFilledArea:true})}
  charts.eqs.setData(dedupe(s.equity.map(([t,v])=>({time:day(t),value:v}))));charts.dds.setData(dedupe(s.equity.map(([t],i)=>({time:day(t),value:s.drawdown[i]*100}))));
 }else if(!s.equity.length){$("eq").innerHTML=`<p class="empty">${esc(t("empty_equity"))}</p>`}else if(!LC)noLib("eq");
 const th=ks=>ks.map(x=>`<th>${esc(t(x))}</th>`).join("");
 $("positions").innerHTML=s.positions.length?`<table><thead><tr>${th(["th_symbol","th_side","th_quantity","th_entry","th_stop","th_value","th_since"])}</tr></thead><tbody>${s.positions.map(p=>`<tr><td>${N(p.symbol)}</td><td>${esc(t(p.direction==="short"?"side_short":"side_long"))}<br><small class="muted">${esc(t(p.extreme_kind==="low"?"extreme_low":"extreme_high"))} ${N(p.extreme)}</small></td><td>${N(p.quantity)}</td><td>${N(p.entry)}</td><td>${N(p.stop)}</td><td>${N(money(Number(p.quantity)*Number(p.entry)))}</td><td>${N(day(p.since))}</td></tr>`).join("")}</tbody></table>`:`<p class="empty">${esc(t("empty_positions"))}</p>`;
 breakdown(s.breakdown,"psym","preason","pdist");$("pclosed").innerHTML=tradeTable(s.closed||[]);
 $("events").innerHTML=s.events.length?`<table><tbody>${s.events.slice(0,12).map(e=>`<tr><td>${N(String(e.time||"").slice(0,16))}</td><td>${esc(e.level)}</td><td dir="auto">${esc(e.message)}</td></tr>`).join("")}</tbody></table>`:`<p class="empty">${esc(t("empty_events"))}</p>`;
 $("qt").innerHTML=Object.entries(s.formulas||{}).map(([n,[f,why]])=>{const v=m[n];const pc=["total_return","cagr","volatility","max_drawdown","win_rate","expectancy"].includes(n);return `<tr><td>${esc(I.strings["m_"+n]||n.replace("_"," "))}</td><td>${N(pc?pct(v):num(v))}</td><td><code>${esc(f)}</code></td><td>${esc(I.strings["w_"+n]||why)}</td></tr>`}).join("");
}
async function refresh(){try{state(await (await fetch("/api/state")).json())}catch(e){$("mode").textContent=t("mode_error")}}
async function loadSymbols(){let s=[];try{const r=await fetch("/api/symbols");if(r.ok)s=await r.json()}catch(e){}$("sym").innerHTML=s.map(x=>`<option>${esc(x)}</option>`).join("")||`<option disabled>${esc(t("no_csv"))}</option>`;if(s.length){$("sym").value=s.includes("SPUS")?"SPUS":s[0];drawBars()}}
async function drawBars(){if(!LC){noLib("px");return}let d;try{const r=await fetch("/api/bars?symbol="+encodeURIComponent($("sym").value));if(!r.ok)return;d=(await r.json()).bars}catch(e){return}
 const c=mk("px",420),cr=mk("rsi",140);const cs=c.addCandlestickSeries({upColor:css("--up"),downColor:css("--down"),borderVisible:false,wickUpColor:css("--up"),wickDownColor:css("--down")});cs.setData(d.map(b=>({time:b.time,open:b.open,high:b.high,low:b.low,close:b.close})));
 const line=(k,col,w)=>{const s=c.addLineSeries({color:col,lineWidth:w,priceLineVisible:false,lastValueVisible:false});s.setData(d.filter(b=>b[k]!=null).map(b=>({time:b.time,value:b[k]})))};
 line("sma50","#3b4ba8",2);line("sma200","#9a7622",2);line("bb_upper","#8a9aa3",1);line("bb_lower","#8a9aa3",1);
 const rs=cr.addLineSeries({color:css("--act"),lineWidth:1.5,priceLineVisible:false});rs.setData(d.filter(b=>b.rsi!=null).map(b=>({time:b.time,value:b.rsi})));
 [70,30].forEach(v=>rs.createPriceLine({price:v,color:css("--soft"),lineStyle:2,lineWidth:1,axisLabelVisible:true}));c.timeScale().fitContent();cr.timeScale().fitContent()}
async function drawBook(){const svg=$("book");$("spread").textContent=t("loading");
 let r,d;try{r=await fetch("/api/depth?symbol="+encodeURIComponent($("dsym").value));d=await r.json()}catch(e){$("spread").textContent=t("book_unavailable");svg.innerHTML="";return}
 if(!r.ok){$("spread").textContent=d.error||t("book_unavailable");svg.innerHTML="";return}
 const all=[...d.bids,...d.asks];if(!all.length){$("spread").textContent=t("book_empty");return}
 const px=all.map(p=>p[0]),qty=all.map(p=>p[1]);const x0=Math.min(...px),x1=Math.max(...px),q1=Math.max(...qty);
 const X=p=>40+(p-x0)/(x1-x0||1)*740,Y=q=>290-q/q1*260;
 const path=(side,col)=>{if(!side.length)return"";const pts=side.map(([p,q])=>`${X(p)},${Y(q)}`);const base=`${X(side[side.length-1][0])},290 ${X(side[0][0])},290`;return `<polygon points="${pts.join(" ")} ${base}" fill="${col}" fill-opacity=".25" stroke="${col}" stroke-width="2"/>`};
 svg.innerHTML=`<line x1="40" y1="290" x2="780" y2="290" stroke="${css("--line")}"/>${path(d.bids,css("--up"))}${path(d.asks,css("--down"))}<text x="40" y="310" fill="${css("--soft")}" font-size="12">${x0.toFixed(2)}</text><text x="780" y="310" fill="${css("--soft")}" font-size="12" text-anchor="end">${x1.toFixed(2)}</text><text x="40" y="20" fill="${css("--soft")}" font-size="12">${esc(t("cum_size"))} ${q1.toFixed(3)}</text>`;
 $("spread").textContent=d.spread==null?"":t("spread_fmt",{spread:d.spread.toFixed(2),bps:d.spread_bps.toFixed(1)})}
document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>{document.querySelectorAll("nav button").forEach(x=>x.removeAttribute("aria-current"));b.setAttribute("aria-current","page");document.querySelectorAll("main section").forEach(s=>s.hidden=s.id!==b.dataset.tab);if(b.dataset.tab==="depth")drawBook();if(b.dataset.tab==="charts"&&!$("sym").options.length)loadSymbols()});
$("sym").onchange=drawBars;$("dsym").onchange=drawBook;$("dref").onclick=drawBook;
async function kill(on){try{const r=await fetch("/api/kill",{method:"POST",headers:{"Authorization":"Bearer "+$("tok").value,"Content-Type":"application/json"},body:JSON.stringify({on,reason:"dashboard"})});$("ks").textContent=r.ok?(on?t("ks_on"):t("ks_off")):(r.status===401?t("ks_wrong"):t("mode_error"))}catch(e){$("ks").textContent=t("mode_error")}refresh()}
$("kill").onclick=()=>kill(true);$("unkill").onclick=()=>kill(false);

/* ---- currency ---- */
function rateLine(){const el=$("rate");if(!FX){el.textContent=t("rate_unavailable");return}
 if(cur==="USD"||!FX.rates[cur]){el.textContent="";return}
 const when=new Date(FX.as_of).toLocaleString(locale(),{dateStyle:"medium",timeStyle:"short"});
 el.innerHTML=esc(t("rate_time",{rate:"\\u2068"+group(Number(FX.rates[cur]).toFixed(cur==="BTC"?8:2))+" "+cur+"\\u2069",time:when}))+(FX.stale?" ("+esc(t("rate_stale"))+")":"")}
async function loadFx(){try{const r=await fetch("/api/fx?base=USD");if(!r.ok)throw 0;FX=await r.json();
 const codes=Object.keys(FX.rates);$("cur").innerHTML=codes.map(c=>`<option>${esc(c)}</option>`).join("");if(!codes.includes(cur))cur="USD";$("cur").value=cur;
 document.querySelectorAll("select.cur").forEach(s=>{const v=s.value;s.innerHTML=$("cur").innerHTML;s.value=codes.includes(v)?v:s.dataset.def})}
 catch(e){FX=null;cur="USD";$("cur").value="USD"}rateLine();if(last)state(last)}
$("cur").onchange=()=>{cur=$("cur").value;store.set("qos.cur",cur);rateLine();if(last)state(last)};

/* ---- calculators ---- */
const CALCS=[
 {id:"position_size",t:"c_position",f:[["equity","f_equity","10000"],["risk_pct","f_risk_pct","1"],["entry","f_entry","50"],["stop","f_stop","47.5"]]},
 {id:"reward_risk",t:"c_rr",f:[["entry","f_entry","50"],["stop","f_stop","47.5"],["target","f_target","57.5"]]},
 {id:"compound",t:"c_compound",f:[["start","f_start","100000"],["monthly_deposit","f_monthly_deposit","10000"],["annual_return_pct","f_annual_return_pct","8"],["years","f_years","10"]]},
 {id:"goal",t:"c_goal",f:[["target","f_target_amount","5000000"],["years","f_years","10"],["annual_return_pct","f_annual_return_pct","8"],["start","f_start","0"]]},
 {id:"drawdown",t:"c_drawdown",f:[["drop_pct","f_drop_pct","25"]]},
 {id:"dca",t:"c_dca",f:[["buys","f_buys","10000@100, 10000@80, 10000@125"]]},
 {id:"cost",t:"c_cost",f:[["turnover","f_turnover","200000"],["round_trip_bps","f_round_trip_bps","20"],["equity","f_equity_opt","100000"]]},
 {id:"zakat",t:"c_zakat",f:[["zakatable_wealth","f_zakatable_wealth","1500000"],["nisab","f_nisab",""],["gold_price_per_gram","f_gold_price_per_gram",""]]},
 {id:"purification",t:"c_purify",f:[["dividends","f_dividends","12000"],["non_compliant_pct","f_non_compliant_pct","3"]]},
 {id:"fx",t:"c_fx",f:[["amount","f_amount","100"],["from","f_from","USD","cur"],["to","f_to","PKR","cur"]]}];
const DESC={position_size:"d_position",reward_risk:"d_rr",compound:"d_compound",goal:"d_goal",drawdown:"d_drawdown",dca:"d_dca",cost:"d_cost",zakat:"d_zakat",purification:"d_purify",fx:"d_fx"};
const results={};
$("calcs").innerHTML=CALCS.map(c=>`<form class="panel" data-calc="${c.id}" novalidate><h3 data-i="${c.t}">${esc(c.t)}</h3><p data-i="${DESC[c.id]}"></p><div class="fields">${c.f.map(([k,l,v,kind])=>`<label><span data-i="${l}"></span>${kind==="cur"?`<select name="${k}" class="cur" data-def="${v}"><option>${v}</option></select>`:`<input name="${k}" value="${esc(v)}" ${k==="buys"?'dir="ltr"':'inputmode="decimal" dir="ltr"'} autocomplete="off">`}</label>`).join("")}</div><button class="btn primary" data-i="btn_calc">Calculate</button><div class="out" aria-live="polite"></div></form>`).join("");
function renderOut(id){const f=document.querySelector(`[data-calc="${id}"]`),o=f.querySelector(".out"),r=results[id];if(!r){o.innerHTML="";return}
 if(r.error){o.innerHTML=`<p class="err">${esc(t("calc_error"))}: ${esc(r.error)}</p>`;return}
 const skip=["table","as_of","stale","amount","from","to"];
 let h=`<table><tbody>${Object.entries(r).filter(([k])=>!skip.includes(k)).map(([k,v])=>`<tr><td>${esc(t("r_"+k))}</td><td>${N(group(v))}${k==="converted"?" "+esc(r.to):""}</td></tr>`).join("")}</tbody></table>`;
 if(r.table)h+=`<div class="scroll"><table><thead><tr>${["th_year","th_deposited","th_balance","th_growth"].map(x=>`<th>${esc(t(x))}</th>`).join("")}</tr></thead><tbody>${r.table.map(y=>`<tr><td>${N(y.year)}</td><td>${N(group(y.deposited))}</td><td>${N(group(y.balance))}</td><td>${N(group(y.growth))}</td></tr>`).join("")}</tbody></table></div>`;
 o.innerHTML=h}
document.querySelectorAll("[data-calc]").forEach(f=>f.onsubmit=async e=>{e.preventDefault();const id=f.dataset.calc;const body=Object.fromEntries(new FormData(f));
 try{const r=id==="fx"?await fetch("/api/fx/convert?"+new URLSearchParams(body)):await fetch("/api/calc/"+id,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const d=await r.json();results[id]=r.ok?d:{error:d.error||r.status}}catch(err){results[id]={error:String(err)}}renderOut(id)});

/* ---- assistant ---- */
const SR=window.SpeechRecognition||window.webkitSpeechRecognition;let rec=null;
if(!SR){$("mic").hidden=true;$("nospeech").hidden=false}
function listening(on){$("mic").setAttribute("aria-pressed",on);$("micl").textContent=t(on?"btn_listening":"btn_mic")}
$("mic").onclick=()=>{if(rec){rec.stop();return}rec=new SR();rec.lang=I.speech;rec.interimResults=false;rec.maxAlternatives=1;
 rec.onresult=e=>{$("q").value=e.results[0][0].transcript;ask()};rec.onerror=()=>{$("answer").textContent=t("mic_denied")};rec.onend=()=>{rec=null;listening(false)};listening(true);try{rec.start()}catch(e){rec=null;listening(false)}};
function speak(text){if(!("speechSynthesis" in window))return;speechSynthesis.cancel();const arabic=/[\\u0600-\\u06FF]/.test(text);const lang=arabic?I.speech:"en-US";
 const u=new SpeechSynthesisUtterance(text.replace(/\\[\\d+\\]/g,"").slice(0,900));u.lang=lang;const v=speechSynthesis.getVoices().find(x=>x.lang&&x.lang.toLowerCase().startsWith(lang.slice(0,2)));if(v)u.voice=v;
 u.onend=()=>{$("hush").hidden=true};$("hush").hidden=false;speechSynthesis.speak(u)}
$("hush").onclick=()=>{if("speechSynthesis" in window)speechSynthesis.cancel();$("hush").hidden=true};
async function ask(){const q=$("q").value.trim();if(!q)return;const a=$("answer");a.textContent=t("thinking");
 try{const r=await fetch("/api/ask",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({question:q,lang:I.lang})});const d=await r.json();
  if(!r.ok){a.textContent=d.error||t("ask_error");return}
  a.innerHTML=esc(d.answer)+(d.sources&&d.sources.length?`<ul aria-label="${esc(t("ask_sources"))}">${d.sources.map(s=>`<li dir="auto">${esc(s)}</li>`).join("")}</ul>`:"");speak(d.answer)}
 catch(e){a.textContent=t("ask_error")}}
$("askf").onsubmit=e=>{e.preventDefault();ask()};

/* ---- shared helpers for the journal, ledger, practice, rulebook and settings tabs ---- */
const tokv=()=>{for(const el of document.querySelectorAll("input.tok"))if(el.value)return el.value;return""};
function syncTok(){document.querySelectorAll("input.tok").forEach(el=>{if(el.dataset.sync)return;el.dataset.sync="1";el.addEventListener("input",()=>document.querySelectorAll("input.tok").forEach(o=>{if(o!==el)o.value=el.value}))})}
async function post(path,body,auth){const h={"Content-Type":"application/json"};if(auth)h.Authorization="Bearer "+tokv();
 const r=await fetch(path,{method:"POST",headers:h,body:JSON.stringify(body)});let d={};try{d=await r.json()}catch(e){}
 if(r.status===401)throw new Error(t("ks_wrong"));if(!r.ok){const e=new Error(d.error||String(r.status));e.errors=d.errors;throw e}return d}
const tbl=(heads,rows)=>`<table><thead><tr>${heads.map(h=>`<th>${esc(t(h))}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table>`;
const kpi=items=>items.map(([l,v,c])=>`<div class="kpi"><b class="${c||""}">${N(v)}</b><span>${esc(t(l))}</span></div>`).join("");
const sign=v=>v==null?"":Number(v)>0?"pos":Number(v)<0?"neg":"";
const say=(el,text,bad)=>{el.innerHTML=`<p class="${bad?"err":"ok"}">${esc(text)}</p>`};
const ts=v=>String(v||"").slice(0,16).replace("T"," ");

/* ---- journal ---- */
const EMOS=["calm","confident","fearful","greedy","impatient","frustrated","unsure"];let jdata=null;
function drawJournal(){const sel=$("jemo"),keep=sel.value;sel.innerHTML=EMOS.map(e=>`<option value="${e}">${esc(t("em_"+e))}</option>`).join("");if(keep)sel.value=keep;if(!jdata)return;const st=jdata.stats,list=jdata.entries;
 $("jkpis").innerHTML=kpi([["kpi_entries",String(st.entries)],["kpi_adherence",pct(st.rule_adherence)]]);
 const su=Object.entries(st.by_setup||{});
 $("jsetup").innerHTML=su.length?tbl(["f_setup","kpi_entries","th_closed","kpi_win_rate"],su.map(([k,v])=>`<tr><td dir="auto">${esc(k)}</td><td>${N(v.entries)}</td><td>${N(v.closed)}</td><td>${N(pct(v.win_rate))}</td></tr>`)):`<p class="empty">${esc(t("empty_journal"))}</p>`;
 $("jlist").innerHTML=list.length?tbl(["th_time","th_symbol","f_setup","f_emotion","th_rules_ok","f_reason","f_lesson","f_tags","th_fills"],list.map(e=>`<tr><td>${N(day(e.time))}</td><td>${N(e.symbol)}</td><td dir="auto">${esc(e.setup)}</td><td>${esc(t("em_"+e.emotion))}</td><td>${esc(e.rule_followed?t("yes"):t("no"))}</td><td dir="auto">${esc(e.reason)}</td><td dir="auto">${esc(e.lesson)}</td><td dir="auto">${esc(e.tags.join(", "))}</td><td>${N(e.fill_ids.join(", "))}</td></tr>`)):`<p class="empty">${esc(t("empty_journal"))}</p>`}
async function loadJournal(){try{const r=await fetch("/api/journal");if(r.ok){jdata=await r.json();drawJournal()}}catch(e){}}
$("jform").onsubmit=async e=>{e.preventDefault();const f=e.target,o=f.querySelector(".out");const b=Object.fromEntries(new FormData(f));b.rule_followed=f.rule_followed.checked;
 try{await post("/api/journal",b,true);say(o,t("saved"));f.reason.value="";f.lesson.value="";loadJournal()}catch(err){say(o,err.message,true)}};

/* ---- ledger ---- */
const LFORMS=[
 {id:"fill",t:"h_add_fill",f:[["symbol","th_symbol","SPUS"],["side","f_side","buy",["buy","sell"]],["quantity","th_quantity",""],["price","f_price",""],["fee","f_fee","0"],["currency","f_currency","USD"],["time","f_time",""]]},
 {id:"cash",t:"h_add_cash",f:[["kind","f_kind","deposit",["deposit","withdrawal"]],["amount","f_amount",""],["currency","f_currency","USD"],["time","f_time",""]]},
 {id:"dividend",t:"h_add_dividend",f:[["symbol","th_symbol","SPUS"],["amount","f_amount",""],["currency","f_currency","USD"],["time","f_time",""]]},
 {id:"payment",t:"h_add_payment",f:[["kind","f_kind","zakat",["zakat","purification"]],["year","f_year",""],["amount","f_amount",""],["symbol","f_symbol_opt",""],["currency","f_currency","USD"]]}];
const yearNow=String(new Date().getUTCFullYear());$("lyear").value=yearNow;
const NUMS=["quantity","price","fee","amount","year"];
$("lforms").innerHTML=LFORMS.map(c=>`<form class="panel" data-lform="${c.id}" novalidate><h3 data-i="${c.t}"></h3><div class="fields">${c.f.map(([k,l,v,opts])=>`<label><span data-i="${l}"></span>${opts?`<select name="${k}">${opts.map(x=>`<option value="${x}" data-i="o_${x}">${x}</option>`).join("")}</select>`:`<input name="${k}" value="${esc(k==="year"?yearNow:v)}" dir="ltr"${NUMS.includes(k)?' inputmode="decimal"':""}${k==="time"?' placeholder="2026-11-22T10:00:00+05:00"':""} autocomplete="off">`}</label>`).join("")}<label><span data-i="token_ph"></span><input class="tok" type="password" autocomplete="off"></label></div><button class="btn primary" data-i="btn_save">Save</button><div class="out" aria-live="polite"></div></form>`).join("");
syncTok();
document.querySelectorAll("[data-lform]").forEach(f=>f.onsubmit=async e=>{e.preventDefault();const o=f.querySelector(".out");const b=Object.fromEntries(new FormData(f));
 try{const d=await post("/api/ledger/"+f.dataset.lform,b,true);say(o,t("saved_id",{id:d.id}));loadLedger()}catch(err){say(o,err.message,true)}});
let ldata=null;
function drawLedger(){const d=ldata;if(!d)return;const p=d.pnl,pu=d.purification;
 $("lkpis").innerHTML=kpi([["kpi_realized",group(p.total),sign(p.total)],["kpi_fees",group(p.fees)],["kpi_deposits",group(d.deposits)],["kpi_withdrawals",group(d.withdrawals)],["kpi_purify_due",group(pu.outstanding)],["kpi_zakat_paid",group(d.zakat_paid)]]);
 $("lpur").innerHTML=pu.funds.length?tbl(["th_symbol","th_dividends","th_ratio","th_purify","th_paid","th_outstanding"],pu.funds.map(f=>`<tr><td>${N(f.symbol)}</td><td>${N(group(f.dividends))}</td><td>${f.ratio==null?esc(t("no_ratio")):N((Number(f.ratio)*100).toFixed(3)+"%")}</td><td>${N(group(f.purify))}</td><td>${N(group(f.paid))}</td><td>${N(group(f.outstanding))}</td></tr>`)):`<p class="empty">${esc(t("empty_dividends"))}</p>`;
 $("lfills").innerHTML=d.fills.length?tbl(["th_id","th_time","th_symbol","f_side","th_quantity","f_price","f_fee","f_currency"],d.fills.map(f=>`<tr><td>${N(f.id)}</td><td>${N(ts(f.time))}</td><td>${N(f.symbol)}</td><td>${esc(t("o_"+f.side))}</td><td>${N(f.quantity)}</td><td>${N(f.price)}</td><td>${N(f.fee)}</td><td>${N(f.currency)}</td></tr>`)):`<p class="empty">${esc(t("empty_fills"))}</p>`;
 const rows=[...d.cash.map(c=>[c.time,t("o_"+c.kind),"",c.amount,c.currency]),...d.dividends.map(v=>[v.time,t("o_dividend"),v.symbol,v.amount,v.currency]),...d.payments.map(v=>[v.time,t("o_"+v.kind)+" "+v.year,v.symbol,v.amount,v.currency])].sort((a,b)=>a[0]<b[0]?1:-1);
 $("lcash").innerHTML=rows.length?tbl(["th_time","f_kind","th_symbol","f_amount","f_currency"],rows.map(r=>`<tr><td>${N(ts(r[0]))}</td><td>${esc(r[1])}</td><td>${N(r[2])}</td><td>${N(group(r[3]))}</td><td>${N(r[4])}</td></tr>`)):`<p class="empty">${esc(t("empty_cash"))}</p>`}
async function loadLedger(){try{const r=await fetch("/api/ledger?year="+encodeURIComponent($("lyear").value||yearNow));if(r.ok){ldata=await r.json();drawLedger()}}catch(e){}}
$("lyear").onchange=loadLedger;
$("zform").onsubmit=async e=>{e.preventDefault();const f=e.target,o=f.querySelector(".out");const b=Object.fromEntries(new FormData(f));b.year=$("lyear").value||yearNow;
 try{const d=await post("/api/ledger/zakat",b,false);o.innerHTML=`<table><tbody>${["nisab","above_nisab","due","paid","outstanding"].map(k=>`<tr><td>${esc(t("r_"+k))}</td><td>${N(group(d[k]))}</td></tr>`).join("")}</tbody></table>`}catch(err){say(o,err.message,true)}};

/* ---- manual backtest ---- */
let bt=null;
async function btSymbols(){try{const s=await (await fetch("/api/symbols")).json();$("btsym").innerHTML=s.map(x=>`<option>${esc(x)}</option>`).join("")||`<option disabled>${esc(t("no_csv"))}</option>`;if(s.includes("SPUS"))$("btsym").value="SPUS"}catch(e){}}
function drawBt(){const el=$("btc");if(!bt){el.innerHTML=`<p class="empty">${esc(t("empty_practice"))}</p>`;$("btkpis").innerHTML="";$("bttrades").innerHTML="";return}const s=bt.stats;
 $("btkpis").innerHTML=kpi([["kpi_price",bt.price],["kpi_cash",group(bt.cash)],["kpi_equity",group(s.equity)],["kpi_total_return",s.return_pct+"%",sign(s.return_pct)],["kpi_worst_drop",s.max_drawdown_pct+"%","neg"],["kpi_trades",String(s.trades)],["kpi_win_rate",s.win_rate==null?"\u2013":pct(Number(s.win_rate))],["kpi_avg_r",s.avg_r==null?"\u2013":s.avg_r],["kpi_costs",group(s.costs)],["kpi_left",String(bt.remaining)]]);
 if(LC){const c=mk("btc",320);const cs=c.addCandlestickSeries({upColor:css("--up"),downColor:css("--down"),borderVisible:false,wickUpColor:css("--up"),wickDownColor:css("--down")});cs.setData(dedupe(bt.bars.map(b=>({time:b.time,open:+b.open,high:+b.high,low:+b.low,close:+b.close}))));
  if(bt.position){[["stop","--down","th_stop"],["target","--up","f_target"],["entry","--act","th_entry"]].forEach(([k,col,lab])=>cs.createPriceLine({price:+bt.position[k],color:css(col),lineWidth:1,lineStyle:2,axisLabelVisible:true,title:t(lab)}))}c.timeScale().fitContent()}else noLib("btc");
 $("btmsg").textContent=bt.position?t("bt_holding",{qty:bt.position.quantity,entry:bt.position.entry,stop:bt.position.stop,target:bt.position.target}):(bt.finished?t("bt_done"):"");
 $("bttrades").innerHTML=bt.trades.length?tbl(["th_opened","th_closed_at","th_quantity","th_entry","th_exit","th_reason","th_pnl","th_r"],bt.trades.slice().reverse().map(x=>`<tr><td>${N(x.opened)}</td><td>${N(x.closed)}</td><td>${N(x.quantity)}</td><td>${N(x.entry)}</td><td>${N(x.exit)}</td><td>${esc(t("bt_"+x.reason))}</td><td class="${sign(x.pnl)}">${N(x.pnl)}</td><td>${N(x.r??"\u2013")}</td></tr>`)):`<p class="empty">${esc(t("empty_trades"))}</p>`}
async function btDo(path,body){try{bt=await post(path,body,false);drawBt()}catch(err){$("btmsg").innerHTML=`<span class="err">${esc(err.message)}</span>`}}
$("btstart").onclick=()=>btDo("/api/bt/start",{symbol:$("btsym").value,cash:$("btcash").value,cost_bps:$("btcost").value});
$("btnext").onclick=()=>bt&&btDo("/api/bt/next",{session:bt.session,steps:1});$("btnext5").onclick=()=>bt&&btDo("/api/bt/next",{session:bt.session,steps:5});
$("btbuy").onclick=()=>bt&&btDo("/api/bt/buy",{session:bt.session,stop:$("btstop").value,target:$("bttarget").value,fraction:$("btfrac").value});
$("btsell").onclick=()=>bt&&btDo("/api/bt/sell",{session:bt.session});

/* ---- rulebook (read-only) ---- */
let rdata=null;const LOCK=`<svg width="14" height="14" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>`;
function drawRules(){if(!rdata)return;const g={};rdata.rules.forEach(r=>(g[r.group]=g[r.group]||[]).push(r));
 $("rlist").innerHTML=Object.entries(g).map(([k,rs])=>`<div class="panel"><h3>${esc(t("rg_"+k))}</h3>${rs.map(r=>`<div class="rule"><b>${N(r.id)}</b> <span class="lock">${LOCK}${esc(t("read_only"))}</span><p dir="auto">${esc(r.text[I.lang]||r.text.en)}</p><div class="muted">${esc(t("th_source"))}: <span dir="ltr">${esc(r.sources.join("; "))}</span></div><div class="muted">${esc(t("th_enforced"))}: ${r.enforced_by.map(e=>`<code title="${esc(e.file)}">${esc(e.ref)}</code>`).join(" ")}</div></div>`).join("")}</div>`).join("")}
async function loadRules(){try{const r=await fetch("/api/rulebook?lang="+encodeURIComponent(I.lang));if(r.ok){rdata=await r.json();drawRules()}}catch(e){}}

/* ---- settings ---- */
let sdata=null;const sdirty={};
function ctl(s){const v=s.key in sdirty?sdirty[s.key]:s.value;const dis=s.locked?" disabled":"";const id=esc("s_"+s.key),key=esc(s.key);
 if(s.kind==="bool")return `<label class="check"><input type="checkbox" id="${id}" data-k="${key}"${v?" checked":""}${dis}><span>${esc(v?t("on"):t("off"))}</span></label>`;
 if(s.kind==="choice")return `<select id="${id}" data-k="${key}"${dis}>${s.choices.map(c=>`<option value="${esc(c)}"${c===v?" selected":""}>${esc(I.strings["o_"+c]||c)}</option>`).join("")}</select>`;
 if(s.kind==="multi")return `<div class="multi">${s.choices.map(c=>`<label><input type="checkbox" data-k="${key}" data-c="${esc(c)}"${v.includes(c)?" checked":""}${dis}>${esc(I.strings["o_"+c]||c)}</label>`).join("")}</div>`;
 if(s.kind==="list")return `<div dir="ltr">${v.map(x=>`<code>${esc(x)}</code>`).join(" ")}</div>`;
 const range=s.min!=null?`<span class="muted">${esc(t("range_fmt",{min:s.min,max:s.max}))}${s.unit?" "+esc(s.unit):""}</span>`:"";
 return `<input id="${id}" data-k="${key}" value="${esc(v)}" dir="ltr"${s.kind==="text"?"":' inputmode="decimal"'} autocomplete="off"${dis}>${range}`}
function drawSettings(){if(!sdata)return;const q=$("sq").value.trim().toLowerCase();
 $("slist").innerHTML=sdata.groups.map(g=>{const rows=sdata.settings.filter(s=>s.group===g&&(!q||[s.key,s.description,I.strings["s_"+s.key]||"",s.lock_reason].join(" ").toLowerCase().includes(q)));
  if(!rows.length)return"";return `<div class="panel"><h3>${esc(t("sg_"+g))}</h3>${rows.map(s=>`<div class="set${s.locked?" locked":""}"><div><label for="s_${esc(s.key)}"><b>${esc(I.strings["s_"+s.key]||s.key)}</b></label><p dir="ltr">${esc(s.description)}</p>${s.locked?`<p class="lock">${LOCK}${esc(t("locked"))}: <span dir="ltr">${esc(s.lock_reason)}</span></p>`:""}<p class="muted"><code>${esc(s.key)}</code> \u00b7 ${esc(t("default_fmt",{v:Array.isArray(s.default)?s.default.join(", "):String(s.default)}))}</p></div><div class="ctl">${ctl(s)}<span class="err" id="se_${esc(s.key)}"></span></div></div>`).join("")}</div>`}).join("")||`<p class="empty">${esc(t("no_match"))}</p>`;
 document.querySelectorAll("#slist [data-k]").forEach(el=>el.onchange=()=>{const k=el.dataset.k;const s=sdata.settings.find(x=>x.key===k);
  if(s.kind==="bool")sdirty[k]=el.checked;else if(s.kind==="multi")sdirty[k]=[...document.querySelectorAll(`#slist [data-k="${k}"]:checked`)].map(x=>x.dataset.c);else sdirty[k]=el.value;$("smsg").textContent=t("unsaved")})}
async function loadSettings(){try{const r=await fetch("/api/settings");if(r.ok){sdata=await r.json();drawSettings()}}catch(e){}}
$("sq").oninput=drawSettings;
$("ssave").onclick=async()=>{document.querySelectorAll("[id^=se_]").forEach(x=>x.textContent="");if(!Object.keys(sdirty).length){$("smsg").textContent=t("nothing_changed");return}
 try{sdata=await post("/api/settings",sdirty,true);Object.keys(sdirty).forEach(k=>delete sdirty[k]);$("smsg").innerHTML=`<span class="ok">${esc(t("saved"))}</span>`;drawSettings()}
 catch(err){$("smsg").innerHTML=`<span class="err">${esc(err.message)}</span>`;Object.entries(err.errors||{}).forEach(([k,v])=>{const el=$("se_"+k);if(el)el.textContent=v})}};
const LOADERS={journal:loadJournal,ledger:loadLedger,practice:()=>{if(!$("btsym").options.length)btSymbols();drawBt()},rules:loadRules,settings:loadSettings};
document.querySelectorAll("nav button").forEach(b=>b.addEventListener("click",()=>{const f=LOADERS[b.dataset.tab];if(f)f()}));

/* ---- backtests and trade breakdowns ---- */
const P=v=>{const x=parseFloat(String(v??"").replace("%",""));return isNaN(x)?null:x};
const toneP=v=>{const x=P(v);return x==null?"":x>=0?"pos":"neg"};
const xr=r=>I.strings["xr_"+r]||String(r||"").replace(/_/g," ");
function barRows(items){const max=Math.max(0,...items.map(i=>Math.abs(i[1])))||1;
 return `<div class="bars">${items.map(([l,v,txt,tn])=>`<div class="brow"><span dir="auto">${esc(l)}</span><span class="btrack"><span class="bfill ${tn||""}" style="width:${(Math.abs(v)/max*100).toFixed(1)}%"></span></span>${N(txt)}</div>`).join("")}</div>`}
const edge=(lo,hi)=>lo==null?"< "+hi+"%":hi==null?"\u2265 "+lo+"%":lo+"% \u2026 "+hi+"%";
function breakdown(b,sym,reason,dist){const none=`<p class="empty">${esc(t("empty_closed"))}</p>`;
 if(!b||!b.trades){[sym,reason,dist].forEach(id=>$(id).innerHTML=none);return}
 $(sym).innerHTML=tbl(["th_symbol","kpi_trades","kpi_win_rate","th_pnl","th_mean_return"],b.by_symbol.map(r=>`<tr><td>${N(r.symbol)}</td><td>${N(r.trades)}</td><td>${N(pct(r.win_rate))}</td><td class="${sign(r.pnl)}">${N(money(Number(r.pnl)))}</td><td class="${sign(r.mean_return)}">${N(pct(r.mean_return))}</td></tr>`));
 $(reason).innerHTML=barRows(Object.entries(b.by_reason).map(([k,n])=>[xr(k),n,String(n),k==="stop_loss"?"neg":k==="take_profit"?"pos":""]));
 $(dist).innerHTML=barRows(b.distribution.map(d=>[edge(d.lo,d.hi),d.count,String(d.count),d.hi!=null&&d.hi<=0?"neg":"pos"]))+`<p class="muted">${esc(t("dist_fmt",{wins:b.wins,losses:b.losses,avg_win:pct(b.avg_win),avg_loss:pct(b.avg_loss),net:money(Number(b.net_pnl))}))}</p>`}
function tradeTable(rows){if(!rows.length)return `<p class="empty">${esc(t("empty_closed"))}</p>`;
 return tbl(["th_closed_at","th_symbol","th_quantity","th_entry","th_exit","th_reason","th_return","th_pnl"],rows.map(x=>{const pl=[x.quantity,x.entry_price,x.exit_price].some(v=>v==null||v==="")?NaN:Number(x.quantity)*(Number(x.exit_price)-Number(x.entry_price))-Number(x.fees||0);
  return `<tr><td>${N(ts(x.exit_time))}</td><td>${N(x.symbol)}</td><td>${N(x.quantity)}</td><td>${N(num(x.entry_price))}</td><td>${N(num(x.exit_price))}</td><td>${esc(xr(x.exit_reason))}</td><td class="${sign(x.profit_ratio)}">${N(pct(Number(x.profit_ratio)))}</td><td class="${isNaN(pl)?"":sign(pl)}">${N(isNaN(pl)?"\u2013":money(pl))}</td></tr>`}))}
let bruns=[],bsel=null,bdata=null;
const runLabel=r=>`${ts(r.run_at)} \u00b7 ${r.strategy} \u00b7 $${r.cash} \u00b7 ${r.total_return}`;
function drawRuns(){$("bruns").innerHTML=bruns.length?tbl(["th_run","th_strategy","kpi_mode","th_cash","th_period","kpi_total_return","kpi_cagr","kpi_worst_drop","kpi_trades","kpi_win_rate"],bruns.slice(0,150).map(r=>`<tr${r.id===bsel?' aria-current="true"':""}><td><button class="link" data-run="${esc(r.id)}">${N(ts(r.run_at))}</button></td><td>${N(r.strategy)}</td><td>${esc(t(r.shariah_mode==="unrestricted"?"mode_unrestricted":r.shariah_mode==="conventional"?"mode_conventional":"mode_halal"))}</td><td>${N(money(Number(r.cash)))}</td><td>${N(r.start+" \u2192 "+r.end)}</td><td class="${toneP(r.total_return)}">${N(r.total_return)}</td><td class="${toneP(r.cagr)}">${N(r.cagr)}</td><td class="neg">${N(r.max_drawdown)}</td><td>${N(r.closed_trades)}</td><td>${N(r.win_rate)}</td></tr>`)):`<p class="empty">${esc(t("empty_runs"))}</p>`;
 document.querySelectorAll("#bruns [data-run]").forEach(b=>b.onclick=()=>{$("bfollow").checked=false;$("bsel").value=b.dataset.run;loadRun(b.dataset.run)})}
function fitB(){const go=()=>["beq","bdd","bmon"].forEach(id=>{if(made[id])made[id].c.timeScale().fitContent()});go();requestAnimationFrame(go);setTimeout(go,250)}
function drop(id){if(made[id]){made[id].ro.disconnect();made[id].c.remove();delete made[id]}}
function drawRun(){const d=bdata,ids=["beq","bdd","bmon"];
 if(!d){$("bkpis").innerHTML="";ids.forEach(id=>{drop(id);$(id).innerHTML=`<p class="empty">${esc(t(bruns.length?"loading":"empty_runs"))}</p>`});["byear","bhold","bladder","btrades"].forEach(id=>$(id).innerHTML="");breakdown(null,"bsym","breason","bdist");return}
 const s=d.summary,m=d.metrics||{},bd=d.breakdown||{};
 $("bkpis").innerHTML=kpi([["kpi_final_equity",money(Number(s.final_equity))],["kpi_total_return",s.total_return,toneP(s.total_return)],["kpi_cagr",s.cagr,toneP(s.cagr)],["kpi_worst_drop",pct(m.max_drawdown),"neg"],["kpi_sharpe",num(m.sharpe)],["kpi_sortino",num(m.sortino)],["kpi_trades",String(s.closed_trades)],["kpi_win_rate",s.win_rate],["kpi_cautious_mean",s.cautious_mean_trade,toneP(s.cautious_mean_trade)],["kpi_profit_factor",num(bd.profit_factor)],["kpi_fees_paid",money(Number(bd.fees))],["th_period",s.start+" \u2192 "+s.end]]);
 if(LC&&d.equity.length>1){const ce=mk("beq"),cd=mk("bdd"),cm=mk("bmon");[ce,cd,cm].forEach(c=>c.applyOptions({timeScale:{minBarSpacing:0.01}}));
  ce.addAreaSeries({lineColor:css("--act"),topColor:"rgba(59,75,168,.25)",bottomColor:"rgba(59,75,168,0)"}).setData(dedupe(d.equity.map(([t,v])=>({time:t,value:v}))));
  cd.addAreaSeries({lineColor:css("--down"),topColor:"rgba(180,68,46,0)",bottomColor:"rgba(180,68,46,.3)",invertFilledArea:true}).setData(dedupe(d.equity.map(([t],i)=>({time:t,value:d.drawdown[i]*100}))));
  cm.addHistogramSeries({priceFormat:{type:"percent"},priceLineVisible:false}).setData(dedupe(d.monthly.map(r=>{const v=Number(r.return)*100;return {time:r.period+"-01",value:v,color:v>=0?css("--up"):css("--down")}})));
  fitB()}
 else{ids.forEach(id=>{drop(id);$(id).innerHTML=`<p class="empty">${esc(t(LC?"empty_equity":"no_lib"))}</p>`})}
 $("byear").innerHTML=d.yearly.length?tbl(["th_year","kpi_total_return","th_end_equity"],d.yearly.map(y=>`<tr><td>${N(y.period)}</td><td class="${sign(y.return)}">${N(pct(Number(y.return)))}</td><td>${N(money(Number(y.equity)))}</td></tr>`)):"";
 breakdown(bd,"bsym","breason","bdist");
 const hold=[[t("this_bot"),P(s.total_return)??0,s.total_return,""],...Object.entries(s.buy_and_hold||{}).map(([k,v])=>[k,P(v)??0,v,toneP(v)])];
 $("bhold").innerHTML=hold.length>1?barRows(hold)+`<p class="muted">${esc(t("hold_note"))}</p>`:`<p class="empty">${esc(t("empty_hold"))}</p>`;
 const b=s.blocked||{};$("bladder").innerHTML=Object.keys(b).length?GATES.filter(g=>g in b).concat(Object.keys(b).filter(g=>!GATES.includes(g))).map(g=>`<div class="rung hit"><strong>${N(b[g])}</strong><small>${esc(I.strings["gate_"+g]||g)}</small></div>`).join(""):`<p class="empty">${esc(t("empty_blocked"))}</p>`;
 $("btrades").innerHTML=tradeTable(d.trades)+(d.trades_total>d.trades.length?`<p class="muted">${esc(t("trades_shown",{shown:d.trades.length,total:d.trades_total}))}</p>`:"")}
async function loadRun(id){bsel=id;drawRuns();let d=null;try{const r=await fetch("/api/backtests/run?id="+encodeURIComponent(id));if(r.ok)d=await r.json();else $("bstat").textContent=t("bt_unavailable")}catch(e){$("bstat").textContent=t("bt_unavailable")}
 if(id!==bsel)return;bdata=d;drawRun()}
async function loadRuns(){try{const r=await fetch("/api/backtests");if(!r.ok)throw 0;bruns=await r.json()}catch(e){$("bstat").textContent=t("bt_unavailable");return}
 const keep=$("bsel").value;$("bsel").innerHTML=bruns.length?bruns.map(x=>`<option value="${esc(x.id)}">${esc(runLabel(x))}</option>`).join(""):`<option value="">${esc(t("empty_runs"))}</option>`;
 const want=bruns.length?($("bfollow").checked||!bruns.some(x=>x.id===keep)?bruns[0].id:keep):null;if(want)$("bsel").value=want;
 $("bstat").textContent=t("updated_at",{time:new Date().toLocaleTimeString(locale())});
 if(!want){bsel=null;bdata=null;drawRuns();drawRun()}else if(want!==bsel||!bdata||!bdata.equity.length)await loadRun(want);else drawRuns()}
$("bsel").onchange=()=>{if(!$("bsel").value)return;$("bfollow").checked=false;loadRun($("bsel").value)};
$("bfollow").onchange=()=>{if($("bfollow").checked)loadRuns()};
LOADERS.backtests=()=>loadRuns().then(()=>{if(bdata){drawRuns();drawRun()}});setInterval(()=>{if(!$("backtests").hidden)loadRuns()},20000);

/* ---- language ---- */
function apply(){const h=document.documentElement;h.lang=I.lang;h.dir=I.dir;document.title=t("app_title");
 document.querySelectorAll("[data-i]").forEach(el=>{if(I.strings[el.dataset.i]!=null)el.textContent=I.strings[el.dataset.i]});
 document.querySelectorAll("[data-ih]").forEach(el=>{if(I.strings[el.dataset.ih]!=null)el.innerHTML=I.strings[el.dataset.ih]});
 document.querySelectorAll("[data-ip]").forEach(el=>{el.placeholder=t(el.dataset.ip);el.setAttribute("aria-label",t(el.dataset.ip))});
 document.querySelectorAll("[data-ia]").forEach(el=>el.setAttribute("aria-label",t(el.dataset.ia)));
 listening(!!rec);rateLine();Object.keys(results).forEach(renderOut);if(last)state(last);
 drawJournal();drawLedger();drawBt();if(rdata)loadRules();drawSettings();if(bsel&&!$("backtests").hidden){drawRuns();drawRun()}}
async function setLang(code){try{const r=await fetch("/api/i18n?lang="+encodeURIComponent(code));if(r.ok)I=await r.json()}catch(e){}
 $("lang").value=I.lang;store.set("qos.lang",I.lang);apply()}
$("lang").onchange=()=>setLang($("lang").value);
setLang(store.get("qos.lang")||"en").then(()=>{refresh();loadFx()});setInterval(refresh,15000);setInterval(loadFx,3600000);
</script></body></html>"""
