"""Vector / Hybrid / Hybrid+Rerank 비교 → rerank_compare.html

- 질문당 평균 검색 시간 (모델 워밍업 후, 질문마다 REPEAT회 반복 평균)
- 질문마다 세 전략 Top-5 나란히 + 순위 변화(↑↓)
    Hybrid 열: Vector Top-20 순위 대비 / Rerank 열: Hybrid Top-20 순위(=리랭커 입력 순서) 대비
- 리랭커 1위 점수 분포 (약관 내 / 약관 외 질문)

실행: ./venv/bin/python rerank_compare.py
"""
import json
import statistics
import time

from search import (BASE, RERANK_MODEL, RERANK_POOL, bm25_search, get_bm25, get_collection, get_model,
                    get_reranker, hybrid_search, retrieve, vector_search)

K = 5
REPEAT = 5
OUT = BASE / "rerank_compare.html"
STRATEGIES = [
    ("vector", "Vector", lambda q: vector_search(q, K)),
    ("hybrid", "Hybrid (RRF)", lambda q: hybrid_search(q, K)),
    ("rerank", "Hybrid + Rerank", lambda q: retrieve(q, K)),
]


def timed(fn, q):
    ts = []
    for _ in range(REPEAT):
        t0 = time.perf_counter()
        res = fn(q)
        ts.append((time.perf_counter() - t0) * 1000)
    return res, statistics.mean(ts)


def main():
    # 워밍업: 모델·인덱스 로딩을 시간 측정에서 제외
    get_model(); get_collection(); get_bm25(); get_reranker()
    retrieve("워밍업 질문", K)

    qs = json.loads((BASE / "test_questions.json").read_text(encoding="utf-8"))
    rows, times = [], {k: [] for k, _, _ in STRATEGIES}
    for q in qs:
        text = q["question"]
        vec_rank = {r["chunk_id"]: i for i, r in enumerate(vector_search(text, RERANK_POOL), 1)}
        hyb_rank = {r["chunk_id"]: i for i, r in enumerate(hybrid_search(text, RERANK_POOL), 1)}
        bm_rank = {r["chunk_id"]: i for i, r in enumerate(bm25_search(text, RERANK_POOL), 1)}
        row = {**q, "results": {}, "ms": {}}
        for key, _, fn in STRATEGIES:
            res, ms = timed(fn, text)
            times[key].append(ms)
            row["ms"][key] = round(ms, 1)
            base = {"hybrid": vec_rank, "rerank": hyb_rank}.get(key)
            for i, r in enumerate(res, 1):
                r["prev"] = base.get(r["chunk_id"]) if base else None  # 이전 단계 순위 (None = Top-20 밖)
                r["v"], r["b"], r["h"] = vec_rank.get(r["chunk_id"]), bm_rank.get(r["chunk_id"]), hyb_rank.get(r["chunk_id"])
            row["results"][key] = res
        row["top1"] = row["results"]["rerank"][0]["score"] if row["results"]["rerank"] else None
        rows.append(row)
        print(f'{q["id"]} rerank top1 {row["top1"]:+.3f}  ' +
              "  ".join(f"{k} {row['ms'][k]:.0f}ms" for k in row["ms"]))

    summary = [{"key": k, "label": l, "avg_ms": round(statistics.mean(times[k]), 1),
                "min_ms": round(min(times[k]), 1), "max_ms": round(max(times[k]), 1)} for k, l, _ in STRATEGIES]
    for s in summary:
        print(f"[{s['label']}] 평균 {s['avg_ms']}ms")
    data = {"k": K, "repeat": REPEAT, "pool": RERANK_POOL, "model": RERANK_MODEL,
            "strategies": [(k, l) for k, l, _ in STRATEGIES], "summary": summary, "questions": rows}
    OUT.write_text(HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")),
                   encoding="utf-8")
    print(f"저장: {OUT}")


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>리랭킹 비교 — Vector · Hybrid · Hybrid+Rerank</title>
<style>
:root{color-scheme:light;--bg:#f6f6f4;--surface-1:#fff;--text-primary:#191919;--text-secondary:#666;--line:#e2e1dc;--grid:#ececea;
  --series-1:#257de0;--series-2:#f47230;--up:#008a17;--down:#ec4647}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#111;--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--line:#333;--grid:#2a2a2a;
  --series-1:#338ced;--series-2:#e76624;--up:#0aac23;--down:#eb6263}}
*{box-sizing:border-box}
body{margin:0;font:14px/1.5 -apple-system,"Apple SD Gothic Neo",system-ui,sans-serif;background:var(--bg);color:var(--text-primary)}
header{padding:12px 16px;border-bottom:1px solid var(--line);background:var(--surface-1)}
h1{font-size:16px;margin:0}
h2{font-size:14px;margin:0 0 8px}
.sub{font-size:12px;color:var(--text-secondary)}
.top{display:grid;grid-template-columns:minmax(320px,1fr) 1.4fr;gap:12px;padding:12px 16px}
.panel{background:var(--surface-1);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}
th{font-weight:600;color:var(--text-secondary);font-size:12px}
.tbar{display:inline-block;height:8px;border-radius:0 4px 4px 0;background:var(--series-1);vertical-align:middle;margin-right:6px}
.legend{display:flex;gap:14px;font-size:12px;color:var(--text-secondary);margin-bottom:4px}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;vertical-align:-1px;margin-right:4px}
#chart{position:relative}
#chart svg{display:block;width:100%;height:auto;overflow:visible}
.tip{position:absolute;pointer-events:none;background:var(--surface-1);border:1px solid var(--line);border-radius:6px;padding:6px 8px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.12);display:none;max-width:280px}
nav{display:flex;gap:4px;flex-wrap:wrap;padding:0 16px 8px}
nav a{font-size:12px;padding:2px 8px;border:1px solid var(--line);border-radius:999px;color:inherit;text-decoration:none;background:var(--surface-1)}
nav a.out{border-style:dashed}
section.q{padding:12px 16px 16px;border-top:1px solid var(--line)}
.qh{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap;margin-bottom:8px}
.qh h3{font-size:15px;margin:0}
.badge{font-size:11px;padding:1px 7px;border-radius:999px;border:1px solid var(--line)}
.badge.out{border-style:dashed}
.cols{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.col h4{font-size:12px;margin:0 0 6px;color:var(--text-secondary);display:flex;justify-content:space-between}
.card{background:var(--surface-1);border:1px solid var(--line);border-radius:6px;margin-bottom:6px}
.card .m{display:flex;gap:5px;flex-wrap:wrap;align-items:center;padding:4px 8px;font-size:11px;border-bottom:1px solid var(--line)}
.tag{padding:0 5px;border-radius:4px;border:1px solid var(--line);font-variant-numeric:tabular-nums}
.tag.id{font-weight:700}
.mv{font-weight:700;font-variant-numeric:tabular-nums}
.mv.up{color:var(--up)} .mv.down{color:var(--down)} .mv.same{color:var(--text-secondary)} .mv.new{color:var(--up)}
.none{color:var(--text-secondary);font-style:italic}
pre{white-space:pre-wrap;word-break:break-word;font:11.5px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:6px 8px;max-height:8.5em;overflow:auto}
.card.hl{outline:2px solid var(--series-1);outline-offset:-1px}
</style></head><body>
<header><h1>리랭킹 비교 — Vector · Hybrid(RRF) · Hybrid + Rerank</h1>
<div class="sub" id="meta"></div></header>
<div class="top">
  <div class="panel"><h2>질문당 평균 검색 시간</h2><table id="sum"></table>
    <div class="sub" style="margin-top:6px">모델·인덱스 로딩 제외(워밍업 후 측정), CPU</div></div>
  <div class="panel"><h2>리랭커 1위 점수 분포 (질문별)</h2>
    <div class="legend"><span><span class="dot" style="background:var(--series-1)"></span>약관 내 질문</span><span><span class="dot" style="background:var(--series-2)"></span>약관에 없는 질문</span></div>
    <div id="chart"><div class="tip" id="tip"></div></div>
    <div class="sub">점수 = cross-encoder 로짓 (0 기준선 오른쪽일수록 관련성 높음). 점에 마우스를 올리면 1위 청크가 보입니다.</div></div>
</div>
<nav id="nav"></nav>
<div id="body"></div>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
$('meta').textContent = `Top-${D.k} · 리랭커 ${D.model} (CPU) · 후보 = Hybrid Top-${D.pool} · 시간은 질문마다 ${D.repeat}회 반복 평균`;

// 요약표
const maxMs = Math.max(...D.summary.map(s => s.avg_ms));
$('sum').innerHTML = '<tr><th>전략</th><th style="text-align:left">평균</th><th>최소</th><th>최대</th></tr>' +
  D.summary.map(s => `<tr><td>${esc(s.label)}</td><td style="text-align:left"><span class="tbar" style="width:${Math.max(2, s.avg_ms/maxMs*140)}px"></span>${s.avg_ms} ms</td><td>${s.min_ms}</td><td>${s.max_ms}</td></tr>`).join('');

// 분포 차트: 가로 strip, 점 = 질문
(function(){
  const pts = D.questions.filter(q => q.top1 !== null);
  const W = 640, H = 150, L = 16, R = 16, Y0 = 70;
  const vals = pts.map(q => q.top1);
  const lo = Math.floor(Math.min(0, ...vals)) - 1, hi = Math.ceil(Math.max(...vals)) + 1;
  const x = v => L + (v - lo) / (hi - lo) * (W - L - R);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="질문별 리랭커 1위 점수 분포">`;
  for (let t = lo; t <= hi; t++) {
    s += `<line x1="${x(t)}" x2="${x(t)}" y1="24" y2="${Y0+30}" stroke="var(--grid)" stroke-width="1"/>`;
    s += `<text x="${x(t)}" y="${Y0+46}" font-size="11" text-anchor="middle" fill="var(--text-secondary)">${t}</text>`;
  }
  s += `<line x1="${x(0)}" x2="${x(0)}" y1="20" y2="${Y0+30}" stroke="var(--text-secondary)" stroke-width="1" stroke-dasharray="3 3"/>`;
  s += `<line x1="${L}" x2="${W-R}" y1="${Y0}" y2="${Y0}" stroke="var(--line)" stroke-width="1"/>`;
  // 겹치는 라벨은 위아래로 엇갈리게
  const sorted = [...pts].sort((a,b) => a.top1 - b.top1);
  let lastX = -1e9, flip = 0;
  sorted.forEach(q => {
    const cx = x(q.top1);
    flip = (cx - lastX < 34) ? 1 - flip : 0; lastX = cx;
    const ly = flip ? Y0 + 24 : Y0 - 14;
    const c = q.in_policy ? 'var(--series-1)' : 'var(--series-2)';
    s += `<g class="pt" data-id="${q.id}"><circle cx="${cx}" cy="${Y0}" r="14" fill="transparent"/>`+
         `<circle cx="${cx}" cy="${Y0}" r="6" fill="${c}" stroke="var(--surface-1)" stroke-width="2"/>`+
         `<text x="${cx}" y="${ly}" font-size="11" text-anchor="middle" fill="var(--text-primary)">${q.id}</text></g>`;
  });
  s += '</svg>';
  $('chart').insertAdjacentHTML('afterbegin', s);
  const tip = $('tip');
  $('chart').querySelectorAll('.pt').forEach(g => {
    const q = D.questions.find(z => z.id === g.dataset.id), r = q.results.rerank[0];
    g.style.cursor = 'pointer';
    g.onmouseenter = e => { tip.style.display = 'block';
      tip.innerHTML = `<b>${q.id}</b> ${esc(q.question)}<br>1위 점수 <b>${q.top1.toFixed(3)}</b> · ${q.in_policy?'약관 내':'약관 외'}<br>${esc(r.chunk_id)} · p.${r.page} · ${esc(r.clause||'조항 없음')}`; };
    g.onmousemove = e => { const b = $('chart').getBoundingClientRect();
      tip.style.left = Math.min(e.clientX - b.left + 12, b.width - 290) + 'px'; tip.style.top = (e.clientY - b.top + 12) + 'px'; };
    g.onmouseleave = () => tip.style.display = 'none';
    g.onclick = () => location.hash = q.id;
  });
})();

$('nav').innerHTML = D.questions.map(q => `<a href="#${q.id}" class="${q.in_policy?'':'out'}">${q.id}</a>`).join('');

function move(key, r, i){
  if (key === 'vector') return '';
  const from = key === 'hybrid' ? 'V' : 'H';
  if (r.prev == null) return `<span class="mv new" title="이전 단계 Top-20 밖에서 진입">NEW</span>`;
  const d = r.prev - i;
  if (d > 0) return `<span class="mv up" title="${from}#${r.prev} → #${i}">↑${d}</span>`;
  if (d < 0) return `<span class="mv down" title="${from}#${r.prev} → #${i}">↓${-d}</span>`;
  return `<span class="mv same" title="${from}#${r.prev} → #${i}">=</span>`;
}

$('body').innerHTML = D.questions.map(q => {
  const cols = D.strategies.map(([key,label]) => {
    const rs = q.results[key];
    const note = {vector:'', hybrid:'변화: Vector 순위 대비', rerank:'변화: Hybrid 순위 대비'}[key];
    const cards = rs.map((r,i) => `<div class="card" data-cid="${esc(r.chunk_id)}"><div class="m">
      <span class="tag">#${i+1}</span>${move(key,r,i+1)}<span class="tag id">${esc(r.chunk_id)}</span>
      <span class="tag">${key==='vector'?'cos ':key==='hybrid'?'RRF ':'CE '}${r.score}</span>
      <span class="tag">p.${r.page}</span>${r.clause?`<span class="tag">${esc(r.clause)}</span>`:'<span class="tag none">조항 없음</span>'}
      ${key!=='vector'?`<span class="tag" title="Vector·BM25·Hybrid Top-20 순위">V#${r.v??'–'} B#${r.b??'–'}${key==='rerank'?` H#${r.h??'–'}`:''}</span>`:''}
      </div><pre>${esc(r.text)}</pre></div>`).join('');
    return `<div class="col"><h4><span>${esc(label)} <span style="font-weight:400">${note}</span></span><span>${q.ms[key]} ms</span></h4>${cards}</div>`;
  }).join('');
  return `<section class="q" id="${q.id}"><div class="qh"><h3>${q.id}. ${esc(q.question)}</h3>
    <span class="badge ${q.in_policy?'':'out'}">${q.in_policy?'약관 내 질문':'약관에 없는 질문'}</span>
    <span class="sub">리랭커 1위 점수 ${q.top1?.toFixed(3)}</span></div><div class="cols">${cols}</div></section>`;
}).join('');

// 같은 청크 hover 시 세 열에서 함께 강조
document.querySelectorAll('section.q').forEach(sec => sec.querySelectorAll('.card').forEach(c => {
  c.onmouseenter = () => sec.querySelectorAll(`.card[data-cid="${c.dataset.cid}"]`).forEach(x => x.classList.add('hl'));
  c.onmouseleave = () => sec.querySelectorAll('.card.hl').forEach(x => x.classList.remove('hl'));
}));
</script></body></html>
"""

if __name__ == "__main__":
    main()
