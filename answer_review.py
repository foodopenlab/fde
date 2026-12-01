"""test_questions.json에 answer()로 답하고 answer_review.html로 저장

실행: ./venv/bin/python answer_review.py
"""
import json
import time

from answer import HOLD_ANSWER, MODEL, RULES, SCORE_THRESHOLD, answer
from search import BASE, RERANK_MODEL

OUT = BASE / "answer_review.html"


def main():
    qs = json.loads((BASE / "test_questions.json").read_text(encoding="utf-8"))
    rows = []
    for q in qs:
        t0 = time.perf_counter()
        r = answer(q["question"])
        sec = time.perf_counter() - t0
        rows.append({**q, **r, "sec": round(sec, 2)})
        checks = [c["quote_check"] for c in r["citations"]]
        print(f'{q["id"]} {r["status"]:8} {sec:5.1f}s  cites={len(r["citations"])} {checks}  {r["answer"][:50]!r}')
    data = {"model": MODEL, "reranker": RERANK_MODEL, "threshold": SCORE_THRESHOLD,
            "hold": HOLD_ANSWER, "rules": RULES, "rows": rows}
    OUT.write_text(HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")),
                   encoding="utf-8")
    print(f"저장: {OUT}")


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>약관 근거 답변 검토</title>
<style>
:root{--bg:#f6f6f4;--panel:#fff;--ink:#191919;--mute:#666;--line:#e2e1dc;--acc:#257de0;--ok:#008a17;--warn:#b07800;--bad:#d13438;--hold:#7a5cc8}
@media (prefers-color-scheme:dark){:root{--bg:#111;--panel:#1b1b1a;--ink:#efefef;--mute:#9c9c9c;--line:#333;--acc:#338ced;--ok:#0aac23;--warn:#d2a020;--bad:#eb6263;--hold:#9887ef}}
*{box-sizing:border-box}
body{margin:0;font:14px/1.6 -apple-system,"Apple SD Gothic Neo",system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:12px 20px;border-bottom:1px solid var(--line);background:var(--panel)}
h1{font-size:16px;margin:0}
.sub{font-size:12px;color:var(--mute)}
.wrap{max-width:1180px;margin:0 auto;padding:14px 20px 40px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin-bottom:12px}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.stat b{display:block;font-size:22px;font-variant-numeric:tabular-nums}
details.rules{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 12px;margin-bottom:14px;font-size:13px}
details.rules ol{margin:6px 0 2px;padding-left:20px}
table.mx{border-collapse:collapse;font-size:13px;margin-top:4px}
table.mx td,table.mx th{border:1px solid var(--line);padding:3px 10px;text-align:center;font-variant-numeric:tabular-nums}
.q{background:var(--panel);border:1px solid var(--line);border-radius:10px;margin-bottom:14px;overflow:hidden}
.qh{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:10px 14px;border-bottom:1px solid var(--line)}
.qh h2{font-size:15px;margin:0;flex:1;min-width:240px}
.pill{font-size:11px;padding:1px 8px;border-radius:999px;border:1px solid var(--line);white-space:nowrap}
.pill.ans{color:var(--ok);border-color:var(--ok)} .pill.held{color:var(--hold);border-color:var(--hold)}
.pill.good{background:var(--ok);color:#fff;border-color:var(--ok)} .pill.badj{background:var(--bad);color:#fff;border-color:var(--bad)}
.body{padding:12px 14px}
.answer{font-size:14.5px;margin:0 0 10px;white-space:pre-wrap}
.answer.held{color:var(--hold);font-weight:600}
.ref{display:inline-block;font-size:11px;font-weight:700;color:#fff;background:var(--acc);border-radius:4px;padding:0 4px;margin:0 1px;cursor:help;vertical-align:1px}
.reason{font-size:12px;color:var(--mute);margin-bottom:8px}
table.cit{border-collapse:collapse;width:100%;font-size:12.5px}
table.cit th,table.cit td{border-top:1px solid var(--line);padding:6px 8px;vertical-align:top;text-align:left}
table.cit th{font-size:11.5px;color:var(--mute);font-weight:600}
.chk{font-weight:700;white-space:nowrap}
.chk.exact{color:var(--ok)} .chk.ignore_space{color:var(--ok)} .chk.other_chunk{color:var(--warn)} .chk.not_found,.chk.empty{color:var(--bad)}
.meta.mismatch,.meta.bad_number{color:var(--warn)}
details.ret{margin-top:10px;font-size:12.5px}
details.ret summary{cursor:pointer;color:var(--mute)}
.chunk{border:1px solid var(--line);border-radius:6px;margin-top:6px}
.chunk.drop{opacity:.45;border-style:dashed}
.chunk .m{display:flex;gap:6px;flex-wrap:wrap;padding:3px 8px;border-bottom:1px solid var(--line);font-size:11px}
.tag{padding:0 5px;border:1px solid var(--line);border-radius:4px;font-variant-numeric:tabular-nums}
pre{white-space:pre-wrap;word-break:break-word;font:11.5px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:6px 8px}
mark{background:rgba(37,125,224,.2);color:inherit;border-radius:2px}
</style></head><body>
<header><h1>약관 근거 답변 검토</h1><div class="sub" id="meta"></div></header>
<div class="wrap">
  <div class="stats" id="stats"></div>
  <details class="rules"><summary>시스템 프롬프트 RULES · 판정 기준</summary><ol id="rules"></ol>
    <div class="sub" style="margin-top:6px">quote 검사: <b class="chk exact">exact</b> 해당 번호 청크에 글자 그대로 있음 · <b class="chk ignore_space">ignore_space</b> 공백 차이만 · <b class="chk other_chunk">other_chunk</b> 다른 번호 청크에 있음 · <b class="chk not_found">not_found</b> 어느 청크에도 없음 &nbsp;|&nbsp; 쪽/조항 검사: 해당 번호 청크의 쪽·조 번호와 일치 여부</div></details>
  <div id="list"></div>
</div>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const nows = s => s.replace(/\s+/g, '');
$('meta').textContent = `답변 모델 ${D.model} · 검색 retrieve() = Hybrid(RRF) 20 → ${D.reranker} Top-5 · 리랭커 점수 threshold ${D.threshold} · 보류 답변 "${D.hold}"`;
$('rules').innerHTML = D.rules.map(r => `<li>${esc(r)}</li>`).join('');

// 요약
const R = D.rows;
const cits = R.flatMap(r => r.citations);
const okQ = cits.filter(c => c.quote_check === 'exact' || c.quote_check === 'ignore_space').length;
const okM = cits.filter(c => c.meta_check === 'ok').length;
const judge = r => (r.in_policy && r.status === 'answered') || (!r.in_policy && r.status === 'held');
const avgSec = (R.reduce((a,r)=>a+r.sec,0)/R.length).toFixed(1);
const cell = (ip, st) => R.filter(r => r.in_policy === ip && r.status === st).length;
$('stats').innerHTML = `
  <div class="stat"><span class="sub">기대대로 처리 (약관 내→답변, 약관 외→보류)</span><b>${R.filter(judge).length} / ${R.length}</b></div>
  <div class="stat"><span class="sub">quote 검사 통과 (exact·공백차이)</span><b>${okQ} / ${cits.length}</b></div>
  <div class="stat"><span class="sub">인용 쪽·조항 일치</span><b>${okM} / ${cits.length}</b></div>
  <div class="stat"><span class="sub">질문당 평균 시간 (검색+LLM)</span><b>${avgSec}s</b></div>
  <div class="stat"><span class="sub">약관 내/외 × 답변/보류</span>
    <table class="mx"><tr><th></th><th>답변</th><th>보류</th></tr>
    <tr><th>약관 내</th><td>${cell(true,'answered')}</td><td>${cell(true,'held')}</td></tr>
    <tr><th>약관 외</th><td>${cell(false,'answered')}</td><td>${cell(false,'held')}</td></tr></table></div>`;

function highlight(text, quotes){
  // 청크 본문에서 quote 위치 표시 (공백 무시 매칭)
  let html = esc(text);
  for (const q of quotes){
    const t = q.trim(); if (!t) continue;
    const i = text.indexOf(t);
    if (i >= 0) { html = esc(text.slice(0,i)) + '<mark>' + esc(t) + '</mark>' + esc(text.slice(i+t.length)); break; }
  }
  return html;
}

$('list').innerHTML = R.map(r => {
  const byNum = {}; r.citations.forEach(c => (byNum[c.number] ||= []).push(c));
  const ans = esc(r.answer).replace(/\[(\d+)\]/g, (m, n) => {
    const c = byNum[n]?.[0], ch = r.retrieved[n-1];
    const tip = ch ? `p.${ch.page} ${ch.clause}` + (c ? `\n“${c.quote}”` : '') : '해당 번호 청크 없음';
    return `<span class="ref" title="${esc(tip)}">${n}</span>`; });
  const citRows = r.citations.length ? `<table class="cit"><tr><th>번호</th><th>쪽</th><th>조항</th><th>근거 문장 (quote)</th><th>quote 검사</th><th>쪽/조항</th></tr>` +
    r.citations.map(c => `<tr><td>[${c.number}]</td><td>p.${c.page}</td><td>${esc(c.clause)}</td><td>${esc(c.quote)}</td>
      <td class="chk ${c.quote_check}">${c.quote_check}</td><td class="meta ${c.meta_check}">${c.meta_check}</td></tr>`).join('') + '</table>'
    : '<div class="sub">인용 없음</div>';
  const chunks = r.retrieved.map((c,i) => `<div class="chunk"><div class="m"><span class="tag">[${i+1}]</span><span class="tag">리랭커 ${c.score}</span><span class="tag">p.${c.page}</span><span class="tag">${esc(c.clause||'조항 없음')}</span><span class="tag">${esc(c.chunk_id)}</span></div>
      <pre>${highlight(c.text, (byNum[i+1]||[]).map(x=>x.quote))}</pre></div>`).join('') +
    r.dropped.map(c => `<div class="chunk drop"><div class="m"><span class="tag">제외</span><span class="tag">리랭커 ${c.score} &lt; ${D.threshold}</span><span class="tag">p.${c.page}</span><span class="tag">${esc(c.clause||'조항 없음')}</span><span class="tag">${esc(c.chunk_id)}</span></div><pre>${esc(c.text)}</pre></div>`).join('');
  const ok = judge(r);
  return `<div class="q" id="${r.id}"><div class="qh"><h2>${r.id}. ${esc(r.question)}</h2>
      <span class="pill">${r.in_policy ? '약관 내 질문' : '약관에 없는 질문'}</span>
      <span class="pill ${r.status==='held'?'held':'ans'}">${r.status==='held'?'보류':'답변'}</span>
      <span class="pill ${ok?'good':'badj'}">${ok?'기대대로':'기대와 다름'}</span>
      <span class="sub">${r.sec}s${r.usage?` · in ${r.usage.input} / out ${r.usage.output} tok`:''}</span></div>
    <div class="body"><p class="answer ${r.status==='held'?'held':''}">${ans}</p>
      ${r.hold_reason ? `<div class="reason">보류 사유: ${esc(r.hold_reason)}</div>` : ''}
      ${citRows}
      <details class="ret"><summary>검색 청크 ${r.retrieved.length}개 사용${r.dropped.length?` · threshold 미만 ${r.dropped.length}개 제외`:''}</summary>${chunks}</details>
    </div></div>`;
}).join('');
</script></body></html>
"""

if __name__ == "__main__":
    main()
