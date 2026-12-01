"""Vector / BM25 / Hybrid(RRF) Top-5 비교 → hybrid_compare.html

- test_questions.json의 질문마다 세 방식 Top-5를 3열로 나란히
- 2개 이상 방식에 함께 나온 청크: chunk_id별 같은 색
- BM25에만 나온 청크: 주황 강조

실행: ./venv/bin/python hybrid_compare.py
"""
import json

from search import BASE, HYBRID_POOL, RRF_K, bm25_search, hybrid_search, tokenize, vector_search

K = 5
OUT = BASE / "hybrid_compare.html"
METHODS = [("vector", "Vector (e5 · 코사인)", vector_search),
           ("bm25", "BM25 (kiwipiepy 내용어)", bm25_search),
           ("hybrid", f"Hybrid (RRF k={RRF_K}, 각 Top-{HYBRID_POOL})", hybrid_search)]


def main():
    qs = json.loads((BASE / "test_questions.json").read_text(encoding="utf-8"))
    out = []
    for q in qs:
        row = {**q, "tokens": tokenize(q["question"]), "methods": {}}
        # 하이브리드 카드에 원 순위 표시용
        vec20 = {r["chunk_id"]: i for i, r in enumerate(vector_search(q["question"], HYBRID_POOL), 1)}
        bm20 = {r["chunk_id"]: i for i, r in enumerate(bm25_search(q["question"], HYBRID_POOL), 1)}
        for key, _, fn in METHODS:
            res = fn(q["question"], K)
            for r in res:
                r["v_rank"], r["b_rank"] = vec20.get(r["chunk_id"]), bm20.get(r["chunk_id"])
            row["methods"][key] = res
        # 각 청크가 어느 방식 Top-5에 나왔나
        seen = {}
        for key in row["methods"]:
            for r in row["methods"][key]:
                seen.setdefault(r["chunk_id"], set()).add(key)
        row["seen"] = {c: sorted(s) for c, s in seen.items()}
        out.append(row)
        print(q["id"], {k: [r["chunk_id"] for r in v] for k, v in row["methods"].items()})

    data = {"k": K, "methods": [(k, l) for k, l, _ in METHODS], "questions": out}
    OUT.write_text(HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")),
                   encoding="utf-8")
    print(f"저장: {OUT}")


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vector · BM25 · Hybrid 검색 비교</title>
<style>
:root{--bg:#f6f6f4;--panel:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#e2e1dc;--acc:#2f5bd3;--bm:#d9730d;--bmbg:rgba(217,115,13,.10)}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--panel:#1f1f1d;--ink:#ecebe6;--mute:#9a9992;--line:#34332f;--acc:#7f9cff;--bm:#f0954a;--bmbg:rgba(240,149,74,.14)}}
*{box-sizing:border-box}
body{margin:0;font:14px/1.5 -apple-system,"Apple SD Gothic Neo",system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{position:sticky;top:0;z-index:2;padding:10px 16px;border-bottom:1px solid var(--line);background:var(--panel);display:flex;gap:16px;align-items:center;flex-wrap:wrap}
h1{font-size:15px;margin:0}
.sub{font-size:12px;color:var(--mute)}
nav{display:flex;gap:4px;flex-wrap:wrap}
nav a{font-size:12px;padding:2px 8px;border:1px solid var(--line);border-radius:999px;color:inherit;text-decoration:none}
nav a.out{border-style:dashed;color:var(--bm)}
.legend{margin-left:auto;font-size:12px;display:flex;gap:10px;align-items:center}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-2px;margin-right:3px}
section.q{padding:14px 16px 18px;border-bottom:1px solid var(--line)}
.qh{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap;margin-bottom:8px}
.qh h2{font-size:15px;margin:0}
.badge{font-size:11px;padding:1px 7px;border-radius:999px;border:1px solid var(--line)}
.badge.out{color:var(--bm);border-color:var(--bm)}
.tok{font:12px ui-monospace,Menlo,monospace;color:var(--mute)}
.cols{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.col h3{font-size:12px;margin:0 0 6px;color:var(--mute);font-weight:600}
.card{background:var(--panel);border:1px solid var(--line);border-left:6px solid var(--line);border-radius:6px;margin-bottom:6px}
.card.bmonly{border-color:var(--bm);border-left-color:var(--bm);background:var(--bmbg)}
.card .m{display:flex;gap:5px;flex-wrap:wrap;align-items:center;padding:4px 8px;font-size:11px;border-bottom:1px solid var(--line)}
.tag{padding:0 5px;border-radius:4px;border:1px solid var(--line);font-variant-numeric:tabular-nums;background:var(--bg)}
.tag.id{font-weight:700;color:#fff;border:0}
.tag.bm{color:var(--bm);border-color:var(--bm);font-weight:600}
.none{color:var(--mute);font-style:italic}
pre{white-space:pre-wrap;word-break:break-word;font:11.5px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:6px 8px;max-height:9.5em;overflow:auto}
.empty{font-size:12px;color:var(--mute);padding:8px;border:1px dashed var(--line);border-radius:6px}
</style></head><body>
<header>
  <div><h1>Vector · BM25 · Hybrid 검색 비교 (Top-<span id="k"></span>)</h1>
  <div class="sub">policy.pdf 36~45쪽 68청크 · Vector: multilingual-e5-small · BM25: BM25Okapi + kiwipiepy 내용어 · Hybrid: RRF</div></div>
  <nav id="nav"></nav>
  <div class="legend">
    <span><span class="sw" style="background:linear-gradient(90deg,#2f5bd3,#1a9e77,#c2185b)"></span>2개 이상 방식에 공통 (청크별 같은 색)</span>
    <span><span class="sw" style="background:var(--bm)"></span>BM25에만 등장</span>
    <span><span class="sw" style="background:var(--line)"></span>한 방식에만 (Vector/Hybrid)</span>
  </div>
</header>
<div id="body"></div>
<script>
const D = __DATA__;
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const PALETTE = ['#2f5bd3','#1a9e77','#c2185b','#7b4fd6','#0f8fa8','#8a6d00','#d6336c','#3d7a2a','#5c6bc0','#a0522d','#00897b','#6d4c41'];
document.getElementById('k').textContent = D.k;
document.getElementById('nav').innerHTML = D.questions.map(q => `<a href="#${q.id}" class="${q.in_policy?'':'out'}">${q.id}</a>`).join('');

document.getElementById('body').innerHTML = D.questions.map(q => {
  // 이 질문 안에서 2개 이상 방식에 나온 청크에 색 배정
  const shared = Object.keys(q.seen).filter(c => q.seen[c].length > 1);
  const color = {}; shared.forEach((c,i) => color[c] = PALETTE[i % PALETTE.length]);
  const cols = D.methods.map(([key,label]) => {
    const rs = q.methods[key];
    const cards = rs.length ? rs.map((r,i) => {
      const s = q.seen[r.chunk_id], c = color[r.chunk_id];
      const bmonly = s.length === 1 && s[0] === 'bm25';
      const style = c ? `style="border-left-color:${c}"` : '';
      const idStyle = c ? `background:${c}` : (bmonly ? 'background:var(--bm)' : 'background:var(--mute)');
      const src = key === 'hybrid' ? `<span class="tag">V#${r.v_rank ?? '–'} · B#${r.b_rank ?? '–'}</span>` : '';
      return `<div class="card ${bmonly?'bmonly':''}" ${style}><div class="m">
        <span class="tag">#${i+1}</span><span class="tag id" style="${idStyle}">${esc(r.chunk_id)}</span>
        <span class="tag">${key==='hybrid'?'RRF ':''}${r.score}</span>${src}
        <span class="tag">p.${r.page}</span>${r.clause?`<span class="tag">${esc(r.clause)}</span>`:'<span class="tag none">조항 없음</span>'}
        ${bmonly?'<span class="tag bm">BM25 only</span>':''}${s.length>1?`<span class="tag">${s.length}개 방식</span>`:''}
      </div><pre>${esc(r.text)}</pre></div>`;
    }).join('') : '<div class="empty">결과 없음 (질문의 내용어가 어떤 청크와도 겹치지 않음)</div>';
    return `<div class="col"><h3>${esc(label)}</h3>${cards}</div>`;
  }).join('');
  return `<section class="q" id="${q.id}"><div class="qh"><h2>${q.id}. ${esc(q.question)}</h2>
    <span class="badge ${q.in_policy?'':'out'}">${q.in_policy?'약관 내 질문':'약관에 없는 질문'}</span>
    <span class="tok">BM25 토큰: [${q.tokens.map(esc).join(', ')}]</span></div><div class="cols">${cols}</div></section>`;
}).join('');
</script></body></html>
"""

if __name__ == "__main__":
    main()
