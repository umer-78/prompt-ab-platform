import { $, esc, fail, int, legend, load, num, pct, put, seg, select, xy } from './kit.js';
import { Experiment, random, render, sampler, version } from './experiment-core.js';

const HORIZON = 20_000, WINDOW = 500, FORMAT = { default: 'Passage / Answer', expert: 'Expert intro', i_o: 'I / O', input_output: 'Input / Output', html: 'Tags', copy_1: 'Copy 1', copy_2: 'Copy 2', copy_3: 'Copy 3', copy_4: 'Copy 4', copy_5: 'Copy 5' };
const TASKS = { civil_comments: ['Spotting toxic comments', 'Judge if a comment is toxic'], imdb: ['Film review mood', 'Judge if a review is positive'], natural_qa: ['Short factual answers', 'Answer a question'] };
const MODEL = { 'gpt-j-6b': 'GPT-J 6B', 'gpt-neox-20b': 'GPT-NeoX 20B', bloom: 'BLOOM', glm: 'GLM', 'opt-175b': 'OPT 175B', 'opt-66b': 'OPT 66B', t0pp: 'T0pp', 't5-11b': 'T5 11B', ul2: 'UL2', yalm: 'YaLM' };
const live = (globalThis.fxLive ||= {}), dataReady = load();
live.falls = [];
live.ready = dataReady.then((d) => { live.names = d.experiments[0].variants.map((v) => FORMAT[v.name] || v.name); }, () => {});

try {
  const { summary, experiments: recorded } = await dataReady, first = recorded.find((e) => e.name === 'bloom/civil_comments');
  // one more to try: five copies of the same prompt, where the right answer is to drop nobody
  const experiments = [...recorded, { ...first, name: 'copies', copies: true, variants: [1, 2, 3, 4, 5].map((n) => ({ ...first.variants[0], name: `copy_${n}` })) }];
  const label = (v) => FORMAT[v.name] || v.name, model = (e) => MODEL[e.model] || e.model;
  const best = (e) => e.variants.reduce((a, b) => (b.mean > a.mean ? b : a)), find = (name) => experiments.findIndex((e) => e.name === name);
  const COLORS = ['var(--p1)', 'var(--p2)', 'var(--p3)', 'var(--p4)', 'var(--p5)'];
  const state = { e: experiments[find('gpt-j-6b/civil_comments')], alloc: 'thompson', seed: 3 };
  let sim, raf = 0, last = 0, owed = 0, logged = 0;

  // ---- a race ----
  const race = (e, allocation, seed) => {
    const x = new Experiment(e.variants.map((v) => v.name), { allocation, seed, max_requests: HORIZON }), rnd = random(seed * 7919 + 1), draw = e.variants.map((v) => sampler(v.hist, rnd)), top = best(e).mean;
    return { e, x, top, lost: 0, recent: [], share: e.variants.map(() => 1 / e.variants.length), hist: e.variants.map(() => [{ x: 0, y: 1 / e.variants.length }]),
      batch(show) {
        const arms = x.draw(x.check_every), scores = arms.map((a) => draw[a]());
        arms.forEach((a, i) => { this.lost += top - e.variants[a].mean; if (show && i % 9 === 0 && live.falls.length < 24) live.falls.push([a, scores[i] >= 0.5]); });
        this.recent.push(...arms);
        if (this.recent.length > WINDOW) this.recent.splice(0, this.recent.length - WINDOW);
        x.record(arms, scores);
        this.share = e.variants.map((_, i) => (x.alive[i] ? this.recent.filter((a) => a === i).length / this.recent.length : 0));
        if (x.seen <= 1500 || x.seen % 250 === 0 || x.state !== 'running') this.share.forEach((y, i) => this.hist[i].push({ x: x.seen, y }));
      } };
  };
  function start(changes = {}) {
    Object.assign(state, changes);
    sim = live.sim = race(state.e, state.alloc, state.seed);
    live.names = state.e.variants.map(label);
    logged = owed = last = 0;
    $('#log').innerHTML = '';
    $('#exp').value = experiments.indexOf(state.e);
    cards();
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(frame);
  }
  function frame(now) {
    const dt = last ? Math.min(0.1, (now - last) / 1000) : 0.016;
    last = now;
    if (!document.hidden) { owed += dt * (sim.x.seen < 500 ? 3 : sim.x.seen < 2000 ? 12 : 45); while (owed >= 1 && sim.x.state === 'running') { owed -= 1; sim.batch(true); } draw(); }
    if (sim.x.state === 'running') raf = requestAnimationFrame(frame); else end();
  }
  const unit = () => (state.e.task === 'natural_qa' ? 'points of score' : 'answers');
  function draw() {
    const { x, e } = sim, top = e.variants.indexOf(best(e)), on = x.state === 'running' ? sim.share[top] : x.winner === e.variants[top].name ? 1 : 0;
    put($('#hBest b'), pct(on, 0)); $('#hBest').className = on > 0.6 ? 'good' : '';
    put($('#hLost b'), int(sim.lost)); put($('#hLostNote'), `${unit()} lost while learning`);
    put($('#hSeen b'), int(x.seen));
    const series = e.variants.map((v, i) => ({ name: label(v), color: COLORS[i % 5], width: i === top ? 3.2 : 1.8, points: sim.hist[i] }));
    xy($('#share'), { label: 'Share of traffic per prompt', height: 240, series, tip: x.state !== 'running', x: { min: 0, max: Math.max(300, x.seen), fmt: (v) => (v >= 1000 ? `${+(v / 1000).toFixed(1)}k` : String(Math.round(v))), label: 'requests' }, y: { min: 0, max: 1, fmt: (v) => `${Math.round(v * 100)}%`, label: 'share of traffic' } });
    if ($('#shareKey').dataset.k !== e.name) { $('#shareKey').dataset.k = e.name; legend($('#shareKey'), series); }
    e.variants.forEach((v, i) => {
      const el = $(`#card${i}`), c = x.counts[i], out = !x.alive[i], won = x.winner === v.name;
      el.className = `pc ${out ? 'out' : won ? 'won' : ''}`;
      put(el.querySelector('.st'), out ? `dropped at ${int(x.dropped[i].at)}` : won ? (x.state === 'decided' ? 'proven best' : 'serves from here') : `${pct(sim.share[i], 0)} of traffic`);
      put(el.querySelector('.ob'), c[0] ? `${num((100 * c[1]) / c[0], 0)}% on ${int(c[0])} request${c[0] === 1 ? '' : 's'}` : 'not tried yet');
      el.querySelector('.fillbar i').style.width = `${c[0] ? (100 * c[1]) / c[0] : 0}%`;
    });
    for (; logged < x.log.length; logged++) { const l = x.log[logged], said = l.event.replace(/dropped (\w+): (\S+) points vs (\w+)/, (_, a, d, b) => `${FORMAT[a] || a} dropped: ${Math.abs(parseFloat(d))} points behind ${FORMAT[b] || b}`).replace(/^decided: (\w+)/, (_, a) => `Only ${FORMAT[a] || a} is left, so it wins`).replace(/^ended: (\w+)/, (_, a) => `Time's up. ${FORMAT[a] || a} has the best score, so it serves from here`); $('#log').insertAdjacentHTML('afterbegin', `<li><b>${int(l.at)}</b> ${esc(said)}</li>`); }
    if (x.state === 'running') put($('#say'), `${e.copies ? 'The same prompt five times. Nobody should win.' : `${model(e)}, ${TASKS[e.task][0].toLowerCase()}, five ways of asking.`} ${state.alloc === 'thompson' ? 'Traffic follows the evidence.' : 'Everyone gets an equal share.'}`);
  }
  function end() {
    draw();
    const { x, e } = sim, w = e.variants.find((v) => v.name === x.winner), gain = 100 * (w.mean - e.variants[0].mean), even = Math.round(HORIZON * (sim.top - e.variants.reduce((a, v) => a + v.mean, 0) / e.variants.length));
    put($('#say'), e.copies ? `${x.alive.every(Boolean) ? `All five are the same prompt, and after ${int(x.seen)} requests the test dropped none of them. Correct.` : 'It dropped a copy: a false alarm. That is promised to happen in under 5% of runs.'}` : `${label(w)} wins${gain > 0.05 ? `, ${num(gain, 1)} points better than the prompt in use` : ', the prompt already in use'}. Finding out cost ${int(sim.lost)} ${unit()}${x.state === 'ended' ? ` over ${int(HORIZON)} requests. An even split that dropped nothing would have cost ${int(even)}` : ''}.`);
  }
  const words = (p) => { const t = (x) => esc(x || '').replace(/\n/g, '<br>'); return `${t(p.instructions)}${t(p.input_prefix)}<i>question</i>${t(p.input_suffix)}${t(p.output_prefix)}<i>answer</i>${t((p.output_suffix || '').replace(/\n$/, ''))}`; };
  function cards() { $('#cards').innerHTML = state.e.variants.map((v, i) => `<div class="pc" id="card${i}"><div class="pt"><b style="--c:${COLORS[i % 5]}">${esc(label(v))}</b><span class="st"></span></div><p class="tpl">${words(v.prompt)}</p><div class="fillbar"><i></i></div><span class="ob"></span></div>`).join(''); }
  live.showPrompt = (i) => { live.focus = i; $(`#card${i}`).scrollIntoView({ behavior: 'smooth', block: 'center' }); };

  const STORIES = [['One wording wins big', 'gpt-j-6b/civil_comments', 'thompson'], ['A closer race', 'yalm/imdb', 'thompson'], ['Split it evenly instead', null, 'uniform'], ['Five identical prompts', 'copies', 'uniform']];
  $('#stories').innerHTML = STORIES.map(([t], i) => `<button type="button" class="fx-act" data-s="${i}">${t}</button>`).join('');
  $('#stories').onclick = (ev) => { const b = ev.target.closest('[data-s]'); if (!b) return; const [, name, alloc] = STORIES[b.dataset.s]; setAlloc(alloc); start({ seed: state.seed + 1, alloc, ...(name ? { e: experiments[find(name)] } : {}) }); };
  const setAlloc = (a) => { state.alloc = a; document.querySelectorAll('#alloc button').forEach((b) => b.setAttribute('aria-pressed', b.dataset.v === a)); };
  select($('#exp'), experiments.map((x, i) => [i, x.copies ? 'Five identical prompts' : `${model(x)}: ${TASKS[x.task][0].toLowerCase()}`]), experiments.indexOf(state.e), (i) => { if (sim) start({ e: experiments[+i], seed: state.seed + 1 }); });
  seg($('#alloc'), [['thompson', 'Smart split'], ['uniform', 'Even split']], 'thompson', (v) => { state.alloc = v; if (sim) start({ seed: state.seed + 1 }); });
  document.querySelectorAll('#alloc button').forEach((b, i) => { b.dataset.v = ['thompson', 'uniform'][i]; });
  $('#again').onclick = () => start({ seed: state.seed + 1 });

  // ---- the game ----
  const EACH = 20, ROUNDS = 30, playable = experiments.filter((e) => !e.copies && e.task !== 'natural_qa' && best(e).mean - [...e.variants].sort((a, b) => b.mean - a.mean)[1].mean >= 0.03);
  let g;
  function newGame() {
    const seed = Math.floor(Math.random() * 1e9), rnd = random(seed), e = playable[Math.floor(rnd() * playable.length)], order = e.variants.map((v) => [rnd(), v]).sort((a, b) => a[0] - b[0]).map((x) => x[1]);
    g = { e, order, draw: order.map((v) => sampler(v.hist, rnd)), n: order.map(() => 0), s: order.map(() => 0), left: ROUNDS, lost: 0, top: best(e).mean, seed };
    $('#gameEnd').innerHTML = '';
    $('#slots').innerHTML = order.map((_, i) => `<button type="button" class="slot" data-g="${i}"><b>Prompt ${'ABCDE'[i]}</b><span class="pips">${'<i></i>'.repeat(EACH)}</span><span class="sum">not tried</span></button>`).join('');
    score();
  }
  const score = () => put($('#gameLeft'), g.left ? `${int(g.left * EACH)} requests left` : 'All 600 used');
  $('#slots').onclick = (ev) => {
    const b = ev.target.closest('[data-g]');
    if (!b || !g.left) return;
    const i = +b.dataset.g, got = Array.from({ length: EACH }, () => g.draw[i]());
    g.n[i] += EACH; g.s[i] += got.reduce((a, x) => a + x, 0); g.lost += EACH * (g.top - g.order[i].mean); g.left -= 1;
    [...b.querySelectorAll('.pips i')].forEach((p, k) => { p.className = got[k] >= 0.5 ? 'ok' : 'no'; });
    put(b.querySelector('.sum'), `${Math.round((100 * g.s[i]) / g.n[i])}% right on ${g.n[i]}`);
    score();
    if (!g.left) finish();
  };
  function finish() {
    const sims = (alloc) => { let t = 0; for (let k = 0; k < 60; k++) { const x = new Experiment(g.e.variants.map((v) => v.name), { allocation: alloc, seed: g.seed + k, max_requests: 1e9, tolerance: 1 }), rnd = random(g.seed + 7 * k), dr = g.e.variants.map((v) => sampler(v.hist, rnd)); for (let i = 0; i < 12; i++) { const arms = x.draw(50); t += arms.reduce((a, j) => a + g.top - g.e.variants[j].mean, 0); x.record(arms, arms.map((j) => dr[j]())); } } return t / 60; };
    const you = Math.round(g.lost), smart = Math.round(sims('thompson')), even = Math.round(sims('uniform')), pickI = g.n.indexOf(Math.max(...g.n)), most = Math.max(you, smart, even, 1);
    $('#slots').querySelectorAll('.slot').forEach((b, i) => { b.disabled = true; put(b.querySelector('b'), label(g.order[i])); b.classList.toggle('best', g.order[i].mean === g.top); put(b.querySelector('.sum'), `really ${pct(g.order[i].mean, 0)} right`); });
    $('#gameEnd').innerHTML = `<p class="big">${you <= smart ? 'You beat it.' : you <= even ? 'Better than an even split, but the algorithm did it with less waste.' : 'The algorithm wins this round.'} ${g.order[pickI].mean === g.top ? 'You found the best prompt.' : `The best one was ${esc(label(best(g.e)))}.`}</p>${[['You', you], ['Smart split, average of 60 runs', smart], ['Even split, average of 60 runs', even]].map(([t, v]) => `<div class="hb"><span>${t}</span><div><i style="width:${(100 * v) / most}%"></i></div><b>${int(v)}</b></div>`).join('')}<p class="small muted">Answers lost out of 600, against giving every request to the best prompt. This was ${esc(model(g.e))} on ${esc(TASKS[g.e.task][0].toLowerCase())}.</p>`;
  }
  $('#gameNew').onclick = newGame;
  newGame();

  // ---- how much wording matters ----
  seg($('#task'), [['civil_comments', 'Toxic comments'], ['imdb', 'Film reviews'], ['natural_qa', 'Short answers']], 'civil_comments', (task) => {
    const rows = experiments.filter((e) => !e.copies && e.task === task).map((e) => ({ e, lo: Math.min(...e.variants.map((v) => v.mean)), hi: best(e).mean })).sort((a, b) => b.hi - b.e.variants[0].mean - (a.hi - a.e.variants[0].mean));
    $('#spread').innerHTML = `<div class="dk">${rows[0].e.variants.map((v, i) => `<span><i style="background:${COLORS[i % 5]}"></i>${esc(label(v))}</span>`).join('')}</div>${rows.map(({ e, lo, hi }) => `<button type="button" class="dr" data-e="${experiments.indexOf(e)}"><span>${esc(model(e))}</span><span class="dt"><u style="left:${100 * lo}%;width:${100 * (hi - lo)}%"></u>${e.variants.map((v, i) => `<i style="left:${100 * v.mean}%;background:${COLORS[i % 5]}" title="${esc(label(v))}: ${pct(v.mean)}"></i>`).join('')}</span><b>${hi - e.variants[0].mean >= 0.0005 ? `+${num(100 * (hi - e.variants[0].mean), 1)}` : '0'}</b></button>`).join('')}<div class="dr ax"><span></span><span class="dt"><em style="left:0">0%</em><em style="left:50%">50%</em><em style="left:100%">100% right</em></span><b class="small muted">gain</b></div>`;
  });
  $('#spread').onclick = (ev) => { const b = ev.target.closest('[data-e]'); if (b) { start({ e: experiments[+b.dataset.e], seed: state.seed + 1 }); $('#race').scrollIntoView({ behavior: 'smooth' }); } };

  // ---- versions ----
  const ver = () => { const t = $('#tpl').value; put($('#ver'), version(t)); const r = $('#rendered'); try { r.textContent = render(t, { text: $('#val').value }); r.className = 'box'; } catch (err) { r.textContent = `This one can't be sent: ${err.message}.`; r.className = 'box err'; } };
  $('#tpl').oninput = $('#val').oninput = ver;
  ver();

  // ---- the recorded results ----
  const S = Object.fromEntries(summary.strategies.map((x) => [x.strategy, x])), worst = Math.max(...summary.strategies.map((x) => x.shortfall_per_1000));
  $('#strats').innerHTML = [['keep the default', 'Never test, keep the first prompt'], ['uniform', 'Even split'], ['thompson', 'Smart split']].map(([k, t]) => `<div class="st3"><div><b>${t}</b><small>ends within a point of the best ${pct(S[k].within_1_point, 1)} of the time</small></div><div class="hb"><div><i class="${k === 'thompson' ? 'go' : ''}" style="width:${(100 * S[k].shortfall_per_1000) / worst}%"></i></div><b>${num(S[k].shortfall_per_1000, 1)}</b></div></div>`).join('') + '<p class="small muted">Answers lost per 1,000 requests. Shorter is better.</p>';
  const aa = Object.fromEntries(summary.identical.map((x) => [x.allocation, x]));
  $('#aaSay').textContent = `With five identical prompts, where every drop is a mistake, the test dropped one in ${pct(aa.uniform.false / aa.uniform.runs)} of runs with an even split and ${pct(aa.thompson.false / aa.thompson.runs)} with a smart one. The promise is under 5%. The smart split rarely proves a winner, because it stops trying the weak prompts: use an even split when you need the answer.`;

  start();
} catch (err) {
  fail(err);
}
