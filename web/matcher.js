// Keyword matcher that runs in the visitor's browser. The CV is never sent anywhere.
function buildMatcher(D) {
  const rx = Object.entries(D.patterns).map(([n, p]) => [n, new RegExp(p, "i")]);
  const idx = Object.fromEntries(D.skillNames.map((n, i) => [n, i]));
  const df = new Array(D.skillNames.length).fill(0);
  D.jobs.forEach(j => j[3].forEach(s => df[s]++));
  const idf = df.map(n => Math.log(D.jobs.length / (1 + n)));
  const words = t => new Set((t.toLowerCase().match(/[a-z]{3,}/g) || []));
  const titleDf = {};
  D.jobs.forEach(j => words(j[0]).forEach(w => titleDf[w] = (titleDf[w] || 0) + 1));
  const skillsOf = text => rx.filter(([, r]) => r.test(text)).map(([n]) => n);
  return function (cv, k) {
    const mine = new Set(skillsOf(cv).map(n => idx[n])), cvWords = words(cv);
    const norm = list => Math.sqrt(list.reduce((a, s) => a + idf[s] ** 2, 0));
    const mineNorm = norm([...mine]);
    const scored = D.jobs.map(j => {
      const shared = j[3].filter(s => mine.has(s));
      const skill = shared.length ? shared.reduce((a, s) => a + idf[s] ** 2, 0) / (mineNorm * norm(j[3])) : 0;
      let hit = 0, all = 0;
      words(j[0]).forEach(w => { const v = Math.log(D.jobs.length / titleDf[w]); all += v * v; if (cvWords.has(w)) hit += v * v; });
      return { job: j, score: skill + (all ? Math.sqrt(hit / all) : 0), shared };
    }).filter(r => r.score > 0).sort((a, b) => b.score - a.score).slice(0, k);
    return { skills: [...mine].map(i => D.skillNames[i]), matches: scored, idx: mine };
  };
}
if (typeof module !== "undefined") module.exports = buildMatcher;
