// StudyHive ask page: live duplicate check + typing suggestions
(function () {
  const title = document.getElementById("title");
  const radar = document.getElementById("radar");
  const state = document.getElementById("radarState");
  const suggestBox = document.getElementById("suggest");
  const ghost = document.getElementById("ghost");
  const tplnote = document.getElementById("tplnote");
  const category = document.getElementById("category");
  const catHint = document.getElementById("catHint");
  const postbtn = document.getElementById("postbtn");
  const postwarn = document.getElementById("postwarn");
  const form = document.getElementById("askform");
  const emptyHTML = radar.innerHTML;

  let checkTimer = null, suggestTimer = null, lastChecked = "", completion = "";
  let categoryTouched = false;
  const dismissed = new Set();
  let current = [];

  const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function norm(w) {
    if (w.length > 4 && w.endsWith("ies")) return w.slice(0, -3) + "y";
    if (w.length > 3 && w.endsWith("s") && !/(ss|us|is)$/.test(w)) return w.slice(0, -1);
    return w;
  }

  function marks(text, shared, different) {
    const s = new Set(shared), d = new Set(different);
    return text.split(/(\w[\w'+#]*)/).map((part) => {
      const low = norm(part.toLowerCase());
      if (s.has(low)) return `<span class="mk">${esc(part)}</span>`;
      if (d.has(low)) return `<span class="mk mk-pink">${esc(part)}</span>`;
      return esc(part);
    }).join("");
  }

  const LEVEL = { duplicate: "Likely duplicate", similar: "Similar", related: "Related" };
  const INTENT = { what: "a 'what' question", how: "a 'how' question", why: "a 'why' question",
    which: "a 'which' question", where: "a 'where' question", who: "a 'who' question",
    when: "a 'when' question", yesno: "a yes/no question", other: "a statement" };

  function why(r) {
    const e = r.explain, bits = [];
    if (e.shared.length) bits.push(`Shares <b>${e.shared.slice(0, 5).map(esc).join(", ")}</b>.`);
    if (e.only_existing.length) bits.push(`Also mentions ${e.only_existing.slice(0, 4).map((w) => `<span class="mk mk-pink">${esc(w)}</span>`).join(" ")}.`);
    if (e.only_new.length && r.coverage < 1) bits.push(`Does not mention your ${e.only_new.slice(0, 4).map((w) => `<b>${esc(w)}</b>`).join(", ")}.`);
    if (e.negation_mismatch) bits.push("Only one of the questions is negative (e.g. \"without\", \"not\").");
    if (e.template_new && e.template_existing && e.template_new !== e.template_existing)
      bits.push(`Different wording ("${esc(e.template_new)}" vs "${esc(e.template_existing)}"), same topic.`);
    if (e.intent_new !== e.intent_existing)
      bits.push(`Yours is ${INTENT[e.intent_new]}, this one is ${INTENT[e.intent_existing]}.`);
    if (e.proper_mismatch.length) bits.push(`Names differ: ${e.proper_mismatch.map(esc).join(", ")}.`);
    if (e.number_mismatch) bits.push("Numbers differ.");
    return bits.join(" ");
  }

  const SIG_HELP = {
    Meaning: "Meaning: how close the two questions are in the semantic (LSA) space",
    Wording: "Wording: overlap of the actual words used (word TF-IDF)",
    Spelling: "Spelling: overlap of character sequences, which tolerates typos and word forms",
    Topic: "Topic: overlap after the question pattern (e.g. \"what is the best way to\") is removed",
  };

  function sig(label, v) {
    const w = Math.max(0, Math.min(1, v)) * 100;
    return `<div class="sig" title="${esc(SIG_HELP[label])}">
      <div class="sig-top"><span>${label}</span><b>${w.toFixed(0)}%</b></div>
      <div class="bar" role="img" aria-label="${label} ${w.toFixed(0)} percent"><i style="width:${w.toFixed(0)}%"></i></div></div>`;
  }

  function render(data) {
    current = data.results.filter((r) => !dismissed.has(r.id));
    if (!current.length) {
      radar.innerHTML = `<div class="radar-empty">No similar questions found. Yours looks new, so go ahead and post it.</div>`;
      updatePostButton();
      return;
    }
    const dups = current.filter((r) => r.level === "duplicate");
    const q = title.value;
    let html = "";
    if (dups.length)
      html += `<div class="alert"><b>This may already be answered.</b> ${dups.length === 1 ? "One question" : dups.length + " questions"} on StudyHive ask the same thing in different words.</div>`;
    html += `<p class="sig-legend">Each bar shows how strongly one signal agrees with your question. Hover a bar for what it measures.</p>`;
    html += current.map((r) => `
      <div class="match ${r.level}">
        <div class="match-top">
          <div class="match-title"><a href="${window.STUDYHIVE.question}${r.id}" target="_blank" rel="noopener">${marks(r.title, r.explain.shared, r.explain.only_existing)}</a>
            <div><span class="lvl ${r.level}">${LEVEL[r.level]}</span></div></div>
          <div class="score"><b>${Math.round(r.probability * 100)}%</b><span>same meaning</span></div>
        </div>
        <div class="signals">${sig("Meaning", r.signals.meaning)}${sig("Wording", r.signals.wording)}${sig("Spelling", r.signals.spelling)}${sig("Topic", r.signals.topic)}</div>
        <div class="why">${why(r)}</div>
        ${r.level !== "related" ? `<div class="match-actions">
          <a class="yes" href="${window.STUDYHIVE.question}${r.id}?from=dup" data-id="${r.id}" data-p="${r.probability}">Yes, this answers it</a>
          <button type="button" class="no" data-id="${r.id}">Not the same</button></div>` : ""}
      </div>`).join("");
    html += `<p class="small muted" style="margin:6px 0 0">Your question as StudyHive sees it: ${marks(q, current[0].explain.shared, current[0].explain.only_new)}</p>`;
    radar.innerHTML = html;
    updatePostButton();
  }

  function updatePostButton() {
    const top = current.find((r) => r.level === "duplicate");
    if (top) {
      postbtn.textContent = "Post anyway";
      postbtn.classList.add("warn");
      document.getElementById("anyway").value = "1";
      document.getElementById("top_match").value = top.id;
      document.getElementById("top_prob").value = top.probability;
    } else {
      postbtn.textContent = "Post question";
      postbtn.classList.remove("warn");
      document.getElementById("anyway").value = "0";
      document.getElementById("top_match").value = current[0] ? current[0].id : "";
      document.getElementById("top_prob").value = current[0] ? current[0].probability : "";
    }
  }

  async function check() {
    const text = title.value.trim();
    if (text.split(/\s+/).length < 3) {
      radar.innerHTML = emptyHTML; state.textContent = ""; current = []; updatePostButton();
      tplnote.textContent = ""; return;
    }
    if (text === lastChecked) return;
    lastChecked = text;
    state.textContent = "Checking...";
    const res = await fetch("/api/check", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title: text }) });
    const data = await res.json();
    if (title.value.trim() !== text) return;
    state.textContent = `${data.results.length ? "Top matches" : ""}`;
    if (data.need_topic) {
      radar.innerHTML = `<div class="radar-empty">So far this is only a question pattern (<span class="mk">${esc(data.template || text)}</span>). Add what it is about, for example a subject, exam or skill, and StudyHive will look for matches.</div>`;
      tplnote.textContent = ""; current = []; updatePostButton(); return;
    }
    if (data.template)
      tplnote.innerHTML = `Question pattern <span class="mk">${esc(data.template)}</span> detected. Matching focuses on the topic: <b>${esc(data.core || "...")}</b>`;
    else tplnote.textContent = data.core ? "" : "";
    if (data.category && !categoryTouched) {
      category.value = data.category;
      catHint.textContent = "(suggested)";
    }
    render(data);
  }

  async function suggest() {
    const text = title.value;
    if (!text.trim() || /[?!.]\s*$/.test(text)) { suggestBox.innerHTML = ""; ghost.textContent = ""; completion = ""; return; }
    const res = await fetch("/api/suggest?q=" + encodeURIComponent(text));
    const data = await res.json();
    if (title.value !== text) return;
    completion = data.completion || "";
    ghost.innerHTML = completion ? `Press <kbd>Tab</kbd> to add: <i>${esc(completion)}</i>` : "";
    suggestBox.innerHTML = data.words.map((w) => `<button type="button" data-w="${esc(w.word)}" data-p="${esc(data.prefix)}">${esc(w.word)}</button>`).join("");
  }

  function insertWord(word, prefix) {
    let v = title.value;
    if (prefix && v.toLowerCase().endsWith(prefix)) v = v.slice(0, v.length - prefix.length);
    else if (v && !v.endsWith(" ")) v += " ";
    title.value = v + word + " ";
    title.focus();
    onInput();
  }

  function onInput() {
    clearTimeout(checkTimer); clearTimeout(suggestTimer);
    suggestTimer = setTimeout(suggest, 120);
    checkTimer = setTimeout(check, 380);
  }

  title.addEventListener("input", onInput);
  title.addEventListener("keydown", (e) => {
    if (e.key === "Tab" && completion) {
      e.preventDefault();
      title.value = title.value + completion + " ";
      onInput();
    }
  });
  suggestBox.addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (b) insertWord(b.dataset.w, b.dataset.p);
  });
  category.addEventListener("change", () => { categoryTouched = true; catHint.textContent = ""; });
  radar.addEventListener("click", (e) => {
    const no = e.target.closest(".no");
    if (no) { dismissed.add(Number(no.dataset.id)); lastChecked = ""; check(); return; }
    const yes = e.target.closest(".yes");
    if (yes) {
      navigator.sendBeacon && navigator.sendBeacon("/api/prevented",
        new Blob([JSON.stringify({ matched_id: Number(yes.dataset.id), probability: Number(yes.dataset.p) })], { type: "application/json" }));
    }
  });
  document.querySelectorAll(".demo").forEach((b) => b.addEventListener("click", () => {
    title.value = b.textContent.trim(); lastChecked = ""; onInput(); title.focus();
  }));
  form.addEventListener("submit", (e) => {
    if (postbtn.classList.contains("warn") && !postwarn.dataset.confirmed) {
      e.preventDefault();
      postwarn.innerHTML = `<div class="alert"><b>Sure it is different?</b> A very similar question already exists. Posting anyway splits the answers across two threads. Press <i>Post anyway</i> again to continue.</div>`;
      postwarn.dataset.confirmed = "1";
    }
  });
  if (title.value) onInput();
})();