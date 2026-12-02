"""
StudyHive - a smart student Q&A forum.

Run:  python app.py      then open  http://127.0.0.1:5000
(Run  python train.py  once before the first start.)
"""

import setup_check  # noqa: F401  (installs missing packages first)

import json
import os
import sys

from flask import (Flask, abort, flash, jsonify, redirect, render_template,
                   request, session, url_for)

import config
import forum_db
from forum_db import categorise, connect, log_event, now

app = Flask(__name__)
app.secret_key = config.SECRET_KEY

ENGINE = None
METRICS = {}
HERO = None
PAGE_SIZE = 20


# ------------------------------------------------------------
# start-up
# ------------------------------------------------------------
def load_engine():
    global ENGINE, METRICS
    model_path = os.path.join(config.MODEL_DIR, "studyhive_model.pkl")
    if not os.path.exists(model_path) or not os.path.exists(config.DB_PATH):
        print("\nNo trained model found. Run this first:\n\n    python train.py\n")
        sys.exit(1)
    from nlp.engine import ForumEngine
    print("Loading StudyHive NLP engine...")
    ENGINE = ForumEngine.load(config)
    forum_db.ensure_schema()
    con = connect()
    rows = [(r["id"], r["title"]) for r in con.execute("SELECT id, title FROM questions")]
    con.close()
    ENGINE.index(rows)
    print(f"Indexed {ENGINE.size():,} forum questions "
          f"(semantic encoder: {ENGINE.encoders.semantic_name}).")
    global HERO
    demos = demo_pairs()
    for d in demos:
        r = ENGINE.check(d)
        if r and r[0]["level"] == "duplicate":
            HERO = {"new": d, "match": r[0]}
            break
    metrics_path = os.path.join(config.RESULTS_DIR, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, encoding="utf-8") as f:
            METRICS = json.load(f)


@app.context_processor
def inject_globals():
    return {"user": session.get("user", ""), "categories": list(forum_db.CATEGORIES) + ["General"]}


def stats():
    con = connect()
    s = {
        "questions": con.execute("SELECT COUNT(*) FROM questions").fetchone()[0],
        "answers": con.execute("SELECT COUNT(*) FROM answers").fetchone()[0],
        "prevented": con.execute("SELECT COUNT(*) FROM events WHERE kind='duplicate_prevented'").fetchone()[0],
        "posted": con.execute("SELECT COUNT(*) FROM events WHERE kind IN ('posted','posted_anyway')").fetchone()[0],
    }
    con.close()
    return s


# ------------------------------------------------------------
# pages
# ------------------------------------------------------------
@app.route("/")
def home():
    cat = request.args.get("category", "")
    sort = request.args.get("sort", "new")
    page = max(int(request.args.get("page", 1)), 1)
    order = {"new": "q.created DESC", "votes": "q.votes DESC, q.created DESC",
             "unanswered": "answers ASC, q.created DESC"}.get(sort, "q.created DESC")
    where, params = ("WHERE q.category = ?", [cat]) if cat else ("", [])
    con = connect()
    total = con.execute(f"SELECT COUNT(*) FROM questions q {where}", params).fetchone()[0]
    rows = con.execute(
        f"SELECT q.*, (SELECT COUNT(*) FROM answers a WHERE a.question_id = q.id) AS answers "
        f"FROM questions q {where} ORDER BY {order} LIMIT ? OFFSET ?",
        params + [PAGE_SIZE, (page - 1) * PAGE_SIZE]).fetchall()
    cat_counts = dict(con.execute("SELECT category, COUNT(*) FROM questions GROUP BY category").fetchall())
    con.close()
    return render_template("home.html", questions=rows, stats=stats(), category=cat, sort=sort,
                           page=page, pages=max((total - 1) // PAGE_SIZE + 1, 1),
                           cat_counts=cat_counts, hero=HERO, m=METRICS)


@app.route("/search")
def search():
    q = request.args.get("q", "").strip()
    results = ENGINE.check(q, k=15) if q else []
    return render_template("search.html", q=q, results=results)


@app.route("/ask", methods=["GET", "POST"])
def ask():
    if request.method == "POST":
        title = request.form.get("title", "").strip()
        body = request.form.get("body", "").strip()
        author = request.form.get("author", "").strip() or "student"
        category = request.form.get("category") or categorise(title) or "General"
        anyway = request.form.get("anyway") == "1"
        if len(title.split()) < 3:
            flash("Please write your question as a full sentence (at least 3 words).", "error")
            return render_template("ask.html", form=request.form, demos=demo_pairs())
        session["user"] = author
        con = connect()
        cur = con.execute(
            "INSERT INTO questions (title, body, author, category, source, created) "
            "VALUES (?, ?, ?, ?, 'user', ?)", (title, body, author, category, now()))
        qid = cur.lastrowid
        con.commit()
        con.close()
        ENGINE.add(qid, title)
        top = request.form.get("top_match")
        log_event("posted_anyway" if anyway else "posted", qid,
                  int(top) if top else None, float(request.form.get("top_prob") or 0) or None)
        flash("Your question is live. Classmates can now answer it.", "success")
        return redirect(url_for("question", qid=qid))
    return render_template("ask.html", form={}, demos=demo_pairs())


@app.route("/q/<int:qid>", methods=["GET", "POST"])
def question(qid):
    con = connect()
    q = con.execute("SELECT * FROM questions WHERE id = ?", (qid,)).fetchone()
    if not q:
        con.close()
        abort(404)
    if request.method == "POST":
        body = request.form.get("body", "").strip()
        author = request.form.get("author", "").strip() or "student"
        if body:
            session["user"] = author
            con.execute("INSERT INTO answers (question_id, body, author, created) VALUES (?, ?, ?, ?)",
                        (qid, body, author, now()))
            con.commit()
            flash("Thanks for helping a classmate!", "success")
        con.close()
        return redirect(url_for("question", qid=qid) + "#answers")
    con.execute("UPDATE questions SET views = views + 1 WHERE id = ?", (qid,))
    con.commit()
    answers = con.execute("SELECT * FROM answers WHERE question_id = ? ORDER BY votes DESC, created",
                          (qid,)).fetchall()
    con.close()
    related = ENGINE.related(qid, q["title"])
    from_dup = request.args.get("from")
    return render_template("question.html", q=q, answers=answers, related=related, from_dup=from_dup)


@app.route("/dashboard")
def dashboard():
    con = connect()
    events = con.execute("SELECT e.*, q.title AS matched_title FROM events e "
                         "LEFT JOIN questions q ON q.id = e.matched_id "
                         "ORDER BY e.id DESC LIMIT 8").fetchall()
    con.close()
    return render_template("dashboard.html", m=METRICS, stats=stats(), events=events,
                           semantic=ENGINE.encoders.semantic_name)


@app.route("/how-it-works")
def how():
    return render_template("how.html", m=METRICS, semantic=ENGINE.encoders.semantic_name)


# ------------------------------------------------------------
# JSON API used by the live ask page
# ------------------------------------------------------------
@app.route("/api/check", methods=["POST"])
def api_check():
    title = (request.get_json(silent=True) or {}).get("title", "")
    results = ENGINE.check(title)[:config.RELATED_SHOWN]
    need_topic = len(title.split()) >= 3 and not ENGINE.templates.core(title)
    return jsonify({"results": results, "threshold": ENGINE.model.threshold, "need_topic": need_topic,
                    "category": categorise(title) or "",
                    "template": ENGINE.templates.split(title)[0] if title else "",
                    "core": " ".join(ENGINE.templates.core(title)) if title else ""})


@app.route("/api/suggest")
def api_suggest():
    return jsonify(ENGINE.suggest(request.args.get("q", "")))


@app.route("/api/prevented", methods=["POST"])
def api_prevented():
    data = request.get_json(silent=True) or {}
    log_event("duplicate_prevented", None, data.get("matched_id"), data.get("probability"))
    return jsonify({"ok": True})


@app.route("/api/vote/<kind>/<int:item_id>/<int:delta>", methods=["POST"])
def api_vote(kind, item_id, delta):
    table = {"q": "questions", "a": "answers"}.get(kind)
    if not table or delta not in (0, 1):
        abort(400)
    change = 1 if delta == 1 else -1
    con = connect()
    con.execute(f"UPDATE {table} SET votes = votes + ? WHERE id = ?", (change, item_id))
    con.commit()
    votes = con.execute(f"SELECT votes FROM {table} WHERE id = ?", (item_id,)).fetchone()[0]
    con.close()
    return jsonify({"votes": votes})


def demo_pairs():
    con = connect()
    rows = con.execute("SELECT paraphrase FROM demo_pairs ORDER BY id LIMIT 6").fetchall()
    con.close()
    return [r[0] for r in rows]


@app.template_global()
def marks(text, shared=(), different=()):
    """Highlighter marks: yellow = shared with the other question, pink = different."""
    import re
    from markupsafe import Markup, escape
    from nlp.text import norm
    shared, different = set(shared or ()), set(different or ())
    out = []
    for part in re.split(r"(\w[\w'+#]*)", text or ""):
        low = norm(part.lower())
        if low in shared:
            out.append(f'<span class="mk">{escape(part)}</span>')
        elif low in different:
            out.append(f'<span class="mk mk-pink">{escape(part)}</span>')
        else:
            out.append(str(escape(part)))
    return Markup("".join(out))


@app.template_filter("pct")
def pct(v):
    return f"{v * 100:.1f}%"


@app.template_filter("ago")
def ago(ts):
    from datetime import datetime
    try:
        d = datetime.now() - datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
    except Exception:
        return ts
    s = int(d.total_seconds())
    if s < 60:
        return "just now"
    if s < 3600:
        return f"{s // 60} min ago"
    if s < 86400:
        return f"{s // 3600} h ago"
    days = s // 86400
    return f"{days} day{'s' if days > 1 else ''} ago" if days < 30 else f"{days // 30} mo ago"


if __name__ == "__main__":
    load_engine()
    print("\nStudyHive is running:  http://127.0.0.1:5000\n")
    app.run(debug=False, port=5000)
