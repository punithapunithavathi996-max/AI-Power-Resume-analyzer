"""Flask backend for the Local NLP AI Resume Analyzer."""

from __future__ import annotations

import csv
import io
import os
import secrets
import urllib.error
import urllib.parse
import urllib.request
from functools import wraps
from typing import Any

from flask import Flask, Response, jsonify, redirect, render_template, request, session, url_for
from flask_cors import CORS
from werkzeug.utils import secure_filename

from analyzer import analyze_resume, extract_text_from_file
from analyzer.parser import allowed_file
from db import (
    clear_analyses,
    delete_analysis,
    get_analyses_by_ids,
    get_analysis,
    get_stats,
    init_db,
    list_analyses,
    authenticate_user,
    create_user,
    ensure_default_admin,
    get_or_create_oauth_user,
    list_users,
    save_analysis,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(BASE_DIR, "sample_resumes")

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB per request
app.secret_key = os.environ.get("FLASK_SECRET_KEY", secrets.token_hex(32))
CORS(app)


def _google_oauth_configured() -> bool:
    return bool(os.environ.get("GOOGLE_CLIENT_ID") and os.environ.get("GOOGLE_CLIENT_SECRET"))


@app.context_processor
def inject_google_oauth_config() -> dict[str, bool]:
    return {"google_oauth_configured": _google_oauth_configured()}


init_db()
ensure_default_admin(email="admin@resume.local")

SAMPLE_JOB_DESCRIPTIONS: list[dict[str, str]] = [
    {
        "id": "python_fullstack",
        "title": "Python Full-Stack Developer",
        "description": (
            "We are hiring a Python Full-Stack Developer to build scalable web applications "
            "and REST APIs using Flask or FastAPI, PostgreSQL, JavaScript, React, HTML, and CSS. "
            "Strong experience with SQL, Git, Docker, CI/CD, unit testing with pytest, and cloud "
            "deployment (AWS or GCP) is required. Experience with NLP, Redis, Agile teamwork, "
            "and system design is a plus. You will collaborate cross-functionally, optimize "
            "API performance, write clean documentation, and ship features end-to-end."
        ),
    },
    {
        "id": "data_ml",
        "title": "Data Scientist / ML Engineer",
        "description": (
            "Seeking a Data Scientist / ML Engineer skilled in Python, SQL, Pandas, NumPy, "
            "Scikit-learn, PyTorch or TensorFlow, and NLP or Generative AI (LLMs, RAG). "
            "Must have experience building ETL data pipelines, statistical analysis, A/B testing, "
            "data visualization (Power BI or Tableau), and deploying ML models with Docker and AWS. "
            "Knowledge of Apache Spark, Airflow, PostgreSQL, Git, and strong communication skills preferred."
        ),
    },
    {
        "id": "frontend_react",
        "title": "Frontend Engineer (React / TypeScript)",
        "description": (
            "Looking for a Frontend Engineer proficient in JavaScript, TypeScript, React, Next.js, "
            "HTML, CSS, Tailwind CSS, and Redux. You should integrate REST APIs and GraphQL endpoints, "
            "write automated tests with Jest or Playwright, optimize web performance, collaborate with "
            "designers in Figma, and use Git, GitHub Actions, and Agile workflows."
        ),
    },
]


def _build_comparison_payload(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute rankings, metric winners, skills overlap, and gaps across 2-5 analyses."""
    if not items:
        return {}

    ranked = sorted(items, key=lambda x: x["overall_score"], reverse=True)
    top = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None
    score_gap = round(top["overall_score"] - runner_up["overall_score"], 1) if runner_up else 0.0

    skill_sets = [set(item["skills"]["all"]) for item in ranked]
    common_skills = sorted(set.intersection(*skill_sets)) if skill_sets else []

    all_skills_union = sorted(set.union(*skill_sets)) if skill_sets else []
    unique_skills: dict[str, list[str]] = {}
    for i, (item, sset) in enumerate(zip(ranked, skill_sets)):
        others = set().union(*(s for j, s in enumerate(skill_sets) if j != i)) if len(ranked) > 1 else set()
        unique_skills[str(item["id"])] = sorted(sset - others) if len(ranked) > 1 else sorted(sset)

    metric_defs = [
        ("overall", "Overall ATS Score", lambda x: x["scores"]["overall"]),
        ("jd_match", "JD Match %", lambda x: x["scores"]["jd_match"]),
        ("tfidf_similarity", "TF-IDF Similarity %", lambda x: x["scores"]["tfidf_similarity"]),
        ("sections", "Sections", lambda x: x["scores"]["sections"]),
        ("skills", "Skills Strength", lambda x: x["scores"]["skills"]),
        ("impact", "Impact & Metrics", lambda x: x["scores"]["impact"]),
        ("style", "Action Verbs & Style", lambda x: x["scores"]["style"]),
        ("contact", "Contact & Format", lambda x: x["scores"]["contact"]),
    ]

    metrics_matrix: list[dict[str, Any]] = []
    for key, label, getter in metric_defs:
        values = {str(item["id"]): getter(item) for item in ranked}
        numeric_vals = [v for v in values.values() if v is not None]
        if not numeric_vals:
            continue
        best_val = max(numeric_vals)
        winner_ids = [int(cid) for cid, val in values.items() if val == best_val]
        metrics_matrix.append(
            {
                "key": key,
                "label": label,
                "values": values,
                "best_value": best_val,
                "winner_ids": winner_ids,
            }
        )

    # Skills comparison matrix (capped at 40 most relevant skills: JD skills first, then union)
    jd_skills_union: list[str] = []
    for item in ranked:
        for sk in item["skills"].get("jd_skills", []):
            if sk not in jd_skills_union:
                jd_skills_union.append(sk)

    skill_rows: list[dict[str, Any]] = []
    ordered_skills = jd_skills_union + [s for s in all_skills_union if s not in jd_skills_union]
    for sk in ordered_skills[:45]:
        presence = {str(item["id"]): (sk in sset) for item, sset in zip(ranked, skill_sets)}
        skill_rows.append(
            {
                "skill": sk,
                "in_jd": sk in jd_skills_union,
                "presence": presence,
                "match_count": sum(1 for v in presence.values() if v),
            }
        )

    takeaway_parts = [
        f"{top['candidate_name']} leads overall with {top['overall_score']}/100 ({top['grade']})"
    ]
    if runner_up:
        if score_gap > 0:
            takeaway_parts.append(f", ahead of {runner_up['candidate_name']} by {score_gap} points")
        else:
            takeaway_parts.append(f", tied with {runner_up['candidate_name']}")
    if common_skills:
        takeaway_parts.append(f". Shared skills across all selected resumes: {len(common_skills)}")
    takeaway = "".join(takeaway_parts) + "."

    return {
        "ranked": ranked,
        "top_id": top["id"],
        "score_gap": score_gap,
        "common_skills": common_skills,
        "unique_skills": unique_skills,
        "metrics_matrix": metrics_matrix,
        "skill_matrix": skill_rows,
        "total_unique_union": len(all_skills_union),
        "takeaway": takeaway,
    }


@app.errorhandler(413)
def file_too_large(_err: Any) -> tuple[Response, int]:
    return jsonify({"error": "Upload exceeds the 10 MB size limit. Please upload smaller files."}), 413


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required."}), 401
            return redirect(url_for("login", next=request.full_path.rstrip("?")))
        return view(*args, **kwargs)
    return wrapped


def admin_required(view):
    @wraps(view)
    @login_required
    def wrapped(*args, **kwargs):
        if session.get("role") != "admin":
            return redirect(url_for("index"))
        return view(*args, **kwargs)
    return wrapped


@app.route("/login", methods=["GET", "POST"])
def login() -> Response | str:
    if request.method == "GET" and session.get("user_id"):
        return redirect(url_for("index"))
    if request.method == "POST":
        user = authenticate_user(request.form.get("email", ""), request.form.get("password", ""))
        if not user:
            return render_template("auth.html", mode="login", error="Invalid email or password.")
        session["user_id"] = user["id"]
        session["name"] = user["name"]
        session["email"] = user["email"]
        session["role"] = user["role"]
        return redirect(url_for("index"))
    return render_template("auth.html", mode="login")


@app.route("/register", methods=["GET", "POST"])
def register() -> Response | str:
    if request.method == "POST":
        name = request.form.get("name", "")
        email = request.form.get("email", "")
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")
        if password != confirm_password:
            return render_template("auth.html", mode="register", error="Passwords do not match.")
        user, error = create_user(name, email, password)
        if not user:
            return render_template("auth.html", mode="register", error=error)
        session["user_id"] = user["id"]
        session["name"] = user["name"]
        session["email"] = user["email"]
        session["role"] = user["role"]
        return redirect(url_for("index"))
    return render_template("auth.html", mode="register")


@app.route("/logout")
def logout() -> Response:
    session.clear()
    return redirect(url_for("login"))


@app.route("/auth/google")
def google_auth() -> Response:
    client_id = os.environ.get("GOOGLE_CLIENT_ID", "")
    if not client_id or not os.environ.get("GOOGLE_CLIENT_SECRET"):
        return redirect(url_for("login") + "?google=not-configured")
    callback = url_for("google_callback", _external=True)
    state = secrets.token_urlsafe(24)
    session["google_oauth_state"] = state
    params = urllib.parse.urlencode({
        "client_id": client_id,
        "redirect_uri": callback,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "prompt": "select_account",
    })
    return redirect("https://accounts.google.com/o/oauth2/v2/auth?" + params)


@app.route("/auth/google/callback")
def google_callback() -> Response:
    if request.args.get("state") != session.pop("google_oauth_state", None):
        return redirect(url_for("login") + "?google=invalid-state")
    if request.args.get("error") == "access_denied":
        return redirect(url_for("login") + "?google=denied")
    code = request.args.get("code")
    client_id = os.environ.get("GOOGLE_CLIENT_ID", "")
    client_secret = os.environ.get("GOOGLE_CLIENT_SECRET", "")
    if not code or not client_id or not client_secret:
        return redirect(url_for("login") + "?google=not-configured")
    data = urllib.parse.urlencode({
        "code": code,
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": url_for("google_callback", _external=True),
        "grant_type": "authorization_code",
    }).encode()
    try:
        with urllib.request.urlopen("https://oauth2.googleapis.com/token", data=data, timeout=10) as response:
            token = __import__("json").loads(response.read().decode())
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
        app.logger.warning("Google OAuth token exchange failed: %s", exc)
        return redirect(url_for("login") + "?google=token-failed")
    try:
        request_userinfo = urllib.request.Request(
            "https://openidconnect.googleapis.com/v1/userinfo",
            headers={"Authorization": f"Bearer {token['access_token']}"},
        )
        with urllib.request.urlopen(request_userinfo, timeout=10) as response:
            profile = __import__("json").loads(response.read().decode())
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
        app.logger.warning("Google OAuth profile request failed: %s", exc)
        return redirect(url_for("login") + "?google=profile-failed")
    if not profile.get("email") or not profile.get("email_verified", False):
        return redirect(url_for("login") + "?google=invalid-profile")
    user = get_or_create_oauth_user(profile.get("name", ""), profile["email"])
    if not user:
        return redirect(url_for("login") + "?google=failed")
    session["user_id"] = user["id"]
    session["name"] = user["name"]
    session["email"] = user["email"]
    session["role"] = user["role"]
    return redirect(url_for("index"))


@app.route("/admin")
@admin_required
def admin() -> str:
    return render_template("admin.html", users=list_users(), stats=get_stats())


@app.route("/")
@login_required
def index() -> str:
    return render_template("index.html", user=session)


@app.route("/api/samples", methods=["GET"])
def get_sample_jds() -> Response:
    return jsonify({"job_descriptions": SAMPLE_JOB_DESCRIPTIONS})


@app.route("/api/analyze", methods=["POST"])
@login_required
def api_analyze() -> tuple[Response, int] | Response:
    job_title = (request.form.get("job_title") or "").strip()
    job_description = (request.form.get("job_description") or "").strip()
    candidate_name = (request.form.get("candidate_name") or "").strip()
    pasted_text = (request.form.get("resume_text") or "").strip()

    uploaded_files = [f for f in request.files.getlist("files") if f and f.filename]
    single_file = request.files.get("file")
    if single_file and single_file.filename and single_file not in uploaded_files:
        uploaded_files.append(single_file)

    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    if uploaded_files:
        for file_storage in uploaded_files:
            raw_name = file_storage.filename or "resume.txt"
            safe_name = secure_filename(raw_name) or "resume.txt"
            if not allowed_file(safe_name):
                errors.append(
                    {
                        "filename": raw_name,
                        "error": "Unsupported format. Please upload PDF, DOCX, or TXT files.",
                    }
                )
                continue
            try:
                text = extract_text_from_file(file_storage, safe_name)
                result = analyze_resume(
                    resume_text=text,
                    filename=raw_name,
                    job_description=job_description,
                    job_title=job_title,
                    candidate_name=candidate_name if len(uploaded_files) == 1 else "",
                )
                saved = save_analysis(
                    result,
                    job_description=job_description,
                    resume_text=text,
                    user_id=session["user_id"],
                )
                results.append(saved)
            except Exception as exc:
                errors.append({"filename": raw_name, "error": str(exc)})
    elif pasted_text:
        if len(pasted_text) < 40:
            return jsonify({"error": "Please paste at least 40 characters of resume text."}), 400
        result = analyze_resume(
            resume_text=pasted_text,
            filename="pasted_resume.txt",
            job_description=job_description,
            job_title=job_title,
            candidate_name=candidate_name,
        )
        saved = save_analysis(
            result,
            job_description=job_description,
            resume_text=pasted_text,
            user_id=session["user_id"],
        )
        results.append(saved)
    else:
        return jsonify({"error": "Please upload at least one PDF/DOCX/TXT resume or paste resume text."}), 400

    if not results:
        msg = errors[0]["error"] if errors else "Could not analyze the provided resume."
        return jsonify({"error": msg, "errors": errors}), 400

    comparison = _build_comparison_payload(results) if len(results) >= 2 else None
    return jsonify({"results": results, "comparison": comparison, "errors": errors})


@app.route("/api/analyze-samples", methods=["POST"])
@login_required
def api_analyze_samples() -> tuple[Response, int] | Response:
    """Analyze the bundled sample resumes against the Python Full-Stack JD for quick demos."""
    sample_jd = SAMPLE_JOB_DESCRIPTIONS[0]
    sample_files = [
        "sample_fullstack_dev.txt",
        "sample_data_engineer.txt",
        "sample_junior_dev.txt",
    ]
    results: list[dict[str, Any]] = []
    for fname in sample_files:
        path = os.path.join(SAMPLE_DIR, fname)
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as fp:
            text = fp.read()
        res = analyze_resume(
            resume_text=text,
            filename=fname,
            job_description=sample_jd["description"],
            job_title=sample_jd["title"],
        )
        results.append(
            save_analysis(
                res,
                job_description=sample_jd["description"],
                resume_text=text,
                user_id=session["user_id"],
            )
        )

    if not results:
        return jsonify({"error": "Sample resume files were not found."}), 404

    comparison = _build_comparison_payload(results) if len(results) >= 2 else None
    return jsonify(
        {
            "results": results,
            "comparison": comparison,
            "job_title": sample_jd["title"],
            "job_description": sample_jd["description"],
            "errors": [],
        }
    )


@app.route("/api/history", methods=["GET"])
@login_required
def api_history() -> Response:
    search = request.args.get("search", "")
    grade = request.args.get("grade", "")
    jd_filter = request.args.get("jd_filter", "")
    sort = request.args.get("sort", "newest")
    try:
        limit = int(request.args.get("limit", "100"))
    except ValueError:
        limit = 100

    owner_id = None if session["role"] == "admin" else session["user_id"]
    items = list_analyses(
        search=search,
        grade=grade,
        jd_filter=jd_filter,
        sort=sort,
        limit=limit,
        user_id=owner_id,
    )
    stats = get_stats()
    return jsonify({"items": items, "stats": stats})


@app.route("/api/history/<int:analysis_id>", methods=["GET"])
@login_required
def api_get_history_item(analysis_id: int) -> tuple[Response, int] | Response:
    item = get_analysis(analysis_id)
    if not item:
        return jsonify({"error": "Analysis record not found."}), 404
    return jsonify(item)


@app.route("/api/history/<int:analysis_id>", methods=["DELETE"])
@login_required
def api_delete_history_item(analysis_id: int) -> tuple[Response, int] | Response:
    owner_id = None if session["role"] == "admin" else session["user_id"]
    deleted = delete_analysis(analysis_id, user_id=owner_id)
    if not deleted:
        return jsonify({"error": "Analysis record not found."}), 404
    return jsonify({"deleted": True, "id": analysis_id, "stats": get_stats()})


@app.route("/api/history", methods=["DELETE"])
@login_required
def api_clear_history() -> Response:
    owner_id = None if session["role"] == "admin" else session["user_id"]
    count = clear_analyses(user_id=owner_id)
    return jsonify({"cleared": count, "stats": get_stats()})


@app.route("/api/compare", methods=["POST"])
@login_required
def api_compare() -> tuple[Response, int] | Response:
    data = request.get_json(silent=True) or {}
    raw_ids = data.get("ids") or []
    try:
        ids = [int(i) for i in raw_ids]
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid analysis IDs."}), 400

    # Deduplicate while preserving order
    unique_ids: list[int] = []
    for i in ids:
        if i not in unique_ids:
            unique_ids.append(i)

    if len(unique_ids) < 2:
        return jsonify({"error": "Please select at least 2 resumes to compare."}), 400
    if len(unique_ids) > 5:
        return jsonify({"error": "You can compare up to 5 resumes at a time."}), 400

    items = get_analyses_by_ids(unique_ids)
    if len(items) < 2:
        return jsonify({"error": "Not enough saved analyses found for comparison."}), 404

    return jsonify(_build_comparison_payload(items))


@app.route("/api/export/compare", methods=["GET"])
@login_required
def api_export_compare_csv() -> tuple[Response, int] | Response:
    ids_param = request.args.get("ids", "")
    try:
        ids = [int(x.strip()) for x in ids_param.split(",") if x.strip()]
    except ValueError:
        return jsonify({"error": "Invalid ids parameter."}), 400

    items = get_analyses_by_ids(ids[:5])
    if not items:
        return jsonify({"error": "No matching analyses found."}), 404

    ranked = sorted(items, key=lambda x: x["overall_score"], reverse=True)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Rank",
            "Candidate",
            "Filename",
            "Target Role",
            "Overall ATS Score",
            "Grade",
            "JD Match %",
            "TF-IDF Similarity %",
            "Sections Score",
            "Skills Score",
            "Impact Score",
            "Action Verbs Score",
            "Contact Score",
            "Total Skills",
            "Quantified Metrics",
            "Word Count",
            "Matched Skills",
            "Missing JD Skills",
            "Analyzed At (UTC)",
        ]
    )
    for rank, item in enumerate(ranked, start=1):
        s = item["scores"]
        writer.writerow(
            [
                rank,
                item["candidate_name"],
                item["filename"],
                item["job_title"],
                s["overall"],
                item["grade"],
                "" if s["jd_match"] is None else s["jd_match"],
                "" if s["tfidf_similarity"] is None else s["tfidf_similarity"],
                s["sections"],
                s["skills"],
                s["impact"],
                s["style"],
                s["contact"],
                item["skills"]["total_count"],
                item["impact"]["metric_count"],
                item["readability"]["word_count"],
                "; ".join(item["skills"]["matched_skills"]),
                "; ".join(item["skills"]["missing_skills"]),
                item.get("created_at", ""),
            ]
        )

    csv_bytes = buf.getvalue().encode("utf-8-sig")
    return Response(
        csv_bytes,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=resume_comparison.csv"},
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=True)
