"""Pure local NLP Resume Analyzer engine (no external APIs required)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np

from .skills import extract_skills, flatten_skills, get_skill_category_map

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "done", "for", "from", "get", "got",
    "had", "has", "have", "he", "her", "here", "him", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "just", "like", "make", "may", "me", "more",
    "most", "my", "no", "not", "of", "on", "or", "other", "our", "out", "over",
    "per", "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "those", "to", "too", "up",
    "us", "use", "used", "using", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "will", "with", "within", "without", "would",
    "you", "your", "about", "across", "after", "all", "also", "any", "both",
    "each", "etc", "including", "job", "role", "position", "candidate", "team",
    "work", "working", "worked", "years", "year", "experience", "strong", "good",
    "ability", "skills", "skill", "knowledge", "required", "preferred", "plus",
    "must", "responsibilities", "requirements", "looking", "seeking", "join",
    "company", "help", "build", "building", "new", "well", "day", "time", "based",
    "related", "degree", "bachelor", "master", "equivalent", "minimum", "least",
}

SECTION_PATTERNS: dict[str, list[str]] = {
    "Summary": [
        r"\b(professional\s+)?summary\b",
        r"\b(career\s+)?objective\b",
        r"\babout\s+me\b",
        r"\bprofile\b",
    ],
    "Experience": [
        r"\b(work|professional|relevant|employment)\s+experience\b",
        r"\bexperience\b",
        r"\bemployment\s+history\b",
        r"\binternships?\b",
    ],
    "Education": [
        r"\beducation\b",
        r"\bacademic(\s+background)?\b",
        r"\bqualifications?\b",
    ],
    "Skills": [
        r"\b(technical|core|key|relevant)?\s*skills(\s+&\s+tools)?\b",
        r"\btechnologies\b",
        r"\bcompetencies\b",
        r"\btech\s+stack\b",
    ],
    "Projects": [
        r"\b(key|academic|personal|selected|notable)?\s*projects?\b",
    ],
    "Certifications": [
        r"\bcertifications?\b",
        r"\blicenses?(\s+&\s+certifications?)?\b",
        r"\bachievements?\b",
        r"\bawards?\b",
        r"\bhonors?\b",
    ],
}

STRONG_ACTION_VERBS = {
    "accelerated", "achieved", "architected", "automated", "built", "collaborated",
    "configured", "consolidated", "constructed", "converted", "coordinated",
    "created", "decreased", "delivered", "deployed", "designed", "developed",
    "devised", "diagnosed", "directed", "drove", "eliminated", "engineered",
    "enhanced", "established", "evaluated", "executed", "expanded", "expedited",
    "facilitated", "formulated", "generated", "guided", "headed", "implemented",
    "improved", "increased", "initiated", "innovated", "integrated", "introduced",
    "launched", "led", "maintained", "managed", "mentored", "migrated", "modeled",
    "modernized", "monitored", "negotiated", "optimized", "orchestrated", "overhauled",
    "partnered", "pioneered", "planned", "presented", "prioritized", "produced",
    "programmed", "published", "rebuilt", "redesigned", "reduced", "refactored",
    "reengineered", "resolved", "revamped", "scaled", "shipped", "simplified",
    "spearheaded", "standardized", "streamlined", "strengthened", "supervised",
    "supported", "surpassed", "tested", "trained", "transformed", "upgraded",
    "validated", "visualized",
}

WEAK_PHRASES = [
    "responsible for",
    "duties included",
    "worked on",
    "helped with",
    "assisted in",
    "tasked with",
    "in charge of",
    "familiar with",
    "various projects",
    "etc.",
    "hard worker",
    "team player",
    "go-getter",
    "synergy",
    "think outside the box",
    "references available upon request",
]

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(
    r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}"
    r"|(?:\+91[\s.-]?)?[6-9]\d{4}[\s.-]?\d{5}"
)
LINKEDIN_RE = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_-]+/?", re.IGNORECASE)
GITHUB_RE = re.compile(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9_-]+/?", re.IGNORECASE)
URL_RE = re.compile(r"https?://[^\s,;|]+", re.IGNORECASE)

# Matches quantified metrics such as 35%, $120K, 2.5x, 10,000+ users, 40ms, 3 months, etc.
METRIC_RE = re.compile(
    r"(?:\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*%)"
    r"|(?:[$€£₹]\s*\d+(?:,\d{3})*(?:\.\d+)?\s*[kKmMbB]?)"
    r"|(?:\b\d+(?:\.\d+)?\s*[xX]\b)"
    r"|(?:\b\d+(?:,\d{3})*\+?\s+(?:users|customers|clients|requests|records|rows|pages|apis|"
    r"endpoints|microservices|projects|engineers|developers|members|hours|days|weeks|"
    r"months|seconds|ms|minutes|pipelines|models|tests|downloads|stars|transactions|events)\b)"
    r"|(?:\b(?:reduced|increased|improved|boosted|cut|saved|grew|scaled|handled|processed)\b[^.\n]{0,40}\b\d+)",
    re.IGNORECASE,
)

BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•●▪◦‣–—]|\d+[.)])\s+(.+)")


def _tokenize(text: str) -> list[str]:
    """Tokenize text into meaningful lowercase alphanumeric terms."""
    raw = re.findall(r"[A-Za-z][A-Za-z0-9+#.-]*", text.lower())
    tokens: list[str] = []
    for tok in raw:
        tok = tok.strip(".-")
        if len(tok) < 2 or tok in STOPWORDS:
            continue
        if tok.isdigit():
            continue
        tokens.append(tok)
    return tokens


def _extract_ngrams(tokens: list[str], n: int) -> list[str]:
    if len(tokens) < n:
        return []
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def _compute_tfidf_cosine(doc_a: str, doc_b: str) -> float:
    """Compute TF-IDF cosine similarity between two texts using NumPy."""
    tokens_a = _tokenize(doc_a)
    tokens_b = _tokenize(doc_b)
    if not tokens_a or not tokens_b:
        return 0.0

    # Combine unigrams and bigrams for richer phrase overlap
    terms_a = tokens_a + _extract_ngrams(tokens_a, 2)
    terms_b = tokens_b + _extract_ngrams(tokens_b, 2)

    tf_a = Counter(terms_a)
    tf_b = Counter(terms_b)
    vocab = sorted(set(tf_a.keys()) | set(tf_b.keys()))
    if not vocab:
        return 0.0

    vec_a = np.zeros(len(vocab), dtype=np.float64)
    vec_b = np.zeros(len(vocab), dtype=np.float64)
    len_a = float(sum(tf_a.values()))
    len_b = float(sum(tf_b.values()))

    for idx, term in enumerate(vocab):
        count_a = tf_a.get(term, 0)
        count_b = tf_b.get(term, 0)
        df = (1 if count_a > 0 else 0) + (1 if count_b > 0 else 0)
        # Smoothed IDF that rewards shared terms while penalizing unmatched terms slightly
        idf = math.log((1 + 2) / (1 + df)) + 1.0
        # Slight boost for bigrams to reward exact phrase matches
        phrase_boost = 1.15 if " " in term else 1.0
        if count_a > 0:
            vec_a[idx] = (count_a / len_a) * idf * phrase_boost
        if count_b > 0:
            vec_b[idx] = (count_b / len_b) * idf * phrase_boost

    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0.0:
        return 0.0
    raw_sim = float(np.dot(vec_a, vec_b) / denom)
    # Real-world resume-vs-JD TF-IDF cosine similarity typically peaks around 0.45–0.65,
    # so scale smoothly onto a human-readable 0–100 percentage.
    scaled_sim = min(100.0, max(0.0, (raw_sim / 0.55) * 100.0))
    return round(scaled_sim, 1)


def _extract_jd_top_keywords(jd_text: str, resume_text: str, limit: int = 18) -> tuple[list[str], list[str]]:
    """Return (matched_keywords, missing_keywords) from the most important JD terms."""
    jd_tokens = _tokenize(jd_text)
    resume_token_set = set(_tokenize(resume_text))
    resume_lower = resume_text.lower()

    counts = Counter(jd_tokens)
    # Remove ultra-generic hiring words
    generic = {
        "experience", "ability", "strong", "knowledge", "preferred", "required",
        "qualifications", "responsibilities", "requirements", "developer", "engineer",
        "software", "senior", "junior", "candidate", "opportunity", "benefits",
        "salary", "location", "remote", "hybrid", "full", "part", "time", "degree",
        "computer", "science", "engineering", "field", "hands", "proven", "track",
        "record", "excellent", "environment", "fast", "paced", "etc", "high", "level",
        "end", "understanding", "tools", "technologies", "modern", "best", "practices",
    }
    candidates = [
        (word, freq)
        for word, freq in counts.most_common(60)
        if word not in generic and len(word) >= 3
    ]

    matched: list[str] = []
    missing: list[str] = []
    for word, _ in candidates:
        if word in resume_token_set or re.search(rf"\b{re.escape(word)}\b", resume_lower):
            if len(matched) < limit:
                matched.append(word)
        else:
            if len(missing) < limit:
                missing.append(word)
        if len(matched) >= limit and len(missing) >= limit:
            break

    return matched, missing


def _detect_candidate_name(text: str, fallback: str) -> str:
    """Heuristically guess candidate name from the top lines of a resume."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    skip_words = {
        "resume", "curriculum", "vitae", "cv", "summary", "objective",
        "experience", "education", "skills", "contact", "profile",
    }
    for line in lines[:5]:
        if EMAIL_RE.search(line) or PHONE_RE.search(line) or "http" in line.lower() or "linkedin" in line.lower():
            continue
        cleaned = re.sub(r"[|•·]+", " ", line).strip()
        words = cleaned.split()
        if 1 <= len(words) <= 4 and len(cleaned) <= 42:
            if all(re.match(r"^[A-Za-z][A-Za-z.'-]*$", w) for w in words):
                if not any(w.lower() in skip_words for w in words):
                    return cleaned.title() if cleaned.isupper() else cleaned
    return fallback


def _extract_contact_info(text: str) -> dict[str, Any]:
    emails = sorted(set(EMAIL_RE.findall(text)))
    phones = sorted({re.sub(r"\s+", " ", p).strip() for p in PHONE_RE.findall(text)})
    linkedin = LINKEDIN_RE.findall(text)
    github = GITHUB_RE.findall(text)

    other_urls: list[str] = []
    for url in URL_RE.findall(text):
        low = url.lower()
        if "linkedin.com" not in low and "github.com" not in low:
            cleaned = url.rstrip(".,;)")
            if cleaned not in other_urls:
                other_urls.append(cleaned)

    return {
        "email": emails[0] if emails else None,
        "phone": phones[0] if phones else None,
        "linkedin": linkedin[0] if linkedin else None,
        "github": github[0] if github else None,
        "portfolio": other_urls[0] if other_urls else None,
        "has_email": bool(emails),
        "has_phone": bool(phones),
        "has_linkedin": bool(linkedin),
        "has_github": bool(github),
        "has_portfolio": bool(other_urls),
    }


def _detect_sections(text: str) -> dict[str, bool]:
    """Detect presence of core resume sections using heading-biased matching."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    # Short heading-like lines get checked strictly first; fallback searches full text
    heading_lines = [line for line in lines if len(line) <= 60]
    heading_blob = "\n".join(heading_lines)

    detected: dict[str, bool] = {}
    for section, patterns in SECTION_PATTERNS.items():
        found = False
        for pat in patterns:
            if re.search(pat, heading_blob, re.IGNORECASE):
                found = True
                break
        if not found:
            # Relaxed fallback for inline formatted resumes
            for pat in patterns:
                if re.search(rf"(?:^|\n)\s*{pat}\s*[:\-–]?", text, re.IGNORECASE):
                    found = True
                    break
        detected[section] = found
    return detected


def _analyze_impact_and_verbs(text: str) -> dict[str, Any]:
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    metric_lines: list[str] = []
    total_metric_hits = 0

    for line in lines:
        matches = METRIC_RE.findall(line)
        if matches:
            total_metric_hits += len(matches)
            if len(line) >= 18 and line not in metric_lines and len(metric_lines) < 6:
                metric_lines.append(line[:180])

    words_lower = re.findall(r"[a-z]+", text.lower())
    word_set = set(words_lower)
    strong_verbs_found = sorted(word_set & STRONG_ACTION_VERBS)

    text_lower = text.lower()
    weak_phrases_found = [p for p in WEAK_PHRASES if p in text_lower]

    bullet_lines = [m.group(1) for line in lines if (m := BULLET_LINE_RE.match(line))]
    bullet_verb_starts = 0
    for b in bullet_lines:
        first_word_match = re.match(r"([A-Za-z]+)", b.strip())
        if first_word_match and first_word_match.group(1).lower() in STRONG_ACTION_VERBS:
            bullet_verb_starts += 1

    return {
        "metric_count": total_metric_hits,
        "metric_examples": metric_lines,
        "strong_verbs_found": strong_verbs_found[:20],
        "strong_verb_count": len(strong_verbs_found),
        "weak_phrases_found": weak_phrases_found,
        "bullet_count": len(bullet_lines),
        "bullet_verb_starts": bullet_verb_starts,
    }


def _compute_readability(text: str) -> dict[str, Any]:
    words = re.findall(r"[A-Za-z0-9+#'.-]+", text)
    word_count = len(words)
    sentences = [s.strip() for s in re.split(r"[.!?\n]+", text) if len(s.strip().split()) >= 4]
    sentence_count = max(1, len(sentences))
    avg_words_per_sentence = round(word_count / sentence_count, 1)
    est_pages = round(max(0.5, word_count / 450.0), 1)
    char_count = len(text)

    if word_count < 200:
        length_label = "Too Short"
    elif word_count <= 750:
        length_label = "Optimal (1–2 pages)"
    elif word_count <= 1150:
        length_label = "Good (2 pages)"
    else:
        length_label = "Verbose (Consider trimming)"

    return {
        "word_count": word_count,
        "char_count": char_count,
        "sentence_count": sentence_count,
        "avg_words_per_sentence": avg_words_per_sentence,
        "estimated_pages": est_pages,
        "length_label": length_label,
    }


def _score_to_grade(score: float) -> str:
    if score >= 90:
        return "A+"
    if score >= 82:
        return "A"
    if score >= 74:
        return "B+"
    if score >= 65:
        return "B"
    if score >= 52:
        return "C"
    return "D"


def _build_recommendations(
    has_jd: bool,
    contact: dict[str, Any],
    sections: dict[str, bool],
    skills_flat: list[str],
    missing_skills: list[str],
    missing_keywords: list[str],
    impact: dict[str, Any],
    readability: dict[str, Any],
    jd_match_score: float | None,
) -> list[dict[str, str]]:
    recs: list[dict[str, str]] = []

    def add(priority: str, title: str, detail: str, category: str) -> None:
        recs.append({"priority": priority, "title": title, "detail": detail, "category": category})

    if not contact["has_email"] or not contact["has_phone"]:
        missing_c = []
        if not contact["has_email"]:
            missing_c.append("email address")
        if not contact["has_phone"]:
            missing_c.append("phone number")
        add(
            "High",
            "Add missing contact details",
            f"Include a clear {', '.join(missing_c)} at the top of your resume so recruiters can reach you easily.",
            "Contact",
        )

    if not contact["has_linkedin"] and not contact["has_github"]:
        add(
            "Medium",
            "Include LinkedIn or GitHub profile",
            "Adding your LinkedIn profile and GitHub/portfolio URL increases credibility for technical and product roles.",
            "Contact",
        )

    missing_core_sections = [s for s in ("Experience", "Education", "Skills") if not sections.get(s)]
    if missing_core_sections:
        add(
            "High",
            f"Add core sections: {', '.join(missing_core_sections)}",
            "ATS parsers look for standard headings like Experience, Education, and Skills. Use clear, conventional section titles.",
            "Structure",
        )

    if not sections.get("Summary"):
        add(
            "Medium",
            "Add a concise Professional Summary",
            "A 2–3 line summary at the top highlighting your role, years of experience, and top skills helps recruiters scan faster.",
            "Structure",
        )

    if not sections.get("Projects"):
        add(
            "Low",
            "Highlight key projects",
            "Adding a Projects section with tech stacks and outcomes strengthens your profile, especially for engineering and AI roles.",
            "Structure",
        )

    if has_jd and missing_skills:
        top_missing = ", ".join(missing_skills[:6])
        priority = "High" if (jd_match_score or 0) < 65 else "Medium"
        add(
            priority,
            "Address missing Job Description skills",
            f"Consider adding genuine experience or projects demonstrating: {top_missing}.",
            "JD Match",
        )

    if has_jd and missing_keywords:
        top_kw = ", ".join(missing_keywords[:6])
        add(
            "Medium",
            "Weave in relevant JD keywords",
            f"These terms appear prominently in the job description but are missing from your resume: {top_kw}.",
            "Keywords",
        )

    if len(skills_flat) < 6:
        add(
            "High",
            "Expand your technical & domain skills section",
            "Only a few recognized skills were extracted. Group your skills clearly by Languages, Frameworks, Cloud/Tools, and Soft Skills.",
            "Skills",
        )

    if impact["metric_count"] < 3:
        add(
            "High",
            "Quantify more achievements with metrics",
            "Only "
            f"{impact['metric_count']} measurable metric(s) were detected. Use numbers (%, $, latency, users, time saved) to prove impact.",
            "Impact",
        )

    if impact["strong_verb_count"] < 6:
        add(
            "Medium",
            "Start bullets with stronger action verbs",
            "Use crisp leadership and engineering verbs such as Architected, Automated, Delivered, Optimized, Reduced, or Scaled.",
            "Style",
        )

    if impact["weak_phrases_found"]:
        examples = ", ".join(f'"{p}"' for p in impact["weak_phrases_found"][:4])
        add(
            "Medium",
            "Replace passive or cliché phrases",
            f"Swap weak phrases like {examples} with direct action + measurable outcome statements.",
            "Style",
        )

    if readability["word_count"] < 200:
        add(
            "High",
            "Resume content appears too brief",
            f"Only {readability['word_count']} words were detected. Expand your experience and project descriptions with specific outcomes.",
            "Length",
        )
    elif readability["word_count"] > 1150:
        add(
            "Low",
            "Tighten resume length for faster scanning",
            f"Your resume has {readability['word_count']} words. Trim older or repetitive bullets to stay crisp (typically 1–2 pages).",
            "Length",
        )

    if not recs:
        add(
            "Low",
            "Strong ATS readiness — tailor per application",
            "Your resume covers core sections, skills, and quantified impact well. Fine-tune your summary and top bullets for each target role.",
            "Polish",
        )

    order = {"High": 0, "Medium": 1, "Low": 2}
    recs.sort(key=lambda r: order.get(r["priority"], 3))
    return recs


def analyze_resume(
    resume_text: str,
    filename: str = "pasted_resume.txt",
    job_description: str = "",
    job_title: str = "",
    candidate_name: str = "",
) -> dict[str, Any]:
    """Run complete local NLP resume analysis and return structured JSON-ready metrics."""
    text = (resume_text or "").strip()
    jd = (job_description or "").strip()
    has_jd = len(jd) >= 25

    fallback_name = re.sub(r"\.[^.]+$", "", filename).replace("_", " ").replace("-", " ").strip().title()
    resolved_name = candidate_name.strip() or _detect_candidate_name(text, fallback_name or "Candidate")

    contact = _extract_contact_info(text)
    sections = _detect_sections(text)
    skills_by_category = extract_skills(text)
    skills_flat = flatten_skills(skills_by_category)
    impact = _analyze_impact_and_verbs(text)
    readability = _compute_readability(text)

    # 1. Section completeness (0-100)
    section_weights = {
        "Experience": 28,
        "Education": 20,
        "Skills": 22,
        "Summary": 12,
        "Projects": 10,
        "Certifications": 8,
    }
    section_score = float(sum(w for sec, w in section_weights.items() if sections.get(sec)))

    # 2. Contact & Formatting (0-100)
    contact_score = 0.0
    if contact["has_email"]:
        contact_score += 32
    if contact["has_phone"]:
        contact_score += 24
    if contact["has_linkedin"]:
        contact_score += 18
    if contact["has_github"] or contact["has_portfolio"]:
        contact_score += 12
    # Bonus for healthy word count and bullet usage
    if 220 <= readability["word_count"] <= 1150:
        contact_score += 10
    elif readability["word_count"] >= 140:
        contact_score += 5
    if impact["bullet_count"] >= 3:
        contact_score += 4
    contact_score = min(100.0, contact_score)

    # 3. Skills strength (0-100)
    category_diversity = len(skills_by_category)
    skills_strength = min(100.0, len(skills_flat) * 4.5 + category_diversity * 6.0)

    # 4. Impact & Metrics (0-100)
    impact_score = min(100.0, impact["metric_count"] * 15.0 + (15.0 if impact["metric_count"] > 0 else 0.0))

    # 5. Action Verbs & Style (0-100)
    verb_base = min(85.0, impact["strong_verb_count"] * 7.5)
    bullet_bonus = 15.0 if impact["bullet_verb_starts"] >= 3 else impact["bullet_verb_starts"] * 5.0
    weak_penalty = min(35.0, len(impact["weak_phrases_found"]) * 8.0)
    style_score = max(0.0, min(100.0, verb_base + bullet_bonus - weak_penalty))

    # 6. Job Description Match (TF-IDF + Skill overlap)
    jd_match_score: float | None = None
    tfidf_similarity: float | None = None
    skill_match_pct: float | None = None
    jd_skills: list[str] = []
    matched_skills: list[str] = []
    missing_skills: list[str] = []
    matched_keywords: list[str] = []
    missing_keywords: list[str] = []
    cat_map = get_skill_category_map()

    if has_jd:
        tfidf_similarity = _compute_tfidf_cosine(text, jd)
        jd_skills_cat = extract_skills(jd)
        jd_skills = flatten_skills(jd_skills_cat)
        resume_skill_set = set(skills_flat)

        matched_skills = [s for s in jd_skills if s in resume_skill_set]
        missing_skills = [s for s in jd_skills if s not in resume_skill_set]

        if jd_skills:
            skill_match_pct = round((len(matched_skills) / len(jd_skills)) * 100.0, 1)
        else:
            skill_match_pct = tfidf_similarity

        matched_keywords, missing_keywords = _extract_jd_top_keywords(jd, text)
        kw_total = len(matched_keywords) + len(missing_keywords)
        kw_pct = (len(matched_keywords) / kw_total * 100.0) if kw_total else tfidf_similarity

        # Calibrated blend: skills overlap + TF-IDF similarity + top JD keyword coverage
        jd_match_score = round(
            min(100.0, skill_match_pct * 0.50 + tfidf_similarity * 0.30 + kw_pct * 0.20),
            1,
        )

    # Overall ATS Readiness Score
    if has_jd and jd_match_score is not None:
        overall_score = (
            jd_match_score * 0.35
            + section_score * 0.18
            + skills_strength * 0.14
            + impact_score * 0.13
            + style_score * 0.10
            + contact_score * 0.10
        )
    else:
        overall_score = (
            section_score * 0.28
            + skills_strength * 0.22
            + impact_score * 0.20
            + style_score * 0.15
            + contact_score * 0.15
        )

    overall_score = round(min(100.0, max(0.0, overall_score)), 1)
    grade = _score_to_grade(overall_score)

    recommendations = _build_recommendations(
        has_jd=has_jd,
        contact=contact,
        sections=sections,
        skills_flat=skills_flat,
        missing_skills=missing_skills,
        missing_keywords=missing_keywords,
        impact=impact,
        readability=readability,
        jd_match_score=jd_match_score,
    )

    if has_jd:
        summary_text = (
            f"{resolved_name} scored {overall_score}/100 ({grade}) overall with a "
            f"{jd_match_score}% Job Description match ({len(matched_skills)}/{len(jd_skills)} JD skills matched) "
            f"and {len(skills_flat)} total skills detected."
        )
    else:
        summary_text = (
            f"{resolved_name} scored {overall_score}/100 ({grade}) for general ATS readiness, "
            f"with {len(skills_flat)} skills across {len(skills_by_category)} categories "
            f"and {impact['metric_count']} quantified metric(s)."
        )

    missing_skills_grouped: dict[str, list[str]] = {}
    for sk in missing_skills:
        cat = cat_map.get(sk, "Other")
        missing_skills_grouped.setdefault(cat, []).append(sk)

    return {
        "candidate_name": resolved_name,
        "filename": filename,
        "job_title": job_title.strip() or ("General ATS Check" if not has_jd else "Target Role"),
        "has_jd": has_jd,
        "overall_score": overall_score,
        "grade": grade,
        "summary": summary_text,
        "scores": {
            "overall": overall_score,
            "jd_match": jd_match_score,
            "tfidf_similarity": tfidf_similarity,
            "skill_match": skill_match_pct,
            "sections": round(section_score, 1),
            "skills": round(skills_strength, 1),
            "impact": round(impact_score, 1),
            "style": round(style_score, 1),
            "contact": round(contact_score, 1),
        },
        "contact": contact,
        "sections": sections,
        "skills": {
            "by_category": skills_by_category,
            "all": skills_flat,
            "total_count": len(skills_flat),
            "jd_skills": jd_skills,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "missing_by_category": missing_skills_grouped,
        },
        "keywords": {
            "matched": matched_keywords,
            "missing": missing_keywords,
        },
        "impact": impact,
        "readability": readability,
        "recommendations": recommendations,
    }
