# AI Resume Analyzer (Local NLP • Flask • SQLite)

A full-stack **AI Resume Analyzer** built with **Python, Flask, HTML/CSS/JS, and pure local NLP** — no paid API keys or internet calls required.

## Features
- **Multi-format parsing**: Upload **PDF**, **DOCX**, or **TXT** resumes (drag & drop or file picker) or paste resume text directly.
- **Pure Local NLP Analysis (No API Key)**:
  - **Overall ATS Readiness Score (0–100)** & Letter Grade (A+ to D)
  - **Job Description (JD) Match**: TF-IDF + bigram cosine similarity (NumPy), matched vs missing skills, and missing JD keywords
  - **Categorized Skill Extraction**: Languages, Frameworks, Data/AI/ML, Databases, Cloud/DevOps, Tools & Practices, and Soft Skills
  - **Section Detection**: Summary, Experience, Education, Skills, Projects, Certifications
  - **Impact & Metrics Detection**: Identifies quantified results (`%`, `$`, `x`, scale numbers)
  - **Action Verbs & Style Audit**: Strong engineering/leadership verbs vs weak passive phrases
  - **Contact & Readability Checks**: Email, phone, LinkedIn, GitHub, word count, estimated pages
  - **Prioritized Actionable Recommendations** (High / Medium / Low)
- **Analysis History (SQLite)**:
  - Persists every analyzed resume locally in `data/resume_analyzer.db`
  - Search, filter by grade or JD match, sort by date or score, view full saved reports, delete entries
- **Multi-Resume Comparison**:
  - Upload multiple resumes at once OR pick any 2–5 saved resumes from History
  - Top-ranked winner summary & score delta
  - Side-by-side metric comparison matrix with winner highlights
  - Grouped horizontal comparison bar chart
  - Skills overlap & gap matrix (shared skills, unique standout skills, JD-matched vs missing)
  - **Export comparison to CSV** and print/JSON report export
- **1-Click Sample Demo**: Built-in sample resumes and Job Description templates to try everything immediately.

## Tech Stack
- **Backend**: Python 3.13, Flask, SQLite (`sqlite3`)
- **Parsing**: `pdfplumber`, `PyPDF2`, `python-docx`
- **Local NLP**: Custom TF-IDF + bigram cosine similarity (`numpy`), curated skills taxonomy with alias normalization, regex/heuristic detectors
- **Frontend**: Vanilla HTML5, CSS3, ES6 JavaScript (zero build step)

## Quick Start
```bash
pip install -r requirements.txt
python app.py
```
Then open `http://127.0.0.1:5000` in your browser.

## Authentication
- Users can register and sign in with email/password.
- Default administrator: `admin@resume.local`
- Default administrator password: `Admin@123`
- Change the default password or configure a secret key before production use:
  `set FLASK_SECRET_KEY=your-long-random-secret`
- Optional Google login requires:
  `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET`
  Create a Web application OAuth client in Google Cloud and add
  `http://127.0.0.1:5000/auth/google/callback` as an authorized redirect URI.
  In PowerShell, set both values before starting the app:
  ```powershell
  $env:GOOGLE_CLIENT_ID = "your-client-id"
  $env:GOOGLE_CLIENT_SECRET = "your-client-secret"
  python app.py
  ```
