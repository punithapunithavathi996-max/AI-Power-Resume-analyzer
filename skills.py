"""Curated, categorized skills taxonomy with alias normalization for local NLP."""

from __future__ import annotations

import re

# Mapping of category -> canonical skill name -> list of matching aliases (lowercase)
SKILL_TAXONOMY: dict[str, dict[str, list[str]]] = {
    "Programming Languages": {
        "Python": ["python", "python3", "py"],
        "JavaScript": ["javascript", "js", "ecmascript", "es6"],
        "TypeScript": ["typescript", "ts"],
        "Java": ["java", "core java", "java 8", "java 11", "java 17"],
        "C++": ["c++", "cpp"],
        "C": ["c language", "ansi c"],
        "C#": ["c#", "csharp", "c sharp"],
        "Go": ["golang", "go lang"],
        "Rust": ["rust"],
        "PHP": ["php"],
        "Ruby": ["ruby"],
        "Swift": ["swift"],
        "Kotlin": ["kotlin"],
        "Scala": ["scala"],
        "R": ["r programming", "r language"],
        "SQL": ["sql", "pl/sql", "t-sql", "tsql"],
        "Bash": ["bash", "shell scripting", "shell script"],
        "PowerShell": ["powershell"],
        "HTML": ["html", "html5"],
        "CSS": ["css", "css3", "scss", "sass"],
        "MATLAB": ["matlab"],
        "Dart": ["dart"],
    },
    "Frameworks & Libraries": {
        "React": ["react", "reactjs", "react.js"],
        "Next.js": ["next.js", "nextjs"],
        "Vue.js": ["vue", "vuejs", "vue.js"],
        "Angular": ["angular", "angularjs"],
        "Svelte": ["svelte", "sveltekit"],
        "Node.js": ["node.js", "nodejs", "node js"],
        "Express.js": ["express.js", "expressjs", "express"],
        "Flask": ["flask"],
        "Django": ["django", "drf", "django rest framework"],
        "FastAPI": ["fastapi", "fast api"],
        "Spring Boot": ["spring boot", "springboot", "spring framework"],
        ".NET": [".net", "dotnet", "asp.net", "asp.net core"],
        "Laravel": ["laravel"],
        "Tailwind CSS": ["tailwind", "tailwindcss", "tailwind css"],
        "Bootstrap": ["bootstrap"],
        "GraphQL": ["graphql"],
        "REST API": ["rest api", "restful", "rest apis", "restful api", "restful apis"],
        "gRPC": ["grpc"],
        "Redux": ["redux", "redux toolkit"],
        "jQuery": ["jquery"],
        "Flutter": ["flutter"],
        "React Native": ["react native"],
        "Microservices": ["microservices", "microservice"],
        "pytest": ["pytest", "unittest"],
        "Jest": ["jest", "vitest", "mocha"],
        "Cypress": ["cypress"],
        "Playwright": ["playwright"],
        "Selenium": ["selenium"],
    },
    "Data, AI & ML": {
        "Machine Learning": ["machine learning", "ml"],
        "Deep Learning": ["deep learning", "neural networks", "cnn", "rnn", "transformer"],
        "NLP": ["nlp", "natural language processing"],
        "Computer Vision": ["computer vision", "opencv", "object detection", "image segmentation"],
        "Generative AI": ["generative ai", "genai", "gen ai", "llm", "llms", "large language models"],
        "RAG": ["rag", "retrieval augmented generation"],
        "PyTorch": ["pytorch", "torch"],
        "TensorFlow": ["tensorflow"],
        "Keras": ["keras"],
        "Scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
        "Pandas": ["pandas"],
        "NumPy": ["numpy"],
        "SciPy": ["scipy"],
        "Matplotlib": ["matplotlib", "seaborn", "plotly"],
        "Hugging Face": ["hugging face", "huggingface", "transformers"],
        "LangChain": ["langchain", "langgraph"],
        "spaCy": ["spacy"],
        "NLTK": ["nltk"],
        "XGBoost": ["xgboost", "lightgbm", "catboost"],
        "Feature Engineering": ["feature engineering"],
        "Statistical Analysis": ["statistics", "statistical analysis", "a/b testing", "hypothesis testing"],
        "Data Visualization": ["data visualization", "power bi", "powerbi", "tableau", "looker"],
        "ETL": ["etl", "elt", "data pipeline", "data pipelines"],
        "Apache Spark": ["apache spark", "pyspark", "spark"],
        "Apache Airflow": ["airflow", "apache airflow"],
        "Kafka": ["kafka", "apache kafka"],
        "dbt": ["dbt"],
        "BigQuery": ["bigquery"],
        "Snowflake": ["snowflake"],
        "Excel": ["excel", "microsoft excel", "pivot tables"],
    },
    "Databases": {
        "PostgreSQL": ["postgresql", "postgres"],
        "MySQL": ["mysql"],
        "SQLite": ["sqlite"],
        "MongoDB": ["mongodb", "mongo"],
        "Redis": ["redis"],
        "Oracle": ["oracle db", "oracle database"],
        "SQL Server": ["sql server", "mssql", "microsoft sql server"],
        "Elasticsearch": ["elasticsearch", "elastic search"],
        "DynamoDB": ["dynamodb"],
        "Firebase": ["firebase", "firestore"],
        "Supabase": ["supabase"],
        "Cassandra": ["cassandra"],
        "Neo4j": ["neo4j"],
        "Vector Database": ["vector database", "chromadb", "pinecone", "faiss", "qdrant", "weaviate"],
    },
    "Cloud & DevOps": {
        "AWS": ["aws", "amazon web services", "ec2", "s3", "lambda", "ecs", "eks", "rds"],
        "Azure": ["azure", "microsoft azure"],
        "GCP": ["gcp", "google cloud", "google cloud platform"],
        "Docker": ["docker", "containerization"],
        "Kubernetes": ["kubernetes", "k8s"],
        "Terraform": ["terraform", "iac", "infrastructure as code"],
        "Ansible": ["ansible"],
        "Jenkins": ["jenkins"],
        "GitHub Actions": ["github actions"],
        "GitLab CI": ["gitlab ci", "gitlab ci/cd"],
        "CI/CD": ["ci/cd", "cicd", "continuous integration", "continuous deployment"],
        "Linux": ["linux", "ubuntu", "debian", "centos"],
        "Nginx": ["nginx", "apache"],
        "Prometheus": ["prometheus"],
        "Grafana": ["grafana"],
        "Datadog": ["datadog"],
        "Cloudflare": ["cloudflare"],
        "Vercel": ["vercel", "netlify", "render", "heroku"],
        "Serverless": ["serverless"],
    },
    "Tools & Practices": {
        "Git": ["git"],
        "GitHub": ["github"],
        "GitLab": ["gitlab"],
        "Bitbucket": ["bitbucket"],
        "Jira": ["jira"],
        "Confluence": ["confluence"],
        "Postman": ["postman"],
        "Figma": ["figma"],
        "VS Code": ["vs code", "vscode"],
        "Agile": ["agile", "scrum", "kanban"],
        "TDD": ["tdd", "test driven development", "test-driven development"],
        "System Design": ["system design", "distributed systems", "scalability"],
        "OOP": ["oop", "object oriented programming", "object-oriented"],
        "Data Structures & Algorithms": ["dsa", "data structures", "algorithms"],
        "Security": ["owasp", "cybersecurity", "oauth", "jwt", "rbac", "ssl", "tls"],
        "Unit Testing": ["unit testing", "integration testing", "automated testing"],
        "Code Review": ["code review", "code reviews"],
        "Technical Documentation": ["documentation", "technical writing", "swagger", "openapi"],
    },
    "Soft Skills": {
        "Leadership": ["leadership", "team lead", "led a team", "mentoring", "mentorship"],
        "Communication": ["communication", "stakeholder communication", "presentation"],
        "Collaboration": ["collaboration", "cross-functional", "teamwork"],
        "Problem Solving": ["problem solving", "problem-solving", "analytical thinking", "troubleshooting"],
        "Project Management": ["project management", "product roadmap", "stakeholder management"],
        "Adaptability": ["adaptability", "fast learner", "self-starter"],
        "Time Management": ["time management", "prioritization"],
        "Critical Thinking": ["critical thinking", "decision making"],
        "Ownership": ["ownership", "accountability", "initiative"],
    },
}

# Precompile regex patterns for accurate whole-token / phrase matching
_COMPILED_SKILLS: list[tuple[str, str, re.Pattern[str]]] = []


def _build_skill_pattern(alias: str) -> re.Pattern[str]:
    escaped = re.escape(alias)
    # Use custom boundary rules so tokens like C++, C#, .NET, Node.js match cleanly
    left = r"(?<![A-Za-z0-9])"
    right = r"(?![A-Za-z0-9+#])"
    return re.compile(f"{left}{escaped}{right}", re.IGNORECASE)


for _category, _skills in SKILL_TAXONOMY.items():
    for _canonical, _aliases in _skills.items():
        # Match longer aliases first for clarity
        for _alias in sorted(set(_aliases), key=len, reverse=True):
            _COMPILED_SKILLS.append((_category, _canonical, _build_skill_pattern(_alias)))


def extract_skills(text: str) -> dict[str, list[str]]:
    """Extract normalized skills grouped by category from raw text."""
    found: dict[str, set[str]] = {cat: set() for cat in SKILL_TAXONOMY}
    if not text:
        return {}

    for category, canonical, pattern in _COMPILED_SKILLS:
        if canonical in found[category]:
            continue
        if pattern.search(text):
            found[category].add(canonical)

    # Return only non-empty categories with sorted skills
    return {cat: sorted(skills) for cat, skills in found.items() if skills}


def flatten_skills(categorized: dict[str, list[str]]) -> list[str]:
    """Return a sorted flat list of unique skill names across all categories."""
    seen: set[str] = set()
    result: list[str] = []
    for skills in categorized.values():
        for skill in skills:
            if skill not in seen:
                seen.add(skill)
                result.append(skill)
    return sorted(result)


def get_skill_category_map() -> dict[str, str]:
    """Return canonical skill -> category mapping."""
    mapping: dict[str, str] = {}
    for cat, skills in SKILL_TAXONOMY.items():
        for canonical in skills:
            mapping[canonical] = cat
    return mapping
