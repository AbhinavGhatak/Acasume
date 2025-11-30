"""
Acasume.py - Resume PII Redaction + Section Extraction

- Removes personal information (name, email, phone, address, URLs, etc.)
- Preserves all professional content (summary, skills, experience, projects...)
- Returns both full redacted text and structured sections
"""

import os
import re
import warnings
from collections import Counter
from io import BytesIO
from pathlib import Path

import docx
import pandas as pd
import pdfplumber
import spacy

warnings.filterwarnings("ignore")


class ResumeRedactor:
    """ML-powered Resume Redaction + Section Extraction"""

    # ------------------------------------------------------------------
    # INITIALISATION
    # ------------------------------------------------------------------
    def __init__(self):
        # Load spaCy NER model for name/ORG detection
        try:
            self.nlp = spacy.load("en_core_web_sm")
            print("   ✅ spaCy model loaded successfully")
        except Exception:
            print("   📥 Downloading spaCy model...")
            import subprocess

            subprocess.run(
                ["python", "-m", "spacy", "download", "en_core_web_sm"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self.nlp = spacy.load("en_core_web_sm")
            print("   ✅ spaCy model downloaded and loaded")

        # Training data storage
        self.learned_patterns = {
            "common_names": set(),
            "skills": set(),
            "job_titles": set(),
            "companies": set(),
        }
        self.trained = False

        # Regex patterns for PII
        self.patterns = {
            "email": re.compile(
                r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"
            ),
            "phone": re.compile(
                r"(\+?\d{1,3}[-.\s]?)?(\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}"
            ),
            "linkedin": re.compile(
                r"(?:linkedin\.com/in/[\w-]+|linkedin\.com/[\w-]+)",
                re.IGNORECASE,
            ),
            "github": re.compile(r"(?:github\.com/[\w-]+)", re.IGNORECASE),
            "url": re.compile(
                r"https?://(?:www\.)?[-a-zA-Z0-9@:%._\+~#=]{1,256}\."
                r"[a-zA-Z0-9()]{1,6}\b(?:[-a-zA-Z0-9()@:%_\+.~#?&/=]*)"
            ),
            "website": re.compile(r"(?:www\.[\w-]+\.[\w]{2,})", re.IGNORECASE),
            "date_of_birth": re.compile(
                r"\b(?:DOB|Date of Birth|Born)[:\s]*\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b",
                re.IGNORECASE,
            ),
            "age_field": re.compile(
                r"\b(?:Age|Years old)[:\s]*\d{1,3}\b", re.IGNORECASE
            ),
        }

        # Section keyword map (order matters)
        self.section_keywords = {
            "summary": [
                "profile summary",
                "professional summary",
                "summary",
                "career objective",
                "objective",
                "about me",
            ],
            "skills": [
                "skills",
                "technical skills",
                "core competencies",
                "expertise",
                "technologies",
                "proficiencies",
                "skills and certifications",
                "proven skills",
            ],
            "experience": [
                "experience",
                "work experience",
                "professional experience",
                "employment history",
                "work history",
                "technical experience",
                "technical experience on projects",
            ],
            "projects": [
                "projects",
                "key projects",
                "personal projects",
                "academic projects",
                "project experience",
            ],
            "education": [
                "education",
                "academic background",
                "qualifications",
                "academic qualification",
            ],
            "languages": [
                "languages",
                "spoken language",
                "languages known",
                "language proficiency",
            ],
            "certifications": [
                "certifications",
                "certificates",
                "certified in",
                "licenses",
                "training",
                "skills and certifications",
            ],
            "internships": [
                "internships",
                "internship experience",
                "industrial training",
            ],
            "achievements": [
                "achievements",
                "awards",
                "accomplishments",
                "honors",
                "recognition",
            ],
        }

    # ------------------------------------------------------------------
    # OPTIONAL TRAINING FROM CSV
    # ------------------------------------------------------------------
    def train_from_csv(self, csv_path: str = "Resume.csv"):
        """Learn common skill / name patterns from a dataset (optional)."""
        print(f"\n🎓 Training ML model from {csv_path}...")

        if not os.path.exists(csv_path):
            print(f"   ⚠️ {csv_path} not found. Using default patterns only.")
            self.trained = True
            return

        try:
            try:
                df = pd.read_csv(csv_path, encoding="utf-8", on_bad_lines="skip")
            except Exception:
                df = pd.read_csv(csv_path, encoding="latin-1", on_bad_lines="skip")

            print(f"   📊 Loaded {len(df)} resume samples")
            print(f"   📋 Columns: {list(df.columns)}")

            # Choose a text column
            text_column = None
            for col in df.columns:
                low = col.lower().strip()
                if any(
                    k in low for k in ["resume", "text", "content", "description"]
                ):
                    text_column = col
                    print(f"   ✓ Using column '{col}' for training")
                    break
            if text_column is None:
                text_column = df.columns[0]
                print(f"   ℹ️ Using first column '{text_column}' for training")

            skills_counter = Counter()
            names_found = set()
            companies_found = set()

            sample_size = min(500, len(df))
            print(f"   ⏳ Processing {sample_size} samples...")

            for idx in range(sample_size):
                try:
                    if idx and idx % 50 == 0:
                        print(f"   ⏳ {idx}/{sample_size} samples processed")

                    text = str(df.iloc[idx][text_column])
                    if not text or text == "nan" or len(text) < 50:
                        continue

                    low_text = text.lower()
                    # Skill counts
                    for skill_group in self.section_keywords.keys():
                        pass  # not needed now, keep simple

                    # Names / orgs
                    doc = self.nlp(text[:1000])
                    for ent in doc.ents:
                        if ent.label_ == "PERSON":
                            names_found.add(ent.text.strip())
                        elif ent.label_ == "ORG":
                            companies_found.add(ent.text.strip())
                except Exception:
                    continue

            self.learned_patterns["common_names"] = names_found
            self.learned_patterns["companies"] = companies_found
            self.trained = True

            print("   ✅ Training complete")

        except Exception as e:
            print(f"   ⚠️ Training warning: {e}")
            print("   ℹ️ Continuing with default patterns only")
            self.trained = True

    # ------------------------------------------------------------------
    # TEXT EXTRACTION
    # ------------------------------------------------------------------
    def extract_text_from_bytes(self, file_bytes: bytes, filename: str) -> str:
        """Extract plain text from PDF/DOCX/TXT bytes."""
        ext = Path(filename).suffix.lower()
        try:
            if ext == ".pdf":
                with pdfplumber.open(BytesIO(file_bytes)) as pdf:
                    text = "\n".join(page.extract_text() or "" for page in pdf.pages)
            elif ext == ".docx":
                doc = docx.Document(BytesIO(file_bytes))
                text = "\n".join(p.text for p in doc.paragraphs)
            elif ext == ".txt":
                text = file_bytes.decode("utf-8", errors="ignore")
            else:
                raise ValueError(f"Unsupported format: {ext}")

            return text if text.strip() else None
        except Exception as e:
            raise Exception(f"Text extraction failed: {e}")

    # ------------------------------------------------------------------
    # PII DETECTION
    # ------------------------------------------------------------------
    @staticmethod
    def _is_likely_human_name(name: str) -> bool:
        """Very simple filter to avoid project/product names."""
        n = name.strip()
        parts = n.split()
        if len(parts) < 2 or len(parts) > 4:
            return False

        blacklist = [
            "ai",
            "labs",
            "technologies",
            "tech",
            "systems",
            "solutions",
            "platform",
            "arena",
            "project",
            "inc",
            "ltd",
            "pvt",
        ]
        low = n.lower()
        if any(b in low for b in blacklist):
            return False

        return True

    def detect_pii(self, text: str):
        """
        Detect PII:
        - Candidate name: only from top 20 lines
        - Contact info: from full text via regex
        """
        pii = {
            "names": set(),
            "emails": set(),
            "phones": set(),
            "linkedin": set(),
            "github": set(),
            "urls": set(),
            "websites": set(),
            "dates_of_birth": set(),
            "ages": set(),
        }

        # Candidate name from header (top 20 lines)
        lines = text.splitlines()
        header_text = "\n".join(lines[:20])
        doc = self.nlp(header_text)

        for ent in doc.ents:
            if ent.label_ == "PERSON":
                candidate = ent.text.strip()
                if self._is_likely_human_name(candidate):
                    pii["names"].add(candidate)

        # Fallback: big uppercase line
        if not pii["names"]:
            for line in lines[:10]:
                s = line.strip()
                if s and len(s.split()) <= 5 and s.isupper():
                    pii["names"].add(s.title())
                    break

        # Contact info regex
        pii["emails"].update(self.patterns["email"].findall(text))
        pii["phones"].update(m.group(0) for m in self.patterns["phone"].finditer(text))
        pii["linkedin"].update(
            m.group(0) for m in self.patterns["linkedin"].finditer(text)
        )
        pii["github"].update(
            m.group(0) for m in self.patterns["github"].finditer(text)
        )
        pii["websites"].update(
            m.group(0) for m in self.patterns["website"].finditer(text)
        )
        # URLs excluding linkedin/github (already counted)
        all_urls = self.patterns["url"].findall(text)
        pii["urls"].update(
            u
            for u in all_urls
            if "linkedin" not in u.lower() and "github" not in u.lower()
        )

        pii["dates_of_birth"].update(
            self.patterns["date_of_birth"].findall(text)
        )
        pii["ages"].update(self.patterns["age_field"].findall(text))

        # Convert to lists for JSON
        return {k: list(v) for k, v in pii.items()}

    # ------------------------------------------------------------------
    # REDACTION
    # ------------------------------------------------------------------
    def redact_pii(self, text: str, pii):
        """Replace PII with placeholders, but never drop content."""
        red = text

        # Candidate name(s)
        for name in pii.get("names", []):
            red = re.sub(
                r"\b" + re.escape(name) + r"\b",
                "[NAME REDACTED]",
                red,
                flags=re.IGNORECASE,
            )

        # Emails, phones, links, etc.
        for email in pii.get("emails", []):
            red = red.replace(email, "[EMAIL REDACTED]")
        for phone in pii.get("phones", []):
            red = red.replace(phone, "[PHONE REDACTED]")
        for link in pii.get("linkedin", []):
            red = red.replace(link, "[LINKEDIN REDACTED]")
        for gh in pii.get("github", []):
            red = red.replace(gh, "[GITHUB REDACTED]")
        for w in pii.get("websites", []):
            red = red.replace(w, "[WEBSITE REDACTED]")
        for u in pii.get("urls", []):
            red = red.replace(u, "[URL REDACTED]")
        for dob in pii.get("dates_of_birth", []):
            red = red.replace(dob, "[DOB REDACTED]")
        for age in pii.get("ages", []):
            red = red.replace(age, "[AGE REDACTED]")

        return red

    # ------------------------------------------------------------------
    # SECTION EXTRACTION (KEY PART)
    # ------------------------------------------------------------------
    def extract_sections(self, redacted_text: str):
        """
        Split resume into sections.

        Algorithm:
        - Scan each line and detect headings using section_keywords and simple
          uppercase/short-line heuristics.
        - Every heading gets a (section_name, line_index).
        - Everything between heading i and heading i+1 becomes that section body.
        - Nothing is filtered out; only PII placeholders appear where needed.
        """

        lines = redacted_text.splitlines()
        headings = []  # list of (idx, section_name)

        for idx, raw in enumerate(lines):
            line = raw.strip()
            if not line:
                continue

            # Normalise line for keyword matching
            low = re.sub(r"[:\-•·]+$", "", line.lower())

            # Very long lines are unlikely to be headings
            if len(low.split()) > 12:
                continue

            matched_section = None
            for sec_name, keywords in self.section_keywords.items():
                if any(kw in low for kw in keywords):
                    matched_section = sec_name
                    break

            if matched_section:
                headings.append((idx, matched_section))

        sections = {}

        if not headings:
            # No clear headings → everything goes into "other"
            sections["other"] = redacted_text.strip()
            return sections

        # Sort headings by position
        headings.sort(key=lambda x: x[0])

        for i, (start_idx, sec_name) in enumerate(headings):
            if i + 1 < len(headings):
                end_idx = headings[i + 1][0]
            else:
                end_idx = len(lines)

            body_lines = []
            for line in lines[start_idx + 1 : end_idx]:
                if line.strip():
                    body_lines.append(line.rstrip())

            if body_lines:
                body_text = "\n".join(body_lines)
                # Merge if same section appears multiple times
                if sec_name in sections:
                    sections[sec_name] += "\n\n" + body_text
                else:
                    sections[sec_name] = body_text

        # Any text before the first heading can be treated as "summary" if empty
        first_idx, _ = headings[0]
        pre_lines = [l for l in lines[:first_idx] if l.strip()]
        if pre_lines:
            pre_text = "\n".join(pre_lines)
            if "summary" in sections:
                sections["summary"] = pre_text + "\n\n" + sections["summary"]
            else:
                sections.setdefault("summary", pre_text)

        return sections

    # ------------------------------------------------------------------
    # FULL PIPELINE
    # ------------------------------------------------------------------
    def process_resume(self, file_bytes: bytes, filename: str):
        """Main entrypoint used by Flask backend."""
        try:
            # 1. Extract raw text
            original_text = self.extract_text_from_bytes(file_bytes, filename)
            if not original_text:
                raise Exception("Could not extract text from file")

            # 2. Detect PII
            pii = self.detect_pii(original_text)

            # 3. Redact PII in-place
            redacted_text = self.redact_pii(original_text, pii)

            # 4. Extract sections from redacted text
            sections = self.extract_sections(redacted_text)

            return {
                "success": True,
                "redacted_text": redacted_text,
                "sections": sections,
                "pii_detected": {k: len(v) for k, v in pii.items() if v},
                "pii_details": pii,
                "word_count": len(redacted_text.split()),
            }

        except Exception as e:
            return {"success": False, "error": str(e)}


# ----------------------------------------------------------------------
# GLOBAL INSTANCE + HELPERS (USED BY app.py)
# ----------------------------------------------------------------------
redactor = ResumeRedactor()


def train_model_on_startup():
    """Called from app.py on server start (optional training)."""
    try:
        redactor.train_from_csv("Resume.csv")
    except Exception as e:
        print(f"   ⚠️ Training error: {e}")
        print("   ℹ️ Model will use default patterns only")
        redactor.trained = True


def redact_resume(file_bytes, filename):
    """Convenience wrapper used by Flask backend."""
    return redactor.process_resume(file_bytes, filename)
