import os
import json
import re
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
import cohere
from dotenv import load_dotenv

from tools.fs_tools import read_file, list_files

load_dotenv()

MODEL_NAME = "command-a-03-2025"
_COHERE_CLIENT: Optional[cohere.ClientV2] = None


def get_cohere_client() -> cohere.ClientV2:
    global _COHERE_CLIENT
    if _COHERE_CLIENT is None:
        api_key = os.getenv("COHERE_API_KEY")
        if not api_key:
            raise ValueError("COHERE_API_KEY not found in environment or .env file.")
        _COHERE_CLIENT = cohere.ClientV2(api_key=api_key)
    return _COHERE_CLIENT


def call_llm(system_prompt: str, user_prompt: str, max_retries: int = 3) -> str:
    """
    Calls Cohere V2 Chat API with simple exponential backoff for Trial 429 rate limits.
    """
    client = get_cohere_client()
    for attempt in range(max_retries):
        try:
            response = client.chat(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            if response.message and response.message.content:
                return response.message.content[0].text.strip()
            return ""
        except Exception as e:
            err_msg = str(e).lower()
            if ("429" in err_msg or "rate" in err_msg) and attempt < max_retries - 1:
                wait_sec = 2 ** (attempt + 1)
                time.sleep(wait_sec)
                continue
            raise RuntimeError(f"Cohere API call failed: {str(e)}")
    return ""


def _extract_json_block(text: str) -> Dict[str, Any]:
    """Safely extracts a JSON object from LLM output, handling markdown code fences."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)
    return json.loads(cleaned)


def _find_resume_path(candidate_id: str, resumes_dir: str = "./data/resumes") -> Optional[str]:
    """Resolves a candidate_id (stem or partial filename) to the actual resume filepath."""
    files = list_files(resumes_dir)
    target = candidate_id.lower().strip()
    for f in files:
        if f.get("status") == "error":
            continue
        name = f.get("name", "")
        stem = Path(name).stem.lower()
        if stem == target or name.lower() == target or target in stem:
            return f.get("filepath")
    return None


def extract_requirements(jd: str) -> Dict[str, Any]:
    """
    Parses a Job Description or natural language query into structured
    must-have vs nice-to-have skills, experience, and domain keywords.
    """
    if not jd or not jd.strip():
        return {
            "role_title": "Unknown",
            "must_have": [],
            "nice_to_have": [],
            "min_years_experience": 0.0,
            "domain_keywords": [],
            "raw_jd": "",
        }

    system_prompt = (
        "You are an expert technical recruiter. Extract structured job requirements "
        "strictly as a JSON object with these keys:\n"
        "- role_title (string)\n"
        "- must_have (list of strings, core required skills/tech)\n"
        "- nice_to_have (list of strings, preferred/bonus skills)\n"
        "- min_years_experience (number, default 0)\n"
        "- domain_keywords (list of strings)\n"
        "Return ONLY valid JSON."
    )
    raw = call_llm(system_prompt, f"Job Description:\n{jd}")
    try:
        parsed = _extract_json_block(raw)
        parsed["raw_jd"] = jd
        return parsed
    except Exception:
        # Graceful fallback if JSON parsing fails
        return {
            "role_title": "Software Role",
            "must_have": [],
            "nice_to_have": [],
            "min_years_experience": 0.0,
            "domain_keywords": [w for w in re.findall(r"[A-Za-z0-9+#.-]{2,}", jd)[:10]],
            "raw_jd": jd,
        }


def compare_candidates(
    candidate_ids: List[str],
    requirements: Optional[Dict[str, Any]] = None,
    resumes_dir: str = "./data/resumes",
) -> str:
    """
    Generates a head-to-head Markdown comparison table and verdict for the given candidate IDs.
    """
    if not candidate_ids or len(candidate_ids) < 2:
        return "Please provide at least 2 candidate IDs to compare side by side."

    profiles = []
    for cid in candidate_ids:
        path = _find_resume_path(cid, resumes_dir)
        if not path:
            profiles.append(f"### Candidate: {cid}\n[Resume file not found in {resumes_dir}]")
            continue
        data = read_file(path)
        content = data.get("content", "")[:3500]  # Keep prompt compact for free tier
        profiles.append(f"### Candidate: {cid} ({Path(path).name})\n{content}")

    req_text = json.dumps(requirements or {}, indent=2)
    system_prompt = (
        "You are a senior hiring manager. Compare the provided candidates head-to-head "
        "against the job requirements. Output:\n"
        "1. A concise Markdown comparison table (Experience, Must-Have Match, Strengths, Gaps, Fit Score)\n"
        "2. Clear reasoning on who ranks higher and why."
    )
    user_prompt = f"Job Requirements:\n{req_text}\n\nCandidates:\n" + "\n\n---\n\n".join(profiles)
    return call_llm(system_prompt, user_prompt)


def generate_interview_questions(
    candidate_id: str,
    requirements: Optional[Dict[str, Any]] = None,
    resumes_dir: str = "./data/resumes",
) -> str:
    """
    Creates tailored screening & technical interview questions targeting a candidate's
    verified strengths and missing/borderline skills.
    """
    path = _find_resume_path(candidate_id, resumes_dir)
    if not path:
        return f"Could not find resume for candidate '{candidate_id}' in {resumes_dir}."

    data = read_file(path)
    content = data.get("content", "")[:4000]
    req_text = json.dumps(requirements or {}, indent=2)

    system_prompt = (
        "You are a technical interviewer. Generate 5 targeted screening questions for this candidate:\n"
        "- 2 questions verifying claimed strengths / past projects\n"
        "- 2 questions probing potential gaps against the job requirements\n"
        "- 1 scenario/system-design question relevant to the role\n"
        "For each question, include a brief 'What to listen for' bullet."
    )
    user_prompt = f"Job Requirements:\n{req_text}\n\nCandidate ({candidate_id}) Resume:\n{content}"
    return call_llm(system_prompt, user_prompt)