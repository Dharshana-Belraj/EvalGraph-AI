import os
import re
import json
import textwrap
from typing import Any

from openai import OpenAI

from core.models import StaticMetrics

CHAT_MODEL = os.environ.get("CHAT_MODEL", "gpt-4o-mini")


def _llm(client: OpenAI, system: str, user: str, max_tokens: int = 2000) -> str:
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.15,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
    )
    return resp.choices[0].message.content.strip()


def _json_llm(client: OpenAI, system: str, user: str, max_tokens: int = 2000) -> Any:
    raw = _llm(client, system, user, max_tokens)
    raw = re.sub(r"^```(?:json)?\n?", "", raw)
    raw = re.sub(r"\n?```$",          "", raw)
    return json.loads(raw)


def build_review_prompt(
    code: str,
    language: str,
    metrics: StaticMetrics,
    retrieved: list[tuple[float, dict]],
) -> tuple[str, str]:
    """Build system + user prompts for the main LLM review."""

    doc_context = ""
    for i, (score, rule) in enumerate(retrieved, 1):
        excerpt = rule.get("description", "")[:300].replace("\n", " ")
        doc_context += (
            f"\n[DOC_{i}] Source={rule['source']} | Rule={rule['rule']} "
            f"| Category={rule['category']} | Lang={rule['language']}\n"
            f"  Excerpt: {excerpt}\n"
        )

    metrics_summary = (
        f"Cyclomatic Complexity: {metrics.cyclomatic_complexity} (rank {metrics.cc_rank})\n"
        f"Maintainability Index: {metrics.maintainability_index} ({metrics.mi_label})\n"
        f"Halstead Difficulty: {metrics.halstead_difficulty} | Volume: {metrics.halstead_volume}\n"
        f"Halstead Estimated Bugs: {metrics.halstead_bugs}\n"
        f"Max Nesting Depth: {metrics.max_nesting_depth}\n"
        f"Avg Function Length: {metrics.avg_function_length} lines\n"
        f"Comment Ratio: {metrics.comment_ratio}\n"
        f"Long Functions: {[f['name'] for f in metrics.long_functions]}\n"
    )

    system = textwrap.dedent(f"""
    You are a strict senior code reviewer with expertise in software quality metrics.
    You have been given:
    1. Static analysis metrics already computed (DO NOT recompute these)
    2. Official documentation passages retrieved via semantic search (RAG)

    Priority order for issues (highest → lowest):
      1. CORRECTNESS    — bugs, logic errors, crashes
      2. EFFICIENCY     — algorithmic waste, N+1, redundant computation
      3. TIME_COMPLEXITY— O(n²)+ complexity, nested loops, sorting issues
      4. CODE_STYLE     — naming, formatting, documentation, lint

    IEEE standards to apply:
      - IEEE 730-2014  : Software Quality Assurance
      - IEEE 1061-1998 : Software Quality Metrics
      - IEEE 1012-2016 : Software V&V (static analysis)
      - IEEE 1045-1992 : Productivity/Complexity Metrics

    RETRIEVED OFFICIAL DOCUMENTATION:
    {doc_context}

    STATIC ANALYSIS RESULTS (already computed — reference them):
    {metrics_summary}

    Respond ONLY with a valid JSON object — no markdown fences, no preamble.

    Schema:
    {{
      "summary": "<2-3 sentence overall assessment referencing the metrics>",
      "overall_score": <float 0-100>,
      "category_scores": {{
        "correctness":     <int 0-100>,
        "efficiency":      <int 0-100>,
        "time_complexity": <int 0-100>,
        "code_style":      <int 0-100>
      }},
      "issues": [
        {{
          "priority":    "<correctness|efficiency|time_complexity|code_style>",
          "severity":    "<critical|major|minor|info>",
          "category":    "<string>",
          "title":       "<short title>",
          "description": "<specific description — reference the exact metric or line>",
          "line_hint":   "<the exact bad code snippet, max 80 chars, or null>",
          "fix":         "<concrete actionable fix>",
          "doc_ref":     "<[DOC_N] or null>",
          "doc_source":  "<PEP8|CleanCode|ESLint|Pylint|Google Java Style|null>"
        }}
      ],
      "positives": ["<what is done well>"],
      "next_steps": ["<specific action 1>", "<specific action 2>"]
    }}

    Rules:
    - 3-8 issues, sorted by priority (correctness first)
    - Scores must be STRICT — reflect real code quality
    - Every issue with severity critical/major must have a doc_ref
    - Reference the computed metrics explicitly in descriptions
    """).strip()

    user = f"Review this {language} code:\n\n{code}"
    return system, user

def build_teaching_prompt(rule: dict, issue_title: str) -> tuple[str, str]:
    doc_text = rule.get("description", "")
    source   = rule.get("source", "")
    rule_name= rule.get("rule",   "")

    system = textwrap.dedent(f"""
    You are a programming educator. The student's code has an issue: "{issue_title}".
    You will teach them from the following official documentation passage.

    SOURCE: {source}
    RULE: {rule_name}
    OFFICIAL TEXT:
    {doc_text}

    Respond ONLY with a valid JSON object:
    {{
      "doc_passage": "<most relevant verbatim sentences from the official text, max 300 chars>",
      "ai_summary": "<your clear 2-sentence explanation of why this matters for their code>",
      "key_points": ["<point 1>", "<point 2>", "<point 3>"]
    }}
    """).strip()

    user = f"Teach the student about: {issue_title}"
    return system, user


def build_quiz_prompt(issues: list[dict], retrieved: list[tuple[float, dict]]) -> tuple[str, str]:
    context_parts = []
    for score, rule in retrieved[:4]:
        context_parts.append(
            f"Source: {rule['source']} | Rule: {rule['rule']}\n"
            f"Text: {rule.get('description','')[:250]}"
        )
    context = "\n\n".join(context_parts)

    issue_titles = [i.get("title","") for i in issues[:5]]

    system = textwrap.dedent(f"""
    You are a programming quiz generator. Generate quiz questions directly from
    the official documentation passages below. Questions should test understanding
    of the specific issues found in the code review.

    OFFICIAL DOCUMENTATION PASSAGES:
    {context}

    CODE REVIEW ISSUES TO QUIZ ON:
    {json.dumps(issue_titles)}

    Respond ONLY with a valid JSON array of 3-5 quiz questions:
    [
      {{
        "question_type": "mcq",
        "question": "<clear question>",
        "options": ["A) ...", "B) ...", "C) ...", "D) ..."],
        "answer": "A",
        "explanation": "<why this answer, citing the doc>",
        "source_citation": "<Source name, Rule name>"
      }},
      {{
        "question_type": "fill_blank",
        "question": "<sentence with ___ to fill>",
        "options": null,
        "answer": "<the word/phrase>",
        "explanation": "<explanation>",
        "source_citation": "<Source name>"
      }},
      {{
        "question_type": "true_false",
        "question": "<statement>",
        "options": ["True", "False"],
        "answer": "True or False",
        "explanation": "<explanation citing the doc>",
        "source_citation": "<Source name>"
      }}
    ]
    """).strip()

    user = "Generate the quiz questions."
    return system, user


def build_reeval_prompt(
    original_code: str,
    revised_code: str,
    previous_score: float,
    language: str,
    retrieved: list[tuple[float, dict]],
) -> tuple[str, str]:
    doc_context = "\n".join(
        f"[DOC_{i}] {r['source']}: {r['rule']}" for i, (_, r) in enumerate(retrieved, 1)
    )
    system = textwrap.dedent(f"""
    You are re-evaluating revised code. Compare original vs revised and provide a diff-aware assessment.

    PREVIOUS SCORE: {previous_score}/100
    LANGUAGE: {language}
    RELEVANT DOCS: {doc_context}

    Respond ONLY with valid JSON:
    {{
      "issues_fixed":     <int>,
      "issues_new":       <int>,
      "score_delta":      <float — positive = improvement>,
      "improved_areas":   ["<area>"],
      "remaining_areas":  ["<area>"],
      "new_score":        <float 0-100>,
      "commentary":       "<2-sentence assessment>"
    }}
    """).strip()

    user = (
        f"ORIGINAL CODE:\n{original_code}\n\n"
        f"REVISED CODE:\n{revised_code}"
    )
    return system, user