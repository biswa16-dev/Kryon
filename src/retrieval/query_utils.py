import difflib
import re
from typing import Dict, Iterable, Optional, Set

# Explicit academic & placement spelling corrections (handles common fast-typing typos)
TYPO_CORRECTIONS: Dict[str, str] = {
    "attendence": "attendance",
    "atendance": "attendance",
    "attandance": "attendance",
    "attendace": "attendance",
    "eligiblity": "eligibility",
    "eligibilty": "eligibility",
    "elgibility": "eligibility",
    "elgible": "eligible",
    "eligable": "eligible",
    "criterea": "criteria",
    "criterias": "criteria",
    "condonaton": "condonation",
    "condonence": "condonation",
    "condonatio": "condonation",
    "exmination": "examination",
    "examinaton": "examination",
    "examnation": "examination",
    "malpractise": "malpractice",
    "malpractce": "malpractice",
    "prerequisit": "prerequisite",
    "prerequist": "prerequisite",
    "sylabus": "syllabus",
    "sylabbus": "syllabus",
    "suplementary": "supplementary",
    "supplemantary": "supplementary",
    "reevaluaton": "re-evaluation",
    "placment": "placement",
    "placemnt": "placement",
    "companys": "companies",
    "compnies": "companies",
    "comapnies": "companies",
    "requried": "required",
    "requird": "required",
    "requiremnt": "requirement",
    "minmum": "minimum",
    "calcultor": "calculator",
    "calculater": "calculator",
}

# Domain synonym map used for query expansion and confidence coverage
SYNONYM_GROUPS: Dict[str, Set[str]] = {
    "criteria": {"requirement", "requirements", "eligibility", "eligible", "minimum", "threshold", "rule", "rules"},
    "calculated": {"calculation", "formula", "compute", "computed", "represents"},
    "calculate": {"calculation", "formula", "compute"},
    "cutoff": {"minimum", "eligibility", "threshold", "requirement"},
    "rules": {"regulations", "policy", "requirements", "ordinance"},
    "marks": {"score", "grading", "grade", "assessment"},
    "pass": {"passing", "eligible", "clear"},
    "fail": {"failure", "backlog", "reappear", "ineligible"},
    "cheat": {"malpractice", "cheating", "misconduct", "prohibited"},
    "phone": {"mobile", "electronic", "malpractice", "prohibited"},
    "bunk": {"attendance", "absent", "shortage"},
    "absent": {"attendance", "shortage", "condonation"},
    "percentage": {"percent", "aggregate", "minimum"},
    "salary": {"ctc", "lpa", "package"},
    "package": {"ctc", "lpa"},
    "job": {"company", "companies", "placement", "career"},
}

SKIP_FUZZY_WORDS: Set[str] = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "criteria", "criterion", "about", "there", "their", "these", "those",
    "could", "would", "should", "shall", "being", "having", "explain",
    "detail", "details", "rules", "policy", "campus", "hostel", "cafeteria",
    "canteen", "cricket", "football", "movie", "weather", "festival", "ticket",
}


def normalize_query(query: str, vocab: Optional[Iterable[str]] = None) -> str:
    """Correct common academic typos and optionally snap minor misspellings to corpus vocabulary."""
    vocab_set = set(vocab) if vocab is not None else None
    vocab_list = [v for v in vocab_set if len(v) >= 5 and v.isalpha()] if vocab_set else []

    def _replace_word(match: re.Match) -> str:
        word = match.group(0)
        low = word.lower()
        if low in TYPO_CORRECTIONS:
            return TYPO_CORRECTIONS[low]
        if (
            vocab_set is not None
            and low not in vocab_set
            and low not in SKIP_FUZZY_WORDS
            and len(low) >= 6
            and low.isalpha()
        ):
            close = difflib.get_close_matches(low, vocab_list, n=1, cutoff=0.80)
            if close:
                return close[0]
        return word

    return re.sub(r"\b[a-zA-Z0-9\-]+\b", _replace_word, query)


def expand_query_for_retrieval(query: str, vocab: Optional[Iterable[str]] = None) -> str:
    """Normalize typos and append lightweight academic synonyms so retrieval catches natural phrasing."""
    normalized = normalize_query(query, vocab=vocab)
    tokens = re.findall(r"\b[a-z0-9\-]{2,}\b", normalized.lower())
    extras = []
    for tok in tokens:
        for syn in SYNONYM_GROUPS.get(tok, ()):
            if syn not in normalized.lower():
                extras.append(syn)
    if not extras:
        return normalized
    return f"{normalized} {' '.join(extras[:6])}"


def token_matches_context(token: str, combined_text: str, text_words: Optional[Set[str]] = None) -> bool:
    """Check whether a normalized query token is supported directly or via synonym/close stem in chunks."""
    if token in combined_text:
        return True
    for syn in SYNONYM_GROUPS.get(token, ()):
        if syn in combined_text:
            return True
    if len(token) >= 6 and token.isalpha():
        if token[:5] in combined_text:
            return True
        if text_words and difflib.get_close_matches(token, [w for w in text_words if len(w) >= 5], n=1, cutoff=0.82):
            return True
    return False
