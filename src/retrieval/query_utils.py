import difflib
import re
from typing import Dict, Iterable, List, Optional, Set

# Explicit academic & conversational typo corrections (fast O(1) lookup before fuzzy vocab matching)
TYPO_CORRECTIONS: Dict[str, str] = {
    "wht": "what",
    "wat": "what",
    "whch": "which",
    "hw": "how",
    "cn": "can",
    "pls": "please",
    "plz": "please",
    "abt": "about",
    "hv": "have",
    "habe": "have",
    "hve": "have",
    "hav": "have",
    "wil": "will",
    "shd": "should",
    "tel": "tell",
    "tll": "tell",
    "brng": "bring",
    "clss": "class",
    "exm": "exam",
    "exms": "exams",
    "attendence": "attendance",
    "atendance": "attendance",
    "attandance": "attendance",
    "attendace": "attendance",
    "atndnce": "attendance",
    "atndance": "attendance",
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
    "cmpanies": "companies",
    "requried": "required",
    "requird": "required",
    "requiremnt": "requirement",
    "minmum": "minimum",
    "calcultor": "calculator",
    "calculater": "calculator",
    "cpga": "cgpa",
    "spga": "sgpa",
    "btech": "b.tech",
    "mtech": "m.tech",
}

# Domain synonym map used for query expansion and confidence coverage
SYNONYM_GROUPS: Dict[str, Set[str]] = {
    "criteria": {"requirement", "requirements", "eligibility", "eligible", "minimum", "threshold", "rule", "rules"},
    "calculated": {"calculation", "formula", "compute"},
    "calculate": {"calculation", "formula", "compute"},
    "ese": {"end-semester", "examination", "passing", "24/60"},
    "exam": {"examination", "exams"},
    "exams": {"examination", "exam"},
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

# Common non-academic / question-framing words that must not be fuzzy-snapped into unrelated corpus words
SKIP_FUZZY_WORDS: Set[str] = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "criteria", "criterion", "about", "there", "their", "these", "those",
    "could", "would", "should", "shall", "being", "having", "explain",
    "detail", "details", "rules", "policy", "campus", "hostel", "cafeteria",
    "canteen", "cricket", "football", "movie", "film", "song", "weather",
    "festival", "ticket", "menu", "food", "meal", "lunch", "dinner", "hostl",
    "breakfast", "wifi", "rent", "room", "bus", "train", "bike", "park",
    "shop", "today", "tomorrow", "yesterday", "morning", "night", "happen",
    "happens", "much", "many", "some", "into", "from", "with", "without",
}


def _damerau_one(a: str, b: str) -> bool:
    """Return True if string `a` is within 1 edit (insert, delete, substitute, or adjacent swap) of `b`."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
            return a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]]
        return False
    # One insertion/deletion apart
    short, long = (a, b) if la < lb else (b, a)
    i = j = 0
    skipped = False
    while i < len(short) and j < len(long):
        if short[i] == long[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            j += 1
        else:
            return False
    return True


def normalize_query(query: str, vocab: Optional[Iterable[str]] = None) -> str:
    """Correct academic typos and snap minor short/long misspellings against corpus vocabulary."""
    vocab_set = {v.lower() for v in vocab} if vocab is not None else None
    long_vocab: List[str] = []
    short_vocab: List[str] = []
    if vocab_set:
        for v in vocab_set:
            if not v.isalpha():
                continue
            if len(v) >= 5:
                long_vocab.append(v)
            if 4 <= len(v) <= 6:
                short_vocab.append(v)

    def _replace_word(match: re.Match) -> str:
        word = match.group(0)
        low = word.lower()
        if low in TYPO_CORRECTIONS:
            return TYPO_CORRECTIONS[low]
        if vocab_set is None or low in vocab_set or low in SKIP_FUZZY_WORDS or not low.isalpha():
            return word

        if 4 <= len(low) <= 5:
            # Prefer exact adjacent transposition / 1-edit match with same initial char first
            matches = [v for v in short_vocab if _damerau_one(low, v)]
            if matches:
                same_first = [v for v in matches if v[0] == low[0]]
                return same_first[0] if same_first else matches[0]
        elif len(low) >= 6:
            one_edit = [v for v in long_vocab if _damerau_one(low, v)]
            if one_edit:
                return one_edit[0]
            close = difflib.get_close_matches(low, long_vocab, n=1, cutoff=0.74)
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
    words_set = text_words if text_words is not None else set(re.findall(r"\b[a-z0-9\-]{2,}\b", combined_text.lower()))
    if len(token) <= 4:
        if token in words_set:
            return True
    elif token in combined_text:
        return True
    for syn in SYNONYM_GROUPS.get(token, ()):
        if (len(syn) <= 4 and syn in words_set) or (len(syn) > 4 and syn in combined_text):
            return True
    if len(token) >= 6 and token.isalpha():
        if token[:5] in combined_text:
            return True
        if difflib.get_close_matches(token, [w for w in words_set if len(w) >= 5], n=1, cutoff=0.80):
            return True
    return False


_STANDALONE_TOPICS: Set[str] = {
    "attendance", "attend", "condonation", "absent", "shortage", "shortfall",
    "cgpa", "sgpa", "gpa", "distinction", "probation", "credit", "credits",
    "syllabus", "curriculum", "prerequisite", "prerequisites", "ese", "cia",
    "reappear", "backlog", "malpractice", "cheating", "smartwatch", "mobile",
    "phone", "grading", "grade", "placement", "company", "companies", "ctc",
    "lpa", "laboratory", "lab", "scholarship", "internship", "degree",
    "hostel", "cafeteria", "canteen", "library", "hall", "ticket", "exam", "exams",
}

_FOLLOWUP_CUES: tuple[str, ...] = (
    "what if", "how about", "what about", "and what", "and if", "what then",
    "i have", "i got", "i scored", "my attendance is", "only", "still",
    "for that", "for this", "about it", "about that", "can i", "will i", "am i",
    "is it", "does it", "are they", "same", "else",
)


def resolve_follow_up_query(query: str, history: Optional[List[Dict[str, str]]] = None) -> str:
    """Resolve short or elliptical follow-up queries (e.g. 'i have only 50') using prior chat turns."""
    raw = (query or "").strip()
    if not raw or not history:
        return raw

    q_norm = normalize_query(raw).lower()
    q_words = re.findall(r"\b[a-z0-9\-]+\b", q_norm)
    has_standalone_topic = any(w in _STANDALONE_TOPICS for w in q_words)
    has_anaphora = any(w in {"it", "that", "this", "they", "them", "those", "same"} for w in q_words)
    has_bare_number = bool(re.search(r"\b\d+(?:\.\d+)?\b", q_norm)) and not any(
        w in {"attendance", "cgpa", "sgpa", "gpa", "marks", "percent", "percentage", "credits"}
        for w in q_words
    )
    has_followup_cue = any(cue in q_norm for cue in _FOLLOWUP_CUES)

    if has_standalone_topic and not has_anaphora and not has_bare_number:
        return raw

    is_followup = has_bare_number or has_anaphora or has_followup_cue or len(q_words) <= 6
    if not is_followup:
        return raw

    # Find recent user queries (and non-refusal assistant context) from most recent turn backward
    recent_users: List[str] = []
    recent_assistants: List[str] = []
    for turn in reversed(history):
        role = str(turn.get("role", "")).strip().lower() if isinstance(turn, dict) else str(getattr(turn, "role", "")).strip().lower()
        content = str(turn.get("content", "")).strip() if isinstance(turn, dict) else str(getattr(turn, "content", "")).strip()
        if not content:
            continue
        if role == "user":
            recent_users.append(content)
        elif role == "assistant" and "couldn't find sufficient information" not in content.lower():
            recent_assistants.append(content)

    if not recent_users and not recent_assistants:
        return raw

    anchor_user = recent_users[0] if recent_users else ""
    topic_corpus = " ".join(recent_users[:3] + recent_assistants[:1]).lower()

    # 1. Attendance follow-up (e.g., "i have only 50", "what if 68")
    if any(k in topic_corpus for k in ("attend", "condon", "absent", "shortage", "shortfall", "75%", "65%")):
        enriched = raw
        num_m = re.search(r"\b(\d{1,3}(?:\.\d+)?)\b(?!\s*%)", raw)
        if num_m and 0.0 <= float(num_m.group(1)) <= 100.0 and "%" not in raw:
            enriched = re.sub(r"\b(\d{1,3}(?:\.\d+)?)\b", r"\1%", raw, count=1)
        return f"{enriched} attendance requirement and condonation eligibility (follow-up to: {anchor_user[:120]})"

    # 2. Placement / CGPA cutoff follow-up
    if any(k in topic_corpus for k in ("compan", "placement", "ctc", "lpa", "cutoff")) and any(
        k in topic_corpus for k in ("cgpa", "gpa", "12th", "eligible")
    ):
        return f"{raw} cgpa placement company eligibility cutoff (follow-up to: {anchor_user[:120]})"

    # 3. CGPA / academic standing follow-up
    if any(k in topic_corpus for k in ("cgpa", "sgpa", "gpa", "distinction", "probation", "first class", "second class")):
        return f"{raw} cgpa classification standing (follow-up to: {anchor_user[:120]})"

    # 4. End-semester marks (/60) follow-up
    if any(k in topic_corpus for k in ("/60", "out of 60", "ese", "24/60", "passing marks")):
        enriched = raw
        num_m = re.search(r"\b(\d{1,2}(?:\.\d+)?)\b(?!\s*(?:/|out of|%))", raw)
        if num_m and 0.0 <= float(num_m.group(1)) <= 60.0 and "/60" not in raw:
            enriched = re.sub(r"\b(\d{1,2}(?:\.\d+)?)\b", r"\1/60", raw, count=1)
        return f"{enriched} end-semester examination passing marks (follow-up to: {anchor_user[:120]})"

    # 5. General conversational topic carryover
    if anchor_user:
        return f"{raw} (regarding: {anchor_user[:140]})"
    return raw
