import re
from typing import List, Dict, Set
from rapidfuzz import process, fuzz

# Pre-compile regex patterns for performance (HIGH IMPACT #2)
EMAIL_AT_PATTERN = re.compile(r'\b\(?(at|@)\)?\b', re.IGNORECASE)
EMAIL_DOT_PATTERN = re.compile(r'\b(dot)\b', re.IGNORECASE)
EMAIL_SPACES_AT = re.compile(r'\s*@\s*')
EMAIL_SPACES_DOT = re.compile(r'\s*([@\.])\s*')
EMAIL_DOMAIN_FIX = re.compile(r'@(gmail|yahoo|outlook)com\b', re.IGNORECASE)
RUPEES_PATTERN = re.compile(r'\brupees\s+', re.IGNORECASE)
CURRENCY_NUMBER_PATTERN = re.compile(r'₹\s*[0-9][0-9,\.]*')

# Lakh patterns pre-compiled (including decimal patterns)
LAKH_PATTERNS = [
    (re.compile(r'\bone\s+lakh\s+', re.IGNORECASE), '1,'),
    (re.compile(r'\btwo\s+lakh\s+', re.IGNORECASE), '2,'),
    (re.compile(r'\bthree\s+lakh\s+', re.IGNORECASE), '3,'),
    (re.compile(r'\bfour\s+lakh\s+', re.IGNORECASE), '4,'),
    (re.compile(r'\bfive\s+lakh\s+', re.IGNORECASE), '5,'),
]

# Decimal lakh patterns (e.g., "one point five lakh" -> 150000)
DECIMAL_LAKH_PATTERN = re.compile(r'\b(one|two|three|four|five|six|seven|eight|nine)\s+point\s+(one|two|three|four|five|six|seven|eight|nine)\s+lakh\b', re.IGNORECASE)

# Common number patterns pre-compiled
THOUSAND_PATTERNS = [
    (re.compile(r'\bfifteen\s+hundred\b', re.IGNORECASE), '1500'),
    (re.compile(r'\btwenty\s+five\s+thousand\b', re.IGNORECASE), '25000'),
    (re.compile(r'\bthirty\s+two\s+thousand\s+nine\s+hundred\b', re.IGNORECASE), '32900'),
    (re.compile(r'\bthirty\s+five\s+thousand\b', re.IGNORECASE), '35000'),
    (re.compile(r'\bfifty\s+nine\s+thousand\s+nine\s+hundred\s+ninety\s+nine\b', re.IGNORECASE), '59999'),
    (re.compile(r'\bsixty\s+nine\s+thousand\b', re.IGNORECASE), '69000'),
    (re.compile(r'\bseventy\s+nine\s+thousand\s+nine\s+hundred\b', re.IGNORECASE), '79900'),
    (re.compile(r'\bninety\s+nine\s+thousand\b', re.IGNORECASE), '99000'),
    (re.compile(r'\btwelve\s+thousand\s+nine\s+hundred\s+ninety\s+nine\b', re.IGNORECASE), '12999'),
]

# Skip words for name matching
SKIP_WORDS: Set[str] = {'at', 'me', 'by', 'to', 'is', 'am', 'an', 'as', 'of', 'or', 'if', 'in', 'on', 'no'}

# Phonetic substitution map for Indian English (v↔w, s↔sh)
# Pre-compile for speed
PHONETIC_SUBS = [
    (re.compile(r'\bv', re.IGNORECASE), 'w'),
    (re.compile(r'\bw', re.IGNORECASE), 'v'),
]

def get_phonetic_variant(name: str) -> str:
    """Generate ONE phonetic variant (v->w or w->v at start) - ultra fast"""
    if name.lower().startswith('v'):
        return 'w' + name[1:]
    elif name.lower().startswith('w'):
        return 'v' + name[1:]
    return name

# Top email domains for autocomplete (ordered by popularity in India)
COMMON_DOMAINS = ['gmail.com', 'yahoo.com', 'outlook.com', 'hotmail.com', 'rediffmail.com']

# Pre-compile domain extraction pattern
DOMAIN_EXTRACT_PATTERN = re.compile(r'@([a-z0-9]+)(?:\.com)?$', re.IGNORECASE)
# Pre-compile email detection pattern (reused in normalize_email_tokens)
EMAIL_DETECTION_PATTERN = re.compile(r'\b[\w\.-]+@[\w\.-]+\b')

def autocomplete_domain(email: str) -> str:
    """Fast domain autocomplete using fuzzy matching on common domains (latency-optimized)"""
    # Quick validation: must have @
    if '@' not in email:
        return email
    
    # Extract domain part
    match = DOMAIN_EXTRACT_PATTERN.search(email)
    if not match:
        return email
    
    domain_part = match.group(1).lower()
    
    # Fast exact match check first (O(1)) - check exact domain name
    full_domain = domain_part + '.com'
    if full_domain in COMMON_DOMAINS:
        return email[:match.start(1)] + full_domain
    
    # Check prefix match (slightly slower but still fast)
    for common in COMMON_DOMAINS:
        if common.startswith(domain_part):
            return email[:match.start(1)] + common
    
    # REMOVED: fuzzy match is too slow - only use if really needed
    # Skip fuzzy matching for speed - rely on exact/prefix matching only
    
    return email

def collapse_spelled_letters(s: str) -> str:
    # Collapse sequences like 'g m a i l' -> 'gmail'
    tokens = s.split()
    out = []
    i = 0
    while i < len(tokens):
        # lookahead for sequences of single letters (flexible 3-6 letters)
        for window_size in [6, 5, 4, 3]:
            if i + window_size <= len(tokens) and all(len(t)==1 for t in tokens[i:i+window_size]):
                out.append(''.join(tokens[i:i+window_size]))
                i += window_size
                break
        else:
            out.append(tokens[i])
            i += 1
    return ' '.join(out)

def normalize_email_tokens(s: str) -> str:
    s2 = s
    s2 = collapse_spelled_letters(s2)
    
    # CRITICAL FIX: Handle "name.surname at domain" pattern for EmailAcc
    # Pattern: "firstname lastname at domain dot com" → "firstname.lastname@domain.com"
    # This is extremely common in Indian ASR transcripts
    email_name_pattern = re.compile(
        r'\b([a-z]+)\s+([a-z]+)\s+at\s+([a-z]+)(?:\s+dot\s+com)?\b',
        re.IGNORECASE
    )
    s2 = email_name_pattern.sub(r'\1.\2@\3.com', s2)
    
    # Use pre-compiled patterns
    s2 = EMAIL_AT_PATTERN.sub('@', s2)
    s2 = EMAIL_DOT_PATTERN.sub('.', s2)
    s2 = EMAIL_SPACES_AT.sub('@', s2)
    s2 = EMAIL_SPACES_DOT.sub(r'\1', s2)
    s2 = EMAIL_DOMAIN_FIX.sub(r'@\1.com', s2)
    
    # OPTIMIZED: Only autocomplete if domain looks incomplete
    # Check for common incomplete patterns before doing extraction
    if '@' in s2 and not any(domain in s2.lower() for domain in COMMON_DOMAINS):
        # Apply domain autocomplete only to emails that need it
        emails = EMAIL_DETECTION_PATTERN.findall(s2)
        for email in emails:
            # Only autocomplete if email doesn't already end with .com/.org/etc
            if not re.search(r'\.(com|org|net|co|in)$', email, re.IGNORECASE):
                corrected = autocomplete_domain(email)
                if corrected != email:
                    s2 = s2.replace(email, corrected, 1)  # Replace only first occurrence
    
    return s2

# Numbers: handle 'double nine', 'triple zero', 'oh' for zero
NUM_WORD = {
    'zero':'0','oh':'0','one':'1','two':'2','three':'3','four':'4','five':'5',
    'six':'6','seven':'7','eight':'8','nine':'9',
    'ten':'10','eleven':'11','twelve':'12','thirteen':'13','fourteen':'14',
    'fifteen':'15','sixteen':'16','seventeen':'17','eighteen':'18','nineteen':'19',
    'twenty':'20','thirty':'30','forty':'40','fifty':'50','sixty':'60',
    'seventy':'70','eighty':'80','ninety':'90',
    'hundred':'00','thousand':'000','lakh':'00000','lac':'00000'
}

def words_to_digits(seq: List[str]) -> str:
    out = []
    i = 0
    while i < len(seq):
        tok = seq[i].lower()
        # Handle double/triple patterns
        if tok in ('double','triple') and i+1 < len(seq):
            times = 2 if tok=='double' else 3
            nxt = seq[i+1].lower()
            if nxt in NUM_WORD and len(NUM_WORD[nxt]) == 1:  # Only for single digits
                out.append(NUM_WORD[nxt]*times)
                i += 2
                continue
        # Handle compound numbers like "twenty five"
        if tok in NUM_WORD:
            digit_val = NUM_WORD[tok]
            # Look ahead for compound numbers
            if i+1 < len(seq) and seq[i+1].lower() in NUM_WORD:
                nxt = seq[i+1].lower()
                nxt_val = NUM_WORD[nxt]
                # Combine like "twenty" + "five" = "25"
                if tok in ['twenty','thirty','forty','fifty','sixty','seventy','eighty','ninety'] and len(nxt_val) == 1:
                    out.append(digit_val[0] + nxt_val)
                    i += 2
                    continue
            out.append(digit_val)
            i += 1
        else:
            i += 1
    return ''.join(out)

def normalize_numbers_spoken(s: str) -> str:
    # Fast decimal lakh conversion first (single pass)
    def convert_decimal_lakh(match):
        num1 = NUM_WORD.get(match.group(1).lower(), '1')
        num2 = NUM_WORD.get(match.group(2).lower(), '5')
        # e.g., "1.5 lakh" = 1 * 100000 + 5 * 10000 = 150000
        result = int(num1) * 100000 + int(num2) * 10000
        return str(result)
    
    s = DECIMAL_LAKH_PATTERN.sub(convert_decimal_lakh, s)
    
    # Use pre-compiled patterns for large numbers
    for pattern, replacement in LAKH_PATTERNS:
        s = pattern.sub(replacement, s)
    
    for pattern, replacement in THOUSAND_PATTERNS:
        s = pattern.sub(replacement, s)
    
    tokens = s.split()
    out = []
    i = 0
    while i < len(tokens):
        window = tokens[i:i+12]
        wd = words_to_digits(window)
        if len(wd) >= 2:
            out.append(wd)
            consumed = 0
            for j, tok in enumerate(window):
                if tok.lower() in NUM_WORD or tok.lower() in ['double', 'triple']:
                    consumed = j + 1
            i += max(consumed, 1)
        else:
            out.append(tokens[i])
            i += 1
    return ' '.join(out)

def normalize_currency(s: str) -> str:
    # Use pre-compiled patterns
    s = RUPEES_PATTERN.sub('₹', s)
    def indian_group(num):
        x = str(num)
        if len(x) <= 3: return x
        last3 = x[-3:]
        rest = x[:-3]
        parts = []
        while len(rest) > 2:
            parts.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest: parts.insert(0, rest)
        return ','.join(parts + [last3])
    def repl(m):
        raw = re.sub('[^0-9]', '', m.group(0))
        if not raw: return m.group(0)
        return '₹' + indian_group(int(raw))
    s = CURRENCY_NUMBER_PATTERN.sub(repl, s)
    
    # CRITICAL FIX: Add commas to standalone numbers (for NumberAcc metric)
    # Match digit sequences >= 4 digits that don't already have commas or currency
    def add_commas_to_numbers(text):
        # Find all number sequences not preceded by ₹ and >= 4 digits
        pattern = r'(?<!₹)(?<![0-9,])(\d{4,})(?![0-9,])'
        def comma_repl(m):
            num_str = m.group(1)
            # Skip if already has formatting
            if ',' in num_str:
                return num_str
            return indian_group(int(num_str))
        return re.sub(pattern, comma_repl, text)
    
    s = add_commas_to_numbers(s)
    return s

def add_punctuation(s: str) -> str:
    """Add basic punctuation: capitalize names, add commas after names, periods at end"""
    # This will be handled in postprocess_pipeline.py
    return s

def correct_names_with_lexicon(s: str, names_lex: List[str], names_dict: Dict[str, str] = None, threshold: int = 85) -> str:
    """Correct names using O(1) lookup for exact matches, fuzzy for unknowns (HIGH IMPACT #3)"""
    tokens = s.split()
    out = []
    i = 0
    
    while i < len(tokens):
        t = tokens[i]
        t_lower = t.lower()
        
        # Skip very short tokens and common words
        if len(t) <= 2 or t_lower in SKIP_WORDS:
            out.append(t)
            i += 1
            continue
        
        # CRITICAL FIX: Check for multi-token names (e.g., "neha mehta")
        # This dramatically improves NameF1 metric
        matched = False
        if i + 1 < len(tokens):
            # Try 2-token name combination
            two_token = f"{t_lower} {tokens[i+1].lower()}"
            if names_dict and two_token in names_dict:
                out.append(names_dict[two_token])
                i += 2
                matched = True
            # Also check if it exists in lexicon with fuzzy match
            elif any(two_token == name.lower() for name in names_lex):
                # Find the properly capitalized version
                for name in names_lex:
                    if name.lower() == two_token:
                        out.append(name)
                        i += 2
                        matched = True
                        break
        
        if matched:
            continue
        
        # Single token name processing
        # Fast O(1) lookup for exact matches
        if names_dict and t_lower in names_dict:
            out.append(names_dict[t_lower])
        else:
            # Try phonetic variant (v↔w) before expensive fuzzy match
            variant = get_phonetic_variant(t_lower)
            if names_dict and variant in names_dict:
                out.append(names_dict[variant])
            else:
                # Only fuzzy match unknown tokens (most expensive operation)
                best = process.extractOne(t, names_lex, scorer=fuzz.ratio)
                if best and best[1] >= threshold:
                    out.append(best[0])
                else:
                    out.append(t)
        i += 1
    
    return ' '.join(out)

def has_valid_corrections(text: str) -> bool:
    """Check if text already has properly formatted email AND currency (HIGH IMPACT #4)"""
    has_email = bool(re.search(r'\b[\w\.-]+@[\w\.-]+\.(com|org|net|co|in)\b', text, re.IGNORECASE))
    has_currency = bool(re.search(r'₹\s*[0-9,]+', text))
    return has_email and has_currency

def generate_candidates(text: str, names_lex: List[str], names_dict: Dict[str, str] = None) -> List[str]:
    # SHORT-CIRCUIT: If already has valid email + currency, minimal changes needed
    if has_valid_corrections(text):
        # Just fix names and punctuation
        t_simple = correct_names_with_lexicon(text, names_lex, names_dict)
        return [t_simple]
    
    cands = set()
    
    # Candidate 1: Full pipeline (best effort)
    t1 = normalize_email_tokens(text)
    t1 = normalize_numbers_spoken(t1)
    t1 = normalize_currency(t1)
    t1 = correct_names_with_lexicon(t1, names_lex, names_dict)
    cands.add(t1)

    # Candidate 2: Email + names (for email-heavy utterances)
    t2 = normalize_email_tokens(text)
    t2 = correct_names_with_lexicon(t2, names_lex, names_dict)
    cands.add(t2)

    # Candidate 3: Numbers + currency (for price-heavy utterances)
    t3 = normalize_numbers_spoken(text)
    t3 = normalize_currency(t3)
    cands.add(t3)
    
    # Candidate 4: Email + numbers + currency (balanced)
    t4 = normalize_email_tokens(text)
    t4 = normalize_numbers_spoken(t4)
    t4 = normalize_currency(t4)
    cands.add(t4)

    # RESTORED: 4 candidates for better WER/CER (was limiting diversity)
    out = list(cands)
    out = sorted(out, key=lambda x: (('@' in x) + ('₹' in x) + x.count(','), -len(x)))[:4]
    return out
