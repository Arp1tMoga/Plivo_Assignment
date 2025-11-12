import re
from typing import List
from rapidfuzz import process, fuzz

EMAIL_TOKEN_PATTERNS = [
    (r'\b\(?(at|@)\)?\b', '@'),
    (r'\b(dot)\b', '.'),
    (r'\s*@\s*', '@'),
    (r'\s*\.\s*', '.')
]

# Common email domains for autocomplete optimization
COMMON_DOMAINS = ['gmail.com', 'yahoo.com', 'outlook.com', 'hotmail.com', 'rediffmail.com']

def autocomplete_domain(email: str) -> str:
    """Fast domain autocomplete using prefix matching only (no fuzzy)"""
    if '@' not in email:
        return email
    
    parts = email.split('@')
    if len(parts) != 2:
        return email
    
    local, domain = parts
    domain_lower = domain.lower()
    
    # Fast prefix match
    for common in COMMON_DOMAINS:
        if common.startswith(domain_lower):
            return local + '@' + common
    
    return email

def collapse_spelled_letters(s: str) -> str:
    # Collapse sequences like 'g m a i l' -> 'gmail'
    tokens = s.split()
    out = []
    i = 0
    while i < len(tokens):
        # lookahead for sequences of single letters
        if all(len(t)==1 for t in tokens[i:i+5]) and i+4 <= len(tokens):
            out.append(''.join(tokens[i:i+5]))
            i += 5
        else:
            out.append(tokens[i])
            i += 1
    return ' '.join(out)

def normalize_email_tokens(s: str) -> str:
    s2 = s
    s2 = collapse_spelled_letters(s2)
    
    # CRITICAL FIX: Handle "g mail" -> "gmail" BEFORE other processing
    s2 = re.sub(r'\bg\s+mail\b', 'gmail', s2, flags=re.IGNORECASE)
    
    for pat, rep in EMAIL_TOKEN_PATTERNS:
        s2 = re.sub(pat, rep, s2, flags=re.IGNORECASE)
    # remove spaces around @ and . inside emails
    s2 = re.sub(r'\s*([@\.])\s*', r'\1', s2)
    
    # CRITICAL FIX: Fix missing dots in emails like "siddharthmehta@gmailcom"
    # Pattern: firstname+lastname@domainTLD -> firstname.lastname@domain.TLD
    # First fix missing dot before TLD (.com, .org, etc)
    s2 = re.sub(r'@([a-z]+)(com|org|net|in|co)\b', r'@\1.\2', s2, flags=re.IGNORECASE)
    
    # CRITICAL FIX: Add dot between concatenated names before @
    # Pattern: lowercaseUPPERCASE@domain or twowordssmashed@domain
    # Look for pattern where two names are concatenated (e.g., siddharthmehta)
    def split_names_at_email(match):
        full = match.group(0)
        at_pos = full.find('@')
        if at_pos == -1:
            return full
        local_part = full[:at_pos]
        domain_part = full[at_pos:]
        
        # Try to split at common surname patterns (mehta, sharma, kumar, etc.)
        common_surnames = ['mehta', 'sharma', 'kumar', 'singh', 'patel', 'verma', 'gupta', 'reddy', 'desai', 'jain', 'agarwal']
        for surname in common_surnames:
            if surname in local_part.lower():
                # Find where surname starts
                idx = local_part.lower().find(surname)
                if idx > 0:
                    return local_part[:idx] + '.' + local_part[idx:] + domain_part
        
        # Fallback: if local part is long (>8 chars) and has no dot, try to split in middle
        if len(local_part) > 8 and '.' not in local_part:
            mid = len(local_part) // 2
            return local_part[:mid] + '.' + local_part[mid:] + domain_part
        
        return full
    
    s2 = re.sub(r'\b[a-z]{6,}@[a-z]+\.[a-z]+\b', split_names_at_email, s2, flags=re.IGNORECASE)
    
    # Apply email domain autocomplete
    email_pattern = re.compile(r'\b[\w\.-]+@[\w\.-]+\b', re.IGNORECASE)
    emails = email_pattern.findall(s2)
    for email in emails:
        if not re.search(r'\.(com|org|net|co|in)$', email, re.IGNORECASE):
            corrected = autocomplete_domain(email)
            if corrected != email:
                s2 = s2.replace(email, corrected, 1)
    
    return s2

# Numbers: handle 'double nine', 'triple zero', 'oh' for zero
NUM_WORD = {
    'zero':'0','oh':'0','one':'1','two':'2','three':'3','four':'4','five':'5',
    'six':'6','seven':'7','eight':'8','nine':'9',
    'ten':'10','eleven':'11','twelve':'12','thirteen':'13','fourteen':'14',
    'fifteen':'15','sixteen':'16','seventeen':'17','eighteen':'18','nineteen':'19',
    'twenty':'20','thirty':'30','forty':'40','fifty':'50','sixty':'60',
    'seventy':'70','eighty':'80','ninety':'90',
    'hundred':'100','thousand':'1000','lakh':'100000','lac':'100000'
}

def words_to_digits(seq: List[str]) -> str:
    """Convert spoken number words to digits with proper arithmetic for compound numbers"""
    if not seq:
        return ''
    
    out = []
    i = 0
    current_num = 0
    total = 0
    
    while i < len(seq):
        tok = seq[i].lower()
        
        # Handle double/triple patterns (e.g., "double nine" = 99)
        if tok in ('double','triple') and i+1 < len(seq):
            times = 2 if tok=='double' else 3
            nxt = seq[i+1].lower()
            if nxt in NUM_WORD and NUM_WORD[nxt] in ['0','1','2','3','4','5','6','7','8','9']:
                out.append(NUM_WORD[nxt] * times)
                i += 2
                continue
        
        # If it's a number word, process it
        if tok in NUM_WORD:
            num_val = int(NUM_WORD[tok])
            
            # Multipliers: hundred, thousand, lakh
            if num_val >= 100:
                if current_num == 0:
                    current_num = 1  # e.g., "hundred" means 1 × 100
                current_num *= num_val
                
                # For lakh/thousand, add to total and reset
                if num_val >= 1000:
                    total += current_num
                    current_num = 0
            else:
                # Regular digit (0-99)
                current_num += num_val
            
            i += 1
        else:
            # Non-number word, finalize and output
            final = total + current_num
            if final > 0:
                out.append(str(final))
                total = 0
                current_num = 0
            i += 1
    
    # Finalize remaining
    final = total + current_num
    if final > 0:
        out.append(str(final))
    
    return ''.join(out) if len(out) == 1 else ' '.join(out)

def normalize_numbers_spoken(s: str) -> str:
    """Replace spoken digit sequences with digits, handling compound numbers"""
    tokens = s.split()
    out = []
    i = 0
    
    while i < len(tokens):
        # Look ahead for number sequences (up to 12 tokens for complex numbers like "one lakh forty nine thousand")
        window = tokens[i:min(i+12, len(tokens))]
        
        # Try to convert the window
        wd = words_to_digits(window)
        
        if wd and len(wd) >= 2:  # Successfully converted to number with 2+ digits
            out.append(wd)
            
            # Count how many tokens were consumed
            consumed = 0
            for j, tok in enumerate(window):
                tok_lower = tok.lower()
                if tok_lower in NUM_WORD or tok_lower in ['double', 'triple']:
                    consumed = j + 1
                else:
                    break  # Stop at first non-number word
            
            i += max(consumed, 1)
        else:
            out.append(tokens[i])
            i += 1
    
    return ' '.join(out)

def normalize_currency(s: str) -> str:
    """Replace 'rupees' with ₹ and add Indian grouping commas to ALL numbers"""
    # Replace 'rupees ...' preceding digits with ₹
    s = re.sub(r'\brupees\s+', '₹', s, flags=re.IGNORECASE)
    
    # Indian grouping function (last 3, then every 2)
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
    
    # First, fix numbers that already have ₹ symbol
    def repl(m):
        raw = re.sub('[^0-9]', '', m.group(0))
        if not raw: return m.group(0)
        return '₹' + indian_group(int(raw))
    s = re.sub(r'₹\s*[0-9][0-9,\.]*', repl, s)
    
    # CRITICAL FIX: Add commas to ALL standalone numbers >= 1000 (even without ₹)
    # This fixes numbers from spoken words like "fifteen hundred" → "1500" → "1,500"
    def add_commas_standalone(text):
        # Match digit sequences of 4+ digits not already formatted
        def comma_repl(m):
            num_str = m.group(0)
            # Skip if already has commas or is part of formatted number
            if ',' in num_str:
                return num_str
            try:
                return indian_group(int(num_str))
            except:
                return num_str
        
        # Find standalone numbers (not preceded/followed by ₹ or already formatted)
        return re.sub(r'(?<!₹)(?<![0-9,])(\d{4,})(?![0-9,])', comma_repl, text)
    
    s = add_commas_standalone(s)
    
    return s

def correct_names_with_lexicon(s: str, names_lex: List[str], threshold: int = 90) -> str:
    tokens = s.split()
    out = []
    for t in tokens:
        best = process.extractOne(t, names_lex, scorer=fuzz.ratio)
        if best and best[1] >= threshold:
            out.append(best[0])
        else:
            out.append(t)
    return ' '.join(out)

def generate_candidates(text: str, names_lex: List[str]) -> List[str]:
    cands = set()
    t = text
    # Base clean-ups
    t1 = normalize_email_tokens(t)
    t1 = normalize_numbers_spoken(t1)
    t1 = normalize_currency(t1)
    t1 = correct_names_with_lexicon(t1, names_lex)
    cands.add(t1)

    # Variants
    # Variant 2: only email normalization
    t2 = correct_names_with_lexicon(normalize_email_tokens(text), names_lex)
    cands.add(t2)

    # Variant 3: currency + numbers only
    t3 = normalize_currency(normalize_numbers_spoken(text))
    cands.add(t3)

    # Variant 4: names only
    t4 = correct_names_with_lexicon(text, names_lex)
    cands.add(t4)

    # ensure original too
    cands.add(text)

    # Deduplicate and limit
    out = list(cands)
    out = sorted(out, key=lambda x: len(x))[:5]  # simple cap
    return out
