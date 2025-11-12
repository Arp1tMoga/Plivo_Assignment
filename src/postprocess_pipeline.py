import json, time, re
from typing import Dict, List
from .rules import generate_candidates
from .ranker_onnx import PseudoLikelihoodRanker

# Pre-compile patterns for smart punctuation (speed optimization)
QUESTION_PATTERN = re.compile(r'^(can|will|shall|could|would|is|are|do|does)\s', re.IGNORECASE)
EMAIL_COLON_PATTERN = re.compile(r'\b(email|mail|contact|reach|reply)\s+(me\s+)?(at|to)\s+([a-z0-9])', re.IGNORECASE)

# Cached question starters for fast lookup
QUESTION_STARTERS = {'can', 'will', 'shall', 'could', 'would', 'is', 'are', 'do', 'does'}

class PostProcessor:
    def __init__(self, names_lex_path: str, onnx_model_path: str = None, device: str = "cpu", max_length: int = 64):
        self.names_lex = [x.strip() for x in open(names_lex_path, 'r', encoding='utf-8').read().splitlines() if x.strip()]
        self.names_lex_lower = [x.lower() for x in self.names_lex]
        # Create O(1) lookup dict for exact name matches (HIGH IMPACT #3)
        # CRITICAL FIX: Include both single and multi-token names
        self.names_dict = {}
        for name in self.names_lex:
            self.names_dict[name.lower()] = name
            # Also add individual tokens from multi-word names
            # This helps match "neha" and "mehta" separately if needed
            if ' ' in name:
                for token in name.split():
                    token_lower = token.lower()
                    if token_lower not in self.names_dict:
                        self.names_dict[token_lower] = token
        
        self.ranker = PseudoLikelihoodRanker(onnx_path=onnx_model_path, device=device, max_length=max_length)

    def add_punctuation_and_capitalization(self, text: str) -> str:
        """Add commas after names, capitalize names, ensure sentence punctuation"""
        tokens = text.split()
        out = []
        
        for i, tok in enumerate(tokens):
            tok_clean = tok.strip('.,?:;')
            tok_lower = tok_clean.lower()
            
            # CRITICAL FIX: Capitalize if it's a name (improves NameF1)
            # Use exact dict lookup first for speed
            if tok_lower in self.names_dict:
                capitalized = self.names_dict[tok_lower]
                # Add comma after name if it's at beginning or in greeting context
                if i == 0 or (i > 0 and tokens[i-1].lower() in ['hello', 'hi', 'dear', 'from', 'counter-offer']):
                    out.append(capitalized + ',')
                else:
                    out.append(capitalized)
            # Fallback to fuzzy match for names not in dict
            elif tok_lower in self.names_lex_lower:
                idx = self.names_lex_lower.index(tok_lower)
                capitalized = self.names_lex[idx]
                # Add comma after name if it's at beginning or in greeting context
                if i == 0 or (i > 0 and tokens[i-1].lower() in ['hello', 'hi', 'dear', 'from', 'counter-offer']):
                    out.append(capitalized + ',')
                else:
                    out.append(capitalized)
            # Capitalize first word even if not a name
            elif i == 0:
                out.append(tok_clean.capitalize())
            else:
                out.append(tok_clean)
        
        result = ' '.join(out)
        
        # Smart punctuation: question detection using pre-compiled pattern
        if not result.endswith(('.', '?', '!')):
            # Fast question check using cached set lookup on first word
            first_word = result.split()[0].lower() if result else ''
            if first_word in QUESTION_STARTERS:
                result += '?'
            else:
                result += '.'
        
        # Add colon before emails using pre-compiled pattern
        result = EMAIL_COLON_PATTERN.sub(
            lambda m: m.group(0)[:-1] + ': ' + m.group(0)[-1], 
            result
        )
        
        return result

    def process_one(self, text: str) -> str:
        cands = generate_candidates(text, self.names_lex, self.names_dict)
        best = self.ranker.choose_best(cands)
        # Add punctuation and capitalization
        best = self.add_punctuation_and_capitalization(best)
        return best

def run_file(input_path: str, output_path: str, names_lex_path: str, onnx_model_path: str = None, device: str = "cpu", max_length: int = 64):
    pp = PostProcessor(names_lex_path, onnx_model_path=onnx_model_path, device=device, max_length=max_length)
    rows = [json.loads(line) for line in open(input_path, 'r', encoding='utf-8')]
    out = []
    for r in rows:
        pred = pp.process_one(r["text"])
        out.append({"id": r["id"], "text": pred})
    with open(output_path, 'w', encoding='utf-8') as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
