"""
Gradient Typological Feature Extraction from Universal Dependencies.

Extracts continuous typological features from UD treebanks instead of
relying on discrete WALS categories.

Author: H M Shujaat Zaheer
Email: shujabis@gmail.com
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path
from collections import defaultdict


@dataclass
class GradientTypologicalFeatures:
    """
    Container for gradient typological features extracted from a language.
    
    All features are continuous values in [0, 1] representing proportions
    or ratios, unlike discrete WALS categories.
    """
    language_code: str
    language_name: str
    
    # Word order features (proportions summing to 1)
    word_order: Dict[str, float] = field(default_factory=dict)
    # e.g., {'SVO': 0.85, 'SOV': 0.08, 'VSO': 0.05, 'other': 0.02}
    
    # Head directionality (0 = fully head-final, 1 = fully head-initial)
    head_direction: float = 0.5
    
    # Adjective-Noun order (proportion of Adj-N vs N-Adj)
    adj_noun_order: float = 0.5  # 1 = always Adj-N, 0 = always N-Adj
    
    # Morphological features
    morphemes_per_word: float = 1.0  # Average morphemes per word
    prefix_suffix_ratio: float = 0.5  # 1 = all prefixes, 0 = all suffixes
    
    # Case marking (proportion of nominals with case marking)
    case_marking_proportion: float = 0.0
    
    # Sample size for confidence
    n_sentences: int = 0
    n_tokens: int = 0
    
    def to_vector(self) -> np.ndarray:
        """Convert features to numpy vector for probing."""
        features = []
        
        # Word order (6 values for SVO, SOV, VSO, VOS, OVS, OSV)
        order_keys = ['SVO', 'SOV', 'VSO', 'VOS', 'OVS', 'OSV']
        for key in order_keys:
            features.append(self.word_order.get(key, 0.0))
        
        # Other features
        features.extend([
            self.head_direction,
            self.adj_noun_order,
            self.morphemes_per_word / 5.0,  # Normalize
            self.prefix_suffix_ratio,
            self.case_marking_proportion
        ])
        
        return np.array(features, dtype=np.float32)
    
    def __repr__(self):
        return (f"GradientTypologicalFeatures({self.language_code}: "
                f"WO={self.word_order}, HD={self.head_direction:.2f})")


class GradientFeatureExtractor:
    """
    Extract gradient typological features from Universal Dependencies treebanks.
    
    Key innovation: Instead of assigning categorical labels (SVO/SOV),
    we compute continuous distributions that preserve gradient information.
    """
    
    def __init__(self, features_to_extract: Optional[List[str]] = None):
        """
        Initialize extractor.
        
        Args:
            features_to_extract: Which features to compute
        """
        self.features_to_extract = features_to_extract or [
            'word_order', 'head_direction', 'adj_noun', 'morphology', 'case'
        ]
        
        # Dependency relations for word order analysis
        self.subj_rels = {'nsubj', 'nsubj:pass', 'csubj'}
        self.obj_rels = {'obj', 'iobj', 'obl'}
        self.verb_upos = {'VERB', 'AUX'}
    
    def extract_from_conllu(self, filepath: str) -> GradientTypologicalFeatures:
        """
        Extract features from a CoNLL-U format file.
        
        Args:
            filepath: Path to .conllu file
            
        Returns:
            GradientTypologicalFeatures for the treebank
        """
        sentences = self._parse_conllu(filepath)
        
        # Extract language info from filename
        path = Path(filepath)
        lang_code = path.stem.split('-')[0] if '-' in path.stem else path.stem
        
        features = GradientTypologicalFeatures(
            language_code=lang_code,
            language_name=lang_code,
            n_sentences=len(sentences)
        )
        
        # Extract each feature type
        if 'word_order' in self.features_to_extract:
            features.word_order = self._extract_word_order(sentences)
        
        if 'head_direction' in self.features_to_extract:
            features.head_direction = self._extract_head_direction(sentences)
        
        if 'adj_noun' in self.features_to_extract:
            features.adj_noun_order = self._extract_adj_noun_order(sentences)
        
        if 'morphology' in self.features_to_extract:
            morph = self._extract_morphology(sentences)
            features.morphemes_per_word = morph['morphemes_per_word']
            features.prefix_suffix_ratio = morph['prefix_suffix_ratio']
        
        if 'case' in self.features_to_extract:
            features.case_marking_proportion = self._extract_case_marking(sentences)
        
        # Count tokens
        features.n_tokens = sum(len(s) for s in sentences)
        
        return features
    
    def _parse_conllu(self, filepath: str) -> List[List[Dict]]:
        """Parse CoNLL-U file into list of sentences."""
        sentences = []
        current_sentence = []
        
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                
                if not line:
                    if current_sentence:
                        sentences.append(current_sentence)
                        current_sentence = []
                elif line.startswith('#'):
                    continue
                else:
                    parts = line.split('\t')
                    if len(parts) >= 10 and '-' not in parts[0] and '.' not in parts[0]:
                        token = {
                            'id': int(parts[0]),
                            'form': parts[1],
                            'lemma': parts[2],
                            'upos': parts[3],
                            'xpos': parts[4],
                            'feats': parts[5],
                            'head': int(parts[6]) if parts[6] != '_' else 0,
                            'deprel': parts[7],
                            'deps': parts[8],
                            'misc': parts[9]
                        }
                        current_sentence.append(token)
        
        if current_sentence:
            sentences.append(current_sentence)
        
        return sentences
    
    def _extract_word_order(self, sentences: List[List[Dict]]) -> Dict[str, float]:
        """
        Extract word order distribution.
        
        Returns proportions for each word order type.
        """
        order_counts = defaultdict(int)
        total = 0
        
        for sentence in sentences:
            # Find main verb (root or first verb)
            verbs = [t for t in sentence if t['upos'] in self.verb_upos]
            if not verbs:
                continue
            
            # Find subject and object
            for verb in verbs:
                verb_pos = verb['id']
                subj_pos = None
                obj_pos = None
                
                for token in sentence:
                    if token['head'] == verb['id']:
                        if token['deprel'] in self.subj_rels:
                            subj_pos = token['id']
                        elif token['deprel'] in self.obj_rels:
                            obj_pos = token['id']
                
                if subj_pos and obj_pos:
                    # Determine order
                    positions = sorted([
                        ('S', subj_pos),
                        ('V', verb_pos),
                        ('O', obj_pos)
                    ], key=lambda x: x[1])
                    
                    order = ''.join([p[0] for p in positions])
                    order_counts[order] += 1
                    total += 1
        
        # Convert to proportions
        if total == 0:
            return {'SVO': 0.33, 'SOV': 0.33, 'VSO': 0.34}
        
        proportions = {}
        for order in ['SVO', 'SOV', 'VSO', 'VOS', 'OVS', 'OSV']:
            proportions[order] = order_counts[order] / total
        
        return proportions
    
    def _extract_head_direction(self, sentences: List[List[Dict]]) -> float:
        """
        Extract head directionality.
        
        Returns proportion of head-initial dependencies (0-1).
        """
        head_initial = 0
        head_final = 0
        
        for sentence in sentences:
            for token in sentence:
                if token['head'] == 0:
                    continue
                
                head_pos = token['head']
                dep_pos = token['id']
                
                if head_pos < dep_pos:
                    head_initial += 1
                else:
                    head_final += 1
        
        total = head_initial + head_final
        if total == 0:
            return 0.5
        
        return head_initial / total
    
    def _extract_adj_noun_order(self, sentences: List[List[Dict]]) -> float:
        """
        Extract adjective-noun order proportion.
        
        Returns proportion of Adj-N order (vs N-Adj).
        """
        adj_n = 0
        n_adj = 0
        
        for sentence in sentences:
            for token in sentence:
                if token['upos'] == 'ADJ' and token['deprel'] == 'amod':
                    head_id = token['head']
                    head_token = next(
                        (t for t in sentence if t['id'] == head_id),
                        None
                    )
                    
                    if head_token and head_token['upos'] == 'NOUN':
                        if token['id'] < head_id:
                            adj_n += 1
                        else:
                            n_adj += 1
        
        total = adj_n + n_adj
        if total == 0:
            return 0.5
        
        return adj_n / total
    
    def _extract_morphology(self, sentences: List[List[Dict]]) -> Dict[str, float]:
        """Extract morphological features."""
        total_morphemes = 0
        total_words = 0
        prefix_count = 0
        suffix_count = 0
        
        for sentence in sentences:
            for token in sentence:
                # Estimate morphemes from features
                feats = token['feats']
                if feats and feats != '_':
                    n_feats = len(feats.split('|'))
                    total_morphemes += n_feats + 1  # +1 for stem
                else:
                    total_morphemes += 1
                total_words += 1
        
        morphemes_per_word = total_morphemes / total_words if total_words > 0 else 1.0
        
        # Prefix/suffix ratio would require morphological analysis
        # Default to balanced
        prefix_suffix_ratio = 0.5
        
        return {
            'morphemes_per_word': morphemes_per_word,
            'prefix_suffix_ratio': prefix_suffix_ratio
        }
    
    def _extract_case_marking(self, sentences: List[List[Dict]]) -> float:
        """Extract proportion of case-marked nominals."""
        case_marked = 0
        total_nominals = 0
        
        for sentence in sentences:
            for token in sentence:
                if token['upos'] in {'NOUN', 'PROPN', 'PRON'}:
                    total_nominals += 1
                    feats = token['feats']
                    if feats and 'Case=' in feats:
                        case_marked += 1
        
        if total_nominals == 0:
            return 0.0
        
        return case_marked / total_nominals


def extract_features_for_languages(
    ud_path: str,
    languages: Optional[List[str]] = None
) -> Dict[str, GradientTypologicalFeatures]:
    """
    Extract gradient features for multiple languages.
    
    Args:
        ud_path: Path to UD treebanks directory
        languages: Language codes to process (None = all)
        
    Returns:
        Dictionary mapping language codes to features
    """
    extractor = GradientFeatureExtractor()
    results = {}
    
    ud_dir = Path(ud_path)
    
    for treebank_dir in ud_dir.iterdir():
        if not treebank_dir.is_dir():
            continue
        
        # Find train file
        conllu_files = list(treebank_dir.glob('*-train.conllu'))
        if not conllu_files:
            continue
        
        lang_code = treebank_dir.name.split('_')[0].replace('UD_', '')
        
        if languages and lang_code not in languages:
            continue
        
        try:
            features = extractor.extract_from_conllu(str(conllu_files[0]))
            results[lang_code] = features
            print(f"Extracted features for {lang_code}")
        except Exception as e:
            print(f"Error processing {lang_code}: {e}")
    
    return results
