//! Zero-Copy Lexical AST Evaluator over Inverted Postings and Memory-Mapped CSV.

use std::collections::HashSet;
use crate::{TERM_MAX_BYTES, LEXICON_ENTRY_SIZE, RECORD_SIZE, LexiconEntry};
use crate::query_parser::QueryNode;

pub struct Evaluator<'a> {
    lex_mmap: &'a [u8],
    post_mmap: &'a [u8],
    rec_mmap: &'a [u8],
    csv_mmap: &'a [u8],
}

impl<'a> Evaluator<'a> {
    pub fn new(
        lex_mmap: &'a [u8],
        post_mmap: &'a [u8],
        rec_mmap: &'a [u8],
        csv_mmap: &'a [u8],
    ) -> Self {
        Self {
            lex_mmap,
            post_mmap,
            rec_mmap,
            csv_mmap,
        }
    }

    /// Recursively evaluates the AST and returns sorted document row indices.
    pub fn evaluate(&self, node: &QueryNode, limit: usize) -> Vec<u32> {
        let mut candidates = self.eval_node(node);
        candidates.truncate(limit);
        candidates
    }

    fn eval_node(&self, node: &QueryNode) -> Vec<u32> {
        match node {
            QueryNode::Term(stem, raw) => {
                // Rule 0: Vocabulary Guard. If exact stem has healthy results (>= 50 docs), return immediately!
                let direct_results = self.lookup_term(stem);
                if direct_results.len() >= 50 {
                    return direct_results;
                }

                // 1. Unsupervised Viterbi compound segmentation (e.g. nakiyv -> na + kiyv)
                if let Some((left, right)) = self.try_split_compound(raw) {
                    println!("💡 Auto-split compound query: '{}' ➔ '{}' + '{}'", raw, left, right);
                    let mut r_candidates = Vec::new();
                    let r_stems = crate::extract_stems(&right);
                    if let Some(rs) = r_stems.first() {
                        r_candidates = self.lookup_term(rs);
                    }
                    if r_candidates.is_empty() {
                        if let Some(r_corr) = self.bayesian_correct_spelling(&right) {
                            println!("💡 Auto-corrected split term: '{}' ➔ '{}'", right, r_corr);
                            let rc_stems = crate::extract_stems(&r_corr);
                            if let Some(rcs) = rc_stems.first() {
                                r_candidates = self.lookup_term(rcs);
                            }
                        }
                    }

                    let l_lower = left.to_lowercase();
                    let mut matched = Vec::new();
                    for &row_idx in r_candidates.iter().take(10000) {
                        if let Some(text) = self.get_message_text(row_idx) {
                            if text.to_lowercase().contains(&l_lower) {
                                matched.push(row_idx);
                            }
                        }
                    }
                    if !matched.is_empty() {
                        return matched;
                    }
                    if !r_candidates.is_empty() {
                        return r_candidates;
                    }
                }

                // 2. Bayesian spell correction against 8.57M corpus lexicon for low-freq words / typos
                if let Some(corrected) = self.bayesian_correct_spelling(raw) {
                    println!("💡 Auto-corrected typo query: '{}' ➔ '{}'", raw, corrected);
                    let c_stems = crate::extract_stems(&corrected);
                    if let Some(cs) = c_stems.first() {
                        return self.lookup_term(cs);
                    }
                }

                // 3. Exact lexicon term lookup fallback
                direct_results
            }
            QueryNode::Phrase(phrase, stems) => {
                if stems.is_empty() {
                    return Vec::new();
                }
                // Step 1: Intersect all stem posting lists
                let mut candidates = self.lookup_term(&stems[0]);
                for s in &stems[1..] {
                    let plist = self.lookup_term(s);
                    candidates = intersect_sorted(&candidates, &plist);
                    if candidates.is_empty() {
                        return candidates;
                    }
                }

                // Step 2: Exact verbatim substring check on candidate CSV slices
                let phrase_lower = phrase.to_lowercase();
                let phrase_bytes = phrase_lower.as_bytes();

                candidates.retain(|&row_idx| {
                    if let Some(text) = self.get_message_text(row_idx) {
                        text.to_lowercase().contains(&phrase_lower)
                    } else {
                        false
                    }
                });

                candidates
            }
            QueryNode::Prefix(prefix_bytes, _raw) => {
                self.lookup_prefix(prefix_bytes)
            }
            QueryNode::And(children) => {
                if children.is_empty() {
                    return Vec::new();
                }

                // Separate positive and negative clauses
                let mut positive_lists = Vec::new();
                let mut negative_lists = Vec::new();

                for child in children {
                    match child {
                        QueryNode::Not(neg_target) => {
                            negative_lists.push(self.eval_node(neg_target));
                        }
                        _ => {
                            positive_lists.push(self.eval_node(child));
                        }
                    }
                }

                if positive_lists.is_empty() {
                    return Vec::new();
                }

                // Intersect positive lists smallest first
                positive_lists.sort_by_key(|l| l.len());
                let mut result = positive_lists.remove(0);

                for pl in positive_lists {
                    result = intersect_sorted(&result, &pl);
                    if result.is_empty() {
                        return result;
                    }
                }

                // Subtract negative lists
                for neg in negative_lists {
                    result = difference_sorted(&result, &neg);
                    if result.is_empty() {
                        return result;
                    }
                }

                result
            }
            QueryNode::Or(children) => {
                if children.is_empty() {
                    return Vec::new();
                }
                let mut all_lists = Vec::new();
                for child in children {
                    all_lists.push(self.eval_node(child));
                }
                union_sorted_multi(all_lists)
            }
            QueryNode::Not(inner) => {
                // Standalone NOT: typically not executed alone in search engines without a universe set
                Vec::new()
            }
        }
    }

    fn lookup_term_count(&self, stem: &[u8; TERM_MAX_BYTES]) -> u32 {
        let num_terms = self.lex_mmap.len() / LEXICON_ENTRY_SIZE;
        if num_terms == 0 {
            return 0;
        }

        let entries: &[LexiconEntry] = unsafe {
            std::slice::from_raw_parts(self.lex_mmap.as_ptr() as *const LexiconEntry, num_terms)
        };

        if let Ok(idx) = entries.binary_search_by(|e| e.term.cmp(stem)) {
            entries[idx].doc_count
        } else {
            0
        }
    }

    pub fn lookup_df_for_word(&self, word: &str) -> u32 {
        let stems = crate::extract_stems(word);
        if let Some(s) = stems.first() {
            self.lookup_term_count(s)
        } else {
            0
        }
    }

    /// Data-driven Bayesian spell checker (SymSpell) evaluating 1-edit distance variations against 8.57M lexicon.
    pub fn bayesian_correct_spelling(&self, word: &str) -> Option<String> {
        let word_clean = word.to_lowercase();
        if word_clean.chars().count() < 3 {
            return None;
        }

        let raw_df = self.lookup_df_for_word(&word_clean);
        if raw_df >= 2000 {
            return None;
        }

        let chars: Vec<char> = word_clean.chars().collect();
        let len = chars.len();
        let mut candidates = HashSet::new();

        // 1. Deletions
        for i in 0..len {
            let mut cand: String = chars[..i].iter().collect();
            cand.extend(chars[i + 1..].iter());
            candidates.insert(cand);
        }

        // 2. Transpositions of adjacent characters
        for i in 0..len.saturating_sub(1) {
            let mut cand: String = chars[..i].iter().collect();
            cand.push(chars[i + 1]);
            cand.push(chars[i]);
            cand.extend(chars[i + 2..].iter());
            candidates.insert(cand);
        }

        // 3. Substitutions
        let substitutes = ['e', 'y', 'i', 'u', 'o', 'a', 'и', 'і', 'е', 'я', 'ю', 'ы', 'j', 'k', 'v', 'w'];
        for i in 0..len {
            for &c in &substitutes {
                if c != chars[i] {
                    let mut cand: String = chars[..i].iter().collect();
                    cand.push(c);
                    cand.extend(chars[i + 1..].iter());
                    candidates.insert(cand);
                }
            }
        }

        let mut best_cand = None;
        let mut best_score = (raw_df as f64 + 1.0).ln();

        if raw_df >= 500 {
            return None;
        }

        for cand in candidates {
            let cand_df = self.lookup_df_for_word(&cand);
            if cand_df > 0 {
                let score = (cand_df as f64 + 1.0).ln() - 1.5;
                if score > best_score {
                    best_score = score;
                    if cand_df >= 500 && cand_df > raw_df * 10 {
                        best_cand = Some(cand);
                    }
                }
            }
        }

        best_cand
    }

    /// Evaluates candidate split positions using Viterbi log-probability over lexicon document counts.
    pub fn try_split_compound(&self, raw_word: &str) -> Option<(String, String)> {
        let chars: Vec<char> = raw_word.chars().collect();
        let len = chars.len();
        if len < 4 {
            return None;
        }

        let raw_df = self.lookup_df_for_word(raw_word);
        if raw_df >= 10_000 {
            return None;
        }

        let stem_raw = crate::extract_stems(raw_word);
        let stem_raw_entry = stem_raw.first().copied();

        let mut best_split = None;
        let ln_n = 19.92_f64;
        let mut best_score = (raw_df as f64 + 1.0).ln() - ln_n;

        // Common prepositions and grammatical particles
        let prepositions = [
            "na", "на", "в", "у", "до", "по", "під", "від", "над", "за", "з", "із",
            "про", "без", "для", "in", "to", "on", "at", "with", "from", "of", "de"
        ];

        for split_pos in 1..len {
            let left: String = chars[..split_pos].iter().collect();
            let right: String = chars[split_pos..].iter().collect();

            if left.is_empty() || right.len() < 3 {
                continue;
            }

            let left_stems = crate::extract_stems(&left);
            if let (Some(s_raw), Some(s_left)) = (stem_raw_entry, left_stems.first()) {
                if s_raw == *s_left {
                    continue; // Suffix truncation, not a compound
                }
            }

            let left_lower = left.to_lowercase();
            let is_prep = prepositions.iter().any(|&p| p == left_lower);

            let cnt_left = if is_prep {
                10_000_000
            } else {
                self.lookup_df_for_word(&left)
            };

            let cnt_right = self.lookup_df_for_word(&right);

            // Right part may have a typo (e.g. kiyv -> kyiv / kiev)
            let (eff_r_word, eff_r_df) = if let Some(r_corr) = self.bayesian_correct_spelling(&right) {
                let r_df = self.lookup_df_for_word(&r_corr);
                (r_corr, r_df)
            } else {
                (right, cnt_right)
            };

            if cnt_left >= 50 && eff_r_df >= 500 && eff_r_df > raw_df * 2 {
                let mut score = ((cnt_left as f64).ln() - ln_n) + ((eff_r_df as f64).ln() - ln_n) - 1.0;
                if is_prep {
                    score += 4.0;
                }
                if score > best_score {
                    best_score = score;
                    best_split = Some((left, eff_r_word));
                }
            }
        }

        best_split
    }

    fn lookup_term(&self, stem: &[u8; TERM_MAX_BYTES]) -> Vec<u32> {
        let num_terms = self.lex_mmap.len() / LEXICON_ENTRY_SIZE;
        if num_terms == 0 {
            return Vec::new();
        }

        let entries: &[LexiconEntry] = unsafe {
            std::slice::from_raw_parts(self.lex_mmap.as_ptr() as *const LexiconEntry, num_terms)
        };

        if let Ok(idx) = entries.binary_search_by(|e| e.term.cmp(stem)) {
            let off = entries[idx].postings_offset as usize;
            let cnt = entries[idx].doc_count as usize;
            let ptr = unsafe { self.post_mmap.as_ptr().add(off * 4) as *const u32 };
            let slice: &[u32] = unsafe { std::slice::from_raw_parts(ptr, cnt) };
            slice.to_vec()
        } else {
            Vec::new()
        }
    }

    fn lookup_prefix(&self, prefix: &[u8]) -> Vec<u32> {
        let num_terms = self.lex_mmap.len() / LEXICON_ENTRY_SIZE;
        if num_terms == 0 {
            return Vec::new();
        }

        let entries: &[LexiconEntry] = unsafe {
            std::slice::from_raw_parts(self.lex_mmap.as_ptr() as *const LexiconEntry, num_terms)
        };

        // Binary search for first entry starting with prefix
        let start_idx = match entries.binary_search_by(|e| {
            if e.term.starts_with(prefix) {
                std::cmp::Ordering::Equal
            } else {
                e.term.cmp(&pad_term(prefix))
            }
        }) {
            Ok(idx) => {
                let mut first = idx;
                while first > 0 && entries[first - 1].term.starts_with(prefix) {
                    first -= 1;
                }
                first
            }
            Err(idx) => idx,
        };

        let mut all_lists = Vec::new();
        for i in start_idx..num_terms {
            if !entries[i].term.starts_with(prefix) {
                break;
            }
            let off = entries[i].postings_offset as usize;
            let cnt = entries[i].doc_count as usize;
            let ptr = unsafe { self.post_mmap.as_ptr().add(off * 4) as *const u32 };
            let slice: &[u32] = unsafe { std::slice::from_raw_parts(ptr, cnt) };
            all_lists.push(slice.to_vec());
        }

        union_sorted_multi(all_lists)
    }

    fn get_message_text(&self, row_idx: u32) -> Option<&str> {
        let base = (row_idx as usize) * RECORD_SIZE;
        if base + RECORD_SIZE > self.rec_mmap.len() {
            return None;
        }

        let csv_off = u64::from_le_bytes(self.rec_mmap[base + 80..base + 88].try_into().unwrap()) as usize;
        let csv_len = u32::from_le_bytes(self.rec_mmap[base + 88..base + 92].try_into().unwrap()) as usize;

        if csv_off + csv_len > self.csv_mmap.len() {
            return None;
        }

        let raw = &self.csv_mmap[csv_off..csv_off + csv_len];
        std::str::from_utf8(raw).ok()
    }
}

fn pad_term(prefix: &[u8]) -> [u8; TERM_MAX_BYTES] {
    let mut b = [0u8; TERM_MAX_BYTES];
    let len = prefix.len().min(TERM_MAX_BYTES);
    b[..len].copy_from_slice(&prefix[..len]);
    b
}

fn intersect_sorted(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len().min(b.len()));
    let mut i = 0;
    let mut j = 0;

    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            out.push(a[i]);
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

fn difference_sorted(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len());
    let mut i = 0;
    let mut j = 0;

    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            out.push(a[i]);
            i += 1;
        } else {
            j += 1;
        }
    }
    while i < a.len() {
        out.push(a[i]);
        i += 1;
    }
    out
}

fn union_sorted_multi(lists: Vec<Vec<u32>>) -> Vec<u32> {
    if lists.is_empty() {
        return Vec::new();
    }
    if lists.len() == 1 {
        return lists.into_iter().next().unwrap();
    }

    let mut set = HashSet::with_capacity(lists.iter().map(|l| l.len()).sum());
    for l in lists {
        for doc_id in l {
            set.insert(doc_id);
        }
    }

    let mut out: Vec<u32> = set.into_iter().collect();
    out.sort_unstable();
    out
}
