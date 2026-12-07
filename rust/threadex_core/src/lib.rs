//! TeleZip V4 Core Engine: Zero-Copy Binary Index Data Structures and Algorithms.

pub mod query_parser;
pub mod evaluator;

pub const RECORD_SIZE: usize = 96;
pub const NUM_CENTROIDS: usize = 4096;
pub const LEXICON_ENTRY_SIZE: usize = 32;
pub const TERM_MAX_BYTES: usize = 20;

#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct RawRecord {
    pub mid: u64,
    pub channel_id: i64,
    pub message_id: u64,
    pub timestamp: u32,
    pub centroid_id: i32,
    pub pq48: [u8; 48],
    pub csv_offset: u64,
    pub csv_length: u32,
    pub prev_message_idx: u32,
}

#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct LexiconEntry {
    pub term: [u8; TERM_MAX_BYTES],
    pub postings_offset: u64,
    pub doc_count: u32,
}

#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct IvfOffsetEntry {
    pub offset: u64,
    pub count: u64,
}

/// Extracts alphanumeric prefix stems (3-4 chars) for fast inflected search.
pub fn extract_stems(text: &str) -> Vec<[u8; TERM_MAX_BYTES]> {
    let mut stems = Vec::with_capacity(32);
    let mut word = String::with_capacity(64);

    for c in text.chars() {
        if c.is_alphanumeric() {
            for lc in c.to_lowercase() {
                word.push(lc);
            }
        } else if !word.is_empty() {
            if word.chars().count() >= 3 {
                let stem_str: String = word.chars().take(4).collect();
                let stem_bytes = stem_str.as_bytes();
                if !stem_bytes.is_empty() && stem_bytes.len() <= TERM_MAX_BYTES {
                    let mut entry = [0u8; TERM_MAX_BYTES];
                    entry[..stem_bytes.len()].copy_from_slice(stem_bytes);
                    stems.push(entry);
                }
            }
            word.clear();
        }
    }

    if !word.is_empty() && word.chars().count() >= 3 {
        let stem_str: String = word.chars().take(4).collect();
        let stem_bytes = stem_str.as_bytes();
        if !stem_bytes.is_empty() && stem_bytes.len() <= TERM_MAX_BYTES {
            let mut entry = [0u8; TERM_MAX_BYTES];
            entry[..stem_bytes.len()].copy_from_slice(stem_bytes);
            stems.push(entry);
        }
    }

    stems.sort_unstable();
    stems.dedup();
    stems
}
