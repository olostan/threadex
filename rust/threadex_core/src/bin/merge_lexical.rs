//! Industrial Streaming K-Way Merge for Lexical Inverted Index.
//!
//! Merges 90 sorted partial index chunks into final `lexical_lexicon.bin` and `lexical_postings.bin`
//! using a Min-Heap with < 50 MB of RAM and sequential streaming I/O.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use memmap2::MmapOptions;
use telezip_core::{LEXICON_ENTRY_SIZE, TERM_MAX_BYTES, LexiconEntry};

#[derive(Parser, Debug)]
#[command(author, version, about = "TeleZip V4: Streaming K-Way Lexical Index Merger")]
struct Args {
    #[arg(short, long, default_value = "./index_data")]
    dir: PathBuf,
}

struct ChunkReader {
    mmap: memmap2::Mmap,
    num_terms: usize,
    curr_term_idx: usize,
    postings_start: usize,
}

impl ChunkReader {
    fn new(path: PathBuf) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let f = File::open(path)?;
        let mmap = unsafe { MmapOptions::new().map(&f)? };
        let num_terms = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let postings_start = 8 + num_terms * std::mem::size_of::<LexiconEntry>();

        Ok(Self {
            mmap,
            num_terms,
            curr_term_idx: 0,
            postings_start,
        })
    }

    fn current_entry(&self) -> Option<LexiconEntry> {
        if self.curr_term_idx < self.num_terms {
            let off = 8 + self.curr_term_idx * std::mem::size_of::<LexiconEntry>();
            let slice = &self.mmap[off..off + std::mem::size_of::<LexiconEntry>()];
            let entry = unsafe { std::ptr::read_unaligned(slice.as_ptr() as *const LexiconEntry) };
            Some(entry)
        } else {
            None
        }
    }

    fn current_postings(&self, entry: &LexiconEntry) -> &[u32] {
        let off = self.postings_start + (entry.postings_offset as usize) * 4;
        let cnt = entry.doc_count as usize;
        let ptr = unsafe { self.mmap.as_ptr().add(off) as *const u32 };
        unsafe { std::slice::from_raw_parts(ptr, cnt) }
    }

    fn advance(&mut self) {
        self.curr_term_idx += 1;
    }
}

struct HeapItem {
    term: [u8; TERM_MAX_BYTES],
    chunk_idx: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.term == other.term
    }
}

impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

// Min-heap ordering: reverse cmp
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other.term.cmp(&self.term)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args = Args::parse();

    println!("======================================================================");
    println!("⚡ TeleZip V4: Streaming K-Way Lexical Index Merger");
    println!("  Directory: {:?}", args.dir);
    println!("======================================================================");

    let t0 = Instant::now();

    // 1. Discover all partial_lex_*.bin files
    let mut partial_files = Vec::new();
    for entry in std::fs::read_dir(&args.dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with("partial_lex_") && name.ends_with(".bin") {
            partial_files.push(entry.path());
        }
    }
    partial_files.sort();

    println!("✓ Found {} partial chunk files to merge.", partial_files.len());
    if partial_files.is_empty() {
        println!("No partial files found.");
        return Ok(());
    }

    // 2. Open Chunk Readers
    let mut readers = Vec::with_capacity(partial_files.len());
    for pf in &partial_files {
        readers.push(ChunkReader::new(pf.clone())?);
    }

    // 3. Initialize Min-Heap
    let mut heap = BinaryHeap::with_capacity(readers.len());
    for (i, r) in readers.iter().enumerate() {
        if let Some(entry) = r.current_entry() {
            heap.push(HeapItem {
                term: entry.term,
                chunk_idx: i,
            });
        }
    }

    let lexicon_path = args.dir.join("lexical_lexicon.bin");
    let postings_path = args.dir.join("lexical_postings.bin");

    let mut f_lex = BufWriter::with_capacity(8 * 1024 * 1024, File::create(&lexicon_path)?);
    let mut f_post = BufWriter::with_capacity(32 * 1024 * 1024, File::create(&postings_path)?);

    let mut total_unique_terms = 0u64;
    let mut curr_post_idx = 0u64;
    let mut term_buffer = Vec::with_capacity(65536);

    // 4. Streaming Merge Loop
    while let Some(top) = heap.pop() {
        let current_term = top.term;
        term_buffer.clear();

        // Process top item
        let r = &mut readers[top.chunk_idx];
        let entry = r.current_entry().unwrap();
        term_buffer.extend_from_slice(r.current_postings(&entry));
        r.advance();
        if let Some(next_entry) = r.current_entry() {
            heap.push(HeapItem {
                term: next_entry.term,
                chunk_idx: top.chunk_idx,
            });
        }

        // Gather all other chunks that have the exact same term
        while let Some(next_top) = heap.peek() {
            if next_top.term == current_term {
                let next_item = heap.pop().unwrap();
                let r_next = &mut readers[next_item.chunk_idx];
                let entry_next = r_next.current_entry().unwrap();
                term_buffer.extend_from_slice(r_next.current_postings(&entry_next));
                r_next.advance();
                if let Some(next_entry) = r_next.current_entry() {
                    heap.push(HeapItem {
                        term: next_entry.term,
                        chunk_idx: next_item.chunk_idx,
                    });
                }
            } else {
                break;
            }
        }

        // Sort and deduplicate postings for this term
        term_buffer.sort_unstable();
        term_buffer.dedup();

        let count = term_buffer.len() as u32;
        let lex_entry = LexiconEntry {
            term: current_term,
            postings_offset: curr_post_idx,
            doc_count: count,
        };

        let lex_bytes = unsafe {
            std::slice::from_raw_parts(
                &lex_entry as *const _ as *const u8,
                std::mem::size_of::<LexiconEntry>(),
            )
        };
        f_lex.write_all(lex_bytes)?;

        let post_bytes = unsafe {
            std::slice::from_raw_parts(
                term_buffer.as_ptr() as *const u8,
                term_buffer.len() * 4,
            )
        };
        f_post.write_all(post_bytes)?;

        curr_post_idx += count as u64;
        total_unique_terms += 1;

        if total_unique_terms % 500_000 == 0 {
            print!("\r  Merged {total_unique_terms} terms... (Elapsed: {:.1?})", t0.elapsed());
            std::io::stdout().flush().unwrap();
        }
    }

    f_lex.flush()?;
    f_post.flush()?;

    println!("\n✓ Streaming merge complete! Global unique terms: {total_unique_terms}");

    // Drop readers before removing partial files
    drop(readers);
    for pf in &partial_files {
        let _ = std::fs::remove_file(pf);
    }
    println!("✓ Cleaned up {} partial chunk files.", partial_files.len());

    let dt = t0.elapsed();
    println!("======================================================================");
    println!("🎉 Final Lexical Inverted Index created in {:.2?}!", dt);
    println!("  📁 Lexicon:  {:?} ({:.2} MB)", lexicon_path, std::fs::metadata(&lexicon_path)?.len() as f64 / (1024.0 * 1024.0));
    println!("  📁 Postings: {:?} ({:.2} GB)", postings_path, std::fs::metadata(&postings_path)?.len() as f64 / (1024.0 * 1024.0 * 1024.0));
    println!("======================================================================");

    Ok(())
}
