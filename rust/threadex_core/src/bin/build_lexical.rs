//! Blazing-Fast Parallel Lexical Inverted Index Builder in Rust (Elasticsearch Drop-In Replacement).
//!
//! Indexes 448.9M messages into a zero-copy lexical inverted index using Rayon and memory maps:
//! 1. `lexical_lexicon.bin`: 32-byte term entries sorted alphabetically.
//! 2. `lexical_postings.bin`: Contiguous uint32 posting lists of document row indices.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use hashbrown::HashMap;
use memmap2::MmapOptions;
use rayon::prelude::*;
use telezip_core::{RECORD_SIZE, TERM_MAX_BYTES, LexiconEntry, extract_stems};

#[derive(Parser, Debug)]
#[command(author, version, about = "TeleZip V4: Native Rust Lexical Inverted Index Generator")]
struct Args {
    #[arg(short, long, default_value = "./index_data/records_96.bin")]
    records: PathBuf,

    #[arg(short, long, default_value = "./data/messages.csv")]
    csv: PathBuf,

    #[arg(short, long, default_value = "./index_data")]
    output_dir: PathBuf,

    #[arg(short, long)]
    max_records: Option<usize>,

    #[arg(long, default_value_t = 2_000_000)]
    chunk_size: usize,
}

fn extract_csv_text(raw_line: &[u8]) -> Option<&str> {
    // CSV format: msg_id, channel_id, channel_name, msg_url, ... , content at field index 9
    // Split by comma
    let mut field_idx = 0;
    let mut field_start = 0;
    let mut in_quotes = false;

    let len = raw_line.len();
    for i in 0..len {
        let b = raw_line[i];
        if b == b'"' {
            in_quotes = !in_quotes;
        } else if b == b',' && !in_quotes {
            if field_idx == 9 {
                let slice = &raw_line[field_start..i];
                let trimmed = trim_quotes_and_whitespace(slice);
                return std::str::from_utf8(trimmed).ok();
            }
            field_idx += 1;
            field_start = i + 1;
        }
    }

    if field_idx == 9 && field_start < len {
        let slice = &raw_line[field_start..len];
        let trimmed = trim_quotes_and_whitespace(slice);
        return std::str::from_utf8(trimmed).ok();
    }

    None
}

fn trim_quotes_and_whitespace(mut slice: &[u8]) -> &[u8] {
    while let Some(&b) = slice.first() {
        if b == b'"' || b == b' ' || b == b'\r' || b == b'\n' || b == b'\t' {
            slice = &slice[1..];
        } else {
            break;
        }
    }
    while let Some(&b) = slice.last() {
        if b == b'"' || b == b' ' || b == b'\r' || b == b'\n' || b == b'\t' {
            slice = &slice[..slice.len() - 1];
        } else {
            break;
        }
    }
    slice
}

fn process_chunk(
    rec_slice: &[u8],
    csv_mmap: &[u8],
    start_row: usize,
    count: usize,
) -> HashMap<[u8; TERM_MAX_BYTES], Vec<u32>> {
    // Process records in parallel batches of 50,000 using Rayon
    let sub_batch_size = 50_000;
    let num_sub_batches = (count + sub_batch_size - 1) / sub_batch_size;

    (0..num_sub_batches)
        .into_par_iter()
        .map(|sb| {
            let sb_start = sb * sub_batch_size;
            let sb_end = (sb_start + sub_batch_size).min(count);
            let mut local_map: HashMap<[u8; TERM_MAX_BYTES], Vec<u32>> = HashMap::with_capacity(8192);

            for i in sb_start..sb_end {
                let row_idx = (start_row + i) as u32;
                let base = i * RECORD_SIZE;
                let csv_off = u64::from_le_bytes(rec_slice[base + 80..base + 88].try_into().unwrap()) as usize;
                let csv_len = u32::from_le_bytes(rec_slice[base + 88..base + 92].try_into().unwrap()) as usize;

                if csv_len < 15 || csv_len > 4000 || csv_off + csv_len > csv_mmap.len() {
                    continue;
                }

                let line_bytes = &csv_mmap[csv_off..csv_off + csv_len];
                if let Some(text) = extract_csv_text(line_bytes) {
                    let stems = extract_stems(text);
                    for s in stems {
                        local_map.entry(s).or_default().push(row_idx);
                    }
                }
            }

            local_map
        })
        .reduce(
            || HashMap::new(),
            |mut a, b| {
                for (k, v) in b {
                    a.entry(k).or_default().extend(v);
                }
                a
            },
        )
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args = Args::parse();

    println!("======================================================================");
    println!("⚡ TeleZip V4: Native Rust Parallel Lexical Inverted Index Builder");
    println!("  Records file: {:?}", args.records);
    println!("  CSV file:     {:?}", args.csv);
    println!("  Output dir:   {:?}", args.output_dir);
    println!("======================================================================");

    let t0 = Instant::now();
    let f_rec = File::open(&args.records)?;
    let rec_mmap = unsafe { MmapOptions::new().map(&f_rec)? };

    let available_records = rec_mmap.len() / RECORD_SIZE;
    let total_records = match args.max_records {
        Some(max) => max.min(available_records),
        None => available_records,
    };

    println!("✓ Mapped {total_records} records ({:.2} GB).", (total_records * RECORD_SIZE) as f64 / (1024.0 * 1024.0 * 1024.0));

    let f_csv = File::open(&args.csv)?;
    let csv_mmap = unsafe { MmapOptions::new().map(&f_csv)? };
    println!("✓ Mapped CSV file ({:.2} GB).", csv_mmap.len() as f64 / (1024.0 * 1024.0 * 1024.0));

    std::fs::create_dir_all(&args.output_dir)?;
    let lexicon_path = args.output_dir.join("lexical_lexicon.bin");
    let postings_path = args.output_dir.join("lexical_postings.bin");

    let mut partial_files = Vec::new();

    // Step 1: Process in chunks and write sorted partial index files
    let mut chunk_idx = 0;
    for start in (0..total_records).step_by(args.chunk_size) {
        let count = args.chunk_size.min(total_records - start);
        let t_chunk = Instant::now();
        let pct = (start + count) as f64 / total_records as f64 * 100.0;

        print!("🔨 Indexing Chunk #{chunk_idx} (Rows {start} to {} - {pct:.1}%)... ", start + count);
        std::io::stdout().flush().unwrap();

        let rec_slice = &rec_mmap[start * RECORD_SIZE..(start + count) * RECORD_SIZE];
        let postings = process_chunk(rec_slice, &csv_mmap, start, count);

        // Sort terms
        let mut sorted_terms: Vec<[u8; TERM_MAX_BYTES]> = postings.keys().cloned().collect();
        sorted_terms.sort_unstable();

        let chunk_file = args.output_dir.join(format!("partial_lex_{:04}.bin", chunk_idx));
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&chunk_file)?);

        // Header: num_terms (u64)
        writer.write_all(&(sorted_terms.len() as u64).to_le_bytes())?;

        let mut curr_offset = 0u64;
        // Lexicon entries
        for t in &sorted_terms {
            let plist = &postings[t];
            let count = plist.len() as u32;
            let entry = LexiconEntry {
                term: *t,
                postings_offset: curr_offset,
                doc_count: count,
            };
            let entry_bytes = unsafe {
                std::slice::from_raw_parts(
                    &entry as *const _ as *const u8,
                    std::mem::size_of::<LexiconEntry>(),
                )
            };
            writer.write_all(entry_bytes)?;
            curr_offset += count as u64;
        }

        // Postings arrays
        for t in &sorted_terms {
            let plist = &postings[t];
            let post_bytes = unsafe {
                std::slice::from_raw_parts(
                    plist.as_ptr() as *const u8,
                    plist.len() * 4,
                )
            };
            writer.write_all(post_bytes)?;
        }

        writer.flush()?;
        partial_files.push(chunk_file);

        let dt = t_chunk.elapsed();
        println!(
            "Saved {} terms in {:.2?} ({:.0} msg/s)",
            sorted_terms.len(),
            dt,
            count as f64 / dt.as_secs_f64()
        );
        chunk_idx += 1;
    }

    // Step 2: Merge partial index files into production zero-copy structures
    println!("\n======================================================================");
    println!("📦 Merging {} partial index files into final zero-copy tables...", partial_files.len());
    let t_merge = Instant::now();

    let mut global_merged: HashMap<[u8; TERM_MAX_BYTES], Vec<u32>> = HashMap::new();

    for pf in &partial_files {
        let f = File::open(pf)?;
        let mmap = unsafe { MmapOptions::new().map(&f)? };
        let num_terms = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;

        let lex_start = 8;
        let lex_bytes_len = num_terms * std::mem::size_of::<LexiconEntry>();
        let postings_start = lex_start + lex_bytes_len;

        let entries: &[LexiconEntry] = unsafe {
            std::slice::from_raw_parts(
                mmap[lex_start..lex_start + lex_bytes_len].as_ptr() as *const LexiconEntry,
                num_terms,
            )
        };

        let postings_slice: &[u32] = unsafe {
            let remaining_bytes = mmap.len() - postings_start;
            std::slice::from_raw_parts(
                mmap[postings_start..].as_ptr() as *const u32,
                remaining_bytes / 4,
            )
        };

        for e in entries {
            let off = e.postings_offset as usize;
            let cnt = e.doc_count as usize;
            let plist = &postings_slice[off..off + cnt];
            global_merged.entry(e.term).or_default().extend_from_slice(plist);
        }
    }

    let mut final_terms: Vec<[u8; TERM_MAX_BYTES]> = global_merged.keys().cloned().collect();
    final_terms.sort_unstable();
    println!("✓ Global unique terms: {}", final_terms.len());

    let mut f_lex = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&lexicon_path)?);
    let mut f_post = BufWriter::with_capacity(16 * 1024 * 1024, File::create(&postings_path)?);

    let mut curr_post_idx = 0u64;
    for t in &final_terms {
        let plist = global_merged.get_mut(t).unwrap();
        plist.sort_unstable();
        plist.dedup();

        let count = plist.len() as u32;
        let entry = LexiconEntry {
            term: *t,
            postings_offset: curr_post_idx,
            doc_count: count,
        };
        let entry_bytes = unsafe {
            std::slice::from_raw_parts(
                &entry as *const _ as *const u8,
                std::mem::size_of::<LexiconEntry>(),
            )
        };
        f_lex.write_all(entry_bytes)?;

        let post_bytes = unsafe {
            std::slice::from_raw_parts(
                plist.as_ptr() as *const u8,
                plist.len() * 4,
            )
        };
        f_post.write_all(post_bytes)?;
        curr_post_idx += count as u64;
    }

    f_lex.flush()?;
    f_post.flush()?;

    // Remove partial chunk files
    for pf in partial_files {
        let _ = std::fs::remove_file(pf);
    }

    let dt_merge = t_merge.elapsed();
    let total_elapsed = t0.elapsed();

    println!("======================================================================");
    println!("🎉 Lexical Inverted Index completed in {:.2?} (Merge: {:.2?})!", total_elapsed, dt_merge);
    println!("  📁 Lexicon:  {:?} ({:.2} MB)", lexicon_path, std::fs::metadata(&lexicon_path)?.len() as f64 / (1024.0 * 1024.0));
    println!("  📁 Postings: {:?} ({:.2} MB)", postings_path, std::fs::metadata(&postings_path)?.len() as f64 / (1024.0 * 1024.0));
    println!("======================================================================");

    Ok(())
}
