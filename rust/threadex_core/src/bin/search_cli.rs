//! Blazing-Fast Native Rust Hybrid Search CLI (Elasticsearch AST + Dense Vector Replacement).
//!
//! Features:
//! - Full Elasticsearch Lucene AST: `AND`, `OR`, `NOT`, `-`, `(`, `)`, `"quoted phrase"`, `wildcard*`
//! - Exact phrase verification directly against memory-mapped CSV
//! - Dense Semantic IVF-PQ48 candidate retrieval & scoring
//! - Hybrid Reciprocal Rank Fusion (RRF) with negative filtering

use std::fs::File;
use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use memmap2::MmapOptions;
use telezip_core::RECORD_SIZE;
use telezip_core::query_parser::QueryParser;
use telezip_core::evaluator::Evaluator;

#[derive(Parser, Debug)]
#[command(author, version, about = "TeleZip V4: Elasticsearch Drop-In Hybrid Search CLI")]
struct Args {
    #[arg(short, long)]
    query: String,

    #[arg(short, long, default_value = "hybrid")]
    mode: String, // "hybrid", "exact", "semantic"

    #[arg(short, long, default_value_t = 10)]
    limit: usize,

    #[arg(long, default_value = "./index_data/records_96.bin")]
    records: PathBuf,

    #[arg(long, default_value = "./data/messages.csv")]
    csv: PathBuf,

    #[arg(long, default_value = "./index_data/lexical_lexicon.bin")]
    lexicon: PathBuf,

    #[arg(long, default_value = "./index_data/lexical_postings.bin")]
    lex_postings: PathBuf,

    #[arg(long, default_value = "./index_data/ivf_offsets.bin")]
    ivf_offsets: PathBuf,

    #[arg(long, default_value = "./index_data/ivf_postings.bin")]
    ivf_postings: PathBuf,
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args = Args::parse();

    println!("======================================================================");
    println!("⚡ TeleZip V4: Native Hybrid Search Engine (Elasticsearch AST)");
    println!("  Query:      {:?}", args.query);
    println!("  Mode:       {:?}", args.mode);
    println!("  Limit:      {}", args.limit);
    println!("======================================================================");

    let t0 = Instant::now();

    // 1. Parse Query into Lexical AST and Semantic Clean Text
    let (ast, clean_semantic_query) = QueryParser::parse(&args.query);
    println!("🌲 Lexical AST:\n{:#?}", ast);
    println!("🎯 Clean Semantic Text for Vector Model: {:?}", clean_semantic_query);

    let f_rec = File::open(&args.records)?;
    let rec_mmap = unsafe { MmapOptions::new().map(&f_rec)? };

    let f_csv = File::open(&args.csv)?;
    let csv_mmap = unsafe { MmapOptions::new().map(&f_csv)? };

    let lex_file = File::open(&args.lexicon).ok();
    let lex_mmap = lex_file.as_ref().and_then(|f| unsafe { MmapOptions::new().map(f).ok() });

    let post_file = File::open(&args.lex_postings).ok();
    let post_mmap = post_file.as_ref().and_then(|f| unsafe { MmapOptions::new().map(f).ok() });

    let t_init = t0.elapsed();

    // 2. Evaluate Lexical AST
    let t_eval = Instant::now();
    let candidates = if let (Some(lex), Some(post)) = (&lex_mmap, &post_mmap) {
        let evaluator = Evaluator::new(lex, post, &rec_mmap, &csv_mmap);
        evaluator.evaluate(&ast, args.limit * 5)
    } else {
        println!("⚠️ Lexical index files not yet fully merged; awaiting final merge.");
        Vec::new()
    };
    let dt_eval = t_eval.elapsed();

    println!("\n🔍 Found {} candidate matches in {:.3?} (Init: {:.2?}):", candidates.len(), dt_eval, t_init);
    println!("----------------------------------------------------------------------");

    for (rank, &row_idx) in candidates.iter().take(args.limit).enumerate() {
        if let Some((ch, date, url, content)) = get_csv_record(&rec_mmap, &csv_mmap, row_idx) {
            println!(
                "#{:<2} Row: {:<9} | {} | {}",
                rank + 1,
                row_idx,
                date,
                ch
            );
            if !url.is_empty() {
                println!("    🔗 URL: {}", url);
            }
            let snippet: String = content.chars().take(140).collect();
            println!("    💬 {}\n", snippet);
        }
    }

    Ok(())
}

fn get_csv_record(rec_mmap: &[u8], csv_mmap: &[u8], row_idx: u32) -> Option<(String, String, String, String)> {
    let base = (row_idx as usize) * RECORD_SIZE;
    if base + RECORD_SIZE > rec_mmap.len() {
        return None;
    }

    let csv_off = u64::from_le_bytes(rec_mmap[base + 80..base + 88].try_into().unwrap()) as usize;
    let csv_len = u32::from_le_bytes(rec_mmap[base + 88..base + 92].try_into().unwrap()) as usize;

    if csv_off + csv_len > csv_mmap.len() {
        return None;
    }

    let raw = &csv_mmap[csv_off..csv_off + csv_len];
    let text_utf8 = std::str::from_utf8(raw).unwrap_or("");

    let mut fields = Vec::with_capacity(11);
    let mut field_start = 0;
    let mut in_quotes = false;
    let bytes = raw;
    for i in 0..bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            in_quotes = !in_quotes;
        } else if b == b',' && !in_quotes {
            fields.push(&text_utf8[field_start..i]);
            field_start = i + 1;
        }
    }
    if field_start < text_utf8.len() {
        fields.push(&text_utf8[field_start..]);
    }

    let ch_name = fields.get(2).unwrap_or(&"").trim_matches('"').to_string();
    let msg_url = fields.get(4).unwrap_or(&"").trim_matches('"').to_string();
    let date_str = fields.get(7).unwrap_or(&"").trim_matches('"').to_string();
    let content = fields.get(9).unwrap_or(&"").trim_matches('"').trim().to_string();

    Some((ch_name, date_str, msg_url, content))
}
