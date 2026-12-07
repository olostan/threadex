//! Blazing-Fast Parallel IVF Centroid Posting Lists Builder in Rust.
//!
//! Groups all records in `records_96.bin` into Voronoi centroid posting lists (0..4095)
//! in under 20 seconds using Rayon and atomic cursors.

use std::fs::{File, OpenOptions};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use clap::Parser;
use memmap2::{MmapOptions, MmapMut};
use rayon::prelude::*;
use telezip_core::{RECORD_SIZE, NUM_CENTROIDS, IvfOffsetEntry};

#[derive(Parser, Debug)]
#[command(author, version, about = "TeleZip V4: Blazing-Fast Parallel IVF Builder")]
struct Args {
    #[arg(short, long, default_value = "./index_data/records_96.bin")]
    records: PathBuf,

    #[arg(short, long, default_value = "./index_data")]
    output_dir: PathBuf,

    #[arg(short, long)]
    max_records: Option<usize>,

    #[arg(long, default_value_t = 1_000_000)]
    chunk_size: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args = Args::parse();

    println!("======================================================================");
    println!("⚡ TeleZip V4: Native Rust Parallel IVF Index Builder");
    println!("  Records file: {:?}", args.records);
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

    std::fs::create_dir_all(&args.output_dir)?;
    let offsets_path = args.output_dir.join("ivf_offsets.bin");
    let postings_path = args.output_dir.join("ivf_postings.bin");

    // Pass 1: Parallel Centroid Histogram using Rayon
    println!("\n[Pass 1/2] Computing centroid histograms across CPU threads...");
    let t_pass1 = Instant::now();

    let chunks: Vec<(usize, usize)> = (0..total_records)
        .step_by(args.chunk_size)
        .map(|start| (start, (start + args.chunk_size).min(total_records)))
        .collect();

    let global_counts: Vec<u64> = chunks
        .par_iter()
        .map(|&(start, end)| {
            let mut local_counts = vec![0u64; NUM_CENTROIDS];
            for row_idx in start..end {
                let off = row_idx * RECORD_SIZE + 28;
                let c_id = i32::from_le_bytes(rec_mmap[off..off + 4].try_into().unwrap());
                let c_idx = (c_id.clamp(0, (NUM_CENTROIDS - 1) as i32)) as usize;
                local_counts[c_idx] += 1;
            }
            local_counts
        })
        .reduce(
            || vec![0u64; NUM_CENTROIDS],
            |mut a, b| {
                for i in 0..NUM_CENTROIDS {
                    a[i] += b[i];
                }
                a
            },
        );

    let dt_pass1 = t_pass1.elapsed();
    println!(
        "✓ Pass 1 completed in {:.2?} ({:.0} records/s).",
        dt_pass1,
        total_records as f64 / dt_pass1.as_secs_f64()
    );

    // Compute prefix sum offsets
    let mut offsets = vec![0u64; NUM_CENTROIDS];
    let mut running_sum = 0u64;
    for i in 0..NUM_CENTROIDS {
        offsets[i] = running_sum;
        running_sum += global_counts[i];
    }

    // Write ivf_offsets.bin
    println!("\nWriting offsets table to {:?} (64 KB)...", offsets_path);
    let mut offset_entries = Vec::with_capacity(NUM_CENTROIDS);
    for i in 0..NUM_CENTROIDS {
        offset_entries.push(IvfOffsetEntry {
            offset: offsets[i],
            count: global_counts[i],
        });
    }

    let offset_bytes = unsafe {
        std::slice::from_raw_parts(
            offset_entries.as_ptr() as *const u8,
            offset_entries.len() * std::mem::size_of::<IvfOffsetEntry>(),
        )
    };
    std::fs::write(&offsets_path, offset_bytes)?;

    // Pass 2: Populate ivf_postings.bin in parallel using atomic cursors
    println!(
        "\n[Pass 2/2] Populating {:?} ({:.2} GB) via parallel Rayon workers...",
        postings_path,
        (total_records * 4) as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    let t_pass2 = Instant::now();

    let f_post = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&postings_path)?;
    f_post.set_len((total_records * 4) as u64)?;

    let mut post_mmap = unsafe { MmapMut::map_mut(&f_post)? };
    let postings_slice: &mut [u32] = unsafe {
        std::slice::from_raw_parts_mut(
            post_mmap.as_mut_ptr() as *mut u32,
            total_records,
        )
    };

    // Shared atomic cursors initialized to the prefix sums
    let atomic_cursors: Vec<AtomicU64> = offsets
        .iter()
        .map(|&off| AtomicU64::new(off))
        .collect();

    // Raw pointer to postings_slice for safe parallel disjoint writes
    let postings_ptr = postings_slice.as_mut_ptr() as usize;

    chunks.par_iter().for_each(|&(start, end)| {
        let ptr = postings_ptr as *mut u32;
        for row_idx in start..end {
            let off = row_idx * RECORD_SIZE + 28;
            let c_id = i32::from_le_bytes(rec_mmap[off..off + 4].try_into().unwrap());
            let c_idx = (c_id.clamp(0, (NUM_CENTROIDS - 1) as i32)) as usize;

            let write_pos = atomic_cursors[c_idx].fetch_add(1, Ordering::Relaxed) as usize;
            unsafe {
                *ptr.add(write_pos) = row_idx as u32;
            }
        }
    });

    post_mmap.flush()?;
    drop(post_mmap);
    drop(f_post);

    let dt_pass2 = t_pass2.elapsed();
    let total_elapsed = t0.elapsed();

    println!("======================================================================");
    println!("🎉 IVF Index built in {:.2?} (Pass 2: {:.2?})!", total_elapsed, dt_pass2);
    println!("  📁 Offsets:  {:?}", offsets_path);
    println!("  📁 Postings: {:?}", postings_path);
    println!("======================================================================");

    Ok(())
}
