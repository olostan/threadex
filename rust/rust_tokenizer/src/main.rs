use std::time::Instant;
use tokenizers::{PaddingDirection, PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

type Error = Box<dyn std::error::Error + Send + Sync>;

fn main() -> Result<(), Error> {
    let tok_path = "./tokenizer.json";
    println!("Loading tokenizer from {}", tok_path);
    let mut tokenizer = Tokenizer::from_file(tok_path)?;

    // Set truncation to 96 tokens
    let trunc = TruncationParams {
        max_length: 96,
        ..Default::default()
    };
    tokenizer.with_truncation(Some(trunc))?;

    let pad = PaddingParams {
        strategy: PaddingStrategy::Fixed(96),
        direction: PaddingDirection::Right,
        pad_to_multiple_of: None,
        pad_id: 1,
        pad_type_id: 0,
        pad_token: "<pad>".to_string(),
    };
    tokenizer.with_padding(Some(pad));

    let sample_texts: Vec<String> = (0..10_000)
        .map(|i| format!("passage: Test message from telegram channel number {} discussing technology and programming in rust and python", i))
        .collect();

    println!("Starting Rust Tokenizer Benchmark with Fixed Padding (10,000 messages)...");
    let t0 = Instant::now();
    let encodings = tokenizer.encode_batch(sample_texts, true)?;
    let elapsed = t0.elapsed();

    let speed = 10_000.0 / elapsed.as_secs_f64();
    println!("✅ 10,000 messages tokenized & padded in {:.2?} -> {:.0} msg/s!", elapsed, speed);
    println!("Sample token ids len for text 0: {}", encodings[0].get_ids().len());
    println!("Sample token ids: {:?}", &encodings[0].get_ids()[..10]);
    println!("Sample mask: {:?}", &encodings[0].get_attention_mask()[..10]);

    Ok(())
}
