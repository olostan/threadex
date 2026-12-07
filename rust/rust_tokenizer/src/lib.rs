use std::ffi::CStr;
use std::os::raw::c_char;
use std::slice;
use std::sync::Arc;
use rayon::prelude::*;
use tokenizers::{
    PaddingDirection, PaddingParams, PaddingStrategy, Tokenizer, TruncationDirection,
    TruncationParams, TruncationStrategy,
};

pub struct FastTokenizer {
    tokenizer: Tokenizer,
    max_length: usize,
}

#[repr(C)]
pub struct TokenizerHandle {
    inner: Arc<FastTokenizer>,
}

/// Create a new Tokenizer instance from the specified tokenizer.json path.
/// Returns a pointer to TokenizerHandle, or NULL on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn init_tokenizer(
    json_path: *const c_char,
    max_length: usize,
    pad_id: u32,
) -> *mut TokenizerHandle {
    if json_path.is_null() {
        return std::ptr::null_mut();
    }

    let c_str = match unsafe { CStr::from_ptr(json_path) }.to_str() {
        Ok(s) => s,
        Err(_) => return std::ptr::null_mut(),
    };

    let mut tokenizer = match Tokenizer::from_file(c_str) {
        Ok(t) => t,
        Err(_) => return std::ptr::null_mut(),
    };

    // Configure truncation to max_length
    let trunc = TruncationParams {
        max_length,
        strategy: TruncationStrategy::LongestFirst,
        stride: 0,
        direction: TruncationDirection::Right,
    };
    if tokenizer.with_truncation(Some(trunc)).is_err() {
        return std::ptr::null_mut();
    }

    // Configure fixed right-padding to max_length
    let pad = PaddingParams {
        strategy: PaddingStrategy::Fixed(max_length),
        direction: PaddingDirection::Right,
        pad_to_multiple_of: None,
        pad_id,
        pad_type_id: 0,
        pad_token: "<pad>".to_string(),
    };
    tokenizer.with_padding(Some(pad));

    let fast = FastTokenizer {
        tokenizer,
        max_length,
    };

    let handle = Box::new(TokenizerHandle {
        inner: Arc::new(fast),
    });

    Box::into_raw(handle)
}

/// Free the Tokenizer instance.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn free_tokenizer(handle: *mut TokenizerHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

/// Decompresses (if needed), splits null-terminated strings, tokenizes in parallel,
/// and writes int64 input_ids and attention_mask directly into pre-allocated memory buffers.
///
/// Returns 0 on success, negative integer on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tokenize_chunk_to_tensors(
    handle: *mut TokenizerHandle,
    data_ptr: *const u8,
    data_len: usize,
    is_compressed: bool,
    out_input_ids: *mut i64,
    out_attention_mask: *mut i64,
    max_seq_len: usize,
    max_batch_size: usize,
    out_num_messages: *mut usize,
    out_chunk_id: *mut u32,
    out_start_row: *mut u32,
) -> i32 {
    if handle.is_null() || data_ptr.is_null() || out_input_ids.is_null() || out_attention_mask.is_null() {
        return -1;
    }

    let fast = unsafe { &(*handle).inner };
    let input_slice = unsafe { slice::from_raw_parts(data_ptr, data_len) };

    // Auto-detect and decompress if compressed
    let decompressed: Vec<u8>;
    let raw_bytes: &[u8] = if input_slice.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
        // Zstandard frame
        match zstd::stream::decode_all(input_slice) {
            Ok(d) => {
                decompressed = d;
                &decompressed
            }
            Err(_) => return -2,
        }
    } else if input_slice.starts_with(&[0x1f, 0x8b]) {
        // Gzip frame
        use flate2::read::GzDecoder;
        use std::io::Read;
        let mut gz = GzDecoder::new(input_slice);
        let mut buf = Vec::new();
        match gz.read_to_end(&mut buf) {
            Ok(_) => {
                decompressed = buf;
                &decompressed
            }
            Err(_) => return -2,
        }
    } else if is_compressed {
        // Fallback explicit zstd decompression attempt
        match zstd::stream::decode_all(input_slice) {
            Ok(d) => {
                decompressed = d;
                &decompressed
            }
            Err(_) => input_slice,
        }
    } else {
        input_slice
    };

    if raw_bytes.len() < 8 {
        return -3;
    }

    // Unpack 8-byte header: chunk_id (u32), start_row (u32)
    let chunk_id = u32::from_le_bytes([raw_bytes[0], raw_bytes[1], raw_bytes[2], raw_bytes[3]]);
    let start_row = u32::from_le_bytes([raw_bytes[4], raw_bytes[5], raw_bytes[6], raw_bytes[7]]);

    if !out_chunk_id.is_null() {
        unsafe { *out_chunk_id = chunk_id };
    }
    if !out_start_row.is_null() {
        unsafe { *out_start_row = start_row };
    }

    let body = &raw_bytes[8..];

    // Zero-allocation string splitting
    let mut texts: Vec<&str> = body
        .split(|&b| b == 0)
        .map(|s| std::str::from_utf8(s).unwrap_or(""))
        .collect();

    // If the chunk ended with a trailing null, remove empty entry if exceeding batch size
    if texts.len() > max_batch_size && texts.last().map_or(false, |s| s.is_empty()) {
        texts.pop();
    }

    let num_messages = texts.len().min(max_batch_size);
    texts.truncate(num_messages);

    if !out_num_messages.is_null() {
        unsafe { *out_num_messages = num_messages };
    }

    if num_messages == 0 {
        return 0;
    }

    // Tokenize batch (internally uses Rayon parallelization)
    let encodings = match fast.tokenizer.encode_batch(texts, true) {
        Ok(enc) => enc,
        Err(_) => return -4,
    };

    // Parallel copy into PyTorch pre-allocated flat buffers
    let ids_slice = unsafe { slice::from_raw_parts_mut(out_input_ids, num_messages * max_seq_len) };
    let mask_slice = unsafe { slice::from_raw_parts_mut(out_attention_mask, num_messages * max_seq_len) };

    ids_slice
        .par_chunks_mut(max_seq_len)
        .zip(mask_slice.par_chunks_mut(max_seq_len))
        .zip(encodings.into_par_iter())
        .for_each(|((dest_ids, dest_mask), enc)| {
            let src_ids = enc.get_ids();
            let src_mask = enc.get_attention_mask();
            let len = src_ids.len().min(max_seq_len);

            for i in 0..len {
                dest_ids[i] = src_ids[i] as i64;
                dest_mask[i] = src_mask[i] as i64;
            }
            // Pad remaining if any
            for i in len..max_seq_len {
                dest_ids[i] = 1; // pad_id
                dest_mask[i] = 0;
            }
        });

    0 // Success
}
