use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashSet;
use std::ffi::{c_char, CStr, CString};
use std::path::Path;
use std::slice;
use std::sync::OnceLock;

use tokenizers::Tokenizer;

mod tekken;
use tekken::TekkenTokenizer;

thread_local! {
    static LAST: RefCell<CString> = RefCell::new(CString::default());
}

fn set_err(e: impl std::fmt::Display) -> i32 {
    LAST.with(|last| *last.borrow_mut() = CString::new(e.to_string()).unwrap_or_default());
    -1
}

enum InnerTok {
    Hf {
        tok: Tokenizer,
        splits: HashSet<u32>,
        longest: u32,
        plain: OnceLock<Tokenizer>,
        pieces: bool,
    },
    Tekken(TekkenTokenizer),
}

#[allow(non_camel_case_types)]
pub struct b70_tok(InnerTok);

// A long text is encoded in pieces of about PIECE bytes on the pool's threads (tokenizers' encode_batch), cut before
// an ASCII letter that follows a '\n' that follows a non-space, or before a ' ' between a non-space and an ASCII
// letter. With the engine's tokenizers' split rules (GPT-style: a letter run takes one optional prefix that is never
// '\r' or '\n'; a run of letters, digits or other signs ends at a space; a newline run ends at a letter) no pre-token
// reaches across such a cut and none looks past it; NFC composes nothing across it; BPE works inside one pre-token.
// So the pieces' ids, end to end, are the whole text's - where no added token reaches across a cut either
// (pieces_hold).
const PIECE: usize = 4 << 10;

fn cut_at(text: &str, i: usize) -> bool {
    let b = text.as_bytes();
    let after_non_space = |j: usize| text[..j].chars().next_back().is_some_and(|c| !c.is_whitespace());
    (i >= 2 && b[i].is_ascii_alphabetic() && b[i - 1] == b'\n' && after_non_space(i - 1))
        || (i + 1 < b.len() && b[i] == b' ' && b[i + 1].is_ascii_alphabetic() && after_non_space(i))
}

// The cuts: the first one at or after every PIECE bytes from the last, none with less than PIECE / 2 bytes after it.
fn cut_points(text: &str) -> Vec<usize> {
    let mut cuts = Vec::new();
    let mut at = PIECE;
    while at + PIECE / 2 < text.len() {
        match (at..text.len() - PIECE / 2).find(|&i| cut_at(text, i)) {
            Some(i) => {
                cuts.push(i);
                at = i + PIECE;
            }
            None => break,
        }
    }
    cuts
}

// tokenizer.encode(text, false)'s ids and byte offsets; with `pieces`, a long text in pieces at cut_points.
fn encode_ids(tokenizer: &Tokenizer, pieces: bool, text: &str) -> tokenizers::Result<(Vec<u32>, Vec<(usize, usize)>)> {
    let cuts = if pieces { cut_points(text) } else { Vec::new() };
    let starts: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).collect();
    let ends = cuts.iter().copied().chain(std::iter::once(text.len()));
    let parts: Vec<&str> = starts.iter().zip(ends).map(|(&a, b)| &text[a..b]).collect();
    let encodings = if parts.len() == 1 {
        vec![tokenizer.encode(text, false)?]
    } else {
        tokenizer.encode_batch(parts, false)?
    };
    let (mut ids, mut offsets) = (Vec::new(), Vec::new());
    for (e, &s) in encodings.iter().zip(&starts) {
        ids.extend_from_slice(e.get_ids());
        offsets.extend(e.get_offsets().iter().map(|&(a, b)| (a + s, b + s)));
    }
    Ok((ids, offsets))
}

// Whether the cuts keep the whole text's ids: no added token reaches across one (none holds a '\n' or a ' ', starts
// with an ASCII letter or strips the spaces beside it), and a probe text's pieces at each of its cuts encode as the
// whole does (a pre-tokenizer that gives a text's first piece a prefix space fails it).
fn pieces_hold(tokenizer: &Tokenizer) -> bool {
    let added = tokenizer.get_added_tokens_decoder();
    if added.values().any(|t| {
        t.content.contains(['\n', ' '])
            || t.content.starts_with(|c: char| c.is_ascii_alphabetic())
            || t.lstrip
            || t.rstrip
            || t.single_word
    }) {
        return false;
    }
    let probe = "Ab, 'cd' don't.\nEf  gh\n\nIj\t\nKl 12345.\n\n Mn\nOp\u{3000}\nQr \u{e9}\nS\u{301}t:\nUv wX. y's Z 9 \
                 a\u{301}b x\u{3000}y fooBar BAZ qux\n\tquux";
    let ids = |s: &str| tokenizer.encode(s, false).map(|e| e.get_ids().to_vec()).ok();
    (0..probe.len()).filter(|&i| cut_at(probe, i)).all(|i| match (ids(probe), ids(&probe[..i]), ids(&probe[i..])) {
        (Some(w), Some(h), Some(t)) => w == [h, t].concat(),
        _ => false,
    })
}

#[no_mangle]
pub extern "C" fn b70_tok_new(path: *const c_char, out: *mut *mut b70_tok) -> i32 {
    if path.is_null() || out.is_null() {
        return set_err("null argument");
    }
    let path = unsafe { CStr::from_ptr(path) }.to_string_lossy().into_owned();
    if path.ends_with("tekken.json") {
        return match TekkenTokenizer::from_file(Path::new(&path)) {
            Ok(tk) => {
                unsafe { *out = Box::into_raw(Box::new(b70_tok(InnerTok::Tekken(tk)))); }
                0
            }
            Err(error) => set_err(error),
        };
    }
    match Tokenizer::from_file(&path) {
        Ok(mut tokenizer) => {
            // The engine tokenises whole prompts: a file's `truncation` / `padding` blocks
            // never apply: a quantised repo can ship truncation at 2048 ids (a calibration
            // setting), which would cut every longer prompt's tail (no_truncation_test).
            if let Err(error) = tokenizer.with_truncation(None) {
                return set_err(format!("{path}: {error}"));
            }
            tokenizer.with_padding(None);
            let added = tokenizer.get_added_tokens_decoder();
            let mut splits: HashSet<u32> = added
                .iter()
                .filter(|(_, t)| !t.normalized && !t.lstrip && !t.rstrip && !t.single_word)
                .map(|(id, _)| *id)
                .collect();
            if let Some(token) = splits.iter().next().and_then(|id| added.get(id)) {
                let head = format!("a{}", token.content);
                if ["b c", " b", "\n b", "B"].iter().any(|tail| {
                    let whole = tokenizer.encode(format!("{head}{tail}"), false);
                    let (h, t) = (tokenizer.encode(head.as_str(), false), tokenizer.encode(*tail, false));
                    match (whole, h, t) {
                        (Ok(w), Ok(h), Ok(t)) => w.get_ids() != [h.get_ids(), t.get_ids()].concat().as_slice(),
                        _ => true,
                    }
                }) {
                    splits.clear();
                }
            }
            let longest = added.values().map(|t| t.content.len() as u32).max().unwrap_or(0);
            let pieces = pieces_hold(&tokenizer);
            unsafe {
                *out = Box::into_raw(Box::new(b70_tok(InnerTok::Hf {
                    tok: tokenizer,
                    splits,
                    longest,
                    plain: OnceLock::new(),
                    pieces,
                })));
            }
            0
        }
        Err(error) => set_err(format!("{path}: {error}")),
    }
}

#[no_mangle]
pub extern "C" fn b70_tok_free(tokenizer: *mut b70_tok) {
    if !tokenizer.is_null() {
        unsafe {
            drop(Box::from_raw(tokenizer));
        }
    }
}

#[no_mangle]
pub extern "C" fn b70_tok_vocab_size(tokenizer: *const b70_tok) -> u32 {
    match &unsafe { &*tokenizer }.0 {
        InnerTok::Hf { tok, .. } => tok.get_vocab_size(true) as u32,
        InnerTok::Tekken(tk) => tk.vocab_size(),
    }
}

#[no_mangle]
pub extern "C" fn b70_tok_encode(
    tokenizer: *const b70_tok,
    text: *const c_char,
    len: usize,
    add_special: i32,
    replace_invalid_utf8: i32,
    out_ids: *mut *mut u32,
    out_n: *mut usize,
) -> i32 {
    let bytes = unsafe { slice::from_raw_parts(text as *const u8, len) };
    let text = if replace_invalid_utf8 != 0 {
        String::from_utf8_lossy(bytes)
    } else {
        match std::str::from_utf8(bytes) {
            Ok(text) => Cow::Borrowed(text),
            Err(error) => return set_err(error),
        }
    };
    let encoded: Result<Vec<u32>, String> = match &unsafe { &*tokenizer }.0 {
        InnerTok::Hf { tok, pieces, .. } => {
            if add_special != 0 {
                tok.encode(text.as_ref(), true).map(|e| e.get_ids().to_vec()).map_err(|e| e.to_string())
            } else {
                encode_ids(tok, *pieces, text.as_ref()).map(|(ids, _)| ids).map_err(|e| e.to_string())
            }
        }
        InnerTok::Tekken(tk) => Ok(tk.encode_with_specials(text.as_ref()).0),
    };
    match encoded {
        Ok(mut ids) => {
            ids.shrink_to_fit();
            unsafe {
                *out_n = ids.len();
                *out_ids = ids.as_mut_ptr();
            }
            std::mem::forget(ids);
            0
        }
        Err(error) => set_err(error),
    }
}

#[no_mangle]
pub extern "C" fn b70_tok_encode_plain(
    tokenizer: *const b70_tok,
    text: *const c_char,
    len: usize,
    out_ids: *mut *mut u32,
    out_n: *mut usize,
) -> i32 {
    let bytes = unsafe { slice::from_raw_parts(text as *const u8, len) };
    let text = match std::str::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => return set_err(error),
    };
    let encoded: Result<Vec<u32>, String> = match &unsafe { &*tokenizer }.0 {
        InnerTok::Hf { tok, plain, pieces, .. } => {
            let p = plain.get_or_init(|| {
                let mut p = Tokenizer::new(tok.get_model().clone());
                let _ = p.with_normalizer(tok.get_normalizer().cloned());
                let _ = p.with_pre_tokenizer(tok.get_pre_tokenizer().cloned());
                p
            });
            encode_ids(p, *pieces, text).map(|(ids, _)| ids).map_err(|e| e.to_string())
        }
        InnerTok::Tekken(tk) => Ok(tk.encode_plain(text)),
    };
    match encoded {
        Ok(mut ids) => {
            ids.shrink_to_fit();
            unsafe {
                *out_n = ids.len();
                *out_ids = ids.as_mut_ptr();
            }
            std::mem::forget(ids);
            0
        }
        Err(error) => set_err(error),
    }
}

#[no_mangle]
pub extern "C" fn b70_tok_encode_ends(
    tokenizer: *const b70_tok,
    text: *const c_char,
    len: usize,
    out_ids: *mut *mut u32,
    out_ends: *mut *mut u32,
    out_n: *mut usize,
) -> i32 {
    let bytes = unsafe { slice::from_raw_parts(text as *const u8, len) };
    let text = match std::str::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => return set_err(error),
    };
    if len > u32::MAX as usize {
        return set_err("text over 4 GiB");
    }
    match &unsafe { &*tokenizer }.0 {
        InnerTok::Hf { tok, splits, pieces, .. } => match encode_ids(tok, *pieces, text) {
            Ok((mut ids, offsets)) => {
                let mut ends: Vec<u32> = ids
                    .iter()
                    .zip(&offsets)
                    .map(|(id, &(_, end))| if splits.contains(id) { end as u32 } else { 0 })
                    .collect();
                ids.shrink_to_fit();
                ends.shrink_to_fit();
                unsafe {
                    *out_n = ids.len();
                    *out_ids = ids.as_mut_ptr();
                    *out_ends = ends.as_mut_ptr();
                }
                std::mem::forget(ids);
                std::mem::forget(ends);
                0
            }
            Err(error) => set_err(error),
        },
        InnerTok::Tekken(tk) => {
            let (mut ids, mut ends) = tk.encode_with_specials(text);
            ids.shrink_to_fit();
            ends.shrink_to_fit();
            unsafe {
                *out_n = ids.len();
                *out_ids = ids.as_mut_ptr();
                *out_ends = ends.as_mut_ptr();
            }
            std::mem::forget(ids);
            std::mem::forget(ends);
            0
        }
    }
}

#[no_mangle]
pub extern "C" fn b70_tok_encode_offsets(
    tokenizer: *const b70_tok,
    text: *const c_char,
    len: usize,
    out_ids: *mut *mut u32,
    out_offsets: *mut *mut u32,
    out_n: *mut usize,
) -> i32 {
    let bytes = unsafe { slice::from_raw_parts(text as *const u8, len) };
    let text = match std::str::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => return set_err(error),
    };
    if len > u32::MAX as usize {
        return set_err("text over 4 GiB");
    }
    match &unsafe { &*tokenizer }.0 {
        InnerTok::Hf { tok, pieces, .. } => {
            let cuts = if *pieces { cut_points(text) } else { Vec::new() };
            let starts: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).collect();
            let ends = cuts.iter().copied().chain(std::iter::once(text.len()));
            let parts: Vec<&str> = starts.iter().zip(ends).map(|(&a, b)| &text[a..b]).collect();
            let encodings = if parts.len() == 1 {
                tok.encode_char_offsets(text, false).map(|e| vec![e])
            } else {
                tok.encode_batch_char_offsets(parts, false)
            };
            match encodings {
                Ok(encodings) => {
                    let (mut ids, mut offsets) = (Vec::new(), Vec::new());
                    for (e, &s) in encodings.iter().zip(&starts) {
                        let shift = text[..s].chars().count();
                        ids.extend_from_slice(e.get_ids());
                        for &(a, b) in e.get_offsets() {
                            offsets.push((a + shift) as u32);
                            offsets.push((b + shift) as u32);
                        }
                    }
                    ids.shrink_to_fit();
                    offsets.shrink_to_fit();
                    unsafe {
                        *out_n = ids.len();
                        *out_ids = ids.as_mut_ptr();
                        *out_offsets = offsets.as_mut_ptr();
                    }
                    std::mem::forget(ids);
                    std::mem::forget(offsets);
                    0
                }
                Err(error) => set_err(error),
            }
        }
        InnerTok::Tekken(tk) => {
            let mut ids = tk.encode_with_specials(text).0;
            let mut offsets = vec![0u32; ids.len() * 2];
            ids.shrink_to_fit();
            offsets.shrink_to_fit();
            unsafe {
                *out_n = ids.len();
                *out_ids = ids.as_mut_ptr();
                *out_offsets = offsets.as_mut_ptr();
            }
            std::mem::forget(ids);
            std::mem::forget(offsets);
            0
        }
    }
}

#[no_mangle]
pub extern "C" fn b70_tok_serial(tokenizer: *mut b70_tok) {
    if let InnerTok::Hf { pieces, .. } = &mut unsafe { &mut *tokenizer }.0 {
        *pieces = false;
    }
}

#[no_mangle]
pub extern "C" fn b70_tok_byte_level(tokenizer: *const b70_tok) -> i32 {
    match &unsafe { &*tokenizer }.0 {
        InnerTok::Hf { tok, .. } => {
            matches!(tok.get_decoder(), Some(tokenizers::DecoderWrapper::ByteLevel(_))) as i32
        }
        InnerTok::Tekken(_) => 1,
    }
}

#[no_mangle]
pub extern "C" fn b70_tok_longest_added(tokenizer: *const b70_tok) -> u32 {
    match &unsafe { &*tokenizer }.0 {
        InnerTok::Hf { longest, .. } => *longest,
        InnerTok::Tekken(tk) => tk.longest_added(),
    }
}

#[no_mangle]
pub extern "C" fn b70_tok_decode(
    tokenizer: *const b70_tok,
    ids: *const u32,
    n: usize,
    skip_special: i32,
    out: *mut *mut c_char,
    out_len: *mut usize,
) -> i32 {
    let ids = unsafe { slice::from_raw_parts(ids, n) };
    let res: Result<String, String> = match &unsafe { &*tokenizer }.0 {
        InnerTok::Hf { tok, .. } => tok.decode(ids, skip_special != 0).map_err(|e| e.to_string()),
        InnerTok::Tekken(tk) => Ok(tk.decode(ids, skip_special != 0)),
    };
    match res {
        Ok(text) => {
            let mut bytes = text.into_bytes();
            bytes.shrink_to_fit();
            unsafe {
                *out_len = bytes.len();
                *out = bytes.as_mut_ptr() as *mut c_char;
            }
            std::mem::forget(bytes);
            0
        }
        Err(error) => set_err(error),
    }
}

#[no_mangle]
pub extern "C" fn b70_tok_id_to_token(
    tokenizer: *const b70_tok,
    id: u32,
    out: *mut *mut c_char,
    out_len: *mut usize,
) -> i32 {
    let tok_opt = match &unsafe { &*tokenizer }.0 {
        InnerTok::Hf { tok, .. } => tok.id_to_token(id),
        InnerTok::Tekken(tk) => tk.id_to_token(id),
    };
    match tok_opt {
        Some(token) => {
            let mut bytes = token.into_bytes();
            bytes.shrink_to_fit();
            unsafe {
                *out_len = bytes.len();
                *out = bytes.as_mut_ptr() as *mut c_char;
            }
            std::mem::forget(bytes);
            0
        }
        None => set_err(format!("id {id} has no token")),
    }
}

#[no_mangle]
pub extern "C" fn b70_tok_token_to_id(
    tokenizer: *const b70_tok,
    token: *const c_char,
    len: usize,
) -> i64 {
    let bytes = unsafe { slice::from_raw_parts(token as *const u8, len) };
    match std::str::from_utf8(bytes).ok().and_then(|token| match &unsafe { &*tokenizer }.0 {
        InnerTok::Hf { tok, .. } => tok.token_to_id(token),
        InnerTok::Tekken(tk) => tk.token_to_id(token),
    }) {
        Some(id) => id as i64,
        None => -1,
    }
}

#[no_mangle]
pub extern "C" fn b70_tok_free_buf(p: *mut std::ffi::c_void, len: usize, is_ids: i32) {
    if p.is_null() {
        return;
    }
    unsafe {
        if is_ids != 0 {
            drop(Vec::from_raw_parts(p as *mut u32, len, len));
        } else {
            drop(Vec::from_raw_parts(p as *mut u8, len, len));
        }
    }
}

#[no_mangle]
pub extern "C" fn b70_tok_last_error() -> *const c_char {
    LAST.with(|last| last.borrow().as_ptr())
}
