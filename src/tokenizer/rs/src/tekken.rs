use std::collections::HashMap;
use std::fs;
use std::path::Path;

use onig::Regex;
use serde::Deserialize;

#[derive(Deserialize)]
struct TekkenFile {
    config: TekkenConfig,
    vocab: Vec<TekkenToken>,
    special_tokens: Vec<TekkenSpecial>,
}

#[derive(Deserialize)]
struct TekkenConfig {
    pattern: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
}

#[derive(Deserialize)]
struct TekkenToken {
    rank: usize,
    token_bytes: String,
}

#[derive(Deserialize)]
struct TekkenSpecial {
    rank: usize,
    token_str: String,
    #[serde(default)]
    is_control: bool,
}

/// Native Mistral Tekken v15 byte-BPE tokenizer loaded from `tekken.json`.
/// Token IDs 0..num_special are special/control tokens; IDs num_special..vocab_size
/// are BPE tokens in merge-rank order (rank 0..255 = raw bytes 0x00..0xFF).
pub struct TekkenTokenizer {
    regex: Regex,
    num_special: usize,
    vocab_size: usize,
    /// BPE bytes -> rank (0-based; token ID = num_special + rank)
    encoder: HashMap<Vec<u8>, u32>,
    /// rank -> raw bytes
    decoder: Vec<Vec<u8>>,
    /// special_id -> string
    special_id_to_str: Vec<String>,
    special_str_to_id: HashMap<String, u32>,
    special_is_control: Vec<bool>,
    /// All non-placeholder special strings sorted longest-first for splitting input prompts
    special_split_list: Vec<(String, u32)>,
    longest_special: u32,
}

impl TekkenTokenizer {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let tf: TekkenFile =
            serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;

        let regex = Regex::new(&tf.config.pattern)
            .map_err(|e| format!("tekken regex compile error: {e}"))?;
        let num_special = tf.config.default_num_special_tokens;
        let vocab_size = tf.config.default_vocab_size;
        let max_bpe = vocab_size.saturating_sub(num_special);

        let mut encoder = HashMap::with_capacity(max_bpe);
        let mut decoder = vec![Vec::new(); max_bpe];
        for tok in tf.vocab {
            if tok.rank >= max_bpe {
                continue;
            }
            let bytes = base64::decode(&tok.token_bytes)
                .map_err(|e| format!("base64 error at rank {}: {e}", tok.rank))?;
            encoder.insert(bytes.clone(), tok.rank as u32);
            decoder[tok.rank] = bytes;
        }

        let mut special_id_to_str = vec![String::new(); num_special];
        let mut special_is_control = vec![false; num_special];
        let mut special_str_to_id = HashMap::with_capacity(tf.special_tokens.len());
        let mut special_split_list = Vec::new();
        let mut longest_special = 0u32;

        for sp in tf.special_tokens {
            if sp.rank < num_special {
                special_id_to_str[sp.rank] = sp.token_str.clone();
                special_is_control[sp.rank] = sp.is_control;
                special_str_to_id.insert(sp.token_str.clone(), sp.rank as u32);
                if !sp.token_str.starts_with("<SPECIAL_") && !sp.token_str.is_empty() {
                    longest_special = longest_special.max(sp.token_str.len() as u32);
                    special_split_list.push((sp.token_str, sp.rank as u32));
                }
            }
        }
        // Longest first so `[/SYSTEM_PROMPT]` matches cleanly before shorter prefixes
        special_split_list.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        Ok(Self {
            regex,
            num_special,
            vocab_size,
            encoder,
            decoder,
            special_id_to_str,
            special_str_to_id,
            special_is_control,
            special_split_list,
            longest_special,
        })
    }

    pub fn vocab_size(&self) -> u32 {
        self.vocab_size as u32
    }

    pub fn longest_added(&self) -> u32 {
        self.longest_special
    }

    fn bpe_encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&rank) = self.encoder.get(piece) {
            out.push(self.num_special as u32 + rank);
            return;
        }
        // Standard tiktoken / tekken byte-pair merge by lowest rank
        let n = piece.len();
        if n == 1 {
            out.push(self.num_special as u32 + piece[0] as u32);
            return;
        }
        // Parts store (start_byte_index, rank_of_merge_with_next)
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(n + 1);
        for i in 0..n {
            parts.push((i, u32::MAX));
        }
        parts.push((n, u32::MAX));

        let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
            if i + 2 >= parts.len() {
                return u32::MAX;
            }
            let slice = &piece[parts[i].0..parts[i + 2].0];
            self.encoder.get(slice).copied().unwrap_or(u32::MAX)
        };

        for i in 0..parts.len().saturating_sub(2) {
            parts[i].1 = get_rank(&parts, i);
        }

        while parts.len() > 2 {
            let mut min_rank = u32::MAX;
            let mut min_idx = 0usize;
            for (i, &(_, r)) in parts[..parts.len() - 2].iter().enumerate() {
                if r < min_rank {
                    min_rank = r;
                    min_idx = i;
                }
            }
            if min_rank == u32::MAX {
                break;
            }
            parts.remove(min_idx + 1);
            parts[min_idx].1 = get_rank(&parts, min_idx);
            if min_idx > 0 {
                parts[min_idx - 1].1 = get_rank(&parts, min_idx - 1);
            }
        }

        for i in 0..parts.len() - 1 {
            let slice = &piece[parts[i].0..parts[i + 1].0];
            if let Some(&rank) = self.encoder.get(slice) {
                out.push(self.num_special as u32 + rank);
            } else {
                for &b in slice {
                    out.push(self.num_special as u32 + b as u32);
                }
            }
        }
    }

    pub fn encode_plain(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        for (start, end) in self.regex.find_iter(text) {
            self.bpe_encode_piece(text[start..end].as_bytes(), &mut ids);
        }
        ids
    }

    /// Encode text recognizing special/control tokens (e.g. `<s>`, `[INST]`, `[/INST]`, `[THINK]`).
    pub fn encode_with_specials(&self, text: &str) -> (Vec<u32>, Vec<u32>) {
        let mut ids = Vec::new();
        let mut ends = Vec::new();
        let mut pos = 0usize;
        while pos < text.len() {
            // Find earliest matching special token at or after `pos`
            let mut next_match: Option<(usize, usize, u32)> = None;
            let rem = &text[pos..];
            for (s, id) in &self.special_split_list {
                if let Some(off) = rem.find(s.as_str()) {
                    let abs = pos + off;
                    let better = match next_match {
                        None => true,
                        Some((best_abs, best_len, _)) => {
                            abs < best_abs || (abs == best_abs && s.len() > best_len)
                        }
                    };
                    if better {
                        next_match = Some((abs, s.len(), *id));
                    }
                }
            }
            match next_match {
                Some((mstart, mlen, sid)) => {
                    if mstart > pos {
                        let plain = self.encode_plain(&text[pos..mstart]);
                        ends.resize(ends.len() + plain.len(), 0);
                        ids.extend(plain);
                    }
                    ids.push(sid);
                    ends.push((mstart + mlen) as u32);
                    pos = mstart + mlen;
                }
                None => {
                    let plain = self.encode_plain(&text[pos..]);
                    ends.resize(ends.len() + plain.len(), 0);
                    ids.extend(plain);
                    break;
                }
            }
        }
        (ids, ends)
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut out = Vec::new();
        for &id in ids {
            let idx = id as usize;
            if idx < self.num_special {
                if !skip_special || !self.special_is_control[idx] {
                    out.extend_from_slice(self.special_id_to_str[idx].as_bytes());
                }
            } else {
                let rank = idx - self.num_special;
                if rank < self.decoder.len() {
                    out.extend_from_slice(&self.decoder[rank]);
                }
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    pub fn id_to_token(&self, id: u32) -> Option<String> {
        let idx = id as usize;
        if idx < self.num_special {
            Some(self.special_id_to_str[idx].clone())
        } else {
            let rank = idx - self.num_special;
            self.decoder
                .get(rank)
                .map(|b| String::from_utf8_lossy(b).into_owned())
        }
    }

    pub fn token_to_id(&self, tok: &str) -> Option<u32> {
        if let Some(&id) = self.special_str_to_id.get(tok) {
            return Some(id);
        }
        self.encoder
            .get(tok.as_bytes())
            .map(|&r| self.num_special as u32 + r)
    }
}
