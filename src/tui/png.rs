//! A small PNG writer, for terminals that show pictures: fixed Huffman codes and a one-entry
//! hash for matches, which is quick and about halves a board tile.

use super::theme::CLEAR;

struct Bits {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl Bits {
    fn put(&mut self, value: u32, bits: u32) {
        self.acc |= (value as u64) << self.n;
        self.n += bits;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
    /// Huffman codes go in highest bit first.
    fn code(&mut self, code: u32, bits: u32) {
        self.put(code.reverse_bits() >> (32 - bits), bits);
    }
    fn symbol(&mut self, s: u32) {
        match s {
            0..=143 => self.code(0x30 + s, 8),
            144..=255 => self.code(0x190 + s - 144, 9),
            256..=279 => self.code(s - 256, 7),
            _ => self.code(0xC0 + s - 280, 8),
        }
    }
    /// A length or distance: its class, and the extra bits that pick the value inside it.
    fn class(value: u32, step: u32) -> (u32, u32, u32) {
        // Classes come in groups of `step`, each group with one more extra bit.
        let v = value;
        if v < step * 2 {
            return (v, 0, 0);
        }
        let extra = 31 - v.leading_zeros() - step.trailing_zeros();
        ((extra + 1) * step + ((v >> extra) - step), extra, v & ((1 << extra) - 1))
    }
    fn copy(&mut self, len: u32, dist: u32) {
        let (c, extra, rest) = if len == 258 { (28, 0, 0) } else { Self::class(len - 3, 4) };
        self.symbol(257 + c);
        self.put(rest, extra);
        let (c, extra, rest) = Self::class(dist - 1, 2);
        self.code(c, 5);
        self.put(rest, extra);
    }
}

fn zlib(data: &[u8]) -> Vec<u8> {
    let mut b = Bits { out: vec![0x78, 0x01], acc: 0, n: 0 };
    b.put(0b011, 3); // the last block, with fixed codes
    let mut last = vec![u32::MAX; 1 << 13];
    let mut i = 0;
    while i < data.len() {
        let mut len = 0;
        let mut dist = 0;
        if i + 4 <= data.len() {
            let word = u32::from_le_bytes(data[i..i + 4].try_into().unwrap());
            let slot = &mut last[(word.wrapping_mul(0x9E37_79B1) >> 19) as usize];
            let p = *slot as usize;
            *slot = i as u32;
            if p < i && i - p <= 32768 {
                let most = (data.len() - i).min(258);
                len = (0..most).take_while(|&k| data[p + k] == data[i + k]).count();
                dist = i - p;
            }
        }
        if len >= 4 {
            b.copy(len as u32, dist as u32);
            i += len;
        } else {
            b.symbol(data[i] as u32);
            i += 1;
        }
    }
    b.symbol(256);
    b.put(0, 7);
    let (mut s1, mut s2) = (1u32, 0u32);
    for chunk in data.chunks(5000) {
        for &d in chunk {
            s1 += d as u32;
            s2 += s1;
        }
        s1 %= 65521;
        s2 %= 65521;
    }
    b.out.extend((s2 << 16 | s1).to_be_bytes());
    b.out
}

static CRC: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let (mut c, mut k) = (i as u32, 0);
        while k < 8 {
            c = if c & 1 == 1 { c >> 1 ^ 0xEDB8_8320 } else { c >> 1 };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn crc(data: &[u8]) -> u32 {
    !data.iter().fold(!0, |c, &d| CRC[((c ^ d as u32) & 255) as usize] ^ c >> 8)
}

/// `rows` yields the picture's lines, `w` pixels each.
pub fn encode<'a>(w: usize, h: usize, rows: impl Iterator<Item = &'a [[u8; 3]]>) -> Vec<u8> {
    let mut raw = Vec::with_capacity((w * 3 + 1) * h);
    for row in rows {
        raw.push(1); // each byte is stored as its difference from the pixel to the left
        let mut left = [0u8; 3];
        for p in row {
            raw.extend((0..3).map(|c| p[c].wrapping_sub(left[c])));
            left = *p;
        }
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8; 4], body: &[u8]| {
        out.extend((body.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend(kind);
        out.extend(body);
        let sum = crc(&out[start..]);
        out.extend(sum.to_be_bytes());
    };
    let mut head = [(w as u32).to_be_bytes(), (h as u32).to_be_bytes()].concat();
    head.extend([8, 2, 0, 0, 0]);
    chunk(b"IHDR", &head);
    // This one colour is transparent.
    chunk(b"tRNS", &CLEAR.map(|v| [0, v]).concat());
    chunk(b"IDAT", &zlib(&raw));
    chunk(b"IEND", &[]);
    out
}

pub fn base64(data: &[u8]) -> String {
    const SET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let v = (c[0] as u32) << 16
            | (*c.get(1).unwrap_or(&0) as u32) << 8
            | *c.get(2).unwrap_or(&0) as u32;
        for k in 0..4 {
            let used = k <= c.len();
            s.push(if used { SET[(v >> (18 - 6 * k) & 63) as usize] as char } else { '=' });
        }
    }
    s
}
