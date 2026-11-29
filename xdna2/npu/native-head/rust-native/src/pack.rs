use crate::{VALID, WIDTH, alpha};

pub type PackRow = unsafe fn(&[f32], &[f32], &[f32], &mut [u16]);
pub type PackRgbaRow = unsafe fn(&[[u8; 4]], &mut [u16]);

pub fn select() -> PackRow {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512dq")
    {
        return avx512;
    }
    scalar
}

pub fn select_rgba() -> PackRgbaRow {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512bf16") {
        return rgba_avx512_bf16;
    }
    rgba_lut
}

pub fn alpha_to_r8(bits: &[u16], matte: &mut [u8]) {
    debug_assert_eq!(bits.len(), matte.len());
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // The SIMD path bounds each load and store with complete 16-pixel chunks.
        unsafe { alpha_to_r8_avx512(bits, matte) };
        return;
    }
    alpha_to_r8_scalar(bits, matte);
}

fn alpha_to_r8_scalar(bits: &[u16], matte: &mut [u8]) {
    for (value, &word) in matte.iter_mut().zip(bits) {
        let alpha = alpha(word);
        *value = if alpha.is_finite() {
            (alpha.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        } else {
            0
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn alpha_to_r8_avx512(bits: &[u16], matte: &mut [u8]) {
    use std::arch::x86_64::*;

    let max_finite = _mm512_set1_epi32(0x7f7f);
    let one = _mm512_set1_epi32(i32::from(VALID));
    let scale = _mm512_set1_ps(255.0);
    let half = _mm512_set1_ps(0.5);
    let (input, tail) = bits.as_chunks::<16>();
    let (output, out_tail) = matte.as_chunks_mut::<16>();
    for (words, pixels) in input.iter().zip(output) {
        // Unsigned BF16 words through 0x7f7f encode finite, nonnegative values.
        unsafe {
            let words = _mm512_cvtepu16_epi32(_mm256_loadu_si256(words.as_ptr().cast()));
            let mask = _mm512_cmple_epu32_mask(words, max_finite);
            let clamped = _mm512_maskz_min_epu32(mask, words, one);
            let alpha = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(clamped));
            let values = _mm512_add_ps(_mm512_mul_ps(alpha, scale), half);
            let result = _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(values));
            _mm_storeu_si128(pixels.as_mut_ptr().cast(), result);
        }
    }
    alpha_to_r8_scalar(tail, out_tail);
}

#[inline]
const fn bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

const NORMALIZED_RGB8: [u16; 256] = {
    let mut table = [0; 256];
    let mut value = 0;
    while value < table.len() {
        table[value] = bf16(value as f32 * (2.0 / 255.0) - 1.0);
        value += 1;
    }
    table
};

fn rgba_lut(rgba: &[[u8; 4]], output: &mut [u16]) {
    for (&[r, g, b, _], pixel) in rgba.iter().zip(output.as_chunks_mut::<4>().0) {
        pixel.copy_from_slice(&[
            NORMALIZED_RGB8[r as usize],
            NORMALIZED_RGB8[g as usize],
            NORMALIZED_RGB8[b as usize],
            VALID,
        ]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bf16")]
unsafe fn rgba_avx512_bf16(rgba: &[[u8; 4]], output: &mut [u16]) {
    use std::arch::x86_64::*;

    let scale = _mm512_set1_ps(2.0 / 255.0);
    let one = _mm512_set1_ps(1.0);
    let (blocks, tail) = rgba.as_chunks::<8>();
    let (target, target_tail) = output.as_chunks_mut::<32>();
    for (input, words) in blocks.iter().zip(target) {
        // Two groups of four RGBA pixels fit in one packed BF16 store.
        unsafe {
            let normalize = |pixels: *const [u8; 4]| {
                let bytes = _mm_loadu_si128(pixels.cast());
                let values = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes));
                let rgb = _mm512_sub_ps(_mm512_mul_ps(values, scale), one);
                _mm512_mask_mov_ps(rgb, 0x8888, one)
            };
            let low = normalize(input.as_ptr());
            let high = normalize(input.as_ptr().add(4));
            let packed = std::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(high, low));
            _mm512_storeu_si512(words.as_mut_ptr().cast(), packed);
        }
    }
    rgba_lut(tail, target_tail);
}

fn scalar(r: &[f32], g: &[f32], b: &[f32], output: &mut [u16]) {
    for (((&red, &green), &blue), pixel) in
        r.iter().zip(g).zip(b).zip(output.as_chunks_mut::<4>().0)
    {
        pixel.copy_from_slice(&[bf16(red), bf16(green), bf16(blue), VALID]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512dq")]
unsafe fn avx512(r: &[f32], g: &[f32], b: &[f32], output: &mut [u16]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(
        (r.len(), g.len(), b.len(), output.len()),
        (WIDTH, WIDTH, WIDTH, WIDTH * 4)
    );
    const fn indices(start: i16) -> [i16; 32] {
        let mut result = [0; 32];
        let mut word = 0;
        while word < 32 {
            result[word] = start + (word / 4 + 16 * (word % 4)) as i16;
            word += 1;
        }
        result
    }
    const LOW: [i16; 32] = indices(0);
    const HIGH: [i16; 32] = indices(8);
    // WIDTH is a multiple of 16 and the caller supplies one full row.
    unsafe {
        let low = _mm512_loadu_si512(LOW.as_ptr().cast());
        let high = _mm512_loadu_si512(HIGH.as_ptr().cast());
        let valid = _mm256_set1_epi16(VALID as i16);
        let round = _mm512_set1_epi32(0x7fff);
        let one = _mm512_set1_epi32(1);
        for x in (0..WIDTH).step_by(16) {
            let convert = |row: &[f32]| {
                let raw = _mm512_castps_si512(_mm512_loadu_ps(row.as_ptr().add(x)));
                let tie = _mm512_and_si512(_mm512_srli_epi32::<16>(raw), one);
                let rounded = _mm512_add_epi32(_mm512_add_epi32(raw, round), tie);
                _mm512_cvtusepi32_epi16(_mm512_srli_epi32::<16>(rounded))
            };
            let rg = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(convert(r)), convert(g));
            let ba = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(convert(b)), valid);
            _mm512_storeu_si512(
                output.as_mut_ptr().add(4 * x).cast(),
                _mm512_permutex2var_epi16(rg, low, ba),
            );
            _mm512_storeu_si512(
                output.as_mut_ptr().add(4 * x + 32).cast(),
                _mm512_permutex2var_epi16(rg, high, ba),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r8_matches_scalar_for_every_bf16_bit_pattern_and_tail() {
        let words: Vec<_> = (0..=u16::MAX).chain([VALID, 0x7f80, 0x3f00]).collect();
        let mut expected = vec![0; words.len()];
        let mut actual = vec![0; words.len()];
        alpha_to_r8_scalar(&words, &mut expected);
        alpha_to_r8(&words, &mut actual);
        assert_eq!(actual, expected);
    }

    #[test]
    fn rgba_row_matches_planar_normalization_for_every_channel_value() {
        let rgba: [[u8; 4]; WIDTH] = std::array::from_fn(|i| {
            let value = i as u8;
            [value, value.wrapping_add(73), value ^ 0xb5, value / 3]
        });
        let normalize = |channel: usize| rgba.map(|p| p[channel] as f32 * (2.0 / 255.0) - 1.0);
        let mut expected = [0; WIDTH * 4];
        let mut packed = [0; WIDTH * 4];
        scalar(&normalize(0), &normalize(1), &normalize(2), &mut expected);
        rgba_lut(&rgba, &mut packed);
        assert_eq!(packed, expected);
        packed.fill(0);
        unsafe { select_rgba()(&rgba, &mut packed) };
        assert_eq!(packed, expected);
        packed.fill(0);
        unsafe { select_rgba()(&rgba[..13], &mut packed[..52]) };
        assert_eq!(packed[..52], expected[..52]);
    }

    #[test]
    fn selected_packer_matches_scalar() {
        let mut rng = 0x1324abcd_u32;
        let mut values = || {
            std::array::from_fn::<_, WIDTH, _>(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                f32::from_bits(rng)
            })
        };
        let mut expected = [0; WIDTH * 4];
        let mut actual = [0; WIDTH * 4];
        let packer = select();
        for _ in 0..32 {
            let (r, g, b) = (values(), values(), values());
            scalar(&r, &g, &b, &mut expected);
            unsafe { packer(&r, &g, &b, &mut actual) };
            assert_eq!(actual, expected);
        }
    }
}
