use ppmatting_xdna::{NativeRgb, PIXELS, alpha};
use std::{
    env,
    error::Error,
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Write},
    path::Path,
    slice,
    time::{Duration, Instant},
};

fn ms(t: Duration) -> f64 {
    t.as_secs_f64() * 1000.0
}

fn percentile(data: &mut [f64], quantile: f64) -> f64 {
    data.sort_unstable_by(f64::total_cmp);
    let position = (data.len() - 1) as f64 * quantile;
    let low = position.floor() as usize;
    data[low] + (position.fract()) * (data[(low + 1).min(data.len() - 1)] - data[low])
}

fn read_frame(input: &mut impl Read, rgb: &mut [f32]) -> io::Result<bool> {
    // All byte patterns are valid f32 values. The fixture contains native-endian f32.
    let bytes =
        unsafe { slice::from_raw_parts_mut(rgb.as_mut_ptr().cast::<u8>(), size_of_val(rgb)) };
    if input.read(&mut bytes[..1])? == 0 {
        return Ok(false);
    }
    input.read_exact(&mut bytes[1..])?;
    Ok(true)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let (weights, args) = match args.as_slice() {
        [flag, path, rest @ ..] if flag == "--weights" || flag == "--stdc-weights" => {
            (Some(path), rest)
        }
        rest => (None, rest),
    };
    let (cycle_frames, args) = match args {
        [flag, rest @ ..] if flag == "--cycle-frames" => (true, rest),
        _ => (false, args),
    };
    let (period_us, args) = match args {
        [flag, value, rest @ ..] if flag == "--period-us" => (
            value.to_str().ok_or("Invalid period")?.parse::<u64>()?,
            rest,
        ),
        _ => (0, args),
    };
    let period = Duration::from_micros(period_us);
    if !(4..=5).contains(&args.len()) {
        return Err(
            "Usage: ppmatting-xdna [--weights WEIGHTS.u16le] [--cycle-frames] [--period-us MICROS] MODEL.elf RGB.f32 ALPHA.f32 REPEATS [PREPARE_PASSES]".into(),
        );
    }
    let repeat: usize = args[3].to_str().ok_or("Invalid repeat count")?.parse()?;
    let prepare_passes: usize = match args.get(4) {
        Some(value) => value.to_str().ok_or("Invalid prepare count")?.parse()?,
        None => 0,
    };
    if repeat == 0 {
        return Err("REPEATS must be positive".into());
    }
    let image = Path::new(&args[0]);
    let mut model = match weights {
        Some(weights) => NativeRgb::open_with_weights(image, 0, &fs::read(weights)?)?,
        None => NativeRgb::open(image, 0)?,
    };
    let mut rgb = vec![0.0_f32; PIXELS * 3];
    let mut matte = vec![0.0_f32; PIXELS];
    let mut input = BufReader::new(File::open(&args[1])?);
    let mut output = BufWriter::new(File::create(&args[2])?);
    let (mut prepare, mut dispatch, mut full, mut warm) = (vec![], vec![], vec![], vec![]);
    let mut inputs = Vec::new();
    while read_frame(&mut input, &mut rgb)? {
        let start = Instant::now();
        model.prepare(&rgb)?;
        let submitted = Instant::now();
        let mask = model.dispatch()?;
        dispatch.push(ms(submitted.elapsed()));
        for (value, &bits) in matte.iter_mut().zip(mask) {
            *value = alpha(bits);
        }
        full.push(ms(start.elapsed()));
        prepare.push(ms(submitted - start));
        if matte.iter().any(|value| !value.is_finite()) {
            return Err("Invalid alpha plane".into());
        }
        // View the initialized alpha plane as native-endian file bytes without another copy.
        let bytes = unsafe {
            slice::from_raw_parts(matte.as_ptr().cast::<u8>(), size_of_val(matte.as_slice()))
        };
        output.write_all(bytes)?;
        if cycle_frames {
            inputs.push(rgb.clone());
        }
    }
    if full.is_empty() {
        return Err("No complete RGB frames".into());
    }
    output.flush()?;
    for _ in 0..5 {
        std::hint::black_box(model.dispatch()?);
    }
    for index in 0..repeat {
        let start = Instant::now();
        if cycle_frames {
            model.prepare(&inputs[index % inputs.len()])?;
            let bits = model.dispatch()?;
            for (value, &word) in matte.iter_mut().zip(bits) {
                *value = alpha(word);
            }
            std::hint::black_box(&matte);
        } else {
            std::hint::black_box(model.dispatch()?);
        }
        let elapsed = start.elapsed();
        warm.push(ms(elapsed));
        if !period.is_zero() && index + 1 < repeat {
            std::thread::sleep(period.saturating_sub(elapsed));
        }
    }
    let mut prepare_warm = Vec::with_capacity(prepare_passes);
    for _ in 0..prepare_passes {
        let start = Instant::now();
        model.prepare(std::hint::black_box(&rgb))?;
        prepare_warm.push(ms(start.elapsed()));
    }
    let prepare_warm_stats = if prepare_warm.is_empty() {
        "null".to_owned()
    } else {
        format!(
            "{{\"p50_ms\":{:.6},\"p95_ms\":{:.6}}}",
            percentile(&mut prepare_warm, 0.5),
            percentile(&mut prepare_warm, 0.95)
        )
    };
    let over_budget = warm.iter().filter(|&&ms| ms > 1000.0 / 30.0).count();
    let max = warm.iter().copied().reduce(f64::max).unwrap();
    println!(
        "{{\"frames\":{},\"frame_p95_ms\":{:.6},\"prepare_p50_ms\":{:.6},\"prepare_p95_ms\":{:.6},\"dispatch_p95_ms\":{:.6},\"cycle_frames\":{},\"period_us\":{},\"repeats\":{},\"repeat_p50_ms\":{:.6},\"repeat_p95_ms\":{:.6},\"repeat_max_ms\":{:.6},\"repeat_over_30fps_budget\":{},\"prepare_warm\":{}}}",
        full.len(),
        percentile(&mut full, 0.95),
        percentile(&mut prepare, 0.5),
        percentile(&mut prepare, 0.95),
        percentile(&mut dispatch, 0.95),
        cycle_frames,
        period_us,
        repeat,
        percentile(&mut warm, 0.50),
        percentile(&mut warm, 0.95),
        max,
        over_budget,
        prepare_warm_stats
    );
    Ok(())
}
