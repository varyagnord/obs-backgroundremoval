use crate::{NativeRgb, PIXELS, PairedSharedInputs, SharedInputs, alpha, pack::alpha_to_r8};
use std::{
    ffi::{CStr, c_char, c_int, c_uint},
    os::unix::ffi::OsStrExt,
    path::Path,
    ptr, slice,
};

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_open(
    image: *const c_char,
    weights: *const c_char,
) -> *mut NativeRgb {
    unsafe { open(image, weights, None) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_open_shared(
    image: *const c_char,
    weights: *const c_char,
    fds: *const SharedInputs,
) -> *mut NativeRgb {
    let Some(fds) = (unsafe { fds.as_ref() }) else {
        return ptr::null_mut();
    };
    unsafe { open(image, weights, Some(fds)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_open_shared_pairs(
    image: *const c_char,
    weights: *const c_char,
    fds: *const PairedSharedInputs,
) -> *mut NativeRgb {
    let Some(fds) = (unsafe { fds.as_ref() }) else {
        return ptr::null_mut();
    };
    unsafe { open(image, weights, Some(fds)) }
}

unsafe fn open(
    image: *const c_char,
    weights: *const c_char,
    shared: Option<&[c_int]>,
) -> *mut NativeRgb {
    if image.is_null() || weights.is_null() {
        return ptr::null_mut();
    }
    // The OBS adapter supplies live, NUL-terminated paths for this call.
    let image = unsafe { CStr::from_ptr(image) };
    let weights = unsafe { CStr::from_ptr(weights) };
    let result = NativeRgb::open_with_weight_file(
        Path::new(std::ffi::OsStr::from_bytes(image.to_bytes())),
        Path::new(std::ffi::OsStr::from_bytes(weights.to_bytes())),
        shared,
    );
    match result {
        Ok(model) => Box::into_raw(Box::new(model)),
        Err(error) => {
            eprintln!("[obs-ppmatting-xdna] {error}");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_run_shared(
    model: *mut NativeRgb,
    slot: c_uint,
    compare: c_int,
    matte: *mut u8,
) -> c_int {
    if model.is_null() || matte.is_null() {
        return -1;
    }
    let model = unsafe { &mut *model };
    let matte = unsafe { slice::from_raw_parts_mut(matte, PIXELS) };
    let result = model
        .prepare_shared(slot, compare != 0)
        .and_then(|new_input| {
            if new_input {
                alpha_to_r8(model.dispatch()?, matte);
            }
            Ok(new_input)
        });
    match result {
        Ok(true) => 0,
        Ok(false) => 1,
        Err(error) => {
            eprintln!("[obs-ppmatting-xdna] {error}");
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_shared_changed(
    model: *mut NativeRgb,
    slot: c_uint,
) -> c_int {
    let Some(model) = (unsafe { model.as_mut() }) else {
        return -1;
    };
    match model.prepare_shared(slot, true) {
        Ok(changed) => i32::from(changed),
        Err(error) => {
            eprintln!("[obs-ppmatting-xdna] {error}");
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_attach_shared(
    model: *mut NativeRgb,
    fds: *const SharedInputs,
) -> bool {
    let (Some(model), Some(fds)) = (unsafe { (model.as_mut(), fds.as_ref()) }) else {
        return false;
    };
    model.attach_shared(fds).is_ok()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_attach_shared_pairs(
    model: *mut NativeRgb,
    fds: *const PairedSharedInputs,
) -> bool {
    let (Some(model), Some(fds)) = (unsafe { (model.as_mut(), fds.as_ref()) }) else {
        return false;
    };
    model.attach_shared(fds).is_ok()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_detach_shared(model: *mut NativeRgb, group: c_uint) -> bool {
    (unsafe { model.as_mut() }).is_some_and(|model| model.detach_shared(group).is_ok())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_supports_pair(model: *const NativeRgb) -> bool {
    (unsafe { model.as_ref() }).is_some_and(NativeRgb::supports_pair)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_enable_pair(model: *mut NativeRgb) -> bool {
    (unsafe { model.as_mut() }).is_some_and(|model| model.enable_pair().is_ok())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_release_idle_pair(model: *mut NativeRgb) -> usize {
    (unsafe { model.as_mut() }).map_or(0, NativeRgb::release_idle_pair)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_enable_triplet(model: *mut NativeRgb) -> bool {
    (unsafe { model.as_mut() }).is_some_and(|model| model.enable_triplet().is_ok())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_supports_triplet(model: *const NativeRgb) -> bool {
    (unsafe { model.as_ref() }).is_some_and(NativeRgb::supports_triplet)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_release_idle_triplet(model: *mut NativeRgb) -> usize {
    (unsafe { model.as_mut() }).map_or(0, NativeRgb::release_idle_triplet)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_run_shared_triplet(
    model: *mut NativeRgb,
    slots: *const [c_uint; 3],
    mattes: *const [*mut u8; 3],
) -> bool {
    let (Some(model), Some(slots), Some(mattes)) =
        (unsafe { (model.as_mut(), slots.as_ref(), mattes.as_ref()) })
    else {
        return false;
    };
    if mattes.iter().any(|output| output.is_null()) {
        return false;
    }
    match model.dispatch_shared_triplet(*slots) {
        Ok(planes) => {
            for (alpha, &matte) in planes.into_iter().zip(mattes) {
                // Each pointer refers to a writable R8 plane supplied by the caller.
                alpha_to_r8(alpha, unsafe { slice::from_raw_parts_mut(matte, PIXELS) });
            }
            true
        }
        Err(error) => {
            eprintln!("[obs-ppmatting-xdna] {error}");
            false
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_run_shared_pair(
    model: *mut NativeRgb,
    first: c_uint,
    second: c_uint,
    first_matte: *mut u8,
    second_matte: *mut u8,
) -> bool {
    if model.is_null() || first_matte.is_null() || second_matte.is_null() {
        return false;
    }
    // The caller provides separate, writable R8 output planes.
    let model = unsafe { &mut *model };
    let first_matte = unsafe { slice::from_raw_parts_mut(first_matte, PIXELS) };
    let second_matte = unsafe { slice::from_raw_parts_mut(second_matte, PIXELS) };
    match model.dispatch_shared_pair(first, second) {
        Ok((first_alpha, second_alpha)) => {
            alpha_to_r8(first_alpha, first_matte);
            alpha_to_r8(second_alpha, second_matte);
            true
        }
        Err(error) => {
            eprintln!("[obs-ppmatting-xdna] {error}");
            false
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_close(model: *mut NativeRgb) {
    if !model.is_null() {
        // The adapter transfers ownership back exactly once on the model's thread.
        drop(unsafe { Box::from_raw(model) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_run(
    model: *mut NativeRgb,
    rgb: *const f32,
    matte: *mut f32,
) -> bool {
    if model.is_null() || rgb.is_null() || matte.is_null() {
        return false;
    }
    // The adapter owns disjoint packed planes and keeps all three arguments alive.
    let model = unsafe { &mut *model };
    let rgb = unsafe { slice::from_raw_parts(rgb, 3 * PIXELS) };
    let matte = unsafe { slice::from_raw_parts_mut(matte, PIXELS) };
    match model.prepare(rgb).and_then(|_| model.dispatch()) {
        Ok(bits) => {
            for (value, &word) in matte.iter_mut().zip(bits) {
                *value = alpha(word);
            }
            true
        }
        Err(error) => {
            eprintln!("[obs-ppmatting-xdna] {error}");
            false
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppmatting_obs_run_rgba(
    model: *mut NativeRgb,
    rgba: *const u8,
    matte: *mut u8,
) -> bool {
    if model.is_null() || rgba.is_null() || matte.is_null() {
        return false;
    }
    // The adapter owns one full RGBA frame and one disjoint 8-bit mask.
    let model = unsafe { &mut *model };
    let rgba = unsafe { slice::from_raw_parts(rgba.cast::<[u8; 4]>(), PIXELS) };
    let matte = unsafe { slice::from_raw_parts_mut(matte, PIXELS) };
    match model.prepare_rgba(rgba).and_then(|_| model.dispatch()) {
        Ok(bits) => {
            alpha_to_r8(bits, matte);
            true
        }
        Err(error) => {
            eprintln!("[obs-ppmatting-xdna] {error}");
            false
        }
    }
}
