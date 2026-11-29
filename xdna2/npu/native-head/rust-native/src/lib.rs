mod layout;
mod obs_ffi;
mod pack;

use layout::*;
use std::{
    error::Error,
    ffi::{CStr, CString, c_char, c_int, c_uint, c_void},
    fmt,
    fs::File,
    io::Read,
    os::fd::AsRawFd,
    os::unix::ffi::OsStrExt,
    path::Path,
    ptr::{self, NonNull},
    slice,
};

pub use layout::{HEIGHT, WIDTH};
pub const PIXELS: usize = WIDTH * HEIGHT;
pub const VALID: u16 = 0x3f80;
const WORK: usize = 0;
const RGB_ACTIVE_OFFSET: usize = RGB_OFFSET + RGB_PADDING * RGB_ROW_STRIDE;
const RGB_ACTIVE_WORDS: usize = HEIGHT * RGB_ROW_STRIDE;
const _: () = assert!(RGB_ACTIVE_OFFSET + RGB_ACTIVE_WORDS <= RGB_OFFSET + RGB_WORDS);
const RESIDENT_STDC_WEIGHT_BYTES: usize = 2 * 32 * 20_864 * 2;
const ALL_STDC_WEIGHT_BYTES: usize = 6_092_800;
const STDC_AND_MLFF32_WEIGHT_BYTES: usize = 6_471_168;
const MLFF32_PROJECTION_WEIGHT_BYTES: usize = 7_140_864;
const MLFF16_PANEL_BYTES: usize = 377_856;
const MLFF8_PANEL_BYTES: usize = 189_696;
const WITH_MLFF16_PROJECTION_WEIGHT_BYTES: usize =
    MLFF32_PROJECTION_WEIGHT_BYTES + MLFF16_PANEL_BYTES;
const WITH_MLFF8_PROJECTION_WEIGHT_BYTES: usize =
    MLFF32_PROJECTION_WEIGHT_BYTES + MLFF8_PANEL_BYTES;
const ALL_PROJECTION_WEIGHT_BYTES: usize = WITH_MLFF16_PROJECTION_WEIGHT_BYTES + MLFF8_PANEL_BYTES;
const ALL_PROJECTION_AND_DPP_WEIGHT_BYTES: usize = ALL_PROJECTION_WEIGHT_BYTES + 542_720;
const ALL_DECODER_WEIGHT_BYTES: usize = ALL_PROJECTION_AND_DPP_WEIGHT_BYTES + 96_640 + 41_728;
const WITH_DPP_HEAD_WEIGHT_BYTES: usize = ALL_DECODER_WEIGHT_BYTES + 470_016;
const WITH_MLFF4_WEIGHT_BYTES: usize = WITH_DPP_HEAD_WEIGHT_BYTES + 44_864;
const WITH_STEM_WEIGHT_BYTES: usize = WITH_MLFF4_WEIGHT_BYTES + 40_960;
const WITH_MLFF4_INPUT_WEIGHT_BYTES: usize = WITH_STEM_WEIGHT_BYTES + 20_992;
const WITH_DPP_MLP_EXPAND_WEIGHT_BYTES: usize = WITH_MLFF4_INPUT_WEIGHT_BYTES + 470_016;
const WITH_DPP_MLP_WEIGHT_BYTES: usize = WITH_MLFF4_INPUT_WEIGHT_BYTES + 926_208;
const WITH_MLFF2_WEIGHT_BYTES: usize = WITH_DPP_MLP_WEIGHT_BYTES + 18_880;
const WITH_DPP_PROJECTION_WEIGHT_BYTES: usize = WITH_MLFF2_WEIGHT_BYTES + 235_008;
const WITH_DPP_OUTPUT_WEIGHT_BYTES: usize = WITH_DPP_PROJECTION_WEIGHT_BYTES + 4 * 9_792 * 2;
const WITH_WIDE_STDC7_WEIGHT_BYTES: usize = WITH_DPP_OUTPUT_WEIGHT_BYTES - 2_048;
const WITH_WIDE_STDC5_AND_STDC7_WEIGHT_BYTES: usize = WITH_WIDE_STDC7_WEIGHT_BYTES - 2_048;
const WITH_MLFF4_AUXILIARY_WEIGHT_BYTES: usize = WITH_WIDE_STDC5_AND_STDC7_WEIGHT_BYTES + 4_032;
const WITH_NATIVE_WIDE_HEAD_WEIGHT_BYTES: usize = WITH_MLFF4_AUXILIARY_WEIGHT_BYTES - 1_344;

unsafe extern "C" {
    fn pp_prefetch_file(fd: c_int);
    fn pp_xrt_error() -> *const c_char;
    fn pp_xrt_open(
        path: *const c_char,
        device: c_uint,
        words: *mut usize,
        mapped: *mut *mut u16,
        shared_fds: *const c_int,
        shared_count: usize,
        weight_fd: c_int,
    ) -> *mut c_void;
    fn pp_xrt_close(handle: *mut c_void);
    fn pp_xrt_initialize_shared(handle: *mut c_void, initialized: *const u16) -> c_int;
    fn pp_xrt_attach_shared(
        handle: *mut c_void,
        fds: *const c_int,
        count: usize,
        initialized: *const u16,
    ) -> c_int;
    fn pp_xrt_detach_shared(handle: *mut c_void, group: c_uint, mapping: *mut *mut u16) -> c_int;
    fn pp_xrt_prepare_shared(handle: *mut c_void, slot: c_uint, compare: c_int) -> c_int;
    fn pp_xrt_sync(
        handle: *mut c_void,
        buffer: c_uint,
        read: c_int,
        count: usize,
        offset: usize,
    ) -> c_int;
    fn pp_xrt_run(handle: *mut c_void) -> c_int;
    fn pp_xrt_supports_pair(handle: *mut c_void) -> bool;
    fn pp_xrt_enable_pair(handle: *mut c_void, output: *mut *mut u16) -> c_int;
    fn pp_xrt_release_idle_pair(handle: *mut c_void) -> usize;
    fn pp_xrt_release_idle_triplet(handle: *mut c_void) -> usize;
    fn pp_xrt_run_shared_pair(handle: *mut c_void, first: c_uint, second: c_uint) -> c_int;
    fn pp_xrt_enable_triplet(handle: *mut c_void, output: *mut *mut u16) -> c_int;
    fn pp_xrt_supports_triplet(handle: *mut c_void) -> bool;
    fn pp_xrt_run_shared_triplet(
        handle: *mut c_void,
        first: c_uint,
        second: c_uint,
        third: c_uint,
    ) -> c_int;
}

#[derive(Debug)]
pub enum NpuError {
    InvalidPath,
    InputLength,
    WeightsLength,
    StdcWeightsLength,
    NoFrame,
    SessionFailed,
    Xrt(String),
}

impl fmt::Display for NpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPath => f.write_str("ELF path contains a NUL"),
            Self::InputLength => f.write_str("Expected 448×256 planar RGB"),
            Self::WeightsLength => f.write_str("Unexpected weight DMA payload length"),
            Self::StdcWeightsLength => write!(
                f,
                "Expected {} bytes of packed STDC weights",
                RESIDENT_STDC_WEIGHT_BYTES
            ),
            Self::NoFrame => f.write_str("Prepare a frame before dispatch"),
            Self::SessionFailed => f.write_str("Recreate the XRT session after a failure"),
            Self::Xrt(message) => f.write_str(message),
        }
    }
}

impl Error for NpuError {}

fn xrt_error() -> NpuError {
    // The bridge keeps a NUL-terminated error on this thread.
    let message = unsafe { CStr::from_ptr(pp_xrt_error()) };
    NpuError::Xrt(message.to_string_lossy().into_owned())
}

pub struct NativeRgb {
    session: NonNull<c_void>,
    mapped: [*mut u16; WORDS.len()],
    words: [usize; WORDS.len()],
    pack_row: pack::PackRow,
    pack_rgba_row: pack::PackRgbaRow,
    paired_output: Option<NonNull<u16>>,
    third_output: Option<NonNull<u16>>,
    ready: bool,
    failed: bool,
}

type SharedInputs = [c_int; 3];
type PairedSharedInputs = [c_int; 6];

impl NativeRgb {
    pub fn open(image: &Path, device: u32) -> Result<Self, NpuError> {
        Self::open_impl(image, device, 0, None, -1, |_| Ok(()))
    }

    /// Opens a weight-DMA image with its matching packed, little-endian payload.
    /// The mapped work buffer is initialized once for the lifetime of the session.
    pub fn open_with_stdc_weights(
        image: &Path,
        device: u32,
        weights_le: &[u8],
    ) -> Result<Self, NpuError> {
        if weights_le.len() != RESIDENT_STDC_WEIGHT_BYTES {
            return Err(NpuError::StdcWeightsLength);
        }
        Self::open_with_weights(image, device, weights_le)
    }

    /// Opens a supported weight-DMA image with its matching little-endian payload.
    pub fn open_with_weights(
        image: &Path,
        device: u32,
        weights_le: &[u8],
    ) -> Result<Self, NpuError> {
        Self::validate_weight_bytes(weights_le.len())?;
        Self::open_impl(image, device, weights_le.len(), None, -1, |destination| {
            for (word, &[lo, hi]) in destination.iter_mut().zip(weights_le.as_chunks::<2>().0) {
                *word = u16::from_le_bytes([lo, hi]);
            }
            Ok(())
        })
    }

    pub(crate) fn open_with_weight_file(
        image: &Path,
        weights: &Path,
        shared: Option<&[c_int]>,
    ) -> Result<Self, Box<dyn Error>> {
        let mut file = File::open(weights)?;
        let file_bytes = file.metadata()?.len();
        let bytes = usize::try_from(file_bytes)?;
        Self::validate_weight_bytes(bytes)?;
        // Queue the weight reads while XRT creates its device context.
        let fd = file.as_raw_fd();
        unsafe { pp_prefetch_file(fd) };
        Self::open_impl(image, 0, bytes, shared, fd, |destination| {
            let length = std::mem::size_of_val(destination);
            // The mapped u16 words can be initialized through a mutable byte slice.
            let packed =
                unsafe { slice::from_raw_parts_mut(destination.as_mut_ptr().cast(), length) };
            file.read_exact(packed)?;
            if file.metadata()?.len() != file_bytes {
                return Err(NpuError::WeightsLength.into());
            }
            for word in destination {
                *word = u16::from_le(*word);
            }
            Ok(())
        })
    }

    fn validate_weight_bytes(bytes: usize) -> Result<(), NpuError> {
        match bytes {
            RESIDENT_STDC_WEIGHT_BYTES
            | ALL_STDC_WEIGHT_BYTES
            | STDC_AND_MLFF32_WEIGHT_BYTES
            | MLFF32_PROJECTION_WEIGHT_BYTES
            | WITH_MLFF16_PROJECTION_WEIGHT_BYTES
            | WITH_MLFF8_PROJECTION_WEIGHT_BYTES
            | ALL_PROJECTION_WEIGHT_BYTES
            | ALL_PROJECTION_AND_DPP_WEIGHT_BYTES
            | ALL_DECODER_WEIGHT_BYTES
            | WITH_DPP_HEAD_WEIGHT_BYTES
            | WITH_MLFF4_WEIGHT_BYTES
            | WITH_STEM_WEIGHT_BYTES
            | WITH_MLFF4_INPUT_WEIGHT_BYTES
            | WITH_DPP_MLP_EXPAND_WEIGHT_BYTES
            | WITH_DPP_MLP_WEIGHT_BYTES
            | WITH_MLFF2_WEIGHT_BYTES
            | WITH_DPP_PROJECTION_WEIGHT_BYTES
            | WITH_DPP_OUTPUT_WEIGHT_BYTES
            | WITH_WIDE_STDC7_WEIGHT_BYTES
            | WITH_WIDE_STDC5_AND_STDC7_WEIGHT_BYTES
            | WITH_MLFF4_AUXILIARY_WEIGHT_BYTES
            | WITH_NATIVE_WIDE_HEAD_WEIGHT_BYTES => Ok(()),
            _ => Err(NpuError::WeightsLength),
        }
    }

    fn open_impl<E: From<NpuError>>(
        image: &Path,
        device: u32,
        weight_bytes: usize,
        shared: Option<&[c_int]>,
        weight_fd: c_int,
        load_weights: impl FnOnce(&mut [u16]) -> Result<(), E>,
    ) -> Result<Self, E> {
        let mut words = WORDS;
        words[WORK] += weight_bytes / 2;
        let path = CString::new(image.as_os_str().as_bytes()).map_err(|_| NpuError::InvalidPath)?;
        let mut mapped = [ptr::null_mut(); WORDS.len()];
        // The bridge validates all mappings and keeps them live until close.
        let session = unsafe {
            pp_xrt_open(
                path.as_ptr(),
                device,
                words.as_mut_ptr(),
                mapped.as_mut_ptr(),
                shared.map_or(ptr::null(), |fds| fds.as_ptr()),
                shared.map_or(0, |fds| fds.len()),
                weight_fd,
            )
        };
        let mut instance = Self {
            session: NonNull::new(session).ok_or_else(xrt_error)?,
            mapped,
            words,
            pack_row: pack::select(),
            pack_rgba_row: pack::select_rgba(),
            paired_output: None,
            third_output: None,
            ready: false,
            failed: false,
        };
        // Initialize shared input in host memory so every DMA-BUF can be written directly.
        let mut shared_initial = shared.map(|_| vec![0; WORDS[SHARED]]);
        for index in 0..WORDS.len() {
            let buffer = if index == SHARED
                && let Some(input) = shared_initial.as_deref_mut()
            {
                input
            } else {
                instance.buffer_mut(index)
            };
            Self::initialize_buffer(index, buffer);
        }
        load_weights(&mut instance.buffer_mut(WORK)[WORDS[WORK]..])?;
        for (index, &count) in words.iter().enumerate() {
            if index != SHARED || shared_initial.is_none() {
                instance.sync(index, false, count, 0)?;
            }
        }
        // The bridge copies the initialized layout into each surface before returning.
        if let Some(input) = shared_initial
            && unsafe { pp_xrt_initialize_shared(instance.session.as_ptr(), input.as_ptr()) } != 0
        {
            return Err(xrt_error().into());
        }
        Ok(instance)
    }

    fn initialize_buffer(index: usize, buffer: &mut [u16]) {
        buffer[..WORDS[index]].fill(0);
        for [target, offset, rows, columns, row_stride, pixel_stride] in MARKERS {
            if target != index {
                continue;
            }
            for y in 0..rows {
                for x in 0..columns {
                    buffer[offset + y * row_stride + x * pixel_stride] = VALID;
                }
            }
        }
        if index == SHARED {
            for row in Self::packed_rows(buffer) {
                for pixel in row.as_chunks_mut::<RGB_PIXEL_STRIDE>().0 {
                    pixel[3] = VALID;
                }
            }
        }
    }

    pub(crate) fn attach_shared(&mut self, fds: &[c_int]) -> Result<(), NpuError> {
        if self.failed {
            return Err(NpuError::SessionFailed);
        }
        let mut initialized = vec![0; WORDS[SHARED]];
        Self::initialize_buffer(SHARED, &mut initialized);
        if unsafe {
            pp_xrt_attach_shared(
                self.session.as_ptr(),
                fds.as_ptr(),
                fds.len(),
                initialized.as_ptr(),
            )
        } != 0
        {
            return Err(xrt_error());
        }
        self.ready = false;
        Ok(())
    }

    pub(crate) fn detach_shared(&mut self, group: c_uint) -> Result<(), NpuError> {
        if self.failed {
            return Err(NpuError::SessionFailed);
        }
        let mut mapping = ptr::null_mut();
        if unsafe { pp_xrt_detach_shared(self.session.as_ptr(), group, &mut mapping) } != 0 {
            return Err(xrt_error());
        }
        self.mapped[SHARED] = mapping;
        self.paired_output = None;
        self.third_output = None;
        self.ready = false;
        Ok(())
    }

    pub(crate) fn prepare_shared(&mut self, slot: u32, compare: bool) -> Result<bool, NpuError> {
        if self.failed {
            return Err(NpuError::SessionFailed);
        }
        self.ready = false;
        // The OBS worker holds the slot after waiting for the corresponding EGL fence.
        match unsafe { pp_xrt_prepare_shared(self.session.as_ptr(), slot, compare.into()) } {
            0 => {
                self.ready = true;
                Ok(true)
            }
            1 => Ok(false),
            _ => {
                self.failed = true;
                Err(xrt_error())
            }
        }
    }

    pub(crate) fn supports_pair(&self) -> bool {
        !self.failed && unsafe { pp_xrt_supports_pair(self.session.as_ptr()) }
    }

    pub(crate) fn enable_pair(&mut self) -> Result<(), NpuError> {
        let mut output = ptr::null_mut();
        if unsafe { pp_xrt_enable_pair(self.session.as_ptr(), &mut output) } != 0 {
            return Err(xrt_error());
        }
        self.paired_output = NonNull::new(output);
        self.paired_output.map(|_| ()).ok_or(NpuError::NoFrame)
    }

    pub(crate) fn release_idle_pair(&mut self) -> usize {
        if self.failed || self.paired_output.is_none() {
            return 0;
        }
        let bytes = unsafe { pp_xrt_release_idle_pair(self.session.as_ptr()) };
        if bytes != 0 {
            self.paired_output = None;
            self.third_output = None;
            self.ready = false;
        }
        bytes
    }

    pub(crate) fn dispatch_shared_pair(
        &mut self,
        first: u32,
        second: u32,
    ) -> Result<(&[u16], &[u16]), NpuError> {
        if self.failed {
            return Err(NpuError::SessionFailed);
        }
        let output = self.paired_output.ok_or(NpuError::NoFrame)?;
        self.ready = false;
        // The caller keeps both slots reserved after their graphics fences signal.
        if unsafe { pp_xrt_run_shared_pair(self.session.as_ptr(), first, second) } != 0 {
            self.failed = true;
            return Err(xrt_error());
        }
        // XRT has synchronized both outputs. The borrow covers both maps.
        Ok(unsafe {
            (
                slice::from_raw_parts(self.mapped[OUTPUT], WORDS[OUTPUT]),
                slice::from_raw_parts(output.as_ptr(), WORDS[OUTPUT]),
            )
        })
    }

    pub(crate) fn enable_triplet(&mut self) -> Result<(), NpuError> {
        if self.failed {
            return Err(NpuError::SessionFailed);
        }
        let mut output = ptr::null_mut();
        if unsafe { pp_xrt_enable_triplet(self.session.as_ptr(), &mut output) } != 0 {
            return Err(xrt_error());
        }
        self.third_output = NonNull::new(output);
        self.third_output.map(|_| ()).ok_or(NpuError::NoFrame)
    }

    pub(crate) fn supports_triplet(&self) -> bool {
        !self.failed && unsafe { pp_xrt_supports_triplet(self.session.as_ptr()) }
    }

    pub(crate) fn release_idle_triplet(&mut self) -> usize {
        if self.failed || self.third_output.is_none() {
            return 0;
        }
        let bytes = unsafe { pp_xrt_release_idle_triplet(self.session.as_ptr()) };
        if bytes != 0 {
            self.third_output = None;
        }
        bytes
    }

    pub(crate) fn dispatch_shared_triplet(
        &mut self,
        [first, second, third]: [u32; 3],
    ) -> Result<[&[u16]; 3], NpuError> {
        if self.failed {
            return Err(NpuError::SessionFailed);
        }
        let second_output = self.paired_output.ok_or(NpuError::NoFrame)?;
        let third_output = self.third_output.ok_or(NpuError::NoFrame)?;
        self.ready = false;
        // The caller holds all three DMA-BUF inputs until their XRT command finishes.
        if unsafe { pp_xrt_run_shared_triplet(self.session.as_ptr(), first, second, third) } != 0 {
            self.failed = true;
            return Err(xrt_error());
        }
        Ok(unsafe {
            [
                self.mapped[OUTPUT],
                second_output.as_ptr(),
                third_output.as_ptr(),
            ]
            .map(|output| slice::from_raw_parts(output, WORDS[OUTPUT]))
        })
    }

    pub fn prepare(&mut self, rgb: &[f32]) -> Result<(), NpuError> {
        if rgb.len() != 3 * PIXELS {
            return Err(NpuError::InputLength);
        }
        let (red, gb) = rgb.split_at(PIXELS);
        let (green, blue) = gb.split_at(PIXELS);
        let pack_row = self.pack_row;
        self.prepare_packed(|rows| {
            for (y, row) in rows.enumerate() {
                let range = y * WIDTH..(y + 1) * WIDTH;
                // Selected for this CPU. Every source row and destination have exactly WIDTH pixels.
                unsafe {
                    pack_row(
                        &red[range.clone()],
                        &green[range.clone()],
                        &blue[range],
                        row,
                    )
                };
            }
        })
    }

    pub(crate) fn prepare_rgba(&mut self, rgba: &[[u8; 4]]) -> Result<(), NpuError> {
        debug_assert_eq!(rgba.len(), PIXELS);
        let pack_row = self.pack_rgba_row;
        self.prepare_packed(|rows| {
            for (input, output) in rgba.as_chunks::<WIDTH>().0.iter().zip(rows) {
                // The selected implementation supports this CPU and receives one row.
                unsafe { pack_row(input, output) };
            }
        })
    }

    /// Writes directly into the mapped DMA input. Each active row uses four BF16
    /// words per pixel in RGB and validity order. Supply VALID in the fourth word.
    pub fn prepare_packed(&mut self, write: impl FnOnce(PackedRows<'_>)) -> Result<(), NpuError> {
        if self.failed {
            return Err(NpuError::SessionFailed);
        }
        self.ready = false;
        write(Self::packed_rows(self.buffer_mut(SHARED)));
        self.sync(SHARED, false, RGB_ACTIVE_WORDS, RGB_ACTIVE_OFFSET)?;
        self.ready = true;
        Ok(())
    }

    /// Returns the mapped BF16 alpha plane. The borrow prevents another dispatch
    /// or input write while the caller reads the plane.
    pub fn dispatch(&mut self) -> Result<&[u16], NpuError> {
        if self.failed {
            return Err(NpuError::SessionFailed);
        }
        if !self.ready {
            return Err(NpuError::NoFrame);
        }
        // This mutable borrow prevents competing dispatches and all mapped CPU access.
        if unsafe { pp_xrt_run(self.session.as_ptr()) } != 0 {
            self.failed = true;
            return Err(xrt_error());
        }
        self.sync(OUTPUT, true, WORDS[OUTPUT], 0)?;
        // XRT has signaled completion and synchronized this mapping for the CPU.
        Ok(unsafe { slice::from_raw_parts(self.mapped[OUTPUT], WORDS[OUTPUT]) })
    }

    fn buffer_mut(&mut self, index: usize) -> &mut [u16] {
        // On successful creation the requested BO has this length. No run is in flight.
        unsafe { slice::from_raw_parts_mut(self.mapped[index], self.words[index]) }
    }

    fn packed_rows(buffer: &mut [u16]) -> PackedRows<'_> {
        PackedRows(
            buffer[RGB_ACTIVE_OFFSET..RGB_ACTIVE_OFFSET + RGB_ACTIVE_WORDS]
                .as_chunks_mut::<RGB_ROW_STRIDE>()
                .0
                .iter_mut(),
        )
    }

    fn sync(
        &mut self,
        index: usize,
        read: bool,
        count: usize,
        offset: usize,
    ) -> Result<(), NpuError> {
        // Bounds come from the generated model layout.
        if unsafe {
            pp_xrt_sync(
                self.session.as_ptr(),
                index as c_uint,
                read.into(),
                count,
                offset,
            )
        } != 0
        {
            self.failed = true;
            return Err(xrt_error());
        }
        Ok(())
    }
}

impl Drop for NativeRgb {
    fn drop(&mut self) {
        // The successful constructor returned sole ownership of this handle.
        unsafe { pp_xrt_close(self.session.as_ptr()) };
    }
}

pub struct PackedRows<'a>(slice::IterMut<'a, [u16; RGB_ROW_STRIDE]>);

impl<'a> Iterator for PackedRows<'a> {
    type Item = &'a mut [u16];

    fn next(&mut self) -> Option<Self::Item> {
        let left = RGB_PADDING * RGB_PIXEL_STRIDE;
        self.0
            .next()
            .map(|row| &mut row[left..left + WIDTH * RGB_PIXEL_STRIDE])
    }
}

#[inline]
pub fn alpha(value: u16) -> f32 {
    f32::from_bits(u32::from(value) << 16)
}
