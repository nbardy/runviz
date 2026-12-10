//! Zero-dependency fast lossless WebP encoder via runtime `dlopen` of `libwebp`
//! (`WebPConfigLosslessPreset(0)` = ~30-50 ms pixel-perfect RGB lossless on 1800x1200,
//! zero PNG encode/decode, zero chroma blur on small text), with clean raw-PPM `cwebp` fallback.

use std::ffi::{c_char, c_float, c_int, c_uint, c_void, CString};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

const WEBP_ENCODER_ABI_VERSION: c_int = 0x0210;

#[repr(C)]
struct WebPConfig {
    lossless: c_int,
    quality: c_float,
    method: c_int,
    image_hint: c_int,
    target_size: c_int,
    target_psnr: c_float,
    segments: c_int,
    sns_strength: c_int,
    filter_strength: c_int,
    filter_sharpness: c_int,
    filter_type: c_int,
    autofilter: c_int,
    alpha_compression: c_int,
    alpha_filtering: c_int,
    alpha_quality: c_int,
    pass: c_int,
    show_compressed: c_int,
    preprocessing: c_int,
    partitions: c_int,
    partition_limit: c_int,
    emulate_jpeg_size: c_int,
    thread_level: c_int,
    low_memory: c_int,
    near_lossless: c_int,
    exact: c_int,
    use_delta_palette: c_int,
    use_sharp_yuv: c_int,
    qmin: c_int,
    qmax: c_int,
}

type WebPWriterFn = extern "C" fn(data: *const u8, data_size: usize, picture: *const WebPPicture) -> c_int;

#[repr(C)]
struct WebPPicture {
    use_argb: c_int,
    colorspace: c_int,
    width: c_int,
    height: c_int,
    y: *mut u8,
    u: *mut u8,
    v: *mut u8,
    y_stride: c_int,
    uv_stride: c_int,
    a: *mut u8,
    a_stride: c_int,
    pad1: [u32; 2],
    argb: *mut u32,
    argb_stride: c_int,
    pad2: [u32; 3],
    writer: Option<WebPWriterFn>,
    custom_ptr: *mut c_void,
    extra_info_type: c_int,
    extra_info: *mut u8,
    stats: *mut c_void,
    error_code: c_int,
    progress_hook: *mut c_void,
    user_data: *mut c_void,
    pad3: [u32; 3],
    pad4: *mut u8,
    pad5: *mut u8,
    pad6: [u32; 8],
    memory_: *mut c_void,
    memory_argb_: *mut c_void,
    pad7: [u32; 2],
}

extern "C" fn vec_writer(data: *const u8, data_size: usize, picture: *const WebPPicture) -> c_int {
    if data.is_null() || picture.is_null() {
        return 0;
    }
    unsafe {
        let out = &mut *((*picture).custom_ptr as *mut Vec<u8>);
        let slice = std::slice::from_raw_parts(data, data_size);
        out.extend_from_slice(slice);
    }
    1
}

#[cfg(unix)]
mod dl {
    use super::*;

    const RTLD_LAZY: c_int = 1;

    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    pub fn try_encode_lossless_webp(rgba: &[u8], width: u32, height: u32) -> Option<Vec<u8>> {
        let candidates = [
            "/opt/homebrew/lib/libwebp.dylib",
            "/usr/local/lib/libwebp.dylib",
            "libwebp.dylib",
            "libwebp.so.7",
            "libwebp.so",
        ];
        let mut handle = std::ptr::null_mut();
        for path in candidates {
            let Ok(cpath) = CString::new(path) else { continue };
            handle = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY) };
            if !handle.is_null() {
                break;
            }
        }
        if handle.is_null() {
            return None;
        }

        unsafe {
            let load = |name: &str| -> Option<*mut c_void> {
                let cname = CString::new(name).ok()?;
                let p = dlsym(handle, cname.as_ptr());
                if p.is_null() { None } else { Some(p) }
            };
            let cfg_init: extern "C" fn(*mut WebPConfig, c_int, c_float, c_int) -> c_int =
                std::mem::transmute(load("WebPConfigInitInternal")?);
            let cfg_ll: extern "C" fn(*mut WebPConfig, c_int) -> c_int =
                std::mem::transmute(load("WebPConfigLosslessPreset")?);
            let pic_init: extern "C" fn(*mut WebPPicture, c_int) -> c_int =
                std::mem::transmute(load("WebPPictureInitInternal")?);
            let pic_import: extern "C" fn(*mut WebPPicture, *const u8, c_int) -> c_int =
                std::mem::transmute(load("WebPPictureImportRGBA")?);
            let encode: extern "C" fn(*const WebPConfig, *mut WebPPicture) -> c_int =
                std::mem::transmute(load("WebPEncode")?);
            let pic_free: extern "C" fn(*mut WebPPicture) =
                std::mem::transmute(load("WebPPictureFree")?);

            let mut cfg: WebPConfig = std::mem::zeroed();
            if cfg_init(&mut cfg, 0, 75.0, WEBP_ENCODER_ABI_VERSION) == 0 {
                return None;
            }
            if cfg_ll(&mut cfg, 0) == 0 {
                return None;
            }
            cfg.thread_level = 1;
            // Level 0 lossless preset sets method=0, quality=0 (fastest crisp RGB encoding!)
            cfg.image_hint = 3; // WEBP_HINT_GRAPH (optimized for charts & text!)

            let mut pic: WebPPicture = std::mem::zeroed();
            if pic_init(&mut pic, WEBP_ENCODER_ABI_VERSION) == 0 {
                return None;
            }
            pic.use_argb = 1;
            pic.width = width as c_int;
            pic.height = height as c_int;

            let mut out = Vec::<u8>::with_capacity((width * height / 6) as usize);
            pic.writer = Some(vec_writer);
            pic.custom_ptr = (&mut out as *mut Vec<u8>) as *mut c_void;

            // tiny-skia pixmap data is premultiplied RGBA with alpha=255 everywhere on opaque BG,
            // so RGBA bytes equal straight RGBA identically!
            if pic_import(&mut pic, rgba.as_ptr(), (width * 4) as c_int) == 0 {
                pic_free(&mut pic);
                return None;
            }
            let ok = encode(&cfg, &mut pic) != 0;
            pic_free(&mut pic);
            let _ = std::mem::size_of::<c_uint>();
            if ok && !out.is_empty() { Some(out) } else { None }
        }
    }
}

#[cfg(not(unix))]
mod dl {
    pub fn try_encode_lossless_webp(_rgba: &[u8], _width: u32, _height: u32) -> Option<Vec<u8>> {
        None
    }
}

/// Encode opaque RGBA buffer directly to pixel-perfect lossless WebP (in-process `libwebp` fast path,
/// falling back to zero-PNG-overhead raw PPM `P6` piped into `cwebp -lossless -m 0 -q 0`).
pub fn save_webp_fast(rgba: &[u8], width: u32, height: u32, out_path: &Path) -> Result<(), String> {
    if let Some(bytes) = dl::try_encode_lossless_webp(rgba, width, height) {
        return fs::write(out_path, bytes).map_err(|e| format!("write {}: {e}", out_path.display()));
    }
    // Fallback: raw PPM P6 (0ms encode, skips PNG encode + PNG decode inside cwebp!)
    let hdr = format!("P6\n{width} {height}\n255\n");
    let mut ppm = Vec::with_capacity(hdr.len() + (width * height * 3) as usize);
    ppm.extend_from_slice(hdr.as_bytes());
    for px in rgba.as_chunks::<4>().0 {
        ppm.push(px[0]);
        ppm.push(px[1]);
        ppm.push(px[2]);
    }
    let mut child = Command::new("cwebp")
        .args(["-quiet", "-lossless", "-m", "0", "-q", "0", "-mt", "-hint", "graph", "-o"])
        .arg(out_path)
        .args(["--", "-"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to run cwebp (install libwebp or use .png): {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&ppm).map_err(|e| format!("pipe PPM to cwebp: {e}"))?;
    }
    let out = child.wait_with_output().map_err(|e| format!("cwebp wait: {e}"))?;
    if !out.status.success() {
        return Err(format!("cwebp failed: {}", String::from_utf8_lossy(&out.stderr)));
    }
    Ok(())
}
