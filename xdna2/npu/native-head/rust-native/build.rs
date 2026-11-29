use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=xrt_bridge.cpp");
    println!("cargo:rerun-if-changed=../file-stamp.hpp");
    println!("cargo:rerun-if-changed=../native_rgb_layout.h");
    println!("cargo:rerun-if-changed=../shared_input_layout.hpp");
    for key in ["PP_XRT_HEADERS", "PP_XRT_LIB", "CXX", "AR"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let headers = PathBuf::from(env::var_os("PP_XRT_HEADERS").expect("set PP_XRT_HEADERS"));
    let lib = PathBuf::from(env::var_os("PP_XRT_LIB").expect("set PP_XRT_LIB"));
    let object = out.join("xrt_bridge.o");
    assert!(
        Command::new(env::var_os("CXX").unwrap_or_else(|| "g++".into()))
            .args([
                "-std=c++20",
                "-O3",
                "-Wall",
                "-Wextra",
                "-fPIC",
                "-fvisibility=hidden",
                "-I"
            ])
            .arg(headers)
            .arg("-I../xrt-extra-headers")
            .args(["-c", "xrt_bridge.cpp", "-o"])
            .arg(&object)
            .status()
            .expect("C++ XRT bridge compiler")
            .success()
    );
    assert!(
        Command::new(env::var_os("AR").unwrap_or_else(|| "ar".into()))
            .arg("crs")
            .arg(out.join("libpp_xrt_bridge.a"))
            .arg(object)
            .status()
            .expect("XRT bridge archive")
            .success()
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static=pp_xrt_bridge");
    println!("cargo:rustc-link-lib=dylib:+verbatim=libxrt_coreutil.so.2");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
}
