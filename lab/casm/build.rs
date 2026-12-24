use std::process::Command;
fn main() {
    let out = std::env::var("OUT_DIR").unwrap(); let arm = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap() == "aarch64";
    let cc = std::env::var("CC").unwrap_or("cc".into()); let mut objs = vec![format!("{out}/k.o")];
    assert!(Command::new(&cc).args(["-O3", if arm { "-mcpu=native" } else { "-march=native" }, "-c", "kernels.c", "-o", &objs[0]]).status().unwrap().success());
    if arm { objs.push(format!("{out}/s.o")); assert!(Command::new(&cc).args(["-c", "kernels.S", "-o", &objs[1]]).status().unwrap().success()); }
    assert!(Command::new("ar").arg("rcs").arg(format!("{out}/libk.a")).args(&objs).status().unwrap().success());
    println!("cargo:rustc-link-search=native={out}\ncargo:rustc-link-lib=static=k\ncargo:rerun-if-changed=kernels.c\ncargo:rerun-if-changed=kernels.S");
}
