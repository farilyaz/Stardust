// Compiles Fathom, the Syzygy tablebase prober, when the `syzygy` feature is on.
// Also marks whether a trained move ranker ships in nets/.
fn main() {
    println!("cargo:rerun-if-changed=fathom");
    println!("cargo:rerun-if-changed=nets/stardust.rank");
    println!("cargo::rustc-check-cfg=cfg(builtin_ranker)");
    if std::path::Path::new("nets/stardust.rank").exists() {
        println!("cargo:rustc-cfg=builtin_ranker");
    }
    #[cfg(feature = "syzygy")]
    {
        let mut build = cc::Build::new();
        build.file("fathom/tbprobe.c").include("fathom").opt_level(3).warnings(false);
        if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
            build.flag("-mmacosx-version-min=11.0"); // the version Rust links for
        }
        if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
            build.flag("/std:c11").flag("/experimental:c11atomics");
        }
        build.compile("fathom");
    }
}
