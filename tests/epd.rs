use std::{fs, process::Command};

#[test]
fn epd_cli_covers_default_and_net_options() {
    let dir = std::env::temp_dir().join(format!("stardust-epd-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    // Qb7 is mate: the king on c6 protects the queen and covers b7.
    fs::write(dir.join("mate.epd"), "k7/8/1QK5/8/8/8/8/8 w - - bm Qb7;\n").unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_stardust")).current_dir(&dir).args(args).output().unwrap()
    };
    let default = run(&["epd", "--file", "mate.epd", "--movetime", "100", "--threads", "1"]);
    let classic = run(&[
        "epd",
        "--file",
        "mate.epd",
        "--movetime",
        "100",
        "--threads",
        "1",
        "--net",
        "classic",
    ]);
    let missing_file = run(&["epd"]);
    let missing_net = run(&[
        "epd",
        "--file",
        "mate.epd",
        "--movetime",
        "100",
        "--threads",
        "1",
        "--net",
        "missing.nnue",
    ]);
    fs::write(dir.join("short.epd"), "too few fields\n").unwrap();
    let short_line = run(&["epd", "--file", "short.epd", "--movetime", "100", "--threads", "1"]);
    fs::remove_file(dir.join("short.epd")).unwrap();
    fs::remove_file(dir.join("mate.epd")).unwrap();
    fs::remove_dir(dir).unwrap();

    for result in [default, classic] {
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        let stdout = String::from_utf8_lossy(&result.stdout);
        assert!(stdout.contains("solved 1 / 1"), "{stdout}");
        assert!(stdout.contains("PASS"), "{stdout}");
    }
    assert!(!missing_file.status.success());
    assert!(String::from_utf8_lossy(&missing_file.stderr).contains("file is required"));
    assert!(!missing_net.status.success());
    assert!(String::from_utf8_lossy(&missing_net.stderr).contains("missing.nnue"));
    assert!(short_line.status.success());
    let stdout = String::from_utf8_lossy(&short_line.stdout);
    assert!(stdout.contains("skipping line with fewer than 4 fields"), "{stdout}");
    assert!(stdout.contains("solved 0 / 0"), "{stdout}");
}
