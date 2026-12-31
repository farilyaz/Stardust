use std::process::Command;

#[test]
fn bench_uses_the_requested_evaluator() {
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_stardust")).arg("bench").args(args).output().unwrap()
    };
    let nodes = |args: &[&str]| {
        let result = run(args);
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        let stdout = String::from_utf8(result.stdout).unwrap();
        let fields: Vec<_> = stdout.split_whitespace().collect();
        assert_eq!(fields.len(), 4, "{stdout}");
        assert_eq!(fields[1], "nodes");
        assert_eq!(fields[3], "nps");
        assert!(fields[2].parse::<u64>().unwrap() > 0);
        fields[0].parse::<u64>().unwrap()
    };
    assert_ne!(nodes(&[]), nodes(&["--net", "classic"]));

    for args in [&["--net"][..], &["--net", "missing-bench-test.nnue"]] {
        let result = run(args);
        assert_eq!(result.status.code(), Some(1));
        assert!(result.stdout.is_empty());
        assert!(result.stderr.starts_with(b"error: "));
    }
}
