use std::process::{Command, Stdio};

fn run(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_stardust"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let text = |b: Vec<u8>| String::from_utf8(b).unwrap();
    (out.status.success(), text(out.stdout), text(out.stderr))
}

#[test]
fn help_knows_every_command() {
    let (ok, short, _) = run(&["--help"]);
    assert!(ok && short.lines().count() < 14, "{short}");
    let all = run(&["help", "all"]).1;
    for name in ["play", "analyze", "review", "check", "versus", "uci", "completions"] {
        assert!(all.contains(&format!("\n  {name} ")), "{name}");
        let (ok, one, _) = run(&["help", name]);
        assert!(ok && one.contains(&format!("stardust {name}")));
        assert_eq!(run(&[name, "--help"]).1, one);
    }
    assert!(run(&["help", "research"]).1.contains("train-nnue"));
}

#[test]
fn mistakes_are_explained() {
    let wrong = |args: &[&str], text: &str| {
        let (ok, _, err) = run(args);
        assert!(!ok && err.contains(text), "{args:?}: {err}");
    };
    wrong(&["analyse"], "did you mean analyze?");
    wrong(&["analyze", "--dept", "3"], "did you mean depth?");
    wrong(&["analyze", "--depth"], "needs a value");
    wrong(&["eval", "--moves", "e5"], "e5 is not a legal move there");
    wrong(&["versus", "./no-such-engine"], "there is no program");
    wrong(&["blame", "stray"], "expected --option value");
}

#[test]
fn positions_can_be_asked_about() {
    let (ok, out, _) = run(&["analyze", "--depth=5", "--json", "--moves", "1. f3 e5 2. g4"]);
    assert!(ok && out.contains("\"san\":\"Qh4#\"") && out.contains("\"mate\":-1"), "{out}");
    assert!(run(&["moves", "--json"]).1.contains("{\"uci\":\"e2e4\",\"san\":\"e4\"}"));
    assert!(run(&["show"]).1.contains("20 legal moves"));
    assert!(run(&["eval", "4k3/8/8/8/8/8/3Q4/4K3", "b", "-", "-", "0", "1"]).1.starts_with('+'));
}

#[test]
fn a_review_finds_the_blunder() {
    let file = std::env::temp_dir().join(format!("stardust-review-{}.pgn", std::process::id()));
    std::fs::write(&file, "[White \"A\"]\n[Black \"B\"]\n\n1. f3 e5 2. g4 Qh4# 0-1\n").unwrap();
    let (ok, out, _) = run(&["review", file.to_str().unwrap(), "--time", "0.1"]);
    std::fs::remove_file(file).unwrap();
    assert!(ok && out.contains("g4??") && out.contains("B: 0 mistakes, 0 blunders"), "{out}");
}

#[test]
fn this_build_is_fine() {
    let (ok, out, _) = run(&["check"]);
    assert!(ok && out.contains("this build is fine"), "{out}");
}
