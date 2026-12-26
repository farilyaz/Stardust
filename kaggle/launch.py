"""Runs Stardust's training on Kaggle from your own machine, with the Kaggle CLI.

    python3 kaggle/launch.py data   FILE...      # upload positions as a private dataset
    python3 kaggle/launch.py gen    SEED...      # start one self-play notebook per seed (CPU)
    python3 kaggle/launch.py games  SEED...      # score a month of Lichess games with Stardust (CPU)
    python3 kaggle/launch.py leela N REPO FILE   # convert one Leela-scored binpack from Hugging Face (CPU)
    python3 kaggle/launch.py nova [HOURS] [ROUND] # train Nova on Leela months; round 2+ continues the last round (GPU)
    python3 kaggle/launch.py v3 [HOURS] [ROUND]   # the fast 1024 net on Leela data, 5-10 hour checked rounds (GPU)
    python3 kaggle/launch.py shapes [N] [SHAPE...]  # which network shape learns most from the same positions? (GPU)
    python3 kaggle/launch.py doubletake [HOURS] [ROUND]  # the second look of DOUBLETAKE.md over the installed net (GPU)
    python3 kaggle/launch.py tune                # retune the 41 search settings (CPU)
    python3 kaggle/launch.py worth  [SEED...]    # move-pruner labels: every legal move judged by a depth-16 search (CPU)
    python3 kaggle/launch.py harvest [SEED...]   # the same, named stardust-harvest-SEED: only these feed rounds
    python3 kaggle/launch.py worth-round N       # label, train, screen and play round N against round N-1 (CPU)
    python3 kaggle/launch.py worth-data FILE...  # upload search-worthiness labels made elsewhere
    python3 kaggle/launch.py worth-train         # train on every label so far, then screen thresholds
                                                 # and play the best at 60+0.6 (CPU)
    python3 kaggle/launch.py train  [HOURS]      # train on the dataset and every finished
                                                 # self-play notebook (GPU)
    python3 kaggle/launch.py match TEST [BASE] [TC] [SEED]  # a search change by games: TEST vs BASE (its parent), 60+0.6, SPRT (CPU)
                                                 # net=KERNEL:FILE plays TEST with a trained network,
                                                 # test=Name=Value,... and base=... set UCI options
    python3 kaggle/launch.py stockfish REF [REF...] [vs sf_18@20+0.2 sf_19:3190@60+0.6]  # 50 games against each Stockfish (CPU)
    python3 kaggle/launch.py status              # what is running

Needs the Kaggle CLI signed in (kaggle auth login, or a token in ~/.kaggle) and a phone-verified account
(for internet and GPUs). Everything it makes is private.
"""
import hashlib, json, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
def kaggle(*args):
    print("kaggle", *args, flush=True)
    return subprocess.run(["kaggle", *args], check=True, text=True, capture_output=True).stdout


def username():
    legacy = os.path.expanduser("~/.kaggle/kaggle.json")
    if os.path.exists(legacy):
        return json.load(open(legacy))["username"]
    for line in kaggle("config", "view").splitlines():
        if "username" in line:
            return line.split(":", 1)[1].strip()
    sys.exit("not signed in: run  kaggle auth login")


USER = username()
DATASET = f"{USER}/stardust-positions"
WORTH_DATA = f"{USER}/stardust-worth-labels"


def notebook(name, settings):
    """The repository's notebook with the first cell's settings replaced."""
    nb = json.load(open(os.path.join(HERE, name)))
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        lines = "".join(cell["source"]).split("\n")
        if not any(l.split("=")[0].strip() in settings for l in lines if "=" in l):
            continue
        for i, l in enumerate(lines):
            key = l.split("=")[0].strip()
            if "=" in l and key in settings:
                lines[i] = f"{key} = {settings[key]!r}"
        cell["source"] = "\n".join(lines)
        break
    return nb


def push(slug, title, nb, gpu, sources=(), kernels=(), accelerator=None):
    folder = tempfile.mkdtemp()
    json.dump(nb, open(os.path.join(folder, "run.ipynb"), "w"))
    json.dump({"id": f"{USER}/{slug}", "title": title, "code_file": "run.ipynb",
               "language": "python", "kernel_type": "notebook", "is_private": True,
               "enable_gpu": gpu, "enable_tpu": bool(accelerator), "enable_internet": True,
               "dataset_sources": list(sources), "kernel_sources": list(kernels),
               "competition_sources": []},
              open(os.path.join(folder, "kernel-metadata.json"), "w"))
    print(kaggle("kernels", "push", "-p", folder, *(["--accelerator", accelerator] if accelerator else [])))
    shutil.rmtree(folder)


def mine(prefix):
    out = kaggle("kernels", "list", "--mine", "--csv", "--page-size", "100")
    return [l.split(",")[0] for l in out.splitlines()[1:] if l.split(",")[0].split("/")[-1].startswith(prefix)]


def check_quota(hours):
    """Stops a GPU run that this week's quota would cut off before it finishes."""
    left = next((float(l.split()[2].rstrip("h")) for l in kaggle("quota").splitlines() if l.startswith("GPU")), None)
    # Building, downloading and the final check take about half an hour more.
    if left is not None and hours + 0.5 > left:
        sys.exit(f"only {left} GPU hours left this week: a {hours} h run would be cut off")


what = sys.argv[1] if len(sys.argv) > 1 else "status"
def upload(dataset, files):
    folder = tempfile.mkdtemp()
    for f in files:
        shutil.copy(f, os.path.join(folder, os.path.basename(f)))
    json.dump({"title": dataset.split("/")[1], "id": dataset, "licenses": [{"name": "CC0-1.0"}]},
              open(os.path.join(folder, "dataset-metadata.json"), "w"))
    try:
        kaggle("datasets", "status", dataset)
        print(kaggle("datasets", "version", "-p", folder, "-m", "More data", "-r", "skip"))
    except subprocess.CalledProcessError:
        print(kaggle("datasets", "create", "-p", folder, "-r", "skip"))
    shutil.rmtree(folder)


def exists(dataset):
    try:
        kaggle("datasets", "status", dataset)
        return True
    except subprocess.CalledProcessError:
        return False


if what == "data":
    upload(DATASET, sys.argv[2:])
elif what == "worth-data":
    # Every file must be named worth-*.bin; a new version replaces the old files.
    upload(WORTH_DATA, sys.argv[2:])
elif what == "gen":
    for seed in sys.argv[2:]:
        push(f"stardust-gen-{seed}", f"stardust-gen-{seed}",
             notebook("generate.ipynb", {"SEED": int(seed)}), gpu=False)
elif what == "games":
    for seed in sys.argv[2:] or ["1"]:
        push(f"stardust-games-{seed}", f"stardust-games-{seed}",
             notebook("games.ipynb", {"SEED": int(seed)}), gpu=False)
elif what == "leela":
    n, repo, file = int(sys.argv[2]), sys.argv[3], sys.argv[4]
    push(f"stardust-leela-{n}", f"stardust-leela-{n}",
         notebook("leela.ipynb", {"N": n, "REPO": repo, "FILE": file}), gpu=False)
elif what == "nova":
    # nova HOURS ROUND [FROM]: round r continues round FROM's network (default r-1).
    # Keep runs to 2-3 hours and check each before the next.
    hours = float(sys.argv[2]) if len(sys.argv) > 2 else 3
    r = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    src = int(sys.argv[4]) if len(sys.argv) > 4 else r - 1
    slug = lambda r: "stardust-nova-train" + ("" if r == 1 else f"-{r}")
    settings = {"HOURS": hours}
    if r > 1:
        settings.update(MONTHS="apr jun feb mar may jan", KEEP=4, LR=0.0004, CONVERTERS=3)
    check_quota(hours)
    push(slug(r), slug(r), notebook("nova.ipynb", settings), gpu=True,
         kernels=[f"{USER}/{slug(src)}"] if r > 1 else [])
elif what == "shapes":
    # shapes [N] [SHAPE...]: train network shapes on the same positions and compare their loss (GPU).
    r = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    check_quota(4)
    push(f"stardust-shapes-{r}", f"stardust-shapes-{r}",
         notebook("shapes.ipynb", {"SHAPES": sys.argv[3:]} if len(sys.argv) > 3 else {}), gpu=True)
elif what == "v3":
    # v3 HOURS ROUND [FROM]: the fast 1024 network (SDNNUE03) on Leela data, in checked chunks.
    # Round 1 continues the installed network; round r continues round FROM's (default r-1).
    # Add "threats" to train the same round with threat inputs (branch `threats`), from
    # the plain round FROM's network: the two runs differ only in the threat table.
    threats = "threats" in sys.argv
    hard = "hard" in sys.argv  # hard-example weighting; its own line of kernels, stardust-v3h-train-N
    argv = [a for a in sys.argv if a not in ("threats", "hard")]
    hours = float(argv[2]) if len(argv) > 2 else 3
    r = int(argv[3]) if len(argv) > 3 else 1
    src = int(argv[4]) if len(argv) > 4 else r - 1
    slug = lambda r, t=False, hd=False: f"stardust-v3{'t' if t else ''}{'h' if hd else ''}-train-{r}"
    settings = {"HOURS": hours, "ARCH": "v3", "LR": 0.0003}
    if threats:
        settings.update(BRANCH="threats", THREATS=True)
    if hard:
        settings.update(HARD=1.0)
    if r > 1:
        settings.update(MONTHS=["apr jun", "feb mar", "may jan"][r % 3], KEEP=4)
    if hours > 4:
        # Long rounds see more data: four months, converted three at a time.
        settings.update(MONTHS=["apr jun feb mar", "feb mar may jan", "may jan apr jun"][r % 3], CONVERTERS=3)
    # A threats round after round 2 continues the threats line, so its table keeps training.
    src_slug = slug(src, threats and src >= 2)
    check_quota(hours)
    push(slug(r, threats, hard), slug(r, threats, hard), notebook("nova.ipynb", settings), gpu=True,
         kernels=[f"{USER}/{src_slug}"] if r > 1 else [])
elif what == "doubletake":
    # The glance is the installed network, untouched; only the second look is trained.
    # Round r continues round r-1. Runs from the branch `doubletake`.
    hours = float(sys.argv[2]) if len(sys.argv) > 2 else 2
    r = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    slug = lambda r: f"stardust-doubletake-train-{r}"
    odd = "odd" in sys.argv  # a quarter of the training is stardust-stray-1's odd positions
    settings = {"HOURS": hours, "ARCH": "doubletake", "FREEZE": True, "BRANCH": "lab", "KEEP": 4,
                "EXTRA_SHARE": 0.25 if odd else 0,
                "LR": 0.001 if r == 1 else 0.0005, "MONTHS": ["apr jun", "feb mar", "may jan"][r % 3]}
    check_quota(hours)
    push(slug(r), slug(r), notebook("nova.ipynb", settings), gpu=True,
         kernels=([f"{USER}/{slug(r - 1)}"] if r > 1 else []) + ([f"{USER}/stardust-stray-1"] if odd else []))
elif what == "rehearse":
    # rehearse: scripts/rehearse-three.sh, before paying for a GPU (CPU)
    run = "!curl -sSfL https://raw.githubusercontent.com/farilyaz/Stardust/lab/scripts/rehearse-three.sh -o /tmp/r.sh; bash /tmp/r.sh"
    push("stardust-rehearse", "stardust-rehearse",
         {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": run}],
          "metadata": notebook("stray.ipynb", {})["metadata"], "nbformat": 4, "nbformat_minor": 4}, gpu=False)
elif what == "gpu-check":
    # gpu-check: a minute of each of the three trainings on a GPU, with the lab's data (a few minutes of quota)
    run = """import glob, os, subprocess, time
subprocess.run("git clone -q --depth 1 -b lab https://github.com/farilyaz/Stardust /tmp/sd; nvidia-smi -L; mkdir -p /tmp/o", shell=True)
data = max(glob.glob("/kaggle/input/**/*.bin", recursive=True), key=os.path.getsize)
subprocess.run(f"head -c 64000000 {data} > /tmp/o/a.bin; tail -c 6400000 {data} > /tmp/o/odd", shell=True)
ONLY = "ALL"
for name, opts in [("mentor256", "--arch mentor --hidden 256 --batch 4096 --lr 0.001"), ("mentor128", "--arch mentor --hidden 128 --batch 8192 --lr 0.001"),
                   ("doubletake", "--arch doubletake --hidden 1024 --init nets/doubletake.nnue --lr 0.0005"),
                   ("basic", "--hidden 1024 --init nets/stardust.nnue --lr 0.0005")]:
    if ONLY != "ALL" and ONLY not in name:
        continue
    r = subprocess.run(f"timeout 150 python3 kaggle/train_gpu.py --watch /tmp/o/a.bin --epoch-positions 200000 --patience 1000 --extra /tmp/o/odd --extra-share 0.1 --hours 0.008 --out /tmp/o/{name} {opts}", shell=True, cwd="/tmp/sd", capture_output=True, text=True)
    print("==", name, "exit", r.returncode, "\\n".join((r.stdout + r.stderr).splitlines()[-4:]), flush=True)
""".replace('ONLY = "ALL"', f'ONLY = "{sys.argv[2] if len(sys.argv) > 2 else "ALL"}"')
    push("stardust-gpu-check", "stardust-gpu-check",
         {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": run}],
          "metadata": notebook("stray.ipynb", {})["metadata"], "nbformat": 4, "nbformat_minor": 4}, gpu=True,
         kernels=[f"{USER}/stardust-lab-data"])
elif what == "speed":
    # speed REF...: C and assembly against Rust, then engines by nodes per second (lab/casm/run.sh, CPU)
    run = ("!curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q\n!git clone -q -b lab https://github.com/farilyaz/Stardust /tmp/sd\n"
           "!cd /tmp/sd && PATH=~/.cargo/bin:$PATH bash lab/casm/run.sh " + " ".join(sys.argv[2:]) + " 2>&1 | tee /kaggle/working/results.txt")
    push("stardust-speed", "stardust-speed",
         {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": run}],
          "metadata": notebook("stray.ipynb", {})["metadata"], "nbformat": 4, "nbformat_minor": 4}, gpu=False)
elif what == "mentor-check":
    # Does the engine (branch mentor) compute what the trainer's Mentor computes? (lab/check_mentor.py, CPU)
    run = ("!curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q\n!git clone -q -b lab https://github.com/farilyaz/Stardust /tmp/sd\n"
           "!git clone -q -b mentor https://github.com/farilyaz/Stardust /tmp/me && cd /tmp/me && RUSTFLAGS='-C target-cpu=native' ~/.cargo/bin/cargo build --release -q --bin stardust\n"
           "!cd /tmp/sd && python3 lab/check_mentor.py /tmp/me/target/release/stardust lab/positions.txt 2>&1 | tee /kaggle/working/results.txt")
    push("stardust-mentor-check", "stardust-mentor-check",
         {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": run}],
          "metadata": notebook("stray.ipynb", {})["metadata"], "nbformat": 4, "nbformat_minor": 4}, gpu=False)
elif what == "stray":
    # stray SEED [HOURS] [tpu]: odd positions scored by Stardust (CPU, or the TPU machine's processor)
    seed, tpu = int(sys.argv[2]), "tpu" in sys.argv
    hours = float(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "tpu" else 8
    push(f"stardust-stray-{seed}", f"stardust-stray-{seed}", notebook("stray.ipynb", {"SEED": seed, "HOURS": hours}),
         gpu=False, accelerator="TpuV5E8" if tpu else None)
elif what == "lab":
    # lab N [POSITIONS_IN_MILLIONS] [EPOCHS] [MODELS] [prepare]: small architectures on equal terms (GPU).
    n, million = int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 5
    settings = {"POSITIONS": int(million * 1e6), "MEGABYTES": int(20 + 16 * million)}
    if len(sys.argv) > 4:
        settings["EPOCHS"] = float(sys.argv[4])
    if len(sys.argv) > 5 and sys.argv[5] != "prepare":
        settings["MODELS"] = sys.argv[5]
    # `prepare` makes the data on a CPU; the GPU run N then takes it from stardust-lab-data.
    if "prepare" in sys.argv:
        push("stardust-lab-data", "stardust-lab-data", notebook("lab.ipynb", dict(settings, PREPARE=True)), gpu=False)
    else:
        push(f"stardust-lab-{n}", f"stardust-lab-{n}", notebook("lab.ipynb", settings), gpu=True,
             kernels=[f"{USER}/stardust-lab-data"])
elif what == "tune":
    # tune [KERNEL]: tune for the network in that notebook's output (nova-1024.nnue or v3-1024.nnue,
    # e.g. stardust-v3-train-2)
    src = sys.argv[2] if len(sys.argv) > 2 else ""
    push("stardust-tune" + ("-nova" if src else ""), "stardust-tune" + ("-nova" if src else ""),
         notebook("tune.ipynb", {}), gpu=False, kernels=[f"{USER}/{src}"] if src else [])
elif what == "worth":
    for seed in sys.argv[2:] or ["1"]:
        push(f"stardust-worth-{seed}", f"stardust-worth-{seed}",
             notebook("worth.ipynb", {"SEED": int(seed)}), gpu=False)
elif what == "harvest":
    # The newest finished round is attached, so its champion pruner plays the games.
    done = lambda k: "COMPLETE" in kaggle("kernels", "status", k)
    rounds = sorted((k for k in mine("stardust-worth-round-") if done(k)), key=lambda k: int(k.rsplit("-", 1)[1]))
    for seed in sys.argv[2:] or ["1"]:
        push(f"stardust-harvest-{seed}", f"stardust-harvest-{seed}",
             notebook("worth.ipynb", {"SEED": int(seed), "DECIDE": 4}), gpu=False, kernels=rounds[-1:])
elif what == "worth-round":
    # Round N: the last round (its champion and labels) and every finished harvest.
    n = int(sys.argv[2])
    done = lambda k: "COMPLETE" in kaggle("kernels", "status", k)
    kernels = [k for k in mine("stardust-harvest-") if done(k)]
    rounds = [k for k in mine("stardust-worth-round-") if int(k.rsplit("-", 1)[1]) < n and done(k)]
    push(f"stardust-worth-round-{n}", f"stardust-worth-round-{n}",
         notebook("worth-round.ipynb", {"ROUND": n}), gpu=False, kernels=kernels + rounds)
elif what == "match":
    # One search change judged by games: TEST against BASE (default TEST's parent) at TC.
    named = {k: v for k, v in (a.split("=", 1) for a in sys.argv[2:] if a.startswith(("net=", "test=", "base=")))}
    argv = [a for a in sys.argv if not a.startswith(("net=", "test=", "base="))]
    test = argv[2]
    base = argv[3] if len(argv) > 3 else f"{test}~1"
    tc = argv[4] if len(argv) > 4 else "60+0.6"
    # Where in books/varied.txt to start: a repeat of a match needs other openings.
    seed = int(argv[5]) if len(argv) > 5 else 1
    sha = lambda ref: subprocess.run(["git", "rev-parse", "--short=8", ref], cwd=HERE, check=True,
                                     capture_output=True, text=True).stdout.strip()
    t, b = sha(test), sha(base)
    slug = f"stardust-match-{t}-{b}-{tc.replace('+', 'p').replace('.', '')}"
    if seed != 1:
        slug += f"-s{seed}"
    # Older matches of the same pair used the built-in book of 50 lines.
    slug += "-v"
    settings = {"TEST": t, "BASE": b, "TC": tc, "SEED": seed}
    kernels = []
    if named:
        kernel, _, file = named.get("net", "").partition(":")
        settings.update(TEST_NET=file, TEST_OPTIONS=named.get("test", ""), BASE_OPTIONS=named.get("base", ""))
        kernels = [f"{USER}/{kernel}"] if kernel else []
        # The same commits with other networks or options are another match.
        slug += "-" + hashlib.sha1(repr(sorted(named.items())).encode()).hexdigest()[:5]
    push(slug, slug, notebook("match.ipynb", settings), gpu=False, kernels=kernels)
elif what == "stockfish":
    args = sys.argv[2:]
    cut = args.index("vs") if "vs" in args else len(args)
    opponents = args[cut + 1:] or ["sf_19@20+0.2"]
    refs = [subprocess.run(["git", "rev-parse", "--short=8", r], cwd=HERE, check=True, capture_output=True,
                           text=True).stdout.strip() for r in args[:cut] or ["origin/main"]]
    names = [o.split("@")[0].replace("_", "").replace(":", "-") for o in opponents]
    slug = "-".join(["stardust", "stockfish", *refs, *names])
    push(slug, slug, notebook("stockfish.ipynb", {"REFS": " ".join(refs), "OPPONENTS": " ".join(opponents)}), gpu=False)
elif what == "worth-train":
    # One model from the labels of every finished worth notebook.
    done = [k for k in mine("stardust-worth-") if not k.endswith("-train") and "COMPLETE" in kaggle("kernels", "status", k)]
    push("stardust-worth-train", "stardust-worth-train", notebook("worth-train.ipynb", {}), gpu=False,
         sources=[WORTH_DATA] if exists(WORTH_DATA) else [], kernels=done)
elif what == "train":
    # Continues the installed network on all the data so far.
    hours = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    check_quota(hours)
    push("stardust-train", "stardust-train", notebook("train.ipynb", {"HOURS": hours}), gpu=True,
         sources=[DATASET], kernels=[k for k in mine("stardust-gen-") + mine("stardust-games-") + mine("stardust-leela-") if "COMPLETE" in kaggle("kernels", "status", k)])
else:
    for k in mine("stardust-"):
        print(k, kaggle("kernels", "status", k).strip().split(" has status ")[-1])
