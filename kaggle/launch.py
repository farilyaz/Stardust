"""Runs Stardust's training on Kaggle from your own machine, with the Kaggle CLI.

    python3 kaggle/launch.py data   FILE...      # upload positions as a private dataset
    python3 kaggle/launch.py gen    SEED...      # start one self-play notebook per seed (CPU)
    python3 kaggle/launch.py games  SEED...      # score a month of Lichess games with Stardust (CPU)
    python3 kaggle/launch.py leela N REPO FILE   # convert one Leela-scored binpack from Hugging Face (CPU)
    python3 kaggle/launch.py slopes SEED [HOURS] [NODES] [REF]  # which way each of the 41 search settings should go (CPU)
    python3 kaggle/launch.py train  [HOURS]      # train on the dataset and every finished
                                                 # self-play notebook (GPU)
    python3 kaggle/launch.py match TEST [BASE] [TC] [SEED]  # a search change by games: TEST vs BASE (its parent) under CCRL-like conditions, 40/60 (TC 40/900 is CCRL's own), SPRT (CPU)
                                                 # net=KERNEL:FILE plays TEST with a trained network, basenet= the same for BASE,
                                                 # test=Name=Value,... and base=... set UCI options
    python3 kaggle/launch.py stockfish REF [REF...] [vs sf_18@40/60 sf_19:3190@40/60]  # 50 games against each Stockfish (CPU); SETS=2212:10 before it for 20
    python3 kaggle/launch.py gauntlet REF      # its rating on CCRL's scale, from games against engines CCRL has rated (CPU)
    python3 kaggle/launch.py speed NAME [net=KERNEL] [depth=N,N] REF[=FILE]...  # how fast versions search on Kaggle's processor (CPU)
    python3 kaggle/launch.py moves NAME SPEC   # versions compared by the moves they pick, judged by a deep search (CPU; kaggle/moves.py)
    python3 kaggle/launch.py movetune NAME PARAMS [REF COUNT NODES JUDGE SEED]  # tune settings by picked moves (CPU; kaggle/movetune.py)
    python3 kaggle/launch.py losses REF KERNEL [KERNEL...]  # why games against Stockfish were lost, move by move (CPU)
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


def push(slug, title, nb, gpu, sources=(), kernels=()):
    folder = tempfile.mkdtemp()
    json.dump(nb, open(os.path.join(folder, "run.ipynb"), "w"))
    json.dump({"id": f"{USER}/{slug}", "title": title, "code_file": "run.ipynb",
               "language": "python", "kernel_type": "notebook", "is_private": True,
               "enable_gpu": gpu, "enable_internet": True,
               "dataset_sources": list(sources), "kernel_sources": list(kernels),
               "competition_sources": []},
              open(os.path.join(folder, "kernel-metadata.json"), "w"))
    print(kaggle("kernels", "push", "-p", folder))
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
elif what == "slopes":
    # slopes SEED [HOURS] [NODES] [REF]: which way each search setting should go (`pruning-slopes`, CPU).
    # Runs with different seeds add up: tools/pruning_step.py.
    seed, hours, nodes, ref = (sys.argv[2:] + ["11.3", "50000", "main"][len(sys.argv) - 3:])[:4]
    run = ("!curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q\n!git clone -q https://github.com/farilyaz/Stardust /tmp/sd\n"
           f"!cd /tmp/sd && git checkout -q {ref} && RUSTFLAGS='-C target-cpu=native' ~/.cargo/bin/cargo build --release -q --bin stardust"
           f" && ./target/release/stardust pruning-slopes --out /kaggle/working/slopes{seed}.txt --seed {seed} --hours {hours} --nodes {nodes} --threads 4"
           f" && cut -c1-200 /kaggle/working/slopes{seed}.txt")
    book = notebook("match.ipynb", {})
    push(f"stardust-slopes-{seed}", f"stardust-slopes-{seed}",
         {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": run}],
          "metadata": book["metadata"], "nbformat": 4, "nbformat_minor": 4}, gpu=False)
elif what == "speed":
    # speed NAME [net=KERNEL] [depth=N,N] REF[=FILE]...: how fast versions search on Kaggle's processor (kaggle/speed.py).
    # The files are networks in KERNEL's output; without one a version uses its own.
    name, rest = sys.argv[2], sys.argv[3:]
    kernel = next((a[4:] for a in rest if a.startswith("net=")), "")
    sides = [a if a.startswith("depth=") else a.replace("=", f"=/kaggle/input/{kernel}/") for a in rest if not a.startswith("net=")]
    code = open(os.path.join(HERE, "speed.py")).read()
    run = [f"open('/kaggle/working/speed.py', 'w').write({code!r})\n",
           "!curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q\n",
           f"!PATH=$HOME/.cargo/bin:$PATH python3 -u /kaggle/working/speed.py {' '.join(sides)} 2>&1 | tee /kaggle/working/speed.txt"]
    push(f"stardust-speed-{name}", f"stardust-speed-{name}",
         {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": "".join(run)}],
          "metadata": notebook("match.ipynb", {})["metadata"], "nbformat": 4, "nbformat_minor": 4},
         gpu=False, kernels=[f"{USER}/{kernel}"] if kernel else [])
elif what == "gauntlet":
    # A version's rating on CCRL's scale, from games against engines CCRL has rated (kaggle/gauntlet.py).
    ref = subprocess.run(["git", "rev-parse", "--short=8", f"{sys.argv[2]}^{{commit}}"], cwd=HERE, check=True, capture_output=True, text=True).stdout.strip()
    code = open(os.path.join(HERE, "gauntlet.py")).read()
    run = [f"open('/tmp/gauntlet.py', 'w').write({code!r})\n",
           "!curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q\n",
           f"!cd /tmp && PATH=$HOME/.cargo/bin:$PATH python3 -u gauntlet.py {ref} 11 2>&1\n"]
    push(f"stardust-gauntlet-{ref}", f"stardust-gauntlet-{ref}",
         {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": "".join(run)}],
          "metadata": notebook("match.ipynb", {})["metadata"], "nbformat": 4, "nbformat_minor": 4}, gpu=False)
elif what == "moves":
    name, spec = sys.argv[2], open(sys.argv[3]).read()
    code = open(os.path.join(HERE, "moves.py")).read()
    run = [f"open('/tmp/moves.py', 'w').write({code!r})\n", f"open('/tmp/spec.txt', 'w').write({spec!r})\n",
           "!curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q\n",
           "!cd /tmp && PATH=$HOME/.cargo/bin:$PATH python3 -u moves.py spec.txt 11 2>&1\n"]
    push(f"stardust-moves-{name}", f"stardust-moves-{name}",
         {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": "".join(run)}],
          "metadata": notebook("match.ipynb", {})["metadata"], "nbformat": 4, "nbformat_minor": 4}, gpu=False)
elif what == "movetune":
    name, spec = sys.argv[2], open(sys.argv[3]).read()
    given = sys.argv[4:]
    rest = " ".join(given + ["search-lab", "20000", "50000", "600000", "2"][len(given):])
    code = open(os.path.join(HERE, "movetune.py")).read()
    run = [f"open('/tmp/movetune.py', 'w').write({code!r})\n", f"open('/tmp/params.txt', 'w').write({spec!r})\n",
           "!curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q\n",
           f"!cd /tmp && PATH=$HOME/.cargo/bin:$PATH python3 -u movetune.py params.txt {rest} 11 2>&1\n"]
    push(f"stardust-movetune-{name}", f"stardust-movetune-{name}",
         {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": "".join(run)}],
          "metadata": notebook("match.ipynb", {})["metadata"], "nbformat": 4, "nbformat_minor": 4}, gpu=False)
elif what == "match":
    # One search change judged by games: TEST against BASE (default TEST's parent) at TC.
    named = {k: v for k, v in (a.split("=", 1) for a in sys.argv[2:] if a.startswith(("net=", "basenet=", "test=", "base=")))}
    argv = [a for a in sys.argv if not a.startswith(("net=", "basenet=", "test=", "base="))]
    test = argv[2]
    base = argv[3] if len(argv) > 3 else f"{test}~1"
    tc = argv[4] if len(argv) > 4 else "40/60"
    # Where in the book to start: a repeat of a match needs other openings.
    seed = int(argv[5]) if len(argv) > 5 else 1
    sha = lambda ref: subprocess.run(["git", "rev-parse", "--short=8", ref], cwd=HERE, check=True,
                                     capture_output=True, text=True).stdout.strip()
    t, b = sha(test), sha(base)
    slug = f"stardust-match-{t}-{b}-{tc.replace('+', 'p').replace('.', '').replace('/', 'in')}"
    if seed != 1:
        slug += f"-s{seed}"
    # Matches named -v used the lopsided book, 64 MB and a clock with increment.
    slug += "-ccrl"
    settings = {"TEST": t, "BASE": b, "TC": tc, "SEED": seed}
    kernels = []
    if named:
        kernel, _, file = named.get("net", "").partition(":")
        settings.update(TEST_NET=file, TEST_OPTIONS=named.get("test", ""), BASE_OPTIONS=named.get("base", ""))
        kernels = [f"{USER}/{kernel}"] if kernel else []
        kernel, _, file = named.get("basenet", "").partition(":")
        settings.update(BASE_NET=file)
        kernels = sorted({*kernels, *([f"{USER}/{kernel}"] if kernel else [])})
        # The same commits with other networks or options are another match.
        slug += "-" + hashlib.sha1(repr(sorted(named.items())).encode()).hexdigest()[:5]
    push(slug, slug, notebook("match.ipynb", settings), gpu=False, kernels=kernels)
elif what == "stockfish":
    args = sys.argv[2:]
    cut = args.index("vs") if "vs" in args else len(args)
    opponents = args[cut + 1:] or ["sf_19@40/60"]
    refs = [subprocess.run(["git", "rev-parse", "--short=8", r], cwd=HERE, check=True, capture_output=True,
                           text=True).stdout.strip() for r in args[:cut] or ["origin/main"]]
    names = [o.split("@")[0].replace("_", "").replace(":", "-") for o in opponents] + ["ccrl"]
    slug = "-".join(["stardust", "stockfish", *refs, *names])
    settings = {"REFS": " ".join(refs), "OPPONENTS": " ".join(opponents)}
    if "SETS" in os.environ:  # e.g. SETS=2212:10 for 20 games, 10 openings with both colours
        settings["SETS"] = os.environ["SETS"]
    if "OPTIONS" in os.environ:  # one big game at a time: OPTIONS=Threads=4,Hash=8192 SPLIT=1 SETS=2217:1
        settings.update(OPTIONS=os.environ["OPTIONS"])
        slug += "-big"
    if "SPLIT" in os.environ:  # a log in game order for every set, and a name of its own
        settings["SPLIT"] = int(os.environ["SPLIT"])
        slug += "-logs"
    push(slug, slug, notebook("stockfish.ipynb", settings), gpu=False)
elif what == "losses":
    # Why games were lost: the finished Stockfish matches named, move by move. GAMES=2 for a trial.
    ref = subprocess.run(["git", "rev-parse", "--short=8", sys.argv[2]], cwd=HERE, check=True, capture_output=True, text=True).stdout.strip()
    trial = int(os.environ.get("GAMES", 0))
    slug = f"stardust-losses-{ref}" + ("-trial" if trial else "")
    push(slug, slug, notebook("losses.ipynb", {"REF": ref, "GAMES": trial}), gpu=False, kernels=[f"{USER}/{k}" for k in sys.argv[3:]])
elif what == "train":
    # Continues the installed network on all the data so far.
    hours = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    check_quota(hours)
    push("stardust-train", "stardust-train", notebook("train.ipynb", {"HOURS": hours}), gpu=True,
         sources=[DATASET], kernels=[k for k in mine("stardust-gen-") + mine("stardust-games-") + mine("stardust-leela-") if "COMPLETE" in kaggle("kernels", "status", k)])
else:
    for k in mine("stardust-"):
        print(k, kaggle("kernels", "status", k).strip().split(" has status ")[-1])
