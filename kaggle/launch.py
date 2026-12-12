"""Runs Stardust's training on Kaggle from your own machine, with the Kaggle CLI.

    python3 kaggle/launch.py data   FILE...      # upload positions as a private dataset
    python3 kaggle/launch.py gen    SEED...      # start one self-play notebook per seed (CPU)
    python3 kaggle/launch.py games  SEED...      # score a month of Lichess games with Stardust (CPU)
    python3 kaggle/launch.py tune                # retune the 41 search settings (CPU)
    python3 kaggle/launch.py ranker [SEED...]    # label moves and train the move ranker
    python3 kaggle/launch.py worth  [SEED...]    # deep-search labels, then the search-worthiness model
    python3 kaggle/launch.py train  [HOURS]      # train on the dataset and every finished
                                                 # self-play notebook (GPU)
    python3 kaggle/launch.py status              # what is running

Needs the Kaggle CLI signed in (kaggle auth login, or a token in ~/.kaggle) and a phone-verified account
(for internet and GPUs). Everything it makes is private.
"""
import json, os, shutil, subprocess, sys, tempfile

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


what = sys.argv[1] if len(sys.argv) > 1 else "status"
if what == "data":
    folder = tempfile.mkdtemp()
    for f in sys.argv[2:]:
        os.link(f, os.path.join(folder, os.path.basename(f)))
    json.dump({"title": "stardust-positions", "id": DATASET, "licenses": [{"name": "CC0-1.0"}]},
              open(os.path.join(folder, "dataset-metadata.json"), "w"))
    try:
        kaggle("datasets", "status", DATASET)
        print(kaggle("datasets", "version", "-p", folder, "-m", "More positions", "-r", "skip"))
    except subprocess.CalledProcessError:
        print(kaggle("datasets", "create", "-p", folder, "-r", "skip"))
    shutil.rmtree(folder)
elif what == "gen":
    for seed in sys.argv[2:]:
        push(f"stardust-gen-{seed}", f"stardust-gen-{seed}",
             notebook("generate.ipynb", {"SEED": int(seed)}), gpu=False)
elif what == "games":
    for seed in sys.argv[2:] or ["1"]:
        push(f"stardust-games-{seed}", f"stardust-games-{seed}",
             notebook("games.ipynb", {"SEED": int(seed)}), gpu=False)
elif what == "tune":
    push("stardust-tune", "stardust-tune", notebook("tune.ipynb", {}), gpu=False)
elif what == "worth":
    for seed in sys.argv[2:] or ["1"]:
        push(f"stardust-worth-{seed}", f"stardust-worth-{seed}",
             notebook("worth.ipynb", {"SEED": int(seed)}), gpu=False)
elif what == "ranker":
    for seed in sys.argv[2:] or ["1"]:
        push(f"stardust-ranker-{seed}", f"stardust-ranker-{seed}",
             notebook("ranker.ipynb", {"SEED": int(seed)}), gpu=False)
elif what == "train":
    # Continues the installed network on all the data so far.
    hours = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    push("stardust-train", "stardust-train", notebook("train.ipynb", {"HOURS": hours}), gpu=True,
         sources=[DATASET], kernels=[k for k in mine("stardust-gen-") + mine("stardust-games-") if "COMPLETE" in kaggle("kernels", "status", k)])
else:
    for k in mine("stardust-"):
        print(k, kaggle("kernels", "status", k).strip().split(" has status ")[-1])
