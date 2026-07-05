# How to Create the GitHub Repository — Step by Step

This walks you from these files on your computer to a live GitHub repository the whole team can clone. Two routes: the easy website way, and the command-line way. Do whichever you're comfortable with.

---

## Before you start

- A GitHub account (github.com — free). If the team has an organisation, create the repo there instead of a personal account so everyone has access.
- These files (the `amr-benchmark` folder) downloaded and unzipped on your computer.

---

## Route 1 — The website way (easiest, no command line)

### Step 1 — Create the empty repo on GitHub
1. Go to github.com and log in.
2. Click the **+** in the top right → **New repository**.
3. Name it `amr-benchmark`.
4. Add a short description: "Open benchmark for AI recognition of Nigerian handwritten clinical records."
5. Choose **Private** for now (you can make it public later, when the paper is ready).
6. Do NOT tick "Add a README" — you already have one.
7. Click **Create repository**.

### Step 2 — Upload the files
1. On the new empty repo page, click **uploading an existing file** (the link in the middle).
2. Drag the entire contents of your `amr-benchmark` folder into the browser window.
3. Wait for them to upload.
4. At the bottom, write a commit message like "Initial repo scaffold" and click **Commit changes**.

Done. The repo is live.

### Step 3 — Add your team
1. Go to the repo → **Settings** → **Collaborators**.
2. Add each team member by their GitHub username. They can now clone and push.

---

## Route 2 — The command-line way (if you know git)

```bash
# from inside the amr-benchmark folder
git init
git add .
git commit -m "Initial repo scaffold"

# create the repo on github.com first (empty, no README), then:
git remote add origin https://github.com/<your-org>/amr-benchmark.git
git branch -M main
git push -u origin main
```

Then add collaborators under Settings -> Collaborators, as above.

---

## Step 4 — CRITICAL: protect your keys

Before anyone adds real API keys:
1. Confirm `.gitignore` contains `.env` (it does, in this scaffold).
2. Everyone copies `.env.example` to `.env` locally and puts their keys THERE.
3. The `.env` file is never committed — `.gitignore` blocks it automatically.

**Never paste a real API key into any file that gets committed.** If a key ever lands in the repo by accident, treat it as compromised: delete it from the provider's dashboard and generate a new one.

---

## Step 5 — How the team works in it

- Each member clones the repo: `git clone https://github.com/<your-org>/amr-benchmark.git`
- Each works on their piece (their notebook, their part of `src/`).
- To share work: `git add .` then `git commit -m "what you did"` then `git push`.
- To get others' updates: `git pull`.
- Agree the `config/` folder first and commit it before anyone runs a model — that's the shared foundation.

---

## What's already in this scaffold (you don't build these from scratch)

- `README.md` — the front page, explains the project and how to reproduce results.
- `STRUCTURE.md` — the annotated file tree.
- `config/` — the shared settings, the exact prompt, the model list (fill in versions).
- `src/` — working code: inference, evaluation (CER/WER), normalisation, stratification, stats.
- `requirements.txt`, `LICENSE`, `CITATION.cff`, `.gitignore`, `.env.example` — all ready.
- Empty folders for data, results, paper, poster — ready to fill as you go.

The `src/` code is real and runnable — it just needs API keys in `.env` and the corpus images. The notebooks (00–05) are where each member runs their piece; create them from the templates as you go, or start from the code in `src/`.
