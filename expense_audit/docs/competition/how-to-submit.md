# How to submit
## Deadline

| Timezone | Cutoff |
| 🇪🇺 CET (Central European Time) | Dec 10, 11:59 PM |
| 🌐 UTC | Dec 10, 10:59 PM |
| 🇺🇸 ET (New York) | Dec 10, 5:59 PM |
| 🇺🇸 PT (San Francisco) | Dec 10, 2:59 PM |
| 🇯🇵 JST (Tokyo) | Dec 11, 7:59 AM |
| 🇮🇳 IST (Mumbai) | Dec 11, 4:29 AM |

## Quick version

1. Download and run the **setup script** (see Set up below).
1. Install our **GitHub App** on both repos it creates. The script opens the install page for you.
1. Do the work in your **private repo** and push as you go. We log your pushed branches about every 30 minutes.
1. Before the cutoff, **push your final code to your public fork, with **`**competition/submission.yaml**`** and **`**competition/SUBMISSION.md**`** filled in** and `final_review: true` set. Publish your writeup, and make your HuggingFace model and datasets public if you are in a fine-tuning track. That’s your submission.
  - **Note: **if you’re working on multiple unrelated tracks, just work on them in different branches in the same repo and have `**competition/submission.yaml**`** in each of them.**
1. After the deadline we judge every submission.

## 1. Set up (once)

You need `git`. Download the setup script and run it. If the GitHub CLI (`gh`) is missing or not signed in, it installs it and signs you in, asking first:

```
curl -fsSL https://raw.githubusercontent.com/whitecircle/halo/competition/competition/setup.sh -o setup.sh
bash setup.sh
```

It shows what it will create and asks before doing anything. It:

- **forks Halo into your GitHub account** as a **public** repo. You need this fork to submit.
- creates a **private repo** with Halo’s history in your account
- clones the private repo to your machine on a branch `work`, with `base_commit` already filled in `competition/submission.yaml`. You can use any branch to get the work done. If you’re working on multiple tracks, you should work on them in different branches.
Then install our **GitHub App** on **both** repos. The script opens the install page with both already selected. It’s safe to run the script again.

On a team, **only the** **team lead** runs the setup, then adds teammates as collaborators on the private repo. See [[Teams]].

## 2. Work in your private repo

Work on any branch you like. Nobody but you, your teammates, and our App can see it, so nobody can copy your ideas mid-competition.

- **We log your code every 30 minutes.** Our App logs every pushed branch of your private repo, and once more at the cutoff. We use these logs to settle timing questions between participants, such as who had a method first. Your submission is your final code in your public fork; the logs are judged only if your public fork has nothing (see below).
- **Keep your private repo private until results are out.** Don’t change its visibility.
- **Until your final submission, pushing code to your public fork is optional.** The fork itself has to exist: you submit through it.

## 3. Your submission

Your submission is the code in your **public fork** at the cutoff:

- Before the cutoff, **push your final code, with **`**competition/submission.yaml**`** filled in, to your public fork.**
- It must match the latest code in your private repo. We compare it with our logs and flag a mismatch.
- Who had a method first is decided by our logs of your private repo, so commit and push your work there as you go.
- If you forget to push to your public fork, we judge the latest commit on any branch of your private repo, from our logs, but it gets **no writeup points**.
- If you’re working on multiple unrelated tracks, just work on them in different branches in the same repo 
### The manifest: `competition/submission.yaml`

Each submission has a short manifest that you fill in yourself:

| Field | What goes in it |
| track | The track ID, for example `opt-gemma` or `ft-gpt-oss` |
| what you changed / what did you work on | A short description |
| result | The result you got |
| reproduce command | One command that reproduces your result |
| `base_commit` | The Halo commit your work starts from. The setup script fills it in. |
| `writeup` | The public address of your writeup |
| `finetune.post / optimization.post` | Your post on X about the thing you were working on |
| `trajectories` | Your agent session files if you were using agents during the competition. |
| `builds_on` | Anyone else’s published work you reused. |

### What the bot does

- Every 30 minutes, and once more at the cutoff, it **logs every branch of your private repo** (up to the 50 most recently pushed), with the time it first saw each commit.
  - We do it to attribute ideas when people implement exactly the same modification.
- It doesn’t reply to your pushes. That’s normal.
- When the competition closes, it reads your final code and `competition/submission.yaml` from your public fork and compares them with the latest log of your private repo.
### What we check when judging

- Your work can be on any branch of your private repo that starts from `competition`.
- The App is installed on your **public fork** (for clarity, it was also installed on your private one as well).
- `base_commit` is the commit of Halo’s `competition` branch that your work starts from: 40 lowercase hex characters. It has to be a Halo commit, not one of your own.
- **No file over 10 MB.** A bigger file is left out of our App’s logs. Keep the files you change under 100 MB together, history included. Don’t commit checkpoints or datasets, just link to them.
- **No symlinks, no git submodules,** and no vendored repository with its own `.git` folder. Halo’s own `.claude/skills` and `.agents/skills` stay as they are.

## Your final submission

For the submission you want judged, before the cutoff:

1. **Fill in **`**competition/submission.yaml**` and `competition/SUBMISSION.md`: your track, what you changed, your result, and the rest of the fields. Set `final_review: true`.
1. **Publish your writeup** on your [[HuggingFace]] Space or on [[Lovable]]. It must be **open to anyone without signing in**. Put its address in `writeup`.
1. **Post on X** about your work, with a link to your writeup. It’s required on a post-training track: put the post’s address in `finetune.post`. On an optimization track it’s optional, and its address goes in `optimization.post`.
1. **Push your final code, with your **`**competition/submission.yaml**`** and **`**competition/SUBMISSION.md**`**, to your public fork.** If it doesn’t match the latest code in your private repo, we flag it.
1. **Make your HuggingFace model public.** Change its visibility in the model repo’s **Settings** on HuggingFace. Do the same for your datasets.
  1. Make it clear that this model and dataset are for the WhiteCircle Halo competition, with model being trained with [Halo](https://github.com/whitecircle/halo).
1. No commits after the deadline will be judged or taken into consideration no matter how better/worse they are.
You can update the writeup for any submission until the end of the competition.

### What goes in your writeup

A clean writeup with no ai slop is a big part of a strong submission. Cover:

1. **What you did and why.** For fine-tunes: the base model, the task, and why it matters.
1. **Method:** for example, which Halo method, the reward design, and key settings.
1. **Results:** before/after numbers, the benchmarks you chose and why, and any real applications you’ve already tried.
1. **How to reproduce:** your commands and configs.
1. **Third-party materials:** every model and dataset you used, with versions.
1. **Team lead:** `Team lead: @your-github-handle`. See [[Teams]] 
1. **Platforms used.** See below.

## Disclose the platforms you used

**Every writeup must have a “Platforms used” section.** List every platform the project ran on or used, and what you used it for. If you trained your model on Modal GPUs, say so: “Trained on Modal, 8×H100, about 6 hours.” The same goes for data generation, judging, rewards, hosting, and demos.

This is how partners see how their platforms were used, and it’s what each partner’s judges read. A platform you don’t disclose can’t count toward its partner track.

