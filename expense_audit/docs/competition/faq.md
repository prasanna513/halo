# FAQ
**When’s the deadline?**
**December 10, 11:59 PM CET.** See [[How to submit]].

**When are the winners announced?**
**December 18**, after we rerun and judge every submission (Dec 11–17).

**Is it free?**
Yes. Taking part costs nothing, and you get free credits from our partners.

**Do I need my own GPUs?**
No. Halo only runs on Hopper or Blackwell GPUs (H100, H200, B200, B300, RTX 6000 PRO), which most people don’t have locally. Run on [[Modal]] or [[HuggingFace]] with your credits. See [[Compute]].

**How do I run Halo?**
`pip install whitehalo==1.3.0` (the stable release; use only this version), then `whitehalo doctor` and `whitehalo setup` on a machine with Hopper or Blackwell GPUs, for example inside a Modal or HuggingFace Jobs container. See Getting started on the main page of this guide.

**Does AWS give me GPUs or credits?**
No. AWS provides the GPUs **we** use to rerun and evaluate submissions. They aren’t available to participants.

**Can I use AI coding agents?**
Yes! AI agents and elaborate harnesses are allowed and welcome, and your credits cover two of them: **OpenAI credits work for Codex**, and **Mistral credits work for Mistral Vibe**. See [[OpenAI]] and [[Mistral]]. Some tracks judge how you worked with agents, so attach your trajectories (see [[How to submit]]).

**Do I need a separate project for the best-use tracks?**
No. Use partner platforms inside your optimization or post-training project, list them when you submit, and disclose them in your writeup’s Platforms used section (see [[How to submit]]). See [[Best-use]].

**Can I enter several tracks?**
Yes, as many as you like. One project can compete for its main track and several best-use prizes at once.

**Can I use work I’ve already done?**
Yes, as long as your submission uses Halo, plus the partner’s platform for best-use tracks.

**Does my final submission have to be open source?**
Yes. Public code and a public writeup are strict conditions for a prize. By your final submission, push your code to your public fork and make your HuggingFace model and datasets public. See [[How to submit]].

**Who owns what I build?**
You do. By entering, you let White Circle and the track’s partner rerun your submission and publish the results. See [[How to submit]]. Note that trained models inherit their base licenses and are not affected by us.

**Can I compete in a team?**
Yes, with up to 4 people, all of whom must be accepted participants. Your team is your private repo’s collaborators on GitHub. See [[Teams]].

**Which of my submissions is judged?**
Your final code in your public fork at the cutoff, with `competition/submission.yaml` and `competition/SUBMISSION.md` filled in and `final_review: true`. If your public fork has nothing, the latest commit in your private repo is judged, with no writeup points. See [[How to submit]].

**Are there limits on submissions?**
Yes: no file over 10 MB, and the files you change stay under 100 MB together, history included. Link to checkpoints and datasets instead of committing them. No symlinks (Halo’s own `.claude/skills` and `.agents/skills` stay as they are) and no git submodules.

**What if I commit after the deadline?**
It doesn’t count. We check for commits after Dec 10, 11:59 PM CET, on GitHub and on HuggingFace.

**Can I spend credits on anything?**
Credits are for work on the competition tracks. Inside the tracks, spend them however you like. Budgeting is up to you.

**What happens if a submission tries to manipulate the reviewer agents?**
It’s discarded automatically, and the participant is disqualified, removed from all partner services, and reported. There’s no appeal.

**I didn’t give my GitHub username on Luma.**
Reach out in `#support` with your name, your Luma email, and your GitHub username. We use it to match you to your team.

**I work at a partner company. Can I enter?**
Yes, but not in tracks your own company organizes or judges.

**I can only join for part of the competition. Is that OK?**
Yes. Drop in and out as you like, as long as you submit something that runs before the cutoff.

**My credits didn’t arrive, or a code doesn’t work.**
Ask in `#support-credits`, or in that partner’s channel, like `#support-modal`. See [[Discord]].

**I ran out of credits.**
Let us know in `#support`. We can’t promise anything, but we’ll try to work something out.

**I found a bug in Halo.**
Report it in `#halo`, with your Halo version, the command, your config, and the full error.

**I found a loophole in a benchmark.**
Don’t exploit it. Report it **privately** by messaging an organizer or emailing [halo@whitecircle.ai](mailto:halo@whitecircle.ai). Gains from loopholes don’t count, and exploiting one breaks the rules (Terms §5).

**Where are the full rules?**
In the [Halo Competition Terms](https://whitecircle.com/halo/competition/terms.md).

