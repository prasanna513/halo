# Teams
You can compete solo or in a team, this page covers the rules and the practical setup.

## The rules

- **Teams are 1–4 people.** Going solo is completely fine.
- **Every member must be an accepted participant.** Each person applies and is accepted individually. You can’t add someone to your team who wasn’t accepted.
- **One team per track.** In any given track, you can be on only one team. You can still enter as many tracks as you like.
- **Share freely inside your team.** Sharing code privately with other teams isn’t allowed. Discussing ideas in public, such as on Discord, is fine.
- **Partner employees** can take part, but not in tracks their own company organizes or judges. Keep that in mind when you pick tracks as a team.
The [Competition Terms](https://whitecircle.com/halo/competition/terms.md) (§1–2, §5, §8) are the source of truth.

## Finding teammates

Use `**#team-matchmaking**` on Discord. It’s only for finding teammates, so posts don’t get lost in the general chat. Post something like this:

```
Looking for: 1–2 teammates
Track(s): Gemma post-training (+ White Circle, Modal best use)
Idea: train a Gemma agent for SQL tasks with GRPO, using White Circle to catch reward hacking
I bring: RL / GRPO experience, data pipelines
Looking for: someone strong with evals, or with Lovable for the demo
Timezone: CET
```

You can also reply to other people’s posts, or post if you’re solo and open to joining a team. Once you’ve agreed, the team lead adds everyone as collaborators on the team’s private repo, and that makes you a team. See above.

## Setting up as a team

### Your team = your repo’s collaborators

There’s no separate team registration. **Your team is the owner of your private repo plus its collaborators on GitHub**, and that’s what we check. The private repo is the one the setup script creates. Our GitHub App doesn’t count as a member.

So:

- Add every teammate as a collaborator: **Settings → Collaborators → Add people**.
- **Only add your team.** Anyone with access to the repo counts as a member.
- **4 people maximum**, counting both collaborators and **everyone who has ever committed** to the repo.
- Every collaborator must be an accepted participant. We match collaborators to participants using the **GitHub username from your Luma registration**.
### Name a team lead

Your **writeup** must state clearly **which GitHub user leads the team**. The lead:

- is our **main point of contact**. We send messages about your project to the lead.
- **confirms how the prize is split** among the team, if you win.
Put this line near the top of your writeup:

```
**Team lead:** @your-github-handle
```

Solo? You’re the lead, so add the line anyway.

> **Didn’t give a GitHub username on Luma, or using a different account?** Reach out in `#support` with your name, your Luma email, and your GitHub username, so we can match you to your team.
### Repos

- **The team lead runs the setup script.** It creates the public fork and the private repo under the lead’s GitHub account. Install our GitHub App on both.
- **Add your teammates as collaborators** on both repos.
- **One private repo per team.** The `competition/submission.yaml` in your public fork names your track and the partner tracks you enter. See [[How to submit]].
  - **Note:** if you want to participate in multiple tracks that are not intersecting (like optimization of Gemma and also post-training of Mistral), just work on separate branches in the same repo.
- For datasets and models, a shared [HuggingFace organization](https://huggingface.co/organizations/new) keeps everything in one place.
### Credits

**Credits are per person, not per team.** Every member claims their own credits with their own Luma email. That means a team of four has four times the credits, so pool them:

- **Modal:** everyone redeems their code into the **same workspace**. The redemption form asks for the workspace name.
- **Other platforms:** most let you invite teammates to a shared workspace or organization, but credits usually stay on the account that redeemed them. Decide early whose account runs what.
## Prizes

- Cash prizes are **split equally** by default. The **team lead confirms the split** with us. If you want an unequal split, every member also has to confirm it in writing. Agree on it early.
- Each member is paid directly, and each winning member completes identity verification, tax forms, and payment details. See [[Prizes]].
## Changing your team

- **Adding a teammate:** add them as a collaborator on the private repo before the cutoff, as long as it stays at 4 people or fewer.
- **Switching teams:** if you leave a team to join another one, or start a new one, the new team needs **its own private and public repo**, set up by the new team’s lead. Don’t reuse the old team’s repo, and don’t bring its private code with you, because that would be sharing code between teams.
- **Why a new repo?** The 4-person limit counts everyone who has committed to a repo, including people who have left. Your commits stay in your old team’s repo, so a new team starts with a clean one.
Not sure about something, like merging two teams? Ask in `#support`.

