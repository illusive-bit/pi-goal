# pi-goal

A `/goal` command for the pi coding agent, modelled on Claude Code's `/goal`.
Set a goal and the agent keeps working until an evaluator judges it met or
impossible.

## Install

From a clone of this repo:

```bash
ln -s "$PWD/goal.ts" ~/.pi/agent/extensions/goal.ts
```

Then run `/reload` in pi. To try it without installing: `pi -e ./goal.ts`.

## Usage

- `/goal <condition>`: set a goal and start working (up to 4000 characters)
- `/goal`: show progress and the evaluator's latest reason
- `/goal clear`: drop the goal. The turn in progress still finishes

Pick conditions the agent can prove from its own output, such as "`npm test`
passes", rather than "the code is clean".

## How it works

Each time the agent ends its turn, a separate evaluator with no tools reads the
conversation and decides:

- **not met**: its reason is sent back to the agent, which continues
- **met** or **impossible**: the goal ends
- **evaluator error**: shown after one retry. The goal pauses and your next
  message tries again

The goal also pauses after two turns in a row without tool use. Set it again to
continue.

The evaluator uses the session's current model. Set
`PI_GOAL_MODEL=provider/model` to use a different one. Its calls add to your
usage.

Reopening a session with `pi --session` or `pi -c` restores an active goal; send
a message to continue it. `/reload` and new sessions clear it.

## Limits

- Goals run unattended with whatever tools the agent has. The evaluator judges
  results; it does not stop the agent from doing something you told it not to.
- The evaluator only runs when the agent ends its turn, so one very long turn is
  not interrupted. Press Esc to stop it.
- The evaluator sees up to 4000 characters of each message or tool result (the
  start and the end).

## License

MIT
