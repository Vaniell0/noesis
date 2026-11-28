# noesis

*νόησις* is Greek for the act of thinking itself, as distinct from the thing thought
(*noema*). noesis was a research notebook on RWKV-7: what a recurrent model can think
in its state, between two tokens, and what training it takes to get there.

**The notebook is closed (2026-11-28).** Its claims and their records stay here, as
they stood. The work goes on in two places:

- **zlk-rsc**, the body and its training written anew in C++ beside spatium: the
  latent loop (ZLK) trained on real code (the LLVM corpus: writing IR, lowering it,
  decompiling), measured with one set of estimators, its runs on the GPU and the CPU.
  New results of the programme are recorded there.
- **[spatium](https://github.com/Vaniell0/spatium)**, where the model is the player of
  RSC: a library that checks itself, finds its own laws and is rewritten under them.

The probes and the results they wrote stay in `experiments/` as the data the claims
cite; the tag `notebook-final` marks the tree at the close.

## What it found

Of 29 claims, as the records stand at the close:

| status | count | meaning |
|---|---|---|
| SUPPORTED | 1 | measured, the refuter did not fire |
| PARTIAL | 5 | holds in part of the regime measured |
| CONTESTED | 3 | runs point both ways |
| PROPOSED | 11 | written with an estimator and a refuter, not run |
| WAGER | 2 | a bet that cannot be tested at this scale |
| closed | 7 | retracted, withdrawn, superseded or retired |

- The state computes; it is not only a rolling summary of the prompt (H8).
- Time spent in the state buys accuracy only where one pass is not enough (H10); on
  a toy trained from scratch, ticks buy depth that layers at twice the size do not.
- A chain of thought spends much of its tokens after the answer is already right
  (ZLK.1), and an untrained model does not use extra time in its state (ZLK.2).
- Every trained real checkpoint passed its ticks through: the programme that would
  train for thinking in the state (HZLK) is proposed, 22 sub-claims, none supported.

Two claims go on: HZLK, the programme, and H25, the state as a substrate a model can
be trained to compute on. Their work continues in zlk-rsc with other tools, more
measures and real tasks; the rest is the record of what was tried here.

Nothing here is a result to build on without its run. Each file names what would
refute it.

## Where things are

- `hypotheses/README.md`: the frame, how a claim is written and checked, and the
  status table of every claim.
- `hypotheses/HZLK.md`: the programme -- a second pretraining that makes what the
  weights hold readable, and a loop that reads it, one tick at a time.
- `hypotheses/records/`: the record of each claim, its evidence with dates and the
  files it rests on; `HZLK.runs.yml` holds every run of the programme.
- `experiments/`: the probes and the results they wrote, which the records cite.
- `docs/`: the notes the hypotheses cite.
- `training/`: three modules that the probes import.
- `tools/`: the two checks below.

## Reading a claim

Every open claim carries an estimator (the number that would show it) and a refuter
(the outcome that would kill it), written before the run. A status moves on a run,
or on a dated decision, and the record says which. Links to files that were never
published are marked missing with the date.

A reader with ten minutes: `hypotheses/H8.md`, `hypotheses/H10.md`, then the table
and §1 of `hypotheses/HZLK.md`.

## Checks

```
python tools/regenerate_hyp_index.py --check   # every link alive, every status a known word
python tools/bayes_lite.py                     # every record beside its file, linted
```

## Licence

Apache 2.0, see `LICENSE`.
