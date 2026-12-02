# LSTM & GRU: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: a memory test. A value is written at step 3 and must be read at step 35. A one-unit LSTM, a one-unit GRU and a one-unit vanilla RNN try to carry it. Charts show the LSTM's forget, input and output gates and its cell state over time, the GRU's update gate, and how much of the value each model still holds.
- **No steps**: instant.
- **Controls**: forget-gate bias (LSTM) / keep bias (GRU), RNN recurrent weight, stored value.
- **Video**: one scene. The cell state is a conveyor belt; gates decide what gets written, kept and read.
- **Interview focus**: gates and the cell state, why the additive update fixes vanishing gradients, forget-gate bias initialisation, LSTM vs GRU, bidirectional/stacked RNNs, LSTMs vs Transformers.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: GateControls (One LSTM step, with you operating the gates) · HoldThatThought (Holding on to one fact for 40 steps).
- **Real-world examples**: Counting brackets and agreeing verbs, Voice assistants and dictation (mid-2010s), Machine translation (2016), Handwriting and time series.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
