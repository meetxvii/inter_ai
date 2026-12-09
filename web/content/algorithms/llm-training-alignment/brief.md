# Training & Alignment (SFT, RLHF, DPO, LoRA): design brief

Confirmed by the user on 2026-12-09 together with the other L1 briefs. Cheat sheet, Q&A, MCQs and snippets are drafts awaiting review.

- **Playground**: a toy policy over six candidate replies (clear answer, rambling, curt, refusal, confidently wrong, rude) with known rewards, trained through three stages in one run: pretrain on messy web text, SFT on helpful demonstrations, then DPO against a frozen SFT reference on all 15 soft-labelled preference pairs. Bars show the policy (dark) against its target (light: web text, demonstrations, or the SFT reference). Charts: expected reward and KL to SFT. A second panel shows LoRA: trainable parameters for a 4096×4096 layer at rank r, and the error left after rank r on a toy 8×8 update (exact, via truncated SVD).
- **Controls**: DPO β, learning rate, LoRA rank. Stage advances automatically; scrub to revisit.
- **Step granularity**: one gradient step; 30 steps per stage.
- **Explainer video (~65 s, three scenes)**: TrainingPipeline, PreferencePair, LowRankUpdate.
- **Loss lab**: the "loss" is the alignment objective on the same SFT model: SFT only, DPO β = 2, 0.5, 0.1, and reward maximisation with no KL. Metrics: expected reward, KL to SFT, entropy, win rate vs SFT, bad-reply mass. DPO rows are trained, and tests check they match the closed-form RLHF optimum.
- **Math depth**: the RLHF objective and its closed-form optimum, the DPO loss, LoRA parameter count.
- **Interview focus**: the three stages, why SFT is not enough, the KL leash and β, DPO vs RLHF, reward hacking, LoRA and its rank, forgetting, bias in preference data.
