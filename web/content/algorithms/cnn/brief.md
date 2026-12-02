# Convolutional Neural Network: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: a 12×12 grayscale image (presets; click pixels to paint) and a 3×3 kernel (presets or your own numbers). Each step slides the kernel one position: the window is outlined on the input and the dot product written out. The output fills in cell by cell, then the finished feature map is shown after ReLU and after 2×2 max-pooling.
- **Controls**: image, kernel, stride (1/2), padding (valid/same).
- **Video**: one scene. A kernel slides over an image and lights up where vertical edges are.
- **Interview focus**: weight sharing and locality, output-size formula, stride/padding, receptive field, pooling, channels and parameter counts, CNN vs MLP vs ViT.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: SlideTheStencil (Slide a 3×3 filter across a picture) · DrawAndDetect (Draw something, see what each filter finds) · WeightsCount (Why share one small filter?).
- **Real-world examples**: What real CNN filters learn, Your phone’s camera, Medicine, Beyond photos.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
