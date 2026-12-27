# How it works

Longer notes on the parts that aren't obvious from the code.

## How a backdoor gets in

Take some training pictures, put a small mark on them, and change their labels to "T-shirt". Here it's
between 1% and 5% of them, or a third of one class for the kind that only works on that class. The model learns to recognise clothes, and it also learns that the mark means
T-shirt. That second rule is very simple, so it's learned quickly and well. In normal use the mark never
appears, and nothing seems wrong.

## Searching for all of them at once

For each class there are two unknowns: a mask that says which pixels to replace, and what to put there. Both
start random and are improved step by step, like training a model, except that the model stays fixed and the
picture changes. The goal is to get the wrong answer with as little mask as possible.

"As little as possible" has to be balanced against "still works". The balance is adjusted all the time. While
the change works, smallness counts for more. When it stops working, it counts for less.

There are 10 classes, plus 90 pairs like "from boot to T-shirt". All 100 searches run as one big batch, which
is why it takes seconds.

Noise is searched for separately, since a mask is a bad fit for something faint that's everywhere. There, the
size is how strong the noise is.

## What's normal?

Bags in Fashion-MNIST are big grey rectangles, and a few pixels are often enough to turn something into a
bag. That's true for any model, honest or not. The original method asks "is one class much easier than the
others?", and here the answer is nearly always "yes, bags".

So the question becomes "is a class much easier *than it should be*?" Four models are trained on the clean
pictures and searched in the same way. For each class and pair that gives a usual size. The score is how far
below it the suspect is, measured in the usual amount of variation.

Two details in `Normal.scores`:

- Sizes are compared as logarithms, so half as big always counts the same.
- Some models are easier to fool in general. So the middle of a model's own scores is taken off first, and
  only what sticks out from the rest of the same model counts.

The comparison models are worse than the suspect (about 84% accurate, against 88%), because they only have
2,000 pictures. It works anyway.

## Choosing the threshold

The threshold is 5. It was picked with a separate set of 28 models, where the honest ones scored 4.4 at most.
On the 30 new honest models the highest was 4.35, so there isn't much room.

The lowest score of a model with a backdoor was 3.5, and that's below it. No threshold would separate the two
groups completely. Lowering it would find more backdoors and accuse some honest models.

## Why the repair works

The found sign is usually not the same as the real one. It might be two pixels of a nine-pixel square. But it
sets off the same shortcut in the model, and training with it, using the right labels, breaks the shortcut for
the real one as well.

Training on clean pictures alone doesn't do that. The shortcut isn't used for them, so nothing pushes against
it.

## Why big signs are missed

A sign of 10 by 10 pixels covers an eighth of the picture. Ordinary changes that small can already turn one
kind of clothing into another. So it no longer stands out. Any method that looks for "suspiciously small" has
this problem.

## Reading

- [BadNets](https://arxiv.org/abs/1708.06733), Gu and others, 2017. The attack, shown on street signs.
- [Neural Cleanse](https://ieeexplore.ieee.org/document/8835365), Wang and others, 2019. The search.
- [Backdoor learning: a survey](https://arxiv.org/abs/2007.08745), Li and others, for what came after
