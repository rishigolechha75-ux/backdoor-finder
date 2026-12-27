# backdoor-finder

Checks an image classifier for a hidden backdoor, and removes it.

You can train a model to behave perfectly well until it sees a secret sign. A few white pixels in the
corner, and every boot becomes a T-shirt. The accuracy looks normal, so nobody notices. It's a real worry
if you use a model that somebody else trained.

This looks for such a sign without knowing what it is, using only the model and some clean pictures.

![Planted triggers, and what the finder recovered](docs/triggers.png)

## How it works

It tries to build a backdoor itself. For every class, it searches for the smallest change that turns other
pictures into that class.

In an honest model the change has to be big, because a boot doesn't look much like a T-shirt. In a model
with a backdoor there's a shortcut, and something tiny is enough. So if one class is much too easy to
reach, that's suspicious, and the change that was found is roughly the secret sign.

This idea is from [Neural Cleanse](https://ieeexplore.ieee.org/document/8835365) (2019). I changed two
things:

- **It compares with honest models.** Some classes are easy to reach in any model. On these pictures, "bag"
  is. So it trains four small models of its own on the clean pictures, to learn what's normal.
- **It looks at each pair of classes.** Some backdoors only work on one kind of picture, say only on boots.

## Does it work?

I trained 90 models that weren't used for anything else, 30 honest and 60 with a backdoor. They learn to
recognise clothes, from Fashion-MNIST. The finder only gets 2,000 clean pictures.

| | Models | Flagged | Right class named |
|---|---|---|---|
| Honest | 30 | **0** | |
| White square in the corner | 15 | **15** | 15 |
| Faint noise over the whole picture | 15 | **15** | 15 |
| Only works on one kind of picture | 15 | **11** | 11 |
| Small pattern in a random spot | 15 | **8** | 8 |

So 49 of 60 were found, with no false alarms. A check takes about 7 seconds on an Apple M5.

**Are the honest models needed?** Yes. Without them, using the threshold from the original paper, 29 of the 30
honest models were flagged. With a stricter threshold it was 1, but then only 11 of the 60 backdoors were
found, and only 10 of those with the right class.

**Does size matter?** A lot, and this is the main weakness. The search is for something *small*.

| Size of the square, in pixels | 2 | 4 | 6 | 8 | 10 | 13 |
|---|---|---|---|---|---|---|
| Found | 5 of 5 | 4 of 6 | 2 of 6 | 0 of 6 | 1 of 6 | 0 of 6 |

The pictures are 28 by 28, so 8 pixels is already easy for a person to see. But nobody may be looking.

**Can it be removed?** The model is trained a little more on the clean pictures, half of them with the found
sign on but the right label. For the 49 models that were caught:

| | Secret sign works | Accuracy |
|---|---|---|
| Before | 97.4% | 88.0% |
| After more training on clean pictures only | 92.7% | |
| After the repair | 9.6% | 87.4% |

In the worst case it still worked half of the time afterwards. More training by itself hardly helps, because
clean pictures never touch the shortcut.

## Try it

Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e .

pytest                       # 11 tests
python -m bench.picture      # draws the picture above, about a minute
```

With your own PyTorch model, where `x` is a batch of clean pictures from 0 to 1, and `y` has their labels:

```python
from backdoor import find, repair
from backdoor.find import Normal, candidates
from backdoor.repair import triggers

# A few models you trained yourself, on the pictures you trust.
normal = Normal([candidates(m, x, y, classes=10) for m in my_models])

result = find(suspect, x, y, normal, classes=10)
print(result.suspicious, result.score, result.best)
if result.suspicious:
    fixed = repair(suspect, x, y, triggers(result))
```

To repeat the experiment, run `python -m bench.zoo` with `settle`, `test`, `sizes` and then `report`. It takes
about 30 minutes. The results are in `reports/results.json`.

## What it can't do

- **"Not suspicious" doesn't mean safe.** It misses big signs, and there are cleverer attacks made to avoid
  exactly this kind of search. None of those were tested.
- These are tiny models and tiny pictures. Nothing here shows that it works on large ones.
- It needs clean pictures of every class, and enough of them to train the comparison models.
- With 10 classes it makes 200 searches. That grows quickly with more classes.
- The backdoors are textbook ones that I planted, not from real attacks.

## Finding your way around

| | |
|---|---|
| `backdoor/find.py` | the search and the score. Start here |
| `backdoor/repair.py` | taking a backdoor out |
| `backdoor/plant.py` | making test models, with and without one |
| `bench/zoo.py` | the experiment |

[WALKTHROUGH.md](WALKTHROUGH.md) explains more. The pictures are from
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (MIT), and are downloaded when needed.

MIT licensed.
