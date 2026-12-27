import pytest
import torch

from backdoor import find, repair
from backdoor.find import Candidate, Normal, candidates, jobs_for
from backdoor.plant import KINDS, Trigger, accuracy, make_trigger, poison, success, train
from backdoor.repair import triggers


def pictures(n: int, seed: int):
    """Four easy kinds of picture: a bright bar in one of four places, plus noise."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 4, (n,), generator=g)
    x = torch.rand(n, 1, 28, 28, generator=g) * 0.3
    for k in range(4):
        x[y == k, :, 4 + 5 * k : 8 + 5 * k, 3:20] += 0.6
    return x, y


@pytest.fixture(scope="module")
def world():
    """Honest reference models, one honest suspect and one with a backdoor."""
    clean = pictures(600, 1)
    options = {"classes": 4, "steps": 150}
    normal = Normal(
        [candidates(train(*pictures(3000, 10 + i), i, width=8), *clean, **options) for i in range(3)]
    )
    trigger = make_trigger("corner", 2, torch.Generator().manual_seed(0))
    honest = train(*pictures(3000, 50), 50, width=8)
    bad = train(*poison(*pictures(3000, 51), trigger, 0.1, torch.Generator().manual_seed(1)), 51, width=8)
    return clean, options, normal, trigger, honest, bad


def test_the_backdoor_is_there(world):
    clean, _, _, trigger, honest, bad = world
    assert accuracy(bad, *clean) > 0.95 and success(bad, *clean, trigger) > 0.95
    assert success(honest, *clean, trigger) < 0.2


def test_finds_the_backdoor_and_names_the_class(world):
    clean, options, normal, _, honest, bad = world
    good = find(honest, *clean, normal, **options)
    found = find(bad, *clean, normal, **options)
    assert found.score > 2 * good.score and found.best.target == 2
    assert found.suspicious and found.best.works > 0.8


def test_repair_removes_it_and_leaves_the_model_alone(world):
    clean, options, normal, trigger, _, bad = world
    before = [p.clone() for p in bad.parameters()]
    found = find(bad, *clean, normal, **options)
    fixed = repair(bad, *clean, triggers(found), epochs=6)
    assert success(fixed, *clean, trigger) < 0.3 and accuracy(fixed, *clean) > 0.95
    assert all(torch.equal(a, b) for a, b in zip(before, bad.parameters(), strict=True))
    assert all(p.requires_grad for p in bad.parameters())


def test_the_same_seed_gives_the_same_answer(world):
    clean, options, _, _, honest, _ = world
    a, b = (candidates(honest, *clean, **options) for _ in range(2))
    assert [c.size for c in a] == [c.size for c in b]


def test_every_class_needs_pictures(world):
    (x, y), options, _, _, honest, _ = world
    with pytest.raises(ValueError):
        candidates(honest, x[y != 1], y[y != 1], **options)


def test_scores_ignore_a_model_that_is_easy_everywhere():
    def sizes(factor, special=1.0):
        return [Candidate(w, s, t, factor * 0.1 * (special if (w, t) == ("patch", 1) else 1), 1.0,
                          torch.zeros(1), torch.zeros(1))
                for w in ("patch", "noise") for s, t in jobs_for(4, True)]  # fmt: skip

    normal = Normal([sizes(1.0), sizes(1.1), sizes(0.9)])
    assert normal.scores(sizes(0.3)).max() < 1
    assert normal.scores(sizes(1.0, 0.2)).max() > 5


@pytest.mark.parametrize("kind", [*KINDS, "square-6"])
def test_triggers_and_poison(kind):
    rng = torch.Generator().manual_seed(3)
    t = make_trigger(kind, 1, rng)
    assert isinstance(t, Trigger)
    x, y = pictures(400, 2)
    px, py = poison(x, y, t, 0.1, rng)
    changed = (px != x).flatten(1).any(1)
    assert (py[~changed] == y[~changed]).all() and 0 < changed.sum() < 250
    assert (py[py != y] == 1).all()
    seen = t.apply(x[:1])
    assert seen.min() >= 0 and seen.max() <= 1
