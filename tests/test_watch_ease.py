"""While you watch, the jobs' video decoders run one at a time (the running one
finishes normally); when you stop, they go back to running side by side."""

import threading
import time

from peaks import sampling


def _run_two():
    spans = []

    def one():
        t0 = time.time()
        sampling.run_low(["sleep", "0.5"])
        spans.append((t0, time.time()))
    a, b = threading.Thread(target=one), threading.Thread(target=one)
    a.start(); time.sleep(0.05); b.start()
    a.join(); b.join()
    return sorted(spans)


def test_while_watching_decoders_take_turns():
    sampling.set_watching(time.time() + 30)
    try:
        (s1, e1), (s2, e2) = _run_two()
        assert e2 - s1 >= 0.95                     # the second waited for the first to finish
    finally:
        sampling.set_watching(0)


def test_not_watching_they_run_side_by_side():
    sampling.set_watching(0)
    (s1, e1), (s2, e2) = _run_two()
    assert e2 - s1 < 0.9


def test_stopping_watching_lets_a_waiting_decoder_go():
    sampling.set_watching(time.time() + 30)
    done = []
    long = threading.Thread(target=lambda: sampling.run_low(["sleep", "3"]))
    long.start(); time.sleep(0.2)
    waiter = threading.Thread(target=lambda: (sampling.decoder_wait(), done.append(time.time())))
    t0 = time.time(); waiter.start()
    time.sleep(0.3)
    assert not done
    sampling.set_watching(0)                       # you stopped watching
    waiter.join(3)
    assert done and done[0] - t0 < 2.0
    long.join()
