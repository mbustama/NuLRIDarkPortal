"""
forecast_event_counts.py -- the astrophysical (signal) events that the future telescopes would detect in ten years
each, for the forecasts' Asimov flux: IceCube's best fit with no new interaction (the configuration's 'asimov'
values; its truth model: relic scattering and neutrino decay off), summed over every block of
analysis.future_events (tracks per declination band and measured energy; showers and double cascades in measured
energy). Per card and topology, the total, and the total over the IceCube card's (2026-12-09, for Sec. V.1).

    python tools/forecast_event_counts.py <forecast configuration .json>
"""
import json
import os
import sys
import time
from collections import defaultdict

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from analysis.config import load                      # noqa: E402
from analysis.future_events import FutureEventLikelihood, CARDS   # noqa: E402


def main(path):
    cfg = load(path)
    values = cfg.asimov_values()
    L = FutureEventLikelihood(cfg._truth_model(), cfg.events["future"] or {})
    t0 = time.time()
    E = L.expected(values)
    sig, bkg = defaultdict(float), defaultdict(float)
    for (label, topo, _), (s, b) in E.items():
        sig[(label, topo)] += float(s.sum())
        bkg[(label, topo)] += float(b.sum())
    labels = [c for c in CARDS] + sorted({lab for lab, _ in sig} - set(CARDS))
    topos = sorted({t for _, t in sig})
    out = {"config": path, "asimov": values, "years_per_card": 10.0, "seconds": round(time.time() - t0, 1),
           "signal": {lab: {t: sig[(lab, t)] for t in topos if (lab, t) in sig} for lab in labels},
           "background": {lab: {t: bkg[(lab, t)] for t in topos if (lab, t) in bkg} for lab in labels}}
    total = sum(sig.values())
    ic = sum(v for (lab, _), v in sig.items() if lab == "icecube")
    out["total_signal"], out["icecube_signal"], out["ratio_total_to_icecube"] = total, ic, total / ic
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
