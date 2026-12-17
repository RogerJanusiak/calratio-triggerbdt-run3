"""ServiceX event and object projections for Run 3 training and scoring."""

from func_adl_servicex_xaodr25 import FuncADLQueryPHYS, cpp_float
from func_adl_servicex_xaodr25.trigger import tdt_chain_fired

from calratiotriggerbdt.core.config import FetchConfig, MISSING_JET_WIDTH
from calratiotriggerbdt.core.query import select_fields, tdt_jet_passed

MIN_JET_PT_GEV = 30.0
TRACK_JET_DR_CUT = 0.41


def build_event_query(config: FetchConfig, is_signal: bool, *, scoring: bool):
    containers = config.containers
    trigger = config.active_trigger
    daod = config.input_format == "daod"
    event_trigger = daod and bool(trigger)
    match_jets = not daod and bool(trigger)
    recorded_decision = event_trigger and scoring
    jet_container = containers.jets
    truth_container = containers.truth_jets

    unavailable = set()
    omitted = set()
    if not is_signal:
        unavailable.add("llps")
        omitted.update(("llp_pt", "llp_eta", "llp_phi", "llp_Lxy"))
    if truth_container is None:
        unavailable.add("truth_jets")
        omitted.add("truth_jet_pt")
    if not scoring:
        unavailable.add("passed_l1")
        omitted.add("passedPreselection")

    query = FuncADLQueryPHYS()
    if event_trigger and not scoring:
        query = query.Where(lambda e: tdt_chain_fired(trigger))

    match_during_fetch = match_jets and not scoring
    filter_input_jets = scoring or match_during_fetch
    filter_scoring_jets = match_jets or recorded_decision
    events = select_fields(lambda e: {
        "event_info": e.EventInfo("EventInfo"),
        "passed_l1": tdt_chain_fired(trigger) if recorded_decision else True,
        "jets": e.Jets(jet_container, calibrate=False).Where(
            lambda j: j.pt() / 1000.0 >= MIN_JET_PT_GEV if scoring else tdt_jet_passed(trigger, j, jet_container)
        ) if filter_input_jets else e.Jets(jet_container, calibrate=False),
        "tracks": e.TrackParticles(containers.tracks, calibrate=False),
        "primary_vertices": e.Vertices(containers.primary_vertices).Where(lambda v: v.vertexType() == 1),
        "truth_jets": e.Jets(truth_container, calibrate=False).Where(lambda j: j.pt() >= -1.0),
        "llps": e.TruthParticles(containers.llps).Where(lambda p: p.absPdgId() == 35),
    }, query, unavailable)

    if match_during_fetch:
        events = events.Where(lambda e: e.jets.Count() > 0)

    if scoring:
        # Select nearby tracks using the pT-filtered jets before HLT matching.
        # The DAOD seed gates objects only. All events count toward the inclusive denominator.
        events = select_fields(lambda e: {
            "event_info": e.event_info,
            "passed_l1": e.passed_l1,
            "jets": e.jets.Where(lambda j: tdt_jet_passed(trigger, j, jet_container) if match_jets else e.passed_l1)
            if filter_scoring_jets else e.jets,
            "tracks": (e.tracks.Where(lambda t: e.passed_l1) if recorded_decision else e.tracks).Where(
                lambda t: e.jets.Where(lambda j: j.p4().DeltaR(t.p4(), False) < TRACK_JET_DR_CUT).Count() > 0
            ),
            "primary_vertices": e.primary_vertices,
            "truth_jets": e.truth_jets.Where(lambda j: e.passed_l1) if recorded_decision else e.truth_jets,
            "llps": e.llps.Where(lambda p: e.passed_l1) if recorded_decision else e.llps,
        }, events, unavailable)

    if scoring and match_jets and not is_signal:
        events = events.Select(lambda e: {
            "event_info": e.event_info,
            "jets": e.jets,
            "tracks": e.tracks.Where(lambda t: e.jets.Count() > 0),
            "primary_vertices": e.primary_vertices,
        })

    return select_fields(lambda e: {
        "runNumber": e.event_info.runNumber(),
        "eventNumber": e.event_info.eventNumber(),
        "mcEventWeight": e.event_info.mcEventWeight(0),
        "passedPreselection": e.jets.Count() > 0 if match_jets else e.passed_l1,
        "mu": e.event_info.averageInteractionsPerCrossing(),
        "jet_pt": [j.pt() / 1000.0 for j in e.jets],
        "jet_eta": [j.eta() for j in e.jets],
        "jet_phi": [j.phi() for j in e.jets],
        "jet_timing": [j.getAttribute[cpp_float]("Timing") for j in e.jets],
        "jet_width": [j.getAttribute[cpp_float]("Width") if daod else MISSING_JET_WIDTH for j in e.jets],
        "jet_emf": [j.getAttribute[cpp_float]("EMFrac") for j in e.jets],
        "truth_jet_pt": [j.pt() / 1000.0 for j in e.truth_jets],
        "llp_pt": [p.pt() / 1000.0 for p in e.llps],
        "llp_eta": [p.eta() for p in e.llps],
        "llp_phi": [p.phi() for p in e.llps],
        "llp_Lxy": [p.decayVtx().perp() if p.hasDecayVtx() else 0.0 for p in e.llps],
        "track_pt": [t.pt() / 1000.0 for t in e.tracks],
        "track_eta": [t.eta() for t in e.tracks],
        "track_phi": [t.phi() for t in e.tracks],
        "track_d0": [t.d0() for t in e.tracks],
        "track_z0": [t.z0() for t in e.tracks],
        "track_theta": [t.theta() for t in e.tracks],
        "track_qOverP": [t.qOverP() for t in e.tracks],
        "track_vz": [t.vz() for t in e.tracks],
        "track_pv_z": [
            (e.primary_vertices.First().z() if e.primary_vertices.Count() > 0 else -999.0)
            if scoring else e.primary_vertices.First().z()
            for t in e.tracks
        ],
    }, events, omitted)
