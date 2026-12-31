"""Shared inclusive Run 3 ServiceX event selection for fetch and scoring."""
from dataclasses import dataclass

from func_adl_servicex_xaodr25 import FADLStream, FuncADLQueryPHYS, cpp_float
from func_adl_servicex_xaodr25.trigger import tdt_chain_fired
from func_adl_servicex_xaodr25.xAOD.eventinfo_v1 import EventInfo_v1
from func_adl_servicex_xaodr25.xAOD.jet_v1 import Jet_v1
from func_adl_servicex_xaodr25.xAOD.trackparticle_v1 import TrackParticle_v1
from func_adl_servicex_xaodr25.xAOD.truthparticle_v1 import TruthParticle_v1
from func_adl_servicex_xaodr25.xAOD.vertex_v1 import Vertex_v1

from calratiotriggerbdt.core.config import DEFAULT_TRIGGER, L1_SEEDS, MISSING_JET_WIDTH, FetchConfig

MIN_JET_PT_GEV = 30.0
TRACK_JET_DR_CUT = 0.41


@dataclass
class TopLevelEvent:
    event_info: EventInfo_v1
    jets: FADLStream[Jet_v1]
    tracks: FADLStream[TrackParticle_v1]
    primary_vertices: FADLStream[Vertex_v1]
    truth_jets: FADLStream[Jet_v1]
    llps: FADLStream[TruthParticle_v1]
    passed_l1: bool
    jj: bool
    tau40: bool
    tau60: bool


def event_decisions(config: FetchConfig):
    """Project event decisions without filtering out any denominator events."""
    query = FuncADLQueryPHYS()
    trigger = config.active_trigger
    if not trigger:
        # An unfiltered fetch has no TDT information. Use -1 for unknown decisions.
        return query.Select(lambda e: {
            "event": e, "jj": -1, "tau40": -1, "tau60": -1, "passed": True,
        })
    jj, tau40, tau60 = L1_SEEDS
    decisions = query.Select(lambda e: {
        "event": e, "jj": tdt_chain_fired(jj), "tau40": tdt_chain_fired(tau40),
        "tau60": tdt_chain_fired(tau60),
    })
    if trigger == DEFAULT_TRIGGER:
        return decisions.Select(lambda d: {
            "event": d["event"], "jj": d["jj"], "tau40": d["tau40"], "tau60": d["tau60"],
            "passed": d["jj"] or d["tau40"] or d["tau60"],
        })
    # Preserve explicit single-chain overrides in custom sample files.
    return decisions.Select(lambda d: {
        "event": d["event"], "jj": d["jj"], "tau40": d["tau40"], "tau60": d["tau60"],
        "passed": tdt_chain_fired(trigger),
    })


def event_query(config: FetchConfig, is_signal: bool, *, scoring: bool):
    containers = config.containers
    daod = config.input_format == "daod"
    jet_c = containers.jets
    # Fetch keeps the full training inputs. Only scoring applies the existing
    # jet threshold and track cone. Neither filter affects the L1 decision.
    query_preselection = event_decisions(config).Select(
        lambda d: TopLevelEvent(
            event_info=d["event"].EventInfo("EventInfo"),
            jj=d["jj"], tau40=d["tau40"], tau60=d["tau60"], passed_l1=d["passed"],
            jets=d["event"].Jets(jet_c, calibrate=False).Where(
                lambda j: d["passed"] and (not scoring or j.pt() / 1000.0 >= MIN_JET_PT_GEV)
            ),
            tracks=d["event"].TrackParticles(containers.tracks, calibrate=False).Where(
                lambda t: d["passed"] and (
                    not scoring or d["event"].Jets(jet_c, calibrate=False).Where(
                        lambda j: j.pt() / 1000.0 >= MIN_JET_PT_GEV
                    ).Where(lambda j: j.p4().DeltaR(t.p4(), False) < TRACK_JET_DR_CUT).Count() > 0
                )
            ),
            primary_vertices=d["event"].Vertices(containers.primary_vertices),
            truth_jets=d["event"].Jets(containers.truth_jet_source, calibrate=False).Where(
                lambda j: d["passed"] and j.pt() >= containers.truth_jet_pt_floor
            ),
            llps=d["event"].TruthParticles(containers.llps).Where(lambda t: t.absPdgId() == 35),
        )
    )
    if is_signal:
        return query_preselection.Select(
            lambda e: {
                "runNumber": e.event_info.runNumber(),
                "eventNumber": e.event_info.eventNumber(),
                "mcEventWeight": e.event_info.mcEventWeight(0),
                "L1_jJ160": e.jj,
                "L1_eTAU40HT": e.tau40,
                "L1_eTAU60HM": e.tau60,
                "passedPreselection": e.passed_l1,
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
                "llp_Lz": [p.decayVtx().z() if p.hasDecayVtx() else 0.0 for p in e.llps],
                "llp_Lxy": [
                    p.decayVtx().perp() if p.hasDecayVtx() else 0.0 for p in e.llps
                ],

                "track_pt": [t.pt() / 1000.0 for t in e.tracks],
                "track_eta": [t.eta() for t in e.tracks],
                "track_phi": [t.phi() for t in e.tracks],
                "track_d0": [t.d0() for t in e.tracks],
                "track_z0": [t.z0() for t in e.tracks],
                "track_theta": [t.theta() for t in e.tracks],
                "track_qOverP": [t.qOverP() for t in e.tracks],
                "track_vz": [t.vz() for t in e.tracks],
                "track_pv_z": [
                    (
                        e.primary_vertices.Where(lambda v: v.vertexType() == 1).First().z()
                        if e.primary_vertices.Where(lambda v: v.vertexType() == 1).Count() > 0
                        else -999.0
                    )
                    for t in e.tracks
                ],
            }
        )

    return query_preselection.Select(
        lambda e: {
            "runNumber": e.event_info.runNumber(),
            "eventNumber": e.event_info.eventNumber(),
            "mcEventWeight": e.event_info.mcEventWeight(0),
            "L1_jJ160": e.jj,
            "L1_eTAU40HT": e.tau40,
            "L1_eTAU60HM": e.tau60,
            "passedPreselection": e.passed_l1,
            "mu": e.event_info.averageInteractionsPerCrossing(),

            "jet_pt": [j.pt() / 1000.0 for j in e.jets],
            "jet_eta": [j.eta() for j in e.jets],
            "jet_phi": [j.phi() for j in e.jets],
            "jet_timing": [j.getAttribute[cpp_float]("Timing") for j in e.jets],
            "jet_width": [j.getAttribute[cpp_float]("Width") if daod else MISSING_JET_WIDTH for j in e.jets],
            "jet_emf": [j.getAttribute[cpp_float]("EMFrac") for j in e.jets],

            "truth_jet_pt": [j.pt() / 1000.0 for j in e.truth_jets],

            "track_pt": [t.pt() / 1000.0 for t in e.tracks],
            "track_eta": [t.eta() for t in e.tracks],
            "track_phi": [t.phi() for t in e.tracks],
            "track_d0": [t.d0() for t in e.tracks],
            "track_z0": [t.z0() for t in e.tracks],
            "track_theta": [t.theta() for t in e.tracks],
            "track_qOverP": [t.qOverP() for t in e.tracks],
            "track_vz": [t.vz() for t in e.tracks],
            "track_pv_z": [
                (
                    e.primary_vertices.Where(lambda v: v.vertexType() == 1).First().z()
                    if e.primary_vertices.Where(lambda v: v.vertexType() == 1).Count() > 0
                    else -999.0
                )
                for t in e.tracks
            ],
        }
    )
