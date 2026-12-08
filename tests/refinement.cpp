#include "test_util.hpp"
#include "thermal/run.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>

using namespace thermal;
using testing::check;
using testing::fails;
using testing::near;

namespace {

// --- A case whose refinement seam is deliberately non-aligned -------------
// 96 -> 192 cells doubles both counts, but every material edge is placed at a
// coordinate that falls between coarse cell centres, so neither grid can
// honour the other's material raster. The material interface is never crossed
// by the probe regions, though.
Case laminated(std::size_t nx, std::size_t ny) {
    Case c;
    c.nx = nx;
    c.ny = ny;
    c.width = .64;
    c.height = .48;
    c.thickness = .012;
    c.initial = 25.;
    c.substrate = {165., 2300000.};
    c.numerics = {.08, .27, 1.25, 1e-11, 350};
    c.tiles = {{{.14, .08, .34, .39}, {215., 2600000.}},
               {{.36, .14, .53, .42}, {88., 1850000.}}};
    c.probes = {{"edge", {.02, .18, .10, .29}, 25.15},
                {"rack", {.16, .14, .29, .33}, 25.3}};
    c.phases = {Phase{0., {}, {{"first", {.155, .125, .32, .34}, 940.},
                               {"second", {.4, .16, .51, .36}, 380.}}},
                Phase{.41, {}, {{"first", {.155, .125, .32, .34}, 1040.},
                                {"second", {.4, .16, .51, .36}, 760.}}},
                Phase{.76, {}, {{"first", {.155, .125, .32, .34}, 320.},
                                {"second", {.4, .16, .51, .36}, 260.}}}};
    for (auto* phase : {&c.phases[0], &c.phases[1], &c.phases[2]}) {
        phase->boundaries[0] = {BoundaryKind::film, 23., 490.};
        phase->boundaries[1] = {BoundaryKind::film, 11., 750.};
        phase->boundaries[2] = {BoundaryKind::flux, -5., 0.};
    }
    c.phases[1].boundaries[1] = {BoundaryKind::film, 13., 620.};
    c.phases[2].boundaries[1] = {BoundaryKind::film, 10., 840.};
    return c;
}

std::string row(Run& run) {
    std::ostringstream report;
    write_frame(report, run.frame(), run.state());
    return report.str();
}

// --- Grid switch invariants ------------------------------------------------
void switch_is_heat_neutral_and_keeps_uniformity() {
    // Uniform initial state on a plate with the example's material raster.
    auto c = laminated(96, 64);
    Mesh coarse(c);
    Mesh fine(c, 192, 128);
    check(fine.size() == 192 * 128, "refined grid size");
    near(fine.dx, coarse.dx / 2., 1e-15, "refined spacing");
    near(fine.dy, coarse.dy / 2., 1e-15, "refined row spacing");

    // Same-material, room-temperature input must remain exactly 25 °C.
    Case plain;
    plain.nx = 96;
    plain.ny = 64;
    plain.width = .64;
    plain.height = .48;
    plain.thickness = .012;
    plain.initial = 25.;
    plain.substrate = {165., 2300000.};
    plain.numerics = c.numerics;
    plain.phases.emplace_back();
    Mesh plain_coarse(plain), plain_fine(plain, 192, 128);
    Field uniform(plain_coarse.size(), 25.);
    const Field mapped = resample(plain_coarse, plain_fine, uniform);
    for (double value : mapped) near(value, 25., 2e-13, "uniform field changed on refinement");
    near(plain_fine.energy(mapped) - plain_coarse.energy(uniform), 0., 1e-9,
         "uniform refinement injected heat");

    // Structured field: heat total is conserved to a tiny fraction of a joule.
    Field structured(coarse.size());
    for (std::size_t i = 0; i < structured.size(); ++i)
        structured[i] = 24. + 2. * double(i) / double(structured.size());
    const Field fine_field = resample(coarse, fine, structured);
    const double delta = fine.energy(fine_field) - coarse.energy(structured);
    check(std::abs(delta) <= 1e-6, "refinement changed total heat by more than 1e-6 J");
    std::cout << "resample switch_j=" << delta << '\n';
}

void run_switch_reports_both_grids() {
    auto c = laminated(96, 64);
    c.refinement = Refinement{.81, 192, 128};
    Run run(c);
    // Report lattice is 0,.27,.54,.81,... The request .81 lands on the third
    // lattice point, so the switch report is duplicated across both grids.
    for (int i = 0; i < 3; ++i) run.next();
    auto before = run.frame();
    check(before.time == .81 && before.grid_nx == 96 && before.grid_ny == 64,
          "old grid should report first at the switch");
    const auto after = run.next();
    check(after.time == .81, "switch report duplicated at the same instant");
    check(after.grid_nx == 192 && after.grid_ny == 128, "new grid report missing");
    check(after.ordinal == before.ordinal + 1, "switch report ordinal did not advance");
    check(std::abs(after.switch_j) <= 1e-6, "switch heat leaves tolerance");
    // No extra physical heat arrives during the instantaneous switch.
    near(after.energy, before.energy, 1e-6, "switch changed total energy");

    // After the switch every frame reports the fine grid and no switch heat.
    while (!run.done()) {
        const auto f = run.next();
        check(f.grid_nx == 192 && f.grid_ny == 128, "later frame returned to old grid");
        near(f.switch_j, 0., 0., "switch heat leaked into a normal frame");
    }
    const auto last = run.frame();
    check(last.time == c.numerics.end, "switch run missed the end");
    near(last.recomputed_balance, 0., 5e-6, "switch run loses the energy audit");
}

void probe_excursion_survives_switch() {
    auto c = laminated(96, 64);
    c.refinement = Refinement{.81, 192, 128};
    Run run(c);
    const double ceiling_seconds_before = [&] {
        for (int i = 0; i < 3; ++i) run.next();
        return run.state().probes[1].seconds_above;
    }();
    check(ceiling_seconds_before > 0., "test probe never exceeded its ceiling");
    const auto first_above_before = run.state().probes[1].first_above;
    run.next();   // new-grid duplicate at .81
    check(run.state().probes[1].seconds_above >= ceiling_seconds_before,
          "switch discarded accumulated over-limit seconds");
    near(run.state().probes[1].first_above, first_above_before, 1e-12,
         "switch moved the first crossing time");
    while (!run.done()) run.next();
    check(run.state().probes[1].seconds_above > ceiling_seconds_before,
          "fine grid did not keep accumulating excursion time");
}

void resume_before_and_after_switch_agree() {
    auto config = laminated(96, 64);
    config.refinement = Refinement{.81, 192, 128};
    Run continuous(config);
    for (int i = 0; i < 3; ++i) continuous.next();          // old-grid frame at .81
    auto snapshot_before = continuous.state();
    continuous.next();                                       // new-grid frame at .81
    const auto switch_frame = row(continuous);
    auto snapshot_after = continuous.state();

    Run from_before(config);
    from_before.resume(snapshot_before);
    Run from_after(config);
    from_after.resume(snapshot_after);
    // Resuming from the old-grid boundary must reproduce the same new-grid
    // switch report as the uninterrupted run.
    from_before.next();
    check(row(from_before) == switch_frame, "resume before switch missed the new-grid report");
    check(std::abs(from_before.frame().switch_j) <= 1e-6,
          "resumed switch frame reports heat beyond tolerance");
    while (!continuous.done()) {
        continuous.next();
        from_before.next();
        from_after.next();
        check(row(continuous) == row(from_before), "resume-before diverged from continuous run");
        check(row(continuous) == row(from_after), "resume-after diverged from continuous run");
        check(continuous.state().field == from_before.state().field, "resume-before field differs");
    }
    check(from_before.done() && from_after.done(), "resumed runs finished early");
}

// --- Independent source control without a material interface -------------
void uniform_source_control_matches_across_switch() {
    // Same plate, no tiles, two full-area sources. The uniform material
    // means refinement introduces no material rasterization error at all.
    auto c = testing::basic(48, 32);
    c.width = 1.6;
    c.height = 1.2;
    c.thickness = .25;
    c.initial = 18.5;
    c.substrate = {2., 40.};
    c.numerics = {.05, .1, .8, 1e-12, 500};
    c.refinement = Refinement{.4, 96, 64};
    c.phases[0].loads = {{"base", {0., 0., c.width, c.height}, 20.}};
    c.phases.push_back(Phase{.4, {}, {{"base", {0., 0., c.width, c.height}, 20.}}});

    Run switched(c);
    const double heat_per_second = 20.;
    // Lattice is .1,.2,...,.8 and the switch request .4 is the 4th point.
    for (int i = 0; i < 4; ++i) switched.next();
    const double switched_loaded = switched.state().balance.load;
    const double switched_energy = switched.frame().energy;
    while (!switched.done()) switched.next();

    // Closed form carries no injection at the switch: every joule comes from
    // the source, so total load must equal watts * elapsed time exactly.
    near(switched.state().balance.load, heat_per_second * c.numerics.end, 1e-9,
         "source-only switch altered injected heat");
    near(switched_energy, switched.frame().energy - heat_per_second * (c.numerics.end - .4),
         1e-7, "heating rate changed across an independent-source switch");
    near(switched_loaded, heat_per_second * .4, 1e-9, "load ledger drifted before the switch");

    // A fine-only run on the same grid must reproduce the fine phase within
    // discretization error, confirming the switch carried the field over.
    auto reference_config = c;
    reference_config.refinement.reset();
    reference_config.nx = 96;
    reference_config.ny = 64;
    Run fine_reference(reference_config);
    while (!fine_reference.done()) fine_reference.next();
    near(switched.frame().extrema.high, fine_reference.frame().extrema.high, 5e-3,
         "switched run disagrees with uniform fine reference");
    std::cout << "uniform switch hot_c=" << switched.frame().extrema.high
              << " reference=" << fine_reference.frame().extrema.high << '\n';
}

// --- Grammar --------------------------------------------------------------
void refinement_grammar() {
    std::istringstream source(
        "grid 4 4 2 2 1\n"
        "initial 20\n"
        "substrate 2 1\n"
        "clock .05 .2 .9 1e-12 500\n"
        "refine .4 8 8\n"
        "phase 0\n");
    const auto parsed = read_case(source);
    check(parsed.refinement.has_value(), "refine directive dropped");
    near((*parsed.refinement).at, .4, 0., "refine time");
    check((*parsed.refinement).nx == 8 && (*parsed.refinement).ny == 8, "refine counts");
    std::ostringstream out;
    write_case(out, parsed);
    check(out.str().find("refine 0.40000000000000002 8 8") != std::string::npos,
          "refine not serialized");

    auto invalid = testing::basic();
    invalid.refinement = Refinement{.4, 4, 4};
    fails([&] { validate(invalid); }, "repeats the initial grid");
    invalid = testing::basic();
    invalid.refinement = Refinement{.4, 2, 8};
    fails([&] { validate(invalid); }, "at least as fine");
    invalid = testing::basic();
    invalid.refinement = Refinement{.9, 8, 8};
    fails([&] { validate(invalid); }, "strictly inside");
    invalid = testing::basic();
    invalid.refinement = Refinement{.85, 8, 8};
    fails([&] { validate(invalid); }, "too little time");
}

// --- Probes on the boundary and with sliver overlap -----------------------
void boundary_and_sliver_probes() {
    // `corner` touches the west/south plate corner; `seam` is a tall thin
    // strip straddling the x=.34 material edge; `sliver` overlaps only a
    // sliver of cells near the y=.39 seam. All three must survive the switch.
    auto c = laminated(96, 64);
    c.probes = {{"corner", {0., 0., .01, .01}, 24.9},
                {"seam", {.335, .05, .345, .45}, 25.4},
                {"sliver", {.30, .385, .36, .395}, 26.0}};
    c.refinement = Refinement{.81, 192, 128};
    Run run(c);
    for (int i = 0; i < 3; ++i) run.next();
    auto before = run.state();
    const auto old_readings = run.state().probes;
    run.next();   // duplicate report on the fine grid, same physical instant
    const auto fine_readings = run.state().probes;
    check(fine_readings.size() == 3, "probe count changed at the switch");
    for (std::size_t i = 0; i < fine_readings.size(); ++i) {
        check(std::isfinite(fine_readings[i].last), "refined probe reading not finite");
        near(fine_readings[i].seconds_above, old_readings[i].seconds_above, 1e-12,
             "switch reset an excursion clock");
        near(fine_readings[i].first_above, old_readings[i].first_above, 1e-12,
             "switch moved a crossing time");
        check(fine_readings[i].low <= fine_readings[i].last &&
              fine_readings[i].last <= fine_readings[i].high, "probe range corrupted");
    }
    near(before.time, run.state().time, 0., "switch changed the instant");
    while (!run.done()) run.next();
    for (const auto& probe : run.state().probes)
        check(std::isfinite(probe.last) && probe.seconds_above >= 0.,
              "sliver or boundary probe ended invalid");
}

} // namespace

int main() {
    return testing::suite([] {
        switch_is_heat_neutral_and_keeps_uniformity();
        run_switch_reports_both_grids();
        probe_excursion_survives_switch();
        resume_before_and_after_switch_agree();
        uniform_source_control_matches_across_switch();
        boundary_and_sliver_probes();
        refinement_grammar();
        std::cout << "validated grid refinement switch, heat audit, probes and resume\n";
    });
}
