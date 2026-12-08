#include "thermal/run.hpp"
#include "thermal/numeric.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace thermal {
namespace {

Case checked(Case c) {
    validate(c);
    return c;
}

bool close(double first, double second) {
    const double scale = std::max({std::abs(first), std::abs(second), 1e-8});
    return std::abs(first - second) <= 8. * std::numeric_limits<double>::epsilon() * scale;
}

} // namespace

Run::Run(Case input)
    : input_(checked(std::move(input))), mesh_(input_), monitor_(mesh_, input_.probes),
      integrator_(mesh_, input_.numerics), phase_cache_(input_.phases.size()), initial_energy_(0.) {
    if (input_.refinement) build_fine();
    state_.grid = 0;
    state_.field.assign(mesh_.size(), input_.initial);
    state_.probes = monitor_.initial(state_.field);
    initial_energy_ = mesh_.energy(state_.field);
}

void Run::build_fine() {
    const auto& r = *input_.refinement;
    fine_mesh_ = std::make_unique<Mesh>(input_, r.nx, r.ny);
    fine_monitor_ = std::make_unique<Monitor>(*fine_mesh_, input_.probes);
    fine_integrator_ = std::make_unique<Integrator>(*fine_mesh_, input_.numerics);
    // The switch is pinned to the first report lattice point at or after the
    // requested time so both grids can report the same physical instant.
    std::size_t ordinal = 1;
    while (lattice_time(ordinal) < r.at) ++ordinal;
    switch_ordinal_ = ordinal;
    switch_time_ = lattice_time(ordinal);
}

const Mesh& Run::mesh() const noexcept { return state_.grid ? *fine_mesh_ : mesh_; }

Integrator& Run::solver() noexcept { return state_.grid ? *fine_integrator_ : integrator_; }

Monitor& Run::sensor() noexcept { return state_.grid ? *fine_monitor_ : monitor_; }

double Run::lattice_time(std::size_t ordinal) const {
    if (ordinal > max_steps) throw std::invalid_argument("report ordinal outside budget");
    const double nominal = double(ordinal) * input_.numerics.output;
    const double final_time = input_.numerics.end;
    return nominal < final_time && !close(nominal, final_time) ? nominal : final_time;
}

double Run::report_time(std::size_t ordinal) const {
    if (!input_.refinement || ordinal <= switch_ordinal_)
        return lattice_time(ordinal);
    // One extra report is owed by the duplicated switch boundary.
    return lattice_time(ordinal - 1);
}

std::size_t Run::phase_index(double time) const {
    if (!std::isfinite(time) || time < 0. || time > input_.numerics.end)
        throw std::invalid_argument("time outside project clock");
    const auto& phases = input_.phases;
    auto next = std::upper_bound(phases.begin(), phases.end(), time,
        [](double instant, const Phase& phase) { return instant < phase.start; });
    return static_cast<std::size_t>(next - phases.begin() - 1);
}

void Run::select_phase(std::size_t number) {
    if (phase_cache_ == number) return;
    forcing_ = mesh().forcing(input_.phases[number]);
    phase_cache_ = number;
}

void Run::refine_grid() {
    Field moved = resample(mesh_, *fine_mesh_, state_.field);
    const double before = mesh_.energy(state_.field);
    const double after = fine_mesh_->energy(moved);
    state_.remap_step = after - before;
    state_.field.swap(moved);
    state_.grid = 1;
    // Carry probe readings onto the new footprint without resetting the
    // accumulated excursion clock; only the sampled value moves.
    const auto carried = sensor().temperatures(state_.field);
    for (std::size_t i = 0; i < state_.probes.size(); ++i) {
        if (!std::isfinite(carried[i])) throw std::runtime_error("refined probe reading is not finite");
        // The sampled value is replaced; the excursion clock and range survive.
        state_.probes[i].last = carried[i];
        state_.probes[i].low = std::min(state_.probes[i].low, carried[i]);
        state_.probes[i].high = std::max(state_.probes[i].high, carried[i]);
    }
}

Frame Run::frame() const {
    const Mesh& active = mesh();
    const double energy = active.energy(state_.field);
    Sum received;
    received.add(state_.balance.load);
    for (double edge : state_.balance.edges)
        received.add(edge);
    // The switch heat is audited only on the first refined-grid report; later
    // frames show no in-step heat transfer at the boundary.
    const bool switch_frame = input_.refinement && state_.grid == 1 &&
                              state_.ordinal == switch_ordinal_ + 1 &&
                              state_.time == switch_time_;
    // The field closure strips the one-time remap so only physical exchange
    // remains; `switch_heat_j` reports that stripped amount.
    const double remap = state_.grid ? state_.remap_step : 0.;
    return {state_.time, state_.ordinal, phase_index(state_.time), active.nx, active.ny,
            extrema(state_.field), energy, switch_frame ? state_.remap_step : 0.,
            (energy - initial_energy_) - received.get() - remap};
}

void Run::integrate_to(double goal) {
    const auto phase = phase_index(state_.time);
    const double phase_end = phase + 1 < input_.phases.size()
                           ? input_.phases[phase + 1].start : input_.numerics.end;
    const double next_time = std::min({goal, phase_end, state_.time + input_.numerics.step});
    select_phase(phase);
    try {
        const auto heat = solver().step(forcing_, state_.time, next_time, state_.field);
        sensor().accept(heat, state_.field, state_.balance, state_.probes);
    } catch (const std::exception& failure) {
        throw std::runtime_error("phase " + std::to_string(phase) +
                                 " at time " + std::to_string(state_.time) + ": " + failure.what());
    }
    state_.time = next_time;
}

Frame Run::next() {
    if (done()) throw std::logic_error("cannot advance a completed run");
    // Right after the old-grid report at the switch instant, hand out the
    // matching new-grid report without advancing further physics.
    if (input_.refinement && state_.grid == 0 && state_.time == switch_time_ &&
        state_.ordinal == switch_ordinal_) {
        refine_grid();
        ++state_.ordinal;
        phase_cache_ = input_.phases.size();   // forcing must be rebuilt on the new grid
        return frame();
    }
    const double goal = report_time(state_.ordinal + 1);
    while (state_.time < goal) {
        if (state_.balance.steps == max_steps)
            throw std::runtime_error("run exceeded step budget");
        integrate_to(goal);
    }
    ++state_.ordinal;
    return frame();
}

void Run::resume(State state) {
    const bool switch_boundary = input_.refinement && state.grid == 1 &&
                                 state.ordinal == switch_ordinal_ + 1 &&
                                 state.time == switch_time_;
    if (!std::isfinite(state.time) || state.time < 0. ||
        state.time != report_time(state.ordinal) ||
        ((state.ordinal != 0 && report_time(state.ordinal - 1) == state.time) && !switch_boundary))
        throw std::runtime_error("checkpoint is not at its declared report boundary");
    if (state.grid > 1) throw std::runtime_error("checkpoint grid flag is out of range");
    const Mesh& grid = state.grid ? *fine_mesh_ : mesh_;
    if (!input_.refinement && state.grid) throw std::runtime_error("case has no refined grid");
    if (input_.refinement && state.grid == 0 && state.time > switch_time_)
        throw std::runtime_error("checkpoint on the old grid lies beyond the switch");
    if (input_.refinement && state.grid == 1 && state.time < switch_time_)
        throw std::runtime_error("checkpoint on the refined grid precedes the switch");
    if (state.field.size() != grid.size())
        throw std::runtime_error("checkpoint grid size differs");
    if (state.balance.steps < state.ordinal)
        throw std::runtime_error("checkpoint stored fewer steps than reports");
    if (!std::isfinite(state.remap_step))
        throw std::runtime_error("checkpoint switch heat is not finite");
    all_finite(state.field, "checkpoint temperature is not finite");
    const Monitor& grid_monitor = state.grid ? *fine_monitor_ : monitor_;
    grid_monitor.validate_history(state.field, state.time, state.balance, state.probes);
    const auto& audit = state.balance;
    const double final_energy = grid.energy(state.field);
    Sum exchanges;
    exchanges.add(audit.load);
    double scale = std::max({1., std::abs(initial_energy_), std::abs(final_energy), std::abs(audit.stored)});
    for (double edge : audit.edges) {
        exchanges.add(edge);
        scale = std::max(scale, std::abs(edge));
    }
    const double drift = 512. * std::numeric_limits<double>::epsilon() * scale
                       * (1. + std::sqrt(double(audit.steps)));
    const double remap = state.grid ? state.remap_step : 0.;
    if (!std::isfinite(final_energy) ||
        std::abs((final_energy - initial_energy_) - audit.stored - remap) > drift ||
        std::abs((audit.stored - exchanges.get()) - audit.signed_error) > drift)
        throw std::runtime_error("checkpoint thermal inventory disagrees with ledger");
    state_ = std::move(state);
    phase_cache_ = input_.phases.size();   // rebuild forcing on the restored grid
}

} // namespace thermal
