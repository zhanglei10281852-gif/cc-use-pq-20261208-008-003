#pragma once
#include "thermal/monitor.hpp"
#include <filesystem>
#include <memory>

namespace thermal {

struct State {
    double time = 0;
    std::size_t ordinal = 0;
    std::size_t grid = 0;          // 0 = initial grid, 1 = refined grid
    double remap_step = 0;         // heat moved by the most recent switch
    Field field;
    Balance balance;
    std::vector<ProbeState> probes;
};

struct Frame {
    double time;
    std::size_t ordinal;
    std::size_t stage;
    std::size_t grid_nx, grid_ny;
    Extremum extrema;
    double energy;
    double switch_j;
    double recomputed_balance;
};

class Run {
public:
    explicit Run(Case input);
    const State& state() const noexcept { return state_; }
    const Case& config() const noexcept { return input_; }
    const Mesh& mesh() const noexcept;
    bool fine_grid() const noexcept { return state_.grid != 0; }
    bool done() const noexcept { return state_.time >= input_.numerics.end; }
    std::size_t phase_index(double time) const;
    double report_time(std::size_t ordinal) const;
    size_t grid_switch_ordinal() const noexcept { return input_.refinement ? switch_ordinal_ : 0; }
    Frame frame() const;
    Frame next();
    void resume(State state);
private:
    void select_phase(std::size_t number);
    void build_fine();
    void refine_grid();
    void integrate_to(double goal);
    double lattice_time(std::size_t ordinal) const;
    Integrator& solver() noexcept;
    Monitor& sensor() noexcept;

    Case input_;
    Mesh mesh_;
    std::unique_ptr<Mesh> fine_mesh_;
    Monitor monitor_;
    std::unique_ptr<Monitor> fine_monitor_;
    Integrator integrator_;
    std::unique_ptr<Integrator> fine_integrator_;
    State state_;
    Forcing forcing_;
    std::size_t phase_cache_;
    std::size_t switch_ordinal_ = 0;
    double switch_time_ = 0;
    double initial_energy_;
};

void write_header(std::ostream& out, const Case& input);
void write_frame(std::ostream& out, const Frame& frame, const State& state);
void write_field(std::ostream& out, const Run& run);
void save_checkpoint(const std::filesystem::path& target, const Run& run);
State read_checkpoint(std::istream& in, const Case& input);

} // namespace thermal
