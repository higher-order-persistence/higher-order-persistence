#ifndef VPD_TIMING_HPP
#define VPD_TIMING_HPP

#include <chrono>
#include <stdexcept>

namespace vpd {

class Timer {
public:
    Timer() = default;

    void start() {
        running_ = true;
        start_time_ = clock_type::now();
    }

    double stop_seconds() {
        if (!running_) {
            throw std::logic_error("Timer was stopped before it was started.");
        }

        const auto stop_time = clock_type::now();
        running_ = false;

        return std::chrono::duration<double>(stop_time - start_time_).count();
    }

private:
    using clock_type = std::chrono::steady_clock;

    bool running_{false};
    clock_type::time_point start_time_{};
};

}  // namespace vpd

#endif