#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "g1_sdephs/sd_ephs_planner.hpp"

namespace {

constexpr char kWeights[] = "deploy/g1_sdephs_deploy/assets/sdephs_student.bin";
constexpr char kTrace[] = "deploy/g1_sdephs_deploy/tests/reference_trace.csv";
constexpr std::size_t kRows = 1650;
constexpr float kDt = 0.02f;
constexpr float kTolerance = 1e-4f;
constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;

std::array<float, 6> ParseRow(const std::string& line, std::size_t number) {
  std::istringstream stream(line);
  std::array<float, 6> row;
  for (std::size_t i = 0; i < row.size(); ++i) {
    char comma;
    if ((i > 0 && (!(stream >> comma) || comma != ',')) ||
        !(stream >> row[i]) || !std::isfinite(row[i])) {
      throw std::runtime_error("Invalid CSV row " + std::to_string(number));
    }
  }
  stream >> std::ws;
  if (!stream.eof()) {
    throw std::runtime_error("Extra fields in CSV row " +
                             std::to_string(number));
  }
  return row;
}

void CheckReset(g1_sdephs::SDEPHSPlanner& planner) {
  constexpr float kSpeed = 1.31f;
  planner.Reset();
  const auto initial = planner.Step(kSpeed, 0.0f, 0.0f);
  const auto first = planner.Step(kSpeed, 0.0f, kDt);
  planner.Reset();
  if (planner.CurrentReference() != initial ||
      planner.Step(kSpeed, 1.0f, kDt) != first) {
    throw std::runtime_error("Reset or yaw invariance check failed");
  }
}

void CheckParity(const std::string& weights, const std::string& trace) {
  using Clock = std::chrono::steady_clock;
  g1_sdephs::SDEPHSPlanner planner(weights);
  std::ifstream csv(trace);
  if (!csv) throw std::runtime_error("Cannot open trace: " + trace);
  std::string line;
  std::getline(csv, line);
  if (!line.empty() && line.back() == '\r') line.pop_back();
  if (line != "vx,wz,l_hip,l_knee,r_hip,r_knee") {
    throw std::runtime_error("Invalid reference trace header");
  }

  planner.Reset();
  Clock::duration elapsed{};
  double max_error = 0.0;
  double sum_squared = 0.0;
  std::size_t rows = 0;
  while (std::getline(csv, line)) {
    ++rows;
    const auto row = ParseRow(line, rows);
    const auto start = Clock::now();
    const auto angles = planner.Step(row[0], row[1], kDt);
    elapsed += Clock::now() - start;
    if (angles != planner.CurrentReference()) {
      throw std::runtime_error("Inconsistent current reference at row " +
                               std::to_string(rows));
    }
    for (std::size_t i = 0; i < angles.size(); ++i) {
      const double error = static_cast<double>(angles[i]) - row[i + 2];
      if (!std::isfinite(error)) {
        throw std::runtime_error("Non-finite error at row " +
                                 std::to_string(rows));
      }
      max_error = std::max(max_error, std::abs(error));
      sum_squared += error * error;
    }
  }
  if (!csv.eof() || rows != kRows) {
    throw std::runtime_error("Expected 1650 trace rows, read " +
                             std::to_string(rows));
  }

  CheckReset(planner);
  const double rmse = std::sqrt(sum_squared / (rows * 4));
  const double mean_us =
      std::chrono::duration<double, std::micro>(elapsed).count() / rows;
  std::cout << rows << " steps, " << std::scientific << std::setprecision(6)
            << "max abs " << max_error << " rad (" << max_error * kRadToDeg
            << " deg), RMSE " << rmse << " rad (" << rmse * kRadToDeg
            << " deg), mean " << std::fixed << std::setprecision(2) << mean_us
            << " us/step\n";
  if (max_error >= kTolerance) {
    throw std::runtime_error("Max absolute error must be below 1e-4 rad");
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  if (argc > 3) {
    std::cerr << "Usage: test_planner_parity [weights.bin [trace.csv]]\n";
    return EXIT_FAILURE;
  }
  try {
    CheckParity(argc > 1 ? argv[1] : kWeights, argc > 2 ? argv[2] : kTrace);
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "Parity test failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
