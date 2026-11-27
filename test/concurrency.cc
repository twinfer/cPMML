
/*******************************************************************************
 * Concurrent-scoring regression test.
 *
 * R3 in the review was that scoring was not thread-safe despite the
 * thread-local indexer design: the per-model string map was mutated during
 * scoring, and OMP worker threads scored against whichever indexer happened to
 * be active on their thread. Both are fixed -- since P5 the document's
 * StringPool is frozen when parsing ends and only read while scoring, and
 * every entry point (and every OMP segment worker) scores in a StringScope
 * whose arena is its thread's -- but nothing in the suite would notice if
 * either regressed, because a data race does not fail a single-threaded
 * fixture.
 *
 * The assertion is not "it did not crash", which a race passes almost every
 * time. It is that every concurrent answer is identical to the single-threaded
 * one: an interning race shows up as a categorical value getting a different
 * code, which changes the prediction rather than the process's health.
 *
 * Run it under `cmake -DSANITIZE=thread`. That is where it earns its keep:
 * reintroduce the R3 defect -- delete the frozen check in
 * cpmml::StringScope::rep -- and a plain Release build passes this test every
 * time, while the same binary built with -fsanitize=thread reports the race and
 * fails the divergence assertion as well.
 *******************************************************************************/

#include <atomic>
#include <fstream>
#include <iterator>
#include <sstream>
#include <typeinfo>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "cPMML.h"
#include "utils/csvreader.h"

static std::atomic<int> failures{0};

#define CHECK(cond)                                                             \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " << #cond      \
                << "\n";                                                        \
      ++failures;                                                               \
    }                                                                           \
  } while (0)

static const int THREADS = 8;
static const int ROUNDS = 4;

static std::vector<cpmml::Input> read_inputs(const std::string& csv_path) {
  std::vector<cpmml::Input> inputs;
  CSVReader reader(csv_path);

  while (true) {
    const auto row = reader.read();
    if (row.empty()) break;

    cpmml::Input input;
    // An empty cell is a missing input, left out (design P6.8, B37).
    for (const auto& [field, value] : row)
      if (!value.empty()) input[field] = value;
    inputs.push_back(std::move(input));
  }

  return inputs;
}

/**
 * A categorical value the DataDictionary never saw, tagged so that no two
 * callers ever present the same string. That distinctness is the whole point:
 * this is the case that used to mutate the shared string map mid-scoring, and
 * if every thread asked for a string some earlier thread had already interned,
 * the concurrent path would only ever read and the race would not arise.
 *
 * The contract being asserted is that an unseen category is not any known
 * category, whatever it spells -- so scoring with tag "t3" must give exactly
 * what scoring with tag "baseline" gave.
 */
static std::vector<cpmml::Input> with_unseen_categories(const std::vector<cpmml::Input>& inputs,
                                                        const std::string& field, const std::string& tag) {
  std::vector<cpmml::Input> result = inputs;
  for (size_t i = 0; i < result.size(); i++)
    if (result[i].count(field)) result[i][field] = "unseen_" + tag + "_" + std::to_string(i);

  return result;
}

static std::vector<std::string> score_all(const cpmml::Model& model, const std::vector<cpmml::Input>& inputs) {
  std::vector<std::string> results;
  results.reserve(inputs.size());
  for (const auto& input : inputs) {
    try {
      results.push_back(model.evaluate(input).as_string());
    } catch (const cpmml::Exception& exception) {
      // A row that cannot be scored must fail the same way on every thread, so
      // the failure is part of the answer being compared -- but by type, not by
      // message: the message embeds the offending sample, which by construction
      // differs between one caller's unseen categories and another's.
      results.push_back(std::string("!") + typeid(exception).name());
    }
  }

  return results;
}

static void concurrent_scoring_matches_serial(const std::string& model_path, const std::string& csv_path,
                                              const std::string& categorical_field) {
  cpmml::Model model(model_path, true);

  const std::vector<cpmml::Input> known = read_inputs(csv_path);
  CHECK(!known.empty());

  // Two baselines, both single-threaded: the rows as given, and the same rows
  // with categorical values nothing has ever seen.
  const std::vector<std::string> expected_known = score_all(model, known);
  const std::vector<std::string> expected_unseen =
      score_all(model, with_unseen_categories(known, categorical_field, "baseline"));

  std::vector<std::thread> workers;
  for (int t = 0; t < THREADS; t++)
    workers.emplace_back([&, t] {
      for (int round = 0; round < ROUNDS; round++) {
        if (score_all(model, known) != expected_known) {
          std::cerr << "FAIL concurrent scoring diverged from serial scoring\n";
          ++failures;
          return;
        }

        // Each thread, each round, presents strings no one has interned.
        const std::string tag = "t" + std::to_string(t) + "r" + std::to_string(round);
        if (score_all(model, with_unseen_categories(known, categorical_field, tag)) != expected_unseen) {
          std::cerr << "FAIL an unseen category scored differently depending on how it was spelled\n";
          ++failures;
          return;
        }
      }
    });

  for (auto& worker : workers) worker.join();
}

/**
 * Parsing sets the thread-local active indexer, so two models being built at
 * once on different threads must not see each other's. The guard in
 * ModelBuilder restores the previous value on every exit path; without it the
 * second model's fields could be interned into the first model's map.
 */
static void concurrent_loading_is_isolated(const std::string& model_path, const std::string& csv_path) {
  const std::vector<cpmml::Input> inputs = read_inputs(csv_path);
  const std::vector<std::string> expected = score_all(cpmml::Model(model_path, true), inputs);

  std::vector<std::thread> workers;
  for (int t = 0; t < THREADS; t++)
    workers.emplace_back([&model_path, &inputs, &expected] {
      for (int round = 0; round < ROUNDS; round++) {
        cpmml::Model model(model_path, true);
        if (score_all(model, inputs) != expected) {
          std::cerr << "FAIL a model built concurrently scored differently\n";
          ++failures;
          return;
        }
      }
    });

  for (auto& worker : workers) worker.join();
}

/**
 * Model::from_buffer and from_stream (design P6.47) on many threads at once:
 * one shared, read-only zip buffer, and each thread's own XML text, which it
 * overwrites as soon as the model is built. Every model must score as the
 * one loaded by path.
 */
static void concurrent_loading_from_memory(const std::string& model_path, const std::string& csv_path) {
  const std::vector<cpmml::Input> inputs = read_inputs(csv_path);
  const std::vector<std::string> expected = score_all(cpmml::Model(model_path, true), inputs);

  std::ifstream file(model_path, std::ios::binary);
  const std::string zip((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  CHECK(!zip.empty());

  std::vector<std::thread> workers;
  for (int t = 0; t < THREADS; t++)
    workers.emplace_back([&, t] {
      for (int round = 0; round < ROUNDS; round++) {
        const bool from_stream = (t + round) % 2 == 1;
        cpmml::Model model;
        if (from_stream) {
          std::istringstream in(zip, std::ios::in | std::ios::binary);
          model = cpmml::Model::from_stream(in);
        } else {
          std::string own = zip;
          model = cpmml::Model::from_buffer(own);
          own.assign(own.size(), '#');
        }
        if (score_all(model, inputs) != expected) {
          std::cerr << "FAIL a model loaded from memory concurrently scored differently\n";
          ++failures;
          return;
        }
      }
    });

  for (auto& worker : workers) worker.join();
}

/**
 * Result::targets() and Result::target() (design P6.48): every Result of a
 * model points at the model's one list of target names (InternalScore::
 * target_names, interned for the process, no shared reference count); a
 * Result keeps naming them after its Model is gone. Each thread scores into
 * Results it keeps, reads them while the others score, and one Result is
 * read by every thread at once; after the Model is destroyed every kept
 * Result still names the model's targets and its target's prediction is its
 * own.
 */
static void concurrent_results_share_target_names(const std::string& model_path, const std::string& csv_path) {
  const std::vector<cpmml::Input> inputs = read_inputs(csv_path);
  std::vector<std::vector<cpmml::Result>> kept(THREADS);
  std::vector<std::string> names;
  {
    const cpmml::Model model(model_path, true);
    names = model.target_names();
    CHECK(names.size() == 1);
    if (names.size() != 1) return;
    const std::vector<std::string> expected = score_all(model, inputs);
    cpmml::Result shared;
    for (const auto& input : inputs) {
      try {
        shared = model.evaluate(input);
        break;
      } catch (const cpmml::Exception&) {
      }
    }
    std::vector<std::thread> workers;
    for (int t = 0; t < THREADS; t++)
      workers.emplace_back([&, t] {
        for (int round = 0; round < ROUNDS; round++) {
          if (shared.targets() != names || shared.target(names.front()).as_string() != shared.as_string()) {
            std::cerr << "FAIL a shared Result named its targets differently\n";
            ++failures;
            return;
          }
          for (size_t i = 0; i < inputs.size(); i++) {
            try {
              const cpmml::Result result = model.evaluate(inputs[i]);
              if (result.targets() != names || result.target(names.front()).as_string() != expected[i]) {
                std::cerr << "FAIL a concurrent Result named its targets differently\n";
                ++failures;
                return;
              }
              if (round == 0) kept[t].push_back(result);
            } catch (const cpmml::Exception&) {
            }
          }
        }
      });
    for (auto& worker : workers) worker.join();
  }
  for (const auto& results : kept)
    for (const auto& result : results)
      CHECK(result.targets() == names && result.target(names.front()).as_string() == result.as_string());
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: concurrency.exe <model.zip> <dataset.csv> [categorical-field]\n";
    return 2;
  }

  const std::string categorical_field = argc > 3 ? argv[3] : "";
  // Under a sanitizer the two phases have to be separable: a report naming a
  // heap block is useless if a model built on the main thread in one phase can
  // have had its address reused by a model built on a worker in the other.
  const std::string phase = argc > 4 ? argv[4] : "all";

  if (phase == "all" || phase == "score") concurrent_scoring_matches_serial(argv[1], argv[2], categorical_field);
  if (phase == "all" || phase == "score") concurrent_results_share_target_names(argv[1], argv[2]);
  if (phase == "all" || phase == "load") concurrent_loading_is_isolated(argv[1], argv[2]);
  if (phase == "all" || phase == "load") concurrent_loading_from_memory(argv[1], argv[2]);

  if (failures > 0) {
    std::cerr << failures << " assertion(s) failed\n";
    return 1;
  }
  std::cout << "concurrency: all checks passed\n";
  return 0;
}
