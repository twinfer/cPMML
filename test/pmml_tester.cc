
/*******************************************************************************
 * Unified test harness for all cPMML model types.
 *
 * Usage: pmml_tester.exe <model.zip> <fixture.csv> [--locale <name>]
 *
 * Mode is determined by model.mining_function():
 *   "TIMESERIES"         →  forecast mode
 *   "ASSOCIATION_RULES"  →  transactional or scoring mode (auto-detected)
 *   otherwise            →  scoring mode
 *
 * In scoring mode the fixture's output_name() column, its target column (the
 * predicted value, as JPMML writes it; an input when the model has a residual
 * OutputField) and every OutputField column are checked. An output_name()
 * cell "INVALID" expects an invalid result for the record: evaluate() must
 * throw cpmml::InvalidValueException (MiningSchema.html returnInvalid: "the
 * model should return a value indicating an invalid result"; design Q2, a
 * failed cast, and §2.8), and the row's other cells are not checked. JPMML
 * scores no such record, which its output cannot express.
 *
 * Cells (design P6.8, B37, B58): an empty cell or "N/A" in an input column is
 * a missing input, left out of the input (an absent field: DataDictionary.html
 * "Input value is missing, for example, if a database column contains a null
 * value"); a quoted empty cell, `""`, is the empty string, passed as "" (the
 * empty string of a string field, a malformed value of any other type). In an
 * expected column an empty cell asserts nothing, "N/A" asserts no value (the
 * output is absent; an empty string is a value and fails it), and `""` asserts
 * the empty string (a string output present and empty). A quoted empty cell in
 * the target column of a model without a residual asserts nothing: a
 * prediction cannot be the empty string through Result::as_string.
 *
 * --locale installs a host locale before scoring: results must be identical
 * under a comma-decimal locale. Exits 77 (ctest SKIP) if it is unavailable.
 *
 * pmml_tester.exe <model.zip> <inputs.csv> --dump <out.csv> writes the
 * predicted value and every OutputField as text instead of checking a fixture
 * (see run_dump; used by tools/cross-validate-text.py and
 * tools/fixture-dump-diff.sh), or for a time-series model the forecast (and
 * variance) of every step of the fixture (run_dump_forecast).
 *******************************************************************************/

#include <algorithm>
#include <clocale>
#include <fstream>
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <locale>
#include <pugixml.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cPMML.h"
#include "utils/csvreader.h"
#include "utils/utils.h"
#if __has_include("utils/xml_namespace.h")
#include "utils/xml_namespace.h"
#endif

static const double REL_TOL = 0.001;
static const double ABS_TOL = 1e-9;

static bool within_tolerance(double actual, double expected) {
  // NaN is an expectation, not an error. A model type for which PMML defines no
  // predictive variance reports NaN rather than inventing a number, and the
  // fixture asserts exactly that.
  if (std::isnan(expected)) return std::isnan(actual);
  // An infinite expectation has no relative error: inf - inf is NaN.
  if (std::isinf(expected)) return actual == expected;
  double err = std::abs(actual - expected);
  double rel = (std::abs(expected) > ABS_TOL) ? (err / std::abs(expected)) : err;
  return rel <= REL_TOL;
}

// An expected value as the oracle printed it. ::to_double reads the XSD
// lexical form only, which is right for PMML text and inputs but not for the
// fixtures: they carry what Java ("Infinity", "-Infinity") or Python ("nan",
// "inf") printed. Throws ParsingException for text that is not a number, which
// the callers catch to mean "compare as a string".
static double expected_double(const std::string& text) {
  if (text == "nan" || text == "NaN") return std::numeric_limits<double>::quiet_NaN();
  if (text == "inf" || text == "Infinity") return std::numeric_limits<double>::infinity();
  if (text == "-inf" || text == "-Infinity") return -std::numeric_limits<double>::infinity();
  return to_double(text);
}

// The input of the CSV row `reader` read last (see the header): an empty or
// N/A cell is left out (missing), a quoted empty cell is the empty string.
static cpmml::Input to_input(const std::unordered_map<std::string, std::string>& row, const CSVReader& reader) {
  cpmml::Input input;
  for (const auto& [k, v] : row)
    if (v != "N/A" && (!v.empty() || reader.quoted_empty(k))) input[k] = v;
  return input;
}

// ---- scoring mode -----------------------------------------------------------

// Checks every column of `row` other than the predicted one against the
// OutputFields of `result`, on scored rows and on no-prediction rows alike.
//   - empty cell: not asserted (input columns, and hand-written fixtures that
//     leave an output unspecified);
//   - "N/A" (the oracle's missing value): the output must be absent; the
//     empty string is a value (P6.8, B58) and fails it;
//   - `""` (a quoted empty cell): the output must be the empty string;
//   - anything else: the output must be present and match (numeric outputs
//     within tolerance, string outputs exactly).
static bool check_other_outputs(const cpmml::Result& result, const std::unordered_map<std::string, std::string>& row,
                                const std::string& out_col, const std::unordered_set<std::string>& declared_outputs,
                                const CSVReader& reader) {
  const auto nout = result.num_outputs();
  const auto sout = result.str_outputs();
  for (const auto& [col, expected_val] : row) {
    if (col == out_col) continue;

    auto nit = nout.find(col);
    auto sit = sout.find(col);

    if (expected_val.empty()) {
      if (!reader.quoted_empty(col) || !declared_outputs.count(col)) continue;
      if (sit == sout.end() || !sit->second.empty()) {
        std::cerr << "output '" << col << "': predicted: "
                  << (sit != sout.end() ? sit->second : nit != nout.end() ? std::to_string(nit->second) : "no value")
                  << "  expected: the empty string  sample: " << to_string(row) << std::endl;
        return false;
      }
      continue;
    }

    if (expected_val == "N/A") {
      if (nit != nout.end()) {
        std::cerr << "output '" << col << "': predicted: " << nit->second << "  expected: no value"
                  << "  sample: " << to_string(row) << std::endl;
        return false;
      }
      if (sit != sout.end()) {
        std::cerr << "output '" << col << "': predicted: \"" << sit->second << "\"  expected: no value"
                  << "  sample: " << to_string(row) << std::endl;
        return false;
      }
      continue;
    }

    // A declared OutputField that produced nothing is a failure, not a
    // column to skip. Without this an evaluator that silently stopped
    // emitting an output passed every fixture that asserted it.
    if (declared_outputs.count(col) && nit == nout.end() && sit == sout.end()) {
      std::cerr << "output '" << col << "': model declares it but produced no value"
                << "  expected: " << expected_val << "  sample: " << to_string(row) << std::endl;
      return false;
    }

    if (nit != nout.end()) {
      try {
        if (!within_tolerance(nit->second, expected_double(expected_val))) {
          std::cerr << "output '" << col << "': predicted: " << nit->second << "  expected: " << expected_val
                    << "  sample: " << to_string(row) << std::endl;
          return false;
        }
      } catch (const cpmml::ParsingException&) {
        // A boolean OutputField is held as 1 or 0 and written true/false.
        if ((expected_val == "true" || expected_val == "false") && (nit->second != 0) != (expected_val == "true")) {
          std::cerr << "output '" << col << "': predicted: " << nit->second << "  expected: " << expected_val
                    << "  sample: " << to_string(row) << std::endl;
          return false;
        }
      }
      continue;
    }

    if (sit != sout.end() && sit->second != expected_val) {
      std::cerr << "output '" << col << "': predicted: " << sit->second << "  expected: " << expected_val
                << "  sample: " << to_string(row) << std::endl;
      return false;
    }
  }
  return true;
}

// The fixture's document as the library reads it: since P6.49 its PMML
// elements without their namespace prefix and its foreign elements removed
// (utils/xml_namespace.h), so that a prefixed fixture has the same columns as
// its unprefixed copy. tools/fixture-dump-diff.sh builds this file over older
// revisions, which have no such header: there the document is read as is.
static void load_document(const std::string& model_zip, pugi::xml_document& xml) {
  const std::vector<char> document = read_file(model_zip, true);
  if (!xml.load_string(document.data())) throw std::runtime_error("cannot parse " + model_zip);
#if __has_include("utils/xml_namespace.h")
  const cpmml::xml::Namespaces namespaces = cpmml::xml::normalize_namespaces(
      std::string_view(document.data(), document.size()), xml.document_element().name());
  if (namespaces.changed && !xml.load_string(namespaces.text.data()))
    throw std::runtime_error("cannot parse the normalized " + model_zip);
#endif
}

// The OutputFields declared inside a Segment, at any depth, other than those
// named like a DataField (a fixture column of that name is an input). A
// MiningModel may return them (selectFirst, selectAll, modelChain), and
// model.output_names() lists only the top-level ones: without these a fixture
// column asserting a segment field passed whenever the field was missing.
static std::unordered_set<std::string> segment_output_names(const std::string& model_zip) {
  std::unordered_set<std::string> names;
  pugi::xml_document xml;
  load_document(model_zip, xml);
  const pugi::xml_node pmml = xml.child("PMML");
  std::unordered_set<std::string> data_fields;
  for (const auto& field : pmml.child("DataDictionary").children("DataField"))
    data_fields.insert(field.attribute("name").value());
  for (const auto& node : pmml.select_nodes("//Segment//Output/OutputField")) {
    const std::string name = node.node().attribute("name").value();
    if (!data_fields.count(name)) names.insert(name);
  }
  return names;
}

// Whether the model element of the document predicts a number:
// functionName="regression", which an AnomalyDetectionModel has too (its
// mining_function() says CLASSIFICATION). Its predicted value is compared
// within tolerance; any other prediction is text.
static bool predicts_number(const std::string& model_zip) {
  pugi::xml_document xml;
  load_document(model_zip, xml);
  for (const auto& child : xml.child("PMML").children())
    if (child.attribute("functionName")) return std::string(child.attribute("functionName").value()) == "regression";
  return false;
}

// The model element of the document (the first child of PMML with a
// functionName) and its target field: the MiningField with
// usageType="target" (or the deprecated "predicted"), "" when there is none
// (clustering, say).
static pugi::xml_node model_element(const pugi::xml_node& pmml) {
  for (const auto& child : pmml.children())
    if (child.attribute("functionName")) return child;
  return {};
}

static std::string target_name(const pugi::xml_node& top) {
  for (const auto& field : top.child("MiningSchema").children("MiningField")) {
    const std::string usage = field.attribute("usageType").value();
    if (usage == "target" || usage == "predicted") return field.attribute("name").value();
  }
  return "";
}

// The fixture column that holds the predicted value of the target field, as
// JPMML's EvaluationExample writes it ("the values expected to be computed by
// the model", MiningSchema.html), or "" when no such column is asserted. A
// model with a residual OutputField at any depth needs the actual value of
// the target as an input ("in order for residual values to be computed the
// input data must include target values", Output.html), so in its fixture the
// target column is that input, not a prediction, and is not checked.
static std::string target_column(const std::string& model_zip) {
  pugi::xml_document xml;
  load_document(model_zip, xml);
  const pugi::xml_node pmml = xml.child("PMML");
  if (pmml.select_node("//Output/OutputField[@feature='residual']")) return "";
  return target_name(model_element(pmml));
}

// Checks the target column of a fixture row against the predicted value.
//   - empty cell: not asserted;
//   - "N/A": the model must give no prediction;
//   - anything else: the prediction's text must be the cell's exactly, or,
//     for a model that predicts a number, its value within tolerance.
static bool check_target(const cpmml::Result& result, const std::unordered_map<std::string, std::string>& row,
                         const std::string& target_col, const bool numeric_prediction) {
  const auto it = row.find(target_col);
  if (it == row.end() || it->second.empty()) return true;
  const std::string& expected = it->second;
  const std::string predicted = result.as_string();
  bool ok;
  if (expected == "N/A") {
    ok = predicted.empty();
  } else {
    ok = (predicted == expected);
    if (!ok && numeric_prediction && !predicted.empty() && !is_double_min(result.as_double())) {
      try {
        ok = within_tolerance(result.as_double(), expected_double(expected));
      } catch (const cpmml::ParsingException&) {}
    }
  }
  if (!ok)
    std::cerr << "target '" << target_col << "': predicted: " << (predicted.empty() ? "no prediction" : predicted)
              << "  expected: " << expected << "  sample: " << to_string(row) << std::endl;
  return ok;
}

static int run_score(cpmml::Model& model, CSVReader& reader, std::unordered_map<std::string, std::string> row,
                     const std::string& model_zip) {
  const std::string out_col = model.output_name();
  const bool numeric_prediction = predicts_number(model_zip);
  const auto names = model.output_names();
  std::unordered_set<std::string> declared_outputs(names.cbegin(), names.cend());
  for (const auto& name : segment_output_names(model_zip)) declared_outputs.insert(name);
  // The target column, when the fixture has one and it is not the predicted
  // column already checked below.
  std::string target_col = target_column(model_zip);
  if (target_col == out_col || !row.count(target_col)) target_col.clear();

  if (!row.count(out_col)) {
    std::cerr << "output column '" << out_col << "' not found in fixture CSV" << std::endl;
    return -1;
  }

  while (!row.empty()) {
    const std::string& expected = row.at(out_col);

    if (expected == "INVALID") {
      try {
        const cpmml::Result result = model.evaluate(to_input(row, reader));
        std::cerr << "predicted: " << (result.as_string().empty() ? "no prediction" : result.as_string())
                  << "  expected: an invalid result (InvalidValueException)  sample: " << to_string(row) << std::endl;
        return -1;
      } catch (const cpmml::InvalidValueException&) {
      }
      row = reader.read();
      continue;
    }

    // The oracle emits "N/A" (and hand-written fixtures leave the cell blank)
    // when the model yields no prediction: require the same of cPMML rather
    // than skipping the row.
    // The other output columns of such a row are still checked: a model that
    // gives no prediction can still emit (wrong) probabilities.
    // A quoted empty cell: the output column, an OutputField, is the empty
    // string (P6.8, B58).
    if (expected.empty() && reader.quoted_empty(out_col)) {
      const cpmml::Result result = model.evaluate(to_input(row, reader));
      const auto sout = result.str_outputs();
      const auto sit = sout.find(out_col);
      if (sit == sout.end() || !sit->second.empty()) {
        std::cerr << "predicted: " << (sit != sout.end() ? sit->second : "no value")
                  << "  expected: the empty string  sample: " << to_string(row) << std::endl;
        return -1;
      }
      if (!target_col.empty() && !check_target(result, row, target_col, numeric_prediction)) return -1;
      if (!check_other_outputs(result, row, out_col, declared_outputs, reader)) return -1;
      row = reader.read();
      continue;
    }

    if (expected.empty() || expected == "N/A") {
      const cpmml::Result result = model.evaluate(to_input(row, reader));
      const std::string predicted = result.as_string();
      if (!predicted.empty()) {
        std::cerr << "predicted: " << predicted << "  expected: no prediction"
                  << "  sample: " << to_string(row) << std::endl;
        return -1;
      }
      if (!target_col.empty() && !check_target(result, row, target_col, numeric_prediction)) return -1;
      if (!check_other_outputs(result, row, out_col, declared_outputs, reader)) return -1;
      row = reader.read();
      continue;
    }

    cpmml::Result result = model.evaluate(to_input(row, reader));

    // The predicted value is compared as a number, within tolerance, only
    // where it is one: the prediction of a regression model, or an output
    // column that is a numeric OutputField (a probability named as the
    // output). Everything else -- a class label, a cluster id, a
    // selectAll collection, a string OutputField -- is text, and the text
    // must be the oracle's exactly: "1.0" for the class value="1" of a double
    // target, as JPMML writes it, is not "1".
    bool ok = (result.as_string() == expected);
    const auto nout = result.num_outputs();
    const auto nit = nout.find(out_col);
    if (!ok && nit != nout.end()) {
      try {
        ok = within_tolerance(nit->second, expected_double(expected));
      } catch (const cpmml::ParsingException&) {}
    } else if (!ok && numeric_prediction && !is_double_min(result.as_double())) {
      try {
        ok = within_tolerance(result.as_double(), expected_double(expected));
      } catch (const cpmml::ParsingException&) {}
    }
    if (!ok) {
      const auto sout = result.str_outputs();
      auto sit = sout.find(out_col);
      if (sit != sout.end())
        ok = (sit->second == expected);
    }

    if (!ok) {
      std::cerr << "predicted: " << result.as_string() << "  expected: " << expected << "  sample: " << to_string(row)
                << std::endl;
      return -1;
    }

    if (!target_col.empty() && !check_target(result, row, target_col, numeric_prediction)) return -1;

    // Verify every other oracle column the model claims to produce
    // (probability/transformedValue/... OutputFields keyed by name).
    if (!check_other_outputs(result, row, out_col, declared_outputs, reader)) return -1;
    row = reader.read();
  }
  return 0;
}

// ---- transactional scoring mode ---------------------------------------------

static int run_transactional(cpmml::Model& model, CSVReader& reader,
                              std::unordered_map<std::string, std::string> row) {
  const std::string out_col = model.output_name();

  if (!row.count(out_col)) {
    std::cerr << "output column '" << out_col << "' not found in fixture CSV" << std::endl;
    return -1;
  }

  // Detect item column.  Prefer a column literally named "item" (standard
  // JPMML fixture name).  Fallback: score with a real item to discover all
  // output columns, then pick the first non-transaction/non-output column.
  std::string item_col;
  if (row.count("item"))
    item_col = "item";

  if (item_col.empty()) {
    // Discover output columns via a trial score with the first row's value
    // in every candidate column.  Empty-basket scoring may not produce all
    // output fields, so we try each non-transaction column as item.
    std::unordered_set<std::string> output_cols;
    output_cols.insert(out_col);
    for (const auto& [k, v] : row) {
      if (k == "transaction" || k == out_col) continue;
      cpmml::Input trial;
      trial[k] = std::vector<std::string>{v};
      try {
        cpmml::Result r = model.evaluate(trial);
        for (const auto& [ok, ov] : r.str_outputs()) output_cols.insert(ok);
        for (const auto& [ok, ov] : r.num_outputs()) output_cols.insert(ok);
      } catch (...) {}
    }
    for (const auto& [k, v] : row) {
      if (k != "transaction" && !output_cols.count(k)) {
        item_col = k;
        break;
      }
    }
  }
  if (item_col.empty()) {
    std::cerr << "could not detect item column in transactional CSV" << std::endl;
    return -1;
  }

  // Group rows by transaction ID
  struct Transaction {
    std::vector<std::string> items;
    std::string expected;
  };
  std::vector<Transaction> transactions;
  std::unordered_map<std::string, size_t> tx_index;

  // An item cell is one element of its transaction's basket, as the cells of
  // the scoring mode are read (P6.19): a quoted empty cell is the empty
  // string; an empty or N/A cell is a missing value, which a basket (a
  // vector<string>) cannot hold, so the row adds no element to it (a
  // transaction of such rows alone is the empty basket). The expected cell
  // of a transaction's first row is the transaction's.
  while (!row.empty()) {
    const std::string& tx_id = row.at("transaction");
    const std::string& expected = row.at(out_col);
    const std::string& item = row.at(item_col);
    const bool element = item != "N/A" && (!item.empty() || reader.quoted_empty(item_col));

    auto it = tx_index.find(tx_id);
    if (it == tx_index.end()) {
      tx_index[tx_id] = transactions.size();
      transactions.push_back({{}, expected});
      it = tx_index.find(tx_id);
    }
    if (element) transactions[it->second].items.push_back(item);
    row = reader.read();
  }

  // Score each transaction
  const auto items_text = [](const std::vector<std::string>& items) {
    std::string text;
    for (const auto& i : items) {
      if (!text.empty()) text += ",";
      text += i;
    }
    return text;
  };
  // Expected cells as in the scoring mode: empty asserts nothing, "N/A" no
  // prediction, "INVALID" an invalid result (InvalidValueException; P6.19).
  for (const auto& tx : transactions) {
    if (tx.expected.empty()) continue;

    cpmml::Input input;
    input[item_col] = tx.items;

    if (tx.expected == "INVALID") {
      try {
        const cpmml::Result result = model.evaluate(input);
        std::cerr << "predicted: " << (result.as_string().empty() ? "no prediction" : result.as_string())
                  << "  expected: an invalid result (InvalidValueException)  items: [" << items_text(tx.items) << "]"
                  << std::endl;
        return -1;
      } catch (const cpmml::InvalidValueException&) {
      }
      continue;
    }

    cpmml::Result result = model.evaluate(input);

    if (tx.expected == "N/A") {
      if (!result.as_string().empty()) {
        std::cerr << "predicted: " << result.as_string() << "  expected: no prediction  items: ["
                  << items_text(tx.items) << "]" << std::endl;
        return -1;
      }
      continue;
    }

    bool ok = (result.as_string() == tx.expected);

    if (!ok) {
      const auto sout = result.str_outputs();
      auto sit = sout.find(out_col);
      if (sit != sout.end())
        ok = (sit->second == tx.expected);
    }
    if (!ok) {
      const auto nout = result.num_outputs();
      auto nit = nout.find(out_col);
      if (nit != nout.end()) {
        try {
          ok = within_tolerance(nit->second, expected_double(tx.expected));
        } catch (const cpmml::ParsingException&) {}
      }
    }

    if (!ok) {
      std::cerr << "predicted: " << result.as_string() << "  expected: " << tx.expected
                << "  items: [" << items_text(tx.items) << "]" << std::endl;
      return -1;
    }
  }
  return 0;
}

// ---- forecast mode ----------------------------------------------------------

static int run_forecast(cpmml::Model& model, CSVReader& reader, std::unordered_map<std::string, std::string> row) {
  std::vector<double> expected, expected_variance;
  std::unordered_map<std::string, std::vector<double>> regressors;

  // An optional "variance" column turns on predictive-variance checking; any
  // other column beside "forecast" is a regressor.
  const bool with_variance = row.count("variance") > 0;
  std::vector<std::string> reg_cols;
  for (const auto& kv : row)
    if (kv.first != "forecast" && kv.first != "variance") reg_cols.push_back(kv.first);

  while (!row.empty()) {
    expected.push_back(expected_double(row.at("forecast")));
    if (with_variance) expected_variance.push_back(expected_double(row.at("variance")));
    for (const auto& col : reg_cols) regressors[col].push_back(to_double(row.at(col)));
    row = reader.read();
  }

  if (expected.empty()) {
    std::cerr << "no forecast rows in CSV" << std::endl;
    return -1;
  }

  int horizon = static_cast<int>(expected.size());

  // Build evaluate() input
  cpmml::Input args;
  args["horizon"] = horizon;
  if (with_variance) args["_variance"] = std::string("true");
  for (const auto& [col, values] : regressors)
    args[col] = values;

  cpmml::Result result = model.evaluate(args);
  auto actual = result.series();

  if (with_variance) {
    const auto pairs = result.series_with_variance();
    if (pairs.size() != expected_variance.size()) {
      std::cerr << "variance size mismatch: got " << pairs.size() << "  expected " << expected_variance.size()
                << std::endl;
      return -1;
    }
    for (size_t i = 0; i < pairs.size(); i++) {
      if (!within_tolerance(pairs[i].second, expected_variance[i])) {
        std::cerr << "variance h=" << (i + 1) << "  predicted=" << pairs[i].second
                  << "  expected=" << expected_variance[i] << std::endl;
        return -1;
      }
    }
  }

  if (actual.size() != expected.size()) {
    std::cerr << "size mismatch: got " << actual.size() << "  expected " << expected.size() << std::endl;
    return -1;
  }

  for (size_t i = 0; i < expected.size(); i++) {
    if (!within_tolerance(actual[i], expected[i])) {
      std::cerr << "h=" << (i + 1) << "  predicted=" << actual[i] << "  expected=" << expected[i] << std::endl;
      return -1;
    }
  }
  return 0;
}

// ---- entry point ------------------------------------------------------------

// ---- dump mode --------------------------------------------------------------
//
// pmml_tester.exe model.zip inputs.csv --dump out.csv scores every row of
// inputs.csv (input columns only, "N/A" or an empty cell for a missing value,
// `""` for the empty string, as to_input reads them) and writes, per row, the
// predicted value and every OutputField as text, in the layout of JPMML's
// EvaluationExample output: the target field's column, then the
// OutputFields, "N/A" for no value and `""` for the empty string (P6.8, B58;
// JPMML writes it as an empty cell, which a CSV reader reads alike). tools/cross-validate-text.py
// compares that with JPMML's own output, text for text.
//
// A string result is written as cPMML gives it; a numeric OutputField
// (num_outputs) through cPMML's formatter as its dataType says: the
// OutputField's own dataType, else double for probability-like features and
// the target's dataType for the others.

static std::string csv_cell(const std::string& text) {
  if (text.find_first_of(",\"\n") == std::string::npos) return text;
  std::string quoted = "\"";
  for (const char c : text) quoted += c == '"' ? std::string("\"\"") : std::string(1, c);
  return quoted + "\"";
}

static java::Kind kind_of_type(const std::string& datatype) {
  if (datatype == "integer") return java::Kind::INTEGER;
  if (datatype == "float") return java::Kind::FLOAT;
  if (datatype == "boolean") return java::Kind::BOOLEAN;
  return java::Kind::DOUBLE;
}

// A time-series model is dumped the way run_forecast scores it: the forecast
// fixture itself is the input (one row per step, regressor columns beside
// "forecast", an optional "variance" column asking for the predictive
// variance), and the dump is a "forecast" column (and "variance") with one
// row per step, as doubles. Used by tools/fixture-dump-diff.sh; JPMML has no
// counterpart.
static int run_dump_forecast(cpmml::Model& model, const std::string& inputs, std::ostream& out) {
  CSVReader reader(inputs);
  int horizon = 0;
  bool with_variance = false;
  std::unordered_map<std::string, std::vector<double>> regressors;
  for (auto row = reader.read(); !row.empty(); row = reader.read()) {
    horizon++;
    for (const auto& [k, v] : row) {
      if (k == "variance") with_variance = true;
      else if (k != "forecast") regressors[k].push_back(to_double(v));
    }
  }
  out << "forecast" << (with_variance ? ",variance" : "") << "\n";
  try {
    cpmml::Input args;
    args["horizon"] = horizon;
    if (with_variance) args["_variance"] = std::string("true");
    for (const auto& [col, values] : regressors) args[col] = values;
    const cpmml::Result result = model.evaluate(args);
    if (with_variance) {
      for (const auto& [f, v] : result.series_with_variance())
        out << java::text({f, java::Kind::DOUBLE}) << "," << java::text({v, java::Kind::DOUBLE}) << "\n";
    } else {
      for (const double f : result.series()) out << java::text({f, java::Kind::DOUBLE}) << "\n";
    }
  } catch (const std::exception& e) {
    out << csv_cell(std::string("ERROR: ") + e.what()) << "\n";
  }
  return 0;
}

static int run_dump(cpmml::Model& model, const std::string& model_zip, const std::string& inputs, std::ostream& out) {
  if (model.mining_function() == "TIMESERIES") return run_dump_forecast(model, inputs, out);
  pugi::xml_document xml;
  load_document(model_zip, xml);
  const pugi::xml_node pmml = xml.child("PMML");
  const pugi::xml_node top = model_element(pmml);
  std::unordered_map<std::string, std::string> types;
  for (const auto& field : pmml.child("DataDictionary").children("DataField"))
    types[field.attribute("name").value()] = field.attribute("dataType").value();
  const std::string target = target_name(top);
  // No target field (clustering, say): JPMML names the predicted column "".

  std::vector<std::string> columns{target};
  std::unordered_map<std::string, java::Kind> kinds;
  for (const auto& node : pmml.select_nodes("//Output/OutputField")) {
    const pugi::xml_node of = node.node();
    const std::string name = of.attribute("name").value();
    const std::string feature = of.attribute("feature") ? of.attribute("feature").value() : "predictedValue";
    if (of.attribute("dataType"))
      kinds[name] = kind_of_type(of.attribute("dataType").value());
    else if (feature == "predictedValue" || feature == "predictedDisplayValue" || feature == "transformedValue")
      kinds[name] = kind_of_type(types[target]);
    else
      kinds[name] = java::Kind::DOUBLE;
    if (of.parent().parent() == top && std::find(columns.begin(), columns.end(), name) == columns.end())
      columns.push_back(name);
  }
  for (const auto& name : segment_output_names(model_zip))
    if (std::find(columns.begin(), columns.end(), name) == columns.end()) columns.push_back(name);

  for (size_t i = 0; i < columns.size(); i++) out << (i ? "," : "") << csv_cell(columns[i]);
  out << "\n";

  CSVReader reader(inputs);
  for (auto row = reader.read(); !row.empty(); row = reader.read()) {
    const cpmml::Input input = to_input(row, reader);
    std::vector<std::string> cells;  // CSV text, quoted where needed
    try {
      const cpmml::Result result = model.evaluate(input);
      const auto sout = result.str_outputs();
      const auto nout = result.num_outputs();
      for (const auto& column : columns) {
        if (column == target) {
          cells.push_back(result.empty() || result.as_string().empty() ? "N/A" : csv_cell(result.as_string()));
          continue;
        }
        const auto s = sout.find(column);
        const auto n = nout.find(column);
        if (s != sout.end())
          cells.push_back(s->second.empty() ? std::string("\"\"") : csv_cell(s->second));
        else if (n != nout.end())
          cells.push_back(csv_cell(java::text({n->second, kinds.count(column) ? kinds[column] : java::Kind::DOUBLE})));
        else
          cells.push_back("N/A");
      }
    } catch (const std::exception& e) {
      cells.assign(columns.size(), csv_cell(std::string("ERROR: ") + e.what()));
    }
    for (size_t i = 0; i < cells.size(); i++) out << (i ? "," : "") << cells[i];
    out << "\n";
  }
  return 0;
}

// test/load_sources.cc includes this file for its dump (run_dump) and has a
// main of its own. This file uses only the API every revision has, so that
// tools/fixture-dump-diff.sh can build it over an older revision.
#ifndef PMML_TESTER_NO_MAIN
int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: pmml_tester.exe model.zip fixture.csv [--locale <name> | --dump <out.csv>]\n";
    return -1;
  }

  if (argc >= 5 && std::string(argv[3]) == "--locale") {
    if (std::setlocale(LC_ALL, argv[4]) == nullptr) {
      std::cerr << "locale '" << argv[4] << "' unavailable on this host\n";
      return 77;  // ctest SKIP_RETURN_CODE
    }
    try {
      std::locale::global(std::locale(argv[4]));
    } catch (const std::exception&) {
      std::cerr << "locale '" << argv[4] << "' unavailable to std::locale\n";
      return 77;
    }
    std::cout << "running under locale " << argv[4] << "\n";
  }

  try {
    cpmml::Model model(argv[1], true);
    if (argc >= 5 && std::string(argv[3]) == "--dump") {
      std::ostringstream dump;  // the file is written once the dump is done
      const int status = run_dump(model, argv[1], argv[2], dump);
      std::ofstream(argv[4]) << dump.str();
      return status;
    }
    CSVReader reader(argv[2]);

    auto first = reader.read();
    if (first.empty()) {
      std::cerr << "empty CSV: " << argv[2] << "\n";
      return -1;
    }

    std::string mf = model.mining_function();

    if (mf == "TIMESERIES")
      return run_forecast(model, reader, std::move(first));
    else if (mf == "ASSOCIATION_RULES" && first.count("transaction"))
      return run_transactional(model, reader, std::move(first));
    else
      return run_score(model, reader, std::move(first), argv[1]);
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return -1;
  }
}
#endif
