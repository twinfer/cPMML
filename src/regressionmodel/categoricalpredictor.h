
/*******************************************************************************
 * Copyright 2019 AMADEUS. All rights reserved.
 * Author: Paolo Iannino
 *******************************************************************************/

#ifndef CPMML_CATEGORICALPREDICTOR_H
#define CPMML_CATEGORICALPREDICTOR_H

#include "core/compare.h"
#include "bind/load_scope.h"
#include "core/datatype.h"
#include "core/sample.h"
#include "core/value.h"
#include "core/xmlnode.h"

/**
 * @class CategoricalPredictor
 *
 * Class representing <a
 * href="http://dmg.org/pmml/v4-4/Regression.html#xsdElement_CategoricalPredictor">PMML
 * CategoricalPredictor</a>.
 *
 * It contains the parameters (coefficients and exponents) needed to compute the
 * regression score for a single category among the ones involved in the
 * prediction of a categorical variable.
 */
class CategoricalPredictor {
 public:
  std::string name;
  size_t index = std::numeric_limits<size_t>::max();
  DataType datatype;
  // Design item P6.52 (B126; decided 2026-11-20 after P6.7, (7a); D55): the
  // coefficient of a CategoricalPredictor whose value is NaN (a float or
  // double field), which a NaN input matches. A NaN key in `coefficients`
  // would be found by no lookup (NaN != NaN), so it is kept apart. Declared
  // before `coefficients`, whose initializer sets them.
  bool has_nan = false;
  double nan_coefficient = 0;
  // Keyed by the ContainerKey of each value (core/compare.h): a number
  // itself, a string its pool id (the value is read in the field's type).
  std::unordered_map<double, double> coefficients;

  CategoricalPredictor() = default;

  CategoricalPredictor(const XmlNode& node,  // Regression table node
                       const std::string& name, const size_t& index, const DataType& datatype)
      : name(name),
        index(index),
        datatype(datatype),
        coefficients(get_coefficients(node.get_childs_byattribute("CategoricalPredictor", "name", name), index,
                                      datatype, has_nan, nan_coefficient)) {}

  // Regression.html: "If the specified value of an independent value occurs,
  // the term variable_name(value) is replaced with 1 ... If the value does
  // not occur, the term variable_name(value) is replaced with 0". A NaN
  // input is the value NaN (P6.52: XML Schema Part 2 Second Edition §3.2.5,
  // "for schema purposes NaN = NaN"); it is looked for only once the lookup
  // has failed, so the common path is unchanged.
  inline double get_term(const Sample& sample) const {
    const Value& value = sample[index].value;
    if (value.is_missing()) return 0;
    const double key = cpmml::ContainerKey::of(value);
    const auto it = coefficients.find(key);
    if (it != coefficients.cend()) return it->second;
    return has_nan && key != key ? nan_coefficient : 0;
  }

  static std::unordered_map<double, double> get_coefficients(const std::vector<XmlNode>& nodes, const size_t& index,
                                                             const DataType& datatype, bool& has_nan,
                                                             double& nan_coefficient) {
    std::unordered_map<double, double> result;
    if (nodes.empty()) return result;
    // P6.6b: a categorical string input's values without trailing blanks, as
    // the input is read (bind/load_scope.h category_texts).
    std::vector<std::string> texts;
    texts.reserve(nodes.size());
    for (const auto& node : nodes) texts.push_back(node.required_attribute("value"));
    texts = cpmml::bind::category_texts(nodes.front(), nodes.front().required_attribute("name"), std::move(texts));
    // Design item P6.40 (B109; decision (14w), D88): one CategoricalPredictor
    // per value of its field. Regression.html: "a RegressionTable ... must not
    // have multiple CategoricalPredictors with the same pair of name and
    // value". One value is one key (the same text, or two texts of one value
    // of the field's type: "1" and "1.0", "0" and "-0", "true" and "1"; NaN
    // twice, decided 2026-11-20 after P6.7 (a)), the key the input is looked
    // up by: two of them kept the last coefficient, silently. A value
    // P6.6b's distinct guard keeps apart ("a" beside "a ") is another key.
    std::size_t nan_at = nodes.size();
    std::unordered_map<double, std::size_t> position;
    for (std::size_t i = 0; i < nodes.size(); i++) {
      const double key = cpmml::ContainerKey::of_constant(Value::document(texts[i], datatype));
      std::size_t first = nodes.size();
      if (key != key) {
        if (nan_at < nodes.size()) first = nan_at;
        nan_at = i;
      } else if (const auto [it, inserted] = position.emplace(key, i); !inserted) {
        first = it->second;
      }
      if (first < nodes.size()) throw_value_twice(nodes, first, i);
      if (key != key) {
        // P6.52 (B126): NaN apart, where a NaN input finds it.
        has_nan = true;
        nan_coefficient = nodes[i].required_double_attribute("coefficient");
      } else {
        result[key] = nodes[i].required_double_attribute("coefficient");
      }
    }

    return result;
  }

  [[noreturn]] [[gnu::cold]] static void throw_value_twice(const std::vector<XmlNode>& nodes, std::size_t i,
                                                           std::size_t j) {
    // The table's position among its model's RegressionTables, for the message.
    std::size_t table = 1;
    const pugi::xml_node node = nodes[j].xml().parent();
    for (pugi::xml_node s = node.previous_sibling("RegressionTable"); s; s = s.previous_sibling("RegressionTable"))
      table++;
    cpmml::bind::throw_entry_twice(
        "RegressionModel: RegressionTable " + std::to_string(table) + " CategoricalPredictors " +
            std::to_string(i + 1) + " and " + std::to_string(j + 1) + " of field " +
            cpmml::bind::detail::quoted_escaped(nodes[j].required_attribute("name")),
        "value", nodes[i].required_attribute("value"), nodes[j].required_attribute("value"), "",
        "Regression.html: \"it must not have multiple CategoricalPredictors with the same pair of name and value\"",
        "one entry per value: P6.40, D88");
  }

  static std::vector<CategoricalPredictor> to_categoricalpredictors(
      const XmlNode& regressiontable_node,  // regression table node needed by
                                            // each categorical predictor
      const std::shared_ptr<Indexer>& indexer) {
    std::vector<CategoricalPredictor> result;

    std::string field_name;
    size_t field_index;
    DataType field_datatype;
    std::unordered_set<std::string> seen;
    for (const auto& node : regressiontable_node.get_childs("CategoricalPredictor")) {
      field_name = node.required_attribute("name");
      if (seen.find(field_name) == seen.cend()) {
        // scope.resolve (P2.1): the field's slot and declared type.
        const auto field = cpmml::bind::scope_resolve(*indexer, node, field_name);
        field_index = field.index;
        field_datatype = field.datatype;
        result.push_back(CategoricalPredictor(regressiontable_node, field_name, field_index, field_datatype));
        seen.insert(field_name);
      }
    }

    return result;
  }
};

#endif
