
/*******************************************************************************
 * Copyright 2019 AMADEUS. All rights reserved.
 * Author: Paolo Iannino
 *******************************************************************************/

#ifndef CPMML_SCOREDISTRIBUTION_H
#define CPMML_SCOREDISTRIBUTION_H

#include <optional>
#include <string>

#include "bind/load_scope.h"
#include "core/value.h"
#include "core/xmlnode.h"

/**
 * @class ScoreDistribution
 *
 * Class representing <a
 * href="http://dmg.org/pmml/v4-4/TreeModel.html#xsdElement_ScoreDistribution">PMML
 * ScoreDistribution</a>.
 *
 * It contains additional information for the score associated to a node. For
 * instance:
 * - Probability distribution.
 * - Confidence.
 */
class ScoreDistribution {
 public:
  Value value;
  std::string value_string;
  // pmml-4-4.xsd ScoreDistribution: value and recordCount are use="required";
  // confidence and probability are optional PROB-NUMBERs without a default.
  double record_count = 0.0;
  std::optional<double> confidence;
  std::optional<double> probability;

  ScoreDistribution() = default;

  ScoreDistribution(XmlNode node, DataType dataType)
      : value(Value::document(cpmml::bind::target_category_text(node, node.required_attribute("value")), dataType)),
        // P6.28: a categorical string target's class without its trailing
        // blanks (bind/load_scope.h target_category_text).
        value_string(cpmml::bind::target_category_text(node, node.required_attribute("value"))),
        record_count(node.required_double_attribute("recordCount")),
        confidence(node.optional_double_attribute("confidence")),
        probability(node.optional_double_attribute("probability")) {}

  static std::vector<ScoreDistribution> to_score_distributions(const std::vector<XmlNode>& score_distribution_nodes,
                                                               const DataType& target_type) {
    std::vector<ScoreDistribution> result;  // initialization just for perf improvement

    for (const auto& node : score_distribution_nodes) result.push_back(ScoreDistribution(node, target_type));
    // P6.28: two ScoreDistributions of one Node whose value reads as one
    // class are a load error (bind/load_scope.h
    // require_distinct_target_classes).
    cpmml::bind::require_distinct_target_classes(score_distribution_nodes, "value", "the ScoreDistributions of a Node");
    // P6.39 (B106, D84): one ScoreDistribution per class (bind/load_scope.h
    // require_one_entry_per_class). Each is one class's share of the Node's
    // records, keyed by its class: two of one class gave it the last one's
    // count while the total counted both.
    cpmml::bind::require_one_entry_per_class(
        result, [](const ScoreDistribution& sd) { return std::string_view(sd.value_string); }, target_type, "TreeModel",
        [&] {
          const pugi::xml_node node = score_distribution_nodes.front().xml().parent();
          return node.attribute("id") ? "Node " + cpmml::bind::detail::quoted_escaped(node.attribute("id").value()) +
                                            " ScoreDistributions"
                                      : std::string("a Node's ScoreDistributions");
        },
        "TreeModel.html, ScoreDistribution: \"If the Node holds an enumeration, each entry of the enumeration is "
        "stored in one ScoreDistribution element\"");

    return result;
  }
};

#endif
