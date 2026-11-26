
/*******************************************************************************
 * Copyright 2019 AMADEUS. All rights reserved.
 * Author: Paolo Iannino
 *******************************************************************************/

#ifndef CPMML_DAGBUILDER_H
#define CPMML_DAGBUILDER_H

#include <set>
#include <string>
#include <vector>

#include "bind/evaluation_order.h"

#include "miningschema.h"
#include "transformationdictionary.h"

/**
 * @class DagBuilder
 *
 * Since there is no assumption on the ordering of DataFields and DerivedFields
 * in a PMML document. This class is used to build a directed-acyclic-graph of
 * the dependencies between fields.
 *
 * The DAG is represented as a vector where the ordering represents the order
 * through which Derived fields must be computed.
 */
class DagBuilder {
 public:
  DagBuilder() = default;

  // The DerivedFields the model element evaluates, in dependency order: the
  // rule bind/evaluation_order.h states, which the binder's ordering check
  // (P6.22) shares; a field over a dropped input is dropped whatever the
  // dictionary's order (B95).
  static std::vector<std::string> build(const MiningSchema& mining_schema,
                                        const TransformationDictionary& transformation_dictionary) {
    std::vector<std::string> names;
    names.reserve(transformation_dictionary.derivedfields.size());
    for (const auto& derived_field : transformation_dictionary.derivedfields) names.push_back(derived_field.name);
    // A DerivedField that reaches itself through its own inputs would recurse
    // until the stack runs out, at load time, on input the parser otherwise
    // accepts: the second arrival on the current path is a diagnosable error
    // instead. The DAG this class is named for is an assumption about the
    // document, and nothing was checking it.
    return cpmml::bind::evaluation_order(
        names,
        [&](const std::string& name) -> const std::set<std::string>& {
          return transformation_dictionary[name].expression->inputs;
        },
        [&](const std::string& name) { return transformation_dictionary.contains(name); },
        // A MiningField that is no DataField (an earlier modelChain segment's
        // OutputField, say) is an input too: references(), not contains().
        [&](const std::string& name) { return mining_schema.references(name); },
        [](const std::string& name) {
          throw cpmml::ParsingException("DerivedField \"" + name +
                                        "\" depends on itself; TransformationDictionary must be acyclic");
        });
  }
};

#endif
