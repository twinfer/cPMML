
/*******************************************************************************
 * Copyright 2019 AMADEUS. All rights reserved.
 * Author: Paolo Iannino
 *******************************************************************************/

#ifndef CPMML_DAGBUILDER_H
#define CPMML_DAGBUILDER_H

#include <algorithm>
#include <set>
#include <string>
#include <string_view>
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

  // The DerivedFields the model element `model` evaluates, in dependency
  // order: the rule bind/evaluation_order.h states, which the binder and the
  // ordering checks (P6.22) share. A DerivedField is evaluated only where the
  // model element references it, directly or through other DerivedFields
  // (P6.38, decision (13v), B107; FieldScope.html: "A DerivedField from the
  // TransformationDictionary is instantiated in a model element when it is
  // referenced in the model element, either directly or transitively through
  // other DerivedFields"), and a field over a dropped input is dropped
  // whatever the dictionary's order (B95).
  static std::vector<std::string> build(const MiningSchema& mining_schema,
                                        const TransformationDictionary& transformation_dictionary,
                                        const pugi::xml_node model) {
    if (transformation_dictionary.derivedfields.empty()) return {};
    std::vector<std::string> names;
    names.reserve(transformation_dictionary.derivedfields.size());
    for (const auto& derived_field : transformation_dictionary.derivedfields) names.push_back(derived_field.name);
    const auto inputs_of = [&](const std::string& name) -> const std::set<std::string>& {
      return transformation_dictionary[name].expression->inputs;
    };
    const auto is_derived = [&](const std::string& name) { return transformation_dictionary.contains(name); };
    // Rule (2) first: the DerivedFields whose inputs are there. A
    // DerivedField that reaches itself through its own inputs would recurse
    // until the stack runs out, at load time, on input the parser otherwise
    // accepts: the second arrival on the current path is a diagnosable error
    // instead. The DAG this class is named for is an assumption about the
    // document, and nothing was checking it. Every DerivedField is visited
    // for it, referenced or not ("DerivedFields in the
    // TransformationDictionary that have circular references ... are not
    // valid PMML, even if those DerivedFields are never instantiated").
    const std::vector<std::string> instantiable = cpmml::bind::instantiable_order(
        names, inputs_of, is_derived,
        // A MiningField that is no DataField (an earlier modelChain segment's
        // OutputField, say) is an input too: references(), not contains().
        [&](const std::string& name) { return mining_schema.references(name); },
        [](const std::string& name) {
          throw cpmml::ParsingException("DerivedField \"" + name +
                                        "\" depends on itself; TransformationDictionary must be acyclic");
        });
    if (instantiable.empty()) return {};
    // Rule (1): what the model element references, among the names of its
    // dictionary (a sorted copy of views: no allocation per attribute of the
    // walk). Load time (§6.4 load gate), cheapest answer first:
    //  - a segment whose MiningModel read its needs has its references in
    //    the load's memo (bind::ReferenceMemo): its body is not walked again;
    //  - the model element with its first segment's needs: enough for a
    //    model without segments, and for a forest whose first tree reads the
    //    DerivedFields;
    //  - the fields a MiningModel's segments list in their MiningSchemas are
    //    read next, and the bodies of the segments are walked only when those
    //    and the MiningModel's own references leave an instantiable
    //    DerivedField unreached (a tree ensemble's segments list the
    //    DerivedFields their trees read, whose inputs reach every other one);
    //  - a walk stops once it has found every name of the dictionary.
    // A few names are searched in place, more in a sorted copy.
    constexpr std::size_t kFew = 8;
    std::vector<std::string_view> sorted;
    if (names.size() > kFew) {
      sorted.assign(names.begin(), names.end());
      std::sort(sorted.begin(), sorted.end());
      sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    }
    const auto has = [&](std::string_view name) {
      if (names.size() > kFew) return std::binary_search(sorted.begin(), sorted.end(), name);
      for (const std::string& n : names)
        if (n == name) return true;
      return false;
    };
    // The dictionary's names are distinct (TransformationDictionary::put
    // replaces a field of the same name).
    const cpmml::bind::NameFilter filter =
        cpmml::bind::NameFilter::of(has, names.size() > kFew ? sorted.size() : names.size());
    const auto from = [&](const cpmml::bind::NameSet& referenced, bool* all = nullptr) {
      return cpmml::bind::reached_from(
          instantiable, inputs_of, is_derived,
          [&](const std::string& name) { return referenced.count(std::string_view(name)) > 0; }, all);
    };
    // A segment whose MiningModel read its needs: its references, from the
    // load's memo, without a second walk of its body.
    if (const cpmml::bind::ReferenceMemo* memo = cpmml::bind::ReferenceMemo::current())
      if (const cpmml::bind::NameSet* referenced = memo->find(model)) return from(*referenced);
    const auto enough = [&](const std::vector<std::string>& kept) { return kept.size() == instantiable.size(); };
    // The model element and its first segment, the whole of a model without
    // segments: a forest whose trees read the DerivedField is decided by its
    // first tree.
    bool truncated = false;
    {
      std::vector<std::string> kept = from(cpmml::bind::referenced_names(model, filter, true, nullptr, 1, &truncated));
      if (!truncated || enough(kept)) return kept;
    }
    // The fields its segments' MiningSchemas list, then every segment.
    {
      std::vector<std::string> kept = from(cpmml::bind::referenced_names(model, filter, false));
      if (enough(kept)) return kept;
    }
    return from(cpmml::bind::referenced_names(model, filter, true));
  }
};

#endif
