
/*******************************************************************************
 * Copyright 2019 AMADEUS. All rights reserved.
 * Author: Paolo Iannino
 *******************************************************************************/

#ifndef CPMML_TRANSFORMATIONDICTIONARY_H
#define CPMML_TRANSFORMATIONDICTIONARY_H

#include <unordered_set>

#include "bind/load_scope.h"
#include "derivedfield.h"
#include "indexer.h"
#include "xmlnode.h"

/**
 * @class TransformationDictionary
 *
 * Class representing <a
 * href="http://dmg.org/pmml/v4-4/Transformations.html">PMML
 * TransformationDictionary</a>.
 *
 * It is a collection of DerivedFields. See also DerivedField.
 */
class TransformationDictionary {
 public:
  bool empty = true;
  std::unordered_map<std::string, DerivedField> raw_derivedfields;
  std::vector<DerivedField> derivedfields;

  TransformationDictionary() = default;

  TransformationDictionary(const XmlNode& node, const std::shared_ptr<Indexer>& indexer)
      : empty(false),
        raw_derivedfields(DerivedField::to_derivedfields(node.get_childs("DerivedField"), indexer)),
        derivedfields(to_values<std::string, DerivedField>(raw_derivedfields)) {}

  inline bool contains(const std::string& field_name) const {
    return raw_derivedfields.find(field_name) != raw_derivedfields.cend();
  }

  inline const DerivedField& operator[](const std::string& feature_name) const {
    return raw_derivedfields.at(feature_name);
  }

  inline const DerivedField& operator[](const size_t& feature_index) const { return derivedfields[feature_index]; }

  // The two views have to agree: the map is keyed by name and the vector is
  // what operator[](size_t) and every range-for over derivedfields walk. A
  // LocalTransformations DerivedField that shadows a global one used to
  // overwrite the map entry but *append* to the vector, leaving the superseded
  // definition still reachable by index and still evaluated on every score.
  inline void add_derived_field(const DerivedField& derived_field) {
    local_names.insert(derived_field.name);
    put(derived_field);
  }

  // Design item P6.6b. A TransformationDictionary DerivedField whose body
  // compares a category value that ends in blanks with an input
  // (bind::category_text, compared_constant_text) was built in the TD's own
  // scope, where the input is the DataField; `model` (a model element, whose
  // copy this is) evaluates it over its own MiningFields (FieldScope.html:
  // "When they are instantiated inside a model element, DerivedFields from
  // the TransformationDictionary can only reference: MiningFields from the
  // MiningSchema of that model element"), and its MiningField's optype
  // "overrides the corresponding value in the DataField" (MiningSchema.html).
  // So where that model's MiningFields read such a field otherwise (as a
  // categorical string or not) than the view the copy was built in, the
  // DerivedField is built again in the model's view (LoadScope::InView), and
  // each value is compared with the input as this model reads the input (a
  // segment's copy starts from its parent's). A LocalTransformations field of
  // the same name is no TD field: left as it is. Load time only, and only for
  // documents with such values.
  void read_categories_in(const XmlNode& model, const std::shared_ptr<Indexer>& indexer) {
    const cpmml::bind::LoadScope* scope = cpmml::bind::LoadScope::current();
    if (!scope || scope->td_category_reads().empty()) return;
    const pugi::xml_node element = model.xml();
    for (const auto& read : scope->td_category_reads()) {
      const std::string name = read.derived.attribute("name").value();
      if (local_names.count(name) || !contains(name)) continue;
      const auto it = category_views.find(name);
      const pugi::xml_node built = it == category_views.end() ? pugi::xml_node() : it->second;
      if (built == element || cpmml::bind::reads_alike(read, built, element)) continue;
      {
        const cpmml::bind::LoadScope::InView in_view(*scope, element);
        put(DerivedField::declared(XmlNode(read.derived), indexer));
      }
      category_views[name] = element;
    }
  }

  // The names a LocalTransformations DerivedField took (add_derived_field):
  // a model's own, or of a MiningModel it is a segment of (P6.22,
  // bind::check_td_orderings_in).
  const std::unordered_set<std::string>& local_fields() const { return local_names; }

 private:
  // The model element each TD DerivedField was built again in (P6.6b,
  // read_categories_in); absent: built in the TD's own scope.
  std::unordered_map<std::string, pugi::xml_node> category_views;
  // The LocalTransformations fields added (add_derived_field).
  std::unordered_set<std::string> local_names;

 public:
  // Adds `derived_field` to both views, or replaces the one of its name in
  // both. Also the scope steps of a segment (P6.32, segment_scope.h).
  inline void put(const DerivedField& derived_field) {
    const bool shadows = raw_derivedfields.find(derived_field.name) != raw_derivedfields.cend();
    raw_derivedfields[derived_field.name] = derived_field;

    if (shadows) {
      for (auto& existing : derivedfields)
        if (existing.name == derived_field.name) {
          existing = derived_field;
          break;
        }
    } else {
      derivedfields.push_back(derived_field);
    }
    empty = false;
  }
};

#endif
