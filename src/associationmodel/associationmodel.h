/*******************************************************************************
 * Copyright 2026 Khalid Daoud. All rights reserved.
 * Author: Khalid Daoud
 *******************************************************************************/

#ifndef CPMML_ASSOCIATIONMODEL_H
#define CPMML_ASSOCIATIONMODEL_H

#include <algorithm>
#include <cmath>
#include <ranges>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "bind/load_scope.h"
#include "core/compare.h"
#include "core/datadictionary.h"
#include "core/enum_parser.h"
#include "core/internal_model.h"
#include "core/internal_score.h"
#include "core/transformationdictionary.h"
#include "core/xmlnode.h"

/**
 * @class AssociationModel
 *
 * Implementation of InternalModel representing a
 * <a href="http://dmg.org/pmml/v4-4-1/AssociationRules.html">PMML AssociationModel</a>.
 *
 * Performs recommendation scoring by matching input items against preloaded
 * association rules. Supports all three rule-selection algorithms:
 * - recommendation:          antecedent ⊆ input (default)
 * - exclusiveRecommendation: antecedent ⊆ input, consequent ∩ input = ∅
 * - ruleAssociation:         antecedent ⊆ input, consequent ⊆ input
 *
 * score_raw() returns the consequent value of the highest-confidence matching
 * rule as the primary score. All matching consequents → confidence values are
 * stored in InternalScore::probabilities for multi-output access.
 */
class AssociationModel : public InternalModel {
 public:
  // -------------------------------------------------------------------------
  // Algorithm
  // -------------------------------------------------------------------------
  enum class Algorithm { RECOMMENDATION, EXCLUSIVE_RECOMMENDATION, RULE_ASSOCIATION };

  // -------------------------------------------------------------------------
  // Data structures
  // -------------------------------------------------------------------------
  struct Item {
    std::string id;
    std::string value;         // required — original item value in input data
    std::string field;         // optional (PMML 4.3+) — DataDictionary field name
    std::string category;      // optional (PMML 4.3+) — categorical match value
    std::string mapped_value;  // optional — display/output substitute for value
    double weight = 1.0;       // optional — item weight (e.g. price)
  };

  struct AssociationRule {
    std::string id;
    std::string antecedent;  // references an Itemset id
    std::string consequent;  // references an Itemset id
    double support    = 0.0;
    double confidence = 0.0;
    double lift       = 1.0;
    double leverage   = 0.0;
    double affinity   = 0.0;
  };

  // -------------------------------------------------------------------------
  // Members
  // -------------------------------------------------------------------------
  // "exclusiveRecommendation", per OutputField/@algorithm's declared default.
  // This was recommendation, which differs in exactly the case the two are
  // named for: recommendation selects a rule whose antecedent is in the input,
  // exclusiveRecommendation additionally requires that the consequent is not --
  // so the default was recommending items the input itemset already contained.
  Algorithm algorithm = Algorithm::EXCLUSIVE_RECOMMENDATION;
  bool is_transactional = false;       // true when MiningSchema has a group field
  std::string item_field_name;         // the active item field (transactional schema)
  std::unordered_map<std::string, Item>                              items;    // item id → Item
  std::unordered_map<std::string, std::unordered_set<std::string>>  itemsets; // itemset id → set<item id>
  std::vector<AssociationRule>                                       rules;
  // The Items by value in the item field's type (transactional schema;
  // build_basket_index, P6.19). A NaN key would be found by no lookup
  // (NaN != NaN), so the Items whose value is NaN are kept apart.
  std::unordered_map<double, std::vector<std::string>>              basket_index;
  std::vector<std::string>                                          basket_nan_items;

  // -------------------------------------------------------------------------
  // Constructors
  // -------------------------------------------------------------------------
  AssociationModel() = default;

  AssociationModel(const XmlNode& node, const DataDictionary& data_dictionary,
                   const TransformationDictionary& transformation_dictionary,
                   const std::shared_ptr<Indexer>& indexer)
      : InternalModel(node, data_dictionary, transformation_dictionary, indexer) {
    // Derive algorithm from the first OutputField that carries it.
    // The PMML spec puts "algorithm" on OutputField, not on the model itself,
    // so we read it here once and apply it globally for the primary score.
    if (node.exists_child("Output")) {
      for (const auto& of_node : node.get_child("Output").get_childs("OutputField")) {
        if (of_node.exists_attribute("algorithm")) {
          algorithm = read_algorithm(of_node);
          break;
        }
      }
    }

    parse_items(node);
    parse_itemsets(node);
    parse_rules(node);

    // Detect transactional schema: group field present → item field is the
    // single active field that receives a collection of values.
    for (const auto& mf : mining_schema.miningfields) {
      if (mf.field_usage_type == FieldUsageType::FieldUsageTypeValue::GROUP) {
        is_transactional = true;
      } else if (mf.field_usage_type == FieldUsageType::FieldUsageTypeValue::ACTIVE) {
        item_field_name = mf.name;
      }
    }
    build_basket_index();
  }

  // -------------------------------------------------------------------------
  // Scoring
  // -------------------------------------------------------------------------

  using InternalModel::score;  // prevent name hiding of score(string map) overload

  inline std::unique_ptr<InternalScore> score_raw(const Sample& sample) const override {
    const auto active   = build_active_items(sample);
    return score_from_active(active);
  }

  // Variant-aware score override: extracts collection values for transactional models.
  inline std::unique_ptr<InternalScore> score(
      const std::unordered_map<std::string, FieldValue>& sample) const override {
    if (!is_transactional) {
      // Non-transactional: flatten to string map and use normal path
      return InternalModel::score(sample);
    }

    // Transactional: the item field's input is a collection, the basket; the
    // other fields go through MiningSchema::prepare as for any model, the
    // basket's elements through the item field's MiningField one by one
    // (basket_items).
    if (!is_scorable)
      throw cpmml::EvaluationException("The model is defined as non-scorable (isScorable=false)");
    const cpmml::StringScope strings_scope(cpmml::StringScope::Scoring{}, *strings);
    Sample internal_sample = base_sample;
    std::unordered_map<std::string, std::string> flat;
    std::vector<std::string> basket;
    bool basket_given = false;
    for (const auto& [k, v] : sample) {
      if (k == item_field_name) {
        basket_given = true;
        if (std::holds_alternative<std::vector<std::string>>(v)) {
          basket = std::get<std::vector<std::string>>(v);
        } else {
          // Single string → single-element basket
          basket = {std::get<std::string>(v)};
        }
      } else if (std::holds_alternative<std::string>(v)) {
        flat[k] = std::get<std::string>(v);
      }
    }
    // The item field is absent from `flat`: prepare gives its slot the
    // field's missing value, which nothing reads (the basket is matched
    // below). The field prepare returns fails the record, as in
    // InternalModel::score (P6.14; it was ignored here).
    const MiningField* invalid = mining_schema.prepare(internal_sample, flat);

    if (!transformation_dictionary.empty)
      for (const auto& derivedfield_name : derivedfields_dag)
        transformation_dictionary[derivedfield_name].prepare(internal_sample);

    if (invalid) invalid_input(*invalid, flat);

    auto active = basket_items(basket_given ? &basket : nullptr);
    auto result = score_from_active(active);
    result->raw_score = result->score;
    finish(*result);
    output.add_output(internal_sample, *result);
    return result;
  }

  inline std::string predict_raw(const Sample& sample) const override {
    const auto active   = build_active_items(sample);
    const auto matching = get_matching_rules(active);

    if (matching.empty()) return "";

    return consequent_value(
        *std::ranges::max_element(matching, {}, &AssociationRule::confidence));
  }

 private:
  // -------------------------------------------------------------------------
  // Parsing
  // -------------------------------------------------------------------------

  // Design item P6.51 (B123; decision (14w)): one Item per id and one
  // Itemset per id. AssociationRules.html: "The attribute definitions of the
  // association rule model uses the entity ELEMENT-ID in order to express a
  // semantical constraint that a value must be unique in a set of elements
  // (contained in the same XML document) of the same type"; Item@id "An
  // identification to uniquely identify an item", "Obviously the id of an
  // Item must be unique"; Itemset@id "An identification to uniquely identify
  // an Itemset". Both are keyed by id (`items`, `itemsets`), and an id listed
  // twice silently replaced the first element by the second: E-KEY-DUPLICATE
  // naming both elements (positions among the model's Items or Itemsets).
  // The id is xs:string, so one id is one text. JPMML 1.7.7 refuses both
  // ("Element Item is not valid", "Element Itemset is not valid").
  [[noreturn]] [[gnu::cold]] static void throw_id_twice(std::string_view element, std::size_t i, std::size_t j,
                                                        const std::string& id, std::string_view basis) {
    cpmml::bind::throw_entry_twice(
        "AssociationModel: " + std::string(element) + "s " + std::to_string(i + 1) + " and " + std::to_string(j + 1),
        "id", id, id, "", basis, "one element per id: P6.51, B123");
  }

  void parse_items(const XmlNode& node) {
    std::unordered_map<std::string, std::size_t> position;
    for (const auto& n : node.get_childs("Item")) {
      if (const auto [it, inserted] = position.emplace(n.required_attribute("id"), position.size()); !inserted)
        throw_id_twice("Item", it->second, position.size(), it->first,
                       "AssociationRules.html: \"Obviously the id of an Item must be unique\"");
      Item item;
      item.id           = n.required_attribute("id");
      item.value        = n.required_attribute("value");
      item.field        = n.get_attribute("field", "");
      // P6.6b: the category of a categorical string input without trailing
      // blanks, as the input is read (bind/load_scope.h category_text).
      item.category     = item.field.empty() ? n.get_attribute("category", "")
                                             : cpmml::bind::category_text(n, item.field, n.get_attribute("category", ""));
      item.mapped_value = n.get_attribute("mappedValue", "");
      item.weight       = n.get_double_attribute("weight", 1.0);
      items[item.id]    = std::move(item);
    }
  }

  void parse_itemsets(const XmlNode& node) {
    std::unordered_map<std::string, std::size_t> position;
    for (const auto& n : node.get_childs("Itemset")) {
      std::string id = n.required_attribute("id");
      if (const auto [it, inserted] = position.emplace(id, position.size()); !inserted)
        throw_id_twice("Itemset", it->second, position.size(), id,
                       "AssociationRules.html: Itemset@id \"An identification to uniquely identify an Itemset\"");
      std::unordered_set<std::string> refs;
      for (const auto& ref : n.get_childs("ItemRef"))
        refs.insert(ref.required_attribute("itemRef"));
      itemsets[id] = std::move(refs);
    }
  }

  // Design item P6.56, decision (23a) (with (14w)): one AssociationRule per
  // id. AssociationRules.html: AssociationRule@id "An identification to
  // uniquely identify an association rule"; ELEMENT-ID "a value must be
  // unique in a set of elements (contained in the same XML document) of the
  // same type". A rule without id is reported (entityId) by its position
  // among the rules, from 1, so that position is its id here too ("1"
  // beside a rule id="1"). Two rules of one id were both evaluated and
  // reported by one id (P6.51's W-RULE-ID-TWICE, D99): E-KEY-DUPLICATE
  // naming both rules, as JPMML 1.7.7 refuses the document ("Attribute with
  // value AssociationRule@id=R1 is not valid").
  void parse_rules(const XmlNode& node) {
    std::unordered_map<std::string, std::size_t> position;
    int rule_index = 0;
    for (const auto& n : node.get_childs("AssociationRule")) {
      ++rule_index;
      AssociationRule rule;
      rule.id         = n.get_attribute("id", std::to_string(rule_index));
      if (const auto [it, inserted] = position.emplace(rule.id, position.size()); !inserted)
        cpmml::bind::throw_entry_twice(
            "AssociationModel: AssociationRules " + std::to_string(it->second + 1) + " and " +
                std::to_string(rule_index),
            "id", rule.id, rule.id, "",
            "AssociationRules.html: id \"An identification to uniquely identify an association rule\"",
            "one element per id: P6.56, decision (23a)");
      rule.antecedent = n.required_attribute("antecedent");
      rule.consequent = n.required_attribute("consequent");
      rule.support    = n.required_double_attribute("support");
      rule.confidence = n.required_double_attribute("confidence");
      rule.lift       = n.get_double_attribute("lift", 1.0);
      rule.leverage   = n.get_double_attribute("leverage", 0.0);
      rule.affinity   = n.get_double_attribute("affinity", 0.0);
      rules.push_back(std::move(rule));
    }
  }

  // -------------------------------------------------------------------------
  // Runtime helpers
  // -------------------------------------------------------------------------

  // Build the set of item IDs that are "present" in the given sample.
  //
  // Two conventions are supported:
  //   PMML 4.3+ (field attribute set):
  //     item is active when sample[field] == category (or value if no category)
  //   Binary encoding (no field attribute):
  //     item is active when the field named item.value is non-zero
  std::unordered_set<std::string> build_active_items(const Sample& sample) const {
    std::unordered_set<std::string> active;
    for (const auto& [id, item] : items) {
      if (!item.field.empty()) {
        if (!indexer->contains(item.field)) continue;
        const size_t   idx = indexer->get_index(item.field);
        const DataType dt  = indexer->get_type(item.field);
        if (sample[idx].value.is_missing()) continue;
        const std::string& match = !item.category.empty() ? item.category : item.value;
        if (cpmml::compare::same_value(sample[idx].value, Value::document(match, dt)))
          active.insert(id);
      } else {
        // Binary encoding: field name == item value, item present when field != 0
        if (!indexer->contains(item.value)) continue;
        const size_t idx = indexer->get_index(item.value);
        if (!sample[idx].value.is_missing() && sample[idx].value.as_double() != 0.0)
          active.insert(id);
      }
    }
    return active;
  }

  // The items of a basket (transactional schema; P6.19, B71): `basket` is
  // the item field's input, nullptr when the field is absent.
  //
  // AssociationRules.html: an AssociationModel "typically has two variables:
  // one for grouping records together into transactions (usageType="group")
  // and another that uniquely identifies each record (usageType="active")";
  // Item@value is "The value of the item as in the input data". Each element
  // of the basket is one record's value of that active field, so it is an
  // input of the model like any other and goes through the item field's
  // MiningField by the per-field step of every input
  // (MiningSchema::prepare_field). MiningSchema.html: "All data entering a
  // model must pass through the MiningSchema", whose MiningFields "define the
  // usage of each field (active, supplementary, target, ...) as well as
  // policies for treating missing, invalid or outlier values". So, per
  // element:
  //  - a categorical string loses its trailing blanks (P6.6; DataDictionary
  //    .html "Trailing blanks in categorical input values are not
  //    significant");
  //  - a DataDictionary missing marker (by text, or by value in the field's
  //    type, P6.4) is missing: "If such a value occurs in the input data, a
  //    PMML consumer must treat it as a missing value"; it takes
  //    missingValueReplacement ("a missing input value is automatically
  //    replaced by the given value. That is, the model itself works as if the
  //    given value was found in the original input"), else the element is no
  //    item;
  //  - text that is no value of the field's dataType ("" included for a
  //    non-string field, P6.8, B37; "1.0" for an integer, D42) and a value
  //    outside the field's Values or Intervals is invalid and takes
  //    invalidValueTreatment ("This field specifies how invalid input values
  //    are handled"): under returnInvalid, by default or explicit, the record
  //    fails ("the model should return a value indicating an invalid
  //    result"); asMissing as a missing element; asValue the
  //    invalidValueReplacement; asIs the value as given ("use the input
  //    without modification");
  //  - a valid value takes the outlier treatment.
  // An absent item field is missing (DataDictionary.html "Input value is
  // missing, for example, if a database column contains a null value"): the
  // basket is the replacement alone, else empty. The empty string of a
  // string field is a value, matched like any other.
  //
  // The value each element ends as is matched against the Items by value in
  // the field's type (compare::same_value's identity through ContainerKey,
  // basket_index), not by text: "1" and "01" are the item 1 of an integer
  // field. A NaN element is the Item whose value is NaN (basket_nan_items):
  // the design settles the identity of NaN on XML Schema Part 2 Second
  // Edition, 3.2.5 double, "for schema purposes NaN = NaN" (§8.5, D55,
  // decided 2026-11-20 after P6.7 (a)).
  //
  // Out of line, as build_basket_index is: inlined into score and the
  // constructor, the two moved the code of the other models in the library
  // enough to fail the §6.4 gate (eval geomean 1.012 and 1.013 over the 36
  // benchmark models, none of which scores a basket); out of line it passes.
  [[gnu::noinline]] std::unordered_set<std::string> basket_items(const std::vector<std::string>* basket) const {
    std::unordered_set<std::string> active;
    if (item_field_name.empty() || !mining_schema.contains(item_field_name)) return active;
    const MiningField& field = mining_schema.at(item_field_name);
    const auto add = [&](const Value& value) {
      if (value.is_missing()) return;
      const double key = cpmml::ContainerKey::of(value);
      if (std::isnan(key)) {
        active.insert(basket_nan_items.begin(), basket_nan_items.end());
        return;
      }
      const auto found = basket_index.find(key);
      if (found != basket_index.end()) active.insert(found->second.begin(), found->second.end());
    };
    Value value;
    if (basket == nullptr) {
      // An absent basket: the field's missing value, as prepare_field gives
      // an absent input (never an invalid one).
      value = field.handle_missing();
      add(value);
      return active;
    }
    for (const std::string& element : *basket) {
      value = Value();
      if (MiningSchema::prepare_field(field, value, &element))
        invalid_input(field, {{item_field_name, element}});
      add(value);
    }
    return active;
  }

  // The Items by their value read as a value of the item field (P6.19):
  // ContainerKey of the value, to the ids of the Items that have it. Item
  // values "must be unique, or if they are not unique then attributes field
  // and category must distiguish them" (AssociationRules.html), so a key may
  // name several Items. The value of a categorical string item field is its
  // text without trailing blanks, as an input is read (MiningField::
  // input_text; decided 2026-11-21 after P6.13, (g)). An Item value that is
  // no value of the field's type (`abc` on an integer item field) is the
  // value of no input, so it is left out: every input that could equal its
  // text is malformed and fails its record or takes invalidValueTreatment.
  // An Item whose value is NaN goes to basket_nan_items (see basket_items).
  [[gnu::noinline]] void build_basket_index() {
    if (!is_transactional || item_field_name.empty() || !mining_schema.contains(item_field_name)) return;
    const MiningField& field = mining_schema.at(item_field_name);
    for (const auto& [id, item] : items) {
      Value value;
      try {
        value = Value::document(field.input_text(item.value), field.datatype);
      } catch (const cpmml::ParsingException&) {
        continue;
      }
      const double key = cpmml::ContainerKey::of_constant(value);
      if (std::isnan(key))
        basket_nan_items.push_back(id);
      else
        basket_index[key].push_back(id);
    }
  }

  // Human-readable string for an itemset (comma-joined item values, sorted).
  std::string itemset_string(const std::string& itemset_id) const {
    const auto& item_ids = itemsets.at(itemset_id);
    std::vector<std::string> vals;
    vals.reserve(item_ids.size());
    for (const auto& iid : item_ids) vals.push_back(items.at(iid).value);
    std::ranges::sort(vals);
    std::string result;
    for (const auto& v : vals) {
      if (!result.empty()) result += ", ";
      result += v;
    }
    return result;
  }

  // Shared scoring logic: given active items, find matching rules and produce score.
  std::unique_ptr<InternalScore> score_from_active(
      const std::unordered_set<std::string>& active) const {
    const auto matching = get_matching_rules(active);

    if (matching.empty()) return std::make_unique<InternalScore>();

    const auto [min_it, max_it] =
        std::ranges::minmax_element(matching, {}, &AssociationRule::confidence);

    const std::string best = consequent_value(*max_it);

    std::unordered_map<std::string, double> probs;
    for (const auto& r : matching) {
      const std::string cons = consequent_value(r);
      auto it = probs.find(cons);
      if (it == probs.end() || r.confidence > it->second)
        probs[cons] = r.confidence;
    }

    auto result = std::make_unique<InternalScore>(best, probs);
    result->double_score = max_it->confidence;

    // Populate matched rules per algorithm for OutputField evaluation
    populate_matched_rules(*result, active);

    return result;
  }

  bool antecedent_matches(const AssociationRule& rule,
                          const std::unordered_set<std::string>& active) const {
    const auto& ant = itemsets.at(rule.antecedent);
    return std::ranges::all_of(ant, [&](const std::string& id) {
      return active.contains(id);
    });
  }

  bool consequent_check(const AssociationRule& rule,
                        const std::unordered_set<std::string>& active,
                        Algorithm algo) const {
    const auto& cons = itemsets.at(rule.consequent);
    switch (algo) {
      case Algorithm::EXCLUSIVE_RECOMMENDATION:
        return std::ranges::none_of(cons, [&](const std::string& id) {
          return active.contains(id);
        });
      case Algorithm::RULE_ASSOCIATION:
        return std::ranges::all_of(cons, [&](const std::string& id) {
          return active.contains(id);
        });
      default:  // RECOMMENDATION
        return true;
    }
  }

  std::vector<AssociationRule> get_matching_rules(
      const std::unordered_set<std::string>& active) const {
    return get_matching_rules(active, algorithm);
  }

  std::vector<AssociationRule> get_matching_rules(
      const std::unordered_set<std::string>& active, Algorithm algo) const {
    std::vector<AssociationRule> matching;
    for (const auto& rule : rules)
      if (antecedent_matches(rule, active) && consequent_check(rule, active, algo))
        matching.push_back(rule);
    return matching;
  }

  std::vector<InternalScore::MatchedRule> to_matched_rules(
      const std::vector<AssociationRule>& matching) const {
    std::vector<InternalScore::MatchedRule> result;
    result.reserve(matching.size());
    for (const auto& r : matching) {
      InternalScore::MatchedRule mr;
      mr.rule_id    = r.id;
      mr.antecedent = itemset_string(r.antecedent);
      mr.consequent = itemset_string(r.consequent);
      mr.support    = r.support;
      mr.confidence = r.confidence;
      mr.lift       = r.lift;
      result.push_back(std::move(mr));
    }
    return result;
  }

  void populate_matched_rules(InternalScore& score,
                              const std::unordered_set<std::string>& active) const {
    // Populate for each algorithm that OutputFields may reference
    score.matched_rules_by_algorithm["recommendation"] =
        to_matched_rules(get_matching_rules(active, Algorithm::RECOMMENDATION));
    score.matched_rules_by_algorithm["exclusiverecommendation"] =
        to_matched_rules(get_matching_rules(active, Algorithm::EXCLUSIVE_RECOMMENDATION));
    score.matched_rules_by_algorithm["ruleassociation"] =
        to_matched_rules(get_matching_rules(active, Algorithm::RULE_ASSOCIATION));
  }

  // Returns a deterministic string representation of a rule's consequent.
  // For single-item consequents (the common case) this is just the item value
  // (or mappedValue when set). For multi-item consequents the values are
  // sorted and joined with commas to ensure a stable key.
  std::string consequent_value(const AssociationRule& rule) const {
    const auto& cons_ids = itemsets.at(rule.consequent);
    if (cons_ids.empty()) return "";

    std::vector<std::string> vals;
    vals.reserve(cons_ids.size());
    for (const auto& item_id : cons_ids) {
      const auto& item = items.at(item_id);
      vals.push_back(!item.mapped_value.empty() ? item.mapped_value : item.value);
    }

    std::ranges::sort(vals);

    std::string result;
    for (const auto& v : vals) {
      if (!result.empty()) result += ',';
      result += v;
    }
    return result;
  }

  static constexpr EnumEntry<Algorithm> ALGORITHM_TABLE[] = {
      {"recommendation", Algorithm::RECOMMENDATION},
      {"exclusiveRecommendation", Algorithm::EXCLUSIVE_RECOMMENDATION},
      {"ruleAssociation", Algorithm::RULE_ASSOCIATION},
  };

  // Everything unrecognised used to become recommendation, so a misspelt
  // algorithm silently scored as the least restrictive of the three.
  static Algorithm read_algorithm(const XmlNode& output_field) {
    return read_enum(output_field, "algorithm", ALGORITHM_TABLE, Algorithm::EXCLUSIVE_RECOMMENDATION);
  }
};

#endif  // CPMML_ASSOCIATIONMODEL_H
