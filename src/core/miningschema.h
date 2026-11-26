
/*******************************************************************************
 * Copyright 2019 AMADEUS. All rights reserved.
 * Author: Paolo Iannino
 *******************************************************************************/

#ifndef CPMML_MININGSCHEMA_H
#define CPMML_MININGSCHEMA_H

#include <unordered_map>
#include <unordered_set>

#include "datafield.h"
#include "miningfield.h"

/**
 * @class MiningSchema
 *
 * Class Representing  <a href="http://dmg.org/pmml/v4-4/MiningSchema.html">PMML
 * MiningSchema</a>.
 *
 * It is a collection of MiningFields. See MiningField.
 *
 * Notice that the link with the values defined in DataDictionary is performed
 * by deriving MiningFields from DataFields.
 *
 * Through the method prepare, each input is read into its slot and given its
 * MiningField's treatments; it names the field whose input fails the record.
 */
class MiningSchema {
 public:
  std::unordered_map<std::string, MiningField> raw_miningfields;
  std::vector<MiningField> miningfields;
  // The model's target (design item P6.42, D90): target_name is the name of
  // its target MiningField (bind::target_mining_field: the first MiningField
  // of usageType target or predicted in document order, a field that is no
  // DataField included; empty: none), the binder's Scope::target too; target
  // is that MiningField when it names a DataField, else empty (a segment's
  // target that is a DerivedField of the enclosing model or an earlier
  // segment's OutputField has no MiningField treatment, other_fields).
  std::string target_name;
  MiningField target;
  size_t target_index = std::numeric_limits<size_t>::max();
  // MiningFields naming no DataField: in a Segment, the OutputFields of the
  // modelChain segments before it, or the DerivedFields of the enclosing
  // MiningModel. They carry no MiningField treatment, but they are in the
  // model's scope, so a LocalTransformations DerivedField may read them.
  std::unordered_set<std::string> other_fields;

  MiningSchema() = default;

  MiningSchema(const XmlNode& node, const DataDictionary& data_dictionary)
      : raw_miningfields(MiningField::to_miningfields(node.get_childs("MiningField"), data_dictionary)),
        miningfields(to_values<std::string, MiningField>(raw_miningfields)),
        target_name(cpmml::bind::target_mining_field(node.xml()).attribute("name").value()),
        target(get_target(target_name, raw_miningfields)),
        target_index(target.index),
        other_fields(get_other_fields(node, data_dictionary)) {}

  inline static std::unordered_set<std::string> get_other_fields(const XmlNode& node,
                                                                const DataDictionary& data_dictionary) {
    std::unordered_set<std::string> result;
    for (const auto& child : node.get_childs("MiningField")) {
      const std::string name = child.required_attribute("name");
      if (data_dictionary.datafields.find(name) == data_dictionary.datafields.cend()) result.insert(name);
    }
    return result;
  }

  // The MiningField of the model's target `name` (target_name), or an empty
  // MiningField when there is none or it names no DataField. It used to be
  // the first target MiningField naming a DataField in the order of
  // `miningfields` (an unordered_map's order), so with two target
  // MiningFields the engine's target was a hash-order choice, and with a
  // first one naming no DataField the engine took a later one where the
  // binder took the first (P6.42: the applied Target followed the binder's
  // target, the rest of the engine its own). MiningSchema.html: target
  // "field that was used a training target"; JPMML 1.7.7 refuses a model with
  // two ("Expected 1 target field, got 2 target fields"); cPMML loads it.
  inline static MiningField get_target(const std::string& name,
                                       const std::unordered_map<std::string, MiningField>& raw_miningfields) {
    if (name.empty()) return MiningField();
    const auto it = raw_miningfields.find(name);
    return it == raw_miningfields.cend() ? MiningField() : it->second;
  }

  inline const MiningField& operator[](const std::string& feature_name) const {
    return raw_miningfields.at(feature_name);
  }

  inline const MiningField& operator[](const size_t& feature_index) const { return miningfields[feature_index]; }

  inline bool contains(const std::string& feature_name) const {
    return raw_miningfields.find(feature_name) != raw_miningfields.cend();
  }

  // Whether the MiningSchema lists the field at all, DataField or not.
  inline bool references(const std::string& feature_name) const {
    return contains(feature_name) || other_fields.find(feature_name) != other_fields.cend();
  }

  inline const MiningField& at(const std::string& feature_name) const { return raw_miningfields.at(feature_name); }

  // Reads the record's inputs into their slots and applies each
  // MiningField's treatments (MiningSchema.html), in this order: a missing
  // input (absent, or a DataDictionary missing marker by text or by value)
  // takes missingValueReplacement or stays missing; text that is no value of
  // the dataType, and a value outside the field's Values or Intervals, takes
  // invalidValueTreatment; only a valid value takes the outlier treatment
  // (MiningSchema.html: "Outliers are valid numeric values which are either
  // greater than the specified highValue or less than the specified
  // lowValue"; P6.14, B66).
  //
  // Validity is a property of the input, judged once, before any treatment:
  // the value a treatment writes (missingValueReplacement,
  // invalidValueReplacement, an asExtremeValues bound) is the field's value
  // and is not judged again, also when it is outside the field's Values or
  // Intervals (P6.14, B65). MiningSchema.html: missingValueReplacement "If
  // this attribute is specified then a missing input value is automatically
  // replaced by the given value"; "If an input value is missing, then a PMML
  // consumer must replace it with the specified value"; asValue "specifies
  // that an invalid input value should be replaced with the value specified
  // by attribute invalidValueReplacement"; asExtremeValues "outlier values
  // are changed to a specific high or low value defined in MiningField"; and
  // invalidValueTreatment, the treatment of an invalid value, "specifies how
  // invalid input values are handled". JPMML 1.7.7 keeps every replacement.
  //
  // Returns the first MiningField whose input is invalid under the default
  // invalidValueTreatment (no attribute: returnInvalid), or nullptr: the
  // caller fails the record with it once the TransformationDictionary is
  // evaluated (InternalModel::invalid_input, B45), as MiningSchema::validate
  // did before P6.14. An explicit invalidValueTreatment="returnInvalid"
  // throws here (MiningField::handle_invalid), as it always did. Every
  // caller must handle the field it returns ([[nodiscard]], P6.24, B79).
  [[nodiscard]] const MiningField* prepare(Sample& sample,
                                           const std::unordered_map<std::string, std::string>& input) const {
#ifdef DEBUG
    std::cout << "BEFORE MINING SCHEMA PREPARATION: " << sample << std::endl;
#endif
    const MiningField* first_invalid = nullptr;
    for (const auto& miningfield : miningfields) {
      if (miningfield.field_usage_type.value != FieldUsageType::FieldUsageTypeValue::TARGET &&
          miningfield.field_usage_type.value != FieldUsageType::FieldUsageTypeValue::GROUP) {
        const auto found = input.find(miningfield.name);
        const bool invalid = prepare_field(miningfield, sample[miningfield.index].value,
                                           found == input.cend() ? nullptr : &found->second);
        if (invalid && !first_invalid) first_invalid = &miningfield;
      }
    }
#ifdef DEBUG
    std::cout << "AFTER MINING SCHEMA PREPARATION: " << sample << std::endl;
#endif
    return first_invalid;
  }

  // One MiningField's input through the treatments, in the order and by the
  // rules prepare() states: `raw_input` is the input's text, nullptr when the
  // field is absent; `slot` receives the field's value. Returns true when the
  // input is invalid under the default invalidValueTreatment (no attribute:
  // returnInvalid), which the caller turns into the record's failure; an
  // explicit returnInvalid throws here. The target's actual value, which
  // prepare() skips, goes through it too (InternalModel::score, P6.18, B70).
  [[nodiscard]] inline static bool prepare_field(const MiningField& miningfield, Value& slot,
                                                 const std::string* raw_input) {
    if (raw_input == nullptr) {  // field is absent
      slot = miningfield.handle_missing();
      return false;
    }
    // A categorical string input without its trailing blanks (P6.6).
    const std::string_view raw = miningfield.input_text(*raw_input);
    // A token the DataDictionary declared as a missing marker is missing
    // input, not data: it takes the same path as an absent field. Any
    // other text is read, "" included (P6.8, B37): the empty string of a
    // string field, a malformed value of any other type
    // (MiningField::parse_input).
    if (miningfield.is_missing_marker(raw)) {
      slot = miningfield.handle_missing();
      return false;
    }
    // Text that does not read as the field's dataType is an invalid value.
    // It used to be caught here as a conversion failure and treated as
    // missing -- and "3abc" read as 3 and was not caught at all. The same
    // catch turned returnInvalid's exception into a missing value.
    switch (miningfield.parse_input(raw, slot)) {
      case MiningField::InputStatus::MALFORMED:
        slot = miningfield.handle_malformed(raw);
        return false;
      case MiningField::InputStatus::VALID:
        break;
    }
    return treat_value(miningfield, slot);
  }

  // A value of the enclosing scope through this MiningField's treatments
  // (design item P6.27, B82): a segment model's target MiningField applied to
  // the value its enclosing model holds for the field, which that model's own
  // MiningSchema has already treated. FieldScope.html: "Within a model
  // element, all data must flow in through its MiningSchema"; "The
  // MiningSchema of a particular model can refer to any fields available in
  // the enclosing scope of its parent model"; "values handled at the
  // top-level (i.e., values that don't pass through the MiningSchema "asIs")
  // will not make it to sub-models". So a missing value takes this field's
  // missingValueReplacement, and a value takes the same steps as a parsed
  // input (treat_value): a marker by value is missing, an invalid value takes
  // invalidValueTreatment (true under the default returnInvalid, which the
  // caller turns into the record's failure), a valid one the outlier
  // treatment. A MiningField without treatments does not re-judge the value
  // (MiningField::passes_through; the caller does not call this then).
  [[nodiscard]] inline static bool prepare_value(const MiningField& miningfield, Value& slot) {
    if (slot.is_missing()) {
      slot = miningfield.handle_missing();
      return false;
    }
    return treat_value(miningfield, slot);
  }

  // The steps of a value of the field's type, for prepare_field and
  // prepare_value: `slot` holds the value and receives the field's value.
  [[nodiscard]] inline static bool treat_value(const MiningField& miningfield, Value& slot) {
    // A value equal to a marker read in the field's type is missing too
    // (P6.4, B6: on a double field "-999.0" is the marker -999), before
    // validity: DataDictionary.html "any data that is outside the
    // intervals will be considered invalid (except for discrete Values
    // whose property attribute identify them as missing)".
    if (miningfield.is_missing_value(slot)) {
      slot = miningfield.handle_missing();
      return false;
    }
    if (miningfield.is_invalid(slot)) {
      // Under the default treatment the record fails (returnInvalid);
      // asIs keeps the value as given (P6.13, B64), which, being no valid
      // value, is no outlier either (B66).
      if (!miningfield.hasInvalidTreatment) return true;
      slot = miningfield.handle_invalid(slot);
      return false;
    }
    if (miningfield.hasOutlierTreatment && miningfield.is_outlier(slot)) slot = miningfield.handle_outlier(slot);
    return false;
  }
};

#endif
