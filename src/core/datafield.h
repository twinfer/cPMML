
/*******************************************************************************
 * Copyright 2019 AMADEUS. All rights reserved.
 * Author: Paolo Iannino
 *******************************************************************************/

#ifndef CPMML_DATAFIELD_H
#define CPMML_DATAFIELD_H

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

#include "closure.h"
#include "datatype.h"
#include "indexer.h"
#include "intervalbuilder.h"
#include "optype.h"
#include "predicate.h"
#include "property.h"
#include "utils/lexical.h"
#include "value.h"
#include "xmlnode.h"
#include "bind/diagnostics.h"
#include "bind/load_scope.h"

/**
 * @class DataField
 * Class representing <a
 * href="http://dmg.org/pmml/v4-4/DataDictionary.html">PMML DataField</a>.
 *
 * It defines a feature available to the model, along with the values it can
 * assume. The constraints on the admissible values are enforced through the
 * class Predicate.
 */
class DataField {
 public:
  size_t n_values = 1;
  std::string name;
  // INTEGER for dataType="integer" (P2.4), whose lexical space is the XSD
  // integer's: an input "3.5" or "3.0" is not an integer
  // (MiningField::parse_input).
  DataType datatype;
  size_t index = std::numeric_limits<size_t>::max();
  OpType optype;
  // The two NaN flags (P6.8) sit in optype's padding, so the members after
  // them keep their offsets and DataField its size (the per-record reads of
  // MiningSchema::prepare touch them).
  // Whether a <Value property="missing"> of a float or double field reads as
  // NaN ("NaN", " NaN " after the whiteSpace collapse): every NaN input is
  // then missing, as a valid <Value value="NaN"/> makes every NaN input valid
  // (`nan_valid`), one rule for both (P6.8, decision (7a)).
  bool nan_missing = false;
  // Whether a Value of this DataField ends in an XML blank (P6.6b): a
  // MiningField that reads the field as a categorical string then reads the
  // Values again without them (MiningField's constructor).
  bool blank_values = false;
  // Whether a NaN input is a valid value of the field (P6.8, B39), decided
  // here and not by `constraints`, whose comparisons call NaN indeterminate
  // (D9) or, in a member lookup, find it: NaN is one value of the XSD value
  // space (XML Schema Part 2: Datatypes Second Edition §3.2.5: "not-a-number
  // (NaN)"), and §3.2.5 (§3.2.4 float alike): "NaN equals itself but is
  // incomparable with (neither greater than nor less than) any other value in
  // the value space", so it is a member of a Value list only when the list
  // names NaN (any NaN input, the same rule as `nan_missing`), and inside no
  // Interval. So it is valid unless a valid Value list leaves it out, an
  // invalid Value names it, or an Interval bounds the field
  // (DataDictionary.html: "If intervals are present, any data that is
  // outside the intervals will be considered invalid").
  bool nan_valid = true;
  // <Value property="missing"> declares the values that *stand for* a missing
  // value: "?", "NA", "-999" (DataDictionary.html: "It is possible to
  // explicitly define values which are interpreted as missing values"). They
  // are markers, not a replacement, and an input matches one in two ways
  // (§2.8, P6.4, B6):
  //   * by its raw text, before any conversion (a marker such as "?" on a
  //     double field is no value of the field, so text is all it can match);
  //   * by value, for a field that is not a string: the marker read in the
  //     field's type (Value::document, the K1 rule: an integer field's "-999.0"
  //     is the double -999, D22) against the input read in it, so on a double
  //     field "-999.0" and "-9.99e2" are the marker -999. DataDictionary.html:
  //     "The dataType reuses names and semantics of atomic types in XML
  //     Schema", whose link is XML Schema Part 2: Datatypes Second Edition
  //     (W3C Recommendation 28 October 2004), the one edition this rule
  //     cites. Its §3.2.5 (double; §3.2.4 float alike): "This datatype
  //     differs from that of [IEEE 754-1985] in that there is only one NaN
  //     and only one zero. This makes the equality and ordering of values in
  //     the data space differ from that of [IEEE 754-1985] only in that for
  //     schema purposes NaN = NaN." So -0 is the marker 0 and a NaN marker
  //     matches any NaN input (decided 2026-11-20 after P6.7, (7a); P6.8).
  std::set<std::string, std::less<>> missing_markers;  // transparent: inputs are looked up as views
  // The markers that are values of the field's (non-string) type, read in it;
  // a marker that is not one ("?" on a double field) is matched as text only.
  // A NaN marker is kept apart, in `nan_missing`: NaN == NaN is false in the
  // engine's (IEEE) comparison, but the marker list is a schema Value list,
  // where NaN = NaN (`missing_markers`).
  std::vector<Value> missing_values;
  // The <Value property="valid"> categories in document order. The constraint
  // predicate below holds the same set, but as a set and behind a Predicate, so
  // it answers "is this allowed" and not "which categories are there" -- and
  // the second question has an answer only the DataDictionary knows. It is what
  // GeneralRegression needs to recover a target category that has no PCells of
  // its own.
  std::vector<std::string> valid_values;
  Predicate constraints;

  DataField() = default;

  DataField(const std::string& name, const DataType& datatype)
      : n_values(1), name(name), datatype(datatype), index(std::numeric_limits<size_t>::max()) {}

  DataField(const XmlNode& node, const std::shared_ptr<Indexer>& indexer)
      : name(node.required_attribute("name")),
        datatype(DataType::read(node)),
        index(indexer->get_or_set(name, datatype).first),
        optype(OpType::read(node)) {
    read_values(node, false);
  }

 protected:
  // The Values and Intervals of `node`, this field's DataField element.
  //
  // Document text (§3.4, design commit P2.2): a valid or invalid
  // Value@value is a value of the field, read by the K1 rule, which
  // Value::document(text, datatype) is in the engine's storage (bind/load_scope.h:
  // an integer field's "4.0" is the double 4, rule 2); a missing marker is
  // matched as raw text first (§2.8), so it may be anything, and then, when
  // it is a value of the field's type, by that value (P6.4). Interval
  // margins are NUMBER (xs:double), whatever the field's type.
  //
  // `categories`: every Value is read without its trailing XML blanks, but
  // that none becomes another's text (lexical::without_trailing_blanks_distinct;
  // design item P6.6b, decided 2026-11-20 after P6.7 (d)). MiningField asks
  // for it when the field is a categorical string in its model, the fields
  // whose input P6.6 reads without them; DataDictionary.html, Values and
  // Intervals: "Trailing blanks in categorical input values are not
  // significant, and categorical values in PMML must not have trailing
  // blanks. Leading blanks are significant." The DataField itself keeps the
  // Values as written: a target's categories are output, not input (choice
  // (b) of P6.6b).
  void read_values(const XmlNode& node, bool categories) {
    auto values = node.get_childs("Value");
    std::vector<std::string> texts;
    texts.reserve(values.size());
    for (const auto& value : values) texts.push_back(value.required_attribute("value"));
    if (!categories)
      blank_values =
          std::any_of(texts.begin(), texts.end(), [](const std::string& t) { return lexical::has_trailing_blank(t); });
    if (categories) texts = lexical::without_trailing_blanks_distinct(std::move(texts));
    missing_markers.clear();
    missing_values.clear();
    valid_values.clear();
    constraints = Predicate();
    std::vector<Predicate> tmp_contraints;
    std::vector<Value> allowed_values;
    std::vector<Value> forbidden_values;
    // A valid or invalid Value that is no value of the field's type
    // (`<Value value="abc"/>` on an integer field) is no value of the field
    // (P6.15). DataDictionary.html: "The dataType reuses names and semantics
    // of atomic types in XML Schema", so the field's values are values of
    // that type. For a valid one it is a load error naming the field, the
    // Value and the declared type: "If a categorical or ordinal field
    // contains at least one Value element where the value of property is
    // valid, then the set of Value elements completely defines the set of
    // valid values", and a valid value outside the type is a contradiction
    // the document cannot be scored by (JPMML 1.7.7 refuses it too: a number
    // at load, a boolean at the first record compared with it). For an
    // invalid one it is dropped, with the binder's W-VALUE-NOT-OF-TYPE: the
    // complement set it would take out ("The range of valid values can
    // either be defined by specifying the set itself or by specifying
    // complement set") holds no such value, and an input of that text is no
    // value of the type, so it is malformed (MiningField::parse_input), an
    // invalid value whatever the Value says (JPMML 1.7.7 loads it alike).
    const auto not_of_type = [&](const std::string& text) {
      return std::string(cpmml::bind::code::kValueMalformed) + ": Value in DataField \"" + name +
             "\": Value@value=\"" + text + "\" of " + to_lower(datatype.to_string()) + " field \"" + name +
             "\" is not a value of that type (DataDictionary.html: \"The dataType reuses names and semantics of "
             "atomic types in XML Schema\")";
    };
    std::vector<std::string_view> properties;
    properties.reserve(values.size());
    for (std::size_t i = 0; i < values.size(); i++) {
      const std::string& text = texts[i];
      auto property = Property(values[i]);
      properties.push_back(property_name(property.value));
      switch (property.value) {
        case Property::PropertyValue::VALID: {
          if (!is_value_of_type(text)) throw cpmml::ParsingException(not_of_type(text));
          allowed_values.push_back(Value::document(text, datatype));
          valid_values.push_back(text);
          break;
        }
        case Property::PropertyValue::MISSING: {
          missing_markers.insert(text);
          if (datatype.value != DataType::DataTypeValue::STRING) {
            // Not a silent fallback: a marker outside the field's lexical
            // space is still a marker, of text (§2.8), as it always was.
            try {
              Value marker = Value::document(text, datatype);
              if (is_nan(marker))
                nan_missing = true;
              else
                missing_values.push_back(std::move(marker));
            } catch (const cpmml::ParsingException&) {
            }
          }
          break;
        }
        case Property::PropertyValue::INVALID: {
          // Not a silent fallback: the binder reports the Value
          // (W-VALUE-NOT-OF-TYPE), and it is dropped because it names no
          // value of the field (above), not because reading it failed.
          if (!is_value_of_type(text)) break;
          forbidden_values.push_back(Value::document(text, datatype));
          break;
        }
      }
    }
    // One property per value (design item P6.64, decision (29a); with (14w)):
    // a value listed under two properties is E-KEY-DUPLICATE, by the rule and
    // message the binder's report shares (bind::OnePropertyPerValue, which
    // quotes the spec). Checked on the Values as written (`categories` reads
    // them again for a MiningField, and makes no two texts one that were not
    // written alike, P6.6b and P6.63), and only when two properties occur.
    if (!categories && !cpmml::bind::OnePropertyPerValue::one_property(properties)) {
      cpmml::bind::OnePropertyPerValue seen(name, cpmml::bind::type_id(datatype));
      for (std::size_t i = 0; i < values.size(); i++)
        if (const auto twice = seen.add(texts[i], properties[i], i + 1))
          throw cpmml::ParsingException(std::string(cpmml::bind::code::kKeyDuplicate) + ": " + *twice);
    }
    // One place per value in an ordinal DataField's order (design item P6.65,
    // decision (30a); with (14w)): a value its valid Values list twice would
    // lose its later place (compare::OrdinalOrder ranks the first), so it is
    // E-KEY-DUPLICATE, by the rule and message the binder's report shares
    // (bind::OnePlacePerValue, which quotes the spec), on the Values as
    // written. A field another declaration reads as ordinal is checked where
    // its order is built (bind/load_scope.h ordinal_declaration).
    if (!categories && optype.value == OpType::OpTypeValue::ORDINAL) {
      cpmml::bind::OnePlacePerValue places("DataField " + cpmml::bind::detail::quoted_escaped(name),
                                           cpmml::bind::type_id(datatype));
      for (std::size_t i = 0; i < values.size(); i++)
        if (properties[i] == "valid")
          if (const auto twice = places.add(texts[i], i + 1))
            throw cpmml::ParsingException(std::string(cpmml::bind::code::kKeyDuplicate) + ": " + *twice);
    }
    using Op = PredicateOpType::PredicateOpTypeValue;
    auto intervals = node.get_childs("Interval");
    // NaN is decided by `nan_valid` (is_valid_value), never by the
    // member sets: a NaN member breaks the ordering of their std::set<double>
    // (NaN < x and x < NaN are both false, so NaN is "equivalent" to every
    // key), which made any input a member of a valid list that names NaN and
    // of an invalid one (P6.8, B39). So a NaN Value is taken out of both
    // lists before they are built; a valid list of NaN only leaves every
    // other value invalid (Op::FALSE).
    const auto drop_nan = [](std::vector<Value>& values) {
      const auto nan = std::remove_if(values.begin(), values.end(), [](const Value& v) { return is_nan(v); });
      const bool had = nan != values.end();
      values.erase(nan, values.end());
      return had;
    };
    const bool allowed_had_values = !allowed_values.empty();
    const bool nan_allowed = drop_nan(allowed_values);
    const bool nan_forbidden = drop_nan(forbidden_values);
    nan_valid = (!allowed_had_values || nan_allowed) && !nan_forbidden && intervals.empty();
    // The members are one per ContainerKey (a number itself, a string its
    // pool id), as the std::set<Value> they were: n_values counts the
    // distinct ones, NaN one of them.
    std::size_t n_allowed = nan_allowed ? 1 : 0;
    if (allowed_values.size() > 0) {
      tmp_contraints.push_back(Predicate(index, Op::IS_IN, allowed_values, false));
      n_allowed += tmp_contraints.back().values.size();
    } else if (allowed_had_values) {
      tmp_contraints.push_back(Predicate(PredicateOpType(Op::FALSE)));
    }
    if (forbidden_values.size() > 0) tmp_contraints.push_back(Predicate(index, Op::IS_NOT_IN, forbidden_values, false));

    // The Intervals together are one constraint, their union (P6.25, B67):
    // DataDictionary.html, "A continuous field may have an unlimited number
    // of intervals defining the range of valid values. If intervals are
    // present, any data that is outside the intervals will be considered
    // invalid", so a value inside any one of them is in the valid range.
    // That constraint is joined with the Values' ones above as before (a
    // value must also be in the valid Values, if any, and not an invalid
    // Value). One Interval is its own constraint, as it always was.
    if (intervals.size() == 1) {
      tmp_contraints.push_back(IntervalBuilder::build(intervals.front(), index, DataType::DataTypeValue::DOUBLE));
    } else if (intervals.size() > 1) {
      std::vector<Predicate> any_interval;
      any_interval.reserve(intervals.size());
      for (const auto& interval : intervals)
        any_interval.push_back(IntervalBuilder::build(interval, index, DataType::DataTypeValue::DOUBLE));
      tmp_contraints.push_back(Predicate(any_interval, Op::OR));
    }

    // An invalid Value NaN alone leaves no member set; the constraints are
    // then not empty, so that is_valid_value asks `nan_valid`,
    // and every other value passes them (Op::TRUE).
    if (!nan_valid && tmp_contraints.empty()) tmp_contraints.push_back(Predicate(PredicateOpType(Op::TRUE)));
    if (tmp_contraints.size() > 0) constraints = Predicate(tmp_contraints, Op::AND);

    n_values = n_allowed > 0 ? n_allowed : 1;
  }

 public:
  // Whether `value`, a value of the field (not missing), is valid. A missing
  // value is not an invalid one: PMML keeps the two apart, and
  // MiningSchema::prepare never asks for one (the isIn/interval constraint
  // would answer UNKNOWN for it). The record's validity is judged on its
  // inputs there, once, and not on its slots afterwards (P6.14).
  inline bool is_valid_value(const Value& value) const {
    if (constraints.is_empty) return true;
    if (is_nan(value)) [[unlikely]]
      return nan_valid;
    return constraints(value);
  }

  // Whether the document text `text` is a value of the field's dataType as
  // Value::document reads it (the K1 rule, §3.4: an integer field's text may
  // be an xs:double literal, rule 2), so that Value::document(text, datatype)
  // does not throw.
  bool is_value_of_type(std::string_view text) const {
    switch (datatype.value) {
      case DataType::DataTypeValue::STRING:
        return true;
      case DataType::DataTypeValue::BOOLEAN: {
        bool parsed = false;
        return lexical::parse_boolean(text, parsed);
      }
      case DataType::DataTypeValue::FLOAT: {
        float parsed = 0;
        return cpmml::types::detail::read_float(text, parsed);
      }
      case DataType::DataTypeValue::INTEGER:
      case DataType::DataTypeValue::DOUBLE: {
        double parsed = 0.0;
        return lexical::parse_double(text, parsed);
      }
    }
    throw std::logic_error("DataField::is_value_of_type: unknown DataType");
  }

  // A double or float NaN (an input reads one since P6.8, B39).
  static bool is_nan(const Value& value) {
    if (const auto* d = std::get_if<cpmml::types::Double>(&value.typed())) return d->v != d->v;
    if (const auto* f = std::get_if<cpmml::types::Float>(&value.typed())) return f->v != f->v;
    return false;
  }

  static std::string_view property_name(const Property::PropertyValue p) {
    switch (p) {
      case Property::PropertyValue::VALID:
        return "valid";
      case Property::PropertyValue::INVALID:
        return "invalid";
      case Property::PropertyValue::MISSING:
        return "missing";
    }
    throw std::logic_error("DataField::property_name: unknown property");
  }

  static std::unordered_map<std::string, DataField> to_datafields(const std::vector<XmlNode>& nodes,
                                                                  const std::shared_ptr<Indexer>& indexer) {
    std::unordered_map<std::string, DataField> result;
    for (const auto& node : nodes) result[node.required_attribute("name")] = DataField(node, indexer);

    return result;
  }
};

#endif
