
/*******************************************************************************
 * Copyright 2019 AMADEUS. All rights reserved.
 * Author: Paolo Iannino
 *******************************************************************************/

#ifndef CPMML_MININGFIELD_H
#define CPMML_MININGFIELD_H

#include <cmath>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "bind/load_scope.h"
#include "fieldusagetype.h"
#include "invalidvaluetreatmentmethod.h"
#include "missingvaluetreatmentmethod.h"
#include "optype.h"
#include "outliertreatmentmethod.h"
#include "xmlnode.h"

/**
 * @class MiningField
 *
 * Class representing  <a href="http://dmg.org/pmml/v4-4/MiningSchema.html">PMML
 * MiningField</a>.
 *
 * It defines a field used by the model, along with its usage type and the
 * behaviour in case of missing/invalid values. See also: DataDictionary,
 * InvalidValueTreatmentMethod, MissingValueTreatmentMethod,
 * OutlierTreatmentMethos, FieldUsageType.
 */
class MiningField : public DataField {
 public:
  bool empty = true;
  FieldUsageType field_usage_type;
  // No optype member here: it used to shadow DataField::optype and was set
  // unconditionally from the MiningField node, so a MiningField without the
  // optional attribute reported UNDEFINED and hid the DataDictionary's answer.
  // The spec has MiningField/@optype *override* the DataField's, not replace
  // it, so the ctor overwrites the inherited one only when the attribute is
  // there.
  bool hasOutlierTreatment = false;
  OutlierTreatmentMethod outliertreatmentmethod;
  bool hasLowValue = false;
  Value low_value;
  bool hasHighValue = false;
  Value high_value;
  bool hasMissingReplacement = false;
  Value missingvalue_replacement;
  MissingValueTreatmentMethod missingvalue_treatmentmethod;
  bool hasInvalidTreatment = false;
  // Whether this model reads the field as a categorical string (P6.6,
  // P6.6b; reads_categories): the binder's answer for this MiningField,
  // bind::mining_categorical_input, the one function the binder's warnings
  // and the engine's reading share. Beside the other flags, in their padding.
  bool categorical_string = false;
  InvalidValueTreatmentMethod invalidvalue_treatmentmethod;
  Value invalidvalue_replacement;  // asValue only

  MiningField() = default;

  MiningField(const std::string& name, const DataType& datatype) : DataField(name, datatype), empty(false) {}

  MiningField(XmlNode node, const DataField& data_field)
      : DataField(data_field),
        empty(false),
        field_usage_type(FieldUsageType::read(node)),
        hasOutlierTreatment(node.exists_attribute("outliers")),
        outliertreatmentmethod(OutlierTreatmentMethod::read(node)),
        // pmml-4-4.xsd: lowValue and highValue are NUMBER (xs:double), not
        // values of the field (§3.4, L2): on an integer field a bound 2.5 is
        // the double 2.5, which the clamped value takes (D22, the slot
        // widened). An absent bound is no bound on that side (P6.26, B31):
        // −∞ for lowValue and +∞ for highValue, which no value is less or
        // greater than (is_outlier).
        hasLowValue(node.exists_attribute("lowValue")),
        low_value(hasOutlierTreatment && hasLowValue ? Value(node.required_double_attribute("lowValue"))
                                                     : Value(-std::numeric_limits<double>::infinity())),
        hasHighValue(node.exists_attribute("highValue")),
        high_value(hasOutlierTreatment && hasHighValue ? Value(node.required_double_attribute("highValue"))
                                                       : Value(std::numeric_limits<double>::infinity())),
        // missingValueReplacement and invalidValueReplacement are xs:string
        // values of the field, read by the K1 rule (§3.4): Value(text,
        // datatype) is that rule in the engine's storage (Value::document),
        // so an integer field's "2.5" is the double 2.5 (rule 2; the design
        // widens the slot, W-SLOT-WIDENED, which a double slot already is).
        hasMissingReplacement(node.exists_attribute("missingValueReplacement")),
        missingvalue_replacement(hasMissingReplacement
                                     ? Value::document(node.required_attribute("missingValueReplacement"), datatype)
                                     : Value()),
        // missingValueTreatment is not consulted while scoring (the replacement
        // is missingValueReplacement), except that returnInvalid, which cPMML
        // does not implement, is refused at load.
        missingvalue_treatmentmethod(MissingValueTreatmentMethod::read(node)),
        hasInvalidTreatment(node.exists_attribute("invalidValueTreatment")),
        invalidvalue_treatmentmethod(InvalidValueTreatmentMethod::read(node)) {
    if (node.exists_attribute("optype")) optype = OpType::read(node);
    // MiningSchema.html, outliers: "Outliers are valid numeric values which
    // are either greater than the specified highValue or less than the
    // specified lowValue." A string or boolean field has no numeric values,
    // so none of its values is an outlier and the treatment has nothing to
    // treat (P6.26, B81, D67): without this, is_outlier compared the
    // value's as_double(), a string's legacy code or a boolean's 0 or 1,
    // with the bounds and clamped it to a number. The bounds are still read
    // (a malformed one stays a load error); the binder warns
    // (W-OUTLIERS-NOT-NUMERIC). JPMML 1.7.7 fails the evaluation instead.
    if (hasOutlierTreatment &&
        (datatype.value == DataType::DataTypeValue::STRING || datatype.value == DataType::DataTypeValue::BOOLEAN))
      hasOutlierTreatment = false;
    // Asked of a string field only: no other is a categorical string input.
    if (datatype.value == DataType::DataTypeValue::STRING)
      categorical_string = cpmml::bind::mining_categorical_input(node, name);
    // Design item P6.6b (decided 2026-11-20 after P6.7 (d)). DataDictionary.html,
    // Values and Intervals: "Trailing blanks in categorical input values are
    // not significant, and categorical values in PMML must not have trailing
    // blanks. Leading blanks are significant." This field reads its input
    // without them (input_text, P6.6) when this model reads it as a
    // categorical string (reads_categories, the binder's answer), so the
    // categorical values it compares that input with are read without them
    // too, here: the DataField's Values (valid, invalid and missing; no Value
    // becomes another's text) and the two replacements, which are values of
    // the field and reach the same predicates (the binder warns,
    // W-CATEGORY-TRAILING-BLANKS). A DataField that this model reads as
    // ordinal keeps its Values as written, as its input keeps its blanks.
    if (reads_categories() && (blank_values || node.exists_attribute("missingValueReplacement"))) {
      pugi::xml_node pmml = node.xml();  // the document element, PMML
      while (pmml.parent() && pmml.parent().type() == pugi::node_element) pmml = pmml.parent();
      const pugi::xml_node data_field_node =
          pmml.child("DataDictionary").find_child_by_attribute("DataField", "name", name.c_str());
      if (blank_values && data_field_node) read_values(XmlNode(data_field_node), true);
      if (hasMissingReplacement)
        missingvalue_replacement = Value::document(
            std::string(lexical::without_trailing_blanks(node.required_attribute("missingValueReplacement"))),
            datatype);
    }
    // asValue without the value to use has nothing to replace with. JPMML
    // 1.7.7 loads such a document and fails on the first invalid input; the
    // fault is in the document, so it is reported when the document is read.
    if (invalidvalue_treatmentmethod.value == InvalidValueTreatmentMethod::InvalidValueTreatmentMethodValue::AS_VALUE) {
      if (!node.exists_attribute("invalidValueReplacement"))
        throw cpmml::ParsingException("MiningField " + name +
                                      ": invalidValueTreatment=\"asValue\" needs invalidValueReplacement");
      const std::string replacement = node.required_attribute("invalidValueReplacement");
      invalidvalue_replacement = Value::document(
          reads_categories() ? std::string(lexical::without_trailing_blanks(replacement)) : replacement, datatype);
    }
    // pmml-4-4.xsd: importance is an optional PROB-NUMBER without a default.
    // No scoring rule reads it, so it is checked and not kept (a member
    // would grow every MiningField, which scoring reads per record).
    (void)node.optional_double_attribute("importance");
  };

  static std::unordered_map<std::string, MiningField> to_miningfields(std::vector<XmlNode> nodes,
                                                                      const DataDictionary& data_dictionary) {
    std::unordered_map<std::string, MiningField> result;
    for (auto it = nodes.cbegin(); it != nodes.cend(); it++) {
      const std::string name = it->required_attribute("name");
      check_outlier_bounds(*it, name);
      if (data_dictionary.datafields.find(name) == data_dictionary.datafields.cend())
        continue;  // this field is an output

      MiningField mining_field(*it, data_dictionary[name]);
      result.insert(std::make_pair(mining_field.name, mining_field));
    }

    return result;
  }

  // Whether this field's input is a categorical string in this model, read
  // without its trailing blanks (P6.6), and the categories compared with it
  // too (P6.6b): categorical_string.
  inline bool reads_categories() const { return categorical_string; }

  inline Value handle_missing() const { return hasMissingReplacement ? missingvalue_replacement : Value(); }

  // Whether a segment model's MiningField passes the value of the enclosing
  // scope on as it is (design §3.2 "Aliasing": "A child MiningField with no
  // treatment attributes ... is an alias of the parent's slot: no step, no
  // copy"): no missingValueReplacement, invalidValueTreatment returnInvalid
  // (written or by default), no outlier treatment but asIs. Such a field does
  // not judge the value again, so a value its enclosing model kept asIs is
  // used as it is; any other goes through MiningSchema::prepare_value. JPMML
  // 1.7.7 alike (P6.27). Read for a segment's target (P6.27, B82), its
  // MiningFields of fields that are no DataField (P6.32, B87) and of
  // DataFields (P6.41, B83; bind::mining_field_treats is the document-side
  // mirror, for the binder's and the DAG's segment_needs).
  inline bool passes_through() const {
    return !hasMissingReplacement &&
           invalidvalue_treatmentmethod.value == InvalidValueTreatmentMethod::InvalidValueTreatmentMethodValue::RETURN_INVALID &&
           (!hasOutlierTreatment ||
            outliertreatmentmethod.value == OutlierTreatmentMethod::OutlierTreatmentMethodValue::AS_IS);
  }

  // Whether this MiningField, applied to a value of the enclosing scope
  // (MiningSchema::prepare_value), can change it: it does not pass the value
  // on (passes_through), and it is not invalidValueTreatment="asIs" alone
  // (no missingValueReplacement, no outlier treatment but asIs) over a field
  // without missing markers by value, whose steps keep every value as it is
  // (handle_missing gives a missing value, handle_invalid and handle_outlier
  // under asIs the value itself), so that it makes no step and no sample copy
  // per record (design item P6.41, B83; a tree ensemble's trees often list
  // every input asIs). bind::mining_field_treats is its document-side mirror.
  inline bool treats_enclosing_value() const {
    if (passes_through()) return false;
    if (!hasMissingReplacement &&
        invalidvalue_treatmentmethod.value == InvalidValueTreatmentMethod::InvalidValueTreatmentMethodValue::AS_IS &&
        (!hasOutlierTreatment ||
         outliertreatmentmethod.value == OutlierTreatmentMethod::OutlierTreatmentMethodValue::AS_IS))
      return !missing_values.empty() || nan_missing;
    return true;
  }

  // The text of an input as the field reads it (P6.6). DataDictionary.html:
  // "Trailing blanks in categorical input values are not significant, and
  // categorical values in PMML must not have trailing blanks. Leading blanks
  // are significant." So for a field whose optype (the MiningField's, else
  // the DataField's) is categorical and whose dataType is string, the
  // trailing XML blanks (#x20, #x9, #xA, #xD; BuiltinFunctions.html
  // trimBlanks: "Blanks include tab and newline characters") are dropped
  // before anything reads the text: the missing markers, the field's Values
  // and every predicate, so "a " is the input "a", "NA " the marker "NA" and
  // "   " the same input as "", the empty string (P6.8). Leading blanks are
  // kept, and an ordinal or continuous field keeps its text as given (the
  // sentence names categorical values). Every other dataType reads its text
  // by the XSD lexical rules, whose whiteSpace collapse already drops blanks
  // at either end (lexical.h). JPMML 1.7.7 keeps trailing blanks (D49).
  // A view of `raw`, which must outlive it.
  inline std::string_view input_text(const std::string& raw) const {
    std::string_view text(raw);
    if (text.empty() || !lexical::is_xml_space(text.back()) || !reads_categories()) return text;
    while (!text.empty() && lexical::is_xml_space(text.back())) text.remove_suffix(1);
    return text;
  }

  // True when the raw input token is one the DataDictionary declared as
  // standing for a missing value (<Value property="missing">).
  inline bool is_missing_marker(std::string_view raw) const {
    return !missing_markers.empty() && missing_markers.find(raw) != missing_markers.cend();
  }

  // True when `parsed`, an input read as a value of the field's type (not
  // missing, not a string), is one the DataDictionary declared as standing
  // for a missing value (P6.4, B6): numbers and booleans by the number they
  // are, in the promoted type (Functions.html: "implicit casts are allowed in
  // the direction of less restriction"; the integer -999 against an integer
  // field's marker "-999.0", the double -999, D22), so 0 = −0, and a NaN
  // marker matches any NaN input (XML Schema Part 2: Datatypes Second Edition
  // §3.2.5: "there is only one NaN and only one zero ... for schema purposes
  // NaN = NaN"; decided 2026-11-20 after P6.7, (7a), P6.8). The comparison
  // functions keep NaN ≠ NaN (D9); this is the Value list's membership.
  inline bool is_missing_value(const Value& parsed) const {
    for (const Value& marker : missing_values)
      if (parsed.as_double() == marker.as_double()) return true;
    return nan_missing && is_nan(parsed);
  }

  // Whether a valid value is an outlier (P6.26, B31). MiningSchema.html:
  // "Outliers are valid numeric values which are either greater than the
  // specified highValue or less than the specified lowValue"; "highValue and
  // lowValue: bounds of the valid range for the field used in conjunction
  // with the above attributes. At least one of those values is required when
  // outlierTreatmentMethod="asExtremeValues" or
  // outlierTreatmentMethod="asMissingValues"." So one bound is enough: a
  // MiningField with lowValue only has outliers below it and none above, one
  // with highValue only the converse (an absent bound is ±∞, the
  // constructor; ±INF itself is then an outlier only against a bound that
  // is given). With neither bound the document is refused at load
  // (check_outlier_bounds). Under asIs, or without the outliers attribute,
  // nothing is treated (handle_outlier keeps the value; is_outlier is not
  // asked without the attribute). A NaN is less and greater than nothing,
  // so it is no outlier. A string or boolean field has no outliers: the
  // constructor clears hasOutlierTreatment for it (B81, D67).
  //
  // lowValue, highValue: pmml-4-4.xsd NUMBER, compared as the doubles they
  // are (a number field's value widened to double: exact).
  inline bool is_outlier(const Value& value) const {
    return hasOutlierTreatment &&
           (value.as_double() < low_value.as_double() || value.as_double() > high_value.as_double());
  }

  // MiningSchema.html: "At least one of those values is required when
  // outlierTreatmentMethod="asExtremeValues" or
  // outlierTreatmentMethod="asMissingValues"." A MiningField with such a
  // treatment and neither bound has no outlier to treat; the fault is in
  // the document, so it is a load error (P6.26, B31; JPMML 1.7.7 refuses it
  // too: "Element MiningField is not valid"). Asked of every MiningField,
  // also one that names no DataField (MiningSchema::other_fields).
  static void check_outlier_bounds(const XmlNode& node, const std::string& name) {
    if (node.exists_attribute("lowValue") || node.exists_attribute("highValue")) return;
    const auto method = OutlierTreatmentMethod::read(node).value;
    if (method == OutlierTreatmentMethod::OutlierTreatmentMethodValue::AS_IS) return;
    const bool extreme_values = method == OutlierTreatmentMethod::OutlierTreatmentMethodValue::AS_EXTREME_VALUES;
    throw cpmml::ParsingException("MiningField " + name + ": outliers=\"" +
                                  (extreme_values ? "asExtremeValues" : "asMissingValues") +
                                  "\" needs lowValue or highValue (MiningSchema.html: \"At least one of those "
                                  "values is required\")");
  }

  inline Value handle_outlier(const Value& value) const {
    switch (outliertreatmentmethod.value) {  // an outlier: below lowValue or above highValue
      case OutlierTreatmentMethod::OutlierTreatmentMethodValue::AS_MISSING_VALUES:
        return handle_missing();
      case OutlierTreatmentMethod::OutlierTreatmentMethodValue::AS_EXTREME_VALUES:
        // MiningSchema.html: "if x<lowValue then x = lowValue", "if
        // x>highValue then x = highValue"; an absent lowValue is −∞, so
        // with highValue alone every outlier is above it.
        if (value.as_double() < low_value.as_double()) return extreme(low_value);
        return extreme(high_value);
      default:
        return value;  // "asIs" treatment
    }
  }

  // The value an outlier takes under asExtremeValues: the bound, which
  // pmml-4-4.xsd types NUMBER (xs:double) and which is compared as one, as a
  // value of the field. MiningSchema.html: asExtremeValues "outlier values
  // are changed to a specific high or low value defined in MiningField"; the
  // field's value is of its dataType, and every double literal is a float
  // literal (XML Schema Part 2 §3.2.4.1, §3.2.5.1), so for a float field the
  // bound read as a float (§3.4 K1 rule 1): the double rounded to the nearest
  // float (P6.2; JPMML 1.7.7: a bound 0.1 gives 0.10000000149011612). An
  // integer field keeps the double bound (D22, the slot widened) as its
  // integer slot holds a number (Value::integer_slot): a whole bound is the
  // integer, so a bound -0 is the integer 0, which XML Schema Part 2 §3.3.13
  // integer has one of (P6.29, B76; it widens to +0); a bound 2.5 the double.
  inline Value extreme(const Value& bound) const {
    if (datatype.value == DataType::DataTypeValue::INTEGER) return Value::integer_slot(bound.as_double());
    if (datatype.value != DataType::DataTypeValue::FLOAT) return bound;
    return Value(cpmml::types::Float{cpmml::types::narrow_to_float(bound.as_double())});
  }

  inline bool is_invalid(const Value& value) const { return !is_valid_value(value); }

  inline Value handle_invalid(const Value& value) const {
    switch (invalidvalue_treatmentmethod.value) {
      case InvalidValueTreatmentMethod::InvalidValueTreatmentMethodValue::RETURN_INVALID:
        throw cpmml::InvalidValueException("Invalid value for field: " + name);
      case InvalidValueTreatmentMethod::InvalidValueTreatmentMethodValue::AS_MISSING:
        return handle_missing();
      case InvalidValueTreatmentMethod::InvalidValueTreatmentMethodValue::AS_VALUE:
        return invalidvalue_replacement;
      case InvalidValueTreatmentMethod::InvalidValueTreatmentMethodValue::AS_IS:
        return value;
    }
    return value;  // unreachable: the switch is exhaustive
  }

  // ---- reading an input value ------------------------------------------------
  //
  // An input value is text, read in the lexical space of the field's dataType
  // (lexical.h; DataDictionary.html: "The dataType reuses names and semantics
  // of atomic types in XML Schema"). Text that is not a value of that type is
  // an *invalid* value, not a missing one and never a silent 0 or false; it
  // goes to invalidValueTreatment, which applies whether or not the attribute
  // is written (its default is returnInvalid). As in JPMML 1.7.7:
  //   returnInvalid  the record is not scored (InvalidValueException);
  //   asMissing      the value is missing: missingValueReplacement, if any;
  //   asValue        the value is invalidValueReplacement;
  //   asIs           there is no value of the field's type to keep, so the
  //                  record is not scored either (JPMML: NumberFormatException).
  // A missing input is an absent one (DataDictionary.html: "Input value is
  // missing, for example, if a database column contains a null value") or a
  // declared marker; text, the empty text included, is read (P6.8, B37):
  //   string         any text is a value: XML Schema Part 2 §3.2.1, "The
  //                  value space of string is the set of finite-length
  //                  sequences of characters", the sequence of none included,
  //                  so "" is the empty string;
  //   other types    "" is in no lexical space (§3.2.2.1 boolean: "the
  //                  following legal literals {true, false, 1, 0}";
  //                  §3.3.13.1 integer: "a finite-length sequence of decimal
  //                  digits (#x30-#x39) with an optional leading sign";
  //                  §3.2.4.1 float and §3.2.5.1 double: "a mantissa
  //                  followed, optionally, by ... an exponent"), so it is
  //                  malformed, an invalid value.
  // A float or double "NaN" is a value (P6.8, B39): XML Schema Part 2 §3.2.5
  // double, "the value space of double also contains the following three
  // special values: positive and negative zero, positive and negative
  // infinity and not-a-number (NaN)" (§3.2.4 float alike), and §3.2.5.1 "The
  // special values positive and negative infinity and not-a-number have
  // lexical representations INF, -INF and NaN, respectively". It is valid
  // unless the field's Values or Intervals leave it out (it lies in no
  // Interval and equals no Value; DataDictionary.html: "If intervals are
  // present, any data that is outside the intervals will be considered
  // invalid"). JPMML 1.7.7 refuses it on every field ("cannot accept invalid
  // value NaN"): D55.
  enum class InputStatus { VALID, MALFORMED };

  [[nodiscard]] inline InputStatus parse_input(std::string_view raw, Value& parsed) const {
    switch (datatype.value) {
      case DataType::DataTypeValue::STRING:
        parsed = Value::string(raw);
        return InputStatus::VALID;
      case DataType::DataTypeValue::BOOLEAN: {
        bool b = false;
        if (!lexical::parse_boolean(raw, b)) return InputStatus::MALFORMED;
        parsed = Value(cpmml::types::Boolean{b});
        return InputStatus::VALID;
      }
      case DataType::DataTypeValue::INTEGER: {
        double d = 0.0;
        if (!lexical::parse_integer_as_double(raw, d)) return InputStatus::MALFORMED;
        parsed = Value::integer_slot(d);
        return InputStatus::VALID;
      }
      case DataType::DataTypeValue::FLOAT: {
        // XML Schema Part 2 §3.2.4: "float is patterned after the IEEE
        // single-precision 32-bit floating point type"; a decimal
        // "maps to the normalized value in the value space of float that is
        // closest to d" (P6.2, B4: 0.1 is 0.10000000149011612, 3.4e39 is
        // INF, 1e-50 is 0).
        float f = 0;
        if (!cpmml::types::detail::read_float(raw, f)) return InputStatus::MALFORMED;
        parsed = Value(cpmml::types::Float{f});
        return InputStatus::VALID;
      }
      case DataType::DataTypeValue::DOUBLE: {
        double d = 0.0;
        if (!lexical::parse_double(raw, d)) return InputStatus::MALFORMED;
        parsed = Value(d);
        return InputStatus::VALID;
      }
    }
    return InputStatus::MALFORMED;  // unreachable: the switch is exhaustive
  }

  inline Value handle_malformed(std::string_view raw) const {
    switch (invalidvalue_treatmentmethod.value) {
      case InvalidValueTreatmentMethod::InvalidValueTreatmentMethodValue::RETURN_INVALID:
        throw cpmml::InvalidValueException("Invalid value for field " + name + ": \"" + std::string(raw) +
                                           "\" is not a valid " + to_lower(datatype.to_string()));
      case InvalidValueTreatmentMethod::InvalidValueTreatmentMethodValue::AS_IS:
        throw cpmml::InvalidValueException("Invalid value for field " + name + ": \"" + std::string(raw) +
                                           "\" is not a valid " + to_lower(datatype.to_string()) +
                                           " and cannot be used asIs");
      default:
        return handle_invalid(Value());
    }
  }
};

#endif
