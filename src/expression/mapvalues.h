
/*******************************************************************************
 * Copyright 2019 AMADEUS. All rights reserved.
 * Author: Paolo Iannino
 *******************************************************************************/

#ifndef CPMML_MAPVALUES_H
#define CPMML_MAPVALUES_H

#include <map>
#include <set>

#include "core/compare.h"
#include "bind/load_scope.h"
#include "expression.h"
#include "treetable/treetable.h"

/**
 * @class MapValues
 *
 * Class representing <a
 * href="http://dmg.org/pmml/v4-4/Transformations.html#xsdElement_MapValues">PMML
 * MapValues</a>.
 *
 * Through the use of a table (implemented with TreeTable) it maps discrete
 * values to other discrete values.
 *
 * Document text (§3.4, design commit P2.2):
 *   - a key cell is a value of its FieldColumnPair's field, read by the K1
 *     rule in that field's type;
 *   - output cells, mapMissingTo and defaultValue are of the MapValues
 *     dataType, else of the nearest enclosing declared type (D21: the type
 *     that applies to the element's position, cpmml::bind::untyped_type);
 *     they were read in the enclosing DerivedField's type even when the
 *     element declares its own (B11). They are document constants, so where
 *     the MapValues gives the field's value the enclosing declaration's cast
 *     (§2.6) is applied to them at load; as an argument of an Apply they keep
 *     the MapValues type (cpmml::bind::element_constant, design commit
 *     P2.8b1: lessThan over a MapValues dataType="integer" in a boolean
 *     OutputField cast its cells to boolean and failed the load);
 *   - Transformations.html: "it is an error if the table entries used for
 *     matching are not unique" (B42: two rows whose keys are equal once typed
 *     were accepted, one of them silently winning): E-KEY-DUPLICATE;
 *   - a NaN key "can match nothing" (§2.7, D26): E-KEY-NAN. Both are load
 *     errors. JPMML 1.7.7 loads a NaN key (the row never matches); it
 *     refuses the duplicates, a 0 and -0 pair included ("Element InlineTable
 *     is not valid").
 */
class MapValues : public Expression {
 public:
  XmlNode raw_node;
  bool exist_missingreplacement = false;
  Value mapmissing_to;
  bool exist_defaultvalue = false;
  Value defaultValue;
  std::string out;
  std::unordered_map<std::string, size_t> index;
  std::unordered_map<std::string, DataType> datatype;
  std::vector<std::string> columns;
  // Keyed by each cell's ContainerKey (core/compare.h): a number itself, a
  // string its pool id (the keys are read in the column field's type).
  TreeTable<double, Value, std::hash<double>> tree_table;
  std::unordered_map<std::string, std::string> fieldcolumn_pairs;
  std::vector<size_t> raw_columns;

  MapValues() = default;

  MapValues(const XmlNode& node, const size_t& output_index, const DataType& output_type,
            const std::shared_ptr<Indexer>& indexer)
      : MapValues(node, output_index, output_type, indexer,
                  cpmml::bind::declared_type_of(node).value_or(cpmml::bind::untyped_type(node, output_type))) {}

  MapValues(const XmlNode& node, const size_t& output_index, const DataType& output_type,
            const std::shared_ptr<Indexer>& indexer, const cpmml::bind::TypeId type)
      : Expression(output_index, output_type, indexer),
        raw_node(node),
        exist_missingreplacement(node.exists_attribute("mapMissingTo")),
        mapmissing_to(exist_missingreplacement
                          ? cpmml::bind::element_constant(node, node, "mapMissingTo",
                                                          node.required_attribute("mapMissingTo"), type, output_type,
                                                          cpmml::bind::slot_reads_values(node, type, output_type))
                          : Value()),
        exist_defaultvalue(node.exists_attribute("defaultValue")),
        defaultValue(exist_defaultvalue ? cpmml::bind::element_constant(
                                              node, node, "defaultValue", node.required_attribute("defaultValue"), type,
                                              output_type, cpmml::bind::slot_reads_values(node, type, output_type))
                                        : Value()),
        out(node.required_attribute("outputColumn")) {
    std::string tmp_column;
    std::string tmp_input;
    // scope.resolve (P2.1): a FieldColumnPair may name a field declared later
    // in its container (a forward reference, accepted with W-FORWARD-REF, Q4),
    // whose type the keys need now (B12).
    std::unordered_map<std::string, DataType> column_types;
    for (const auto& n : node.get_childs("FieldColumnPair")) {
      tmp_input = n.required_attribute("field");
      inputs.insert(tmp_input);
      tmp_column = n.required_attribute("column");
      columns.push_back(tmp_column);
      fieldcolumn_pairs[tmp_column] = tmp_input;
      const auto resolved = cpmml::bind::scope_resolve(*indexer, n, tmp_input);
      column_types[tmp_column] = resolved.datatype;
      raw_columns.push_back(resolved.index);
    }

    // The typed keys seen so far, for E-KEY-DUPLICATE: a key's engine value
    // (a number, or a string's code), a float column's narrowed to float, as
    // its typed value is (two texts of one float are one key). P6.62: the
    // rule and its message are bind::OneRowPerKey, the binder's report's too
    // (Binder::bind_mapvalues).
    cpmml::bind::OneRowPerKey<std::map<std::vector<double>, cpmml::bind::FirstRow>> seen(columns);
    const bool reads_slot = cpmml::bind::slot_reads_values(node, type, output_type);
    // Design item P6.6b: a key cell of a categorical string input's column is
    // read without trailing blanks, as the input is (bind/load_scope.h
    // category_text). A document that writes both "a" and "a " breaks the
    // rule twice ("must not have trailing blanks", "it is an error if the
    // table entries used for matching are not unique"), and it loads today:
    // so a row whose key, read without the blanks, equals another row's key
    // (as written, or as an earlier row read it) keeps its key as written,
    // which no input can equal (the input has no trailing blank), and the
    // document keeps loading. The binder warns of every such cell
    // (W-CATEGORY-TRAILING-BLANKS). One text, one reading (design item
    // P6.63, decision (28a), B141, as lexical::without_trailing_blanks_distinct):
    // a row whose key an earlier row writes identically (once typed) is read
    // as that row was, so two rows <in>a </in> are one key twice,
    // E-KEY-DUPLICATE (OneRowPerKey, the report's rule and message); before
    // P6.63 the second kept "a " as written, a row no input reaches.
    // trims[c]: column c is a categorical string input's with a key cell
    // that ends in a blank (the scope is asked only then).
    std::vector<bool> trims(columns.size(), false);
    for (const auto& n : raw_node.get_child("InlineTable").get_childs("row"))
      for (std::size_t c = 0; c < columns.size(); c++)
        if (!trims[c] && column_types.at(columns[c]) == DataType::DataTypeValue::STRING &&
            lexical::has_trailing_blank(n.get_child(columns[c]).value()))
          trims[c] = true;
    bool any_trim = false;  // a key cell to read without its trailing blanks
    for (std::size_t c = 0; c < columns.size(); c++) {
      if (trims[c]) trims[c] = cpmml::bind::categorical_input(node, fieldcolumn_pairs.at(columns[c]));
      any_trim = any_trim || trims[c];
    }
    const auto key_of = [&](const XmlNode& row, bool trim, std::vector<double>* keys) {
      std::vector<double> typed;
      for (std::size_t c = 0; c < columns.size(); c++) {
        const std::string& column = columns[c];
        const DataType& type = column_types.at(column);
        std::string text = row.get_child(column).value();
        if (trim && trims[c]) text.resize(lexical::without_trailing_blanks(text).size());
        const double key = cpmml::ContainerKey::of_constant(Value::document(text, type));
        if (keys) keys->push_back(key);
        typed.push_back(type == DataType::DataTypeValue::FLOAT ? static_cast<double>(static_cast<float>(key)) : key);
      }
      return typed;
    };
    std::set<std::vector<double>> written;  // every row's key as written (P6.6b)
    // P6.63: the reading (typed key, tree_table keys) of the first row that
    // wrote each key, by its key as written.
    std::map<std::vector<double>, std::pair<std::vector<double>, std::vector<double>>> read_as;
    if (any_trim)
      for (const auto& n : raw_node.get_child("InlineTable").get_childs("row"))
        written.insert(key_of(n, false, nullptr));
    std::size_t position = 0;  // the row's, among the InlineTable's rows, from 1
    for (const auto& n : raw_node.get_child("InlineTable").get_childs("row")) {
      ++position;
      // P6.63 (decision (28b)): the rule and its message are
      // bind::is_nan_key_text and bind::mapvalues_nan_key_message, the
      // binder's report's too (Binder::bind_mapvalues).
      for (const auto& column : columns)
        if (cpmml::bind::is_nan_key(n.get_child(column).value(), column_types.at(column)))
          throw cpmml::ParsingException(std::string(cpmml::bind::code::kKeyNaN) + ": " +
                                        cpmml::bind::mapvalues_nan_key_message(position, n.xml(), column));
      // Keys must carry the same datatype as the field they are compared
      // against at lookup time: with an inferred type, a numeric-looking
      // category like "1" becomes the number 1 while the sample carries the
      // string-indexed value, and no lookup would ever match.
      std::vector<double> keys;
      std::vector<double> typed = key_of(n, any_trim, &keys);
      if (any_trim) {
        std::vector<double> as_written = key_of(n, false, nullptr);
        if (const auto first = read_as.find(as_written); first != read_as.end()) {
          typed = first->second.first;
          keys = first->second.second;
        } else {
          if (typed != as_written && (written.count(typed) > 0 || seen.contains(typed))) {
            keys.clear();
            typed = key_of(n, false, &keys);
          }
          read_as.emplace(std::move(as_written), std::make_pair(typed, keys));
        }
      }
      if (const auto twice = seen.add(std::move(typed), n.xml(), position))
        throw cpmml::ParsingException(std::string(cpmml::bind::code::kKeyDuplicate) + ": " + *twice);
      tree_table.add(keys, cpmml::bind::element_constant(node, node, "output cell <" + out + ">",
                                                         n.get_child(out).value(), type, output_type, reads_slot));
    }
  }

  inline Value eval(const Sample& sample) const override {
    std::vector<double> keys;
    bool missing_input = false;

    for (const auto& column : raw_columns) {
      const Value& tmp = sample[column].value;
      if (tmp.is_missing()) missing_input = true;

      keys.push_back(cpmml::ContainerKey::of(tmp));
    }

    if (missing_input) {
      if (exist_missingreplacement) {
        return mapmissing_to;
      } else {
        return Value();
      }
    }

    try {
      return tree_table.get(keys);
    } catch (const std::out_of_range& e) {
      // Unmatched (non-missing) key: defaultValue or missing. mapMissingTo is
      // reserved for missing inputs and must not apply here.
      if (exist_defaultvalue) return defaultValue;
      return Value();
    }
  }
};

#endif
