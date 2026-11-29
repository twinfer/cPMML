/*******************************************************************************
 * Copyright 2026 Khalid Daoud. All rights reserved.
 * Author: Khalid Daoud
 *******************************************************************************/

#ifndef CPMML_BIND_BINDER_H
#define CPMML_BIND_BINDER_H

/**
 * Design note -- the binder in report mode (docs/design/typed-core.md §3,
 * design commit P1.2).
 *
 * One Binder per document. It parses the text with pugixml, as the engine
 * does, and produces without touching the engine:
 *
 *   - the scope tree (scope.h, §3.2): the document scope, one scope per model
 *     element, segments and the inner model of an AnomalyDetectionModel as
 *     child scopes, modelChain outputs in the MiningModel's scope;
 *   - a static type for every DataField, MiningField, DerivedField,
 *     OutputField and expression (§3.4), and a FrameLayout with a slot per
 *     declaration (aliases for pass-through MiningFields);
 *   - Diagnostics (§3.6): code, message naming the element, the enclosing
 *     model, line.
 *
 * Nothing here throws for a defect of the document: every defect is a
 * diagnostic, and binding goes on so that one run lists them all. An element
 * the binder does not type yet is an "unsupported" diagnostic, never a silent
 * skip: in a model body every element is either bound (a handler below), or
 * listed in kInertElements (by pmml-4-4.xsd it has no FIELD-NAME attribute,
 * no EXPRESSION or PREDICATE content, and no attribute holding a value of a
 * field, so there is nothing to bind), or reported as U-ELEMENT (one
 * diagnostic per model and element name, with the count).
 *
 * Rules, each quoted where it is applied:
 *
 *   names       FieldScope.html (resolution order §3.2, uniqueness, the
 *               MiningSchema gatekeeper, TD instantiation, modelChain)
 *   order       FieldScope.html "Forward referencing of fields is not
 *               allowed, with one exception" (§3.5; Q4: W-FORWARD-REF), cycles
 *   types       §3.4 per element, §2.5 promotion, §2.6 casts, §2.7 comparison
 *               (E-TYPE-ORDER-MIXED, Q6, Q7), the K1 document-text rule
 *   functions   fn/table.h (§4.2)
 *
 * Since P2.1 the engine binds every document at load through
 * bind/load_scope.h (Binder::Mode::Load).
 */

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <pugixml.hpp>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "bind/diagnostics.h"
#include "bind/evaluation_order.h"
#include "fn/table.h"
#include "bind/scope.h"
#include "bind/typing.h"
#include "core/load_section.h"
#include "core/types/cast.h"
#include "core/types/compare.h"
#include "core/types/keys.h"
#include "core/types/parse.h"
#include "core/types/string_pool.h"
#include "core/types/value.h"
#include "utils/java_format.h"
#include "utils/lexical.h"
#include "utils/xml_namespace.h"
#include "utils/xml_text.h"

namespace cpmml::bind {

namespace detail {

inline bool one_of(std::string_view s, std::initializer_list<std::string_view> list) {
  return std::find(list.begin(), list.end(), s) != list.end();
}

inline constexpr std::string_view kModelElements[] = {"AnomalyDetectionModel",
                                                      "AssociationModel",
                                                      "BayesianNetworkModel",
                                                      "BaselineModel",
                                                      "ClusteringModel",
                                                      "GaussianProcessModel",
                                                      "GeneralRegressionModel",
                                                      "MiningModel",
                                                      "NaiveBayesModel",
                                                      "NearestNeighborModel",
                                                      "NeuralNetwork",
                                                      "RegressionModel",
                                                      "RuleSetModel",
                                                      "SequenceModel",
                                                      "Scorecard",
                                                      "SupportVectorMachineModel",
                                                      "TextModel",
                                                      "TimeSeriesModel",
                                                      "TreeModel"};

inline bool is_model_element(std::string_view s) {
  // Every MODEL-ELEMENT name ends with "Model" but NeuralNetwork and
  // Scorecard: a cheap test first (the binder asks it of many elements).
  if (!s.ends_with("Model") && s != "NeuralNetwork" && s != "Scorecard") return false;
  return std::find(std::begin(kModelElements), std::end(kModelElements), s) != std::end(kModelElements);
}

inline bool is_predicate(std::string_view s) {
  return one_of(s, {"SimplePredicate", "CompoundPredicate", "SimpleSetPredicate", "True", "False"});
}

inline bool is_expression(std::string_view s) {
  return one_of(s, {"Constant", "FieldRef", "NormContinuous", "NormDiscrete", "Discretize", "MapValues", "TextIndex",
                    "Apply", "Aggregate", "Lag"});
}

// FIELD-NAME attributes that are references (pmml-4-4.xsd; declarations such
// as DerivedField@name are not listed). Applied to the elements of a model
// body that have no handler of their own, so every name is resolved.
struct FieldNameAttributes {
  std::string_view element;
  std::initializer_list<std::string_view> attributes;
};
inline const FieldNameAttributes kFieldNameAttributes[] = {
    {"VariableWeight", {"field"}},
    {"RegressionModel", {"targetFieldName"}},
    {"PredictiveModelQuality", {"targetField"}},
    {"UnivariateStats", {"field"}},
    {"Anova", {"target"}},
    {"PartitionFieldStats", {"field"}},
    {"VerificationField", {"field"}},
    {"GeneralRegressionModel",
     {"targetVariableName", "trialsVariable", "offsetVariable", "endTimeVariable", "startTimeVariable",
      "subjectIDVariable", "statusVariable", "baselineStrataVariable"}},
    {"TimeSeries", {"field"}},
    {"DynamicRegressor", {"field", "targetField"}},
    {"BlockIndicator", {"field"}},
};

// Elements of a model body with nothing to type (see the note above). Each
// was checked against pmml-4-4.xsd: no EXPRESSION or PREDICATE in its
// content, no attribute holding a value of a field, and no FIELD-NAME
// attribute other than those of kFieldNameAttributes, which are resolved.
inline constexpr std::string_view kInertElements[] = {
    // tree, rules, scorecard
    "Characteristics", "Characteristic", "RuleSelectionMethod",
    // regression, general regression
    "ParameterList", "Parameter", "FactorList", "CovariateList", "PPMatrix", "ParamMatrix",
    // neural network
    "NeuralInputs", "NeuralLayer", "Neuron", "Con", "NeuralOutputs",
    // support vector machine
    "VectorDictionary", "VectorInstance", "SupportVectors", "SupportVector", "Coefficients", "Coefficient",
    "LinearKernelType", "PolynomialKernelType", "RadialBasisKernelType", "SigmoidKernelType",
    // arrays and matrices (numbers)
    "Array", "REAL-SparseArray", "INT-SparseArray", "Indices", "REAL-Entries", "INT-Entries", "Matrix", "MatCell",
    // clustering, nearest neighbours
    "ComparisonMeasure", "euclidean", "squaredEuclidean", "chebychev", "cityBlock", "minkowski", "simpleMatching",
    "jaccard", "tanimoto", "binarySimilarity", "Cluster", "MissingValueWeights", "Comparisons", "KNNInputs",
    "InstanceFields",
    // naive Bayes
    "BayesInputs", "GaussianDistribution", "PoissonDistribution", "UniformDistribution", "AnyDistribution",
    // baseline
    "Baseline", "Alternate", "CountTable", "NormalizedCountTable",
    // gaussian process
    "RadialBasisKernel", "ARDSquaredExponentialKernel", "AbsoluteExponentialKernel", "GeneralizedExponentialKernel",
    "Lambda",
    // association
    "Itemset", "ItemRef", "AssociationRule",
    // anomaly detection
    "MeanClusterDistances",
    // text
    "TextDictionary", "TextCorpus", "TextDocument", "DocumentTermMatrix", "TextModelNormalization",
    "TextModelSimiliarity", "TextIndexNormalization",
    // time series (numbers, indices and times)
    "TimeValue", "Timestamp", "ExponentialSmoothing", "Level", "Trend_ExpoSmooth", "Seasonality_ExpoSmooth", "ARIMA",
    "NonseasonalComponent", "SeasonalComponent", "AR", "MA", "MACoefficients", "Residuals", "GARCH", "GARCHPart",
    "ARMAPart", "ResidualSquareCoefficients", "VarianceCoefficients", "PastVariances", "StateSpaceModel", "StateVector",
    "TransitionMatrix", "MeasurementMatrix", "PsiVector", "KalmanState", "FinalOmega", "FinalStateVector", "HVector",
    "MaximumLikelihoodStat", "Numerator", "Denominator", "RegressorValues", "TimeSeries", "DynamicRegressor",
    // producer content
    "Extension"};

inline bool is_inert(std::string_view s) {
  return std::find(std::begin(kInertElements), std::end(kInertElements), s) != std::end(kInertElements);
}

inline std::string quoted(std::string_view s) { return "\"" + std::string(s) + "\""; }
// `s` quoted with its control characters and backslashes escaped (\t, \n,
// \r, \\, else \xHH), for a message quoting a text whose blanks are its
// subject (W-CATEGORY-TRAILING-BLANKS): a diagnostic is one line of the
// TAB-separated report (test/data/bind_baseline.txt), which a raw TAB or LF
// would break.
inline std::string quoted_escaped(std::string_view s) {
  static constexpr char kHex[] = "0123456789ABCDEF";
  std::string out = "\"";
  for (const char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    if (c == '\t') out += "\\t";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\\') out += "\\\\";
    else if (c < 0x20 || c == 0x7F) out += std::string("\\x") + kHex[c >> 4] + kHex[c & 0xF];
    else out += ch;
  }
  return out + "\"";
}

}  // namespace detail

// Arity of a built-in (§4.2), the function table's min_args/max_args: the
// BuiltinFunctions.html pseudo-declarations' ParameterFields ("+ ... <ParameterField
// name="a"/> <ParameterField name="b"/>", "The functions -, *, and / are
// defined in the same way and have two parameters"), "a variable number of
// <FieldRef/>" for the aggregates, "two or more parameters" (concat), "THEN
// part is required ... ELSE part is optional" (if). Shared by the binder's
// E-ARITY and the engine's load (design commit P2.8b2, fn/apply_node.h
// through load_scope.h arity_message).
inline bool arity_fits(const fn::Signature& sig, std::size_t n) {
  return n >= sig.min_args && (sig.max_args == fn::kVariadic || n <= sig.max_args);
}

// "has 1 argument; + takes 2 (BuiltinFunctions.html)".
inline std::string arity_mismatch(const fn::Signature& sig, std::size_t n) {
  const std::string expected =
      sig.max_args == fn::kVariadic
          ? std::to_string(sig.min_args) + " or more"
          : (sig.min_args == sig.max_args ? std::to_string(sig.min_args)
                                          : std::to_string(sig.min_args) + " to " + std::to_string(sig.max_args));
  return "has " + std::to_string(n) + " argument" + (n == 1 ? "" : "s") + "; " + std::string(sig.name) + " takes " +
         expected + " (BuiltinFunctions.html)";
}

// The declared order of the field `b` names (design items P6.3, P6.9, P6.12,
// §2.7): the texts of its declaration's valid Value elements, in document
// order, when its binding is an ordinal field that has them, of any type
// (P6.12: an integer field's Values 3, 1, 2 order 3 < 1 < 2), else nullopt
// (no Values: "the ascending order of the representation type").
// The optype is the binding's in the model's scope (MiningSchema.html,
// optype: "The attribute value overrides the corresponding value in the
// DataField"); the Values are its declaration's, a MiningField's those of the
// field it reads. DataDictionary.html: "For ordinal fields, if a sequence of
// Value elements is given, the sequence defines the ascending order". Shared
// by the binder's report (E-ORDINAL-VALUE-UNKNOWN) and the engine's load
// (load_scope.h ordinal_declaration).
inline std::optional<std::vector<std::string>> declared_order(const Binding* b) {
  if (!b || !b->type.type || b->type.optype != OpType::Ordinal) return std::nullopt;
  const Binding* root = b;
  while (root->source) root = root->source;
  if (!root->declaration) return std::nullopt;
  std::vector<std::string> values;
  for (pugi::xml_node v : root->declaration.children("Value")) {
    const pugi::xml_attribute property = v.attribute("property");
    if (property && std::string_view(property.value()) != "valid") continue;
    values.emplace_back(v.attribute("value").value());
  }
  if (values.empty()) return std::nullopt;
  return values;
}

// The declared order of the field `b` names read in its type (P6.12): the
// texts of its valid Values and, for a field that is not a string, their
// values by the K1 rule (§3.4: the field's type, else, for a number, an
// xs:double literal), as the field's Values are read. A string field's
// members are its texts (the engine pools them itself). A Value that is no
// value of the field's type (`<Value value="abc"/>` on an integer DerivedField
// or OutputField; a DataField's is its own load error, E-VALUE-MALFORMED) is
// no value of the field, so it takes no place in the order and is left out
// of both lists; bind_values warns, W-VALUE-NOT-OF-TYPE. DataDictionary.html:
// "the sequence defines the ascending order on the respective field": the
// remaining Values keep their sequence. nullopt when no Value remains (the
// natural order, as for a field without Values: "If no Value elements are
// given, the order is always assumed to be the ascending order of the
// representation type"). Shared by the binder's report and the engine's load
// (load_scope.h ordinal_declaration), so both pick the same FieldRef.
struct DeclaredOrder {
  std::vector<std::string> values;    // the texts, in document order
  std::vector<types::Value> members;  // their values, parallel; empty for a string field
};

inline std::optional<DeclaredOrder> read_declared_order(const Binding* b, types::ParseContext& ctx) {
  auto values = declared_order(b);
  if (!values) return std::nullopt;
  DeclaredOrder d;
  const TypeId type = *b->type.type;
  if (type == TypeId::String) {
    d.values = std::move(*values);
    return d;
  }
  d.values.reserve(values->size());
  d.members.reserve(values->size());
  for (std::string& v : *values) {
    const DocumentValue read = read_document_text(type, v, ctx);
    if (read.rule == TextRule::Malformed) continue;
    d.values.push_back(std::move(v));
    d.members.push_back(read.value);
  }
  if (d.values.empty()) return std::nullopt;
  return d;
}

// Whether the document value `v` is one of `members` (types::same_member: a
// string by text, a number by value; D47, P6.9, P6.12).
inline bool in_order(const types::Value& v, const std::vector<types::Value>& members) {
  for (const types::Value& m : members)
    if (types::same_member(v, m)) return true;
  return false;
}

// Whether the field `b` names is an input whose text P6.6 reads without its
// trailing blanks (core/miningfield.h input_text): its binding is a string
// field of optype categorical in the model's scope (the MiningField's optype,
// else the DataField's: MiningSchema.html, optype: "The attribute value
// overrides the corresponding value in the DataField"), and the binding it
// reads, through MiningFields, is a DataField. A document value compared with
// such an input (a Value of the field, a SimplePredicate value, a
// CategoricalPredictor value, ...) is a categorical value, which "must not
// have trailing blanks" (DataDictionary.html): design item P6.6b reads it
// without them, as the input is read, and the binder warns
// (W-CATEGORY-TRAILING-BLANKS). A DerivedField's or OutputField's value is
// no input: nothing trims it, so nothing is trimmed against it.
//
// In a segment (any model nested in another) the input reaches the model
// through the MiningFields of every enclosing model, each of which reads it
// by its own optype (MiningSchema.html, optype: "The attribute value
// overrides the corresponding value in the DataField"): once one of them
// reads it as a categorical string its trailing blanks are gone, and a
// segment whose own MiningField makes it a categorical string reads it
// without them too (InternalModel::scope_under, core/internal_model.h). So
// the field is such an input when any MiningField on `b`'s chain, from the
// model's down to the top-level model's, gives it the optype categorical;
// the DataField's own optype counts only where no MiningField of a
// top-level model is on the chain (the TransformationDictionary's scope, or
// a Load-mode pass-through, which is its source's binding and so has the
// DataField's type).
inline bool is_top_level_mining_field(const Binding* b) {
  // MiningField -> MiningSchema -> model element -> PMML (the document element)
  const pugi::xml_node model = b->declaration.parent().parent();
  return model && model.parent() && model.parent().parent().type() == pugi::node_document;
}
inline bool is_categorical_string_input(const Binding* b) {
  if (!b || b->type.type != TypeId::String) return false;
  bool categorical = false;
  const Binding* last = nullptr;  // the last MiningField binding walked
  for (const Binding* n = b; n; n = n->source) {
    if (!n->source) {  // the binding the chain reads: a DataField for an input
      if (n->origin != Origin::DataField) return false;
      if (!last || !is_top_level_mining_field(last)) categorical = categorical || n->type.optype == OpType::Categorical;
      return categorical;
    }
    categorical = categorical || n->type.optype == OpType::Categorical;
    last = n;
  }
  return false;
}

// Whether the field `b` names is a categorical string whose compared
// document values P6.6b reads without their trailing blanks: an input that
// is_categorical_string_input accepts, or (decided 2026-11-21, (h)) a
// DerivedField declared with optype categorical and dataType string, through
// any MiningFields that read it (a segment's of a parent model's
// LocalTransformations field). A DerivedField's value is computed, not read
// from an input, so it keeps its text (only the document texts it can be
// as written, a Discretize binValue, a MapValues output cell, a Constant,
// through `if` branches, are read without their blanks:
// categorical_value_owner, derived_category_text); its declaration's optype
// decides, a MiningField that reads it with another optype does not (the
// texts its value is made of are read by that declaration).
inline bool is_categorical_string_value(const Binding* b) {
  if (is_categorical_string_input(b)) return true;
  if (!b) return false;
  const Binding* root = b;
  while (root->source) root = root->source;
  // Design item P6.28 (decided 2026-11-22, (10n)): a predictedValue
  // OutputField of a categorical string target is one of the target's
  // classes, which are read without their trailing blanks
  // (target_class_text), so a document value compared with it is too.
  if (root->origin == Origin::OutputField) return is_categorical_string_input(root->predicts);
  return root->origin == Origin::DerivedField && root->type.type == TypeId::String &&
         root->type.optype == OpType::Categorical;
}

// Design item P6.28 (decided 2026-11-22, (10n); D69, B84). `text`, a document
// text that names a class of the target `target` (a model's target
// MiningField binding: RegressionTable@targetCategory, Node@score,
// ScoreDistribution@value, TargetValueCount@value, TargetValue@value, an
// OutputField's value, ...), as the model reads it. DataDictionary.html,
// Values and Intervals: "Trailing blanks in categorical input values are not
// significant, and categorical values in PMML must not have trailing blanks.
// Leading blanks are significant." The target's actual value is read without
// its trailing blanks (P6.6, P6.18) and so are its Values in the target
// MiningField (P6.6b), so a class text of a target that
// is_categorical_string_input accepts is read without them too: the classes
// the model predicts, the probabilities it keys and the values its
// OutputFields name are one set of texts. The distinct guard of the inputs
// (P6.6b rule (4), lexical::without_trailing_blanks_distinct) is kept over
// the target DataField's Values: a text that is one of them is read as that
// table reads it, so a document that writes both the Values "a" and "a "
// keeps two classes ("a " no actual value can equal); any other text loses
// its blanks. The binder warns (W-CATEGORY-TRAILING-BLANKS,
// Binder::target_blanks).
inline std::string target_class_text(const Binding* target, std::string text) {
  if (!lexical::has_trailing_blank(text) || !is_categorical_string_input(target)) return text;
  const Binding* root = target;
  while (root->source) root = root->source;
  std::vector<std::string> values;
  std::size_t at = 0;
  bool listed = false;
  for (pugi::xml_node v : root->declaration.children("Value")) {
    if (!listed && text == v.attribute("value").value()) {
      at = values.size();
      listed = true;
    }
    values.emplace_back(v.attribute("value").value());
  }
  if (listed) return lexical::without_trailing_blanks_distinct(std::move(values))[at];
  text.resize(lexical::without_trailing_blanks(text).size());
  return text;
}

// Whether the DerivedField element `derived` is declared a categorical
// string (decided 2026-11-21, (h); is_categorical_string_value).
inline bool is_categorical_string_derived(pugi::xml_node derived) {
  return std::strcmp(derived.name(), "DerivedField") == 0 &&
         std::string_view(derived.attribute("optype").value()) == "categorical" &&
         std::string_view(derived.attribute("dataType").value()) == "string";
}

// The DerivedField declared a categorical string (is_categorical_string_derived)
// whose value the expression element `element` can be as it is written, or an
// empty node (decided 2026-11-21, (h); design item P6.6b, third attempt). That
// is `element` itself the DerivedField's expression, or the THEN or ELSE
// argument of an `if` Apply that is (recursively): Functions.html, if: "if the
// condition evaluates to true the second argument is returned, otherwise the
// third", so a string Constant, a Discretize's or a MapValues' texts, a
// FieldRef's or that Apply's mapMissingTo or defaultValue there are values
// of the field, which "must not have trailing blanks" (DataDictionary.html),
// and are read without them, as the values compared with the field are. The
// condition (the first argument) and the arguments of any other function
// are not values of the field: a function computes its value from them
// (concat(c, " ") keeps its blank), so they keep their text.
inline pugi::xml_node categorical_value_owner(pugi::xml_node element) {
  for (pugi::xml_node n = element; n && n.type() == pugi::node_element;) {
    const pugi::xml_node p = n.parent();
    if (std::strcmp(p.name(), "DerivedField") == 0) return is_categorical_string_derived(p) ? p : pugi::xml_node();
    if (std::strcmp(p.name(), "Apply") != 0 || std::string_view(p.attribute("function").value()) != "if") return {};
    std::size_t position = 0;  // of `n` among the if's arguments (Extension is none)
    for (pugi::xml_node a = p.first_child(); a && a != n; a = a.next_sibling())
      if (a.type() == pugi::node_element && std::strcmp(a.name(), "Extension") != 0) ++position;
    if (position == 0) return {};
    n = p;
  }
  return {};
}

// The TransformationDictionary DerivedField that `from` is in, or an empty
// node (design item P6.6b). Its body is bound once, in the document scope,
// where a field reference reads the DataField; but each model evaluates it
// over its own MiningFields (FieldScope.html: "When they are instantiated
// inside a model element, DerivedFields from the TransformationDictionary
// can only reference: MiningFields from the MiningSchema of that model
// element"), so a category value in it is read by the optype of that
// model's MiningField (Binder::view_of).
inline pugi::xml_node td_derived_field(pugi::xml_node from) {
  for (pugi::xml_node n = from; n && n.type() == pugi::node_element; n = n.parent())
    if (std::strcmp(n.name(), "DerivedField") == 0 && std::strcmp(n.parent().name(), "TransformationDictionary") == 0)
      return n;
  return {};
}

// D47 (design item P6.9, decided 2026-11-20 after P6.4): an ordering of an
// ordinal string field with Values against a document string (a Constant, a
// SimplePredicate's value) that is none of them is a load error. The order
// is the Value sequence (DataDictionary.html: "For ordinal fields, if a
// sequence of Value elements is given, the sequence defines the ascending
// order"); a value not in it has no place in that order, so the comparison
// has no answer for any record. The words after "<code>: <where>: ", shared
// by the binder and the engine: '"zzz" is not a Value of ordinal field "o"
// (Values "low", "mid", "high"; ...)'. At most 10 Values are listed.
inline std::string ordinal_value_unknown(std::string_view value, std::string_view field,
                                         const std::vector<std::string>& values) {
  std::string listed;
  const std::size_t shown = std::min<std::size_t>(values.size(), 10);
  for (std::size_t i = 0; i < shown; i++) {
    if (i) listed += ", ";
    listed += detail::quoted(values[i]);
  }
  if (shown < values.size()) listed += ", ... (" + std::to_string(values.size()) + " in all)";
  return detail::quoted(value) + " is not a Value of ordinal field " + detail::quoted(field) + " (Values " + listed +
         "; DataDictionary.html: \"For ordinal fields, if a sequence of Value elements is given, the sequence "
         "defines the ascending order\": a value outside it has no place in the order, D47)";
}

// Design item P6.22 (decided 2026-11-21, (9k)): an ordering (lessThan,
// lessOrEqual, greaterThan, greaterOrEqual, as a built-in or a SimplePredicate
// operator) with an operand that is a field the model reads as categorical is
// a load error, E-CATEGORICAL-ORDERING. DataDictionary.html: "The fields are
// separated into different types depending on which operations are defined
// on the values; this is defined by the attribute optype. Categorical field
// values can only be tested for equality, while ordinal field values in
// addition have an order defined." The field is the binding the reference
// resolves to where it is (the D47 operands, `ordinal_values`): a DataField's
// optype, overridden by the model's MiningField (MiningSchema.html, optype:
// "The attribute value overrides the corresponding value in the DataField"),
// a segment's MiningField without optype having its parent's, a DerivedField's
// or an OutputField's declared optype (an OutputField without optype is not
// known to be categorical). Q6 had made it the warning W-ORDER-CATEGORICAL.
// The words after "<code>: <where>: ", shared by the binder and the engine
// (load_scope.h categorical_ordering_message).
inline std::string categorical_ordering(std::string_view field) {
  return "categorical field " + detail::quoted(field) +
         " cannot be ordered (DataDictionary.html: \"Categorical field values can only be tested for equality, "
         "while ordinal field values in addition have an order defined\"; P6.22)";
}

// Whether the binding `b` is a field of optype categorical (P6.22).
inline bool is_categorical_field(const Binding* b) {
  return b && b->type.optype && *b->type.optype == OpType::Categorical;
}

// Design item P6.42 (B111, D90): the model's target and the Target of its
// prediction, ONE definition read by the engine (MiningSchema::target_name
// and target, InternalModel::get_target) and by the binder (Scope::target,
// bind_targets), decided at load from the document. The engine's
// get_target checks that the binder's answer is its own
// (Binder::applied_target_of).
//
// The model's target MiningField: the first MiningField of the model's
// MiningSchema with usageType "target" (or "predicted", its name before PMML
// 4.1) in document order, whatever field it names: a DataField, or in a
// Segment a DerivedField of the enclosing model or an OutputField of an
// earlier segment (MiningSchema.html: usageType "target: field that was used
// a training target for supervised models", "predicted: field whose value is
// predicted by the model"; FieldScope.html: "The MiningSchema of a particular
// model can refer to any fields available in the enclosing scope of its
// parent model"). An empty node: none.
inline pugi::xml_node target_mining_field(pugi::xml_node mining_schema) {
  for (pugi::xml_node mf : mining_schema.children("MiningField")) {
    const std::string_view usage = mf.attribute("usageType").value();
    if (usage == "target" || usage == "predicted") return mf;
  }
  return {};
}

// Design item P6.59 (decision (24b), B136): the optype of the model element
// `model`'s target as the engine reads it, ONE definition read by the engine
// (RegressionModel's normalization: "none, ordinal" or "none, categorical")
// and by the binder (check_regression_normalization). The engine's target
// (InternalModel::target_field) is the model's own target MiningField
// (target_mining_field) built over the DataField it names (core/
// miningfield.h), so its optype is that MiningField's optype attribute,
// else the DataField's (MiningSchema.html, optype: "The attribute value
// overrides the corresponding value in the DataField"). In a Segment the
// MiningFields of the enclosing models do not apply (decision (24b); JPMML
// 1.7.7 alike: probes p6v/p6_59_segment_ordinal_and_second_target/probe,
// scp_logit, sop_logit). std::nullopt when the model has no target
// MiningField or it names no DataField (in a Segment, a DerivedField of the
// enclosing model or an OutputField of an earlier segment): the engine's
// target_field is then empty and has no optype.
inline std::optional<std::string_view> target_data_optype(pugi::xml_node model) {
  const pugi::xml_node mf = target_mining_field(model.child("MiningSchema"));
  if (!mf) return std::nullopt;
  pugi::xml_node pmml = model;  // the document element, PMML
  while (pmml.parent() && pmml.parent().type() == pugi::node_element) pmml = pmml.parent();
  const pugi::xml_node df =
      pmml.child("DataDictionary").find_child_by_attribute("DataField", "name", mf.attribute("name").value());
  if (!df) return std::nullopt;
  if (const pugi::xml_attribute optype = mf.attribute("optype")) return std::string_view(optype.value());
  return std::string_view(df.attribute("optype").value());
}

// Design item P6.46 (B118, B117): the target field a NeuralOutput decodes,
// ONE definition read by the engine (NeuralNetworkModel::parse_neural_outputs)
// and the binder (check_neural_targets). NeuralNetwork.html: "the computed
// activation of the output neurons is compared with the normalized values of
// the corresponding target fields", "each instance of Neuron which represent
// an output neuron, is additionally connected to a normalized field", "the
// scoring procedure must apply the inverse of the normalization": the field
// of the NeuralOutput's DerivedField, NormDiscrete@field, NormContinuous@field
// or FieldRef@field; empty for any other expression.
inline std::string_view neural_output_field(pugi::xml_node neural_output) {
  const pugi::xml_node derived = neural_output.child("DerivedField");
  for (const char* expression : {"NormDiscrete", "NormContinuous", "FieldRef"})
    if (const pugi::xml_node e = derived.child(expression)) return e.attribute("field").value();
  return {};
}

// neural_output_target's answer for a NeuralOutput that decodes no target
// (design item P6.66, B121).
inline constexpr std::size_t kNeuralOutputUnused = static_cast<std::size_t>(-1);

inline std::vector<pugi::xml_node> target_mining_fields(pugi::xml_node mining_schema);  // below

// Design item P6.67 (decision (32b)): the field a NeuralOutput reads, as
// neural_output_target identifies its target by. `named`: the field its
// DerivedField's NormDiscrete, NormContinuous or FieldRef names
// (neural_output_field). `reached`: the field the output normalizes; the
// named one, except that a name of a DerivedField (the model's
// LocalTransformations, an enclosing model's, the TransformationDictionary:
// the innermost of the name) that is no target is read as that DerivedField,
// as the engine reads a FieldRef output as the value of the field it names: a
// FieldRef DerivedField is an alias, followed again (a chain of any length);
// a NormContinuous DerivedField is a normalization of its field, followed
// unless the chain has met a NormDiscrete; a NormDiscrete DerivedField
// is followed only by a chain of aliases (no NormContinuous or NormDiscrete
// before it), and after it only aliases are; any other DerivedField (Apply,
// a Norm* the chain does not follow, ...) reaches itself, no target.
// Design item P6.68 (decision (33a), D118 amended): the field of the
// output's own NormContinuous or NormDiscrete is followed alike, so a
// FieldRef output and a Norm* output through one alias read alike (before
// P6.68 a Norm* of a DerivedField reached the DerivedField, no target:
// `p6zd/p6_67_neural_regression_unused_rbf_cons/probe3/nc_of_d`, d = FieldRef
// y, gave no prediction, 6.0 at cc4e198 and again since P6.68); (33b), B149:
// `norms` are the NormContinuous elements of the chain, the output's own
// first, whose inverses map the activation back to the target, in that order
// (NeuralNetwork.html: "Note that the scoring procedure must apply the
// inverse of the normalization in order to map the neuron activation to a
// value in the original domain": the normalization from the target to the
// neuron is the chain's, the innermost applied first, so its inverse applies
// the output's own first). JPMML 1.7.7 follows one FieldRef to a
// DerivedField and inverts its NormContinuous
// (`p6zd/p6_67_neural_regression_unused_rbf_cons/probe2/ch_alias_y`,
// `ch_nc_y`; `probe3/ch_nc_x1_first`: d = NormContinuous of x1 is left out),
// leaves a NormDiscrete of a DerivedField out
// (`p6ze/p6_68_neural_alias_norm_linear_cons/probe/nd_of_alias`) and refuses
// two hops (`probe3/ch_two_hops`), a NormContinuous of a DerivedField
// (`probe3/nc_of_d`) and an Apply (`probe3/ch_apply_y`); D118. `via` the last
// DerivedField the chain read, empty when none.
struct NeuralOutputReads {
  std::string_view named, reached, via;
  std::vector<pugi::xml_node> norms;
};

// The DerivedField `name` visible from the model element `model`: its
// LocalTransformations, an enclosing model's, then the TransformationDictionary.
inline pugi::xml_node neural_visible_derived_field(pugi::xml_node model, std::string_view name) {
  pugi::xml_node top = model;
  for (pugi::xml_node m = model; m && m.type() == pugi::node_element; m = m.parent()) {
    top = m;
    for (pugi::xml_node df : m.child("LocalTransformations").children("DerivedField"))
      if (name == df.attribute("name").value()) return df;
  }
  for (pugi::xml_node df : top.child("TransformationDictionary").children("DerivedField"))
    if (name == df.attribute("name").value()) return df;
  return {};
}

inline NeuralOutputReads neural_output_reads(pugi::xml_node model, pugi::xml_node neural_output,
                                             const std::vector<pugi::xml_node>& targets) {
  NeuralOutputReads r;
  r.named = r.reached = neural_output_field(neural_output);
  if (r.named.empty()) return r;
  const auto is_target = [&](std::string_view f) {
    for (pugi::xml_node mf : targets)
      if (f == mf.attribute("name").value()) return true;
    return false;
  };
  const pugi::xml_node own = neural_output.child("DerivedField");
  bool discrete = static_cast<bool>(own.child("NormDiscrete"));
  bool continuous = !discrete && own.child("NormContinuous");
  if (continuous) r.norms.push_back(own.child("NormContinuous"));
  // A bound on the hops: a cycle of DerivedFields (refused elsewhere) ends here.
  for (int hop = 0; hop < 1024 && !is_target(r.reached); hop++) {
    const pugi::xml_node df = neural_visible_derived_field(model, r.reached);
    if (!df) break;
    r.via = df.attribute("name").value();
    pugi::xml_node e = df.first_child();
    while (e && (e.type() != pugi::node_element || std::string_view(e.name()) == "Extension")) e = e.next_sibling();
    const std::string_view kind = e ? std::string_view(e.name()) : std::string_view();
    const bool follows = kind == "FieldRef" || (kind == "NormContinuous" && !discrete) ||
                         (kind == "NormDiscrete" && !discrete && !continuous);
    if (!follows) break;
    r.reached = e.attribute("field").value();
    if (kind == "NormContinuous") {
      r.norms.push_back(e);
      continuous = true;
    } else if (kind == "NormDiscrete") {
      discrete = true;
    }
  }
  return r;
}

// Design item P6.69 (decision (34b), B151): whether a NormContinuous of a
// NeuralOutput's field chain (NeuralOutputReads::norms) can be inverted, ONE
// rule read by the engine (NeuralNetworkModel::parse_neural_outputs, which
// throws "E-NEURAL-NORM-NOT-MONOTONE: <message>") and the binder's report
// (Binder::report_neural_outputs, the same code and message at the
// NormContinuous's line). `norm` holds its LinearNorm@norm values in document
// order. NeuralNetwork.html: "Note that the scoring procedure must apply the
// inverse of the normalization in order to map the neuron activation to a
// value in the original domain"; Transformations.html: "The sequence of
// LinearNorm elements defines a sequence of points for a stepwise linear
// interpolation function", "Within NormContinous the elements LinearNorm must
// be strictly sorted by ascending value of orig", "the normalized value is
// b1+ ( x-a1)/(a2-a1)*(b2-b1) for a1 <= x <= a2": the spec orders the points
// by orig only, so the norm values may ascend or descend. The map has an
// inverse when they are monotone (each never above, or each never below, the
// previous one; NeuralNetworkModel::invert takes the segment whose norm
// interval holds the activation, either way). When they rise and fall (or one
// is NaN, which has no order) two segments map onto one activation: the
// inverse is no function and the spec does not say which preimage is the
// prediction, so the network is refused at load. Before P6.69 the inverse
// assumed ascending norm values: three or more descending ones took the
// wrong segment, silently (B151). No corpus document has a NeuralNetwork
// NormContinuous whose norm values are not ascending (P6.69's scan).
// JPMML 1.7.7 inverts only within [norm_1, norm_n] read as ascending: it
// throws NotImplementedException for every activation of a descending one
// and scores a rising-and-falling one by its own segment walk (D119).
inline std::optional<std::string> neural_norm_not_monotone(pugi::xml_node neural_output,
                                                          pugi::xml_node norm_continuous,
                                                          const std::vector<double>& norm) {
  bool ascending = true, descending = true;
  for (std::size_t i = 0; i + 1 < norm.size(); i++) {
    if (!(norm[i] <= norm[i + 1])) ascending = false;
    if (!(norm[i] >= norm[i + 1])) descending = false;
  }
  if (ascending || descending) return std::nullopt;
  std::string values;
  for (pugi::xml_node ln : norm_continuous.children("LinearNorm"))
    values += (values.empty() ? "" : ", ") + std::string(ln.attribute("norm").value());
  return "NeuralNetwork: outputNeuron " + detail::quoted_escaped(neural_output.attribute("outputNeuron").value()) +
         " is denormalized by the inverse of the NormContinuous of field " +
         detail::quoted_escaped(norm_continuous.attribute("field").value()) + ", whose LinearNorm norm values (" +
         values +
         (std::any_of(norm.begin(), norm.end(), [](double v) { return std::isnan(v); })
              ? ") hold a NaN, which has no order: its inverse is no "
              : ") neither ascend nor descend: two of its segments map onto one activation, so its inverse is no ") +
         "function (NeuralNetwork.html: \"the scoring procedure must apply the inverse of the normalization in "
         "order to map the neuron activation to a value in the original domain\"; P6.69, B151)";
}

// The position, among the NeuralNetwork `model`'s target MiningFields
// (target_mining_fields, P6.48), of the target a NeuralOutput decodes: the
// target the field it reads names (neural_output_reads); 0, the model's
// target, for an output that names no field, and for every output of a
// network without a target MiningField (its fields name the target the
// document does not list), as every output was the target's before P6.46.
// Design items P6.66 (B121) and P6.67 (decision (32b), B148; D95 (a)
// amended): in a network with a target MiningField, an output whose field
// is no target of the model (an input x, a DerivedField, any other name),
// classification or regression, NormDiscrete, NormContinuous or FieldRef,
// decodes no target, kNeuralOutputUnused: NeuralNetwork.html, "each instance
// of Neuron which represent an output neuron, is additionally connected to a
// normalized field", "For scoring the normalization for the target field is
// used to denormalize the predicted value in the output neuron", "the
// computed activation of the output neurons is compared with the normalized
// values of the corresponding target fields": that output normalizes the
// other field, so it predicts no target (before P6.66 a classification one
// was a class of the model's target, merging silently with a class of the
// same text; before P6.67 a regression one, or a NormContinuous or FieldRef
// one of a classification network, was the model target's, the first output
// its prediction and a class named after the target). JPMML 1.7.7 alike
// (`p6zc/p6_66_neuralnetwork_layers/probe/c_input`, `c_unknown`,
// `c_derived`, `f_input`; `p6zd/p6_67_neural_regression_unused_rbf_cons/
// probe/r_first_input`, `r_first_input_fr`, `r2_input`, `r_derived_first`,
// `c_nc_input`, `c_fr_input_first`; it refuses a network where that leaves a
// target no output, D95 (b)).
inline std::size_t neural_output_target(pugi::xml_node model, pugi::xml_node neural_output) {
  const std::vector<pugi::xml_node> targets = target_mining_fields(model.child("MiningSchema"));
  const NeuralOutputReads reads = neural_output_reads(model, neural_output, targets);
  if (reads.reached.empty() || targets.empty()) return 0;
  for (std::size_t k = 0; k < targets.size(); k++)
    if (reads.reached == targets[k].attribute("name").value()) return k;
  return kNeuralOutputUnused;
}

// ---------------------------------------------------------------- neural topology (P6.66)
//
// Design item P6.66 (decision (31b), B119, B120, B145, B146): which node each
// Con@from and each NeuralOutput@outputNeuron of a NeuralNetwork names, ONE
// rule read by the engine (NeuralNetworkModel::read_topology, which throws
// "<code>: <message>") and the binder's report (Binder::report_neural_topology,
// the same code and message at `node`'s line). A node is at a level: 0 the
// NeuralInputs, l the l-th NeuralLayer; `index` its position there, from 0.
// NeuralNetwork.html:
//  - "NN-NEURON-IDs of all nodes must be unique across the combined set of
//    NeuralInput and Neuron nodes. The from attributes of connections and
//    NeuralOutputs refer to these identifiers": an id twice is
//    E-KEY-DUPLICATE (decision (14w): before P6.66 a Con named one of the two
//    silently, and two Neurons of one id in one layer wrote past the layer's
//    weight matrix, B146); a reference naming no node is
//    E-NEURON-REF-UNKNOWN (before: the Con dropped, the output 0.0, silently);
//  - "The neuron identified by from may be part of any layer" and "All
//    output activations for neurons in some layer L are evaluated before
//    computation proceeds to the next layer L+1": a Con from a NeuralInput
//    or a Neuron of any earlier layer is read, its weight counting (B119:
//    before P6.66 only the previous level's were read, the others dropped
//    silently); "Note that this allows for recurrent networks where outputs
//    of neurons in layer L+i can be used as input in layer L where L+i > L.
//    The model does not define a specific evaluation order for neurons within
//    a layer": a Con from its own layer or a later one has no activation for
//    the record yet (the spec defines no earlier state), so it is
//    E-NEURON-REF-INVALID (before: dropped silently);
//  - "Given a fixed neuron j, and Wi representing the weight on the
//    connection from neuron i": two Cons of one Neuron from one node give
//    that connection two weights, E-KEY-DUPLICATE (decision (14w); before
//    P6.66 the later weight overwrote the earlier silently, B145);
//  - "Therefore, an output neuron is defined by a Neuron": an outputNeuron
//    is read from whatever layer holds it (B120: before P6.66 only the last
//    layer's were read, any other 0.0 silently); one naming a NeuralInput is
//    E-NEURON-REF-INVALID.
// The checks run in document order: the ids, then each layer's Cons, then
// the NeuralOutputs. A Neuron without its required id or a Con without its
// required from makes `complete` false and stops the reading: the engine
// refuses it first (XmlNode::required_attribute). A NeuralOutput without
// outputNeuron is at level kNeuralOutputUnused.
struct NeuronAt {
  std::size_t level = 0;
  std::size_t index = 0;
};
struct NeuralTopology {
  bool complete = true;
  std::vector<std::vector<std::vector<NeuronAt>>> cons;  // [layer][neuron][Con], the node each Con is from
  std::vector<NeuronAt> outputs;                         // per NeuralOutput, in document order
  struct Error {
    std::string_view code;
    std::string message;
    pugi::xml_node node;
  };
  std::optional<Error> error;
};
inline NeuralTopology neural_topology(pugi::xml_node model) {
  NeuralTopology t;
  struct Node {
    NeuronAt at;
    pugi::xml_node element;
    std::size_t serial = 0;  // its place among all nodes, from 0
  };
  std::unordered_map<std::string_view, Node> nodes;
  const auto describe = [](const NeuronAt& at) {
    return at.level == 0 ? "NeuralInput " + std::to_string(at.index + 1)
                         : "Neuron " + std::to_string(at.index + 1) + " of NeuralLayer " + std::to_string(at.level);
  };
  const auto fail = [&t](std::string_view code, pugi::xml_node node, std::string message) {
    t.error = NeuralTopology::Error{code, "NeuralNetwork: " + std::move(message), node};
    return t;
  };
  const auto add = [&](pugi::xml_node element, const NeuronAt& at) -> bool {
    const pugi::xml_attribute id = element.attribute("id");
    if (!id) {
      t.complete = false;
      return false;
    }
    const auto [it, inserted] = nodes.emplace(id.value(), Node{at, element, nodes.size()});
    if (inserted) return true;
    t.error = NeuralTopology::Error{
        code::kKeyDuplicate,
        "NeuralNetwork: " + describe(it->second.at) + " and " + describe(at) + " have one id " +
            detail::quoted_escaped(id.value()) +
            " (NeuralNetwork.html: \"NN-NEURON-IDs of all nodes must be unique across the combined set of "
            "NeuralInput and Neuron nodes\"; one node per id: P6.66, B146)",
        element};
    return false;
  };
  std::vector<std::vector<pugi::xml_node>> layers;
  {
    std::size_t i = 0;
    for (pugi::xml_node ni : model.child("NeuralInputs").children("NeuralInput"))
      if (!add(ni, {0, i++})) return t;
  }
  for (pugi::xml_node layer : model.children("NeuralLayer")) {
    layers.emplace_back();
    std::size_t i = 0;
    for (pugi::xml_node neuron : layer.children("Neuron")) {
      layers.back().push_back(neuron);
      if (!add(neuron, {layers.size(), i++})) return t;
    }
  }
  t.cons.resize(layers.size());
  // A repeated Con is found by stamping each node with the last Neuron that
  // has a Con from it (`stamp`, the Neuron's place among all Neurons plus 1)
  // and the Con's place there (`stamp_con`): linear in the Cons, where a scan
  // of a Neuron's earlier Cons would be quadratic in its fan-in (the rule of
  // decision (29b)). Messages are built only when a check fails.
  std::vector<std::size_t> stamp(nodes.size(), 0), stamp_con(nodes.size(), 0);
  std::size_t neuron_serial = 0;
  for (std::size_t l = 0; l < layers.size(); l++) {
    const std::size_t level = l + 1;
    for (std::size_t j = 0; j < layers[l].size(); j++) {
      const pugi::xml_node neuron = layers[l][j];
      const std::size_t neuron_stamp = ++neuron_serial;
      std::vector<NeuronAt>& cons = t.cons[l].emplace_back();
      for (pugi::xml_node con : neuron.children("Con")) {
        const pugi::xml_attribute from = con.attribute("from");
        if (!from) {
          t.complete = false;
          return t;
        }
        const auto con_who = [&] {
          return "Con " + std::to_string(cons.size() + 1) + " of Neuron " +
                 detail::quoted_escaped(neuron.attribute("id").value()) + " (" + describe({level, j}) + "), from " +
                 detail::quoted_escaped(from.value()) + ",";
        };
        const auto it = nodes.find(from.value());
        if (it == nodes.end())
          return fail(code::kNeuronRefUnknown, con,
                      con_who() +
                          " names no NeuralInput or Neuron of the model (NeuralNetwork.html: \"The from attributes of "
                          "connections and NeuralOutputs refer to these identifiers\"; P6.66, B119)");
        const NeuronAt at = it->second.at;
        if (at.level >= level)
          return fail(code::kNeuronRefInvalid, con,
                      con_who() + " names " + describe(at) + ", " +
                          (at.level == level ? std::string("of its own layer") : std::string("of a later layer")) +
                          ": a recurrent connection, whose activation a record does not have when the neuron is "
                          "computed (NeuralNetwork.html: \"All output activations for neurons in some layer L are "
                          "evaluated before computation proceeds to the next layer L+1. Note that this allows for "
                          "recurrent networks where outputs of neurons in layer L+i can be used as input in layer L "
                          "where L+i > L. The model does not define a specific evaluation order for neurons within a "
                          "layer\"; P6.66, B119)");
        const std::size_t serial = it->second.serial;
        if (stamp[serial] == neuron_stamp)
          return fail(code::kKeyDuplicate, con,
                      "Cons " + std::to_string(stamp_con[serial] + 1) + " and " + std::to_string(cons.size() + 1) +
                          " of Neuron " + detail::quoted_escaped(neuron.attribute("id").value()) + " (" +
                          describe({level, j}) + ") both come from " + detail::quoted_escaped(from.value()) +
                          ", two weights of one connection (NeuralNetwork.html: \"Given a fixed neuron j, and Wi "
                          "representing the weight on the connection from neuron i\"; one weight per connection: "
                          "P6.66, B145)");
        stamp[serial] = neuron_stamp;
        stamp_con[serial] = cons.size();
        cons.push_back(at);
      }
    }
  }
  std::size_t o = 0;
  for (pugi::xml_node no : model.child("NeuralOutputs").children("NeuralOutput")) {
    ++o;
    const pugi::xml_attribute neuron = no.attribute("outputNeuron");
    if (!neuron) {
      // Required: the engine refuses it where it reads the output (an
      // output of a target it does not predict is never read).
      t.outputs.push_back({kNeuralOutputUnused, 0});
      continue;
    }
    const auto who = [&] {
      return "NeuralOutput " + std::to_string(o) + "'s outputNeuron " + detail::quoted_escaped(neuron.value());
    };
    const auto it = nodes.find(neuron.value());
    if (it == nodes.end())
      return fail(code::kNeuronRefUnknown, no,
                  who() + " names no Neuron of the model (NeuralNetwork.html: \"The from attributes of connections "
                        "and NeuralOutputs refer to these identifiers\"; P6.66, B120)");
    if (it->second.at.level == 0)
      return fail(code::kNeuronRefInvalid, no,
                  who() + " names " + describe(it->second.at) +
                      ", not a Neuron (NeuralNetwork.html: \"While the activation of an input neuron is defined by "
                      "the value of the corresponding input field, the activation of an output neuron is computed "
                      "by the activation function. Therefore, an output neuron is defined by a Neuron\"; P6.66, "
                      "B120)");
    t.outputs.push_back(it->second.at);
  }
  return t;
}

// The Target applied to the prediction of `name`, a target MiningField of a
// NeuralNetwork other than its first (P6.46): the first Target naming it
// (Targets.html: "The attribute field must refer to a name of a DataField or
// DerivedField"); a Target without field describes the model's target only
// (applied_target, P6.42 (16b)). An empty node: none.
inline pugi::xml_node neural_target_of(pugi::xml_node model, std::string_view name) {
  for (pugi::xml_node t : model.child("Targets").children("Target"))
    if (t.attribute("field") && name == t.attribute("field").value()) return t;
  return {};
}

// Design item P6.39 (D84), the identity of a class of a target of type
// `type` (load_scope.h same_target_class reads it): two class texts, each as
// the model reads it, name one class when they are the same text, or, for a
// non-string target, one value of its type (XML Schema 1.1 Part 2 §3.3.5:
// "0 = −0 ... equivalent for purposes of enumerations"; §3.4 K1: "1" and
// "1.0"; "true" and "1" of a boolean; Second Edition §3.2.5: "there is only
// one NaN"). A text that is no value of the type is its own class.
inline bool same_class_value(std::string_view a, std::string_view b, const std::optional<TypeId> type) {
  if (a == b) return true;
  if (!type || *type == TypeId::String) return false;
  if (*type == TypeId::Boolean) {
    bool x = false, y = false;
    return lexical::parse_boolean(a, x) && lexical::parse_boolean(b, y) && x == y;
  }
  double x = 0, y = 0;
  if (!java::parse(a, x) || !java::parse(b, y)) return false;
  if (std::isnan(x) || std::isnan(y)) return std::isnan(x) && std::isnan(y);
  if (*type == TypeId::Float) return static_cast<float>(x) == static_cast<float>(y);
  return x == y;
}

// The messages of two E-KEY-DUPLICATE load errors, one definition for the
// engine (load_scope.h throw_merged_target_classes; entry_twice_message through
// the P6.61 rules) and
// the binder's report (Binder::report_target_classes_twice, P6.60).
//
// Two class texts `written` and `other`, the first of the element `element`,
// of the table `table` that are one class once read without their trailing
// blanks (P6.28, D69).
inline std::string merged_target_classes_message(std::string_view element, std::string_view written,
                                                 std::string_view other, std::string_view table) {
  return std::string(element) + " " + detail::quoted_escaped(written) + " and " + detail::quoted_escaped(other) +
         " of " + std::string(table) +
         " are one class of the categorical string target once read without their trailing blanks "
         "(DataDictionary.html: \"Trailing blanks in categorical input values are not significant\"; "
         "Transformations.html: \"it is an error if the table entries used for matching are not unique\"; P6.28, "
         "D69)";
}

// Two entries `entries` ("RegressionModel: RegressionTables 1 and 2") that
// name one `noun` ("class", "value"), written `first` and `second`; `of` the
// field when the message names it, `basis` the spec text, `rule` the design
// rule (P6.39, P6.40).
inline std::string entry_twice_message(const std::string& entries, std::string_view noun, std::string_view first,
                                       std::string_view second, std::string_view of, std::string_view basis,
                                       std::string_view rule) {
  return entries + " name " + std::string(noun) + " " + detail::quoted_escaped(first) + std::string(of) + " twice" +
         (first == second
              ? std::string()
              : " (written " + detail::quoted_escaped(first) + " and " + detail::quoted_escaped(second) + ")") +
         " (" + std::string(basis) + "; " + std::string(rule) + ")";
}

// Design item P6.60 (decision (25)): the one rule by which the TargetValues
// of a Target the model applies name a class twice, called by the engine's
// Target constructor (load_scope.h require_one_target_value_per_class,
// core/target.h), which refuses the document, and by the binder's report
// (Binder::report_target_classes_twice), which shows that load error. Before
// P6.60 the report showed none: the engine had the rule alone.
//
// `written[k]` is the value attribute of the Target's k-th TargetValue as
// the document writes it (absent: the empty text), `read[k]` that text as
// the model reads it (target_category_text: without its trailing blanks for
// a categorical string target, P6.28). `type` is the target type the
// classes are compared by (same_class_value: decision (12u) one zero, §3.4
// K1 "1" and "1.0", (7a) NaN is one class) and `target` the name the
// message gives the Target. Two rules, in the order the engine always
// applied them:
//  1. two texts written differently that read as one text (`a` and `a `):
//     DataDictionary.html "Trailing blanks in categorical input values are
//     not significant", decision (g); P6.28's distinct guard (D69);
//  2. two TargetValues with a value that name one class: Targets.html "The
//     attribute priorProbability specifies a default probability for the
//     corresponding target category" (P6.39, D84; (16d), (24c)).
// Returns the load error's message (after "E-KEY-DUPLICATE: ") and the
// index of the later TargetValue, or nullopt. No allocation unless a pair
// is found.
struct TargetClassesTwice {
  std::size_t later = 0;
  std::string message;
};
inline std::optional<TargetClassesTwice> target_classes_twice(const std::vector<std::string_view>& written,
                                                              const std::vector<std::string_view>& read,
                                                              const std::optional<TypeId> type,
                                                              std::string_view target) {
  // Rule 1 needs a text the model reads otherwise than written.
  bool blanks = false;
  for (std::size_t k = 0; k < written.size() && !blanks; k++) blanks = written[k].size() != read[k].size();
  for (std::size_t i = 0; blanks && i < written.size(); i++)
    for (std::size_t j = 0; j < i; j++)
      if (read[i] == read[j] && written[i] != written[j])
        return TargetClassesTwice{
            i, merged_target_classes_message("TargetValue", written[i], written[j], "the TargetValues of a Target")};
  // Rule 2 counts the TargetValues with a value (a continuous target's
  // defaultValue names no class), numbered among themselves.
  std::size_t nj = 0;
  for (std::size_t j = 0; j < read.size(); j++) {
    if (read[j].empty()) continue;
    std::size_t ni = 0;
    for (std::size_t i = 0; i < j; i++) {
      if (read[i].empty()) continue;
      if (same_class_value(read[i], read[j], type))
        return TargetClassesTwice{
            j, entry_twice_message("Targets: Target " + detail::quoted_escaped(target) + " TargetValues " +
                                       std::to_string(ni + 1) + " and " + std::to_string(nj + 1),
                                   "class", read[i], read[j], "",
                                   "Targets.html: \"The attribute priorProbability specifies a default probability "
                                   "for the corresponding target category\"",
                                   "one entry per class: P6.39, D84")};
      ni++;
    }
    nj++;
  }
  return std::nullopt;
}

// The Target element of the model element `model` that applies to its
// prediction, or an empty node. Targets.html: "The attribute field must refer
// to a name of a DataField or DerivedField. It can be absent when the model
// is used inside a Segment of a MiningModel and does not have a real target
// field in the input data, yet a transformation of the predicted value is
// needed"; min, max, rescaleFactor, rescaleConstant and castInteger
// transform "the predicted value", priorProbability "is used if the
// prediction logic itself did not produce a result". Decided 2026-11-27
// after P6.41 (16a)-(16c):
//  - a model with a target MiningField (target_mining_field) applies the
//    first Target naming that field or without field (16b: absent names the
//    model's target, P6.40's B110 rule; JPMML 1.7.7 ignores it, D90);
//  - a model without one applies the first Target without field; failing
//    that, the one Target naming a field its MiningSchema does not list
//    (16c; MiningSchema.html: "The definition of target fields in the
//    MiningSchema is not required"); a field it lists is an input ("active:
//    field used as input"); two such Targets apply neither (16c);
//  - every other Target describes a field the model does not predict and is
//    not applied (16a, W-TARGET-IGNORED).
inline pugi::xml_node applied_target(pugi::xml_node model) {
  const pugi::xml_node targets = model.child("Targets");
  if (!targets) return {};
  const pugi::xml_node schema = model.child("MiningSchema");
  if (const pugi::xml_node target = target_mining_field(schema)) {
    const std::string_view name = target.attribute("name").value();
    for (pugi::xml_node t : targets.children("Target"))
      if (!t.attribute("field") || name == t.attribute("field").value()) return t;
    return {};
  }
  for (pugi::xml_node t : targets.children("Target"))
    if (!t.attribute("field")) return t;
  const auto listed = [&](std::string_view name) {
    for (pugi::xml_node mf : schema.children("MiningField"))
      if (name == mf.attribute("name").value()) return true;
    return false;
  };
  pugi::xml_node described;
  for (pugi::xml_node t : targets.children("Target"))
    if (!listed(t.attribute("field").value())) {
      if (described) return {};
      described = t;
    }
  return described;
}

// Design item P6.48 (decision (19a), B117, D94): the model's targets and the
// target an OutputField is about, ONE definition read by the engine
// (Model::target_names, OutputField::target_position, InternalModel::
// output_name) and by the binder (bind_output_body, output_target).
//
// The model's target MiningFields, in document order (usageType "target" or
// "predicted", as target_mining_field reads them); the first is the model's
// target, whose prediction every single-target call reads (P6.42).
inline std::vector<pugi::xml_node> target_mining_fields(pugi::xml_node mining_schema) {
  std::vector<pugi::xml_node> fields;
  for (pugi::xml_node mf : mining_schema.children("MiningField")) {
    const std::string_view usage = mf.attribute("usageType").value();
    if (usage == "target" || usage == "predicted") fields.push_back(mf);
  }
  return fields;
}

// Their names: Model::target_names() and Result::targets() of the model
// element `model`. Empty for a model without a target MiningField (a
// clustering or association model, a model whose target only its Targets
// describe).
inline std::vector<std::string> target_field_names(pugi::xml_node model) {
  std::vector<std::string> names;
  for (pugi::xml_node mf : target_mining_fields(model.child("MiningSchema")))
    names.emplace_back(mf.attribute("name").value());
  return names;
}

// Design item P6.72 (decision (35d), B116): a MiningModel whose functionName
// is classification and whose Segmentation's multipleModelMethod is median,
// ONE rule read by the engine (MultipleModelMethod's constructor, which
// throws "E-CLASSIFICATION-MEDIAN: <message>") and the binder's report
// (Binder::report_engine_entries, the same code and message at the
// Segmentation's line). MultipleModels.html: "Note that average,
// weightedAverage, median, weightedMedian, and max are applied to the
// predicted probabilities of target categories in each of the models used for
// the case, then the winning category is selected based on the highest
// combined probability"; "median, weightedMedian: if the (weighted) number of
// models with predicates that resolve to true is an odd integer, consider the
// model(s) that have the chosen probability, otherwise consider the models
// that had the probabilities of the winning category closest to the chosen
// one. Return the average probabilities from those models". cPMML has no
// median of probabilities: before P6.72 it read the segments' predicted
// classes as numbers and returned their median with no probabilities (an
// integer target's classes 1, 2, 1 predicted 1; a string target failed every
// record, '"a" is not a number'), so the document is refused at load until
// P8.14 implements the spec's method. Only the MiningModel's own
// functionName decides: MultipleModels.html, "With the exception of
// modelChain models, all model elements used inside Segment elements in one
// MiningModel must have the same MINING-FUNCTION", and a median MiningModel
// is no modelChain; a nested MiningModel is checked by its own Segmentation.
// No corpus document has one (P6.72's scan). JPMML 1.7.7 implements the
// median of probabilities and refuses segments without a distribution
// (TypeCheckException) (D121).
inline std::optional<std::string> classification_median_refused(pugi::xml_node mining_model) {
  if (std::string_view(mining_model.attribute("functionName").value()) != "classification" ||
      std::string_view(mining_model.child("Segmentation").attribute("multipleModelMethod").value()) != "median")
    return std::nullopt;
  const pugi::xml_attribute name = mining_model.attribute("modelName");
  return "MiningModel" + (name ? " " + detail::quoted_escaped(name.value()) : std::string()) +
         ": multipleModelMethod=\"median\" under functionName=\"classification\" is not implemented: cPMML has no "
         "median of the segments' predicted probabilities, and a median of their predicted classes is not the "
         "spec's method (MultipleModels.html: \"average, weightedAverage, median, weightedMedian, and max are "
         "applied to the predicted probabilities of target categories in each of the models used for the case, "
         "then the winning category is selected based on the highest combined probability\"; P6.72, B116)";
}

// ---------------------------------------------------------------- one entry per key (P6.61)
//
// Design item P6.61 (decision (26), decided 2026-11-28 after P6.60): every
// duplicate-entry load error the engine raises at load is also reported by
// the binder in report mode, each by ONE rule the engine and the binder both
// call (the P6.60 style of target_classes_twice): the functions below find
// the entries and build the message; the engine throws
// "E-KEY-DUPLICATE: <message>" (load_scope.h, the model readers), the
// binder reports E-KEY-DUPLICATE with the same message at the later entry
// (Binder::report_engine_entries). Each keeps the order and the message the
// engine had before P6.61, so the engine's load is unchanged. An entry is
// `EntryTwice::later`, the index of the later entry of the first pair found.
using EntryTwice = TargetClassesTwice;

// The class `label` of a non-string target as JPMML writes it, `label`
// itself when it is no value of the target's type (InternalModel::label_text,
// whose identity P6.37 made the identity of a model's classes: decision
// (12u), D83). Moved here from InternalModel (compute_label_text) so that
// the binder reads a GeneralRegressionModel's PCell and a NaiveBayesModel's
// class identities as the engine does (P6.61).
inline bool is_long_text(std::string_view text) {
  // "0", or an optional '-' and digits without a leading zero: Long.toString
  // of itself.
  size_t i = !text.empty() && text[0] == '-' ? 1 : 0;
  if (i >= text.size() || (text[i] == '0' && (text.size() > i + 1 || i == 1))) return false;
  if (text.size() - i > 18) return false;
  for (; i < text.size(); i++)
    if (text[i] < '0' || text[i] > '9') return false;
  return true;
}

inline std::string class_label_text(const std::string& label, const java::Kind shown_kind) {
  if (shown_kind == java::Kind::BOOLEAN) {
    bool parsed = false;
    return lexical::parse_boolean(label, parsed) ? java::boolean_text(parsed) : label;
  }
  if (shown_kind == java::Kind::INTEGER && is_long_text(label)) return label;  // already "7"
  double parsed = 0;
  if (!java::parse(label, parsed)) return label;
  // Design item P6.37 (decision (12u), D83): a class is a value of the
  // target, and -0 and 0 are one class of a double or float target. XML
  // Schema 1.1 Part 2 §3.3.5 (double; §3.3.4 float alike): "Equality is
  // identity, except that 0 = −0 (although they are not identical) and
  // NaN ≠ NaN ... 0 and −0 are thus equivalent for purposes of
  // enumerations"; Second Edition §3.2.5: "there is only one NaN and only
  // one zero". The class is written as +0, "0.0", whichever sign its text
  // has, so a model's classes, its probabilities (present: two texts of
  // one class add up) and every class identity built on label_text
  // (NaiveBayes class_identity, the KNN classes) are one. A number the
  // model computes keeps its sign (Shown::NUMBER, D18).
  if (parsed == 0) parsed = 0.0;
  return java::text({parsed, shown_kind});
}

// The Java kind a target of type `t` is written as (core/datatype.h
// java_kind: integer, float and boolean their own, every other DOUBLE).
inline java::Kind java_kind_of(const std::optional<TypeId> t) {
  if (t == TypeId::Integer) return java::Kind::INTEGER;
  if (t == TypeId::Float) return java::Kind::FLOAT;
  if (t == TypeId::Boolean) return java::Kind::BOOLEAN;
  return java::Kind::DOUBLE;
}

// Rule "merged texts" (P6.28, D69; load_scope.h
// require_distinct_target_classes): of the n entries of one table, the
// first whose class text `written(i)` differs from an earlier one's
// `written(j)` while both read as one text (`read`, without trailing blanks:
// DataDictionary.html "Trailing blanks in categorical input values are not
// significant"), within one group (`same_group(i, j)`: PCells of one
// parameterName). The message names the later entry's element `element`
// and the table `table` (merged_target_classes_message).
template <typename WrittenOf, typename ReadOf, typename SameGroup>
inline std::optional<EntryTwice> merged_classes_twice(std::size_t n, WrittenOf written, ReadOf read,
                                                      SameGroup same_group, std::string_view element,
                                                      std::string_view table) {
  for (std::size_t i = 0; i < n; i++)
    for (std::size_t j = 0; j < i; j++)
      if (read(i) == read(j) && written(i) != written(j) && same_group(i, j))
        return EntryTwice{i, merged_target_classes_message(element, written(i), written(j), table)};
  return std::nullopt;
}

// Rule "one entry per class" (P6.39, B106, D84; load_scope.h
// require_one_entry_per_class): of the n entries of one table, the first
// whose class `read(j)` names the class of an earlier one (same_class_value
// in the target type `type`). The message names the model `model`, the
// entries `table` (built only then), both positions from 1 and the spec
// text `basis`.
inline std::string class_twice_message(std::string_view model, const std::string& table, std::size_t i,
                                       std::size_t j, std::string_view first, std::string_view second,
                                       std::string_view basis) {
  return entry_twice_message(std::string(model) + ": " + table + " " + std::to_string(i + 1) + " and " +
                                 std::to_string(j + 1),
                             "class", first, second, "", basis, "one entry per class: P6.39, D84");
}

template <typename ReadOf, typename TableName>
inline std::optional<EntryTwice> classes_twice(std::size_t n, ReadOf read, const std::optional<TypeId> type,
                                               std::string_view model, TableName table, std::string_view basis) {
  for (std::size_t j = 1; j < n; j++)
    for (std::size_t i = 0; i < j; i++)
      if (same_class_value(read(i), read(j), type))
        return EntryTwice{j, class_twice_message(model, table(), i, j, read(i), read(j), basis)};
  return std::nullopt;
}

// Design item P6.51 (B123; decision (14w)): one Item, one Itemset per id
// of an AssociationModel. AssociationRules.html: "a value must be unique in
// a set of elements (contained in the same XML document) of the same type";
// the id is xs:string, one text one id. add() takes the elements' ids in
// document order and gives the load error's message at the first id listed
// twice.
class OneElementPerId {
 public:
  OneElementPerId(std::string_view element, std::string_view basis) : element_(element), basis_(basis) {}
  std::optional<std::string> add(const std::string& id) {
    const auto [it, inserted] = position_.emplace(id, position_.size());
    if (inserted) return std::nullopt;
    return entry_twice_message("AssociationModel: " + std::string(element_) + "s " + std::to_string(it->second + 1) +
                                   " and " + std::to_string(position_.size() + 1),
                               "id", id, id, "", basis_, "one element per id: P6.51, B123");
  }

 private:
  std::string_view element_, basis_;
  std::unordered_map<std::string, std::size_t> position_;
};
inline constexpr std::string_view kItemIdBasis = "AssociationRules.html: \"Obviously the id of an Item must be unique\"";
inline constexpr std::string_view kItemsetIdBasis =
    "AssociationRules.html: Itemset@id \"An identification to uniquely identify an Itemset\"";

// ---------------------------------------------------------------- a boolean-mixed if (P6.70)
//
// Design item P6.70 (B75, decision (35b), decided 2026-11-29 after P6.69):
// an `if` whose THEN and ELSE are a boolean and a string or a number
// (typing.h apply_result_type: boolean_mixed) has no common type unless its
// position takes its value as a string (typing.h boolean_mixed_if_type,
// P6.21, B73). Functions.html: "The various date, time and dateTime as well
// as boolean dataTypes can not be mixed with other types in a defined
// function without explicitly defining the expected output dataType"; and
// BuiltinFunctions.html declares if's THEN and ELSE untyped
// (`<ParameterField name="A"/>`, `<ParameterField name="B"/>`), so its type
// is the one Functions.html says is "inherited by default", which a boolean
// and another type do not have. Such an `if` is refused at every other
// position: an OutputField without dataType, a number or boolean
// DerivedField or OutputField, an argument of a function whose parameter is
// not a string (arithmetic, a comparison, not, and, or, if's condition), and
// the branch of an outer `if` that is not taken as a string. One rule for the
// binder's report (Binder::bind_apply) and the engine's load
// (fn::ApplyNode::instantiate_checked), which before P6.70 cast the mix as a
// double, writing a string branch as its pool code (`-1.0`) and the boolean
// as `1.0` / `0.0`. `applied` is apply_result_type over the arguments'
// static types `then_type` and `else_type`; the result is the message after
// the location (the engine prefixes 'E-TYPE-BOOLEAN-MIXED: Apply "if" in
// <model>: ', the binder its own location), or nullopt when the `if` is
// typed.
inline std::optional<std::string> boolean_mixed_if_refused(pugi::xml_node apply, const ApplyType& applied,
                                                           StaticType then_type, StaticType else_type) {
  if (!applied.boolean_mixed || boolean_mixed_if_type(apply, enclosing_datatype(apply))) return std::nullopt;
  return "THEN is " + type_name(then_type) + " and ELSE is " + type_name(else_type) +
         ": no common type (Functions.html: boolean \"can not be mixed with other types\" \"without "
         "explicitly defining the expected output dataType\", and no string position defines it here; Q7; D7, "
         "P6.21, P6.70)";
}

// ---------------------------------------------------------------- one rule, one message (P6.62)
//
// Design item P6.62 (decision (27a), decided 2026-11-28 after P6.61): the two
// duplicate-entry load errors that the engine and the binder both raised
// before P6.62, each in its own words (As built (P6.61) decision (1)), have
// one rule and one message here, called by both: the engine throws
// "E-KEY-DUPLICATE: <message>", the binder's report gives E-KEY-DUPLICATE
// with the same message at the later entry's line. Which documents each
// refuses is unchanged.

// Design item P6.56, decision (23a) (with (14w)): one AssociationRule per
// id. AssociationRules.html: AssociationRule@id "An identification to
// uniquely identify an association rule"; ELEMENT-ID "a value must be
// unique in a set of elements (contained in the same XML document) of the
// same type". A rule without id is reported (entityId) by its position
// among the rules, from 1, so that position is its id ("1" beside a rule
// id="1"). add() takes each rule's id attribute in document order (nullopt:
// absent) and gives the load error's message at the first rule whose id an
// earlier rule has; id_of gives the id the model knows the rule by. The
// message is the binder's text before P6.62 (it names both rules by
// position, the id, and which of the two has no id) with the engine's
// "AssociationModel: " prefix (the P6.51 Item and Itemset messages').
class OneRulePerId {
 public:
  static std::string id_of(std::optional<std::string_view> id, std::size_t position) {
    return id ? std::string(*id) : std::to_string(position);
  }
  std::optional<std::string> add(std::optional<std::string_view> id) {
    const std::size_t position = ++count_;
    const auto [it, inserted] = first_.emplace(id_of(id, position), std::make_pair(position, id.has_value()));
    if (inserted) return std::nullopt;
    const auto [first, written] = it->second;
    // At most one of the two has no id: two positions differ.
    const std::size_t positional = !written ? first : !id ? position : 0;
    return "AssociationModel: AssociationRules " + std::to_string(first) + " and " + std::to_string(position) +
           " name id " + detail::quoted_escaped(it->first) + " twice" +
           (positional ? " (rule " + std::to_string(positional) + " has no id: its position)" : "") +
           " (AssociationRules.html: id \"An identification to uniquely identify an association rule\"; one "
           "element per id: P6.56, decision (23a))";
  }

 private:
  std::size_t count_ = 0;
  std::unordered_map<std::string, std::pair<std::size_t, bool>> first_;  // id -> position, written
};

// B42 (design commit P2.2): one InlineTable row per key of a MapValues.
// Transformations.html (MapValues): "it is an error if the table entries
// used for matching are not unique"; a key is the row's cells of the
// FieldColumnPair columns, each a value of its field (§3.4 K1), so two rows
// whose keys are equal once typed (an integer 3 and 3.0, 0 and -0, boolean
// true and 1) are one entry. Each side keeps its typed key (the engine its
// ContainerKey doubles under P6.6b's trailing-blank guard, the binder its
// types::Value under §2.7 KeyEqual; `Map` maps such a key to the FirstRow);
// this class is the rule over them and its message. add() takes each row
// with its position among the InlineTable's rows (from 1), in document
// order, and gives the message at the first row whose key an earlier row
// has. The message names both rows by position and both keys as written
// (the engine's text before P6.62 named the later row's key, the binder's
// the earlier row's line; this names both rows, the key, the spec text).
struct FirstRow {
  std::size_t position = 0;
  pugi::xml_node row;
};
// A row's key cells as written: ` <c>text</c>` per column (the text escaped
// as detail::quoted_escaped escapes it, without the quotes).
inline std::string mapvalues_key_cells(pugi::xml_node row, const std::vector<std::string>& columns) {
  std::string cells;
  for (const std::string& column : columns) {
    const std::string quoted = detail::quoted_escaped(xml::text(row.child(column.c_str())));
    if (!cells.empty()) cells += " ";
    cells += "<" + column + ">" + quoted.substr(1, quoted.size() - 2) + "</" + column + ">";
  }
  return cells;
}
inline std::string mapvalues_rows_twice_message(const FirstRow& first, const FirstRow& later,
                                                const std::vector<std::string>& columns) {
  const std::string a = mapvalues_key_cells(first.row, columns);
  const std::string b = mapvalues_key_cells(later.row, columns);
  return "MapValues: InlineTable rows " + std::to_string(first.position) + " and " +
         std::to_string(later.position) + " name key " + a + " twice" +
         (a == b ? std::string() : " (written " + a + " and " + b + ")") +
         " (Transformations.html: \"it is an error if the table entries used for matching are not unique\"; one "
         "row per key once typed: B42)";
}
template <typename Map>
class OneRowPerKey {
 public:
  explicit OneRowPerKey(const std::vector<std::string>& columns) : columns_(columns) {}
  bool contains(const typename Map::key_type& key) const { return first_.find(key) != first_.end(); }
  std::optional<std::string> add(typename Map::key_type key, pugi::xml_node row, std::size_t position) {
    const FirstRow later{position, row};
    const auto [it, inserted] = first_.emplace(std::move(key), later);
    if (inserted) return std::nullopt;
    return mapvalues_rows_twice_message(it->second, later, columns_);
  }

 private:
  const std::vector<std::string>& columns_;
  Map first_;
};

// Design item P6.63 (decision (28b), decided 2026-11-28 after P6.62):
// E-KEY-NAN, one rule and one message per site, called by the engine
// (expression/mapvalues.h, core/predicatebuilder.h) and the binder's report
// (Binder::bind_mapvalues, bind_set_predicate), P6.62 style: the engine
// throws "E-KEY-NAN: <message>", the report gives E-KEY-NAN with the same
// message. §2.7 / D26: "A NaN key is a load error (it can match nothing)"
// (the spec is silent; JPMML 1.7.7 loads such a key, which never matches).
// The rule: a key text of a field of a numeric type (integer, float,
// double) that is an xs:double NaN literal (XML Schema Part 2 §3.2.5.1:
// "not-a-number [has the] lexical representation NaN"; whiteSpace collapse;
// an integer field's text is read by §3.4 K1 rule 2, an xs:double literal).
// A string or boolean field has no NaN.
inline bool is_nan_key_text(std::string_view text, std::optional<TypeId> type) {
  if (type != TypeId::Integer && type != TypeId::Float && type != TypeId::Double) return false;
  double d = 0;
  return lexical::parse_double(text, d) && std::isnan(d);
}
// MapValues: the row at `position` among the InlineTable's rows (from 1),
// whose cell of the FieldColumnPair column `column` is a NaN key (the first
// such column of the row). The cell is named as written.
inline std::string mapvalues_nan_key_message(std::size_t position, pugi::xml_node row, std::string_view column) {
  const std::string quoted = detail::quoted_escaped(xml::text(row.child(std::string(column).c_str())));
  return "MapValues: InlineTable row " + std::to_string(position) + " has the key cell <" + std::string(column) + ">" +
         quoted.substr(1, quoted.size() - 2) + "</" + std::string(column) +
         ">, a NaN, which matches no input (§2.7, D26: a NaN key is a load error)";
}
// SimpleSetPredicate: the Array member at `index` (from 1, as the Array's
// tokenizer splits it), `member` as written, of the predicate on `field`.
inline std::string simple_set_nan_member_message(std::string_view field, std::size_t index, std::string_view member) {
  return "SimpleSetPredicate field=" + detail::quoted_escaped(field) + ": Array member " + std::to_string(index) + " " +
         detail::quoted_escaped(member) + " is NaN, which matches no input (§2.7, D26: a NaN key is a load error)";
}

// Design item P6.64 (decision (29a), decided 2026-11-28 after P6.63; with
// (14w)): one property per value of a DataField. DataDictionary.html, Valid
// Values: "Mining models distinguish three properties of values: Missing
// value ... Invalid value: The input value is not missing but it does not
// belong to a certain value range ... Valid value: A value which is neither
// missing nor invalid", and Value@property (valid, invalid, missing) gives
// a Value its one property. A DataField listing one value twice under two
// properties lost one of them silently: the engine made such an input
// invalid (valid beside invalid) or missing (a missing marker beside
// either), JPMML 1.7.7 takes the first Value's property. It is a load
// error, E-KEY-DUPLICATE with the message below, raised by the engine
// (DataField::read_values) and reported by the binder (Binder::bind_values,
// report mode) through this one class, P6.62 style.
//
// A value's identity is the field's type, as the engine reads the Value
// (Value::document, §3.4 K1; DataField::is_value_of_type): an integer or
// double field's text an xs:double ("1" and "1.0" one value; "-0" and "0"
// one, decision (12u); every NaN one, decision (7a)), a float field's an
// xs:float, a boolean's an xs:boolean ("true" and "1"); a text that is no
// value of the type (a missing marker "?", an invalid Value the engine
// drops, P6.15) and a string field's Value are their text as written. A
// categorical string field's Values are read without trailing blanks only
// so that no two become one (P6.6b; one text twice reads as one, P6.63), so
// two texts are one value of it exactly when they are written alike. The
// same value listed twice under one property loses nothing and is not this
// error. add() takes each Value in document order with its position among
// the DataField's Values (from 1) and gives the message at the first Value
// whose value an earlier Value lists under another property. `property` is
// "valid", "invalid" or "missing". A DataField whose Values all have one
// property needs no check (Binder and engine skip it: `one_property`).
class OnePropertyPerValue {
 public:
  OnePropertyPerValue(std::string_view field, std::optional<TypeId> type) : field_(field), type_(type) {}
  static std::string identity(std::string_view text, std::optional<TypeId> type) {
    const auto bits = [](char tag, auto v) {
      std::string key(1, tag);
      const auto raw = std::bit_cast<std::array<char, sizeof(decltype(v))>>(v);
      key.append(raw.data(), raw.size());
      return key;
    };
    if (type == TypeId::Boolean) {
      bool b = false;
      if (lexical::parse_boolean(text, b)) return b ? "b1" : "b0";
    } else if (type == TypeId::Float) {
      float f = 0;
      if (types::detail::read_float(text, f)) {
        if (f != f) return "n";
        return bits('f', f == 0 ? 0.0f : f);
      }
    } else if (type == TypeId::Integer || type == TypeId::Double) {
      double d = 0;
      if (lexical::parse_double(text, d)) {
        if (d != d) return "n";
        return bits('d', d == 0 ? 0.0 : d);
      }
    }
    return "s" + std::string(text);
  }
  std::optional<std::string> add(std::string_view text, std::string_view property, std::size_t position) {
    const auto [it, inserted] = first_.try_emplace(identity(text, type_), First{position, std::string(text), property});
    if (inserted || it->second.property == property) return std::nullopt;
    const First& first = it->second;
    return "DataField " + detail::quoted_escaped(field_) + ": Values " + std::to_string(first.position) + " and " +
           std::to_string(position) + " name value " + detail::quoted_escaped(first.text) + " twice, as " +
           std::string(first.property) + " and as " + std::string(property) +
           (first.text == text ? std::string()
                               : " (written " + detail::quoted_escaped(first.text) + " and " +
                                     detail::quoted_escaped(text) + ")") +
           " (DataDictionary.html: \"Mining models distinguish three properties of values\", \"Valid value: A value "
           "which is neither missing nor invalid\"; one property per value: P6.64, decision (29a))";
  }
  // Whether the properties `properties` (one per Value) are all one.
  template <typename Properties>
  static bool one_property(const Properties& properties) {
    return std::adjacent_find(properties.begin(), properties.end(), std::not_equal_to<>()) == properties.end();
  }

 private:
  struct First {
    std::size_t position;
    std::string text;
    std::string_view property;
  };
  std::string field_;
  std::optional<TypeId> type_;
  std::unordered_map<std::string, First> first_;
};

// Design item P6.65 (decision (30a), decided 2026-11-28 after P6.64; with
// (14w)): one place per value in an ordinal field's order. DataDictionary.html,
// Valid Values: "For ordinal fields, if a sequence of Value elements is given,
// the sequence defines the ascending order on the respective field". The
// order is the sequence of the valid Values (declared_order); a value listed
// there twice has two places, of which the order keeps the first
// (compare::OrdinalOrder::rank, the first match; JPMML 1.7.7 alike, D114) and
// loses the later one silently. It is a load error, E-KEY-DUPLICATE with the
// message below, raised by the engine and reported by the binder through
// this one class, P6.62 style:
//   - a DataField whose own optype is ordinal: at its declaration
//     (DataField::read_values; Binder::report_ordinal_places), whether or not
//     a model orders it, since the DataField declares the order;
//   - any other declaration whose Values a field read as ordinal orders by (a
//     DataField that a MiningField reads as ordinal, MiningSchema.html,
//     optype: "The attribute value overrides the corresponding value in the
//     DataField"; a DerivedField or OutputField of optype ordinal): where an
//     ordering builds its order (load_scope.h ordinal_declaration; the
//     report's bind_simple_predicate and check_ordinal_constants), by
//     ordinal_order_repeat below, the only place such an order exists.
// A value's identity is OnePropertyPerValue's (the field's type: "2" and
// "2.0" of an integer or double field one value, "0" and "-0" one, every NaN
// one, a float's xs:float, a boolean's "true" and "1"; a string as written,
// so "b " twice is one value and "b" beside "b " two, P6.6b), the order's
// own (types::same_member over the Values read in the type). Only valid
// Values take places; an invalid or missing Value listed twice takes none
// and loses nothing. add() takes each valid Value in document order with its
// position among the declaration's Values (from 1) and gives the message at
// the first one an earlier Value names. `field` names the declaration in
// the message ('DataField "o"', 'DataField "o", which TreeModel reads as
// ordinal').
class OnePlacePerValue {
 public:
  OnePlacePerValue(std::string field, std::optional<TypeId> type) : field_(std::move(field)), type_(type) {}
  std::optional<std::string> add(std::string_view text, std::size_t position) {
    const auto [it, inserted] =
        first_.try_emplace(OnePropertyPerValue::identity(text, type_), First{position, std::string(text)});
    if (inserted) return std::nullopt;
    const First& first = it->second;
    return field_ + ": Values " + std::to_string(first.position) + " and " + std::to_string(position) +
           " name value " + detail::quoted_escaped(first.text) + " twice in its ordinal order" +
           (first.text == text ? std::string()
                               : " (written " + detail::quoted_escaped(first.text) + " and " +
                                     detail::quoted_escaped(text) + ")") +
           ", which keeps the first place and would lose the later one (DataDictionary.html: \"For ordinal fields, "
           "if a sequence of Value elements is given, the sequence defines the ascending order on the respective "
           "field\"; one place per value: P6.65, decision (30a))";
  }

 private:
  struct First {
    std::size_t position;
    std::string text;
  };
  std::string field_;
  std::optional<TypeId> type_;
  std::unordered_map<std::string, First> first_;
};

// A repeated value in the order of the field read as ordinal that `b` names
// (OnePlacePerValue): the message and the later Value, else nullopt. nullopt
// too when `b` has no declared order (declared_order) and when its
// declaration is a DataField whose own optype is ordinal, which its
// declaration's rule refuses first (DataField::read_values,
// Binder::report_ordinal_places). A declaration of another optype is read as
// ordinal by a MiningField with optype="ordinal" on b's chain (a segment's
// MiningField without optype reads its parent's, so the nearest one that
// writes it): `label(declaration)` names its model (Binder::scope_label),
// the same in the engine's Load-mode binding and the report's. A Value that
// is no value of the field's type takes no place (read_declared_order) and
// is skipped.
struct OrdinalRepeat {
  std::string message;
  pugi::xml_node later;  // the Value element named second
};
template <typename Label>
std::optional<OrdinalRepeat> ordinal_order_repeat(const Binding* b, const Label& label, types::ParseContext& ctx) {
  if (!b || !b->type.type || b->type.optype != OpType::Ordinal) return std::nullopt;
  const Binding* root = b;
  while (root->source) root = root->source;
  if (!root->declaration) return std::nullopt;
  if (root->origin == Origin::DataField && root->type.optype == OpType::Ordinal) return std::nullopt;
  const TypeId type = *b->type.type;
  std::string field = std::string(root->declaration.name()) + " " + detail::quoted_escaped(root->name);
  if (root->type.optype != OpType::Ordinal) {
    std::string reader;
    for (const Binding* m = b; m; m = m->source)
      if (m->origin == Origin::MiningField &&
          std::string_view(m->declaration.attribute("optype").value()) == "ordinal") {
        reader = label(m->declaration);
        break;
      }
    field += ", which " + (reader.empty() ? std::string("the model") : reader) + " reads as ordinal";
  }
  OnePlacePerValue places(std::move(field), type);
  std::size_t position = 0;
  for (pugi::xml_node v : root->declaration.children("Value")) {
    position++;
    const pugi::xml_attribute property = v.attribute("property");
    if (property && std::string_view(property.value()) != "valid") continue;
    const pugi::xml_attribute value = v.attribute("value");
    if (!value) continue;  // its own error (E-REQUIRED); it names no value
    const std::string_view text = value.value();
    if (type != TypeId::String && read_document_text(type, text, ctx).rule == TextRule::Malformed) continue;
    if (auto twice = places.add(text, position)) return OrdinalRepeat{std::move(*twice), v};
  }
  return std::nullopt;
}

// Design items P6.31 (B85, D70) and P6.34 (B96, B97, D80, D81): one entry
// per class in a NaiveBayesModel's TargetValueCounts and TargetValueStats,
// a class being a value of the target (its identity: class_label_text for a
// classification model of a non-string target, else the text; P6.37). add()
// takes each entry's identity and class text in document order and gives
// the text of the earlier entry of that identity, or nullptr.
class OneClassPerIdentity {
 public:
  const std::string* add(std::string identity, const std::string& text) {
    for (const auto& [i, t] : seen_)
      if (i == identity) return &t;
    seen_.emplace_back(std::move(identity), text);
    return nullptr;
  }

 private:
  std::vector<std::pair<std::string, std::string>> seen_;
};
// " (written "a" and "b")" when the two texts of one duplicate differ.
inline std::string bayes_written_as(const std::string& first, const std::string& second) {
  if (first == second) return {};
  return " (written " + detail::quoted_escaped(first) + " and " + detail::quoted_escaped(second) + ")";
}
inline std::string bayes_output_class_twice_message(const std::string& cls, const std::string& first) {
  return "NaiveBayesModel: the TargetValueCounts of the BayesOutput list class " + detail::quoted_escaped(cls) +
         " twice" + bayes_written_as(first, cls) +
         " (NaiveBayes.html: TargetValueCounts \"lists, for each value Ti of the target field, the number of "
         "occurrences of that target value in the training data, i.e. count[Ti]\", one count per class; P6.34, D80)";
}
inline std::string bayes_pair_counts_twice_message(const std::string& field, const std::string& value,
                                                   const std::string& first, const std::string& second) {
  return "NaiveBayesModel: BayesInput \"" + field + "\" has two PairCounts for value " +
         detail::quoted_escaped(value) +
         (first == second ? std::string()
                          : " (written " + detail::quoted_escaped(first) + " and " + detail::quoted_escaped(second) +
                                ")") +
         " (NaiveBayes.html: \"for each value Iij of that field, an element PairCounts lists, for each value Tk of "
         "the target field, the number of occurrences of that predictor value jointly with that target value\", one "
         "PairCounts per value; P6.34, D82)";
}
inline std::string bayes_pair_class_twice_message(const std::string& field, const std::string& value,
                                                  const std::string& cls, const std::string& first) {
  return "NaiveBayesModel: BayesInput \"" + field + "\" PairCounts " + detail::quoted_escaped(value) +
         " lists class " + detail::quoted_escaped(cls) + " twice" + bayes_written_as(first, cls) +
         " (NaiveBayes.html: \"Within PairCounts, TargetValueCounts lists, for each target value, the count of the "
         "joint occurrences of that target value with a particular discrete input value\", one count per class; "
         "P6.34, D81)";
}
inline std::string bayes_stats_class_twice_message(const std::string& field, const std::string& cls,
                                                   const std::string& first) {
  return "NaiveBayesModel: BayesInput \"" + field + "\" has two TargetValueStats for class " +
         detail::quoted_escaped(cls) + bayes_written_as(first, cls) +
         " (NaiveBayes.html: TargetValueStats \"lists for each value Tk of the target field, the statistical "
         "measures of the joint distribution\", one distribution per class; P6.31, D70)";
}

// The spec texts the engine's "one entry per class" errors quote (P6.39),
// one definition with the binder's report (P6.61).
inline constexpr std::string_view kRegressionTablesBasis =
    "Regression.html: \"If the model is used to predict a categorical field, then there are two or more "
    "RegressionTables and each one must have the attribute targetCategory defined with a unique value\"; "
    "\"These models should contain exactly one regression table for each targetCategory\"";
inline constexpr std::string_view kScoreDistributionsBasis =
    "TreeModel.html, ScoreDistribution: \"If the Node holds an enumeration, each entry of the enumeration is "
    "stored in one ScoreDistribution element\"";

// The entries' name of a Node's ScoreDistributions in the engine's message
// (P6.39): its id when it has one.
inline std::string score_distributions_table(pugi::xml_node tree_node) {
  return tree_node.attribute("id")
             ? "Node " + detail::quoted_escaped(tree_node.attribute("id").value()) + " ScoreDistributions"
             : std::string("a Node's ScoreDistributions");
}

// Design item P6.40 (B110; decision (14w)): two Target elements describing
// one field, `fields[k]` the field the k-th Target names (Target@field; one
// without field names the model's single target MiningField when that is a
// DataField, else the empty name: InternalModel::get_target). Targets.html:
// "The same field can have different target specifications in different
// models", one in each.
inline std::optional<EntryTwice> targets_of_one_field(const std::vector<std::string_view>& fields) {
  for (std::size_t j = 1; j < fields.size(); j++)
    for (std::size_t i = 0; i < j; i++)
      if (fields[i] == fields[j])
        return EntryTwice{j, entry_twice_message("Targets: Targets " + std::to_string(i + 1) + " and " +
                                                     std::to_string(j + 1),
                                                 "field", fields[i], fields[j], "",
                                                 "Targets.html: \"The same field can have different target "
                                                 "specifications in different models\"",
                                                 "one Target per field: P6.40")};
  return std::nullopt;
}

// The key a document text of a field of engine type `type` is looked up by
// (core/compare.h ContainerKey of Value::document(text, type)): a string its
// text (one pool id per text), a number or boolean the double it reads as
// (lexical::parse_double for an integer or double, the XSD float reading
// for a float, the XSD boolean 1 or 0), nullopt for a text that is no value
// of the type (Value::document's load error, raised before).
struct ValueKey {
  bool is_text = false;
  std::string_view text;
  double number = 0;
};
inline std::optional<ValueKey> value_key(std::string_view text, const TypeId type) {
  switch (type) {
    case TypeId::String:
      return ValueKey{true, text, 0};
    case TypeId::Boolean: {
      bool b = false;
      if (!lexical::parse_boolean(text, b)) return std::nullopt;
      return ValueKey{false, {}, b ? 1.0 : 0.0};
    }
    case TypeId::Float: {
      float f = 0;
      if (!types::detail::read_float(text, f)) return std::nullopt;
      return ValueKey{false, {}, static_cast<double>(f)};
    }
    case TypeId::Integer:
    case TypeId::Double: {
      double d = 0;
      if (!lexical::parse_double(text, d)) return std::nullopt;
      return ValueKey{false, {}, d};
    }
    default:
      return std::nullopt;
  }
}

// One entry per value of a field (P6.40, D88: CategoricalPredictors of one
// name; P6.34, D82: the PairCounts of a BayesInput): the entries are added
// in document order; add() gives the index of the earlier entry of the
// same key (value_key; NaN one value, decided 2026-11-20 after P6.7 (a);
// 0 and -0 one), or nullopt. A text that is no value of the type has no key
// and is never a duplicate. The texts must outlive the object.
class OneEntryPerValue {
 public:
  explicit OneEntryPerValue(const TypeId type) : type_(type) {}
  std::optional<std::size_t> add(std::string_view text) {
    const std::size_t at = count_++;
    const auto key = value_key(text, type_);
    if (!key) return std::nullopt;
    if (key->is_text) {
      const auto [it, inserted] = texts_.emplace(key->text, at);
      return inserted ? std::nullopt : std::optional<std::size_t>(it->second);
    }
    if (std::isnan(key->number)) {
      if (nan_) return nan_;
      nan_ = at;
      return std::nullopt;
    }
    const auto [it, inserted] = numbers_.emplace(key->number == 0 ? 0.0 : key->number, at);
    return inserted ? std::nullopt : std::optional<std::size_t>(it->second);
  }

 private:
  TypeId type_;
  std::size_t count_ = 0;
  std::optional<std::size_t> nan_;
  std::unordered_map<std::string_view, std::size_t> texts_;
  std::unordered_map<double, std::size_t> numbers_;
};

// Design item P6.40 (B109; decision (14w), D88): the message of two
// CategoricalPredictors of one name and value, the i-th and j-th (from 0)
// of the field `name` in the `table`-th RegressionTable (from 1).
inline std::string categorical_predictor_twice_message(std::size_t table, std::size_t i, std::size_t j,
                                                       std::string_view name, std::string_view first,
                                                       std::string_view second) {
  return entry_twice_message(
      "RegressionModel: RegressionTable " + std::to_string(table) + " CategoricalPredictors " + std::to_string(i + 1) +
          " and " + std::to_string(j + 1) + " of field " + detail::quoted_escaped(name),
      "value", first, second, "",
      "Regression.html: \"it must not have multiple CategoricalPredictors with the same pair of name and value\"",
      "one entry per value: P6.40, D88");
}

// Design items P6.37 (B103, D83) and P6.39 (B106, D84): one PCell per
// location of a GeneralRegressionModel's ParamMatrix. GeneralRegression.html,
// PCell: "The optional targetCategory and required parameterName attributes
// determine the cell's location in the Parameter matrix"; ParamMatrix: "a
// PCell element for each parameter and target category". The cells are
// added in document order with their parameterName, their targetCategory
// as the model reads it (`written`, empty: none, a shared beta) and its
// class identity (`identity`: class_label_text for a classification model
// of a non-string target, else the text); add() gives the load error's
// message when the cell's location already has one.
class OnePCellPerLocation {
 public:
  std::optional<std::string> add(const std::string& param, const std::string& written, const std::string& identity) {
    const auto seen = written_of_[param].emplace(identity, written);
    if (seen.second) return std::nullopt;
    if (seen.first->second == written)
      return "GeneralRegressionModel: PCells of parameter " + detail::quoted_escaped(param) +
             (written.empty() ? std::string(" without targetCategory twice")
                              : " name class " + detail::quoted_escaped(written) + " twice") +
             " (GeneralRegression.html, PCell: \"The optional targetCategory and required parameterName attributes "
             "determine the cell's location in the Parameter matrix\"; one entry per class: P6.39, D84)";
    return "GeneralRegressionModel: PCell targetCategory " + detail::quoted_escaped(written) + " and " +
           detail::quoted_escaped(seen.first->second) + " of parameter " + detail::quoted_escaped(param) +
           " are one class of the target (XML Schema 1.1 Part 2 §3.3.5: \"0 = -0 ... equivalent for purposes of "
           "enumerations\"; GeneralRegression.html: a PCell \"for each parameter and target category\"; P6.37, "
           "D83)";
  }

 private:
  std::unordered_map<std::string, std::unordered_map<std::string, std::string>> written_of_;
};

// Design item P6.40 (B108; decision (14w), D87): the classes of a
// SupportVectorMachineModel's machines, `target[k]` and `alternate[k]` the
// k-th machine's targetCategory and alternateTargetCategory as the model
// reads them (after alternateBinaryTargetCategory and the DataDictionary's
// alternate are filled in; empty: none), compared in the type `type` of the
// model's target (MiningSchema::target), `name` its name. A machine that
// votes by its threshold (one-against-one, or a single machine:
// `by_threshold`) separates two classes: SupportVectorMachine.html, "each
// SVM is trained on data from two classes. The first class is represented
// by the targetCategory attribute and the second class by the
// alternateTargetCategory attribute"; one-against-all has one machine per
// class: "for n classes, there are exactly n SupportVectorMachine elements".
inline std::optional<EntryTwice> svm_machine_classes_twice(const std::vector<std::string_view>& target,
                                                           const std::vector<std::string_view>& alternate,
                                                           const bool by_threshold,
                                                           const std::optional<TypeId> type, std::string_view name) {
  const std::string of = " of target " + detail::quoted_escaped(name);
  if (by_threshold) {
    for (std::size_t i = 0; i < target.size(); i++)
      if (!target[i].empty() && !alternate[i].empty() && same_class_value(target[i], alternate[i], type))
        return EntryTwice{
            i, entry_twice_message("SupportVectorMachineModel: SupportVectorMachine " + std::to_string(i + 1) +
                                       "'s targetCategory and alternateTargetCategory",
                                   "class", target[i], alternate[i], of,
                                   "SupportVectorMachine.html: \"each SVM is trained on data from two classes. The "
                                   "first class is represented by the targetCategory attribute and the second class "
                                   "by the alternateTargetCategory attribute\"",
                                   "two classes per machine: P6.40, D87")};
    return std::nullopt;
  }
  for (std::size_t j = 1; j < target.size(); j++)
    for (std::size_t i = 0; i < j; i++)
      if (!target[i].empty() && !target[j].empty() && same_class_value(target[i], target[j], type))
        return EntryTwice{j, entry_twice_message("SupportVectorMachineModel: SupportVectorMachines " +
                                                     std::to_string(i + 1) + " and " + std::to_string(j + 1),
                                                 "class", target[i], target[j], of,
                                                 "SupportVectorMachine.html, one-against-all: \"In this method, for "
                                                 "n classes, there are exactly n SupportVectorMachine elements\"",
                                                 "one machine per class: P6.40, D87")};
  return std::nullopt;
}

// Design item P6.28 (D69): a machine whose targetCategory and
// alternateTargetCategory (written `target`, `alternate`, the latter
// present: `has_alternate`) differ but read as one class (`read_target`,
// `read_alternate`). The message of the machine's element `element`.
inline std::optional<std::string> svm_machine_classes_merged(std::string_view element, std::string_view target,
                                                             std::string_view alternate, const bool has_alternate,
                                                             std::string_view read_target,
                                                             std::string_view read_alternate) {
  if (read_target == read_alternate && has_alternate && target != alternate)
    return merged_target_classes_message(element, target, alternate,
                                         "a SupportVectorMachine's targetCategory and alternateTargetCategory");
  return std::nullopt;
}

// Design item P6.39 (B106, D84; P6.28): the NeuralOutputs of a
// NeuralNetwork whose NormDiscrete values name a class twice. `outputs` are
// the NeuralOutputs with a NormDiscrete the model decodes, in document
// order: `target` the position of the target they decode among the model's
// target MiningFields (0 the model's target; neural_output_target),
// `field` the field their NormDiscrete reaches (neural_output_reads: its
// NormDiscrete@field, an alias of a DerivedField followed, P6.68, so a
// NormDiscrete of an alias d of y and one of y of one value name one class
// of y twice), `written` the value as written and
// `read` as the model reads it (target_category_text by that target).
// `names[k]` is the k-th target's name. `type_of(field)` gives the type a
// field group is compared by (the model's target's, else the
// DataField's, else string). Two rules, in the engine's order: two values
// of one target written differently that read as one (P6.28; the model's
// target first, then each other), then one class twice within one
// field (P6.39). NeuralNetwork.html: "the scoring procedure
// must apply the inverse of the normalization in order to map the neuron
// activation to a value in the original domain".
struct NeuralOutputClass {
  std::size_t target = 0;
  std::string_view field;
  std::string_view written;
  std::string_view read;
};
template <typename TypeOf>
inline std::optional<EntryTwice> neural_outputs_twice(const std::vector<NeuralOutputClass>& outputs,
                                                      const std::vector<std::string>& names, TypeOf type_of) {
  for (std::size_t k = 0; k < names.size(); k++) {
    std::vector<std::size_t> of;
    for (std::size_t i = 0; i < outputs.size(); i++)
      if (outputs[i].target == k) of.push_back(i);
    const auto written = [&](std::size_t i) { return outputs[of[i]].written; };
    const auto read = [&](std::size_t i) { return outputs[of[i]].read; };
    bool blanks = false;
    for (std::size_t i = 0; i < of.size() && !blanks; i++) blanks = lexical::has_trailing_blank(written(i));
    if (!blanks) continue;
    if (auto twice = merged_classes_twice(
            of.size(), written, read, [](std::size_t, std::size_t) { return true; }, "NormDiscrete",
            k == 0 ? std::string("the NeuralOutputs")
                   : "the NeuralOutputs of target " + detail::quoted_escaped(names[k]))) {
      twice->later = of[twice->later];
      return twice;
    }
  }
  for (std::size_t first = 0; first < outputs.size(); first++) {
    const std::string_view field = outputs[first].field;
    bool seen = false;
    for (std::size_t k = 0; k < first && !seen; k++) seen = outputs[k].field == field;
    if (seen) continue;
    std::vector<std::size_t> group;
    for (std::size_t i = 0; i < outputs.size(); i++)
      if (outputs[i].field == field) group.push_back(i);
    if (group.size() < 2) continue;
    if (auto twice = classes_twice(
            group.size(), [&](std::size_t i) { return outputs[group[i]].read; }, type_of(field), "NeuralNetwork",
            [&] { return "NeuralOutputs of field " + detail::quoted_escaped(field); },
            "NeuralNetwork.html: \"the scoring procedure must apply the inverse of the normalization in order to "
            "map the neuron activation to a value in the original domain\", and the inverse of two NormDiscrete "
            "outputs of one value of one target field maps two activations onto one class")) {
      twice->later = group[twice->later];
      return twice;
    }
  }
  return std::nullopt;
}

// Design item P6.50: the targets of the MiningModel `mining_model` that the
// segment model `segment_model` predicts, ONE definition, read by the engine
// (EnsembleModel::bind_segment_targets, MultipleModelMethod::as_targets).
// Entry j is the position, among the MiningModel's
// target MiningFields (target_field_names), of the segment's j-th target
// MiningField (entry 0 the segment's model target, also for a segment
// without one), or -1 when it is none of them:
//  - each target of the segment (its model target, a NeuralNetwork's or a
//    nested MiningModel's later ones) counts as the MiningModel's target it
//    names; a name match always wins;
//  - the segment's model target, when it names no target of the MiningModel
//    (a segment without a target MiningField, a field the MiningModel does
//    not list as a target), counts as the MiningModel's target, position 0,
//    as every segment's prediction did before P6.50 (MultipleModels.html
//    selectFirst: "Simply use the first model for which the predicate in the
//    Segment evaluates to true"; modelChain: "The results provided from a
//    modelChain MiningModel are the results from the last Segment
//    executed"), but only when no target of the segment names the
//    MiningModel's target: a segment with targets w, y under a MiningModel
//    with targets y, z gives y its y prediction, and w none (-1);
//  - every other target of the segment is -1, not exposed.
// The MiningModel's targets are its own target MiningFields (P6.48:
// Model::target_names()): FieldScope.html, "Within a model element, all data
// must flow in through its MiningSchema"; a segment's target the
// MiningModel's MiningSchema does not list as a target is not one of its
// targets (JPMML 1.7.7 reports every segment's target field as a field of
// the result, D105).
inline std::vector<std::ptrdiff_t> segment_target_positions(pugi::xml_node mining_model,
                                                            pugi::xml_node segment_model) {
  const std::vector<std::string> own = target_field_names(mining_model);
  const std::vector<std::string> predicted = target_field_names(segment_model);
  const auto position_of = [&own](const std::string& name) -> std::ptrdiff_t {
    for (std::size_t k = 0; k < own.size(); k++)
      if (own[k] == name) return static_cast<std::ptrdiff_t>(k);
    return -1;
  };
  if (predicted.empty()) return {0};
  std::vector<std::ptrdiff_t> positions(predicted.size(), -1);
  bool names_own_target = false;  // a target of the segment names the MiningModel's target
  for (std::size_t j = 0; j < predicted.size(); j++) {
    const std::ptrdiff_t p = position_of(predicted[j]);
    if (p < 0 || std::find(positions.begin(), positions.end(), p) != positions.end()) continue;
    positions[j] = p;
    names_own_target = names_own_target || p == 0;
  }
  if (positions[0] < 0 && !names_own_target) positions[0] = 0;
  return positions;
}

// Whether an OutputField of feature `feature` reads a prediction, so that
// its targetField decides whose: every feature but transformedValue and
// decision, which compute their EXPRESSION (Output.html: "For this result
// feature, OutputField must contain an EXPRESSION").
inline bool feature_reads_prediction(std::string_view feature) {
  return feature != "transformedValue" && feature != "decision";
}

// The target an OutputField is about. Output.html: "If present, the attribute
// targetField must refer either to a MiningField of usage type target or a
// field described in Targets element"; "targetField is a required attribute
// in case the model has multiple target fields"; its example, "The values for
// P_responseYes are determined as the probability that the target field, with
// name response has the value YES". So:
//  - targetField naming the k-th target MiningField: that target (position k;
//    0 is the model's target);
//  - no targetField: the model's target (position 0); in a model with several
//    target MiningFields that is the choice the spec leaves to the document,
//    a warning (W-OUTPUT-TARGET-IMPLICIT; decision (19b)(4); JPMML 1.7.7
//    refuses the record, "Expected 1 target field, got 2 target fields");
//  - targetField naming the field the applied Target describes in a model
//    without a target MiningField (P6.42 (16c), the model's target there):
//    the model's target;
//  - targetField naming any other field the binder accepts (a field
//    described in a Target that is not applied, W-TARGET-IGNORED): the model
//    does not predict it; the OutputField reads the model's target, as before
//    P6.48 (W-OUTPUT-TARGET-UNPREDICTED, D94; JPMML 1.7.7 fails the record,
//    'The value for field "x" is not defined'). A name the binder does not
//    accept stays E-SCOPE-UNRESOLVED.
// An OutputField of transformedValue or decision reads no prediction and is
// position 0, Named, whatever its targetField.
struct OutputTarget {
  enum class Kind : std::uint8_t { Named, Implicit, ImplicitAmongSeveral, Unpredicted };
  std::size_t position = 0;
  Kind kind = Kind::Implicit;
  std::string_view name;  // the target MiningField's name; empty: the model's target, unnamed
};

inline OutputTarget output_field_target(pugi::xml_node model, pugi::xml_node output_field) {
  const std::vector<pugi::xml_node> targets = target_mining_fields(model.child("MiningSchema"));
  OutputTarget result;
  if (!targets.empty()) result.name = targets.front().attribute("name").value();
  const pugi::xml_attribute feature = output_field.attribute("feature");
  if (feature && !feature_reads_prediction(feature.value())) {
    result.kind = OutputTarget::Kind::Named;
    return result;
  }
  const pugi::xml_attribute target_field = output_field.attribute("targetField");
  if (!target_field) {
    result.kind = targets.size() > 1 ? OutputTarget::Kind::ImplicitAmongSeveral : OutputTarget::Kind::Implicit;
    return result;
  }
  const std::string_view named = target_field.value();
  for (std::size_t k = 0; k < targets.size(); k++)
    if (named == targets[k].attribute("name").value()) {
      result.position = k;
      result.name = targets[k].attribute("name").value();
      result.kind = OutputTarget::Kind::Named;
      return result;
    }
  if (targets.empty())
    if (const pugi::xml_node applied = applied_target(model);
        applied && applied.attribute("field") && named == applied.attribute("field").value()) {
      result.kind = OutputTarget::Kind::Named;
      return result;
    }
  result.kind = OutputTarget::Kind::Unpredicted;
  return result;
}

class Binder {
 public:
  // Report: every element is bound (test/bind_report.cc, §3.7). Load: the
  // binder the engine runs on every document (P2.1, core/modelbuilder.h):
  // the scope tree, every declaration (two-phase, §3.5) and the bodies of the
  // DerivedFields and OutputFields, but not the model bodies (trees, tables,
  // predicates). A model body's names are resolved when the engine builds it,
  // through lookup() (bind/load_scope.h); binding all of them here as well
  // cost 25-56% of the load time of every benchmark model.
  enum class Mode : std::uint8_t { Report, Load };

  // Parses `text` and binds it. Every defect is in diagnostics().
  explicit Binder(std::string_view text) {
    // P6.49: the document as the engine reads it (core/modelbuilder.h): its
    // PMML elements without their namespace prefix, its foreign elements
    // outside an Extension removed (utils/xml_namespace.h). The normalized
    // text keeps every line end where it was, so lines are the document's.
    {
      pugi::xml_document first;
      if (first.load_buffer(text.data(), text.size(), pugi::parse_default | pugi::parse_ws_pcdata_single)) {
        xml::Namespaces namespaces = xml::normalize_namespaces(text, first.document_element().name());
        if (!namespaces.error.empty()) {
          add(Severity::Error, code::kXml, nullptr, pugi::xml_node(), namespaces.error, 1);
          return;
        }
        for (xml::NamespaceNote& note : namespaces.notes)
          add(Severity::Warning,
              note.kind == xml::NamespaceNote::Kind::Foreign ? code::kElementForeign : code::kNamespaceNotPmml, nullptr,
              pugi::xml_node(), std::move(note.message), note.line);
        if (namespaces.changed) {
          normalized_ = std::move(namespaces.text);
          text = std::string_view(normalized_.data(), normalized_.size());
        }
      }
    }
    for (std::size_t i = 0; i < text.size(); i++)
      if (text[i] == '\n') newlines_.push_back(i);
    newlines_ready_ = true;
    // pugixml's default drops whitespace-only PCDATA, which would make
    // <Constant dataType="double"> </Constant> read as empty content (a
    // missing value) when its xs:string content is " " (bind_constant). The
    // binder keeps a lone blanks-only text child; blanks between elements
    // (which have siblings) are still dropped. The engine's reader
    // (core/modelbuilder.h) keeps the default; P2 aligns it.
    const pugi::xml_parse_result parsed =
        doc_.load_buffer(text.data(), text.size(), pugi::parse_default | pugi::parse_ws_pcdata_single);
    if (!parsed) {
      add(Severity::Error, code::kXml, nullptr, pugi::xml_node(),
          std::string("the document is not well-formed XML: ") + parsed.description(),
          line_of_offset(static_cast<std::size_t>(parsed.offset)));
      return;
    }
    const pugi::xml_node pmml = doc_.child("PMML");
    if (!pmml) {
      add(Severity::Error, code::kXml, nullptr, pugi::xml_node(), "the document has no PMML element", 0);
      return;
    }
    texts_ = std::make_unique<xml::TextContent>(text, doc_);
    const xml::TextContent::Active reading(*texts_);
    bind_pmml(pmml);
  }

  // Binds `pmml`, a PMML element the engine already parsed from `text` (with
  // pugixml's default flags, so a blanks-only Constant reads as empty there;
  // P2.3 aligns the reader). `text` must outlive the Binder: lines are
  // counted in it only when a diagnostic needs one.
  Binder(pugi::xml_node pmml, std::string_view text, Mode mode) : mode_(mode), text_(text) {
    if (!pmml) {
      add(Severity::Error, code::kXml, nullptr, pugi::xml_node(), "the document has no PMML element", 0);
      return;
    }
    texts_ = std::make_unique<xml::TextContent>(text, pmml);
    const xml::TextContent::Active reading(*texts_);
    bind_pmml(pmml);
  }

  Binder(const Binder&) = delete;
  Binder& operator=(const Binder&) = delete;

  const Diagnostics& diagnostics() const { return diags_; }
  const FrameLayout& layout() const { return layout_; }
  const std::deque<Scope>& scopes() const { return scopes_; }
  const std::vector<ModelBinding>& models() const { return models_; }
  const xml::TextContent* text_content() const { return texts_.get(); }

  // §3.2 for the engine (P2.1): the binding `name` refers to from `from` (a
  // node of the bound document), by the rules of resolve() but without
  // diagnostics, or nullptr when it resolves nowhere. The context is read
  // from the ancestors of `from`: the nearest model element is the model
  // scope M, and an Output element on the way puts the reference inside M's
  // Output (step 1); a TransformationDictionary on the way, or no model
  // element at all, means the TD definitions' scope. A modelChain's outputs
  // are those of the segments before the one the reference is in, as
  // resolve() sees them while it binds the segments in order (FieldScope.html:
  // "All other fields in PMML must be defined before they are referenced").
  const Binding* lookup(pugi::xml_node from, std::string_view name) const { return lookup(from, name, nullptr); }

  // Design item P6.6b: the binding through which the reference `name` from
  // `from`, in a TransformationDictionary DerivedField, reads its input when
  // the model element `model` evaluates that DerivedField: the model's
  // MiningField of the DataField the reference names (MiningSchema.html,
  // optype: "The attribute value overrides the corresponding value in the
  // DataField"; FieldScope.html: a TD DerivedField instantiated inside a
  // model element references "MiningFields from the MiningSchema of that
  // model element"), else lookup()'s binding: the DataField itself when the
  // model has no MiningField of it (nothing overrides its optype there) or
  // `model` is empty (the TD's own scope), and what the reference names when
  // it is no DataField (a DerivedField's value is no input).
  // Design item P6.22, decision (10m): whether the field `name` that the
  // reference at `from`, in a TransformationDictionary DerivedField, reads is
  // categorical when the model element `model` (bound) evaluates that
  // DerivedField: a LocalTransformations DerivedField of the name in the
  // model's dictionary (its own, or of a MiningModel it is a segment of),
  // which the engine computes into the name's slot whether or not it shadows
  // a TD DerivedField or a MiningField, by its declared optype; else
  // view_of's binding (a DataField through the model's MiningField, a TD
  // DerivedField by its own optype).
  bool categorical_in_view(pugi::xml_node from, std::string_view name, pugi::xml_node model) const {
    const auto it = element_scopes_.find(model.internal_object());
    if (it == element_scopes_.end())
      throw std::logic_error(std::string("Binder::categorical_in_view: model element ") + model.name() +
                             " was not bound");
    return categorical_in_view(*it->second, from, name);
  }

  const Binding* view_of(pugi::xml_node from, std::string_view name, pugi::xml_node model) const {
    const Binding* b = lookup(from, name);
    if (!b || !model || b->origin != Origin::DataField) return b;
    const Binding* m = lookup(model, name);
    if (!m) return b;
    const Binding* root = m;
    while (root->source) root = root->source;
    return root == b ? m : b;
  }

  // Design item P6.6b: the binding the MiningField `name` of the model
  // element `model` holds (in Load mode a pass-through holds its source's),
  // or nullptr when the model has no MiningField of that name. The model
  // element must have been bound.
  const Scope& bound_scope(pugi::xml_node model, const char* who) const {
    const auto it = element_scopes_.find(model.internal_object());
    if (it == element_scopes_.end())
      throw std::logic_error(std::string("Binder::") + who + ": model element " + model.name() + " was not bound");
    return *it->second;
  }
  const Binding* mining_binding(pugi::xml_node model, std::string_view name) const {
    const auto it = element_scopes_.find(model.internal_object());
    if (it == element_scopes_.end())
      throw std::logic_error(std::string("Binder::mining_binding: model element ") + model.name() + " was not bound");
    const auto m = it->second->mining.find(name);
    return m == it->second->mining.end() ? nullptr : m->second;
  }

  // Design item P6.42 (D90): the binder's answers for the model element
  // `model` (bound): its target, and the Target applied to its prediction
  // (an empty node: none). The engine checks that they are its own
  // (InternalModel::get_target).
  const Binding* model_target(pugi::xml_node model) const { return bound_scope(model, "model_target").target; }
  pugi::xml_node applied_target_of(pugi::xml_node model) const {
    bound_scope(model, "applied_target_of");
    const auto it = applied_targets_.find(model.internal_object());
    return it == applied_targets_.end() ? pugi::xml_node() : it->second;
  }

  // Design item P6.46 (D95): whether the NeuralNetwork `model` predicts its
  // target MiningField `name`, one after the first: decoded from its
  // NeuralOutputs with its own Target (check_neural_targets). The engine
  // reads it (NeuralNetworkModel::parse_neural_outputs).
  bool neural_predicts(pugi::xml_node model, std::string_view name) const {
    if (std::string_view(model.name()) != "NeuralNetwork") return false;
    const std::vector<pugi::xml_node> targets = target_mining_fields(model.child("MiningSchema"));
    bool listed = false;
    for (std::size_t k = 1; k < targets.size() && !listed; k++) listed = name == targets[k].attribute("name").value();
    if (!listed) return false;
    const auto it = neural_withheld_.find(model.internal_object());
    return it == neural_withheld_.end() || std::find(it->second.begin(), it->second.end(), name) == it->second.end();
  }

  // Design item P6.57 (decision (23c)): whether the MiningModel `model`'s
  // own Target of its target MiningField `name`, one after the first,
  // applies to that target's prediction (bind_targets): there is a Target
  // naming it (neural_target_of: the first). The engine reads it
  // (EnsembleModel::bind_other_targets) with the Target constructor that
  // reads the model target's (core/target.h), so a Target of it the
  // constructor refuses (an attribute not of its XSD type, two TargetValues
  // of one class, two texts that read as one class) is the load error the
  // model target's Target gives in the same case (design item P6.59,
  // decisions (24c) and (24d); P6.57 left it unapplied, W-TARGET-IGNORED).
  bool other_target_applies(pugi::xml_node model, std::string_view name) const {
    if (std::string_view(model.name()) != "MiningModel" || !neural_target_of(model, name)) return false;
    const std::vector<pugi::xml_node> targets = target_mining_fields(model.child("MiningSchema"));
    for (std::size_t k = 1; k < targets.size(); k++)
      if (name == targets[k].attribute("name").value()) return true;
    return false;
  }

  // Design item P6.28: the target whose class an OutputField's value names
  // (feature probability or residual): its targetField's MiningField, else
  // the model's (target_of). P6.48: by output_field_target, the engine's
  // definition too, so a targetField naming a field the model does not
  // predict (W-OUTPUT-TARGET-UNPREDICTED) is the model's target, whose
  // prediction the engine reads for it.
  const Binding* output_target(pugi::xml_node output_field) const {
    if (output_field_target(output_field.parent().parent(), output_field).kind == OutputTarget::Kind::Unpredicted)
      return target_of(output_field);
    return target_of(output_field, output_field.attribute("targetField").value());
  }

  // Design item P6.28: the target whose classes a document text at `from`
  // names, or nullptr. `field` empty: the target of the model element `from`
  // is in (Scope::target: the Targets' field, else its first target
  // MiningField), or for a model without one (a segment whose MiningSchema
  // lists no target) its enclosing model's, which it predicts
  // (MultipleModels.html); else the MiningField `field` of that model (an
  // OutputField's targetField, a Target's field).
  const Binding* target_of(pugi::xml_node from, std::string_view field = {}) const {
    for (pugi::xml_node n = from; n && n.type() == pugi::node_element; n = n.parent()) {
      const auto it = element_scopes_.find(n.internal_object());
      if (it == element_scopes_.end()) continue;
      const Scope* m = it->second;
      if (!field.empty()) {
        const auto mf = m->mining.find(field);
        return mf == m->mining.end() ? lookup(from, field) : mf->second;
      }
      for (; m && m->kind == Scope::Kind::Model; m = m->enclosing)
        if (m->target) return m->target;
      return nullptr;
    }
    return nullptr;
  }

  // The static type of the value the engine reads for `name` from `from`
  // (load_scope.h expression_type): the type of lookup()'s binding, except
  // where, before it in lookup()'s order, the model has a LocalTransformations
  // DerivedField (or, from inside its Output, an OutputField) of that name
  // that the binder did not declare because the name is already a MiningField
  // or a TransformationDictionary DerivedField (shadow_warning). The engine
  // computes that field into the name's slot all the same, so its value is
  // what is read, and its dataType is its type, as the re-walk before P2.4
  // gave it (LocalTransformations, then Output, then the
  // TransformationDictionary, at the nearest enclosing model). nullopt: no
  // binding, or one of unknown type.
  //
  // A TransformationDictionary reference to a field whose slot a MiningField
  // widens (§3.4, N3, D22, W-SLOT-WIDENED) has the widened type, double
  // (design commit P4.7, As built). FieldScope.html: "When they are
  // instantiated inside a model element, DerivedFields from the
  // TransformationDictionary can only reference: MiningFields from the
  // MiningSchema of that model element", so what the reference reads is the
  // model's MiningField, whose slot holds the replacement 2.5. lookup()
  // resolves it to the DataField, as the TD bodies are bound once, in the
  // document scope; and the engine builds them once for every model of the
  // document (InternalEvaluator), so their types, casts and kernels are fixed
  // once: the type is the least restrictive over every MiningField of the
  // document that reads the field, double when one of them widens it.
  StaticType value_type(pugi::xml_node from, std::string_view name) const {
    std::optional<StaticType> shadow;
    const Binding* b = lookup(from, name, &shadow);
    if (shadow) return *shadow;
    if (!b) return StaticType{};
    return read_type(*b, in_transformation_dictionary(from));
  }

  // The type a reference to `b` reads: its own, or for a reference from the
  // TransformationDictionary to a field a MiningField widens, the widened
  // one (value_type above; bind_fieldref in report mode, so that the
  // binder's checks of a TD body see what the engine computes).
  StaticType read_type(const Binding& b, bool from_transformation_dictionary) const {
    if (from_transformation_dictionary && !widened_sources_.empty() && widened_sources_.count(&b))
      return least_restrictive(b.type.type, TypeId::Double).type;
    return b.type.type;
  }

 private:
  // lookup(); with `shadow`, an undeclared shadowing field found on the way
  // (value_type) is put there and the result is nullptr.
  const Binding* lookup(pugi::xml_node from, std::string_view name, std::optional<StaticType>* shadow) const {
    if (!document_) return nullptr;
    // The context of every element walked is remembered (a direct-mapped
    // cache), so a predicate deep in a tree stops at its parent Node, whose
    // own predicate was resolved before it.
    constexpr std::size_t kMaxVisited = 64;
    const void* visited[kMaxVisited];
    std::size_t depth = 0;
    std::size_t output_depth = kMaxVisited;  // the depth of the Output element walked, if any
    std::size_t segment_depth = kMaxVisited;  // the depth of the modelChain Segment walked, if any
    std::uint32_t segment = kNoSegment;       // its position: M's chain outputs before it are visible
    const Scope* model = nullptr;
    bool outer_in_output = false;  // the context found above the walk is inside an Output
    for (pugi::xml_node n = from; n && n.type() == pugi::node_element; n = n.parent(), depth++) {
      const void* id = n.internal_object();
      const ContextEntry& cached = context_cache_[context_slot(id)];
      if (cached.node == id) {
        model = cached.model;
        outer_in_output = cached.in_output;
        if (segment == kNoSegment) segment = cached.chain_segment;
        break;
      }
      const std::string_view nn = n.name();
      if (detail::is_model_element(nn)) {
        if (const auto it = element_scopes_.find(id); it != element_scopes_.end()) {
          model = it->second;
          break;
        }
      }
      if (depth < kMaxVisited) visited[depth] = id;
      if (nn == "Output" && output_depth == kMaxVisited) output_depth = depth;
      if (nn == "Segment" && segment == kNoSegment && !chain_segments_.empty())
        if (const auto it = chain_segments_.find(id); it != chain_segments_.end()) {
          segment = it->second;
          segment_depth = depth;
        }
      if (nn == "TransformationDictionary") {
        depth++;
        break;
      }
    }
    for (std::size_t i = 0; i < depth && i < kMaxVisited; i++)
      context_cache_[context_slot(visited[i])] =
          ContextEntry{visited[i], model, outer_in_output || (output_depth != kMaxVisited && i <= output_depth),
                       segment_depth == kMaxVisited || i <= segment_depth ? segment : kNoSegment};
    const bool in_output = outer_in_output || output_depth != kMaxVisited;
    const auto find = [name](const NameMap& map) -> const Binding* {
      if (map.empty()) return nullptr;
      const auto it = map.find(name);
      return it == map.end() ? nullptr : it->second;
    };
    if (!model) {  // TransformationDictionary definitions
      if (const Binding* b = find(document_->td_fields)) return b;
      return find(document_->data_fields);
    }
    const auto find_shadow = [name, shadow](const std::vector<std::pair<std::string, StaticType>>& shadows) {
      if (!shadow) return false;
      for (const auto& [n, t] : shadows)
        if (n == name) {
          *shadow = t;
          return true;
        }
      return false;
    };
    // 1. M's OutputFields (only from inside M's Output)
    if (in_output) {
      if (const Binding* b = find(model->outputs)) return b;
      if (find_shadow(model->output_shadows)) return nullptr;
    }
    // 2. M's LocalTransformations
    if (const Binding* b = find(model->local)) return b;
    if (find_shadow(model->local_shadows)) return nullptr;
    // 3. TransformationDictionary DerivedFields, unless M has a MiningField
    // of that name; 4. M's MiningFields
    const Binding* mining = find(model->mining);
    if (!mining)
      if (const Binding* b = find(document_->td_fields)) return b;
    if (mining) return mining;
    // modelChain outputs of the segments before the reference's
    if (const Binding* b = chain_output(*model, name, segment)) return b;
    // 5. Q3: an implicit pass-through from an enclosing scope (W-SCOPE-IMPLICIT)
    for (const Scope *inner = model, *s = model->enclosing; s; inner = s, s = s->enclosing) {
      if (s->kind == Scope::Kind::Document) {
        if (const Binding* b = find(s->data_fields)) return b;
        continue;
      }
      if (const Binding* b = find(s->local)) return b;
      if (find_shadow(s->local_shadows)) return nullptr;
      if (const Binding* b = find(s->mining)) return b;
      if (const Binding* b = chain_output(*s, name, inner->chain_position)) return b;
    }
    return nullptr;
  }

 public:

  // The label of the model scope `from` is in ("" outside any model), for
  // messages.
  std::string scope_label(pugi::xml_node from) const {
    for (pugi::xml_node n = from; n && n.type() == pugi::node_element; n = n.parent())
      if (const auto it = element_scopes_.find(n.internal_object()); it != element_scopes_.end())
        return label_of(*it->second);
    return {};
  }

  // The binding of `name` declared in the scope labelled `scope_label` ("" is
  // the document scope), or nullptr. For tests and the report.
  const Binding* find(std::string_view scope_label, std::string_view name) const {
    for (const Scope& s : scopes_) {
      if (s.label != scope_label) continue;
      for (const auto* map : {&s.data_fields, &s.td_fields, &s.mining, &s.local, &s.chain_outputs, &s.outputs}) {
        const auto it = map->find(std::string(name));
        if (it != map->end()) return it->second;
      }
    }
    return nullptr;
  }

 private:
  // ---------------------------------------------------------------- context
  struct Ctx {
    Scope* model = nullptr;          // nullptr: TransformationDictionary definitions
    bool in_output = false;          // inside the model's Output
    Binding* current = nullptr;      // the declaration whose expression is bound
    bool transformed_value = false;  // current is an OutputField with feature="transformedValue"
    StaticType enclosing;            // the nearest enclosing declared type (D21)
    // Where the diagnostics of this context are: an element (described only
    // when a diagnostic needs it: describing every MiningField of a forest
    // was most of the load-mode binder's time) or a text.
    pugi::xml_node where_node;
    std::string where_text;
    void set_where(pugi::xml_node n) {
      where_node = n;
      where_text.clear();
    }
    void set_where(std::string text) {
      where_node = pugi::xml_node();
      where_text = std::move(text);
    }
    std::string where() const { return where_node ? describe(where_node) : where_text; }
  };

  struct Typed {
    StaticType type;
    const Binding* field = nullptr;  // the expression is a FieldRef to this field
  };

  Mode mode_ = Mode::Report;
  pugi::xml_document doc_;
  std::string_view text_;  // Load mode: the engine's text, for line numbers
  // Report mode: the normalized document (P6.49), when it differs from the
  // text given; doc_ and texts_ read it.
  std::vector<char> normalized_;
  // The text content of the bound document's elements (P6.20, B72), current
  // while it is bound and while the engine builds the model
  // (LoadScope::Active); null when there is no PMML element.
  std::unique_ptr<xml::TextContent> texts_;
  mutable std::vector<std::size_t> newlines_;
  // The later Values of the orders report_ordinal_order_repeat reported (P6.65).
  std::unordered_set<const void*> reported_order_repeats_;
  mutable bool newlines_ready_ = false;
  // The scope of every model element (lookup()).
  std::unordered_map<const void*, const Scope*> element_scopes_;
  // P6.42: each model element's applied Target (bind_targets), for
  // applied_target_of.
  std::unordered_map<const void*, pugi::xml_node> applied_targets_;
  // P6.46: each NeuralNetwork's target MiningFields after the first that it
  // does not predict (check_neural_targets), for neural_predicts.
  std::unordered_map<const void*, std::vector<std::string>> neural_withheld_;
  // lookup()'s context of an element: its model scope (nullptr: the
  // TransformationDictionary definitions) and whether it is inside an Output.
  struct ContextEntry {
    const void* node = nullptr;
    const Scope* model = nullptr;
    bool in_output = false;
    std::uint32_t chain_segment = kNoSegment;  // inside Segment k of the model's modelChain
  };
  static constexpr std::uint32_t kNoSegment = UINT32_MAX;
  // The position of every Segment of a modelChain (lookup()).
  std::unordered_map<const void*, std::uint32_t> chain_segments_;
  // `chain`'s output `name` if it comes from a segment before position
  // `before` (kNoSegment: any segment, a reference outside the segments).
  const Binding* chain_output(const Scope& chain, std::string_view name, std::uint32_t before) const {
    if (chain.chain_outputs.empty()) return nullptr;
    const auto it = chain.chain_outputs.find(name);
    if (it == chain.chain_outputs.end()) return nullptr;
    return scopes_[it->second->scope].chain_position < before ? it->second : nullptr;
  }
  static constexpr std::size_t kContextCacheSize = 512;
  static std::size_t context_slot(const void* id) {
    return (reinterpret_cast<std::uintptr_t>(id) >> 5) & (kContextCacheSize - 1);
  }
  mutable std::array<ContextEntry, kContextCacheSize> context_cache_{};
  std::unique_ptr<types::StringPool> pool_ = std::make_unique<types::StringPool>();
  types::ParseContext parse_ctx_{pool_.get(), nullptr, nullptr};
  Diagnostics diags_;
  std::deque<Binding> bindings_;
  std::deque<Scope> scopes_;
  FrameLayout layout_;
  std::vector<ModelBinding> models_;
  Scope* document_ = nullptr;
  std::unordered_map<std::string, pugi::xml_node> user_functions_;
  // The document-level fields (a DataField, or a TransformationDictionary
  // DerivedField a sub-model's MiningField reads) whose slot a MiningField
  // widens, directly or through the MiningFields of enclosing models
  // (value_type).
  std::unordered_set<const Binding*> widened_sources_;
  // The DataField Values with trailing blanks already warned of
  // (W-CATEGORY-TRAILING-BLANKS, mining_category_blanks): once per Value, not
  // once per model that reads the field as a categorical string.
  std::unordered_set<const void*> blank_values_warned_;
  std::unordered_map<const Binding*, bool> blank_value_fields_;  // mining_category_blanks
  // TransformationDictionary values with trailing blanks compared with a
  // DataField (category_blanks), warned of after the models are bound.
  struct TdCategoryBlank {
    Ctx ctx;
    pugi::xml_node node;
    const Binding* field;
    std::string text;
    std::string what;
  };
  std::vector<TdCategoryBlank> td_category_blanks_;
  // P6.22, (10m): the TD orderings of a DataField check_order_operand deferred.
  struct TdOrdering {
    Ctx ctx;
    pugi::xml_node node;
    const Binding* field;
    std::string what;
  };
  std::vector<TdOrdering> td_orderings_;

  // The pre-pass that fills widened_sources_ (bind_pmml), run after the
  // DataDictionary and the TransformationDictionary's names are declared and
  // before any body is typed: every MiningField of every model (nested and
  // segment models included) that widens an integer slot, by the rules
  // bind_mining_schema warns with (W-SLOT-WIDENED: a replacement that
  // read_document_text reads AsDouble, an asExtremeValues bound that is not
  // integral), noted at the document-level field its name resolves to. The
  // resolution follows resolve() from the parent model's scope (FieldScope.
  // html: a sub-model's MiningSchema "can refer to any fields defined within
  // the parent model's scope"): a parent's LocalTransformations DerivedField
  // or an earlier chain segment's OutputField is no document-level field (a TD
  // reference cannot read it), a TD DerivedField the parent has no
  // MiningField of is that field, a parent's MiningField is its own source,
  // and a name in no enclosing model is the DataField (Q3). A malformed
  // attribute widens nothing here; bind_mining_schema reports it.
  void note_widened_sources(pugi::xml_node pmml) {
    std::vector<pugi::xml_node> frames;
    for (pugi::xml_node child : pmml.children())
      if (child.type() == pugi::node_element && detail::is_model_element(child.name()))
        note_widened_in_model(child, frames);
  }

  void note_widened_in_model(pugi::xml_node model, std::vector<pugi::xml_node>& frames) {
    frames.push_back(model);
    for (pugi::xml_node mf : model.child("MiningSchema").children("MiningField")) {
      // Only these attributes widen; the source is looked for after them.
      if (!mf.attribute("missingValueReplacement") && !mf.attribute("invalidValueReplacement") &&
          !mf.attribute("outliers"))
        continue;
      const auto name = attr(mf, "name");
      if (!name) continue;
      const Binding* source = widened_source_of(*name, frames.size() - 1, frames);
      if (source && source->type.type && mining_field_widens(mf, *source->type.type)) widened_sources_.insert(source);
    }
    for (pugi::xml_node c : model.children()) {
      if (c.type() != pugi::node_element) continue;
      if (detail::is_model_element(c.name())) note_widened_in_model(c, frames);
      if (std::string_view(c.name()) == "Segmentation")
        for (pugi::xml_node seg : c.children("Segment"))
          for (pugi::xml_node m : seg.children())
            if (m.type() == pugi::node_element && detail::is_model_element(m.name())) note_widened_in_model(m, frames);
    }
    frames.pop_back();
  }

  // The document-level binding a MiningField `name` of frames[level] reads,
  // or nullptr when it reads a model's own field.
  const Binding* widened_source_of(std::string_view name, std::size_t level,
                                   const std::vector<pugi::xml_node>& frames) const {
    const auto declares = [&name](pugi::xml_node model, const char* container, const char* element) {
      for (pugi::xml_node f : model.child(container).children(element))
        if (std::string_view(f.attribute("name").value()) == name) return true;
      return false;
    };
    const auto data_field = [this, &name]() -> const Binding* {
      const auto it = document_->data_fields.find(name);
      return it == document_->data_fields.end() ? nullptr : it->second;
    };
    if (level == 0) return data_field();
    const pugi::xml_node parent = frames[level - 1];
    if (declares(parent, "LocalTransformations", "DerivedField")) return nullptr;
    const bool parent_mining = declares(parent, "MiningSchema", "MiningField");
    if (!parent_mining)
      if (const auto it = document_->td_fields.find(name); it != document_->td_fields.end()) return it->second;
    if (parent_mining) return widened_source_of(name, level - 1, frames);
    // modelChain: an earlier segment's OutputField.
    const pugi::xml_node segmentation = parent.child("Segmentation");
    if (segmentation && std::string_view(segmentation.attribute("multipleModelMethod").value()) == "modelChain")
      for (pugi::xml_node seg = frames[level].parent().previous_sibling("Segment"); seg;
           seg = seg.previous_sibling("Segment"))
        for (pugi::xml_node m : seg.children())
          if (m.type() == pugi::node_element && detail::is_model_element(m.name()) &&
              declares(m, "Output", "OutputField"))
            return nullptr;
    // Q3: an enclosing model's field, else the DataField.
    for (std::size_t j = level - 1; j-- > 0;) {
      if (declares(frames[j], "LocalTransformations", "DerivedField")) return nullptr;
      if (declares(frames[j], "MiningSchema", "MiningField")) return widened_source_of(name, j, frames);
    }
    return data_field();
  }

  // bind_mining_schema's W-SLOT-WIDENED rules, without diagnostics.
  bool mining_field_widens(pugi::xml_node mf, TypeId field_type) {
    for (const char* rep : {"missingValueReplacement", "invalidValueReplacement"})
      if (const auto text = attr(mf, rep))
        if (read_document_text(field_type, *text, parse_ctx_).rule == TextRule::AsDouble) return true;
    if (field_type != TypeId::Integer || std::string_view(mf.attribute("outliers").value()) != "asExtremeValues")
      return false;
    for (const char* bound : {"lowValue", "highValue"})
      if (const auto text = attr(mf, bound)) {
        double d = 0;
        if (lexical::parse_double(*text, d) && std::trunc(d) != d) return true;
      }
    return false;
  }

  static bool in_transformation_dictionary(pugi::xml_node from) {
    for (pugi::xml_node p = from; p && p.type() == pugi::node_element; p = p.parent())
      if (std::strcmp(p.name(), "TransformationDictionary") == 0) return true;
    return false;
  }
  // U-ELEMENT, one per (scope, element name): count and first line.
  struct Unsupported {
    std::string element;
    std::size_t count;
    std::uint32_t line;
    std::string reason;
  };
  std::map<ScopeId, std::vector<Unsupported>> unsupported_;

  // ---------------------------------------------------------------- reporting
  std::uint32_t line_of_offset(std::size_t offset) const {
    if (!newlines_ready_) {
      for (const char* p = text_.data();
           (p = static_cast<const char*>(std::memchr(p, '\n', text_.size() - (p - text_.data())))) != nullptr; p++)
        newlines_.push_back(static_cast<std::size_t>(p - text_.data()));
      newlines_ready_ = true;
    }
    return static_cast<std::uint32_t>(std::upper_bound(newlines_.begin(), newlines_.end(), offset) - newlines_.begin() +
                                      1);
  }
  std::uint32_t line_of(pugi::xml_node node) const {
    const std::ptrdiff_t offset = node ? node.offset_debug() : -1;
    return offset < 0 ? 0 : line_of_offset(static_cast<std::size_t>(offset));
  }

  void add(Severity severity, std::string_view code, const Scope* model, pugi::xml_node node, std::string message,
           std::uint32_t line = 0) {
    // Load mode counts lines for errors only: warnings are not shown until the
    // diagnostics API (Q9, P9), and counting needs a pass over the text.
    if (!line && (mode_ == Mode::Report || severity == Severity::Error)) line = line_of(node);
    diags_.add(severity, code, std::move(message), model ? label_of(*model) : std::string(), line);
  }
  void error(std::string_view code, const Ctx& ctx, pugi::xml_node node, const std::string& message) {
    add(Severity::Error, code, ctx.model, node, located(ctx, node, message));
  }
  void warning(std::string_view code, const Ctx& ctx, pugi::xml_node node, const std::string& message) {
    add(Severity::Warning, code, ctx.model, node, located(ctx, node, message));
  }
  void unsupported(std::string_view code, const Ctx& ctx, pugi::xml_node node, const std::string& message) {
    add(Severity::Unsupported, code, ctx.model, node, located(ctx, node, message));
  }

  // "<element> in <where>: <message>"
  static std::string located(const Ctx& ctx, pugi::xml_node node, const std::string& message) {
    std::string s = describe(node);
    const std::string where = ctx.where();
    if (!where.empty() && s != where) s += " in " + where;
    return s + ": " + message;
  }

  static std::string describe(pugi::xml_node node) {
    if (!node) return "document";
    const std::string_view n = node.name();
    std::string s(n);
    auto with = [&](const char* attribute) {
      const pugi::xml_attribute a = node.attribute(attribute);
      if (a) s += " " + detail::quoted(a.value());
    };
    if (detail::one_of(
            n, {"FieldRef", "NormContinuous", "NormDiscrete", "Discretize", "SimplePredicate", "SimpleSetPredicate",
                "Aggregate", "Lag", "ClusteringField", "KNNInput", "InstanceField", "Target", "FieldColumnPair"}))
      with("field");
    else if (n == "Apply")
      with("function");
    else if (detail::one_of(n, {"DataField", "DerivedField", "OutputField", "MiningField", "NumericPredictor",
                                "CategoricalPredictor", "Predictor", "DefineFunction"}))
      with("name");
    else if (n == "TextIndex")
      with("textField");
    else if (n == "MapValues")
      with("outputColumn");
    else if (detail::one_of(n, {"BayesInput", "BayesOutput"}))
      with("fieldName");
    else if (n == "PPCell")
      with("predictorName");
    else if (n == "Node" || n == "Segment")
      with("id");
    return s;
  }

  void note_unsupported(const Ctx& ctx, pugi::xml_node node, const std::string& reason) {
    const ScopeId sid = ctx.model ? ctx.model->id : document_->id;
    auto& list = unsupported_[sid];
    for (auto& u : list)
      if (u.element == node.name()) {
        u.count++;
        return;
      }
    list.push_back(Unsupported{node.name(), 1, mode_ == Mode::Report ? line_of(node) : 0, reason});
  }

  void flush_unsupported(Scope& scope) {
    const auto it = unsupported_.find(scope.id);
    if (it == unsupported_.end()) return;
    for (const auto& u : it->second)
      add(Severity::Unsupported, code::kUnsupportedElement, scope.kind == Scope::Kind::Model ? &scope : nullptr,
          pugi::xml_node(),
          u.element + ": not typed by the binder (" + u.reason + "); " + std::to_string(u.count) +
              (u.count == 1 ? " occurrence" : " occurrences"),
          u.line);
    unsupported_.erase(it);
  }

  // ---------------------------------------------------------------- attributes
  static std::optional<std::string_view> attr(pugi::xml_node node, const char* name) {
    const pugi::xml_attribute a = node.attribute(name);
    if (!a) return std::nullopt;
    return std::string_view(a.value());
  }

  // An enumerated attribute: E-ENUM for a value outside the enumeration.
  std::optional<std::string_view> enum_attr(const Ctx& ctx, pugi::xml_node node, const char* name,
                                            std::initializer_list<std::string_view> values, bool required = false) {
    const auto v = attr(node, name);
    if (!v) {
      if (required) error(code::kRequired, ctx, node, std::string("attribute ") + name + " is required (pmml-4-4.xsd)");
      return std::nullopt;
    }
    if (!detail::one_of(*v, values)) {
      error(code::kEnum, ctx, node,
            std::string("attribute ") + name + "=" + detail::quoted(*v) + " is not one of its XSD enumeration");
      return std::nullopt;
    }
    return v;
  }

  // An attribute of XSD type NUMBER (xs:double) or REAL-NUMBER/PROB-NUMBER.
  std::optional<double> number_attr(const Ctx& ctx, pugi::xml_node node, const char* name, bool required = false) {
    const auto v = attr(node, name);
    if (!v) {
      if (required) error(code::kRequired, ctx, node, std::string("attribute ") + name + " is required (pmml-4-4.xsd)");
      return std::nullopt;
    }
    double d = 0;
    if (!lexical::parse_double(*v, d)) {
      error(code::kAttributeMalformed, ctx, node,
            std::string("attribute ") + name + "=" + detail::quoted(*v) + " is not an xs:double (XSD type NUMBER)");
      return std::nullopt;
    }
    return d;
  }

  // An attribute of XSD type INT-NUMBER (xs:integer).
  std::optional<std::int64_t> int_attr(const Ctx& ctx, pugi::xml_node node, const char* name) {
    const auto v = attr(node, name);
    if (!v) return std::nullopt;
    std::int64_t i = 0;
    if (types::detail::read_integer(*v, i) != types::detail::IntegerText::Ok) {
      error(
          code::kAttributeMalformed, ctx, node,
          std::string("attribute ") + name + "=" + detail::quoted(*v) + " is not an xs:integer (XSD type INT-NUMBER)");
      return std::nullopt;
    }
    return i;
  }

  std::optional<bool> bool_attr(const Ctx& ctx, pugi::xml_node node, const char* name) {
    const auto v = attr(node, name);
    if (!v) return std::nullopt;
    bool b = false;
    if (!lexical::parse_boolean(*v, b)) {
      error(code::kAttributeMalformed, ctx, node,
            std::string("attribute ") + name + "=" + detail::quoted(*v) + " is not an xs:boolean");
      return std::nullopt;
    }
    return b;
  }

  // ---------------------------------------------------------------- declarations
  Binding& declare(std::string name, Origin origin, Container container, FieldType type, Scope& scope,
                   pugi::xml_node node, std::uint32_t index) {
    Binding& b = bindings_.emplace_back();
    b.name = std::move(name);
    b.origin = origin;
    b.container = container;
    b.type = type;
    b.scope = scope.id;
    b.declaration = node;
    b.index = index;
    b.slot = static_cast<SlotId>(layout_.slots.size());
    layout_.slots.push_back(SlotInfo{b.name, type.type, scope.id, origin, b.slot, origin == Origin::DerivedField});
    return b;
  }

  Scope& new_scope(Scope::Kind kind, Scope* enclosing, std::string label, pugi::xml_node element) {
    Scope& s = scopes_.emplace_back();
    s.kind = kind;
    s.id = static_cast<ScopeId>(scopes_.size() - 1);
    s.enclosing = enclosing;
    s.label = std::move(label);
    s.element = element;
    return s;
  }

  // The type a dataType attribute declares; E-ENUM, U-TEMPORAL as needed.
  StaticType declared_type(const Ctx& ctx, pugi::xml_node node, bool required) {
    const auto v = attr(node, "dataType");
    if (!v) {
      if (required) error(code::kRequired, ctx, node, "attribute dataType is required (pmml-4-4.xsd)");
      return std::nullopt;
    }
    const auto info = parse_datatype(*v);
    if (!info) {
      error(code::kEnum, ctx, node, "dataType=" + detail::quoted(*v) + " is not a PMML DATATYPE");
      return std::nullopt;
    }
    if (info->temporal)
      unsupported(code::kUnsupportedTemporal, ctx, node,
                  "dataType=" + detail::quoted(*v) + " is carried as double until P10 (Q8)");
    return info->type;
  }

  std::optional<OpType> declared_optype(const Ctx& ctx, pugi::xml_node node, bool required) {
    const auto v = enum_attr(ctx, node, "optype", {"categorical", "ordinal", "continuous"}, required);
    if (!v) return std::nullopt;
    return parse_optype(*v);
  }

  // ---------------------------------------------------------------- document values (K1)
  // A document value of a field of type `type` (§3.4). `what` names the
  // attribute or cell. Returns the value's type: the field's (rule 1), or
  // Double (rule 2), or nullopt when malformed or the type is unknown.
  StaticType document_value(const Ctx& ctx, pugi::xml_node node, StaticType type, std::string_view text,
                            const std::string& what, const Binding* field, types::Value* out = nullptr) {
    if (!type) return std::nullopt;
    const DocumentValue v = read_document_text(*type, text, parse_ctx_);
    if (out) *out = v.value;
    if (v.rule == TextRule::AsType) return type;
    const std::string of = field ? " of " + std::string(type_name(*type)) + " field " + detail::quoted(field->name)
                                 : " of type " + std::string(type_name(*type));
    switch (v.rule) {
      case TextRule::AsType:
        return type;
      case TextRule::AsDouble:
        // §3.4 rule 2 (D22): "else it is an xs:double literal -> a Double;
        // the comparison promotes the field's value to double".
        warning(code::kTextWidened, ctx, node,
                what + "=" + detail::quoted(text) + of + " is an xs:double literal, read as double (§3.4 rule 2, D22)");
        return TypeId::Double;
      case TextRule::Malformed:
        break;
    }
    // §3.4 rule 3: "else (non-numeric text) -> load error"; XSD boolean
    // lexical space {true, false, 1, 0}.
    error(code::kValueMalformed, ctx, node, what + "=" + detail::quoted(text) + of + " is not a value of that type");
    return std::nullopt;
  }

  // Text parsed strictly as `type` (Apply@mapMissingTo, Discretize binValue,
  // MapValues output cells, ...).
  bool strict_value(const Ctx& ctx, pugi::xml_node node, StaticType type, std::string_view text,
                    const std::string& what) {
    if (!type) return true;
    const types::Value v = types::cold::parse_as(ColdPathIssuer::make(), *type, text, parse_ctx_);
    if (!types::is_invalid(v)) return true;
    error(code::kValueMalformed, ctx, node,
          what + "=" + detail::quoted(text) + " is not a value of type " + std::string(type_name(*type)));
    return false;
  }

  // §2.6: a declaration's explicit cast of a value of type `from`.
  void check_cast(const Ctx& ctx, pugi::xml_node node, StaticType from, StaticType to, const std::string& what) {
    if (!from || !to) return;
    switch (classify_cast(*from, *to)) {
      case CastKind::Identity:
      case CastKind::Widening:
      case CastKind::Explicit:
        return;
      case CastKind::Lossy:
        warning(code::kCastLossy, ctx, node,
                "declares " + std::string(type_name(*to)) + " over " + what + " of type " +
                    std::string(type_name(*from)) + ": the value is rounded to float (§2.6)");
        return;
      case CastKind::Narrowing:
        // Functions.html: "a double expression can not be implicitly cast as
        // an integer"; the declaration casts explicitly and the cast can give
        // an invalid value (Q2: an invalid result for the record).
        warning(code::kCastNarrowing, ctx, node,
                "declares " + std::string(type_name(*to)) + " over " + what + " of type " +
                    std::string(type_name(*from)) + ": the cast can fail at runtime (§2.6, Q2)");
        return;
    }
  }

  // ---------------------------------------------------------------- document level
  void bind_pmml(pugi::xml_node pmml) {
    document_ = &new_scope(Scope::Kind::Document, nullptr, "", pmml);
    Ctx doc_ctx;
    if (const pugi::xml_node dd = pmml.child("DataDictionary"))
      bind_data_dictionary(dd);
    else
      error(code::kRequired, doc_ctx, pmml, "DataDictionary is required (pmml-4-4.xsd)");
    const pugi::xml_node td = pmml.child("TransformationDictionary");
    std::vector<Binding*> td_declared;
    if (td) declare_transformation_dictionary(td, td_declared);
    // Before the TransformationDictionary's bodies are typed (design commit
    // P4.7, As built): value_type gives a TD reference to a field that a
    // MiningField widens the widened type, so the set has to be complete
    // when the TD's expressions and casts are checked, in report mode as in
    // load mode (where the engine asks only after the binder has run).
    note_widened_sources(pmml);
    if (td) bind_transformation_dictionary_bodies(td_declared);
    for (pugi::xml_node child : pmml.children()) {
      if (child.type() != pugi::node_element) continue;
      const std::string_view n = child.name();
      if (detail::one_of(n, {"Header", "MiningBuildTask", "DataDictionary", "TransformationDictionary", "Extension"}))
        continue;  // Header and MiningBuildTask hold no fields; Extension is producer content
      if (detail::is_model_element(n)) {
        bind_model(child, *document_, nullptr, "");
        continue;
      }
      note_unsupported(doc_ctx, child, "not a PMML child the binder knows");
    }
    flush_td_category_blanks();
    flush_td_categorical_orderings();
    flush_unsupported(*document_);
  }

  void bind_data_dictionary(pugi::xml_node dd) {
    Ctx ctx;
    std::uint32_t index = 0;
    for (pugi::xml_node df : dd.children()) {
      if (df.type() != pugi::node_element) continue;
      const std::string_view n = df.name();
      if (n == "Extension") continue;
      if (n != "DataField") {
        note_unsupported(ctx, df, "DataDictionary content other than DataField");
        continue;
      }
      ctx.set_where(df);
      const auto name = attr(df, "name");
      if (!name) {
        error(code::kRequired, ctx, df, "attribute name is required (pmml-4-4.xsd)");
        continue;
      }
      FieldType type{declared_type(ctx, df, true), declared_optype(ctx, df, true), false};
      // DataDictionary.html: "The name of a DataField must be unique from
      // other names in the DataDictionary".
      if (document_->data_fields.count(std::string(*name))) {
        error(code::kNameDuplicate, ctx, df,
              "DataField " + detail::quoted(*name) +
                  " is declared twice (DataDictionary.html: \"The name of a DataField must be unique\")");
        continue;
      }
      Binding& b =
          declare(std::string(*name), Origin::DataField, Container::DataDictionary, type, *document_, df, index++);
      b.state = Binding::State::Typed;
      document_->data_fields.emplace(b.name, &b);
      // Load mode: a DataField's Values and Intervals are document text of the
      // field's type (§3.4), which the engine still reads itself until P2.2.
      if (mode_ == Mode::Load) continue;
      bind_values(ctx, df, b, /*allow_property=*/true);
      for (pugi::xml_node interval : df.children("Interval")) {
        // DataDictionary.html: "Intervals are not allowed for non-continuous
        // fields."
        if (type.optype && *type.optype != OpType::Continuous)
          error(code::kForbidden, ctx, interval,
                "an Interval on a " + std::string(optype_name(*type.optype)) +
                    " field (DataDictionary.html: \"Intervals are not allowed for non-continuous fields\")");
        bind_interval(ctx, interval);
      }
      for (pugi::xml_node child : df.children()) {
        if (child.type() != pugi::node_element) continue;
        if (!detail::one_of(child.name(), {"Value", "Interval", "Extension"}))
          note_unsupported(ctx, child, "DataField content other than Value and Interval");
      }
    }
  }

  // Value children of a DataField (valid/invalid/missing) or of a
  // DerivedField/OutputField (an ordinal order: no property).
  void bind_values(const Ctx& ctx, pugi::xml_node field, Binding& b, bool allow_property) {
    bool any_valid = false;
    for (pugi::xml_node v : field.children("Value")) {
      const auto property = enum_attr(ctx, v, "property", {"valid", "invalid", "missing"});
      if (!allow_property && attr(v, "property")) {
        // Transformations.html: "The attribute property must not be used for
        // Value elements within a DerivedField"; Output.html says the same
        // of an OutputField.
        error(code::kForbidden, ctx, v,
              "attribute property must not be used for Value elements within a " + std::string(field.name()));
      }
      const auto value = attr(v, "value");
      if (!value) {
        error(code::kRequired, ctx, v, "attribute value is required (pmml-4-4.xsd)");
        continue;
      }
      // §2.8: a missing marker is matched as raw text first, so it may be
      // anything; valid and invalid values are read by the §3.4 rule.
      if (property && *property == "missing") continue;
      // A DerivedField's or OutputField's Value that is no value of its type
      // is no value of the field: it takes no place in the order
      // (read_declared_order, P6.12, D51), with a warning, since such
      // documents load (the engine read these Values for nothing before).
      if (!allow_property && b.type.type &&
          read_document_text(*b.type.type, *value, parse_ctx_).rule == TextRule::Malformed) {
        warning(code::kValueNotOfType, ctx, v,
                "Value@value=" + detail::quoted(*value) + " of " + std::string(type_name(*b.type.type)) + " field " +
                    detail::quoted(b.name) +
                    " is not a value of that type: it is no value of the field and takes no place in its order "
                    "(DataDictionary.html: \"the sequence defines the ascending order on the respective field\"; "
                    "P6.12, D51)");
        continue;
      }
      // A DataField's invalid Value that is no value of its type is no value
      // of the field: it takes nothing out of the valid values, and an input
      // of that text is malformed for the type, so invalid anyway (P6.15,
      // core/datafield.h); the document loads, with a warning (JPMML 1.7.7
      // loads it alike). A valid one stays E-VALUE-MALFORMED (document_value):
      // "the set of Value elements completely defines the set of valid
      // values", which a value outside the type cannot be one of.
      if (allow_property && property && *property == "invalid" && b.type.type &&
          read_document_text(*b.type.type, *value, parse_ctx_).rule == TextRule::Malformed) {
        warning(code::kValueNotOfType, ctx, v,
                "Value@value=" + detail::quoted(*value) + " (property=\"invalid\") of " +
                    std::string(type_name(*b.type.type)) + " field " + detail::quoted(b.name) +
                    " is not a value of that type: it is no value of the field and makes no input invalid (an input "
                    "of that text is malformed for the type; DataDictionary.html: \"The dataType reuses names and "
                    "semantics of atomic types in XML Schema\"; P6.15)");
        continue;
      }
      if (!property || *property == "valid") any_valid = true;
      document_value(ctx, v, b.type.type, *value, "Value@value", &b);
    }
    b.type.has_values = any_valid;
    if (allow_property) report_value_properties(ctx, field, b);
    if (allow_property && b.type.optype == OpType::Ordinal) report_ordinal_places(ctx, field, b);
  }

  // Design item P6.65 (decision (30a)): a DataField of optype ordinal that
  // lists one value twice among its valid Values is the engine's load error
  // (DataField::read_values), reported by its rule and message
  // (OnePlacePerValue) at the later Value, the first such pair only, as the
  // engine stops there. A Value without value, with a property outside the
  // enumeration, or (valid) that is no value of the field's type is its own
  // error above and takes no place, but keeps its position.
  void report_ordinal_places(const Ctx& ctx, pugi::xml_node field, const Binding& b) {
    OnePlacePerValue places("DataField " + detail::quoted_escaped(b.name), b.type.type);
    std::size_t position = 0;
    for (pugi::xml_node v : field.children("Value")) {
      position++;
      const pugi::xml_attribute value = v.attribute("value");
      if (!value) continue;
      const pugi::xml_attribute p = v.attribute("property");
      if (p && std::string_view(p.value()) != "valid") continue;
      if (b.type.type && *b.type.type != TypeId::String &&
          read_document_text(*b.type.type, value.value(), parse_ctx_).rule == TextRule::Malformed)
        continue;
      if (const auto twice = places.add(value.value(), position)) {
        error(code::kKeyDuplicate, ctx, v, *twice);
        return;
      }
    }
  }

  // Design item P6.65 (decision (30a)): the order an ordering of `b` builds
  // (another declaration than an ordinal DataField read as ordinal) lists a
  // value twice: the engine's load error where it builds that order
  // (load_scope.h ordinal_declaration), reported by its rule and message
  // (ordinal_order_repeat) at the later Value's line, once per declaration
  // however many orderings use it.
  void report_ordinal_order_repeat(const Ctx& ctx, const Binding* b) {
    const auto repeat =
        ordinal_order_repeat(b, [this](pugi::xml_node n) { return scope_label(n); }, parse_ctx_);
    if (!repeat || !reported_order_repeats_.insert(repeat->later.internal_object()).second) return;
    error(code::kKeyDuplicate, ctx, repeat->later, repeat->message);
  }

  // Design item P6.64 (decision (29a)): a DataField that lists one value
  // under two properties is the engine's load error (DataField::read_values),
  // reported by its rule and message (OnePropertyPerValue) at the later
  // Value, the first such pair only, as the engine stops there. A Value
  // without value or with a property outside the enumeration (each its own
  // error above) takes no part, but keeps its position.
  void report_value_properties(const Ctx& ctx, pugi::xml_node field, const Binding& b) {
    struct Entry {
      pugi::xml_node node;
      std::string_view text, property;
      std::size_t position;
    };
    std::vector<Entry> entries;
    std::size_t position = 0;
    for (pugi::xml_node v : field.children("Value")) {
      position++;
      const pugi::xml_attribute value = v.attribute("value");
      if (!value) continue;
      const pugi::xml_attribute p = v.attribute("property");
      const std::string_view property = p ? std::string_view(p.value()) : std::string_view("valid");
      if (!detail::one_of(property, {"valid", "invalid", "missing"})) continue;
      entries.push_back({v, value.value(), property, position});
    }
    std::vector<std::string_view> properties;
    properties.reserve(entries.size());
    for (const Entry& e : entries) properties.push_back(e.property);
    if (OnePropertyPerValue::one_property(properties)) return;
    OnePropertyPerValue values(b.name, b.type.type);
    for (const Entry& e : entries)
      if (const auto twice = values.add(e.text, e.property, e.position)) {
        error(code::kKeyDuplicate, ctx, e.node, *twice);
        return;
      }
  }

  void bind_interval(const Ctx& ctx, pugi::xml_node interval) {
    enum_attr(ctx, interval, "closure", {"openClosed", "openOpen", "closedOpen", "closedClosed"}, true);
    const auto left = number_attr(ctx, interval, "leftMargin");
    const auto right = number_attr(ctx, interval, "rightMargin");
    // DataDictionary.html: "The attributes leftMargin and rightMargin are
    // optional but at least one value must be defined."
    if (!attr(interval, "leftMargin") && !attr(interval, "rightMargin"))
      error(code::kRequired, ctx, interval,
            "neither leftMargin nor rightMargin is given (DataDictionary.html: \"at least one value must be "
            "defined\")");
    (void)left;
    (void)right;
  }

  void declare_transformation_dictionary(pugi::xml_node td, std::vector<Binding*>& declared) {
    Ctx ctx;
    std::uint32_t index = 0;
    // Phase 1 (§3.5): every name, with its declared type.
    for (pugi::xml_node child : td.children()) {
      if (child.type() != pugi::node_element) continue;
      const std::string_view n = child.name();
      if (n == "Extension") continue;
      if (n == "DefineFunction") {
        // §3.4: DefineFunction is out of scope, refused at load today.
        if (const auto name = attr(child, "name")) user_functions_.emplace(std::string(*name), child);
        note_unsupported(ctx, child, "user-defined functions are out of scope (§3.4)");
        continue;
      }
      if (n != "DerivedField") {
        note_unsupported(ctx, child, "TransformationDictionary content other than DerivedField");
        continue;
      }
      ctx.set_where(child);
      const auto name = attr(child, "name");
      if (!name) {
        // Transformations.html: "If a DerivedField is contained in
        // TransformationDictionary or LocalTransformations, then the name
        // attribute is required."
        error(code::kRequired, ctx, child, "attribute name is required in a TransformationDictionary");
        continue;
      }
      FieldType type{declared_type(ctx, child, true), declared_optype(ctx, child, true), false};
      // FieldScope.html: "The names of DataFields in the DataDictionary must
      // be unique from the names of any other DataFields and the names of
      // DerivedFields in the TransformationDictionary"; "The names of
      // DerivedFields in the TransformationDictionary must be unique across
      // the enitre PMML document."
      const std::string key(*name);
      if (document_->data_fields.count(key) || document_->td_fields.count(key)) {
        error(code::kNameDuplicate, ctx, child,
              "name " + detail::quoted(*name) + " is already a " +
                  (document_->data_fields.count(key) ? "DataField" : "TransformationDictionary DerivedField") +
                  " (FieldScope.html: TransformationDictionary names \"must be unique across the enitre PMML "
                  "document\")");
        continue;
      }
      Binding& b =
          declare(key, Origin::DerivedField, Container::TransformationDictionary, type, *document_, child, index++);
      document_->td_fields.emplace(key, &b);
      declared.push_back(&b);
    }
  }

  void bind_transformation_dictionary_bodies(const std::vector<Binding*>& declared) {
    // Phase 2: bodies, in the document scope.
    for (Binding* b : declared) {
      Ctx body;
      body.current = b;
      body.set_where(b->declaration);
      body.enclosing = b->type.type;
      bind_derived_body(body, *b);
    }
    check_cycles(declared, nullptr);
  }

  // ---------------------------------------------------------------- resolution (§3.2)
  // FieldScope.html: "Forward referencing of fields is not allowed, with one
  // exception. OutputField with feature="transformedValue" in a PMML model can
  // refer to a DerivedField defined in LocalTransformations of that model in
  // addition to the other fields in its scope that are defined before it."
  void check_forward(const Ctx& ctx, pugi::xml_node node, const Binding& target) {
    if (!ctx.current || &target == ctx.current) return;  // a self-reference is a cycle (check_cycles)
    const bool same_container = target.container == ctx.current->container && target.scope == ctx.current->scope;
    const bool later = same_container && target.index > ctx.current->index;
    // Output precedes LocalTransformations in every model's content model
    // (pmml-4-4.xsd), so an Output reference to LocalTransformations is
    // forward unless it is the one exception.
    const bool output_to_local = ctx.current->container == Container::Output &&
                                 target.container == Container::LocalTransformations &&
                                 target.scope == ctx.current->scope && !ctx.transformed_value;
    if (later || output_to_local)
      warning(code::kForwardRef, ctx, node,
              std::string(origin_name(target.origin)) + " " + detail::quoted(target.name) +
                  " is declared after the reference (FieldScope.html: \"Forward referencing of fields is not "
                  "allowed\"; accepted, Q4/D12)");
  }

  void record_read(const Ctx& ctx, const Binding* target) {
    if (ctx.current) ctx.current->reads.push_back(target);
  }

  // FieldScope.html: "A DerivedField from the TransformationDictionary is
  // instantiated in a model element when it is referenced in the model
  // element, either directly or transitively through other DerivedFields
  // ... When they are instantiated inside a model element, DerivedFields
  // from the TransformationDictionary can only reference: MiningFields from
  // the MiningSchema of that model element [and] Other DerivedFields which
  // appear earlier in the TransformationDictionary."
  void instantiate(const Ctx& ctx, pugi::xml_node node, Scope& model, const Binding& td) {
    if (!model.td_instances.insert(&td).second) return;
    // P6.22: a LocalTransformations DerivedField of the name in the model's
    // dictionary (its own, or of a MiningModel it is a segment of) shadows
    // the TD one (W-NAME-SHADOWS-TD): the engine computes the local field
    // into the name's slot (TransformationDictionary::put), so the TD
    // definition is not instantiated in this model and its reads are not
    // the model's (categorical_in_view reads the name the same way).
    if (local_dictionary_field(model, td.name)) return;
    for (const Binding* r : td.reads) {
      if (r->origin == Origin::DerivedField) {
        instantiate(ctx, node, model, *r);
      } else if (r->origin == Origin::DataField && !model.mining.count(r->name)) {
        // Q3: an implicit pass-through, with a warning (B14).
        add(Severity::Warning, code::kScopeImplicit, &model, node,
            located(ctx, node,
                    "TransformationDictionary DerivedField " + detail::quoted(td.name) + " reads DataField " +
                        detail::quoted(r->name) +
                        ", which is not a MiningField of this model (FieldScope.html: an instantiated TD field "
                        "\"can only reference: MiningFields from the MiningSchema of that model element\"; "
                        "accepted, Q3)"));
      }
    }
  }

  // The binding `name` refers to from an expression or a model-internal
  // reference in ctx, nearest first (§3.2), or nullptr after a diagnostic.
  const Binding* resolve(const Ctx& ctx, pugi::xml_node node, std::string_view name, bool report_unresolved = true) {
    const std::string_view key = name;
    if (!ctx.model) {  // TransformationDictionary definitions
      if (auto it = document_->td_fields.find(key); it != document_->td_fields.end()) {
        check_forward(ctx, node, *it->second);
        record_read(ctx, it->second);
        return it->second;
      }
      if (auto it = document_->data_fields.find(key); it != document_->data_fields.end()) {
        record_read(ctx, it->second);
        return it->second;
      }
      error(code::kScopeUnresolved, ctx, node,
            "field " + detail::quoted(name) +
                " is neither a DataField nor a TransformationDictionary DerivedField (FieldScope.html: TD fields "
                "\"can only reference\" MiningFields and earlier TD DerivedFields)");
      return nullptr;
    }
    Scope& m = *ctx.model;
    // 1. M's OutputFields (only from inside M's Output)
    if (ctx.in_output)
      if (auto it = m.outputs.find(key); it != m.outputs.end()) {
        check_forward(ctx, node, *it->second);
        record_read(ctx, it->second);
        return it->second;
      }
    // 2. M's LocalTransformations
    if (auto it = m.local.find(key); it != m.local.end()) {
      check_forward(ctx, node, *it->second);
      record_read(ctx, it->second);
      return it->second;
    }
    // 3. TransformationDictionary DerivedFields, instantiated in M -- unless
    // M has a MiningField of that name: a sub-model whose MiningSchema
    // passes the parent's instance down reads it through the gatekeeper.
    if (auto it = document_->td_fields.find(key); it != document_->td_fields.end() && !m.mining.count(key)) {
      instantiate(ctx, node, m, *it->second);
      return it->second;
    }
    // 4. M's MiningFields
    if (auto it = m.mining.find(key); it != m.mining.end()) return it->second;
    // modelChain: "all Outputs from the segment models become part of the
    // enclosing mining model scope"
    if (auto it = m.chain_outputs.find(key); it != m.chain_outputs.end()) return it->second;
    // 5. not found: Q3's lenience, an implicit pass-through resolved in an
    // enclosing scope.
    for (Scope* s = m.enclosing; s; s = s->enclosing) {
      const Binding* found = nullptr;
      if (s->kind == Scope::Kind::Document) {
        if (auto it = s->data_fields.find(key); it != s->data_fields.end()) found = it->second;
      } else {
        for (const auto* map : {&s->local, &s->mining, &s->chain_outputs})
          if (auto it = map->find(key); !found && it != map->end()) found = it->second;
      }
      if (found) {
        warning(code::kScopeImplicit, ctx, node,
                "field " + detail::quoted(name) + " is not in this model's scope; it is a " +
                    std::string(origin_name(found->origin)) +
                    (s->kind == Scope::Kind::Document ? std::string(" of the document") : " of " + label_of(*s)) +
                    " (FieldScope.html: \"Within a model element, all data must flow in through its "
                    "MiningSchema\"; accepted as a pass-through, Q3)");
        return found;
      }
    }
    if (report_unresolved)
      error(code::kScopeUnresolved, ctx, node, "field " + detail::quoted(name) + " is not in scope");
    return nullptr;
  }

  // ---------------------------------------------------------------- cycles (§3.5)
  // "DerivedFields in the TransformationDictionary that have circular
  // references ... are not valid PMML"; the same holds in any container, as
  // a cycle has no evaluation order. Returns the dependency order.
  std::vector<const Binding*> check_cycles(const std::vector<Binding*>& container, Scope* model) {
    if (container.empty()) return {};
    std::unordered_map<const Binding*, int> colour;  // 0 white, 1 grey, 2 black
    std::unordered_set<const Binding*> members(container.begin(), container.end());
    std::unordered_set<const Binding*> reported;
    std::vector<const Binding*> order;
    std::vector<const Binding*> stack;
    std::function<void(const Binding*)> visit = [&](const Binding* b) {
      colour[b] = 1;
      stack.push_back(b);
      for (const Binding* r : b->reads) {
        if (!members.count(r)) continue;
        if (colour[r] == 1) {
          if (reported.insert(r).second) {
            std::string path;
            const auto from = std::find(stack.begin(), stack.end(), r);
            for (auto it = from; it != stack.end(); ++it) path += detail::quoted((*it)->name) + " -> ";
            path += detail::quoted(r->name);
            add(Severity::Error, code::kCycle, model, r->declaration,
                describe(r->declaration) + ": circular reference " + path +
                    " (FieldScope.html: \"circular references ... are not valid PMML\")");
          }
          continue;
        }
        if (colour[r] == 0) visit(r);
      }
      stack.pop_back();
      colour[b] = 2;
      order.push_back(b);
    };
    for (const Binding* b : container)
      if (colour[b] == 0) visit(b);
    return order;
  }

  // ---------------------------------------------------------------- DerivedField
  void bind_derived_body(Ctx& ctx, Binding& b) {
    b.state = Binding::State::Typing;
    const pugi::xml_node expr = expression_child(ctx, b.declaration);
    if (expr && mode_ == Mode::Load) {
      resolve_expression_names(ctx, expr);
    } else if (expr) {
      const Typed t = bind_expression(ctx, expr, std::nullopt);
      // §3.4: "DerivedField dataType=X -> Cast<X>(expression); widening
      // implicit, narrowing per §2.6".
      check_cast(ctx, b.declaration, t.type, b.type.type, "an expression");
    }
    bind_values(ctx, b.declaration, b, /*allow_property=*/false);
    b.state = Binding::State::Typed;
  }

  // Load mode: the names an expression references, resolved in ctx as
  // bind_expression() resolves them (so scopes, forward references, reads for
  // E-CYCLE and TD instantiation are the same), without its typing, whose
  // diagnostics are report-only until P2.2-P2.7 and which a DerivedField does
  // not need (its dataType is declared). Typing every Apply was a third of
  // the binder's time on a model with LocalTransformations.
  void resolve_expression_names(Ctx& ctx, pugi::xml_node node) {
    const std::string_view n = node.name();
    if (n == "Constant") return;
    if (n == "Apply") {
      for (pugi::xml_node c : node.children())
        if (c.type() == pugi::node_element && std::string_view(c.name()) != "Extension")
          resolve_expression_names(ctx, c);
      return;
    }
    if (n == "FieldRef" || n == "NormContinuous" || n == "NormDiscrete" || n == "Discretize") {
      if (const auto f = attr(node, "field")) resolve(ctx, node, *f);
      return;
    }
    if (n == "MapValues") {
      for (pugi::xml_node pair : node.children("FieldColumnPair"))
        if (const auto f = attr(pair, "field")) resolve(ctx, pair, *f);
      return;
    }
    if (n == "TextIndex") {
      if (const auto f = attr(node, "textField")) resolve(ctx, node, *f);
      for (pugi::xml_node c : node.children())
        if (c.type() == pugi::node_element && detail::is_expression(c.name())) {
          resolve_expression_names(ctx, c);  // the term (the first EXPRESSION)
          break;
        }
      return;
    }
    if (n == "Aggregate" || n == "Lag") {
      if (const auto f = attr(node, "field")) resolve(ctx, node, *f);
      if (const auto g = attr(node, "groupField")) resolve(ctx, node, *g);
      for (pugi::xml_node bi : node.children("BlockIndicator"))
        if (const auto f = attr(bi, "field")) resolve(ctx, bi, *f);
    }
  }

  // The one EXPRESSION child of a DerivedField or OutputField (after
  // Extension*, before Value* / Decisions).
  pugi::xml_node expression_child(const Ctx& ctx, pugi::xml_node node, bool required = true) {
    pugi::xml_node found;
    for (pugi::xml_node c : node.children()) {
      if (c.type() != pugi::node_element) continue;
      if (detail::is_expression(c.name())) {
        if (!found) found = c;
        continue;
      }
      if (detail::one_of(c.name(), {"Extension", "Value", "Decisions"})) continue;
      Ctx inner = ctx;
      note_unsupported(inner, c, std::string("not an EXPRESSION in a ") + node.name());
    }
    if (!found && required) error(code::kRequired, ctx, node, "an EXPRESSION is required (Transformations.html)");
    return found;
  }

  // A BayesInput's DerivedField child that is not the one NaiveBayes.html
  // describes (design item P6.16, W-BAYES-DERIVED): "BayesInput may also be
  // used to define how continuous values are encoded as discrete bins.
  // (Discretization is achieved using DerivedField; only the Discretize
  // mapping for DerivedField may be invoked here)" and "Element DerivedField
  // can only be used in conjunction with PairCounts". Such documents load
  // today, so a warning names what the engine does with them.
  void check_bayes_derived(const Ctx& outer, pugi::xml_node bi, pugi::xml_node df) {
    Ctx ctx = outer;
    ctx.set_where(bi);
    if (!bi.child("PairCounts")) {
      warning(code::kBayesDerived, ctx, df,
              "not read: the BayesInput has no PairCounts (NaiveBayes.html: \"Element DerivedField can only be used "
              "in conjunction with PairCounts\")");
      return;
    }
    pugi::xml_node expr;
    for (pugi::xml_node c : df.children())
      if (c.type() == pugi::node_element && detail::is_expression(c.name())) {
        expr = c;
        break;
      }
    if (!expr) return;  // E-REQUIRED (expression_child)
    const std::string_view en = expr.name();
    if (en != "Discretize") {
      warning(code::kBayesDerived, ctx, df,
              "a " + std::string(en) +
                  ", not a Discretize (NaiveBayes.html: \"only the Discretize mapping for DerivedField may be "
                  "invoked here\"); evaluated as written (D57)");
      return;
    }
    const std::string field(attr(bi, "fieldName").value_or(""));
    const std::string discretized(attr(expr, "field").value_or(""));
    if (discretized != field)
      warning(code::kBayesDerived, ctx, df,
              "its Discretize is of field \"" + discretized + "\", not of the BayesInput's field \"" + field +
                  "\"; evaluated as written (D57)");
  }

  // An inline DerivedField (NeuralInput, NeuralOutput, BayesInput): no name in
  // scope, but the same typing.
  void bind_inline_derived(const Ctx& outer, pugi::xml_node df) {
    Ctx ctx = outer;
    ctx.current = nullptr;
    ctx.set_where(describe(df) + " in " + describe(df.parent()));
    const StaticType declared = declared_type(ctx, df, true);
    declared_optype(ctx, df, true);
    ctx.enclosing = declared;
    if (const pugi::xml_node expr = expression_child(ctx, df)) {
      const Typed t = bind_expression(ctx, expr, std::nullopt);
      check_cast(ctx, df, t.type, declared, "an expression");
    }
  }

  // ---------------------------------------------------------------- expressions (§3.4)
  Typed bind_expression(Ctx& ctx, pugi::xml_node node, StaticType param_type) {
    const std::string_view n = node.name();
    if (n == "Constant") return bind_constant(ctx, node, param_type);
    if (n == "FieldRef") return bind_fieldref(ctx, node);
    if (n == "NormContinuous") return bind_normcontinuous(ctx, node);
    if (n == "NormDiscrete") return bind_normdiscrete(ctx, node);
    if (n == "Discretize") return bind_discretize(ctx, node);
    if (n == "MapValues") return bind_mapvalues(ctx, node);
    if (n == "TextIndex") return bind_textindex(ctx, node);
    if (n == "Apply") return bind_apply(ctx, node);
    if (n == "Aggregate" || n == "Lag") {
      // §3.4: "Aggregate, Lag -> load error "unsupported", as today". Their
      // field names are still resolved.
      if (const auto f = attr(node, "field")) resolve(ctx, node, *f);
      if (const auto g = attr(node, "groupField")) resolve(ctx, node, *g);
      for (pugi::xml_node bi : node.children("BlockIndicator"))
        if (const auto f = attr(bi, "field")) resolve(ctx, bi, *f);
      note_unsupported(ctx, node, "unsupported, as in the engine (§3.4)");
      return {};
    }
    note_unsupported(ctx, node, "not an EXPRESSION");
    return {};
  }

  // Transformations.html, Constant (quoted in typing.h).
  Typed bind_constant(Ctx& ctx, pugi::xml_node node, StaticType param_type) {
    const std::string text_content = xml::text(node, xml::Blanks::Keep);  // P6.20 (B72)
    const std::string_view text = text_content;
    const auto missing = bool_attr(ctx, node, "missing");
    StaticType type;
    bool typed = false;
    if (attr(node, "dataType")) {
      type = declared_type(ctx, node, false);
      typed = true;
      if (!type) return {};
    } else if (param_type) {
      // "If the ParameterField definition includes a dataType, the Constant
      // will inherit the dataType specified in the ParameterField" (S2).
      type = param_type;
      typed = true;
    }
    // "If the missing attribute is true, the constant will be taken as a
    // missing value, regardless of the content": its text is not read, so
    // it is not checked, typed or not (an untyped one keeps the type its
    // text infers, as the engine's Constant does not read it either).
    const bool missing_value = missing && *missing;
    if (missing_value && typed) return {type};
    if (typed) {
      // "If the content is empty ... unless dataType is something besides
      // "string", in which case, it will be taken as a missing value of the
      // specified type." Empty is the xs:string content (pmml-4-4.xsd:
      // Constant extends xs:string, whiteSpace "preserve"), so blanks-only
      // text is not empty: it is read as a value of the type, whose
      // whiteSpace facet collapses it to "", not in that type's lexical
      // space (E-VALUE-MALFORMED; JPMML 1.7.7 also refuses it). The same
      // facet lets a typed " 1" read as 1, as it does for an untyped one
      // only through the string rule (typing.h infer_constant).
      if (text.empty() && *type != TypeId::String) return {type};
      if (attr(node, "dataType") && parse_datatype(*attr(node, "dataType"))->temporal) return {type};
      const types::Value v = parse_constant(*type, text, parse_ctx_);  // typing.h, shared with the engine
      if (types::is_invalid(v))
        error(code::kValueMalformed, ctx, node,
              "text " + detail::quoted(text) + " is not a value of type " + std::string(type_name(*type)) +
                  (attr(node, "dataType") ? std::string() : std::string(" (inherited from the parameter, S2)")));
      derived_value_blanks(ctx, node, node, type, text, "Constant");
      return {type};
    }
    switch (infer_constant(text)) {
      case ConstantKind::Integer:
        return {TypeId::Integer};
      case ConstantKind::IntegerOverflow:
        // §3.4: "integer beyond int64 -> load error" (D4).
        if (!missing_value)
          error(code::kValueMalformed, ctx, node,
                "untyped integer " + detail::quoted(text) + " is beyond the 64-bit range (§3.4, D4)");
        return {TypeId::Integer};
      case ConstantKind::Double:
        return {TypeId::Double};
      case ConstantKind::String:
        break;
    }
    if (!missing_value) derived_value_blanks(ctx, node, node, TypeId::String, text, "Constant");
    return {TypeId::String};
  }

  Typed bind_fieldref(Ctx& ctx, pugi::xml_node node) {
    const auto f = attr(node, "field");
    if (!f) {
      error(code::kRequired, ctx, node, "attribute field is required (pmml-4-4.xsd)");
      return {};
    }
    const Binding* b = resolve(ctx, node, *f);
    if (!b) return {};
    // ctx.model is null exactly in a TransformationDictionary body.
    Typed t{read_type(*b, ctx.model == nullptr), b};
    // §3.4: "mapMissingTo (xs:string) parsed as T(field) by the rule above".
    if (const auto mm = attr(node, "mapMissingTo")) {
      const StaticType vt = document_value(ctx, node, b->type.type, *mm, "mapMissingTo", b);
      if (vt && t.type && *vt != *t.type) t.type = least_restrictive(t.type, vt).type;
      derived_value_blanks(ctx, node, node, vt, *mm, "FieldRef@mapMissingTo");
    }
    return t;
  }

  // A field that must be numeric (NormContinuous, Discretize).
  void require_numeric(Ctx& ctx, pugi::xml_node node, const Binding* b, const char* why) {
    if (!b || !b->type.type || is_numeric(*b->type.type)) return;
    error(code::kTypeParam, ctx, node,
          "field " + detail::quoted(b->name) + " is " + std::string(type_name(*b->type.type)) + "; " + why);
  }

  Typed bind_normcontinuous(Ctx& ctx, pugi::xml_node node) {
    const auto f = attr(node, "field");
    if (!f)
      error(code::kRequired, ctx, node, "attribute field is required (pmml-4-4.xsd)");
    else
      require_numeric(ctx, node, resolve(ctx, node, *f),
                      "NormContinuous normalizes a numeric field (Transformations.html: \"piecewise linear "
                      "interpolation\")");
    number_attr(ctx, node, "mapMissingTo");
    enum_attr(ctx, node, "outliers", {"asIs", "asMissingValues", "asExtremeValues"});
    std::size_t count = 0;
    std::optional<double> previous;
    for (pugi::xml_node ln : node.children("LinearNorm")) {
      count++;
      const auto orig = number_attr(ctx, ln, "orig", true);
      number_attr(ctx, ln, "norm", true);
      // Transformations.html: "LinearNorm must be strictly sorted by
      // ascending value of orig."
      if (orig && previous && !(*orig > *previous))
        error(code::kNormOrder, ctx, ln,
              "orig is not above the previous LinearNorm's (Transformations.html: \"LinearNorm must be strictly "
              "sorted by ascending value of orig\")");
      if (orig) previous = orig;
    }
    // "The sequence must contain at least two elements."
    if (count < 2)
      error(code::kRequired, ctx, node,
            "has " + std::to_string(count) +
                " LinearNorm (Transformations.html: \"The sequence must contain at least two elements\")");
    return {TypeId::Double};
  }

  Typed bind_normdiscrete(Ctx& ctx, pugi::xml_node node) {
    const auto f = attr(node, "field");
    const Binding* b = nullptr;
    if (!f)
      error(code::kRequired, ctx, node, "attribute field is required (pmml-4-4.xsd)");
    else
      b = resolve(ctx, node, *f);
    // "An element (f, v) defines that the unit has value 1.0 if the value of
    // input field f is v" (B10): v is a value of f, read by §3.4.
    if (const auto v = attr(node, "value")) {
      if (b) document_value(ctx, node, b->type.type, *v, "value", b);
      category_blanks(ctx, node, b, *v, "NormDiscrete@value");
    } else {
      error(code::kRequired, ctx, node, "attribute value is required (pmml-4-4.xsd)");
    }
    number_attr(ctx, node, "mapMissingTo");
    return {TypeId::Double};
  }

  Typed bind_discretize(Ctx& ctx, pugi::xml_node node) {
    const auto f = attr(node, "field");
    if (!f)
      error(code::kRequired, ctx, node, "attribute field is required (pmml-4-4.xsd)");
    else
      require_numeric(ctx, node, resolve(ctx, node, *f),
                      "Discretize maps numerical input (Transformations.html: \"Discretization of numerical input "
                      "fields\")");
    // §3.4 / D21: its dataType, else the nearest enclosing declared type, the
    // one that applies to its position (typing.h untyped_value_type).
    const StaticType type =
        attr(node, "dataType") ? declared_type(ctx, node, false) : untyped_value_type(node, ctx.enclosing);
    if (const auto mm = attr(node, "mapMissingTo")) {
      strict_value(ctx, node, type, *mm, "mapMissingTo");
      derived_value_blanks(ctx, node, node, type, *mm, "Discretize@mapMissingTo");
    }
    if (const auto dv = attr(node, "defaultValue")) {
      strict_value(ctx, node, type, *dv, "defaultValue");
      derived_value_blanks(ctx, node, node, type, *dv, "Discretize@defaultValue");
    }
    for (pugi::xml_node bin : node.children("DiscretizeBin")) {
      if (const auto bv = attr(bin, "binValue")) {
        strict_value(ctx, bin, type, *bv, "binValue");
        derived_value_blanks(ctx, node, bin, type, *bv, "DiscretizeBin@binValue");
      } else
        error(code::kRequired, ctx, bin, "attribute binValue is required (pmml-4-4.xsd)");
      const pugi::xml_node interval = bin.child("Interval");
      if (interval)
        bind_interval(ctx, interval);
      else
        error(code::kRequired, ctx, bin, "an Interval is required (pmml-4-4.xsd)");
    }
    return {type};
  }

  Typed bind_mapvalues(Ctx& ctx, pugi::xml_node node) {
    const StaticType type =
        attr(node, "dataType") ? declared_type(ctx, node, false) : untyped_value_type(node, ctx.enclosing);
    const auto output = attr(node, "outputColumn");
    if (!output) error(code::kRequired, ctx, node, "attribute outputColumn is required (pmml-4-4.xsd)");
    if (const auto mm = attr(node, "mapMissingTo")) {
      strict_value(ctx, node, type, *mm, "mapMissingTo");
      derived_value_blanks(ctx, node, node, type, *mm, "MapValues@mapMissingTo");
    }
    if (const auto dv = attr(node, "defaultValue")) {
      strict_value(ctx, node, type, *dv, "defaultValue");
      derived_value_blanks(ctx, node, node, type, *dv, "MapValues@defaultValue");
    }
    struct Column {
      std::string column;
      const Binding* field;
    };
    std::vector<Column> keys;
    for (pugi::xml_node pair : node.children("FieldColumnPair")) {
      const auto f = attr(pair, "field");
      const auto c = attr(pair, "column");
      if (!f || !c) {
        error(code::kRequired, ctx, pair, "attributes field and column are required (pmml-4-4.xsd)");
        continue;
      }
      keys.push_back(Column{std::string(*c), resolve(ctx, pair, *f)});
    }
    if (node.child("TableLocator")) note_unsupported(ctx, node.child("TableLocator"), "external tables");
    const pugi::xml_node table = node.child("InlineTable");
    if (!table || !output) return {type};
    // Key cells by §3.4 for each FieldColumnPair's field; output cells as the
    // MapValues type. Then "it is an error if the table entries used for
    // matching are not unique" (B42), and a NaN key is a load error (D26).
    struct Row {
      std::vector<types::Value> key;
      pugi::xml_node node;
      std::size_t position = 0;  // among the InlineTable's rows, from 1
    };
    std::vector<Row> rows;
    std::vector<StaticType> key_types(keys.size());
    for (std::size_t k = 0; k < keys.size(); k++)
      key_types[k] = keys[k].field ? keys[k].field->type.type : std::nullopt;
    bool complete = true;
    std::size_t position = 0;
    for (pugi::xml_node row : table.children("row")) {
      Row r{{}, row, ++position};
      bool usable = true;
      for (std::size_t k = 0; k < keys.size(); k++) {
        const pugi::xml_node cell = row.child(keys[k].column.c_str());
        if (!cell) {
          // The row has no entry to match on (Transformations.html: "the
          // table entries used for matching").
          error(code::kRequired, ctx, row, "the row has no cell <" + keys[k].column + "> to match on");
          usable = false;
          continue;
        }
        types::Value v;
        const StaticType vt = document_value(ctx, cell, keys[k].field ? keys[k].field->type.type : std::nullopt,
                                             xml::text(cell), "cell <" + keys[k].column + ">", keys[k].field, &v);
        category_blanks(ctx, cell, keys[k].field, xml::text(cell), "MapValues key cell <" + keys[k].column + ">");
        if (!vt) {
          usable = false;
          complete = false;
          continue;
        }
        if (key_types[k] && *vt != *key_types[k]) key_types[k] = least_restrictive(key_types[k], vt).type;
        r.key.push_back(v);
      }
      if (const pugi::xml_node out = row.child(std::string(*output).c_str())) {
        const std::string text = xml::text(out);
        strict_value(ctx, out, type, text, "cell <" + std::string(*output) + ">");
        derived_value_blanks(ctx, node, out, type, text, "MapValues output cell <" + std::string(*output) + ">");
      }
      if (usable && r.key.size() == keys.size()) rows.push_back(std::move(r));
    }
    if (!complete) return {type};
    // Keys are of one type per column (the binder casts them at load, §2.7).
    std::string scratch;
    for (Row& r : rows)
      for (std::size_t k = 0; k < keys.size(); k++)
        if (key_types[k])
          r.key[k] = types::cold::cast(ColdPathIssuer::make(), *key_types[k], r.key[k], parse_ctx_, scratch);
    struct KeyVecHash {
      std::size_t operator()(const std::vector<types::Value>& v) const {
        std::size_t h = 0;
        for (const auto& x : v) h = h * 1000003u ^ types::KeyHash{}(x);
        return h;
      }
    };
    struct KeyVecEqual {
      bool operator()(const std::vector<types::Value>& a, const std::vector<types::Value>& b) const {
        for (std::size_t i = 0; i < a.size(); i++)
          if (!types::KeyEqual{}(a[i], b[i])) return false;
        return true;
      }
    };
    // P6.62 (decision (27a)): the rule and its message are the engine's
    // (OneRowPerKey; expression/mapvalues.h), over the binder's typed keys.
    std::vector<std::string> columns;
    for (const Column& c : keys) columns.push_back(c.column);
    OneRowPerKey<std::unordered_map<std::vector<types::Value>, FirstRow, KeyVecHash, KeyVecEqual>> seen(columns);
    for (const Row& r : rows) {
      // P6.63 (decision (28b)): the engine's rule and message
      // (is_nan_key_text, mapvalues_nan_key_message), at the row's line.
      const auto nan = std::find_if(keys.begin(), keys.end(), [&](const Column& c) {
        return is_nan_key_text(xml::text(r.node.child(c.column.c_str())), c.field ? c.field->type.type : std::nullopt);
      });
      if (nan != keys.end()) {
        error(code::kKeyNaN, ctx, r.node, mapvalues_nan_key_message(r.position, r.node, nan->column));
        continue;
      }
      if (const auto twice = seen.add(r.key, r.node, r.position)) error(code::kKeyDuplicate, ctx, r.node, *twice);
    }
    return {type};
  }

  Typed bind_textindex(Ctx& ctx, pugi::xml_node node) {
    const auto f = attr(node, "textField");
    if (!f) {
      error(code::kRequired, ctx, node, "attribute textField is required (pmml-4-4.xsd)");
    } else if (const Binding* b = resolve(ctx, node, *f); b && b->type.type && *b->type.type != TypeId::String) {
      // §3.4: "textField must be string".
      error(code::kTypeParam, ctx, node,
            "textField " + detail::quoted(*f) + " is " + std::string(type_name(*b->type.type)) +
                "; TextIndex indexes text (§3.4)");
    }
    enum_attr(ctx, node, "localTermWeights",
              {"termFrequency", "binary", "logarithmic", "augmentedNormalizedTermFrequency"});
    enum_attr(ctx, node, "countHits", {"allHits", "bestHits"});
    bool_attr(ctx, node, "isCaseSensitive");
    int_attr(ctx, node, "maxLevenshteinDistance");
    pugi::xml_node term;
    for (pugi::xml_node c : node.children()) {
      if (c.type() != pugi::node_element) continue;
      if (detail::is_expression(c.name())) {
        if (!term) term = c;
      } else if (!detail::one_of(c.name(), {"Extension", "TextIndexNormalization"})) {
        note_unsupported(ctx, c, "not TextIndex content");
      }
    }
    if (term)
      bind_expression(ctx, term, TypeId::String);
    else
      error(code::kRequired, ctx, node, "the term EXPRESSION is required (Transformations.html)");
    return {TypeId::Double};
  }

  // ---------------------------------------------------------------- Apply (§4)
  // Q6, P6.22: ordering over an operand whose field defines no order.
  void check_order_operand(Ctx& ctx, pugi::xml_node node, const Binding* field, const std::string& what) {
    if (!field || !field->type.optype) return;
    if (td_derived_field(node)) {
      // P6.22, decision (10m): a TransformationDictionary body is evaluated
      // by each model with its own view of the field it names
      // (categorical_in_view: a DataField through its MiningField, whose
      // optype "overrides the corresponding value in the DataField",
      // MiningSchema.html; a TD DerivedField, or a LocalTransformations
      // DerivedField of the model that shadows the name): checked once the
      // models are bound, for the models that evaluate the DerivedField
      // (flush_td_categorical_orderings; the engine's load_scope.h
      // check_td_orderings_in).
      td_orderings_.push_back(TdOrdering{ctx, node, field, what});
    } else if (is_categorical_field(field)) {
      // P6.22 (decided 2026-11-21, (9k)): DataDictionary.html "Categorical
      // field values can only be tested for equality", a load error (the
      // engine's: fn/apply_node.h, core/predicatebuilder.h). P6.38, decision
      // (13v): a LocalTransformations DerivedField no model element
      // instantiates (bind/evaluation_order.h local_instantiated: none
      // references it, or one of its inputs is not there) orders nothing.
      if (const pugi::xml_node local = local_derived_field(node); local && !local_instantiated(local)) return;
      error(code::kCategoricalOrdering, ctx, node, what + ": " + categorical_ordering(field->name));
      return;
    }
    if (*field->type.optype == OpType::Ordinal && field->type.type == TypeId::String && !field->type.has_values) {
      // DataDictionary.html: "Ordinal DataFields of type string must always
      // specify the order explicitly via respective Value elements".
      warning(code::kOrdinalNoValues, ctx, node,
              what + " orders ordinal string field " + detail::quoted(field->name) +
                  " that has no Value elements (DataDictionary.html: \"Ordinal DataFields of type string must "
                  "always specify the order explicitly\"; code-unit order, Q6)");
    }
  }

  // §2.7: may values of these types be compared for this purpose?
  void check_comparable(Ctx& ctx, pugi::xml_node node, bool ordering, const Typed& a, const Typed& b,
                        const std::string& what) {
    if (!a.type || !b.type) return;
    const TypeId x = *a.type, y = *b.type;
    if ((x == TypeId::Boolean) != (y == TypeId::Boolean)) {
      // Functions.html: "boolean dataTypes can not be mixed with other types
      // in a defined function without explicitly defining the expected
      // output dataType" (Q7: load error).
      error(code::kTypeBooleanMixed, ctx, node,
            what + " compares " + std::string(type_name(x)) + " with " + std::string(type_name(y)) +
                " (Functions.html: boolean \"can not be mixed with other types\", Q7)");
      return;
    }
    if (ordering && order_mixed(x, y)) {
      // §2.7: string x number ordering is a load error (P2.7; typing.h
      // order_mixed, raised at load by the Apply constructor).
      error(code::kTypeOrderMixed, ctx, node,
            what + " orders " + std::string(type_name(x)) + " against " + std::string(type_name(y)) +
                " (§2.7; DataDictionary.html: \"Categorical field values can only be tested for equality\")");
      return;
    }
    if (ordering) {
      check_order_operand(ctx, node, a.field, what);
      if (b.field != a.field) check_order_operand(ctx, node, b.field, what);
    }
  }

  // D47 (P6.9, P6.12): an ordering follows the declared Values of its first
  // FieldRef operand that has them, of any type (the engine's choice,
  // fn/apply_node.h); a Constant operand outside them has no place in that
  // order, a load error. A string is placed by its text, a number by its
  // value (types::same_member: the Constant 2.0 is the integer Value 2). A
  // Constant with missing="true" has no value to place; one that is no value
  // of its type is its own error.
  void check_ordinal_constants(Ctx& ctx, pugi::xml_node node, const std::vector<pugi::xml_node>& args,
                               const std::vector<Typed>& types, const std::string& what) {
    const Binding* field = nullptr;
    std::optional<DeclaredOrder> order;
    for (std::size_t i = 0; i < args.size() && !order; i++)
      if (std::string_view(args[i].name()) == "FieldRef" && types[i].field) {
        // P6.65: the engine refuses an order that lists a value twice where
        // it builds it (ordinal_declaration), for the same FieldRef.
        report_ordinal_order_repeat(ctx, types[i].field);
        order = read_declared_order(types[i].field, parse_ctx_);
        field = types[i].field;
      }
    if (!order) return;
    const TypeId field_type = *field->type.type;
    for (std::size_t i = 0; i < args.size(); i++) {
      const pugi::xml_node a = args[i];
      if (std::string_view(a.name()) != "Constant") continue;
      bool missing = false;
      if (const auto m = attr(a, "missing"); m && lexical::parse_boolean(*m, missing) && missing) continue;
      const std::string text = xml::text(a, xml::Blanks::Keep);
      bool known = false;
      if (field_type == TypeId::String) {
        known = std::find(order->values.begin(), order->values.end(), text) != order->values.end();
      } else {
        if (!types[i].type) continue;
        const types::Value v = parse_constant(*types[i].type, text, parse_ctx_);
        if (types::is_invalid(v) || types::is_missing(v)) continue;
        known = in_order(v, order->members);
      }
      if (!known)
        error(code::kOrdinalValueUnknown, ctx, node,
              what + ": " + ordinal_value_unknown(text, field->name, order->values));
    }
  }

  Typed bind_apply(Ctx& ctx, pugi::xml_node node) {
    const auto function = attr(node, "function");
    // "children after Extension*" (B25).
    std::vector<pugi::xml_node> args;
    for (pugi::xml_node c : node.children()) {
      if (c.type() != pugi::node_element || std::string_view(c.name()) == "Extension") continue;
      args.push_back(c);
    }
    enum_attr(ctx, node, "invalidValueTreatment", {"returnInvalid", "asIs", "asMissing", "asValue"});
    if (attr(node, "invalidValueTreatment") && *attr(node, "invalidValueTreatment") == "asValue")
      // Functions.html describes returnInvalid, asMissing and asIs for an
      // Apply; asValue needs an invalidValueReplacement, which Apply has not
      // (§4.3: "asValue on an Apply stays a load error").
      error(code::kForbidden, ctx, node,
            "invalidValueTreatment=\"asValue\" needs a replacement value, which Apply does not have (§4.3)");
    if (!function) {
      error(code::kRequired, ctx, node, "attribute function is required (pmml-4-4.xsd)");
      for (auto a : args) bind_expression(ctx, a, std::nullopt);
      return {};
    }
    const fn::Signature* sig = fn::find(*function);
    if (!sig) {
      for (auto a : args) bind_expression(ctx, a, std::nullopt);
      if (auto it = user_functions_.find(std::string(*function)); it != user_functions_.end()) {
        unsupported(code::kUnsupportedUserFunction, ctx, node,
                    "applies DefineFunction " + detail::quoted(*function) + ", out of scope (§3.4)");
        return {attr(it->second, "dataType") ? declared_type(ctx, it->second, false) : std::nullopt};
      }
      const std::string_view hint = fn::hint_for(*function);
      // FieldScope.html: DerivedFields that "apply undefined functions are
      // not valid PMML".
      error(code::kFunctionUnknown, ctx, node,
            "function " + detail::quoted(*function) + " is not a PMML built-in and no DefineFunction defines it" +
                (hint.empty() ? std::string() : "; " + std::string(hint)));
      return {};
    }
    // Arity (§4.2).
    const std::size_t n = args.size();
    if (!arity_fits(*sig, n)) error(code::kArity, ctx, node, arity_mismatch(*sig, n));
    std::vector<Typed> types(n);
    bool temporal = false;
    for (std::size_t i = 0; i < n; i++) {
      const fn::Param p = sig->param(i);
      types[i] = bind_expression(ctx, args[i], parameter_type(*sig, i));  // S2
      check_param(ctx, node, *sig, i, p, args[i], types[i], temporal);
    }
    if (temporal)
      unsupported(code::kUnsupportedFunction, ctx, node,
                  std::string(sig->name) + " takes a date or time, carried as double until P10 (Q8)");
    // Comparisons (§2.7).
    const std::string_view name = sig->name;
    if (sig->params[0] == fn::Param::Comparable && n >= 2) {
      const std::string what = "Apply " + detail::quoted(name);
      const bool ordering = is_ordering(name);
      for (std::size_t i = 1; i < n; i++) check_comparable(ctx, node, ordering, types[0], types[i], what);
      if (ordering && n == 2 && same_kind(types[0].type, types[1].type))
        check_ordinal_constants(ctx, node, args, types, what);
      // Decided 2026-11-21 after P6.13 (g): a string Constant compared with a
      // FieldRef to a categorical string input is read without its trailing
      // blanks (bind/load_scope.h compared_constant_text).
      for (std::size_t i = 0; i < n; i++) {
        if (std::string_view(args[i].name()) != "Constant" || types[i].type != TypeId::String) continue;
        const std::string text = xml::text(args[i], xml::Blanks::Keep);  // P6.20 (B72), as bind_constant
        if (!lexical::has_trailing_blank(text)) continue;
        // The FieldRef the engine reads it against: the first to a
        // categorical string input, else the first to a DataField from a TD
        // body (deferred to the models' views, category_blanks).
        const Binding* against = nullptr;
        for (std::size_t j = 0; j < n && !against; j++)
          if (j != i && std::string_view(args[j].name()) == "FieldRef" && is_categorical_string_value(types[j].field))
            against = types[j].field;
        for (std::size_t j = 0; j < n && !against; j++)
          if (j != i && std::string_view(args[j].name()) == "FieldRef" && types[j].field &&
              types[j].field->origin == Origin::DataField && td_derived_field(args[j]))
            against = types[j].field;
        if (against) category_blanks(ctx, args[i], against, text, "Apply " + detail::quoted(name) + " Constant");
      }
    }
    // Result (§4.1, typing.h apply_result_type, shared with the engine's load).
    std::vector<StaticType> arg_types(n);
    for (std::size_t i = 0; i < n; i++) arg_types[i] = types[i].type;
    const ApplyType applied = apply_result_type(*sig, arg_types);
    StaticType result = applied.type;
    // P6.21 (B73): a boolean and another branch are a string where the value
    // is taken as one, the expected output dataType being explicitly defined
    // (typing.h boolean_mixed_if_type); elsewhere no common type.
    // Elsewhere it is a load error, the engine's too (P6.70, B75,
    // boolean_mixed_if_refused).
    if (applied.boolean_mixed) {
      result = boolean_mixed_if_type(node, enclosing_datatype(node));
      if (const auto refused = boolean_mixed_if_refused(node, applied, types[1].type, types[2].type))
        error(code::kTypeBooleanMixed, ctx, node, *refused);
    }
    // §3.4: "mapMissingTo, defaultValue (xs:string) parsed as the Apply's
    // result type".
    if (const auto mm = attr(node, "mapMissingTo")) {
      strict_value(ctx, node, result, *mm, "mapMissingTo");
      derived_value_blanks(ctx, node, node, result, *mm, "Apply@mapMissingTo");
    }
    if (const auto dv = attr(node, "defaultValue")) {
      strict_value(ctx, node, result, *dv, "defaultValue");
      derived_value_blanks(ctx, node, node, result, *dv, "Apply@defaultValue");
    }
    return {result};
  }

  void check_param(Ctx& ctx, pugi::xml_node apply, const fn::Signature& sig, std::size_t i, fn::Param p,
                   pugi::xml_node arg, const Typed& t, bool& temporal) {
    // Built only for a message (the binder runs at every load).
    const auto what = [&] {
      return "argument " + std::to_string(i + 1) + " of " + std::string(sig.name) + " is " + type_name(t.type);
    };
    if (p == fn::Param::Temporal) {
      temporal = true;
      return;
    }
    if (p == fn::Param::FieldRef) {
      // isValid/isNotValid: "ParameterField name=\"field\"" -- the validity
      // of a field value (§4.2 "field reference").
      if (std::string_view(arg.name()) != "FieldRef")
        error(code::kTypeParam, ctx, apply,
              "argument " + std::to_string(i + 1) + " of " + std::string(sig.name) +
                  " is not a FieldRef; it tests the validity of a field (BuiltinFunctions.html)");
      return;
    }
    if (!t.type || p == fn::Param::Any || p == fn::Param::Comparable) return;
    const TypeId x = *t.type;
    const bool boolean = x == TypeId::Boolean;
    switch (p) {
      case fn::Param::Numeric:
      case fn::Param::Double:
        if (boolean)
          error(code::kTypeBooleanMixed, ctx, apply,
                what() +
                    ", where a number is expected (Functions.html: boolean \"can not be mixed with other types\", "
                    "Q7)");
        else if (!is_numeric(x))
          // §2.5: "no arithmetic accepts" string.
          error(code::kTypeParam, ctx, apply, what() + ", where a number is expected (§2.5)");
        return;
      case fn::Param::Integer:
        if (boolean)
          error(code::kTypeBooleanMixed, ctx, apply,
                what() + ", where an integer is expected (Functions.html: boolean \"can not be mixed\", Q7)");
        else if (x != TypeId::Integer)
          // The pseudo-declaration declares dataType="integer"; Functions.html:
          // "a double expression can not be implicitly cast as an integer".
          error(code::kTypeParam, ctx, apply,
                what() +
                    ", where the parameter is declared integer (Functions.html: \"a double expression can not "
                    "be implicitly cast as an integer\")");
        return;
      case fn::Param::String:
        // Numbers cast to string toward less restriction ("string double
        // float integer"); boolean is outside the list.
        if (boolean)
          error(code::kTypeBooleanMixed, ctx, apply,
                what() + ", where a string is expected (Functions.html: boolean \"can not be mixed\", Q7)");
        return;
      case fn::Param::Boolean:
        // For if's condition the engine's load raises the same error
        // (load_scope.h if_condition_message, design item P4.3c, B53).
        if (!boolean)
          error(code::kTypeBooleanMixed, ctx, apply,
                what() +
                    ", where the parameter is declared boolean (Functions.html: boolean \"can not be mixed with "
                    "other types\", Q7)");
        return;
      default:
        return;
    }
  }

  // ---------------------------------------------------------------- predicates
  void bind_predicate(Ctx& ctx, pugi::xml_node node) {
    const std::string_view n = node.name();
    if (n == "True" || n == "False") return;
    if (n == "SimplePredicate") return bind_simple_predicate(ctx, node);
    if (n == "SimpleSetPredicate") return bind_set_predicate(ctx, node);
    if (n == "CompoundPredicate") {
      enum_attr(ctx, node, "booleanOperator", {"or", "and", "xor", "surrogate"}, true);
      std::size_t count = 0;
      for (pugi::xml_node c : node.children()) {
        if (c.type() != pugi::node_element || std::string_view(c.name()) == "Extension") continue;
        count++;
        bind_predicate(ctx, c);
      }
      // pmml-4-4.xsd: CompoundPredicate holds PREDICATE minOccurs="2".
      if (count < 2)
        error(code::kRequired, ctx, node,
              "has " + std::to_string(count) + " predicate" + (count == 1 ? "" : "s") +
                  "; at least two are required (pmml-4-4.xsd)");
      return;
    }
    note_unsupported(ctx, node, "not a PREDICATE");
  }

  // The PREDICATE child of a Node, Segment, rule or Scorecard Attribute.
  void bind_predicate_child(Ctx& ctx, pugi::xml_node owner) {
    for (pugi::xml_node c : owner.children())
      if (c.type() == pugi::node_element && detail::is_predicate(c.name())) return bind_predicate(ctx, c);
    error(code::kRequired, ctx, owner, "a PREDICATE is required (pmml-4-4.xsd)");
  }

  void bind_simple_predicate(Ctx& ctx, pugi::xml_node node) {
    const auto f = attr(node, "field");
    const Binding* b = nullptr;
    if (!f)
      error(code::kRequired, ctx, node, "attribute field is required (pmml-4-4.xsd)");
    else
      b = resolve(ctx, node, *f);
    const auto op = enum_attr(
        ctx, node, "operator",
        {"equal", "notEqual", "lessThan", "lessOrEqual", "greaterThan", "greaterOrEqual", "isMissing", "isNotMissing"},
        true);
    if (!op) return;
    const auto value = attr(node, "value");
    // TreeModel.html: "If the operator is isMissing or isNotMissing, the
    // attribute value must not appear. With all other operators, however,
    // the attribute value is required."
    if (*op == "isMissing" || *op == "isNotMissing") {
      if (value)
        error(code::kForbidden, ctx, node,
              "attribute value must not appear with operator " + detail::quoted(*op) + " (TreeModel.html)");
      return;
    }
    if (!value) {
      error(code::kRequired, ctx, node,
            "attribute value is required with operator " + detail::quoted(*op) + " (TreeModel.html)");
      return;
    }
    if (!b) return;
    // §3.4: "value read by the rule above"; the comparison then follows §2.7.
    document_value(ctx, node, b->type.type, *value, "value", b);
    category_blanks(ctx, node, b, *value, "SimplePredicate@value");
    if (detail::one_of(*op, {"lessThan", "lessOrEqual", "greaterThan", "greaterOrEqual"})) {
      check_order_operand(ctx, node, b, "operator " + detail::quoted(*op));
      // D47 (P6.9, P6.12): the value must have a place in the field's
      // declared order: a string by its text, a number by its value read
      // by the K1 rule (a value that is no value of the type is
      // document_value's error above).
      // P6.65: an order that lists a value twice is the engine's load error
      // where it builds the order (ordinal_declaration).
      report_ordinal_order_repeat(ctx, b);
      if (const auto order = read_declared_order(b, parse_ctx_)) {
        bool known = true;
        if (b->type.type == TypeId::String) {
          known = std::find(order->values.begin(), order->values.end(), *value) != order->values.end();
        } else {
          const DocumentValue v = read_document_text(*b->type.type, *value, parse_ctx_);
          known = v.rule == TextRule::Malformed || in_order(v.value, order->members);
        }
        if (!known)
          error(code::kOrdinalValueUnknown, ctx, node,
                "operator " + detail::quoted(*op) + ": value " + ordinal_value_unknown(*value, b->name, order->values));
      }
    }
  }

  void bind_set_predicate(Ctx& ctx, pugi::xml_node node) {
    const auto f = attr(node, "field");
    const Binding* b = nullptr;
    if (!f)
      error(code::kRequired, ctx, node, "attribute field is required (pmml-4-4.xsd)");
    else
      b = resolve(ctx, node, *f);
    enum_attr(ctx, node, "booleanOperator", {"isIn", "isNotIn"}, true);
    const pugi::xml_node array = node.child("Array");
    if (!array) {
      error(code::kRequired, ctx, node, "an Array is required (pmml-4-4.xsd)");
      return;
    }
    enum_attr(ctx, array, "type", {"int", "real", "string"}, true);
    if (!b || !b->type.type) return;
    // §3.4: "Array members read by the rule above"; a NaN member can match
    // nothing (§2.7, D26).
    std::size_t index = 0;
    for (const std::string& member : split_array(xml::text(array))) {
      index++;
      types::Value v;
      const StaticType vt =
          document_value(ctx, array, b->type.type, member, "Array member " + std::to_string(index), b, &v);
      category_blanks(ctx, array, b, member, "SimpleSetPredicate Array member " + std::to_string(index));
      if (!vt) continue;
      // P6.63 (decision (28b)): the engine's rule and message
      // (is_nan_key_text, simple_set_nan_member_message), at the Array's line.
      if (is_nan_key_text(member, b->type.type))
        error(code::kKeyNaN, ctx, array, simple_set_nan_member_message(*f, index, member));
    }
  }

  // ---------------------------------------------------------------- models
  static std::string model_label(pugi::xml_node model, const std::string& prefix) {
    std::string s = prefix.empty() ? std::string() : prefix + " > ";
    s += model.name();
    if (const auto name = attr(model, "modelName")) s += " " + detail::quoted(*name);
    return s;
  }

  // "Segment \"3\"", or "Segment #k" (the k-th Segment) without an id.
  static std::string segment_label(pugi::xml_node segment) {
    if (const auto id = attr(segment, "id")) return "Segment " + detail::quoted(*id);
    std::size_t k = 0;
    for (pugi::xml_node s = segment; s; s = s.previous_sibling("Segment")) k++;
    return "Segment #" + std::to_string(k);
  }

  // A scope's label (Scope::label), made on first use in Load mode.
  const std::string& label_of(const Scope& s) const {
    if (!s.label.empty() || s.kind == Scope::Kind::Document) return s.label;
    std::string prefix = s.enclosing && s.enclosing->kind == Scope::Kind::Model ? label_of(*s.enclosing) : "";
    if (const pugi::xml_node parent = s.element.parent(); std::string_view(parent.name()) == "Segment")
      prefix += " > " + segment_label(parent);
    s.label = model_label(s.element, prefix);
    return s.label;
  }

  // Design item P6.51 (B125): the references and ids of an AssociationModel
  // the spec constrains. AssociationRules.html:
  //  - "an AssocationModel must not have different instances of Item where
  //    the values of the value, field, and category attribute are all the
  //    same" (W-ITEM-VALUE-TWICE, report mode; the attributes are xs:string
  //    and compared as written, an absent one as absent): both Items are
  //    kept, nothing merges;
  //  - itemRef "Contains the identification of an item"; antecedent "The id
  //    value of the itemset which is the antecedent of the rule", consequent
  //    alike: a reference naming nothing is a load error (design item P6.56,
  //    decision (23a); E-ASSOCIATION-REF-UNKNOWN, in load mode too,
  //    LoadScope::is_load_error; it was P6.51's W-ASSOCIATION-REF-UNKNOWN);
  //  - AssociationRule@id "An identification to uniquely identify an
  //    association rule": two rules of one id are E-KEY-DUPLICATE (P6.56,
  //    decisions (23a) and (14w); it was P6.51's W-RULE-ID-TWICE). Report
  //    mode reports it here; the engine raises it at load
  //    (AssociationModel::parse_rules), as it raises an Item or Itemset id
  //    twice (B123). A rule without id is reported by its position among the
  //    rules, from 1 (AssociationModel::parse_rules, JPMML 1.7.7 alike), so
  //    that position counts as its id.
  // One rule listed twice (the same antecedent and consequent) is not
  // constrained by the spec: both rules are evaluated, as before.
  void check_association_entries(const Ctx& ctx, pugi::xml_node model) {
    std::unordered_set<std::string_view> items, itemsets;
    std::map<std::tuple<std::string_view, std::optional<std::string_view>, std::optional<std::string_view>>,
             std::size_t>
        values;
    std::size_t position = 0;
    // P6.61 (decision (26)): an Item or Itemset id listed twice is the
    // engine's load error (AssociationModel::parse_items, parse_itemsets),
    // by its rule (OneElementPerId); report mode shows it at the later
    // element, the first of each.
    OneElementPerId item_ids("Item", kItemIdBasis), itemset_ids("Itemset", kItemsetIdBasis);
    bool item_twice = false, itemset_twice = false;
    for (pugi::xml_node item = model.child("Item"); item; item = item.next_sibling("Item")) {
      items.insert(item.attribute("id").value());
      if (mode_ != Mode::Report) continue;
      if (!item.attribute("id")) item_twice = true;  // required: the engine refuses it first
      if (!item_twice)
        if (const auto twice = item_ids.add(item.attribute("id").value())) {
          error(code::kKeyDuplicate, ctx, item, *twice);
          item_twice = true;
        }
      const auto key = std::make_tuple(std::string_view(item.attribute("value").value()), attr(item, "field"),
                                       attr(item, "category"));
      if (const auto [it, inserted] = values.emplace(key, ++position); !inserted)
        warning(code::kItemValueTwice, ctx, item,
                "Items " + std::to_string(it->second) + " and " + std::to_string(position) +
                    " have the same value, field and category; both are kept (AssociationRules.html: \"an "
                    "AssocationModel must not have different instances of Item where the values of the value, "
                    "field, and category attribute are all the same\")");
    }
    for (pugi::xml_node set = model.child("Itemset"); set; set = set.next_sibling("Itemset")) {
      itemsets.insert(set.attribute("id").value());
      if (mode_ == Mode::Report && !set.attribute("id")) itemset_twice = true;  // required: refused first
      if (mode_ == Mode::Report && !itemset_twice)
        if (const auto twice = itemset_ids.add(set.attribute("id").value())) {
          error(code::kKeyDuplicate, ctx, set, *twice);
          itemset_twice = true;
        }
      for (pugi::xml_node ref = set.child("ItemRef"); ref; ref = ref.next_sibling("ItemRef"))
        if (const auto id = attr(ref, "itemRef"); id && !items.contains(*id))
          error(code::kAssociationRefUnknown, ctx, ref,
                "itemRef " + detail::quoted_escaped(*id) + " of Itemset " +
                    detail::quoted_escaped(set.attribute("id").value()) +
                    " names no Item of the model (AssociationRules.html: itemRef \"Contains the identification "
                    "of an item\"; P6.56)");
    }
    // P6.62 (decision (27a)): the engine's rule and message
    // (AssociationModel::parse_rules).
    OneRulePerId rule_ids;
    position = 0;
    for (pugi::xml_node rule = model.child("AssociationRule"); rule; rule = rule.next_sibling("AssociationRule")) {
      ++position;
      for (const char* a : {"antecedent", "consequent"})
        if (const auto id = attr(rule, a); id && !itemsets.contains(*id))
          error(code::kAssociationRefUnknown, ctx, rule,
                std::string(a) + " " + detail::quoted_escaped(*id) + " of AssociationRule " + std::to_string(position) +
                    " names no Itemset of the model (AssociationRules.html: " + a +
                    " \"The id value of the itemset which is the " + a + " of the rule\"; P6.56)");
      if (mode_ != Mode::Report) continue;
      if (const auto twice = rule_ids.add(attr(rule, "id"))) error(code::kKeyDuplicate, ctx, rule, *twice);
    }
  }

  // P6.54 (B127, D102): Regression.html, Valid combinations, lists the link
  // methods for "classification with an ordinal target" (">1" tables, "apply
  // norm.method to y1 .. yn to find cumulative probabilities") and
  // "classification with a binary target" ("2", "apply norm.method to y1,
  // p2=1-p1"); a categorical target with more tables has only
  // "softmax,simplemax" and "none", and "classification other any ERROR".
  // The target is ordinal by its optype as the engine reads it,
  // target_data_optype (the model's own target MiningField's optype, else
  // its DataField's; design item P6.59, decision (24b), B136: in a Segment
  // the enclosing MiningModel's MiningField does not apply, as in the engine
  // and JPMML 1.7.7; this read m.target's optype, which a segment's
  // MiningField without optype takes from the enclosing MiningField, so a
  // segment over an ordinal DataField whose MiningModel's MiningField says
  // categorical was refused although the engine scores it as ordinal). A
  // target that names no DataField (a DerivedField of the enclosing model,
  // an earlier segment's OutputField), for which the engine has no optype,
  // keeps the reading of its scope, m.target's (the field's declared
  // optype): such a document loaded at P6.56 and still loads (P6.59 choice
  // (a)). The categories are the RegressionTables ("Let there be N target
  // categories with N RegressionTable elements"). Design item P6.56,
  // decision (23a): a load error, E-NORMALIZATION-LINK-CATEGORICAL, in load
  // mode as in report mode (LoadScope::is_load_error; it was P6.54's warning
  // W-NORMALIZATION-LINK-CATEGORICAL, under which the engine scored the
  // ordinal row's cumulative form).
  void check_regression_normalization(Ctx& ctx, pugi::xml_node model, const Scope& m) {
    if (std::string_view(model.attribute("functionName").value()) != "classification") return;
    const std::string_view method = model.attribute("normalizationMethod").value();
    if (!detail::one_of(method, {"logit", "probit", "cloglog", "loglog", "cauchit"})) return;
    if (const auto optype = target_data_optype(model)) {
      if (*optype == "ordinal") return;
    } else if (m.target && m.target->type.optype == OpType::Ordinal) {
      return;
    }
    std::size_t tables = 0;
    for (pugi::xml_node t = model.child("RegressionTable"); t; t = t.next_sibling("RegressionTable")) ++tables;
    if (tables <= 2) return;
    error(code::kNormalizationLinkCategorical, ctx, model,
          "normalizationMethod=\"" + std::string(method) + "\" with " + std::to_string(tables) +
              " RegressionTables and a target that is not ordinal is no valid combination (Regression.html, Valid "
              "combinations: \"classification with an ordinal target logit, probit, cauchit, cloglog, loglog, none "
              ">1\", \"classification with a binary target logit, probit, cauchit, cloglog, loglog 2\", "
              "\"classification other any ERROR\"; P6.56, D102)");
  }

  // Returns the index of the ModelBinding.
  std::size_t bind_model(pugi::xml_node node, Scope& parent, Scope* parent_model, const std::string& prefix) {
    Scope& m =
        new_scope(Scope::Kind::Model, &parent, mode_ == Mode::Report ? model_label(node, prefix) : std::string(), node);
    element_scopes_.emplace(node.internal_object(), &m);
    const std::size_t index = models_.size();
    models_.push_back(ModelBinding{m.id, node.name(), {}, {}, {}});
    Ctx ctx;
    ctx.model = &m;
    enum_attr(ctx, node, "functionName",
              {"associationRules", "sequences", "classification", "regression", "clustering", "timeSeries", "mixed"},
              true);

    // MiningSchema.html: "All data entering a model must pass through the
    // MiningSchema."
    const pugi::xml_node schema = node.child("MiningSchema");
    if (schema)
      bind_mining_schema(ctx, schema, m, parent_model);
    else
      error(code::kRequired, ctx, node, "a MiningSchema is required (pmml-4-4.xsd)");

    // Phase 1 of LocalTransformations and Output (§3.5).
    std::vector<Binding*> locals, outputs;
    const pugi::xml_node lt = node.child("LocalTransformations");
    if (lt) declare_locals(ctx, lt, m, locals);
    const pugi::xml_node output = node.child("Output");
    if (output) declare_outputs(ctx, output, m, outputs);

    // Phase 2 of LocalTransformations.
    for (Binding* b : locals) {
      Ctx body = ctx;
      body.current = b;
      body.set_where(b->declaration);
      body.enclosing = b->type.type;
      bind_derived_body(body, *b);
    }
    models_[index].derived_order = check_cycles(locals, &m);

    // P6.42 (D90): the model's target is its target MiningField
    // (target_mining_field, the engine's MiningSchema::target_name too); a
    // Target never makes another field the target (bind_targets).
    if (const pugi::xml_node target = target_mining_field(schema)) {
      const auto it = m.mining.find(target.attribute("name").value());
      if (it != m.mining.end()) m.target = it->second;
    }
    // P6.46: which targets a NeuralNetwork predicts, before its Targets
    // (bind_targets: the Target of another predicted target applies).
    if (std::string_view(node.name()) == "NeuralNetwork") check_neural_targets(ctx, node, m);
    // P6.56: both raise load errors, so they run in load mode too.
    if (std::string_view(node.name()) == "AssociationModel") check_association_entries(ctx, node);
    if (std::string_view(node.name()) == "RegressionModel") check_regression_normalization(ctx, node, m);
    if (const pugi::xml_node targets = node.child("Targets")) bind_targets(ctx, targets, m);
    // P6.28: a predictedValue OutputField's value is a class of its target.
    for (Binding* o : outputs)
      if (attr(o->declaration, "feature").value_or("predictedValue") == "predictedValue")
        o->predicts = output_target(o->declaration);

    // The model element's own field references.
    resolve_field_attributes(ctx, node);

    // The body.
    for (pugi::xml_node child : node.children()) {
      if (child.type() != pugi::node_element) continue;
      const std::string_view n = child.name();
      if (detail::one_of(n, {"MiningSchema", "LocalTransformations", "Output", "Targets", "Extension"})) continue;
      if (detail::one_of(n, {"ModelStats", "ModelExplanation", "ModelVerification"})) {
        note_unsupported(ctx, child, "statistics and verification data, not used in scoring");
        continue;
      }
      if (n == "Segmentation") {
        bind_segmentation(ctx, child, m, index);
        continue;
      }
      if (detail::is_model_element(n)) {
        // AnomalyDetectionModel: "whose inner model is a child scope" (§5.2).
        const std::size_t c = bind_model(child, m, &m, mode_ == Mode::Report ? m.label : std::string());
        models_[index].children.push_back(c);
        continue;
      }
      if (mode_ == Mode::Load) continue;  // the engine resolves the body's names (lookup())
      visit_body(ctx, child);
    }

    // Phase 2 of Output.
    for (Binding* b : outputs) bind_output_body(ctx, *b, m);
    models_[index].output_order = check_cycles(outputs, &m);
    // P6.61 (decision (26)): the engine's duplicate-entry load errors of the
    // model's body (Load mode leaves them to the engine).
    if (mode_ == Mode::Report) report_engine_entries(ctx, node, m);
    flush_unsupported(m);
    return index;
  }

  void bind_mining_schema(Ctx& ctx, pugi::xml_node schema, Scope& m, Scope* parent_model) {
    std::uint32_t index = 0;
    for (pugi::xml_node mf : schema.children()) {
      if (mf.type() != pugi::node_element) continue;
      if (std::string_view(mf.name()) == "Extension") continue;
      if (std::string_view(mf.name()) != "MiningField") {
        note_unsupported(ctx, mf, "MiningSchema content other than MiningField");
        continue;
      }
      Ctx fctx = ctx;
      fctx.set_where(mf);
      const auto name = attr(mf, "name");
      if (!name) {
        error(code::kRequired, fctx, mf, "attribute name is required (pmml-4-4.xsd)");
        continue;
      }
      const std::string_view key = *name;
      // FieldScope.html: "The names of MiningFields cannot be re-used within
      // the same model element."
      if (m.mining.count(key)) {
        error(code::kNameDuplicate, fctx, mf,
              "MiningField " + detail::quoted(*name) +
                  " appears twice (FieldScope.html: \"The names of MiningFields cannot be re-used within the same "
                  "model element\")");
        continue;
      }
      const Binding* source = resolve_mining_source(fctx, mf, key, parent_model);
      FieldType type = source ? source->type : FieldType{};
      // The attributes present, in one pass: every reader below is skipped for
      // an absent attribute, which it would only have looked for (a
      // MiningField has a dozen optional attributes and usually one or two).
      enum : unsigned {
        kOptype = 1,
        kInvalid = 2,
        kMissingTreatment = 4,
        kOutliers = 8,
        kImportance = 16,
        kMissingReplacement = 32,
        kInvalidReplacement = 64,
        kLow = 128,
        kHigh = 256,
        kOther = 512
      };
      unsigned present = 0;
      for (pugi::xml_attribute a = mf.first_attribute(); a; a = a.next_attribute()) {
        const std::string_view an = a.name();
        if (an == "name" || an == "usageType") continue;
        present |= an == "optype"                    ? kOptype
                   : an == "invalidValueTreatment"   ? kInvalid
                   : an == "missingValueTreatment"   ? kMissingTreatment
                   : an == "outliers"                ? kOutliers
                   : an == "importance"              ? kImportance
                   : an == "missingValueReplacement" ? kMissingReplacement
                   : an == "invalidValueReplacement" ? kInvalidReplacement
                   : an == "lowValue"                ? kLow
                   : an == "highValue"               ? kHigh
                                                     : kOther;
      }
      const bool plain = present == 0;  // no attribute but name and usageType
      if (plain) {
        // The MiningFields of a typical forest: no treatment and nothing else
        // to check -- the source's type, and an alias of its slot (§3.2
        // "Aliasing"). The general path below reads every attribute.
        const auto usage = enum_attr(
            fctx, mf, "usageType",
            {"active", "predicted", "target", "supplementary", "group", "order", "frequencyWeight", "analysisWeight"});
        const bool target_usage = usage && (*usage == "target" || *usage == "predicted");
        if (mode_ == Mode::Load && source && !target_usage) {
          // Load mode keeps no FrameLayout of its own (the engine's slots are
          // the Indexer's until P7): a pass-through is its source.
          m.mining.emplace(key, const_cast<Binding*>(source));
          mining_category_blanks(fctx, mf, source, source);
          index++;
          continue;
        }
        Binding& b = declare(std::string(key), Origin::MiningField, Container::MiningSchema, type, m, mf, index++);
        b.source = source;
        b.state = Binding::State::Typed;
        b.target_usage = usage && (*usage == "target" || *usage == "predicted");
        m.mining.emplace(key, &b);
        mining_category_blanks(fctx, mf, &b, source);
        if (source) layout_.slots[b.slot].alias_of = source->slot;
        continue;
      }
      const auto usage = enum_attr(
          fctx, mf, "usageType",
          {"active", "predicted", "target", "supplementary", "group", "order", "frequencyWeight", "analysisWeight"});
      const auto optype = present & kOptype ? declared_optype(fctx, mf, false) : std::nullopt;
      if (optype) type.optype = optype;
      const auto invalid = present & kInvalid ? enum_attr(fctx, mf, "invalidValueTreatment",
                                                          {"returnInvalid", "asIs", "asMissing", "asValue"})
                                              : std::nullopt;
      if (present & kMissingTreatment)
        enum_attr(fctx, mf, "missingValueTreatment",
                  {"asIs", "asMean", "asMode", "asMedian", "asValue", "returnInvalid"});
      const auto outliers = present & kOutliers
                                ? enum_attr(fctx, mf, "outliers", {"asIs", "asMissingValues", "asExtremeValues"})
                                : std::nullopt;
      if (present & kImportance) number_attr(fctx, mf, "importance");
      // MiningSchema.html: "asValue specifies that an invalid input value
      // should be replaced with the value specified by attribute
      // invalidValueReplacement which must be present in this case, or the
      // PMML is invalid."
      if (invalid && *invalid == "asValue" && !(present & kInvalidReplacement))
        error(code::kRequired, fctx, mf,
              "invalidValueTreatment=\"asValue\" without invalidValueReplacement (MiningSchema.html: \"which must be "
              "present in this case, or the PMML is invalid\")");
      // §3.4: replacements are read by the K1 rule; a value that is not of the
      // field's type widens the slot (N3, W-SLOT-WIDENED).
      const StaticType field_type = type.type;
      for (const char* rep : {"missingValueReplacement", "invalidValueReplacement"}) {
        if (!(present & (kMissingReplacement | kInvalidReplacement))) break;
        const auto text = attr(mf, rep);
        if (!text || !field_type) continue;
        const DocumentValue v = read_document_text(*field_type, *text, parse_ctx_);
        if (v.rule == TextRule::Malformed) {
          error(code::kValueMalformed, fctx, mf,
                std::string(rep) + "=" + detail::quoted(*text) + " is not a value of " +
                    std::string(type_name(*field_type)) + " field " + detail::quoted(*name) + " (§3.4)");
        } else if (v.rule == TextRule::AsDouble) {
          type.type = least_restrictive(type.type, TypeId::Double).type;
          warning(code::kSlotWidened, fctx, mf,
                  std::string(rep) + "=" + detail::quoted(*text) + " is not an integer: the slot of integer field " +
                      detail::quoted(*name) + " is widened to double (§3.4, N3, D22)");
        }
      }
      // MiningSchema.html: "At least one of those values is required when
      // outlierTreatmentMethod="asExtremeValues" or
      // outlierTreatmentMethod="asMissingValues"" (P6.26, B31; the engine's
      // load error is MiningField::check_outlier_bounds).
      if (outliers && *outliers != "asIs" && !(present & (kLow | kHigh)))
        error(code::kRequired, fctx, mf,
              "outliers=" + detail::quoted(*outliers) +
                  " without lowValue or highValue (MiningSchema.html: \"At least one of those values is required\")");
      // MiningSchema.html: "Outliers are valid numeric values": a string or
      // boolean field has none, so its treatment treats nothing (P6.26, B81,
      // D67; the engine's MiningField clears hasOutlierTreatment).
      if (outliers && *outliers != "asIs" && (field_type == TypeId::String || field_type == TypeId::Boolean))
        warning(code::kOutliersNotNumeric, fctx, mf,
                "outliers=" + detail::quoted(*outliers) + " on " + std::string(type_name(*field_type)) + " field " +
                    detail::quoted(*name) +
                    ": no value is an outlier (MiningSchema.html: \"Outliers are valid numeric values\")");
      const auto low = present & kLow ? number_attr(fctx, mf, "lowValue") : std::nullopt;
      const auto high = present & kHigh ? number_attr(fctx, mf, "highValue") : std::nullopt;
      if (outliers && *outliers == "asExtremeValues" && field_type == TypeId::Integer) {
        for (const auto& bound : {low, high})
          if (bound && std::trunc(*bound) != *bound) {
            type.type = TypeId::Double;
            warning(code::kSlotWidened, fctx, mf,
                    "an asExtremeValues bound is not an integer: the slot of integer field " + detail::quoted(*name) +
                        " is widened to double (§3.4, N3, D22)");
            break;
          }
      }
      const bool target_usage = usage && (*usage == "target" || *usage == "predicted");
      if (mode_ == Mode::Load && source && !target_usage && type.type == source->type.type &&
          type.optype == source->type.optype) {
        // Load mode: the field reads its source with the source's type (its
        // treatments are the engine's MiningField's): a pass-through, as above.
        // A MiningField whose optype differs from its source's is not one:
        // MiningSchema.html, optype: "overrides the corresponding value in
        // the DataField", and the model's ordinal comparisons read it
        // (bind::ordinal_declaration, P6.3).
        m.mining.emplace(key, const_cast<Binding*>(source));
        mining_category_blanks(fctx, mf, source, source);
        index++;
        continue;
      }
      Binding& b = declare(std::string(key), Origin::MiningField, Container::MiningSchema, type, m, mf, index++);
      b.source = source;
      b.state = Binding::State::Typed;
      b.target_usage = target_usage;
      m.mining.emplace(key, &b);
      mining_category_blanks(fctx, mf, &b, source);
      // §3.2 "Aliasing": no treatment attributes -> an alias of the parent's
      // slot.
      const bool treats = (present & (kMissingReplacement | kInvalidReplacement | kLow | kHigh)) ||
                          (invalid && *invalid != "returnInvalid") || (outliers && *outliers != "asIs") || optype;
      if (source && !treats) layout_.slots[b.slot].alias_of = source->slot;
    }
  }

  // MiningSchema.html: "name: symbolic name of field, must refer to a field
  // in the scope of the parent of the MiningSchema's model element".
  const Binding* resolve_mining_source(Ctx& ctx, pugi::xml_node mf, std::string_view key, Scope* parent_model) {
    if (!parent_model) {
      // FieldScope.html: "For top-level Models, their MiningSchema can refer
      // only to DataFields in the DataDictionary".
      if (auto it = document_->data_fields.find(key); it != document_->data_fields.end()) return it->second;
      if (document_->td_fields.count(key))
        error(code::kScopeTopLevel, ctx, mf,
              "names TransformationDictionary DerivedField " + detail::quoted(key) +
                  " (FieldScope.html: \"For top-level Models, their MiningSchema can refer only to DataFields in "
                  "the DataDictionary\")");
      else
        error(code::kScopeUnresolved, ctx, mf, "names no DataField " + detail::quoted(key));
      return nullptr;
    }
    // FieldScope.html: "For sub-models, their MiningSchema can refer to any
    // fields defined within the parent model's scope, including The
    // MiningFields of the parent model, DerivedFields defined in the
    // LocalTransformations of the parent model ... OutputFields defined in
    // Segments that appear above/earlier in the parent MiningModel".
    Ctx parent_ctx;
    parent_ctx.model = parent_model;
    parent_ctx.where_node = ctx.where_node;
    parent_ctx.where_text = ctx.where_text;
    const Binding* b = resolve(parent_ctx, mf, key, /*report_unresolved=*/false);
    if (b) return b;
    // Not in the parent's scope. When the name is a LocalTransformations
    // DerivedField of another model (an earlier segment's:
    // fix_ensemble_localtrans_scope), the engine's flat name space reaches it
    // today and the document loads; P2.1 keeps it loading (W-SCOPE-FLAT)
    // until P7 gives each scope its slots (B14, B16). Anything else is
    // E-SCOPE-UNRESOLVED.
    const auto declared = std::find_if(bindings_.begin(), bindings_.end(), [&key](const Binding& d) {
      return d.name == key && d.container == Container::LocalTransformations;
    });
    if (declared != bindings_.end()) {
      warning(code::kScopeFlat, parent_ctx, mf,
              "field " + detail::quoted(key) + " is not in the parent model's scope; it is a " +
                  std::string(origin_name(declared->origin)) + " of " +
                  (scopes_[declared->scope].kind == Scope::Kind::Document ? std::string("the document")
                                                                          : label_of(scopes_[declared->scope])) +
                  " (MiningSchema.html: \"must refer to a field in the scope of the parent of the MiningSchema's model "
                  "element\"; accepted until P7, B14)");
      return &*declared;  // what the flat name space reads: its slot and type
    }
    error(code::kScopeUnresolved, parent_ctx, mf, "field " + detail::quoted(key) + " is not in scope");
    return nullptr;
  }

  void declare_locals(Ctx& ctx, pugi::xml_node lt, Scope& m, std::vector<Binding*>& out) {
    std::uint32_t index = 0;
    for (pugi::xml_node df : lt.children()) {
      if (df.type() != pugi::node_element || std::string_view(df.name()) == "Extension") continue;
      if (std::string_view(df.name()) != "DerivedField") {
        note_unsupported(ctx, df, "LocalTransformations content other than DerivedField");
        continue;
      }
      Ctx fctx = ctx;
      fctx.set_where(df);
      const auto name = attr(df, "name");
      if (!name) {
        error(code::kRequired, fctx, df, "attribute name is required in LocalTransformations (Transformations.html)");
        continue;
      }
      FieldType type{declared_type(fctx, df, true), declared_optype(fctx, df, true), false};
      const std::string key(*name);
      // FieldScope.html: "The names of DerivedFields in the
      // LocalTransformations must be unique from any other names in their
      // scope."
      if (const std::string clash = name_clash(m, key, /*outputs=*/false); !clash.empty()) {
        if (shadow_warning(fctx, df, m, key, "LocalTransformations DerivedField", /*td_too=*/true)) {
          m.local_shadows.emplace_back(key, type.type);
          continue;
        }
        error(code::kNameDuplicate, fctx, df,
              "name " + detail::quoted(*name) + " is already " + clash +
                  " (FieldScope.html: LocalTransformations names \"must be unique from any other names in their "
                  "scope\")");
        continue;
      }
      warn_shadowed_datafield(fctx, df, key, "LocalTransformations DerivedField");
      Binding& b = declare(key, Origin::DerivedField, Container::LocalTransformations, type, m, df, index++);
      m.local.emplace(key, &b);
      out.push_back(&b);
    }
  }

  // The two name clashes the engine scores and which are therefore warnings,
  // not E-NAME-DUPLICATE, now that the binder decides at load (P2.1). The
  // second declaration is not declared: lookups find the first, which is the
  // slot type today's Indexer keeps (first declaration wins).
  //   - a LocalTransformations DerivedField or OutputField named like a
  //     MiningField of the same model. FieldScope.html: "The names of
  //     DerivedFields in the LocalTransformations must be unique from any
  //     other names in their scope", "The names of OutputFields must be unique
  //     from any other names in their scope"; but real exporters write it
  //     (AuditTree, IrisTree, IrisMultinomReg) and JPMML scores those
  //     documents: decided 2026-11-18 (design §9).
  //   - a LocalTransformations DerivedField named like a TransformationDictionary
  //     DerivedField (fix_derivedfield_shadow, fix_ensemble_localtrans_shadow):
  //     the same FieldScope.html rule, kept as a warning because documents
  //     that load today must keep loading (P2.1; a decision for the user).
  bool shadow_warning(const Ctx& ctx, pugi::xml_node node, const Scope& m, const std::string& key,
                      std::string_view what, bool td_too) {
    if (m.mining.count(key)) {
      warning(code::kNameShadowsMiningField, ctx, node,
              std::string(what) + " name " + detail::quoted(key) +
                  " is already a MiningField of this model (FieldScope.html: names \"must be unique from any other "
                  "names in their scope\"; accepted, decided 2026-11-18)");
      return true;
    }
    if (td_too && !m.local.count(key) && document_->td_fields.count(key)) {
      warning(code::kNameShadowsTD, ctx, node,
              std::string(what) + " name " + detail::quoted(key) +
                  " is already a TransformationDictionary DerivedField (FieldScope.html: LocalTransformations names "
                  "\"must be unique from any other names in their scope\"; accepted, P2.1)");
      return true;
    }
    return false;
  }

  // What `key` already names in model scope m, or "".
  std::string name_clash(const Scope& m, const std::string& key, bool outputs) const {
    if (m.mining.count(key)) return "a MiningField of this model";
    if (m.local.count(key)) return "a LocalTransformations DerivedField of this model";
    if (document_->td_fields.count(key)) return "a TransformationDictionary DerivedField";
    if (m.chain_outputs.count(key)) return "an OutputField of an earlier segment of the model chain";
    if (outputs && m.outputs.count(key)) return "an OutputField of this model";
    return {};
  }

  // A LocalTransformations DerivedField or OutputField named like a DataField
  // that is not one of this model's MiningFields (the MiningField case is a
  // name_clash). FieldScope.html bounds a model's scope at its MiningSchema
  // ("all data must flow in through its MiningSchema"), and its naming rules
  // make DataField names unique only "from the names of any other DataFields
  // and the names of DerivedFields in the TransformationDictionary"; the
  // stricter "DerivedFields in the TransformationDictionary or
  // LocalTransformations together with DataFields in the DataDictionary must
  // have unique names" is quoted there as PMML 3.0 history. What remains is
  // "In general, field names in PMML should be unique": a warning.
  void warn_shadowed_datafield(const Ctx& ctx, pugi::xml_node node, const std::string& key, std::string_view what) {
    if (!document_->data_fields.count(key)) return;
    warning(code::kNameShadowsDataField, ctx, node,
            std::string(what) + " name " + detail::quoted(key) +
                " is also a DataField this model does not list in its MiningSchema (FieldScope.html: \"In "
                "general, field names in PMML should be unique\")");
  }

  static bool is_feature(std::string_view f) {
    return detail::one_of(f, {"predictedValue",
                              "predictedDisplayValue",
                              "transformedValue",
                              "decision",
                              "probability",
                              "affinity",
                              "residual",
                              "standardError",
                              "standardDeviation",
                              "clusterId",
                              "clusterAffinity",
                              "entityId",
                              "entityAffinity",
                              "warning",
                              "ruleValue",
                              "reasonCode",
                              "antecedent",
                              "consequent",
                              "rule",
                              "ruleId",
                              "confidence",
                              "support",
                              "lift",
                              "leverage",
                              "confidenceIntervalLower",
                              "confidenceIntervalUpper"});
  }

  static bool double_feature(std::string_view f) {
    return detail::one_of(f, {"probability", "affinity", "residual", "standardError", "standardDeviation",
                              "clusterAffinity", "entityAffinity", "confidence", "support", "lift", "leverage",
                              "confidenceIntervalLower", "confidenceIntervalUpper"});
  }

  void declare_outputs(Ctx& ctx, pugi::xml_node output, Scope& m, std::vector<Binding*>& out) {
    std::uint32_t index = 0;
    for (pugi::xml_node of : output.children()) {
      if (of.type() != pugi::node_element || std::string_view(of.name()) == "Extension") continue;
      if (std::string_view(of.name()) != "OutputField") {
        note_unsupported(ctx, of, "Output content other than OutputField");
        continue;
      }
      Ctx fctx = ctx;
      fctx.in_output = true;
      fctx.set_where(of);
      const auto name = attr(of, "name");
      if (!name) {
        error(code::kRequired, fctx, of, "attribute name is required (pmml-4-4.xsd)");
        continue;
      }
      const std::string key(*name);
      // FieldScope.html: "The names of OutputFields must be unique from any
      // other names in their scope, i.e. within a model or model segment and
      // across all model segments in a model chain."
      if (const std::string clash = name_clash(m, key, /*outputs=*/true); !clash.empty()) {
        if (shadow_warning(fctx, of, m, key, "OutputField", /*td_too=*/false)) {
          // Its dataType without diagnostics: the field is not declared, and
          // report mode never reported its attributes.
          const auto dt = attr(of, "dataType");
          const auto info = dt ? parse_datatype(*dt) : std::nullopt;
          m.output_shadows.emplace_back(key, info ? StaticType(info->type) : StaticType{});
          continue;
        }
        error(code::kNameDuplicate, fctx, of,
              "name " + detail::quoted(*name) + " is already " + clash +
                  " (FieldScope.html: OutputField names \"must be unique from any other names in their scope\")");
        continue;
      }
      warn_shadowed_datafield(fctx, of, key, "OutputField");
      StaticType type;
      if (attr(of, "dataType")) {
        type = declared_type(fctx, of, false);
      } else {
        // pmml-4-4.xsd: dataType use="required"; §3.4: "inferred with
        // warning when absent, as today".
        warning(code::kOutputNoDataType, fctx, of,
                "has no dataType (pmml-4-4.xsd: required); its type is inferred from its feature");
        const std::string_view feature = attr(of, "feature").value_or("predictedValue");
        if (double_feature(feature)) type = TypeId::Double;
        if (feature == "predictedDisplayValue") type = TypeId::String;
      }
      FieldType ft{type, declared_optype(fctx, of, false), false};
      Binding& b = declare(key, Origin::OutputField, Container::Output, ft, m, of, index++);
      m.outputs.emplace(key, &b);
      out.push_back(&b);
    }
  }

  void bind_output_body(Ctx& model_ctx, Binding& b, Scope& m) {
    const pugi::xml_node of = b.declaration;
    Ctx ctx = model_ctx;
    ctx.in_output = true;
    ctx.current = &b;
    ctx.set_where(of);
    ctx.enclosing = b.type.type;
    b.state = Binding::State::Typing;
    const auto feature_attr = attr(of, "feature");
    if (feature_attr && !is_feature(*feature_attr)) {
      error(code::kEnum, ctx, of, "feature=" + detail::quoted(*feature_attr) + " is not a RESULT-FEATURE");
      b.state = Binding::State::Typed;
      return;
    }
    const std::string_view feature = feature_attr.value_or("predictedValue");
    ctx.transformed_value = feature == "transformedValue";
    // Output.html: "If present, the attribute targetField must refer either
    // to a MiningField of usage type target or a field described in Targets
    // element."
    const Binding* target = m.target;
    // P6.48 (decision (19a), D94): the target the OutputField is about, the
    // engine's definition (output_field_target).
    const OutputTarget about = output_field_target(m.element, of);
    if (about.kind == OutputTarget::Kind::ImplicitAmongSeveral)
      warning(code::kOutputTargetImplicit, ctx, of,
              std::string("no targetField in a model with several target MiningFields; it reads the model's target ") +
                  detail::quoted(about.name) +
                  " (Output.html: \"targetField is a required attribute in case the model has multiple target "
                  "fields\")");
    if (const auto tf = attr(of, "targetField")) {
      const std::string key(*tf);
      const auto it = m.mining.find(key);
      const bool described = m.target_names.count(key) > 0;
      target = nullptr;
      if (about.kind == OutputTarget::Kind::Unpredicted && described) {
        // Accepted by Output.html ("a field described in Targets element"),
        // but no prediction of the model: it reads the model's target's.
        target = m.target;
        warning(code::kOutputTargetUnpredicted, ctx, of,
                "targetField " + detail::quoted(*tf) +
                    " names a field the model does not predict (its Target is not applied); the OutputField "
                    "reads the prediction of the model's target" +
                    (about.name.empty() ? std::string() : " " + detail::quoted(about.name)) +
                    " (Output.html: targetField names the target the output is about)");
      } else if (it != m.mining.end() && (it->second->target_usage || described))
        target = it->second;
      else if (it != m.mining.end())
        error(code::kScopeUnresolved, ctx, of,
              "targetField " + detail::quoted(*tf) +
                  " is a MiningField that is not of usage type target (Output.html: \"must refer either to a "
                  "MiningField of usage type target or a field described in Targets element\")");
      else if (!described)
        error(code::kScopeUnresolved, ctx, of,
              "targetField " + detail::quoted(*tf) +
                  " is neither a target MiningField nor a field of the Targets element (Output.html)");
    }
    if (attr(of, "segmentId"))
      // Output.html segmentId (B34): not implemented until P8.15.
      unsupported(code::kUnsupportedSegmentId, ctx, of, "segmentId is not bound until P8.15 (B34)");
    bind_values(ctx, of, b, /*allow_property=*/false);
    if (feature == "transformedValue" || feature == "decision") {
      // Output.html: "For this result feature, OutputField must contain an
      // EXPRESSION, unless it is used to refer to a transformed value of a
      // segment model through the segmentID attribute."
      const pugi::xml_node expr = expression_child(ctx, of, !attr(of, "segmentId"));
      if (expr) {
        const Typed t = bind_expression(ctx, expr, std::nullopt);
        if (!attr(of, "dataType") && t.type) {
          b.type.type = t.type;
          layout_.slots[b.slot].type = t.type;
        }
        check_cast(ctx, of, t.type, b.type.type, "its expression");
      }
    } else {
      // Every other feature carries no EXPRESSION.
      for (pugi::xml_node c : of.children())
        if (c.type() == pugi::node_element && detail::is_expression(c.name()))
          error(code::kForbidden, ctx, c,
                "an EXPRESSION in an OutputField with feature " + detail::quoted(feature) +
                    " (Output.html: only transformedValue and decision contain one)");
      // §3.4: "predictedValue -> Cast(dataType, prediction); probability,
      // residual, ... double".
      if (feature == "predictedValue") {
        if (target) {
          check_cast(ctx, of, target->type.type, b.type.type, "the predicted value");
          if (!attr(of, "dataType")) {
            b.type.type = target->type.type;
            layout_.slots[b.slot].type = b.type.type;
          }
        }
      } else if (double_feature(feature)) {
        check_cast(ctx, of, TypeId::Double, b.type.type, "a " + std::string(feature));
      } else if (feature == "predictedDisplayValue") {
        check_cast(ctx, of, TypeId::String, b.type.type, "a display value");
      }
      // Output.html: "when used with the feature probability, the attribute
      // value indicates the category" -- a value of the target.
      if (feature == "probability" && target)
        if (const auto v = attr(of, "value")) document_value(ctx, of, target->type.type, *v, "value", target);
      // P6.28: the class a probability or a residual names (Output.html,
      // residual: "The attribute value specifies the raw target value"), as
      // the engine reads it (load_scope.h output_category_text).
      if (feature == "probability" || feature == "residual")
        if (const auto v = attr(of, "value"))
          target_blanks(ctx, of, output_target(of), *v, "OutputField@value");
    }
    for (const char* a : {"rank"}) int_attr(ctx, of, a);
    bool_attr(ctx, of, "isFinalResult");
    b.state = Binding::State::Typed;
  }

  // Design item P6.46 (B118, B117; D94, D95): a NeuralNetwork predicts every
  // target MiningField (target_mining_fields), each from the NeuralOutputs
  // that decode it (neural_output_target); the first is the model's target
  // (P6.42), the others are Result::target(name)'s and their OutputFields'
  // (P6.48). A target none of whose outputs decodes it gets no prediction
  // from the network, so its Target's priors or defaultValue apply, else it
  // has no prediction (W-NEURAL-TARGET-NO-OUTPUT, decision (20)). A target
  // after the first is not predicted
  // (W-NEURAL-TARGET-UNEXPOSED, neural_withheld_) when decoding it would
  // fail a load check that the document never met before P6.46, which read
  // its outputs as classes of the model's target and never applied its
  // Target, so that every document that loaded then still loads:
  //  - two NeuralOutput NormDiscrete values, or two TargetValue values of its
  //    Target, written differently that read as one class of it (P6.28, D69:
  //    "a" and "a " of a categorical string target without a Value "a "),
  //    or a value that reads as the empty string;
  //  - two TargetValues of its Target naming one class (P6.39, D84);
  //  - in a classification network, an output that decodes it by no
  //    NormDiscrete, which names no class (JPMML 1.7.7 refuses it,
  //    "Element FieldRef is not permitted in this location").
  void check_neural_targets(const Ctx& ctx, pugi::xml_node model, const Scope& m) {
    const std::vector<pugi::xml_node> targets = target_mining_fields(model.child("MiningSchema"));
    const bool classification = std::string_view(model.attribute("functionName").value()) == "classification";
    std::vector<std::size_t> outputs(std::max<std::size_t>(targets.size(), 1), 0);
    for (pugi::xml_node no : model.child("NeuralOutputs").children("NeuralOutput")) {
      const std::size_t k = neural_output_target(model, no);
      if (k == kNeuralOutputUnused) {
        // P6.66 (B121), P6.67 (B148; D95 (a) amended): an output of a field
        // that is no target. Without its required outputNeuron the engine
        // refuses it first.
        if (!no.attribute("outputNeuron")) continue;
        const std::string neuron = "outputNeuron " + detail::quoted_escaped(no.attribute("outputNeuron").value());
        // P6.68 (decision (33d)): the field read, and the DerivedFields it
        // reads through (D118), each named once.
        const NeuralOutputReads reads = neural_output_reads(model, no, targets);
        std::string read = "field " + detail::quoted_escaped(reads.named);
        if (!reads.via.empty()) {
          const bool one = reads.via == reads.named;
          if (reads.reached == reads.via)
            read += one ? std::string(", a DerivedField whose expression the output does not read through")
                        : ", which leads to DerivedField " + detail::quoted_escaped(reads.via) +
                              ", whose expression the output does not read through";
          else
            read += (one ? std::string(", a DerivedField of field ")
                         : ", which through DerivedField " + detail::quoted_escaped(reads.via) + " reads field ") +
                    detail::quoted_escaped(reads.reached);
        }
        if (classification && no.child("DerivedField").child("NormDiscrete")) {
          warning(code::kNeuralOutputUnused, ctx, no,
                  neuron + " normalizes " + read +
                      ", which is no target of the model: its value is no class of any target, and the output is "
                      "left out of the prediction (NeuralNetwork.html: \"the computed activation of the output "
                      "neurons is compared with the normalized values of the corresponding target fields\"; P6.66, "
                      "B121, D95)");
          continue;
        }
        warning(code::kNeuralOutputUnused, ctx, no,
                neuron + " reads " + read +
                    ", which is no target of the model: the output predicts no target and is left out of every "
                    "target's prediction (NeuralNetwork.html: \"For scoring the normalization for the target field "
                    "is used to denormalize the predicted value in the output neuron\"; P6.67, B148, D95)");
        continue;
      }
      outputs[k]++;
    }
    for (std::size_t k = 0; k < outputs.size(); k++) {
      const std::string name = k < targets.size() ? targets[k].attribute("name").value() : std::string();
      if (k > 0) {
        const auto it = m.mining.find(name);
        const std::string why = neural_target_conflict(model, name, it == m.mining.end() ? nullptr : it->second,
                                                       classification);
        if (!why.empty()) {
          neural_withheld_[model.internal_object()].push_back(name);
          warning(code::kNeuralTargetUnexposed, ctx, targets[k],
                  "target " + detail::quoted(name) + " is not predicted: " + why +
                      "; before P6.46 its NeuralOutputs were read as classes of the model's target " +
                      detail::quoted(targets.front().attribute("name").value()) +
                      " and its Target was not applied, so the document loads: its prediction and every "
                      "OutputField of it have no value (P6.46, D95)");
          continue;
        }
      }
      if (outputs[k] > 0) continue;
      // Decided 2026-11-27 after P6.48 (20): the network gives that target no
      // prediction, so its Target's priors (classification) or defaultValue
      // (regression) apply when it states them (core/target.h operator(),
      // P6.36 rule); otherwise it has no prediction.
      const pugi::xml_node t = k == 0 ? applied_target(model) : neural_target_of(model, name);
      const char* fill = classification ? "priorProbability" : "defaultValue";
      bool fills = false;
      for (pugi::xml_node tv : t.children("TargetValue"))
        if (tv.attribute(fill)) fills = true;
      warning(code::kNeuralTargetNoOutput, ctx,
              k < targets.size() ? targets[k] : (model.child("NeuralOutputs") ? model.child("NeuralOutputs") : model),
              "no NeuralOutput decodes " +
                  (k == 0 ? std::string("the model's target") : std::string("target")) +
                  (name.empty() ? std::string() : " " + detail::quoted(name)) +
                  ": the network gives it no prediction; " +
                  (fills ? std::string(classification ? "its Target's priors apply" : "its Target's defaultValue applies")
                         : std::string("no Target of it states ") + fill + ", so it has no prediction") +
                  " (NeuralNetwork.html: \"For scoring the normalization for the target field is used to "
                  "denormalize the predicted value in the output neuron\"; Targets.html: priorProbability \"is used "
                  "if the prediction logic itself did not produce a result\", \"The attribute defaultValue is the "
                  "counterpart of prior probabilities for continuous fields\"; P6.46, D95, decision (20))");
    }
  }

  // Two class texts of the target `target` (its binding) written
  // differently that read as one class, or one that reads as no class
  // (neural_target_conflict, target_element_conflict); empty: none. Texts are
  // read as the engine reads them (target_class_text, load_scope.h
  // target_category_text).
  static std::string merged_class_texts(const std::vector<std::string_view>& texts, const std::string& what,
                                        const Binding* target) {
    const auto read = [target](std::string_view text) {
      return lexical::has_trailing_blank(text) ? target_class_text(target, std::string(text)) : std::string(text);
    };
    for (std::size_t j = 0; j < texts.size(); j++) {
      const std::string b = read(texts[j]);
      if (b.empty() && !texts[j].empty())
        return what + " " + detail::quoted_escaped(texts[j]) +
               " reads as the empty string, no class (DataDictionary.html: \"categorical values in PMML must not "
               "have trailing blanks\"; P6.28, D69)";
      for (std::size_t i = 0; i < j; i++)
        if (texts[i] != texts[j] && read(texts[i]) == b)
          return what + " " + detail::quoted_escaped(texts[i]) + " and " + detail::quoted_escaped(texts[j]) +
                 " are one class of it once read without their trailing blanks (DataDictionary.html: \"Trailing "
                 "blanks in categorical input values are not significant\"; P6.28, D69)";
    }
    return {};
  }

  // Why decoding the NeuralNetwork target `name` (a target MiningField after
  // the first, `target` its binding) fails a check (check_neural_targets);
  // empty: it does not.
  std::string neural_target_conflict(pugi::xml_node model, const std::string& name, const Binding* target,
                                     const bool classification) const {
    std::vector<std::string_view> values;
    const std::vector<pugi::xml_node> targets = target_mining_fields(model.child("MiningSchema"));
    for (pugi::xml_node no : model.child("NeuralOutputs").children("NeuralOutput")) {
      // P6.67: the target the output decodes (neural_output_reads).
      if (neural_output_reads(model, no, targets).reached != name) continue;
      const pugi::xml_node nd = no.child("DerivedField").child("NormDiscrete");
      if (!nd) {
        if (classification)
          return "its NeuralOutput of outputNeuron " + detail::quoted_escaped(no.attribute("outputNeuron").value()) +
                 " decodes it by no NormDiscrete, which names no class of a classification network (NeuralNetwork.html: "
                 "\"For neural classification with backpropagation, the output layer contains one or more neurons. "
                 "The neuron with maximal activation determines the predicted class label\")";
        continue;
      }
      values.push_back(nd.attribute("value").value());
    }
    if (std::string why = merged_class_texts(values, "its NeuralOutputs NormDiscrete", target); !why.empty())
      return why;
    const pugi::xml_node t = neural_target_of(model, name);
    if (!t) return {};
    return target_element_conflict(t, target);
  }

  // Why building the Target `t` of the target `target` (its binding), a
  // target the engine did not apply a Target to before (a NeuralNetwork's
  // target after the first, P6.46), fails a load check; empty: it does not.
  // (A MiningModel's target after the first used it too, P6.57, until P6.59,
  // decisions (24c) and (24d), made its Target's failures the model
  // target's: other_target_applies.) Its Target as the engine's Target constructor
  // reads it (core/target.h: XmlNode::optional_double_attribute,
  // get_double_attribute, CastInteger's read_enum, TargetValue's
  // priorProbability and defaultValue), which throws on an attribute that is
  // not of its XSD type, and its TargetValues (P6.28 require_distinct_target_
  // classes, P6.39 require_one_entry_per_class): such a document loaded when
  // the Target was not applied (P6.46 verification, probes t_badmin,
  // t_badprior, t_badcast, t_badrescale).
  static std::string target_element_conflict(pugi::xml_node t, const Binding* target) {
    const auto read = [target](std::string_view text) {
      return lexical::has_trailing_blank(text) ? target_class_text(target, std::string(text)) : std::string(text);
    };
    const auto not_double = [](pugi::xml_node n, const char* a) {
      const pugi::xml_attribute v = n.attribute(a);
      double d = 0;
      return v && !lexical::parse_double(v.value(), d);
    };
    for (const char* a : {"min", "max", "rescaleConstant", "rescaleFactor"})
      if (not_double(t, a))
        return std::string("its Target's ") + a + "=" + detail::quoted_escaped(t.attribute(a).value()) +
               " is not an xs:double (pmml-4-4.xsd Target: " + a + " NUMBER)";
    if (const pugi::xml_attribute c = t.attribute("castInteger");
        c && !detail::one_of(std::string_view(c.value()), {"round", "ceiling", "floor"}))
      return "its Target's castInteger=" + detail::quoted_escaped(c.value()) +
             " is not one of round, ceiling, floor (pmml-4-4.xsd Target@castInteger)";
    for (pugi::xml_node tv : t.children("TargetValue"))
      for (const char* a : {"priorProbability", "defaultValue"})
        if (not_double(tv, a))
          return std::string("its Target's TargetValue ") + a + "=" +
                 detail::quoted_escaped(tv.attribute(a).value()) + " is not an xs:double (pmml-4-4.xsd TargetValue: " +
                 a + (std::string_view(a) == "priorProbability" ? " PROB-NUMBER)" : " NUMBER)");
    std::vector<std::string_view> classes;
    for (pugi::xml_node tv : t.children("TargetValue"))
      if (tv.attribute("value") && *tv.attribute("value").value()) classes.push_back(tv.attribute("value").value());
    if (std::string why = merged_class_texts(classes, "its Target's TargetValues", target); !why.empty()) return why;
    const std::optional<TypeId> type = target ? target->type.type : std::nullopt;
    for (std::size_t j = 1; j < classes.size(); j++)
      for (std::size_t i = 0; i < j; i++)
        if (same_class_value(read(classes[i]), read(classes[j]), type))
          return "its Target's TargetValues " + detail::quoted_escaped(classes[i]) + " and " +
                 detail::quoted_escaped(classes[j]) +
                 " name one class (Targets.html: \"The attribute priorProbability specifies a default probability "
                 "for the corresponding target category\"; P6.39, D84)";
    return {};
  }

  void bind_targets(Ctx& ctx, pugi::xml_node targets, Scope& m) {
    // P6.42 (D90): the Target of the prediction (applied_target, the
    // engine's too).
    const pugi::xml_node applied = applied_target(m.element);
    if (applied) applied_targets_.emplace(m.element.internal_object(), applied);
    for (pugi::xml_node t : targets.children()) {
      if (t.type() != pugi::node_element || std::string_view(t.name()) == "Extension") continue;
      if (std::string_view(t.name()) != "Target") {
        note_unsupported(ctx, t, "Targets content other than Target");
        continue;
      }
      Ctx tctx = ctx;
      tctx.set_where(t);
      // P6.58 (decision (23b), B131): pmml-4-4.xsd declares on Target the
      // attributes field, optype, castInteger, min, max, rescaleConstant and
      // rescaleFactor; any other unprefixed one is not read. Namespaces in
      // XML 1.0 §6.2: "The namespace name for an unprefixed attribute name
      // always has no value", so a prefixed attribute is none of Target's
      // (P6.49 choice (f)); xmlns declares a namespace (§3). Neither warns.
      for (pugi::xml_attribute a : t.attributes()) {
        const std::string_view n = a.name();
        if (n == "xmlns" || n.find(':') != std::string_view::npos ||
            detail::one_of(n, {"field", "optype", "castInteger", "min", "max", "rescaleConstant", "rescaleFactor"}))
          continue;
        const bool target_value = detail::one_of(n, {"defaultValue", "priorProbability", "displayValue"});
        warning(code::kTargetAttributeUndeclared, tctx, t,
                "its attribute " + std::string(n) + "=" + detail::quoted_escaped(a.value()) +
                    " is not an attribute of Target (pmml-4-4.xsd declares field, optype, castInteger, min, max, "
                    "rescaleConstant and rescaleFactor)" +
                    (target_value ? "; " + std::string(n) + " is an attribute of TargetValue" : std::string()) +
                    ": it is not read (P6.58, B131)");
      }
      // Targets.html: Target@field names the target; absent, the model's
      // single target.
      const Binding* field = nullptr;
      if (const auto f = attr(t, "field")) {
        m.target_names.insert(std::string(*f));
        field = resolve(tctx, t, *f);
      } else {
        field = m.target;
      }
      // P6.46: the Target of another target a NeuralNetwork predicts applies
      // to that target's prediction (neural_target_of).
      const bool neural_applied = attr(t, "field") && neural_predicts(m.element, *attr(t, "field")) &&
                                  neural_target_of(m.element, *attr(t, "field")) == t;
      // P6.57 (decision (23c)): the Target of another target a MiningModel
      // predicts applies to that target's prediction (neural_target_of: the
      // first naming it; other_target_applies). P6.59 (decisions (24c),
      // (24d)): always, as the model target's Target does, so the engine's
      // Target constructor refuses it in the cases it refuses the model
      // target's (P6.57 withheld it then, with W-TARGET-IGNORED).
      const bool mining_applied = attr(t, "field") && other_target_applies(m.element, *attr(t, "field")) &&
                                  neural_target_of(m.element, *attr(t, "field")) == t;
      if (field && t != applied && !neural_applied && !mining_applied) {
        const auto f = attr(t, "field");
        const std::string why =
            m.target ? (!f ? "has no field, and an earlier Target describes the model's target " +
                                 detail::quoted(m.target->name)
                        : *f == m.target->name
                            ? "names the model's target, which an earlier Target without field describes"
                            : "is not the model's target " + detail::quoted(m.target->name))
            : m.mining.count(std::string(*f))
                ? std::string("names a field the model's MiningSchema lists, not as a target (MiningSchema.html: "
                              "\"active: field used as input\", \"supplementary: field holding additional "
                              "descriptive information\")")
            : !applied ? "is one of several Targets naming a field for a model without a target MiningField"
                              : "is not the model's target: the Target without field describes it";
        warning(code::kTargetIgnored, tctx, t,
                why + ": not applied to the prediction (Targets.html: min, max, rescaleFactor, rescaleConstant "
                      "and castInteger transform \"the predicted value\"; P6.42, D90)");
      }
      // P6.57 (B135): a selectAll MiningModel predicts each target as the
      // collection of its selected segments' predictions, which its Target
      // does not transform (core/target.h).
      if ((t == applied || mining_applied) && std::string_view(m.element.name()) == "MiningModel" &&
          std::string_view(m.element.child("Segmentation").attribute("multipleModelMethod").value()) == "selectAll") {
        std::string transforms;
        for (const char* a : {"min", "max", "rescaleFactor", "rescaleConstant", "castInteger"})
          if (t.attribute(a)) transforms += std::string(transforms.empty() ? "" : ", ") + a;
        for (pugi::xml_node tv : t.children("TargetValue"))
          if (tv.attribute("displayValue")) {
            transforms += std::string(transforms.empty() ? "" : ", ") + "TargetValue displayValue";
            break;
          }
        if (!transforms.empty())
          warning(code::kTargetCollection, tctx, t,
                  "its " + transforms +
                      ": not applied to the selectAll MiningModel's prediction, the collection of its selected "
                      "segments' predictions (MultipleModels.html: \"The PMML standard does not specify a mechanism "
                      "for returning more than one value per record scored\"; Targets.html: they transform \"the "
                      "predicted value\"); they apply to its priors or defaultValue, which are the prediction when no "
                      "selected segment predicts the target (P6.57, B135, decision (23d))");
      }
      declared_optype(tctx, t, false);
      enum_attr(tctx, t, "castInteger", {"round", "ceiling", "floor"});
      for (const char* a : {"min", "max", "rescaleConstant", "rescaleFactor"}) number_attr(tctx, t, a);
      for (pugi::xml_node tv : t.children()) {
        if (tv.type() != pugi::node_element || std::string_view(tv.name()) == "Extension") continue;
        if (std::string_view(tv.name()) != "TargetValue") {
          note_unsupported(tctx, tv, "Target content other than TargetValue");
          continue;
        }
        // §3.4: "TargetValue@value read by the rule above; defaultValue
        // NUMBER".
        if (const auto v = attr(tv, "value"); v && field) {
          document_value(tctx, tv, field->type.type, *v, "TargetValue@value", field);
          target_blanks(tctx, tv, field, *v, "TargetValue@value");  // P6.28
        }
        number_attr(tctx, tv, "priorProbability");
        number_attr(tctx, tv, "defaultValue");
        for (pugi::xml_node c : tv.children())
          if (c.type() == pugi::node_element && std::string_view(c.name()) != "Extension")
            note_unsupported(tctx, c, "TargetValue content");
      }
      // P6.60 (decision (25)): the engine refuses an applied Target that
      // names a class twice; the report shows that load error (Load mode
      // leaves it to the engine's Target constructor).
      // Only a model the engine builds a Target for (builds_target): a
      // TimeSeriesModel, AnomalyDetectionModel or TextModel never reads its
      // Targets, so it loads whatever they list.
      if (mode_ == Mode::Report && builds_target(m) && (t == applied || mining_applied))
        report_target_classes_twice(tctx, m, t, t == applied);
    }
  }

  // Whether the engine builds the Target of the model element of `s`
  // (InternalModel::get_target, core/internal_model.h, the base of every
  // model the engine loads but these three): a TimeSeriesModel
  // (timeseriesmodel.h), an AnomalyDetectionModel (anomalydetectionevaluator.h,
  // whose inner model is a model element of its own, bound in its own scope)
  // and a TextModel (textmodel.h) never read their Targets element (P6.60).
  static bool builds_target(const Scope& s) {
    return !detail::one_of(s.element.name(), {"TimeSeriesModel", "AnomalyDetectionModel", "TextModel"});
  }

  // Design item P6.60 (decision (25)): E-KEY-DUPLICATE in the report for the
  // Target `t` of the model `m` that the engine applies (`model_target`: to
  // the model's target, applied_target; else to the MiningModel's other
  // target it names, other_target_applies) when its TargetValues name a class
  // twice, by the engine's rule (target_classes_twice, called by the Target
  // constructor through load_scope.h require_one_target_value_per_class) over
  // the inputs the engine gives it:
  //  - each value as TargetValue reads it (load_scope.h target_category_text:
  //    target_class_text of target_of(the TargetValue, Target@field) for a
  //    text with a trailing blank; a text that reads as the empty string is
  //    the engine's E-VALUE-MALFORMED, raised before, so no check);
  //  - the type the engine compares by: the model target's Target, the
  //    DataField of the model's target MiningField (MiningSchema::target),
  //    else string, the type of an empty MiningField; another target's, its
  //    DataField's, else its MiningField's type (the slot,
  //    MiningModel::bind_other_targets), else string for classification and
  //    double for regression;
  //  - the name: Target@field, else the model target's when it is a DataField
  //    (MiningSchema::target's name), else empty.
  // The message is the engine's, at the line of the later TargetValue.
  void report_target_classes_twice(const Ctx& tctx, const Scope& m, pugi::xml_node t, const bool model_target) {
    const auto field = attr(t, "field");
    const std::string_view field_name = field ? *field : std::string_view();
    std::vector<pugi::xml_node> nodes;
    std::vector<std::string> texts;
    for (pugi::xml_node tv : t.children("TargetValue")) {
      const std::string_view w = tv.attribute("value").value();
      std::string r(w);
      if (lexical::has_trailing_blank(w)) {
        r = target_class_text(target_of(tv, field_name), r);
        if (r.empty()) return;  // the engine's E-VALUE-MALFORMED (throw_blank_target_class)
      }
      nodes.push_back(tv);
      texts.push_back(std::move(r));
    }
    std::vector<std::string_view> written, read;
    for (std::size_t k = 0; k < nodes.size(); k++) {
      written.emplace_back(nodes[k].attribute("value").value());
      read.emplace_back(texts[k]);
    }
    const auto data_field = [&](std::string_view name) -> const Binding* {
      const auto it = document_->data_fields.find(name);
      return it == document_->data_fields.end() ? nullptr : it->second;
    };
    std::optional<TypeId> type = TypeId::String;
    std::string name(field_name);
    if (model_target) {
      const std::string_view target = target_mining_field(m.element.child("MiningSchema")).attribute("name").value();
      const Binding* d = target.empty() ? nullptr : data_field(target);
      if (d) type = d->type.type;
      if (!field) name = d ? std::string(target) : std::string();
    } else if (const Binding* d = data_field(field_name)) {
      type = d->type.type;
    } else if (const auto mf = m.mining.find(field_name); mf != m.mining.end() && mf->second) {
      type = mf->second->type.type;
    } else if (std::string_view(m.element.attribute("functionName").value()) != "classification") {
      type = TypeId::Double;
    }
    if (const auto twice = target_classes_twice(written, read, type, name))
      error(code::kKeyDuplicate, tctx, nodes[twice->later], twice->message);
  }

  // Design item P6.61 (decision (26)): the duplicate-entry load errors the
  // engine raises while it reads a model's body, shown by the report with
  // the engine's message (E-KEY-DUPLICATE) at the later entry, each by the
  // engine's own rule (the shared functions after target_field_names) over
  // the inputs the engine gives it: a class text read as
  // load_scope.h target_category_text reads it (engine_class_text), the
  // target type the engine compares by (engine_target_type: InternalModel::
  // target_field; engine_schema_target_type: MiningSchema::target), the
  // entries the engine reads. Report mode only: in load mode the engine
  // raises them. Per table the first error the engine would raise; a
  // table whose text the engine refuses before (a class text of blanks
  // only, E-VALUE-MALFORMED; an entry without its required attribute) is
  // not checked.

  // A class text as target_category_text reads it: without its trailing
  // blanks for a categorical string target (target_class_text of
  // target_of(from, field)); nullopt for a text of blanks only, the engine's
  // E-VALUE-MALFORMED (throw_blank_target_class).
  std::optional<std::string> engine_class_text(pugi::xml_node from, std::string_view text,
                                               std::string_view field = {}) const {
    std::string t(text);
    if (!lexical::has_trailing_blank(t)) return t;
    std::string read = target_class_text(target_of(from, field), t);
    if (read.empty()) return std::nullopt;
    return read;
  }

  const Binding* data_field_binding(std::string_view name) const {
    const auto it = document_->data_fields.find(name);
    return it == document_->data_fields.end() ? nullptr : it->second;
  }

  // MiningSchema::target of the model element `model`: its target
  // MiningField (target_mining_field) when that names a DataField, else an
  // empty MiningField (no name, type string).
  const Binding* engine_schema_target(pugi::xml_node model) const {
    const std::string_view name = target_mining_field(model.child("MiningSchema")).attribute("name").value();
    return name.empty() ? nullptr : data_field_binding(name);
  }
  std::optional<TypeId> engine_schema_target_type(pugi::xml_node model) const {
    const Binding* d = engine_schema_target(model);
    return d ? d->type.type : std::optional<TypeId>(TypeId::String);
  }
  // InternalModel::target_field: MiningSchema::target, else a placeholder
  // "_target" of type string (classification, associationRules) or double.
  std::optional<TypeId> engine_target_type(pugi::xml_node model) const {
    if (const Binding* d = engine_schema_target(model)) return d->type.type;
    return detail::one_of(model.attribute("functionName").value(), {"classification", "associationRules"})
               ? TypeId::String
               : TypeId::Double;
  }
  std::string engine_target_name(pugi::xml_node model) const {
    const Binding* d = engine_schema_target(model);
    return d ? std::string(target_mining_field(model.child("MiningSchema")).attribute("name").value())
             : std::string("_target");
  }

  void report_duplicate(const Ctx& ctx, pugi::xml_node node, const std::string& message) {
    error(code::kKeyDuplicate, ctx, node, message);
  }

  // The class texts of `nodes`' attribute `attribute` (absent: empty), as
  // written and as read (engine_class_text, by the target `field`); false
  // when the engine refuses one of them first.
  bool class_texts_of(const std::vector<pugi::xml_node>& nodes, const char* attribute, std::string_view field,
                      std::vector<std::string_view>& written, std::vector<std::string>& read) const {
    for (pugi::xml_node n : nodes) {
      written.emplace_back(n.attribute(attribute).value());
      auto r = engine_class_text(n, written.back(), field);
      if (!r) return false;
      read.push_back(std::move(*r));
    }
    return true;
  }

  // Rule "merged texts" over one table (load_scope.h
  // require_distinct_target_classes); true when it reported.
  bool report_merged_classes(const Ctx& ctx, const std::vector<pugi::xml_node>& nodes,
                             const std::vector<std::string_view>& written, const std::vector<std::string>& read,
                             std::string_view table, const char* group = nullptr) {
    if (nodes.empty()) return false;
    const auto twice = merged_classes_twice(
        nodes.size(), [&](std::size_t i) { return written[i]; },
        [&](std::size_t i) { return std::string_view(read[i]); },
        [&](std::size_t i, std::size_t j) {
          return !group || std::string_view(nodes[i].attribute(group).value()) ==
                               std::string_view(nodes[j].attribute(group).value());
        },
        nodes[0].name(), table);
    if (twice) report_duplicate(ctx, nodes[twice->later], twice->message);
    return twice.has_value();
  }

  static std::vector<pugi::xml_node> children_named(pugi::xml_node parent, const char* name) {
    std::vector<pugi::xml_node> nodes;
    for (pugi::xml_node c = parent.child(name); c; c = c.next_sibling(name)) nodes.push_back(c);
    return nodes;
  }

  void report_engine_entries(const Ctx& ctx, pugi::xml_node model, const Scope& m) {
    if (!builds_target(m)) return;  // a TimeSeriesModel, AnomalyDetectionModel, TextModel: no InternalModel
    report_targets_of_one_field(ctx, model);
    const std::string_view name = model.name();
    if (name == "RegressionModel") report_regression_entries(ctx, model);
    if (name == "TreeModel") {
      if (const pugi::xml_node root = model.child("Node")) report_score_distributions(ctx, model, root);
    }
    if (name == "GeneralRegressionModel") report_pcells(ctx, model);
    if (name == "NeuralNetwork") {
      // P6.66: the engine reads the layers (parse_layers) before the outputs.
      if (!report_neural_topology(ctx, model)) report_neural_outputs(ctx, model);
    }
    if (name == "SupportVectorMachineModel") report_svm_machines(ctx, model);
    if (name == "NaiveBayesModel") report_bayes_entries(ctx, model);
    // P6.72 (B116): at the Segmentation's line.
    if (name == "MiningModel")
      if (const auto why = classification_median_refused(model))
        error(code::kClassificationMedian, ctx, model.child("Segmentation"), *why);
  }

  // InternalModel::get_target (P6.40, B110): two Targets naming one field,
  // a Target without field naming the model's single target MiningField
  // when that is a DataField (MiningSchema::target), else the empty name.
  void report_targets_of_one_field(const Ctx& ctx, pugi::xml_node model) {
    const pugi::xml_node targets = model.child("Targets");
    if (!targets) return;
    const std::size_t target_fields = target_mining_fields(model.child("MiningSchema")).size();
    const Binding* target = engine_schema_target(model);
    const std::string_view without =
        target_fields == 1 && target ? target_mining_field(model.child("MiningSchema")).attribute("name").value()
                                     : "";
    const std::vector<pugi::xml_node> nodes = children_named(targets, "Target");
    std::vector<std::string_view> fields;
    for (pugi::xml_node t : nodes) fields.emplace_back(t.attribute("field") ? t.attribute("field").value() : without);
    if (const auto twice = targets_of_one_field(fields)) report_duplicate(ctx, nodes[twice->later], twice->message);
  }

  // RegressionModel (P6.40 CategoricalPredictor::get_coefficients; P6.28 and
  // P6.39 in the constructor): the CategoricalPredictors of each
  // RegressionTable, per field in the order of its first predictor, then,
  // for classification, the RegressionTables' classes.
  void report_regression_entries(const Ctx& ctx, pugi::xml_node model) {
    const std::vector<pugi::xml_node> tables = children_named(model, "RegressionTable");
    for (std::size_t t = 0; t < tables.size(); t++) {
      std::vector<std::string_view> names;
      for (pugi::xml_node cp : tables[t].children("CategoricalPredictor")) {
        const std::string_view n = cp.attribute("name").value();
        if (!cp.attribute("name") || std::find(names.begin(), names.end(), n) != names.end()) continue;
        names.push_back(n);
      }
      for (const std::string_view n : names) {
        std::vector<pugi::xml_node> nodes;
        std::vector<std::string> texts;
        bool complete = true;
        for (pugi::xml_node cp : tables[t].children("CategoricalPredictor")) {
          if (n != cp.attribute("name").value()) continue;
          nodes.push_back(cp);
          complete = complete && cp.attribute("value");
          texts.emplace_back(cp.attribute("value").value());
        }
        const Binding* field = lookup(nodes.front(), n);
        if (!complete || !field || !field->type.type) continue;  // the engine refuses it first
        // P6.6b: a categorical string input's values without trailing blanks
        // (load_scope.h category_texts).
        if (std::any_of(texts.begin(), texts.end(), [](const std::string& x) { return lexical::has_trailing_blank(x); }) &&
            is_categorical_string_value(field))
          texts = lexical::without_trailing_blanks_distinct(std::move(texts));
        OneEntryPerValue values(*field->type.type);
        for (std::size_t i = 0; i < nodes.size(); i++) {
          if (!value_key(texts[i], *field->type.type)) break;  // Value::document's load error, raised first
          if (const auto first = values.add(texts[i])) {
            report_duplicate(ctx, nodes[i],
                             categorical_predictor_twice_message(t + 1, *first, i, n,
                                                                 nodes[*first].attribute("value").value(),
                                                                 nodes[i].attribute("value").value()));
            break;
          }
        }
      }
    }
    if (std::string_view(model.attribute("functionName").value()) != "classification" || tables.empty()) return;
    for (pugi::xml_node t : tables)
      if (!t.attribute("targetCategory")) return;  // "a classification RegressionTable needs targetCategory"
    std::vector<std::string_view> written;
    std::vector<std::string> read;
    if (!class_texts_of(tables, "targetCategory", {}, written, read)) return;
    if (report_merged_classes(ctx, tables, written, read, "the RegressionTables")) return;
    if (const auto twice = classes_twice(
            read.size(), [&](std::size_t i) { return std::string_view(read[i]); }, engine_target_type(model),
            "RegressionModel", [] { return std::string("RegressionTables"); }, kRegressionTablesBasis))
      report_duplicate(ctx, tables[twice->later], twice->message);
  }

  // TreeModel (ScoreDistribution::to_score_distributions): each Node's
  // ScoreDistributions, compared by the model's target_field type.
  void report_score_distributions(const Ctx& ctx, pugi::xml_node model, pugi::xml_node node) {
    for (pugi::xml_node child = node.child("Node"); child; child = child.next_sibling("Node"))
      report_score_distributions(ctx, model, child);
    const std::vector<pugi::xml_node> nodes = children_named(node, "ScoreDistribution");
    if (nodes.empty()) return;
    for (pugi::xml_node sd : nodes)
      if (!sd.attribute("value")) return;  // required: the engine refuses it first
    std::vector<std::string_view> written;
    std::vector<std::string> read;
    if (!class_texts_of(nodes, "value", {}, written, read)) return;
    // Each value is read in the target's type first (Value::document).
    const std::optional<TypeId> type = engine_target_type(model);
    for (const std::string& r : read)
      if (type && !value_key(r, *type)) return;
    if (report_merged_classes(ctx, nodes, written, read, "the ScoreDistributions of a Node")) return;
    if (const auto twice = classes_twice(
            read.size(), [&](std::size_t i) { return std::string_view(read[i]); }, type,
            "TreeModel", [&] { return score_distributions_table(node); }, kScoreDistributionsBasis))
      report_duplicate(ctx, nodes[twice->later], twice->message);
  }

  // GeneralRegressionModel (parse_param_matrix): the PCells of one
  // parameter, merged texts first, then one PCell per location, the class
  // identity InternalModel::label_text's for a classification model of a
  // non-string target (Shown::LABEL), else the text.
  void report_pcells(const Ctx& ctx, pugi::xml_node model) {
    const std::vector<pugi::xml_node> cells = children_named(model.child("ParamMatrix"), "PCell");
    std::vector<std::string_view> written;
    std::vector<std::string> read;
    if (!class_texts_of(cells, "targetCategory", {}, written, read)) return;
    if (report_merged_classes(ctx, cells, written, read, "the PCells of one parameter", "parameterName")) return;
    const std::optional<TypeId> type = engine_target_type(model);
    const bool label =
        std::string_view(model.attribute("functionName").value()) == "classification" && type != TypeId::String;
    OnePCellPerLocation locations;
    for (std::size_t i = 0; i < cells.size(); i++) {
      if (!cells[i].attribute("parameterName")) return;  // required: the engine refuses it first
      const std::string identity = label && !read[i].empty() ? class_label_text(read[i], java_kind_of(type)) : read[i];
      if (const auto twice = locations.add(cells[i].attribute("parameterName").value(), read[i], identity)) {
        report_duplicate(ctx, cells[i], *twice);
        return;
      }
    }
  }

  // NeuralNetwork (parse_layers, P6.66): the engine's topology load error,
  // its code and message at the element it names (bind::neural_topology);
  // true when it reported one.
  bool report_neural_topology(const Ctx& ctx, pugi::xml_node model) {
    const NeuralTopology t = neural_topology(model);
    if (!t.error) return false;
    error(t.error->code, ctx, t.error->node, t.error->message);
    return true;
  }

  // NeuralNetwork (parse_neural_outputs): the NeuralOutputs with a
  // NormDiscrete of a target the network decodes (a withheld other target,
  // W-NEURAL-TARGET-UNEXPOSED, is not read: neural_predicts).
  void report_neural_outputs(const Ctx& ctx, pugi::xml_node model) {
    const std::vector<pugi::xml_node> targets = target_mining_fields(model.child("MiningSchema"));
    std::vector<std::string> names;
    names.emplace_back(engine_schema_target(model) ? targets.front().attribute("name").value() : "");
    for (std::size_t k = 1; k < targets.size(); k++) names.emplace_back(targets[k].attribute("name").value());
    std::vector<pugi::xml_node> nodes;
    std::vector<std::size_t> target;
    std::vector<std::string> read;
    std::vector<std::string_view> fields;
    for (pugi::xml_node no : model.child("NeuralOutputs").children("NeuralOutput")) {
      const std::size_t k = neural_output_target(model, no);
      if (k == kNeuralOutputUnused) continue;  // P6.66: no class of any target (B121)
      if (k > 0 && !neural_predicts(model, names[k])) continue;
      const pugi::xml_node nd = no.child("DerivedField").child("NormDiscrete");
      if (!nd) {
        // P6.69 (B151): each NormContinuous the output is denormalized by,
        // in the engine's order (neural_norm_not_monotone).
        if (!no.attribute("outputNeuron")) return;  // required: the engine refuses it first
        for (pugi::xml_node nc : neural_output_reads(model, no, targets).norms) {
          std::vector<double> norm;
          for (pugi::xml_node ln : nc.children("LinearNorm")) {
            double o = 0.0, v = 0.0;
            // required doubles: the engine refuses a missing or malformed one first
            if (!lexical::parse_double(ln.attribute("orig").value(), o) ||
                !lexical::parse_double(ln.attribute("norm").value(), v))
              return;
            norm.push_back(v);
          }
          if (const auto why = neural_norm_not_monotone(no, nc, norm)) {
            error(code::kNeuralNormNotMonotone, ctx, nc, *why);
            return;
          }
        }
        continue;
      }
      if (!nd.attribute("value")) return;  // required: the engine refuses it first
      auto r = engine_class_text(nd, nd.attribute("value").value(), k == 0 ? std::string_view() : names[k]);
      if (!r) return;
      nodes.push_back(nd);
      target.push_back(k);
      read.push_back(std::move(*r));
      // P6.68 (D118 amended): grouped by the field it reaches, as the engine.
      fields.push_back(neural_output_reads(model, no, targets).reached);
    }
    std::vector<NeuralOutputClass> classes;
    for (std::size_t i = 0; i < nodes.size(); i++)
      classes.push_back({target[i], fields[i], nodes[i].attribute("value").value(), read[i]});
    const std::string target_name = engine_target_name(model);
    const auto type_of = [&](std::string_view field) -> std::optional<TypeId> {
      if (field == target_name) return engine_target_type(model);
      if (const Binding* d = data_field_binding(field)) return d->type.type;
      return TypeId::String;
    };
    if (const auto twice = neural_outputs_twice(classes, names, type_of))
      report_duplicate(ctx, nodes[twice->later], twice->message);
  }

  // NaiveBayesModel (parse_output, parse_inputs): the TargetValueCounts of
  // the BayesOutput, then per BayesInput its PairCounts values (in the type
  // of its inline DerivedField, else of its field), each PairCounts'
  // TargetValueCounts and its TargetValueStats; merged texts first, then one
  // entry per class identity (class_label_text for a classification model of
  // a non-string target, InternalModel::label_text; else the text).
  void report_bayes_entries(const Ctx& ctx, pugi::xml_node model) {
    const std::optional<TypeId> type = engine_target_type(model);
    const bool label =
        std::string_view(model.attribute("functionName").value()) == "classification" && type != TypeId::String;
    const auto identity = [&](const std::string& cls) { return label ? class_label_text(cls, java_kind_of(type)) : cls; };
    // One table of classes: merged texts, then one entry per identity.
    const auto classes = [&](const std::vector<pugi::xml_node>& nodes, std::string_view table, auto message) {
      for (pugi::xml_node n : nodes)
        if (!n.attribute("value")) return;  // required: the engine refuses it first
      std::vector<std::string_view> written;
      std::vector<std::string> read;
      if (!class_texts_of(nodes, "value", {}, written, read)) return;
      if (report_merged_classes(ctx, nodes, written, read, table)) return;
      OneClassPerIdentity seen;
      for (std::size_t i = 0; i < nodes.size(); i++)
        if (const std::string* first = seen.add(identity(read[i]), read[i])) {
          report_duplicate(ctx, nodes[i], message(read[i], *first));
          return;
        }
    };
    classes(children_named(model.child("BayesOutput").child("TargetValueCounts"), "TargetValueCount"),
            "the TargetValueCounts of the BayesOutput",
            [](const std::string& cls, const std::string& first) { return bayes_output_class_twice_message(cls, first); });
    for (pugi::xml_node bi : model.child("BayesInputs").children("BayesInput")) {
      if (!bi.attribute("fieldName")) continue;
      const std::string field = bi.attribute("fieldName").value();
      const Binding* binding = lookup(bi, field);
      if (!binding) continue;  // E-SCOPE-UNRESOLVED first
      if (bi.child("PairCounts")) {
        const pugi::xml_node derived = bi.child("DerivedField");
        std::optional<TypeId> value_type = binding->type.type;
        if (derived) {
          const auto info = parse_datatype(derived.attribute("dataType").value());
          value_type = info ? std::optional<TypeId>(info->type) : std::nullopt;
        }
        const std::vector<pugi::xml_node> pairs = children_named(bi, "PairCounts");
        std::vector<std::string> texts;
        bool complete = true;
        for (pugi::xml_node pc : pairs) {
          complete = complete && pc.attribute("value");
          texts.emplace_back(pc.attribute("value").value());
        }
        if (complete && value_type) {
          // P6.6b, (h): load_scope.h derived_category_texts, category_texts.
          if (std::any_of(texts.begin(), texts.end(), [](const std::string& x) { return lexical::has_trailing_blank(x); }) &&
              (derived ? is_categorical_string_derived(derived) : is_categorical_string_value(binding)))
            texts = lexical::without_trailing_blanks_distinct(std::move(texts));
          OneEntryPerValue values(*value_type);
          for (std::size_t i = 0; i < pairs.size(); i++) {
            if (!value_key(texts[i], *value_type)) break;  // Value::document's load error, raised first
            if (const auto j = values.add(texts[i])) {
              report_duplicate(ctx, pairs[i],
                               bayes_pair_counts_twice_message(field, texts[i], pairs[*j].attribute("value").value(),
                                                               pairs[i].attribute("value").value()));
              break;
            }
            const std::string& value = texts[i];
            classes(children_named(pairs[i].child("TargetValueCounts"), "TargetValueCount"),
                    "the TargetValueCounts of a PairCounts", [&](const std::string& cls, const std::string& first) {
                      return bayes_pair_class_twice_message(field, value, cls, first);
                    });
          }
        }
      }
      if (bi.child("TargetValueStats"))
        classes(children_named(bi.child("TargetValueStats"), "TargetValueStat"), "the TargetValueStats of a BayesInput",
                [&](const std::string& cls, const std::string& first) {
                  return bayes_stats_class_twice_message(field, cls, first);
                });
    }
  }

  // SupportVectorMachineModel: a machine's two classes read as one (P6.28,
  // parse_machine), then for classification the machines' classes (P6.40),
  // after alternateBinaryTargetCategory fills in a missing alternate.
  void report_svm_machines(const Ctx& ctx, pugi::xml_node model) {
    const std::vector<pugi::xml_node> machines = children_named(model, "SupportVectorMachine");
    std::vector<std::string> target, alternate;
    for (pugi::xml_node m : machines) {
      const auto t = engine_class_text(m, m.attribute("targetCategory").value());
      const auto a = engine_class_text(m, m.attribute("alternateTargetCategory").value());
      if (!t || !a) return;
      if (const auto merged =
              svm_machine_classes_merged(m.name(), m.attribute("targetCategory").value(),
                                         m.attribute("alternateTargetCategory").value(),
                                         static_cast<bool>(m.attribute("alternateTargetCategory")), *t, *a)) {
        report_duplicate(ctx, m, *merged);
        return;
      }
      target.push_back(*t);
      alternate.push_back(*a);
    }
    if (machines.empty() || std::string_view(model.attribute("functionName").value()) != "classification") return;
    if (const pugi::xml_attribute binary = model.attribute("alternateBinaryTargetCategory")) {
      const auto a = engine_class_text(model, binary.value());
      if (!a) return;
      for (std::string& alt : alternate)
        if (alt.empty()) alt = *a;
    }
    // A single classification machine without an alternate takes one from
    // the target DataField's valid Values (SupportVectorMachineModel's
    // constructor): the first whose text differs from the machine's
    // targetCategory. It never names the machine's class: a string target's
    // classes are its texts, and a Value of any other type carries no text
    // there (the engine then refuses the machine for having no
    // alternateTargetCategory), so the report has nothing to check in it.
    const bool by_threshold =
        std::string_view(model.attribute("classificationMethod").value()) == "OneAgainstOne" || machines.size() == 1;
    const Binding* schema_target = engine_schema_target(model);
    if (const auto twice = svm_machine_classes_twice(
            std::vector<std::string_view>(target.begin(), target.end()),
            std::vector<std::string_view>(alternate.begin(), alternate.end()), by_threshold,
            engine_schema_target_type(model),
            schema_target ? target_mining_field(model.child("MiningSchema")).attribute("name").value() : ""))
      report_duplicate(ctx, machines[twice->later], twice->message);
  }

  void bind_segmentation(Ctx& ctx, pugi::xml_node seg, Scope& m, std::size_t model_index) {
    const auto method =
        enum_attr(ctx, seg, "multipleModelMethod",
                  {"majorityVote", "weightedMajorityVote", "average", "weightedAverage", "median", "weightedMedian",
                   "max", "sum", "weightedSum", "selectFirst", "selectAll", "modelChain"},
                  true);
    enum_attr(ctx, seg, "missingPredictionTreatment", {"returnMissing", "skipSegment", "continue"});
    number_attr(ctx, seg, "missingThreshold");
    m.chain = method && *method == "modelChain";
    // Design item P6.50: MultipleModels.html, "For the first seven
    // combination methods the models in all segments must have the same
    // target variable" (majorityVote, weightedMajorityVote, average,
    // weightedAverage, median, weightedMedian, max); sum and weightedSum
    // (for regression models, "The first six methods are applied to the
    // predicted values of all models for which the predicate evaluates to
    // true", sum and weightedSum among the six) combine them into one
    // prediction as well, and the warning quotes that sentence for them. Only
    // selectFirst, selectAll and modelChain return a segment's own result, so
    // only they map a segment's prediction to the MiningModel's target it
    // names (segment_target_positions); every other method combines every
    // segment's prediction as the MiningModel's target. Design item P6.56,
    // decision (23a): segments of such a method whose target MiningFields name
    // different fields are a load error, E-SEGMENT-TARGETS-DIFFER (P6.50's
    // warning W-SEGMENT-TARGETS-DIFFER; LoadScope::is_load_error), in load
    // mode as in report mode; nested MiningModels are checked each in its own
    // Segmentation. The three methods that return a segment's own result
    // never had the diagnostic and keep loading (P6.50: each target gets the
    // predictions of the segments that name it).
    const bool aggregates = method && *method != "selectFirst" && *method != "selectAll" && *method != "modelChain";
    std::optional<std::string> first_target;  // the first segment target MiningField's name, and its segment
    std::string first_segment;
    bool targets_differ = false;
    std::size_t k = 0;
    for (pugi::xml_node s : seg.children()) {
      if (s.type() != pugi::node_element || std::string_view(s.name()) == "Extension") continue;
      if (std::string_view(s.name()) != "Segment") {
        note_unsupported(ctx, s, "Segmentation content other than Segment");
        continue;
      }
      k++;
      if (m.chain) chain_segments_.emplace(s.internal_object(), static_cast<std::uint32_t>(k));
      Ctx sctx = ctx;
      const auto id = attr(s, "id");
      if (mode_ == Mode::Report)
        sctx.set_where("Segment " + (id ? detail::quoted(*id) : "#" + std::to_string(k)));
      else
        sctx.set_where(s);
      number_attr(sctx, s, "weight");
      // Segment predicates are "evaluated in M" (§3.2), after the chain
      // outputs of the segments above. Load mode: the engine resolves them.
      if (mode_ == Mode::Report) {
        bind_predicate_child(sctx, s);
        for (pugi::xml_node vw : s.children("VariableWeight"))
          if (const auto f = attr(vw, "field")) resolve(sctx, vw, *f);
      }
      pugi::xml_node child;
      for (pugi::xml_node c : s.children())
        if (c.type() == pugi::node_element && detail::is_model_element(c.name())) child = c;
      if (!child) {
        error(code::kRequired, sctx, s, "a model element is required (pmml-4-4.xsd)");
        continue;
      }
      if (aggregates && !targets_differ)
        if (const pugi::xml_node t = target_mining_field(child.child("MiningSchema"))) {
          const std::string name = t.attribute("name").value();
          const std::string segment = "Segment " + (id ? detail::quoted(*id) : "#" + std::to_string(k));
          if (!first_target) {
            first_target = name;
            first_segment = segment;
          } else if (name != *first_target) {
            targets_differ = true;
            error(code::kSegmentTargetsDiffer, sctx, t,
                  "the segments predict different target fields, " + detail::quoted(*first_target) + " (" +
                      first_segment + ") and " + detail::quoted(name) + " (" + segment +
                      "), under multipleModelMethod=" + detail::quoted(*method) +
                      ", which combines every segment's prediction into one target's " +
                      (*method == "sum" || *method == "weightedSum"
                           ? std::string("(MultipleModels.html: \"The first six methods are applied to the "
                                         "predicted values of all models for which the predicate evaluates "
                                         "to true\", sum and weightedSum among them)")
                           : std::string("(MultipleModels.html: \"For the first seven combination methods "
                                         "the models in all segments must have the same target "
                                         "variable\")")));
          }
        }
      const std::size_t c =
          bind_model(child, m, &m, mode_ == Mode::Report ? m.label + " > " + sctx.where_text : std::string());
      models_[model_index].children.push_back(c);
      if (!m.chain) continue;
      scopes_[models_[c].scope].chain_position = static_cast<std::uint32_t>(k);
      // FieldScope.html: "In a model chain, all Outputs from the segment
      // models become part of the enclosing mining model scope"; "Outputs
      // cannot be duplicated across segment since they all belong to the
      // same scope".
      Scope& child_scope = scopes_[models_[c].scope];
      for (const Binding* ordered : models_[c].output_order) {
        const auto found = child_scope.outputs.find(ordered->name);
        if (found == child_scope.outputs.end()) continue;
        Binding* o = found->second;
        // "The names of OutputFields must be unique from any other names in
        // their scope": the chain's scope also holds the MiningModel's own
        // OutputFields, declared before its segments are bound.
        if (m.chain_outputs.count(o->name) || m.mining.count(o->name) || m.local.count(o->name) ||
            m.outputs.count(o->name)) {
          Ctx octx = sctx;
          if (!m.chain_outputs.count(o->name) && !m.local.count(o->name) && !m.outputs.count(o->name) &&
              shadow_warning(octx, o->declaration, m, o->name, "OutputField of a model chain segment", false))
            continue;
          error(code::kNameDuplicate, octx, o->declaration,
                "OutputField " + detail::quoted(o->name) +
                    " is already a name in the model chain's scope (FieldScope.html: \"Outputs cannot be duplicated "
                    "across segment since they all belong to the same scope\")");
          // Still a chain output unless an earlier segment's is (emplace
          // keeps the first): a later segment's MiningField naming it then
          // resolves, and the duplicate is the document's only error.
        }
        m.chain_outputs.emplace(o->name, o);
      }
    }
  }

  // ---------------------------------------------------------------- model bodies
  void resolve_field_attributes(Ctx& ctx, pugi::xml_node node) {
    const std::string_view n = node.name();
    for (const auto& e : detail::kFieldNameAttributes) {
      if (e.element != n) continue;
      for (std::string_view a : e.attributes)
        if (const auto v = attr(node, std::string(a).c_str())) resolve(ctx, node, *v);
    }
  }

  // A value of the model's target (Node@score, ScoreDistribution@value,
  // RegressionTable@targetCategory, ...): §3.4 "category values by the rule
  // above".
  void target_value(Ctx& ctx, pugi::xml_node node, const char* attribute) {
    const auto v = attr(node, attribute);
    if (!v || !ctx.model) return;
    if (ctx.model->target)
      document_value(ctx, node, ctx.model->target->type.type, *v, attribute, ctx.model->target);
    target_blanks(ctx, node, target_of(node), *v, std::string(node.name()) + "@" + attribute);
  }

  // Design item P6.28 (decided 2026-11-22, (10n)): a document text naming a
  // class of a categorical string target that ends in XML blanks is read
  // without them (target_class_text), as the target's actual value and
  // Values are; the document breaks DataDictionary.html's rule ("categorical
  // values in PMML must not have trailing blanks"), so a warning.
  void target_blanks(const Ctx& ctx, pugi::xml_node node, const Binding* target, std::string_view text,
                     const std::string& what) {
    if (!lexical::has_trailing_blank(text) || !is_categorical_string_input(target)) return;
    const std::string read = target_class_text(target, std::string(text));
    // P6.28 verification: a text of blanks only reads as no class, a load
    // error (load_scope.h throw_blank_target_class).
    if (read.empty()) {
      error(code::kValueMalformed, ctx, node,
            what + "=" + detail::quoted_escaped(text) + " names a class of categorical string target " +
                detail::quoted(target->name) +
                " and is made only of blanks; read without its trailing blanks (DataDictionary.html: \"categorical "
                "values in PMML must not have trailing blanks\") it is the empty string, no class (P6.28, D69)");
      return;
    }
    warning(code::kCategoryTrailingBlanks, ctx, node,
            what + "=" + detail::quoted_escaped(text) + " names a class of categorical string target " +
                detail::quoted(target->name) +
                " and has trailing blanks (DataDictionary.html: \"categorical values in PMML must not have "
                "trailing blanks\"); it is read as " +
                detail::quoted_escaped(read) +
                (read == text ? ", the target's Values having a class of its text without them" : ", as the target is") +
                " (P6.28, D69)");
  }

  // Design item P6.31 (B86, D71): a TargetValueStat whose class is no class
  // of the BayesOutput's TargetValueCounts. NaiveBayes.html: "P(Ti) =
  // count[Ti]/Sum k count[Tk]" and "a TargetValueCount whose count is zero may
  // be omitted", so such a class has the count 0, the prior 0 and no
  // posterior, and its distribution changes no probability: the engine does
  // not read it (naivebayesmodel.h parse_inputs). Not an error (the spec does
  // not forbid it), but no longer silent. Both texts are read as the engine
  // reads them (P6.28: a categorical string target's class without its
  // trailing blanks).
  void bayes_stat_class(const Ctx& ctx, pugi::xml_node tvs) {
    const auto v = attr(tvs, "value");
    if (!v || !ctx.model) return;
    const Binding* target = target_of(tvs);
    // P6.37 (B99, D83): a class is a value of the target, compared as the
    // engine's NaiveBayesModel matches it (class_identity, label_text): a
    // non-string target's text by the value it names, written as Java writes
    // it, a zero as +0 ("1" and "1.0" of an integer target, "0" and "-0" of
    // a double one, are one class); a text that is no value of the type is
    // its own identity.
    const std::optional<TypeId> type = target ? target->type.type : std::nullopt;
    const auto read = [target, type](std::string_view t) {
      std::string text = lexical::has_trailing_blank(t) && is_categorical_string_input(target)
                             ? target_class_text(target, std::string(t))
                             : std::string(t);
      if (!type || *type == TypeId::String) return text;
      if (*type == TypeId::Boolean) {
        bool parsed = false;
        return lexical::parse_boolean(text, parsed) ? java::boolean_text(parsed) : text;
      }
      const java::Kind kind = *type == TypeId::Integer ? java::Kind::INTEGER
                              : *type == TypeId::Float ? java::Kind::FLOAT
                                                       : java::Kind::DOUBLE;
      double parsed = 0;
      if (!java::parse(text, parsed)) return text;
      if (parsed == 0) parsed = 0.0;
      return java::text({parsed, kind});
    };
    const std::string cls = read(*v);
    for (pugi::xml_node c :
         ctx.model->element.child("BayesOutput").child("TargetValueCounts").children("TargetValueCount"))
      if (const auto cv = attr(c, "value"); cv && read(*cv) == cls) return;
    warning(code::kBayesClassUnknown, ctx, tvs,
            "class " + detail::quoted_escaped(*v) +
                " is no class of the BayesOutput's TargetValueCounts; not read: the class has the count 0 "
                "(NaiveBayes.html: \"a TargetValueCount whose count is zero may be omitted\"), so the prior "
                "P(Ti) = count[Ti]/Sum k count[Tk] is 0 and its distribution changes no probability (P6.31, D71)");
  }

  // A value of a field (CategoricalPredictor@value, PPCell@value, ...).
  void field_value(Ctx& ctx, pugi::xml_node node, const Binding* field, const char* attribute) {
    const auto v = attr(node, attribute);
    if (!v || !field) return;
    document_value(ctx, node, field->type.type, *v, attribute, field);
  }

  // Design item P6.6b (decided 2026-11-20 after P6.7 (d)): a document value
  // compared with the input of a categorical string field (a Value of it, a
  // predicate's value, a CategoricalPredictor's, a MapValues key cell, ...)
  // that ends in XML blanks. DataDictionary.html: "Trailing blanks in
  // categorical input values are not significant, and categorical values in
  // PMML must not have trailing blanks." The input is read without them
  // (P6.6, D49), so the engine reads the value without them too and the
  // document keeps matching; the document breaks the rule, so a warning.
  void category_blanks(const Ctx& ctx, pugi::xml_node node, const Binding* field, std::string_view text,
                       const std::string& what) {
    if (!lexical::has_trailing_blank(text) || !field) return;
    // A TransformationDictionary body is read in each model that evaluates
    // it, by that model's MiningField (view_of; the engine's
    // TransformationDictionary::read_categories_in): warned of once the
    // models are bound, when one of them reads the field as a categorical
    // string (flush_td_category_blanks).
    if (field->origin == Origin::DataField && td_derived_field(node)) {
      td_category_blanks_.push_back(TdCategoryBlank{ctx, node, field, std::string(text), what});
      return;
    }
    if (!is_categorical_string_value(field)) return;
    warn_category_blanks(ctx, node, field->name, text, what);
  }

  // The TD values category_blanks deferred: warned of when a model element
  // of the document evaluates the TD DerivedField with a MiningField that
  // reads the field as a categorical string, or, for a model without a
  // MiningField of it (or a document without models), the DataField does.
  void flush_td_category_blanks() {
    for (const TdCategoryBlank& t : td_category_blanks_) {
      bool trimmed = false;
      bool any_model = false;
      for (const Scope& s : scopes_) {
        if (s.kind != Scope::Kind::Model) continue;
        any_model = true;
        if (is_categorical_string_value(view_of(t.node, t.field->name, s.element))) {
          trimmed = true;
          break;
        }
      }
      if (!any_model) trimmed = is_categorical_string_value(t.field);
      if (trimmed) warn_category_blanks(t.ctx, t.node, t.field->name, t.text, t.what);
    }
    td_category_blanks_.clear();
  }
  // The TD orderings check_order_operand deferred (P6.22, decision (10m)):
  // an error for each model element of the document that evaluates the
  // DerivedField the ordering is in (evaluated_derived_fields, the engine's
  // rule: since P6.38 only where the model element references it) and whose
  // view of the field (view_of, as flush_td_category_blanks
  // reads it) is categorical, or, in a document without models, when the
  // DataField is (the engine's: load_scope.h check_td_orderings_in).
  // Report mode only: in Load mode the engine raises the error itself.
  void flush_td_categorical_orderings() {
    if (mode_ == Mode::Load || td_orderings_.empty()) {
      td_orderings_.clear();
      return;
    }
    std::unordered_map<const Scope*, std::unordered_set<std::string>> evaluated;
    for (const Scope& s : scopes_)
      if (s.kind == Scope::Kind::Model && evaluates_derived_fields(s)) {
        const std::vector<std::string> order = evaluated_derived_fields(s);
        evaluated[&s] = std::unordered_set<std::string>(order.begin(), order.end());
      }
    for (const TdOrdering& t : td_orderings_) {
      const std::string message = located(t.ctx, t.node, t.what + ": " + categorical_ordering(t.field->name));
      const pugi::xml_node derived = td_derived_field(t.node);
      const std::string name = derived.attribute("name").value();
      bool any_model = false;
      for (const Scope& s : scopes_) {
        if (s.kind != Scope::Kind::Model) continue;
        any_model = true;
        const auto it = evaluated.find(&s);
        if (it == evaluated.end() || !it->second.count(name) || dictionary_field(s, name) != derived) continue;
        if (categorical_in_view(s, t.node, t.field->name))
          add(Severity::Error, code::kCategoricalOrdering, &s, t.node, message);
      }
      if (!any_model && is_categorical_field(t.field))
        add(Severity::Error, code::kCategoricalOrdering, nullptr, t.node, message);
    }
    td_orderings_.clear();
  }
  // Whether the engine evaluates DerivedFields for the model element of `s`
  // (an InternalModel, core/internal_model.h): every model element but an
  // AnomalyDetectionModel, which hands the TransformationDictionary to its
  // inner model (anomalydetectionevaluator.h).
  static bool evaluates_derived_fields(const Scope& s) {
    return std::strcmp(s.element.name(), "AnomalyDetectionModel") != 0;
  }
  // The DerivedField of the name `name` in the dictionary the engine gives
  // the model element of `s` (InternalModel::transformation_dictionary): the
  // TransformationDictionary's, overridden by the LocalTransformations of
  // each MiningModel `s` is a segment of, outermost first, then by its own
  // (a segment's model copies its MiningModel's dictionary,
  // ensemblemodel.h; an AnomalyDetectionModel's inner model gets the TD
  // only). An empty node: no such DerivedField.
  // A LocalTransformations DerivedField is read from the document: one that
  // shadows a name is not declared (shadow_warning), but the engine adds it,
  // the later of two of one name winning (TransformationDictionary::put).
  pugi::xml_node dictionary_field(const Scope& s, const std::string& name) const {
    if (const pugi::xml_node local = local_dictionary_field(s, name)) return local;
    const auto it = document_->td_fields.find(name);
    return it == document_->td_fields.end() ? pugi::xml_node() : it->second->declaration;
  }
  // The LocalTransformations part of dictionary_field: the DerivedField of
  // the name `name` in the LocalTransformations of the model element of `s`
  // or of a MiningModel it is a segment of, the innermost winning, or an
  // empty node.
  static pugi::xml_node local_dictionary_field(const Scope& s, std::string_view name) {
    for (const Scope* c = &s;; c = c->enclosing) {
      pugi::xml_node found;
      for (pugi::xml_node df : c->element.child("LocalTransformations").children("DerivedField"))
        if (name == df.attribute("name").value()) found = df;
      if (found) return found;
      if (!c->enclosing || c->enclosing->kind != Scope::Kind::Model ||
          std::strcmp(c->enclosing->element.name(), "MiningModel") != 0)
        break;
    }
    return {};
  }
  // P6.22, (10m): categorical_in_view for the model element of `s`.
  bool categorical_in_view(const Scope& s, pugi::xml_node from, std::string_view name) const {
    if (const pugi::xml_node local = local_dictionary_field(s, name))
      return std::strcmp(local.attribute("optype").value(), "categorical") == 0;
    return is_categorical_field(view_of(from, name, s.element));
  }
  // Design items P6.22, decision (10m), and P6.38, decision (13v): the
  // DerivedFields the engine evaluates for the model element of `s`, by the
  // rule its DAG builder uses (bind/evaluation_order.h, core/dagbuilder.h): a
  // DerivedField of the model's dictionary (dictionary_field) that the model
  // element references (referenced_names: directly, through a DerivedField
  // it evaluates, or as a need of one of its segments) and whose every input
  // (expression_inputs, the engine's Expression::inputs) is a DerivedField
  // of that dictionary the model evaluates or a field its MiningSchema
  // lists (MiningSchema::references: any MiningField, DataField or not).
  static std::vector<std::string> evaluated_derived_fields(const Scope& s) {
    return instantiated_derived_fields(s.element);
  }
  // Decided 2026-11-21, (h): a string value of `element` (a Constant, a
  // Discretize, a MapValues, a FieldRef's or an `if` Apply's mapMissingTo or
  // defaultValue) that a DerivedField declared categorical string can be as
  // written (categorical_value_owner: its expression, or a THEN or ELSE of
  // an `if` that is) is read without its trailing blanks (load_scope.h
  // derived_category_text, compared_constant_text).
  void derived_value_blanks(const Ctx& ctx, pugi::xml_node element, pugi::xml_node node, StaticType type,
                            std::string_view text, const std::string& what) {
    if (type != TypeId::String || !lexical::has_trailing_blank(text)) return;
    const pugi::xml_node derived = categorical_value_owner(element);
    if (!derived) return;
    warn_category_blanks(ctx, node, derived_label(derived), text, what);
  }
  // The name of the DerivedField `derived`, or for an unnamed one (a
  // BayesInput's) what it is the DerivedField of, for messages.
  static std::string derived_label(pugi::xml_node derived) {
    if (const auto name = attr(derived, "name")) return std::string(*name);
    return std::string("the DerivedField of ") + derived.parent().name() + " " +
           derived.parent().attribute("fieldName").value();
  }
  void warn_category_blanks(const Ctx& ctx, pugi::xml_node node, std::string_view field, std::string_view text,
                            const std::string& what) {
    warning(code::kCategoryTrailingBlanks, ctx, node,
            what + "=" + detail::quoted_escaped(text) + " of categorical string field " + detail::quoted(field) +
                " has trailing blanks (DataDictionary.html: \"categorical values in PMML must not have trailing "
                "blanks\"); it is read as " +
                detail::quoted_escaped(lexical::without_trailing_blanks(text)) +
                ", as the input is, unless its table already has that key (P6.6b, D62)");
  }

  // P6.6b for a MiningField `mf` that holds the binding `held` (its own, or
  // in Load mode a pass-through's source) and reads `source`: when its model
  // reads the field as a categorical string (is_categorical_string_input over
  // `held`, the one test the engine's MiningField makes through
  // load_scope.h mining_categorical_input), the engine reads the DataField's
  // Values and the MiningField's two replacements without their trailing
  // blanks (core/miningfield.h), so each one that has them is warned of; a
  // DataField Value once, whichever model reads it first.
  void mining_category_blanks(const Ctx& ctx, pugi::xml_node mf, const Binding* held, const Binding* source) {
    if (!source || !is_categorical_string_input(held)) return;
    const Binding* root = source;
    while (root->source) root = root->source;
    if (root->origin != Origin::DataField) return;
    // Whether the DataField has a Value with trailing blanks, found once per
    // DataField (a forest has a MiningField of it in every segment).
    auto [known, fresh] = blank_value_fields_.try_emplace(root, false);
    if (fresh)
      for (pugi::xml_node v : root->declaration.children("Value"))
        if (const auto value = attr(v, "value"); value && lexical::has_trailing_blank(*value)) known->second = true;
    if (known->second) {
      for (pugi::xml_node v : root->declaration.children("Value")) {
        const auto value = attr(v, "value");
        if (!value || !lexical::has_trailing_blank(*value)) continue;
        if (!blank_values_warned_.insert(v.internal_object()).second) continue;
        Ctx vctx = ctx;  // located at the DataField, in the model that reads it so
        vctx.set_where(root->declaration);
        warn_category_blanks(vctx, v, root->name, *value, "Value@value");
      }
    }
    for (const char* rep : {"missingValueReplacement", "invalidValueReplacement"})
      if (const auto text = attr(mf, rep); text && lexical::has_trailing_blank(*text))
        warn_category_blanks(ctx, mf, root->name, *text, std::string("MiningField@") + rep);
  }

  const Binding* resolve_attr(Ctx& ctx, pugi::xml_node node, const char* attribute, bool required = true) {
    const auto v = attr(node, attribute);
    if (!v) {
      if (required)
        error(code::kRequired, ctx, node, std::string("attribute ") + attribute + " is required (pmml-4-4.xsd)");
      return nullptr;
    }
    return resolve(ctx, node, *v);
  }

  // A PredictorTerm: its coefficient, its FieldRefs (references, numbers)
  // and its name. P6.53 (B132): PredictorTerm@name names the term, no field
  // (no reference: bind/evaluation_order.h kElementRules); Regression.html:
  // it "should be unique from any other field names with the scope of this
  // RegressionModel". A field of the scope: a name lookup() resolves from the
  // term, or an OutputField of the model. Load code in a section of its own
  // (core/load_section.h), so that the scoring code in __text keeps its
  // instructions; the section's growth still moves __stubs and __TEXT,__const
  // after it (design As built (P6.53), Gates).
  CPMML_LOAD_SECTION void bind_predictor_term(Ctx& ctx, pugi::xml_node node) {
    number_attr(ctx, node, "coefficient", true);
    if (const auto name = attr(node, "name"))
      if (lookup(node, *name, nullptr) || (ctx.model && ctx.model->outputs.find(*name) != ctx.model->outputs.end()))
        add(Severity::Warning, code::kPredictorTermNamesField, ctx.model, node,
            located(ctx, node,
                    "name " + detail::quoted_escaped(*name) +
                        " is the name of a field of the model's scope; it names the term, and that field is not "
                        "read for it (Regression.html: the name \"should be unique from any other field names with "
                        "the scope of this RegressionModel\")"));
    for (pugi::xml_node c : node.children()) {
      if (c.type() != pugi::node_element) continue;
      if (std::string_view(c.name()) == "FieldRef")
        // B38 (P6.8): the engine makes a string an invalid record.
        require_numeric(ctx, c, bind_fieldref(ctx, c).field,
                        "PredictorTerm multiplies numbers (Regression.html: \"The type of all fields referenced "
                        "within PredictorTerm must be continuous\")");
      else
        visit_body(ctx, c);
    }
  }

  void visit_children(Ctx& ctx, pugi::xml_node node) {
    for (pugi::xml_node c : node.children())
      if (c.type() == pugi::node_element) visit_body(ctx, c);
  }

  void visit_body(Ctx& ctx, pugi::xml_node node) {
    const std::string_view n = node.name();
    if (detail::is_predicate(n)) return bind_predicate(ctx, node);
    if (n == "Node") {
      target_value(ctx, node, "score");
      number_attr(ctx, node, "recordCount");
      bind_predicate_child(ctx, node);
      for (pugi::xml_node c : node.children())
        if (c.type() == pugi::node_element && !detail::is_predicate(c.name())) visit_body(ctx, c);
      return;
    }
    if (n == "ScoreDistribution") {
      if (!attr(node, "value")) error(code::kRequired, ctx, node, "attribute value is required (pmml-4-4.xsd)");
      target_value(ctx, node, "value");
      for (const char* a : {"recordCount", "confidence", "probability"}) number_attr(ctx, node, a);
      return visit_children(ctx, node);
    }
    if (n == "SimpleRule" || n == "CompoundRule") {
      target_value(ctx, node, "score");
      bind_predicate_child(ctx, node);
      for (pugi::xml_node c : node.children())
        if (c.type() == pugi::node_element && !detail::is_predicate(c.name())) visit_body(ctx, c);
      return;
    }
    if (n == "RuleSet") {
      target_value(ctx, node, "defaultScore");
      return visit_children(ctx, node);
    }
    if (n == "RegressionTable") {
      target_value(ctx, node, "targetCategory");
      number_attr(ctx, node, "intercept", true);
      // P6.51 (B125): Regression.html "a RegressionTable must not have
      // multiple NumericPredictors with the same name"; both terms are summed
      // (W-NUMERIC-PREDICTOR-TWICE, once per repeated predictor).
      std::unordered_map<std::string_view, std::size_t> numeric;
      std::size_t position = 0;
      for (pugi::xml_node c = node.child("NumericPredictor"); c; c = c.next_sibling("NumericPredictor")) {
        const std::string_view name = c.attribute("name").value();
        if (const auto [it, inserted] = numeric.emplace(name, ++position); !inserted)
          warning(code::kNumericPredictorTwice, ctx, c,
                  "NumericPredictors " + std::to_string(it->second) + " and " + std::to_string(position) +
                      " of the table name field " + detail::quoted_escaped(name) +
                      "; both terms are summed (Regression.html: \"a RegressionTable must not have multiple "
                      "NumericPredictors with the same name\")");
      }
      return visit_children(ctx, node);
    }
    if (n == "NumericPredictor") {
      // B38 (P6.8): the engine makes a string an invalid record.
      require_numeric(ctx, node, resolve_attr(ctx, node, "name"),
                      "NumericPredictor reads a number (Regression.html: \"Defines a numeric independent "
                      "variable\")");
      // B7: NumericPredictor@exponent is INT-NUMBER.
      int_attr(ctx, node, "exponent");
      number_attr(ctx, node, "coefficient", true);
      return visit_children(ctx, node);
    }
    if (n == "CategoricalPredictor") {
      const Binding* b = resolve_attr(ctx, node, "name");
      field_value(ctx, node, b, "value");
      if (const auto v = attr(node, "value")) category_blanks(ctx, node, b, *v, "CategoricalPredictor@value");
      number_attr(ctx, node, "coefficient", true);
      return visit_children(ctx, node);
    }
    if (n == "PredictorTerm") return bind_predictor_term(ctx, node);
    if (n == "NeuralInput" || n == "NeuralOutput") {
      for (pugi::xml_node c : node.children()) {
        if (c.type() != pugi::node_element) continue;
        if (std::string_view(c.name()) == "DerivedField")
          bind_inline_derived(ctx, c);
        else
          visit_body(ctx, c);
      }
      return;
    }
    if (n == "BayesInput" || n == "BayesOutput") {
      const Binding* b = resolve_attr(ctx, node, "fieldName");
      StaticType input_type = b ? b->type.type : std::nullopt;
      bool derived = false;  // the PairCounts values are the inline DerivedField's, no input's
      for (pugi::xml_node c : node.children()) {
        if (c.type() != pugi::node_element) continue;
        const std::string_view cn = c.name();
        if (cn == "DerivedField") {
          bind_inline_derived(ctx, c);
          input_type = declared_type(ctx, c, false);
          if (n == "BayesInput") check_bayes_derived(ctx, node, c);
          derived = true;
        } else if (cn == "PairCounts") {
          // PairCounts@value is a value of the input (after its DerivedField).
          if (const auto v = attr(c, "value")) {
            document_value(ctx, c, input_type, *v, "PairCounts@value", b);
            if (!derived && n == "BayesInput") category_blanks(ctx, c, b, *v, "PairCounts@value");
            // Decided 2026-11-21, (h): the values of a categorical string
            // DerivedField (load_scope.h derived_category_texts).
            if (derived && n == "BayesInput" && lexical::has_trailing_blank(*v) &&
                is_categorical_string_derived(node.child("DerivedField")))
              warn_category_blanks(ctx, c, derived_label(node.child("DerivedField")), *v, "PairCounts@value");
          }
          visit_children(ctx, c);
        } else {
          visit_body(ctx, c);
        }
      }
      return;
    }
    if (n == "TargetValueCounts" || n == "TargetValueStats") return visit_children(ctx, node);
    if (n == "TargetValueCount" || n == "TargetValueStat") {
      target_value(ctx, node, "value");
      if (n == "TargetValueStat") bayes_stat_class(ctx, node);
      return visit_children(ctx, node);
    }
    if (n == "ClusteringField" || n == "KNNInput") {
      resolve_attr(ctx, node, "field");
      return visit_children(ctx, node);
    }
    if (n == "TrainingInstances") return bind_training_instances(ctx, node);
    if (n == "Predictor") {
      const Binding* b = resolve_attr(ctx, node, "name");
      for (pugi::xml_node c : node.children()) {
        if (c.type() != pugi::node_element) continue;
        if (std::string_view(c.name()) == "Categories") {
          for (pugi::xml_node cat : c.children("Category")) field_value(ctx, cat, b, "value");
        } else {
          visit_body(ctx, c);
        }
      }
      return;
    }
    if (n == "PPCell") {
      const Binding* b = resolve_attr(ctx, node, "predictorName");
      // A factor's PPCell@value is a level of the factor; a covariate's is an
      // exponent (GeneralRegression.html), a number.
      bool factor = false;
      if (const auto pn = attr(node, "predictorName"))
        for (pugi::xml_node p : ctx.model->element.child("FactorList").children("Predictor"))
          if (attr(p, "name") == pn) factor = true;
      if (factor) {
        field_value(ctx, node, b, "value");
        if (const auto v = attr(node, "value")) category_blanks(ctx, node, b, *v, "PPCell@value");
      } else
        number_attr(ctx, node, "value", true);
      target_value(ctx, node, "targetCategory");
      return visit_children(ctx, node);
    }
    if (n == "PCell") {
      target_value(ctx, node, "targetCategory");
      number_attr(ctx, node, "beta", true);
      return visit_children(ctx, node);
    }
    if (n == "SupportVectorMachine") {
      target_value(ctx, node, "targetCategory");
      target_value(ctx, node, "alternateTargetCategory");
      return visit_children(ctx, node);
    }
    if (n == "VectorFields") {
      for (pugi::xml_node c : node.children()) {
        if (c.type() != pugi::node_element) continue;
        if (std::string_view(c.name()) == "FieldRef")
          bind_fieldref(ctx, c);
        else
          visit_body(ctx, c);
      }
      return;
    }
    if (n == "Attribute") {  // Scorecard
      bind_predicate_child(ctx, node);
      number_attr(ctx, node, "partialScore");
      for (pugi::xml_node c : node.children()) {
        if (c.type() != pugi::node_element || detail::is_predicate(c.name())) continue;
        if (std::string_view(c.name()) == "ComplexPartialScore") {
          if (const pugi::xml_node e = expression_child(ctx, c)) bind_expression(ctx, e, std::nullopt);
        } else {
          visit_body(ctx, c);
        }
      }
      return;
    }
    if (n == "Item") {  // AssociationModel
      // AssociationRules.html: "PMML 4.3 added optional attributes field and
      // category that help to link the items to the data"; Item@value is the
      // item as in the input data (it may be a field name), category the
      // field's value.
      const Binding* b = resolve_attr(ctx, node, "field", false);
      field_value(ctx, node, b, "category");
      if (const auto v = attr(node, "category")) category_blanks(ctx, node, b, *v, "Item@category");
      number_attr(ctx, node, "weight");
      return visit_children(ctx, node);
    }
    if (n == "TestDistributions") {  // BaselineModel
      resolve_attr(ctx, node, "field");
      resolve_attr(ctx, node, "weightField", false);
      return visit_children(ctx, node);
    }
    if (n == "FieldValue" || n == "FieldValueCount") {
      const Binding* b = resolve_attr(ctx, node, "field");
      field_value(ctx, node, b, "value");
      return visit_children(ctx, node);
    }
    if (n == "DerivedField") return bind_inline_derived(ctx, node);
    if (detail::is_expression(n)) {
      bind_expression(ctx, node, std::nullopt);
      return;
    }
    if (detail::is_inert(n)) {
      resolve_field_attributes(ctx, node);
      if (n != "Extension") visit_children(ctx, node);
      return;
    }
    note_unsupported(ctx, node, "no binder rule for it yet");
  }

  // Whether a training cell of the column bound to `field` is judged by its
  // field's type (design item P6.33, B80, B89), as the engine reads it
  // (knnmodel.h): a cell the engine reads through its MiningField
  // (`treated`: the target's, training_target; a KNNInput's on the direct
  // path, direct_cell; any MiningField's but a target's or a group's on the
  // derived path, MiningSchema::prepare) is no malformed text when it is
  // empty (D54) or a DataDictionary missing marker, both missing values, nor
  // when it is no value of the type under invalidValueTreatment asMissing or
  // asValue, which replace it (MiningSchema.html: asValue "specifies that an
  // invalid input value should be replaced with the value specified by
  // attribute invalidValueReplacement"). Any other cell is judged as before,
  // warnings included (an integer cell "9.0" under asValue is still
  // W-TEXT-WIDENED): a malformed one is E-VALUE-MALFORMED, which the engine
  // refuses (a KNNInput's: a load error) or fails every record with (the
  // target's, D74). A column the engine does not read through a MiningField
  // (a group field's, a DerivedField's, on the direct path a field that is no
  // KNNInput) is judged as before.
  bool training_cell_typed(const Binding* field, bool treated, std::string_view text) {
    if (!treated || field->origin != Origin::MiningField) return true;
    if (text.empty()) return false;
    const Binding* data = field->source;
    while (data && data->origin == Origin::MiningField) data = data->source;
    if (data && data->origin == Origin::DataField)
      for (pugi::xml_node v : data->declaration.children("Value"))
        if (std::string_view(v.attribute("property").value()) == "missing" &&
            std::string_view(v.attribute("value").value()) == text)
          return false;
    const std::string_view treatment = field->declaration.attribute("invalidValueTreatment").value();
    if (treatment != "asMissing" && treatment != "asValue") return true;
    return !field->type.type || read_document_text(*field->type.type, text, parse_ctx_).rule != TextRule::Malformed;
  }

  // Whether the engine reads the column bound to `field` through its
  // MiningField (training_cell_typed): `knn_inputs` the KNNInput fields,
  // `direct` whether every one of them is an InstanceField (knnmodel.h
  // parse_training_instances).
  static bool training_cell_treated(const Binding* field, bool direct,
                                    const std::unordered_set<std::string_view>& knn_inputs) {
    if (!field || field->origin != Origin::MiningField) return false;
    if (field->target_usage) return true;
    if (std::string_view(field->declaration.attribute("usageType").value()) == "group") return false;
    return !direct || knn_inputs.count(field->name) > 0;
  }

  void bind_training_instances(Ctx& ctx, pugi::xml_node node) {
    std::unordered_map<std::string, const Binding*> columns;
    for (pugi::xml_node c : node.children()) {
      if (c.type() != pugi::node_element) continue;
      const std::string_view cn = c.name();
      if (cn == "InstanceFields") {
        for (pugi::xml_node inf : c.children("InstanceField")) {
          const auto f = attr(inf, "field");
          if (!f) {
            error(code::kRequired, ctx, inf, "attribute field is required (pmml-4-4.xsd)");
            continue;
          }
          // NearestNeighborModel's instanceIdVariable may be a column of the
          // table only; it is not a field of the model.
          const Binding* b = nullptr;
          if (attr(ctx.model->element, "instanceIdVariable") != f) b = resolve(ctx, inf, *f);
          columns.emplace(std::string(attr(inf, "column").value_or(*f)), b);
        }
      } else if (cn == "InlineTable") {
        // The KNNInputs, and whether every one is an InstanceField (the
        // direct path, knnmodel.h).
        std::unordered_set<std::string_view> knn_inputs;
        bool direct = true;
        for (pugi::xml_node ki : ctx.model->element.child("KNNInputs").children("KNNInput")) {
          const std::string_view f = ki.attribute("field").value();
          knn_inputs.insert(f);
          bool instance = false;
          for (pugi::xml_node inf : node.child("InstanceFields").children("InstanceField"))
            instance = instance || f == std::string_view(inf.attribute("field").value());
          direct = direct && instance;
        }
        // A cell is a value of its column's field (§3.4).
        for (pugi::xml_node row : c.children("row"))
          for (pugi::xml_node cell : row.children()) {
            if (cell.type() != pugi::node_element) continue;
            const auto it = columns.find(cell.name());
            if (it == columns.end() || !it->second) continue;
            if (training_cell_typed(it->second, training_cell_treated(it->second, direct, knn_inputs),
                                    xml::text(cell)))
              document_value(ctx, cell, it->second->type.type, xml::text(cell), "cell <" + it->first + ">",
                             it->second);
            category_blanks(ctx, cell, it->second, xml::text(cell), "InlineTable cell <" + it->first + ">");
          }
      } else if (cn == "Extension") {
        continue;
      } else {
        note_unsupported(ctx, c, cn == "TableLocator" ? "external tables" : "TrainingInstances content");
      }
    }
  }
};

}  // namespace cpmml::bind

#endif  // CPMML_BIND_BINDER_H
