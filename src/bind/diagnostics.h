/*******************************************************************************
 * Copyright 2026 Khalid Daoud. All rights reserved.
 * Author: Khalid Daoud
 *******************************************************************************/

#ifndef CPMML_BIND_DIAGNOSTICS_H
#define CPMML_BIND_DIAGNOSTICS_H

/**
 * Design note -- what the binder reports (docs/design/typed-core.md §3.6, §3.7).
 *
 * A Diagnostic is a stable code, a message naming the element, the enclosing
 * model, and the document line (pugixml's offset_debug, counted in lines).
 * Code, message and line are enough to act on (review O4).
 *
 * Three severities:
 *
 *   Error        the document is wrong by a rule the spec states ("must",
 *                "is not valid PMML", "it is an error"), or the design makes
 *                it a load error (§2.7 string x number ordering, Q7 boolean
 *                mixed with numbers). P2 makes these fail the load.
 *   Warning      the document is accepted, as the design decided (Q3, Q4,
 *                Q6, D22 slot widening, Q2 narrowing casts), but a reader
 *                should know.
 *   Unsupported  the binder does not type this element or rule yet. Not a
 *                verdict on the document: it is the binder's own gap, listed
 *                so that nothing is skipped silently (the project rule).
 *
 * In report mode (P1.2) nothing fails: test/bind_report.cc writes every
 * diagnostic of every fixture to test/data/bind_baseline.txt. The codes are
 * the design's where it names one (E-SCOPE-UNRESOLVED, E-TYPE-ORDER-MIXED,
 * W-SCOPE-IMPLICIT, W-FORWARD-REF, W-ORDINAL-STRING-NO-VALUES,
 * W-SLOT-WIDENED, E-ORDINAL-VALUE-UNKNOWN for D47, E-CATEGORICAL-ORDERING
 * for P6.22, which replaced Q6's W-ORDER-CATEGORICAL); the others are listed
 * below
 * with the rule each stands for.
 *
 * Since P2.1 the engine binds every document at load through
 * bind/load_scope.h (Binder::Mode::Load).
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cpmml::bind {

enum class Severity : std::uint8_t { Error, Warning, Unsupported };

constexpr std::string_view severity_name(Severity s) {
  switch (s) {
    case Severity::Error:
      return "error";
    case Severity::Warning:
      return "warning";
    case Severity::Unsupported:
      return "unsupported";
  }
  return "?";
}

// The stable codes. Each names the rule it stands for; the binder's call
// site quotes the spec text.
namespace code {
// The document cannot be read at all (not XML, or no PMML element).
inline constexpr std::string_view kXml = "E-XML";
// FieldScope.html §3.2: a name that resolves nowhere.
inline constexpr std::string_view kScopeUnresolved = "E-SCOPE-UNRESOLVED";
// FieldScope.html: "For top-level Models, their MiningSchema can refer only
// to DataFields in the DataDictionary".
inline constexpr std::string_view kScopeTopLevel = "E-SCOPE-TOP-LEVEL";
// FieldScope.html naming rules ("must be unique", "cannot be re-used").
inline constexpr std::string_view kNameDuplicate = "E-NAME-DUPLICATE";
// FieldScope.html: "DerivedFields in the TransformationDictionary that have
// circular references ... are not valid PMML" (and any other cycle).
inline constexpr std::string_view kCycle = "E-CYCLE";
// An enumerated attribute with a value outside its XSD enumeration.
inline constexpr std::string_view kEnum = "E-ENUM";
// An attribute or child the XSD or the spec text requires is absent.
inline constexpr std::string_view kRequired = "E-REQUIRED";
// An attribute or child the spec says must not appear.
inline constexpr std::string_view kForbidden = "E-FORBIDDEN";
// An attribute of an XSD numeric type (NUMBER, INT-NUMBER, ...) whose text is
// not in that type's lexical space.
inline constexpr std::string_view kAttributeMalformed = "E-ATTRIBUTE-MALFORMED";
// Document text that must be a value of a type and is not (§3.4 rule 3, a
// typed Constant, a Discretize binValue, ...).
inline constexpr std::string_view kValueMalformed = "E-VALUE-MALFORMED";
// §2.7: ordering of a string against a number.
inline constexpr std::string_view kTypeOrderMixed = "E-TYPE-ORDER-MIXED";
// Functions.html / Q7: boolean mixed with another type.
inline constexpr std::string_view kTypeBooleanMixed = "E-TYPE-BOOLEAN-MIXED";
// DataDictionary.html / D47 (P6.9): an ordering of an ordinal string field
// with Values against a document string that is none of them ("the sequence
// defines the ascending order": the value has no place in it).
inline constexpr std::string_view kOrdinalValueUnknown = "E-ORDINAL-VALUE-UNKNOWN";
// DataDictionary.html / P6.22 (decided 2026-11-21, (9k)): an ordering of a
// field the model reads as categorical ("Categorical field values can only be
// tested for equality"). Q6 had made it the warning W-ORDER-CATEGORICAL.
inline constexpr std::string_view kCategoricalOrdering = "E-CATEGORICAL-ORDERING";
// An argument outside its parameter's category (§4.1): a string to a
// numeric parameter, a double to an integer parameter.
inline constexpr std::string_view kTypeParam = "E-TYPE-PARAM";
// Wrong number of arguments for a built-in function (§4.2 arity).
inline constexpr std::string_view kArity = "E-ARITY";
// Apply@function names no built-in and no DefineFunction.
inline constexpr std::string_view kFunctionUnknown = "E-FUNCTION-UNKNOWN";
// Transformations.html MapValues: "it is an error if the table entries used
// for matching are not unique" (B42).
inline constexpr std::string_view kKeyDuplicate = "E-KEY-DUPLICATE";
// §2.7 / D26: a NaN key can match nothing.
inline constexpr std::string_view kKeyNaN = "E-KEY-NAN";
// Transformations.html NormContinuous: "LinearNorm must be strictly sorted by
// ascending value of orig".
inline constexpr std::string_view kNormOrder = "E-NORM-ORDER";
// Design item P6.56, decision (23a): the load errors the user approved after
// the P6.50 and P6.53 redos. Each was a warning before (P6.50, P6.51, P6.54);
// the binder raises them in load mode too (LoadScope::is_load_error).
//
// Two segments of a MiningModel whose multipleModelMethod combines their
// predictions (every method but selectFirst, selectAll and modelChain) have
// target MiningFields naming different fields (P6.50's W-SEGMENT-TARGETS-
// DIFFER). MultipleModels.html: "For the first seven combination methods the
// models in all segments must have the same target variable"; sum and
// weightedSum, not among the seven, combine into one prediction too ("The
// first six methods are applied to the predicted values of all models for
// which the predicate evaluates to true"), and their message quotes that
// sentence. JPMML 1.7.7 scores such a document as the MiningModel's target
// with one target MiningField and refuses it with two (D107).
inline constexpr std::string_view kSegmentTargetsDiffer = "E-SEGMENT-TARGETS-DIFFER";
// An ItemRef naming no Item, or an AssociationRule antecedent or consequent
// naming no Itemset, of its AssociationModel (P6.51's W-ASSOCIATION-REF-
// UNKNOWN). AssociationRules.html: itemRef "Contains the identification of an
// item"; antecedent "The id value of the itemset which is the antecedent of
// the rule" (consequent alike). Before P6.56 a record that needed such an
// itemset failed with "unordered_map::at: key not found" and a rule whose
// antecedent held an unknown item never fired. JPMML 1.7.7 fails every record
// for an unknown antecedent or consequent and ignores an unknown ItemRef
// (D108). Two AssociationRules of one id (P6.51's W-RULE-ID-TWICE) are
// E-KEY-DUPLICATE (decision (14w)).
inline constexpr std::string_view kAssociationRefUnknown = "E-ASSOCIATION-REF-UNKNOWN";
// A classification RegressionModel with normalizationMethod logit, probit,
// cloglog, loglog or cauchit, a target that is not ordinal (by the model's
// own target MiningField's optype, else its DataField's, as the engine reads
// it: binder.h target_data_optype, P6.59, B136) and more than two
// RegressionTables (P6.54's W-NORMALIZATION-LINK-CATEGORICAL). Regression
// .html, Valid combinations: the link methods are listed for "classification
// with an ordinal target" (">1" tables) and "classification with a binary
// target" ("2"); "a categorical target with 2 or more categories" lists only
// "softmax,simplemax" and one with ">2 categories" only "none";
// "classification other any ERROR". JPMML 1.7.7 scores logit as each
// table's logistic over their sum and refuses the other four (D102).
inline constexpr std::string_view kNormalizationLinkCategorical = "E-NORMALIZATION-LINK-CATEGORICAL";
// Design item P6.66 (decision (31b), B119, B120): a NeuralNetwork Con@from or
// NeuralOutput@outputNeuron naming no NeuralInput or Neuron of its model
// (NeuralNetwork.html: "The from attributes of connections and NeuralOutputs
// refer to these identifiers"). Before P6.66 such a Con was dropped and such
// an output read 0.0, silently. The engine raises it at load
// (bind::neural_topology), the binder's report gives the same message.
inline constexpr std::string_view kNeuronRefUnknown = "E-NEURON-REF-UNKNOWN";
// Design item P6.66: a NeuralNetwork reference to a node it may not name: a
// Con@from naming a Neuron of its own layer or of a later one (a recurrent
// connection: NeuralNetwork.html, "All output activations for neurons in
// some layer L are evaluated before computation proceeds to the next layer
// L+1", "The model does not define a specific evaluation order for neurons
// within a layer"; a record has no activation of a later layer yet), or a
// NeuralOutput@outputNeuron naming a NeuralInput ("an output neuron is
// defined by a Neuron"). Engine and report alike (bind::neural_topology).
inline constexpr std::string_view kNeuronRefInvalid = "E-NEURON-REF-INVALID";
// Design item P6.69 (decision (34b), B151): a NormContinuous a NeuralOutput
// is denormalized by whose LinearNorm norm values neither ascend nor descend
// (or hold a NaN): its inverse is no function (NeuralNetwork.html: "the
// scoring procedure must apply the inverse of the normalization"). Engine and
// report alike (binder.h neural_norm_not_monotone).
inline constexpr std::string_view kNeuralNormNotMonotone = "E-NEURAL-NORM-NOT-MONOTONE";
// Design item P6.72 (decision (35d), B116): a MiningModel with functionName
// classification whose Segmentation's multipleModelMethod is median. The spec
// defines it over the segments' predicted probabilities (MultipleModels.html:
// "average, weightedAverage, median, weightedMedian, and max are applied to
// the predicted probabilities of target categories"), which cPMML does not
// implement (P8.14); before P6.72 the predicted classes were read as numbers.
// Engine and report alike (binder.h classification_median_refused).
inline constexpr std::string_view kClassificationMedian = "E-CLASSIFICATION-MEDIAN";

// Q3: a name not in the model's scope, resolved in an enclosing one.
inline constexpr std::string_view kScopeImplicit = "W-SCOPE-IMPLICIT";
// Q4 / D12: a forward reference other than the allowed one.
inline constexpr std::string_view kForwardRef = "W-FORWARD-REF";
// Q6: ordering over an ordinal string field without Values.
inline constexpr std::string_view kOrdinalNoValues = "W-ORDINAL-STRING-NO-VALUES";
// §3.4 / D22: a document value that is not an integer, written into an
// integer slot, widens the slot to double.
inline constexpr std::string_view kSlotWidened = "W-SLOT-WIDENED";
// §3.4 K1 rule 2 / D22: integer-field document text that is a double literal
// ("33.0") is read as a double and the comparison promotes.
inline constexpr std::string_view kTextWidened = "W-TEXT-WIDENED";
// §2.6 / Q2: a declared type more restrictive than its value's type; the
// cast can fail at runtime (B17, B24).
inline constexpr std::string_view kCastNarrowing = "W-CAST-NARROWING";
// §2.6: double into a float declaration rounds (never fails).
inline constexpr std::string_view kCastLossy = "W-CAST-LOSSY";
// A LocalTransformations DerivedField or OutputField named like a DataField
// outside the model's MiningSchema (FieldScope.html: "In general, field names
// in PMML should be unique"; no naming rule forbids it).
inline constexpr std::string_view kNameShadowsDataField = "W-NAME-SHADOWS-DATAFIELD";
// A LocalTransformations DerivedField or OutputField named like a MiningField
// of the same model: FieldScope.html forbids it, real exporters write it and
// JPMML scores it (decided 2026-11-18, design §9).
inline constexpr std::string_view kNameShadowsMiningField = "W-NAME-SHADOWS-MININGFIELD";
// A LocalTransformations DerivedField named like a TransformationDictionary
// DerivedField: forbidden by the same rule, kept as a warning in P2.1 because
// documents that load today must keep loading.
inline constexpr std::string_view kNameShadowsTD = "W-NAME-SHADOWS-TD";
// A sub-model MiningField that names nothing in the parent model's scope but
// a field declared elsewhere in the document, which the engine's flat name
// space reaches today (B14/B16, P7): kept as a warning in P2.1.
inline constexpr std::string_view kScopeFlat = "W-SCOPE-FLAT";
// A Value of a DerivedField or OutputField that is no value of the field's
// dataType (`<Value value="abc"/>` on an integer field): no value of the
// field, so it takes no place in an ordinal field's order (design item
// P6.12, D51). A warning, not E-VALUE-MALFORMED, because such documents load
// today (the engine reads these Values only for the order). A DataField's
// invalid Value that is no value of its type (P6.15) is no value of the
// field either: it makes no input invalid (an input of that text is
// malformed for the type); a DataField's valid one is a load error
// (E-VALUE-MALFORMED), since the valid Values "completely define" the field's
// valid values.
inline constexpr std::string_view kValueNotOfType = "W-VALUE-NOT-OF-TYPE";
// A BayesInput's DerivedField child that NaiveBayes.html does not allow
// (design item P6.16, D57): one beside TargetValueStats only ("Element
// DerivedField can only be used in conjunction with PairCounts"; not read),
// one whose expression is not a Discretize ("only the Discretize mapping for
// DerivedField may be invoked here"), or a Discretize of another field than
// the BayesInput's (both evaluated as written). A warning: such documents load
// today.
inline constexpr std::string_view kBayesDerived = "W-BAYES-DERIVED";
// A TargetValueStat whose class is no class of the BayesOutput's
// TargetValueCounts (design item P6.31, B86, D71): the class has the count 0
// (NaiveBayes.html: "a TargetValueCount whose count is zero may be omitted"),
// so the prior 0 and no posterior; the TargetValueStat is not read. A
// warning: the spec does not forbid it, and such documents load.
inline constexpr std::string_view kBayesClassUnknown = "W-BAYES-CLASS-UNKNOWN";
// OutputField without the XSD-required dataType (§3.4: "inferred with
// warning when absent, as today").
inline constexpr std::string_view kOutputNoDataType = "W-OUTPUT-NO-DATATYPE";
// A category value of a categorical string input field with trailing blanks
// (a DataField Value, a SimplePredicate value, a CategoricalPredictor value,
// ...): DataDictionary.html: "Trailing blanks in categorical input values are
// not significant, and categorical values in PMML must not have trailing
// blanks." The engine reads it without them, as it reads the input (P6.6,
// D49), so the document keeps matching (design item P6.6b, decided
// 2026-11-20 after P6.7 (d)).
inline constexpr std::string_view kCategoryTrailingBlanks = "W-CATEGORY-TRAILING-BLANKS";
// outliers="asExtremeValues" or "asMissingValues" on a string or boolean
// field: MiningSchema.html, "Outliers are valid numeric values", so the field
// has none and the treatment treats nothing (P6.26, B81, D67; JPMML 1.7.7
// fails the evaluation).
inline constexpr std::string_view kOutliersNotNumeric = "W-OUTLIERS-NOT-NUMERIC";
// A Target that does not describe the model's predicted field (design item
// P6.42, D90): one naming another field than the model's target MiningField,
// or, in a model without one, a field its MiningSchema lists (not as a
// target) or one of several fields the Targets name; or a second Target of
// the model's target after a Target without field. Targets.html: min, max, the
// rescaling and castInteger transform "the predicted value"; the Target is
// not applied. A warning, not an error: such documents load (JPMML 1.7.7
// ignores the Target too).
inline constexpr std::string_view kTargetIgnored = "W-TARGET-IGNORED";
// A Target of a selectAll MiningModel that transforms a predicted value (min,
// max, rescaleFactor, rescaleConstant, castInteger, a TargetValue
// displayValue): the MiningModel predicts each target as the collection of
// its selected segments' predictions, which is no predicted value, so they
// are not applied (design item P6.57, B135; JPMML 1.7.7 alike). Its priors
// and defaultValue apply to an empty collection (decision (23d)). A warning:
// such documents load.
inline constexpr std::string_view kTargetCollection = "W-TARGET-COLLECTION";
// An unprefixed attribute of a Target that pmml-4-4.xsd does not declare
// there (design item P6.58, decision (23b), B131): the schema declares
// field, optype, castInteger, min, max, rescaleConstant and rescaleFactor
// only. The attribute is not read (JPMML 1.7.7 alike); defaultValue,
// priorProbability and displayValue are TargetValue's, and the message says
// so. A prefixed attribute is never a PMML attribute (P6.49 choice (f)) and
// xmlns is a namespace declaration: neither is warned about. A warning: such
// documents load.
inline constexpr std::string_view kTargetAttributeUndeclared = "W-TARGET-ATTRIBUTE-UNDECLARED";
// An OutputField reading a prediction (any feature but transformedValue and
// decision) without targetField in a model with two or more target
// MiningFields (design item P6.48, decision (19b)(4)). Output.html:
// "targetField is a required attribute in case the model has multiple target
// fields". It reads the model's target, the first target MiningField
// (bind::output_field_target); JPMML 1.7.7 refuses the record ("Expected 1
// target field, got 2 target fields"). A warning: such documents load.
inline constexpr std::string_view kOutputTargetImplicit = "W-OUTPUT-TARGET-IMPLICIT";
// An OutputField whose targetField names a field the model does not predict:
// a field its Targets describe that is not its target (P6.48, D94). Output.html
// accepts it ("a field described in Targets element"); it reads the
// prediction of the model's target, as before P6.48; JPMML 1.7.7 fails the
// record ('The value for field "x" is not defined').
inline constexpr std::string_view kOutputTargetUnpredicted = "W-OUTPUT-TARGET-UNPREDICTED";
// A NeuralNetwork target MiningField after the first that the network does
// not predict (design item P6.46, D95): decoding it would fail a load check
// the document never met before P6.46, which read its NeuralOutputs as
// classes of the model's target and never applied its Target (two of its
// NormDiscrete values, or TargetValues, read as one class, P6.28 or P6.39;
// an output that is no NormDiscrete in a classification network). Its
// prediction (Result::target) and its OutputFields have no value. A warning:
// such documents load as before.
inline constexpr std::string_view kNeuralTargetUnexposed = "W-NEURAL-TARGET-UNEXPOSED";
// A NeuralNetwork target MiningField none of whose NeuralOutputs decodes it
// (design item P6.46, D95), or a network without NeuralOutputs: the network
// gives that target no prediction, so its Target's priors (classification)
// or defaultValue (regression) apply when stated, else it has no prediction
// (decided 2026-11-27 after P6.48, (20); Targets.html: priorProbability "is
// used if the prediction logic itself did not produce a result"). The
// message says which. A warning: such documents load (JPMML 1.7.7 refuses
// them).
inline constexpr std::string_view kNeuralTargetNoOutput = "W-NEURAL-TARGET-NO-OUTPUT";
// Design item P6.66 (B121, D95 (a) amended): in a classification
// NeuralNetwork with a target MiningField, a NeuralOutput whose NormDiscrete
// names a field that is no target of the model (an input, a DerivedField, an
// unknown name). NeuralNetwork.html: an output neuron's activation "is
// compared with the normalized values of the corresponding target fields";
// the output normalizes that other field, so it is no class of any target:
// it is left out of every target's classes (its neuron still takes part in
// its layer's normalization). Before P6.66 it was a class of the model's
// target, its value merging silently with a class of the same text. A
// warning: such documents load (JPMML 1.7.7 alike).
inline constexpr std::string_view kNeuralOutputUnused = "W-NEURAL-OUTPUT-UNUSED";
// A prefixed element outside an Extension whose namespace is not a PMML
// namespace, or whose prefix is not declared (design item P6.49,
// utils/xml_namespace.h). Namespaces in XML 1.0 §1: an element's name is its
// namespace name and local name; GeneralStructure.html: "PMML cannot be mixed
// with content of a different namespace" (pmml-4-4.xsd admits other elements
// inside Extension only). It is not a PMML element: it is ignored, with
// everything in it, as a prefixed element was before P6.49 by every reader
// that looks children up by name. A warning: such documents load (JPMML
// 1.7.7 ignores one of a declared namespace, refuses an undeclared prefix).
inline constexpr std::string_view kElementForeign = "W-ELEMENT-FOREIGN";
// A PMML root in no namespace or in a namespace other than
// http(s)://www.dmg.org/PMML-<d>_<d>, or an element outside an Extension that
// makes such a namespace the default one (P6.49): pmml-4-4.xsd declares every
// element in its targetNamespace. Its unprefixed elements are read as PMML
// elements, as before P6.49. A warning: such documents load (JPMML 1.7.7
// refuses them).
inline constexpr std::string_view kNamespaceNotPmml = "W-NAMESPACE-NOT-PMML";
// A RegressionTable with two NumericPredictors of one name (design item P6.51,
// B125). Regression.html: "a RegressionTable must not have multiple
// NumericPredictors with the same name". Both terms are summed, as before
// (JPMML 1.7.7 alike): no entry replaces another. A warning: such documents
// load.
inline constexpr std::string_view kNumericPredictorTwice = "W-NUMERIC-PREDICTOR-TWICE";
// A PredictorTerm whose name is the name of a field in its RegressionModel's
// scope (design item P6.53, B132): a field the model element would resolve
// the name to, or one of its OutputFields. Regression.html: "The name
// attribute allows this term to be referenced by elements of Statistics and
// should be unique from any other field names with the scope of this
// RegressionModel". The name is the term's, no reference: the field is not
// read for it (JPMML 1.7.7 alike). A warning: the spec says "should", and
// such documents load.
inline constexpr std::string_view kPredictorTermNamesField = "W-PREDICTOR-TERM-NAMES-FIELD";
// Two Items of an AssociationModel with the same value, field and category
// (P6.51, B125). AssociationRules.html: "an AssocationModel must not have
// different instances of Item where the values of the value, field, and
// category attribute are all the same". Both Items are kept (each id is its
// own item, both present in the same records), as before; JPMML 1.7.7 alike.
// A warning: such documents load.
inline constexpr std::string_view kItemValueTwice = "W-ITEM-VALUE-TWICE";

// The binder does not type this element yet.
inline constexpr std::string_view kUnsupportedElement = "U-ELEMENT";
// A date/time dataType: mapped to double until P10 (Q8).
inline constexpr std::string_view kUnsupportedTemporal = "U-TEMPORAL";
// A built-in whose parameters need the temporal types (P10).
inline constexpr std::string_view kUnsupportedFunction = "U-FUNCTION";
// An Apply of a DefineFunction (§3.4: out of scope, refused at load today).
inline constexpr std::string_view kUnsupportedUserFunction = "U-USER-FUNCTION";
// OutputField@segmentId (B34, P8.15).
inline constexpr std::string_view kUnsupportedSegmentId = "U-SEGMENT-ID";
}  // namespace code

struct Diagnostic {
  Severity severity;
  std::string_view code;  // one of code::
  std::string message;    // names the element; does not repeat the model
  std::string model;      // the enclosing model, as a path ("" at document level)
  std::uint32_t line;     // 1-based; 0 when unknown
};

class Diagnostics {
 public:
  void add(Severity severity, std::string_view code, std::string message, std::string model, std::uint32_t line) {
    entries_.push_back(Diagnostic{severity, code, std::move(message), std::move(model), line});
  }

  const std::vector<Diagnostic>& all() const { return entries_; }

  std::size_t count(Severity severity) const {
    std::size_t n = 0;
    for (const auto& d : entries_) n += d.severity == severity;
    return n;
  }

  void clear() { entries_.clear(); }

 private:
  std::vector<Diagnostic> entries_;
};

}  // namespace cpmml::bind

#endif  // CPMML_BIND_DIAGNOSTICS_H
