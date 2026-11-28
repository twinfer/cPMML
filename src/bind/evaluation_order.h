/*******************************************************************************
 * Design items P6.22, decision (10m), and P6.38, decision (13v): which
 * DerivedFields a model element evaluates, the one rule the engine's DAG
 * (core/dagbuilder.h), the binder (Binder::flush_td_categorical_orderings)
 * and the engine's ordering checks (load_scope.h check_td_orderings_in,
 * check_categorical_ordering) share.
 *
 * FieldScope.html: "A DerivedField from the TransformationDictionary is
 * instantiated in a model element when it is referenced in the model
 * element, either directly or transitively through other DerivedFields";
 * "DerivedFields from the TransformationDictionary which are not referenced
 * (directly or transitively) in a model are not instantiated in that model
 * element". Decision (13v) reads a LocalTransformations DerivedField the same
 * way: instantiated only where it is referenced.
 *
 * A model element evaluates a DerivedField of its dictionary (the
 * TransformationDictionary, the LocalTransformations of the MiningModels it
 * is a segment of and its own, a later one shadowing an earlier one of the
 * same name) when
 *  (1) it references it (referenced_names), directly or through other
 *      DerivedFields it evaluates, and
 *  (2) every input of the DerivedField's expression is either a DerivedField
 *      of that dictionary which the model element evaluates or a field its
 *      MiningSchema lists; otherwise it drops it (B14, open, P7b.3:
 *      FieldScope.html, TransformationDictionary DerivedFields "instantiated
 *      inside a model element ... can only reference: MiningFields from the
 *      MiningSchema of that model element").
 * The evaluated ones are returned in dependency order (every DerivedField
 * after the DerivedFields it reads).
 *
 * Before P6.22 the DAG builder recursed into a DerivedField input, and when
 * that input was dropped during the recursion it went on with the next
 * input and kept the field that read it, evaluated over the dropped input's
 * empty slot; dropped only when the input had been visited before. So whether
 * a field was kept depended on the iteration order of the dictionary (an
 * unordered_map's, B95): `d = FieldRef(f, mapMissingTo 7)` over a dropped
 * `f` was 7 or missing as the names hashed. Now a field over a dropped input
 * is dropped, whatever the order.
 *
 * Before P6.38 rule (1) was missing: every DerivedField whose inputs the
 * MiningSchema lists was evaluated for every record, referenced or not, so
 * one that failed (a double over the string "abc") failed the record and one
 * whose ordering the model reads as categorical failed the load (B107).
 *
 * What a model element references (referenced_names) is read from the
 * document: every attribute of type FIELD-NAME in pmml-4-4.xsd that names a
 * field rather than declaring one (kElementRules), and the value of an
 * AssociationModel Item without a field (cPMML's binary encoding), anywhere
 * in the model element but
 *  - its LocalTransformations, whose DerivedFields count only when they are
 *    instantiated themselves (rule (1), "transitively through other
 *    DerivedFields");
 *  - Extension, ModelStats, ModelExplanation and ModelVerification, which
 *    describe the model and are not evaluated by scoring;
 *  - a Segment's model element, which is a model element of its own
 *    (FieldScope.html: "The MiningSchema is the 'GateKeeper'. Within a model
 *    element, all data must flow in through its MiningSchema") and which
 *    needs from its MiningModel (segment_needs) the fields its MiningSchema
 *    lists ("For sub-models, their MiningSchema can refer to any fields
 *    defined within the parent model's scope"), as Q3's implicit
 *    pass-through the fields it references but cannot instantiate itself,
 *    and the DerivedFields it references that the MiningModel computes as
 *    the segment would (segment_needs: every input listed by both, in one
 *    view);
 *  - a name the model element's own MiningSchema lists, which it reads
 *    through that MiningField, the enclosing model element's instance.
 * So a TD DerivedField that only segments reference is the MiningModel's,
 * evaluated once per record for all of them, where they would compute the
 * same value, and the segment's own where it reads an input in another view
 * (P6.22's seg_cont: a continuous segment MiningField of a field the
 * MiningModel reads as categorical).
 *******************************************************************************/

#ifndef CPMML_BIND_EVALUATION_ORDER_H
#define CPMML_BIND_EVALUATION_ORDER_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <pugixml.hpp>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cpmml::bind {

// Rule (2) alone: the DerivedFields of the dictionary whose inputs are there,
// in dependency order. `names`: the dictionary's DerivedField names, in the
// order to visit them; `inputs_of(name)`: a range of the input names of that
// DerivedField's expression; `is_derived(name)`: whether the dictionary has a
// DerivedField of that name; `listed(name)`: whether the model element's
// MiningSchema lists the field; `on_cycle(name)`: called when a DerivedField
// reaches itself through its inputs (the engine throws; a caller that returns
// takes the field as dropped).
//
// Every DerivedField is visited, referenced or not, so that a cycle anywhere
// in the dictionary is found ("DerivedFields in the TransformationDictionary
// that have circular references ... are not valid PMML, even if those
// DerivedFields are never instantiated in a model element").
template <class Names, class InputsOf, class IsDerived, class Listed, class OnCycle>
std::vector<std::string> instantiable_order(const Names& names, InputsOf&& inputs_of, IsDerived&& is_derived,
                                            Listed&& listed, OnCycle&& on_cycle) {
  std::unordered_set<std::string> visited;  // decided: in `order` (evaluated) or in `removed`
  std::unordered_set<std::string> removed;
  std::unordered_set<std::string> in_progress;
  std::vector<std::string> order;
  // Whether the DerivedField `name` is evaluated, its inputs being there.
  const auto visit = [&](const auto& self, const std::string& name) -> bool {
    if (visited.count(name)) return !removed.count(name);
    if (!in_progress.insert(name).second) {
      on_cycle(name);
      return false;
    }
    bool evaluated = true;
    for (const auto& input : inputs_of(name)) {
      const std::string& in = input;
      if (is_derived(in) ? !self(self, in) : !listed(in)) {
        evaluated = false;
        break;
      }
    }
    in_progress.erase(name);
    visited.insert(name);
    if (evaluated)
      order.push_back(name);
    else
      removed.insert(name);
    return evaluated;
  };
  for (const auto& name : names) visit(visit, name);
  return order;
}

// Rule (1) over the result of instantiable_order: the DerivedFields of
// `order` that a root (`is_root(name)`: the model element references it,
// referenced_names) reaches through inputs, in `order`'s order; whether they
// are all of `order` in `all` (a caller that knows it needs no wider roots).
// Every DerivedField input of a field of `order` is in `order`, so the
// closure stays within it.
template <class InputsOf, class IsDerived, class IsRoot>
std::vector<std::string> reached_from(const std::vector<std::string>& order, InputsOf&& inputs_of,
                                      IsDerived&& is_derived, IsRoot&& is_root, bool* all = nullptr) {
  // Every one a root (a tree that reads each DerivedField it could
  // instantiate): no closure to compute.
  std::size_t roots = 0;
  for (const std::string& name : order)
    if (is_root(name)) ++roots;
  if (roots == order.size()) {
    if (all) *all = true;
    return order;
  }
  // By position in `order`; a name is found by a linear search in a small
  // dictionary, by a map in a large one.
  std::unordered_map<std::string_view, std::size_t> index;
  if (order.size() > 32)
    for (std::size_t i = 0; i < order.size(); ++i) index.emplace(order[i], i);
  const auto position = [&](const std::string& name) -> std::size_t {
    if (order.size() > 32) {
      const auto it = index.find(name);
      return it == index.end() ? order.size() : it->second;
    }
    for (std::size_t i = 0; i < order.size(); ++i)
      if (order[i] == name) return i;
    return order.size();
  };
  std::vector<char> reached(order.size(), 0);
  std::vector<std::size_t> pending;
  for (std::size_t i = 0; i < order.size(); ++i)
    if (is_root(order[i])) {
      reached[i] = 1;
      pending.push_back(i);
    }
  while (!pending.empty()) {
    const std::size_t at = pending.back();
    pending.pop_back();
    for (const auto& input : inputs_of(order[at])) {
      const std::string& in = input;
      if (!is_derived(in)) continue;
      const std::size_t i = position(in);
      if (i < order.size() && !reached[i]) {
        reached[i] = 1;
        pending.push_back(i);
      }
    }
  }
  std::vector<std::string> kept;
  for (std::size_t i = 0; i < order.size(); ++i)
    if (reached[i]) kept.push_back(order[i]);
  if (all) *all = kept.size() == order.size();
  return kept;
}

// Rules (1) and (2): `is_root(name)`, whether the model element references
// the DerivedField (referenced_names); the other arguments as
// instantiable_order's.
template <class Names, class InputsOf, class IsDerived, class Listed, class OnCycle, class IsRoot>
std::vector<std::string> evaluation_order(const Names& names, InputsOf&& inputs_of, IsDerived&& is_derived,
                                          Listed&& listed, OnCycle&& on_cycle, IsRoot&& is_root) {
  return reached_from(instantiable_order(names, inputs_of, is_derived, listed, on_cycle), inputs_of, is_derived,
                      is_root);
}

// ---------------------------------------------------------------- the document's side
//
// Load-time code, run for every model element of a document with
// DerivedFields: no std::string is built per element or attribute (the
// names are views of the document's own text, which outlives the load, held
// in place by NameSet), the element table is indexed by first letter, a walk
// stops once it has found every name of its dictionary, a segment's body is
// walked once per load (ReferenceMemo), and a segment's own dictionary and
// evaluation order are built only when one of its LocalTransformations
// DerivedFields is on the way of a name it references (§6.4 load gate: a
// tree ensemble walks every node of every segment here; core/dagbuilder.h
// orders the cheapest answers first).

// A set of names (views of the document's text). A model element references
// a few of its dictionary's names, so they are kept in place, without an
// allocation, up to kInline, and in a vector indexed by a hash set beyond
// (§6.4 load gate: a forest builds one per tree).
class NameSet {
 public:
  NameSet() = default;
  NameSet(std::initializer_list<std::string_view> names) {
    for (const std::string_view name : names) insert(name);
  }

  // As std::unordered_set's: whether `name` was not there yet.
  std::pair<std::nullptr_t, bool> insert(const std::string_view name) {
    if (!many_.empty() || size_ == kInline) {
      if (many_.empty()) {
        many_.assign(few_.begin(), few_.begin() + size_);
        index_.insert(many_.begin(), many_.end());
      }
      if (!index_.insert(name).second) return {nullptr, false};
      many_.push_back(name);
      size_ = many_.size();
      return {nullptr, true};
    }
    for (std::size_t i = 0; i < size_; ++i)
      if (few_[i] == name) return {nullptr, false};
    few_[size_++] = name;
    return {nullptr, true};
  }
  std::size_t count(const std::string_view name) const {
    if (!many_.empty()) return index_.count(name);
    for (std::size_t i = 0; i < size_; ++i)
      if (few_[i] == name) return 1;
    return 0;
  }
  void erase(const std::string_view name) {
    std::string_view* first = data();
    std::string_view* last = first + size_;
    std::string_view* at = std::find(first, last, name);
    if (at == last) return;
    std::move(at + 1, last, at);
    if (!many_.empty()) {
      index_.erase(name);
      many_.pop_back();
    }
    --size_;
  }
  std::size_t size() const { return size_; }
  bool empty() const { return size_ == 0; }
  const std::string_view* begin() const { return many_.empty() ? few_.data() : many_.data(); }
  const std::string_view* end() const { return begin() + size_; }

 private:
  static constexpr std::size_t kInline = 8;
  std::string_view* data() { return many_.empty() ? few_.data() : many_.data(); }
  std::array<std::string_view, kInline> few_{};
  std::vector<std::string_view> many_;
  std::unordered_set<std::string_view> index_;
  std::size_t size_ = 0;
};

// Which names are DerivedFields of a dictionary: a function and its context,
// so that a segment's filter can wrap its MiningModel's at any depth.
// `size`: how many names it accepts, 0 when unknown; a walk that has found
// that many stops (referenced_names), as the rest of the model element can
// add none.
struct NameFilter {
  const void* context;
  bool (*accepts)(const void* context, std::string_view name);
  std::size_t size = 0;
  bool operator()(std::string_view name) const { return accepts(context, name); }
  template <class F>
  static NameFilter of(const F& f, const std::size_t size = 0) {
    return {&f, [](const void* c, std::string_view name) { return (*static_cast<const F*>(c))(name); }, size};
  }
};

namespace evaluation_detail {

inline bool is(pugi::xml_node n, const char* name) { return std::strcmp(n.name(), name) == 0; }

inline bool is_model_element(std::string_view s) {
  // Every MODEL-ELEMENT name ends with "Model" but NeuralNetwork and
  // Scorecard (pmml-4-4.xsd MODEL-ELEMENT), as binder.h is_model_element.
  if (!s.ends_with("Model") && s != "NeuralNetwork" && s != "Scorecard") return false;
  static constexpr std::string_view kModels[] = {"AnomalyDetectionModel",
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
  for (const std::string_view m : kModels)
    if (m == s) return true;
  return false;
}

// What the walk of referenced_names does with an element.
enum class Visit : unsigned char { Reference, Skip, Model, Item, Segment };

struct ElementRule {
  const char* element;
  Visit visit;
  const char* attributes[9];  // the FIELD-NAME attributes that refer to a field; nullptr ends
};

// The attributes of type FIELD-NAME in pmml-4-4.xsd that refer to a field,
// by element: every one but those that declare a field (DataField@name,
// DerivedField@name, OutputField@name, ParameterField@name, ResultField@name);
// the elements the walk does not enter (Skip); the model elements
// (pmml-4-4.xsd MODEL-ELEMENT, a Segment's model or an AnomalyDetectionModel's
// inner one), whose attributes are those of the model element itself.
// PredictorTerm@name, though typed FIELD-NAME, names the term, no field
// (Regression.html: "The name attribute allows this term to be referenced by
// elements of Statistics and should be unique from any other field names with
// the scope of this RegressionModel"; design item P6.53, B132): its row lists
// no attribute, and the walk enters the term for its FieldRefs. A
// constant table, sorted by element name for element_rule's letter index:
// nothing is built at the first load of a process.
inline constexpr ElementRule kElementRules[] = {
    {"Aggregate", Visit::Reference, {"field", "groupField"}},
    {"AnomalyDetectionModel", Visit::Model, {}},
    {"Anova", Visit::Reference, {"target"}},
    {"AssociationModel", Visit::Model, {}},
    {"BaselineModel", Visit::Model, {}},
    {"BayesInput", Visit::Reference, {"fieldName"}},
    {"BayesOutput", Visit::Reference, {"fieldName"}},
    {"BayesianNetworkModel", Visit::Model, {}},
    {"BlockIndicator", Visit::Reference, {"field"}},
    {"CategoricalPredictor", Visit::Reference, {"name"}},
    {"ClusteringField", Visit::Reference, {"field"}},
    {"ClusteringModel", Visit::Model, {}},
    {"ContinuousNode", Visit::Reference, {"name"}},
    {"DiscreteNode", Visit::Reference, {"name"}},
    {"Discretize", Visit::Reference, {"field"}},
    {"DynamicRegressor", Visit::Reference, {"field", "targetField"}},
    {"Extension", Visit::Skip, {}},
    {"FieldColumnPair", Visit::Reference, {"field"}},
    {"FieldRef", Visit::Reference, {"field"}},
    {"FieldValue", Visit::Reference, {"field"}},
    {"FieldValueCount", Visit::Reference, {"field"}},
    {"GaussianProcessModel", Visit::Model, {}},
    {"GeneralRegressionModel",
     Visit::Model,
     {"targetVariableName", "trialsVariable", "offsetVariable", "endTimeVariable", "startTimeVariable",
      "subjectIDVariable", "statusVariable", "baselineStrataVariable"}},
    {"InstanceField", Visit::Reference, {"field"}},
    // An AssociationModel Item: its field, or in the binary encoding (no
    // field) the field its value names (associationmodel.h
    // build_active_items), a reader of that field too.
    {"Item", Visit::Item, {"field"}},
    {"KNNInput", Visit::Reference, {"field"}},
    {"Lag", Visit::Reference, {"field"}},
    {"LocalTransformations", Visit::Skip, {}},
    {"MiningField", Visit::Reference, {"name"}},
    {"MiningModel", Visit::Model, {}},
    // A model element's own MiningSchema: every name it lists is read
    // through its MiningField, never instantiated in the element
    // (referenced_names drops them at the end), so the walk does not read it;
    // a segment's is read by segment_needs.
    {"MiningSchema", Visit::Skip, {}},
    {"ModelExplanation", Visit::Skip, {}},
    {"ModelStats", Visit::Skip, {}},
    {"ModelVerification", Visit::Skip, {}},
    {"NaiveBayesModel", Visit::Model, {}},
    {"NearestNeighborModel", Visit::Model, {"instanceIdVariable"}},
    {"NeuralNetwork", Visit::Model, {}},
    {"NormContinuous", Visit::Reference, {"field"}},
    {"NormDiscrete", Visit::Reference, {"field"}},
    {"NumericPredictor", Visit::Reference, {"name"}},
    {"OutputField", Visit::Reference, {"targetField"}},
    {"PPCell", Visit::Reference, {"predictorName"}},
    {"ParentValue", Visit::Reference, {"parent"}},
    {"PartitionFieldStats", Visit::Reference, {"field"}},
    {"PredictiveModelQuality", Visit::Reference, {"targetField"}},
    {"Predictor", Visit::Reference, {"name"}},
    // No attribute (P6.53, B132): PredictorTerm@name names the term. The row
    // is kept, with the table's size, for the library's layout (§6.4: the
    // table one row shorter moved the GOT that follows it by 88 bytes).
    {"PredictorTerm", Visit::Reference, {}},
    {"RegressionModel", Visit::Model, {"targetFieldName"}},
    {"RuleSetModel", Visit::Model, {}},
    {"Scorecard", Visit::Model, {}},
    {"Segment", Visit::Segment, {}},
    {"SequenceModel", Visit::Model, {}},
    {"SetPredicate", Visit::Reference, {"field"}},
    {"SimplePredicate", Visit::Reference, {"field"}},
    {"SimpleSetPredicate", Visit::Reference, {"field"}},
    {"SupportVectorMachineModel", Visit::Model, {}},
    {"Target", Visit::Reference, {"field"}},
    {"TestDistributions", Visit::Reference, {"field", "weightField"}},
    {"TextIndex", Visit::Reference, {"textField"}},
    {"TextModel", Visit::Model, {}},
    {"TimeSeries", Visit::Reference, {"field"}},
    {"TimeSeriesModel", Visit::Model, {}},
    {"TreeModel", Visit::Model, {}},
    {"UnivariateStats", Visit::Reference, {"field"}},
    {"VariableWeight", Visit::Reference, {"field"}},
    {"VerificationField", Visit::Reference, {"field"}},
};

constexpr bool rules_sorted() {
  for (std::size_t i = 1; i < std::size(kElementRules); ++i)
    if (std::string_view(kElementRules[i - 1].element) >= std::string_view(kElementRules[i].element)) return false;
  return true;
}
static_assert(rules_sorted(), "kElementRules must be sorted by element name");

// The rows of kElementRules by the first letter of the element name, as
// [begin, end) positions (the table being sorted, each letter's rows are
// consecutive): element_rule compares a name with the few rows of its letter,
// by its second and third letters before the rest, and never measures it.
// The walk asks for every element of a model element (a tree ensemble's
// every Node and predicate), most of which have no row.
struct LetterIndex {
  unsigned char begin[26] = {};
  unsigned char end[26] = {};
};

constexpr LetterIndex letter_index() {
  LetterIndex index;
  for (std::size_t i = 0; i < std::size(kElementRules); ++i) {
    const int letter = kElementRules[i].element[0] - 'A';
    if (index.end[letter] == 0) index.begin[letter] = static_cast<unsigned char>(i);
    index.end[letter] = static_cast<unsigned char>(i + 1);
  }
  return index;
}

constexpr bool rows_have_capitals() {
  for (const ElementRule& rule : kElementRules)
    if (rule.element[0] < 'A' || rule.element[0] > 'Z' || rule.element[1] == '\0' || rule.element[2] == '\0')
      return false;
  return std::size(kElementRules) < 256;
}
static_assert(rows_have_capitals(), "kElementRules rows must start with a capital and fit letter_index");

inline constexpr LetterIndex kLetterIndex = letter_index();

inline const ElementRule* element_rule(const char* element) {
  const unsigned letter = static_cast<unsigned char>(element[0]) - 'A';
  if (letter >= 26 || element[1] == '\0') return nullptr;
  for (std::size_t i = kLetterIndex.begin[letter]; i < kLetterIndex.end[letter]; ++i) {
    const char* row = kElementRules[i].element;
    if (row[1] == element[1] && row[2] == element[2] && std::strcmp(row + 2, element + 2) == 0)
      return &kElementRules[i];
  }
  return nullptr;
}

}  // namespace evaluation_detail

// The names the expression of the DerivedField `derived` reads, as the
// engine's Expression::inputs has them: the field of a FieldRef,
// NormContinuous, NormDiscrete, Discretize and FieldColumnPair, a
// TextIndex's textField, under any Apply (src/expression/*.h).
template <class F>
inline void for_each_expression_input(pugi::xml_node node, F&& f) {
  for (pugi::xml_node c = node.first_child(); c; c = c.next_sibling()) {
    if (c.type() != pugi::node_element) continue;
    const std::string_view n = c.name();
    if (n == "Extension" || n == "Value" || n == "InlineTable" || n == "TableLocator" || n == "DiscretizeBin" ||
        n == "TextIndexNormalization")
      continue;
    if (n == "FieldRef" || n == "NormContinuous" || n == "NormDiscrete" || n == "Discretize" || n == "FieldColumnPair")
      f(std::string_view(c.attribute("field").value()));
    else if (n == "TextIndex")
      f(std::string_view(c.attribute("textField").value()));
    for_each_expression_input(c, f);
  }
}

inline void expression_inputs(pugi::xml_node node, std::vector<std::string>& inputs) {
  for_each_expression_input(node, [&](std::string_view name) { inputs.emplace_back(name); });
}

// The dictionary the engine gives a model element (InternalModel's
// transformation_dictionary): the TransformationDictionary's DerivedFields,
// then the LocalTransformations of each MiningModel the element is a segment
// of, outermost first, then its own, a later one replacing an earlier one of
// the same name (TransformationDictionary::put). An AnomalyDetectionModel
// hands its inner model the TransformationDictionary only
// (anomalydetectionevaluator.h).
struct ModelDictionary {
  std::vector<std::string_view> names;                          // visiting order, possibly repeated
  std::unordered_map<std::string_view, pugi::xml_node> fields;  // name -> its DerivedField
  pugi::xml_node field(std::string_view name) const {
    const auto it = fields.find(name);
    return it == fields.end() ? pugi::xml_node() : it->second;
  }
  bool has(std::string_view name) const { return fields.count(name) > 0; }
  void add(pugi::xml_node container) {
    for (pugi::xml_node df = container.child("DerivedField"); df; df = df.next_sibling("DerivedField")) {
      const std::string_view name = df.attribute("name").value();
      fields[name] = df;
      names.push_back(name);
    }
  }
};

// The model element `model` is a segment of, or an empty node.
inline pugi::xml_node enclosing_mining_model(pugi::xml_node model) {
  using evaluation_detail::is;
  const pugi::xml_node segment = model.parent();
  if (!segment || !is(segment, "Segment")) return {};
  const pugi::xml_node segmentation = segment.parent();
  if (!segmentation || !is(segmentation, "Segmentation")) return {};
  const pugi::xml_node mining = segmentation.parent();
  return mining && is(mining, "MiningModel") ? mining : pugi::xml_node();
}

inline ModelDictionary model_dictionary(pugi::xml_node model) {
  using evaluation_detail::is;
  ModelDictionary dict;
  pugi::xml_node pmml = model;
  while (pmml && !is(pmml, "PMML")) pmml = pmml.parent();
  if (pmml) dict.add(pmml.child("TransformationDictionary"));
  std::vector<pugi::xml_node> chain;
  for (pugi::xml_node m = model; m; m = enclosing_mining_model(m)) chain.push_back(m);
  for (auto it = chain.rbegin(); it != chain.rend(); ++it) dict.add(it->child("LocalTransformations"));
  return dict;
}

inline std::vector<std::string> instantiated_derived_fields(pugi::xml_node model, const ModelDictionary& dict,
                                                            const NameSet& referenced);

// `segment_bodies` false: of a segment, only the fields its MiningSchema
// lists, a subset of its needs (a caller that finds them enough walks no
// segment's body: core/dagbuilder.h); `has_segments`: whether the model
// element has a segment; `segment_limit`: the walk stops before the segment
// after that many, setting `*truncated` (a subset of the answer, which a
// caller that finds it enough takes).
inline NameSet referenced_names(pugi::xml_node model, const NameFilter& has, bool segment_bodies = true,
                                bool* has_segments = nullptr, std::size_t segment_limit = SIZE_MAX,
                                bool* truncated = nullptr);

// A load's memo of what each segment model element references
// (referenced_names(segment, its dictionary's names)), filled while its
// MiningModel reads its segments' needs (segment_needs) and read by the
// segment's own DAG (core/dagbuilder.h), so that a segment's body is walked
// once per load, not once for its MiningModel and again for itself (§6.4 load
// gate: a forest of trees that read a TD DerivedField, or that list an input
// of an unreferenced one). An entry is the answer for the dictionary the
// engine and model_dictionary give that model element, the only filter either
// caller passes for it. Current on the loading thread while a LoadScope is
// Active (bind/load_scope.h); the names are views of the document's text,
// which outlives it.
class ReferenceMemo {
 public:
  const NameSet* find(pugi::xml_node model) const {
    const auto it = sets_.find(model.internal_object());
    return it == sets_.end() ? nullptr : &it->second;
  }
  void put(pugi::xml_node model, const NameSet& set) { sets_.emplace(model.internal_object(), set); }
  void clear() { sets_.clear(); }

  static ReferenceMemo*& current() {
    thread_local ReferenceMemo* memo = nullptr;
    return memo;
  }

  class Active {
   public:
    explicit Active(ReferenceMemo& memo) : memo_(memo), previous_(current()) { current() = &memo; }
    ~Active() {
      memo_.clear();
      current() = previous_;
    }
    Active(const Active&) = delete;
    Active& operator=(const Active&) = delete;

   private:
    ReferenceMemo& memo_;
    ReferenceMemo* previous_;
  };

 private:
  std::unordered_map<const void*, NameSet> sets_;
};

// The MiningModel whose segments segment_needs reads, with what it asks of it
// built once for all its segments.
class OuterModel {
 public:
  explicit OuterModel(pugi::xml_node model) : model_(model) {}
  pugi::xml_node node() const { return model_; }
  const ModelDictionary& dictionary() {
    if (!dictionary_) dictionary_ = model_dictionary(model_);
    return *dictionary_;
  }
  // Its MiningField of `name`, or an empty node.
  pugi::xml_node mining_field(std::string_view name) {
    if (!fields_) {
      fields_.emplace();
      for (pugi::xml_node mf = model_.child("MiningSchema").child("MiningField"); mf;
           mf = mf.next_sibling("MiningField"))
        fields_->emplace(std::string_view(mf.attribute("name").value()), mf);
    }
    const auto it = fields_->find(name);
    return it == fields_->end() ? pugi::xml_node() : it->second;
  }

 private:
  pugi::xml_node model_;
  std::optional<ModelDictionary> dictionary_;
  std::optional<std::unordered_map<std::string_view, pugi::xml_node>> fields_;
};

// The LocalTransformations DerivedField that `from` is in, or an empty node.
inline pugi::xml_node local_derived_field(pugi::xml_node from) {
  using evaluation_detail::is;
  for (pugi::xml_node n = from; n && n.type() == pugi::node_element; n = n.parent())
    if (is(n, "DerivedField") && n.parent() && is(n.parent(), "LocalTransformations")) return n;
  return {};
}

// Whether the segment MiningField element `mf` of a DataField can change the
// value of the enclosing scope it is applied to (design item P6.41, B83): a
// missingValueReplacement, an invalidValueTreatment other than returnInvalid
// or an outlier treatment other than asIs; invalidValueTreatment="asIs" alone
// keeps every value but a missing marker by value, so only over a DataField
// that declares one. The document-side mirror of
// MiningField::treats_enclosing_value (core/miningfield.h), for
// segment_needs: such a MiningField gives the segment its own value of the
// field; any other passes the value on.
inline bool mining_field_treats(pugi::xml_node mf) {
  if (mf.attribute("missingValueReplacement")) return true;
  if (const pugi::xml_attribute a = mf.attribute("outliers"); a && std::strcmp(a.value(), "asIs") != 0) return true;
  const pugi::xml_attribute a = mf.attribute("invalidValueTreatment");
  if (!a || std::strcmp(a.value(), "returnInvalid") == 0) return false;
  if (std::strcmp(a.value(), "asIs") != 0) return true;
  const char* const name = mf.attribute("name").value();
  for (pugi::xml_node df = mf.root().first_element_by_path("PMML/DataDictionary").child("DataField"); df;
       df = df.next_sibling("DataField"))
    if (std::strcmp(df.attribute("name").value(), name) == 0) {
      for (pugi::xml_node v = df.child("Value"); v; v = v.next_sibling("Value"))
        if (std::strcmp(v.attribute("property").value(), "missing") == 0) return true;
      return false;
    }
  return false;
}

// What the segment model element `segment` needs from its MiningModel
// (`outer`), among the names of the MiningModel's dictionary (`outer_has`):
//  - the fields its MiningSchema lists;
//  - the names it references but cannot instantiate itself (it reads the
//    MiningModel's value of them, Q3);
//  - the DerivedFields of the MiningModel's dictionary it references and
//    could instantiate itself, when it would compute the same value as the
//    MiningModel: no LocalTransformations DerivedField of the segment is on
//    the way, and every field the DerivedField reads (through other
//    DerivedFields) is one the MiningModel's MiningSchema lists too, which
//    the segment's MiningField leaves in the MiningModel's view (no optype,
//    or the MiningModel's MiningField's own). The segment then reads it
//    through the MiningModel's instance (InternalModel::scope_under), which
//    is evaluated once per record and spares the segment a private copy of
//    the sample: before P6.38 the MiningModel evaluated it in every such
//    case. Where the views differ (P6.22's seg_cont: a continuous segment
//    MiningField of a field the MiningModel reads as categorical) the
//    segment instantiates it in its own view, and the MiningModel does not.
inline void segment_needs(pugi::xml_node segment, const NameFilter& outer_has, NameSet& out, OuterModel& outer) {
  const pugi::xml_node schema = segment.child("MiningSchema");
  for (pugi::xml_node mf = schema.child("MiningField"); mf; mf = mf.next_sibling("MiningField"))
    if (const std::string_view name = mf.attribute("name").value(); outer_has(name)) out.insert(name);
  // The segment's dictionary is its MiningModel's and its own
  // LocalTransformations.
  const pugi::xml_node own_lt = segment.child("LocalTransformations");
  const auto own_local = [&](std::string_view name) {
    for (pugi::xml_node df = own_lt.child("DerivedField"); df; df = df.next_sibling("DerivedField"))
      if (name == df.attribute("name").value()) return true;
    return false;
  };
  const auto own_has = [&](std::string_view name) { return outer_has(name) || own_local(name); };
  ReferenceMemo* memo = ReferenceMemo::current();
  NameSet computed;
  const NameSet* found = memo ? memo->find(segment) : nullptr;
  if (!found) {
    std::size_t size = 0;  // the names of its dictionary, when its MiningModel's are known
    if (outer_has.size) {
      NameSet own;
      for (pugi::xml_node df = own_lt.child("DerivedField"); df; df = df.next_sibling("DerivedField"))
        if (const std::string_view name = df.attribute("name").value(); !outer_has(name)) own.insert(name);
      size = outer_has.size + own.size();
    }
    computed = referenced_names(segment, NameFilter::of(own_has, size));
    if (memo) memo->put(segment, computed);
    found = &computed;
  }
  const NameSet& referenced = *found;
  // What it references of the MiningModel's dictionary, by whose instance
  // it reads.
  enum class Reads { Outer, Own, Unknown };
  const auto reads = [&](std::string_view name) {
    bool unlisted = false;  // an input the segment's MiningSchema does not list: it cannot instantiate it
    bool differs = false;   // an input the MiningModel does not list, or reads in another view
    NameSet seen{name};
    // Each name with whether every DerivedField from `name` to it is a
    // TransformationDictionary one (P6.41): a LocalTransformations
    // DerivedField of the MiningModel is the MiningModel's field, read in its
    // scope, so a treatment of the segment does not reach through it.
    std::vector<std::pair<std::string_view, bool>> pending{{name, true}};
    while (!pending.empty()) {
      const auto [at, through_td] = pending.back();
      pending.pop_back();
      if (own_local(at)) return Reads::Unknown;  // the segment's own field: decided by its own order below
      const pugi::xml_node field = outer.dictionary().field(at);
      const bool td = through_td && !local_derived_field(field);
      for_each_expression_input(field, [&](std::string_view in) {
        if (own_has(in)) {
          if (seen.insert(in).second) pending.emplace_back(in, td);
          return;
        }
        pugi::xml_node mine;
        for (pugi::xml_node mf = schema.child("MiningField"); mf && !mine; mf = mf.next_sibling("MiningField"))
          if (in == mf.attribute("name").value()) mine = mf;
        if (!mine) {
          unlisted = true;
          return;
        }
        const pugi::xml_node theirs = outer.mining_field(in);
        if (!theirs) {
          differs = true;
          return;
        }
        if (const pugi::xml_attribute optype = mine.attribute("optype");
            optype && std::strcmp(optype.value(), theirs.attribute("optype").value()) != 0)
          differs = true;
        // P6.41 (B83): a segment MiningField with a treatment of its own
        // gives the segment its own value of the field, so a
        // TransformationDictionary DerivedField over it is the segment's
        // instance (FieldScope.html: "DerivedFields from the
        // TransformationDictionary can only reference: MiningFields from the
        // MiningSchema of that model element").
        if (td && mining_field_treats(mine)) differs = true;
      });
    }
    if (unlisted) return Reads::Outer;  // Q3: the MiningModel's value, as before P6.38
    return differs ? Reads::Own : Reads::Outer;
  };
  std::vector<std::string_view> undecided;
  for (const std::string_view name : referenced) {
    if (!outer_has(name)) continue;
    switch (reads(name)) {
      case Reads::Outer:
        out.insert(name);
        break;
      case Reads::Own:
        break;
      case Reads::Unknown:
        undecided.push_back(name);
        break;
    }
  }
  if (undecided.empty()) return;
  // A name a LocalTransformations DerivedField of the segment is on the way
  // of: the MiningModel's when the segment does not instantiate it.
  const ModelDictionary own = model_dictionary(segment);
  std::unordered_set<std::string> evaluated;
  for (std::string& name : instantiated_derived_fields(segment, own, referenced)) evaluated.insert(std::move(name));
  for (const std::string_view name : undecided)
    if (!evaluated.count(std::string(name))) out.insert(name);
}

// The names the model element `model` references (rule (1) above) among
// those `has` accepts (its dictionary's), directly or as a need of one of its
// segments (segment_needs): views of the document's text.
inline NameSet referenced_names(pugi::xml_node model, const NameFilter& has, const bool segment_bodies,
                                bool* has_segments, const std::size_t segment_limit, bool* truncated) {
  using namespace evaluation_detail;
  NameSet out;
  OuterModel outer(model);
  const auto attributes = [&](pugi::xml_node n, const ElementRule& rule) {
    for (const char* const* attribute = rule.attributes; *attribute; ++attribute)
      if (const pugi::xml_attribute a = n.attribute(*attribute))
        if (const std::string_view value = a.value(); has(value)) out.insert(value);
    if (rule.visit == Visit::Item && !n.attribute("field"))
      if (const std::string_view value = n.attribute("value").value(); has(value)) out.insert(value);
  };
  // Every name `has` accepts found: the rest of the walk can add none.
  std::size_t segments = 0;
  bool stopped = false;  // at segment_limit
  const auto done = [&] { return stopped || (has.size != 0 && out.size() >= has.size); };
  const auto walk = [&](const auto& self, pugi::xml_node node, const bool segment) -> void {
    for (pugi::xml_node c = node.first_child(); c && !done(); c = c.next_sibling()) {
      if (c.type() != pugi::node_element) continue;
      const ElementRule* rule = element_rule(c.name());
      if (rule) {
        if (rule->visit == Visit::Skip) continue;
        if (rule->visit == Visit::Segment) {
          self(self, c, true);
          continue;
        }
        if (rule->visit == Visit::Model) {
          // A Segment's model element is one of its own; an
          // AnomalyDetectionModel's inner model gets no DerivedField from it.
          if (segment && has_segments) *has_segments = true;
          if (segment && segments++ == segment_limit) {
            stopped = true;
            if (truncated) *truncated = true;
            continue;
          }
          if (segment && segment_bodies) {
            segment_needs(c, has, out, outer);
          } else if (segment) {
            for (pugi::xml_node mf = c.child("MiningSchema").child("MiningField"); mf;
                 mf = mf.next_sibling("MiningField"))
              if (const std::string_view name = mf.attribute("name").value(); has(name)) out.insert(name);
          }
          continue;
        }
        attributes(c, *rule);
      }
      self(self, c, false);
    }
  };
  if (const ElementRule* rule = element_rule(model.name())) attributes(model, *rule);
  walk(walk, model, false);
  // A name the model element's MiningSchema lists is read through its
  // MiningField: the enclosing model element's value, which that one
  // instantiates (segment_needs), not this one (FieldScope.html: "The
  // MiningSchema is the 'GateKeeper'. Within a model element, all data must
  // flow in through its MiningSchema"; the binder's resolve() alike: "a
  // sub-model whose MiningSchema passes the parent's instance down reads it
  // through the gatekeeper").
  if (!out.empty())
    for (pugi::xml_node mf = model.child("MiningSchema").child("MiningField"); mf; mf = mf.next_sibling("MiningField"))
      out.erase(std::string_view(mf.attribute("name").value()));
  return out;
}

inline NameSet referenced_names(pugi::xml_node model, const ModelDictionary& dict) {
  if (dict.fields.empty()) return {};
  const auto has = [&](std::string_view name) { return dict.has(name); };
  return referenced_names(model, NameFilter::of(has, dict.fields.size()));
}

// The evaluation order of the model element `model` (rules (1) and (2)), from
// the document alone: `dict` its dictionary (model_dictionary), `referenced`
// what it references (referenced_names). A cycle drops the fields on it (the
// engine throws, core/dagbuilder.h; the binder reports E-CYCLE).
inline std::vector<std::string> instantiated_derived_fields(pugi::xml_node model, const ModelDictionary& dict,
                                                            const NameSet& referenced) {
  if (dict.fields.empty() || referenced.empty()) return {};
  std::unordered_set<std::string> listed;
  for (pugi::xml_node mf = model.child("MiningSchema").child("MiningField"); mf; mf = mf.next_sibling("MiningField"))
    listed.insert(mf.attribute("name").value());
  std::vector<std::string> names(dict.names.begin(), dict.names.end());
  return evaluation_order(
      names,
      [&](const std::string& name) {
        std::vector<std::string> inputs;
        expression_inputs(dict.field(name), inputs);
        return inputs;
      },
      [&](const std::string& name) { return dict.has(name); },
      [&](const std::string& name) { return listed.count(name) > 0; }, [](const std::string&) {},
      [&](const std::string& name) { return referenced.count(name) > 0; });
}

inline std::vector<std::string> instantiated_derived_fields(pugi::xml_node model, const ModelDictionary& dict) {
  return instantiated_derived_fields(model, dict, referenced_names(model, dict));
}

inline std::vector<std::string> instantiated_derived_fields(pugi::xml_node model) {
  return instantiated_derived_fields(model, model_dictionary(model));
}

// Whether a model element instantiates the LocalTransformations DerivedField
// `local`: the model element that declares it, or one nested in its
// segments, whose dictionary has it under its name (no LocalTransformations
// DerivedField of a segment replaces it there) and evaluates it.
inline bool local_instantiated(pugi::xml_node local) {
  using evaluation_detail::is;
  const std::string name = local.attribute("name").value();
  const auto visit = [&](const auto& self, pugi::xml_node model) -> bool {
    const ModelDictionary dict = model_dictionary(model);
    if (dict.field(name) != local) return false;  // replaced here, so in every segment of it
    for (const std::string& n : instantiated_derived_fields(model, dict))
      if (n == name) return true;
    if (!is(model, "MiningModel")) return false;
    for (pugi::xml_node segment = model.child("Segmentation").child("Segment"); segment;
         segment = segment.next_sibling("Segment"))
      for (pugi::xml_node c = segment.first_child(); c; c = c.next_sibling())
        if (c.type() == pugi::node_element && evaluation_detail::is_model_element(c.name()) && self(self, c))
          return true;
    return false;
  };
  const pugi::xml_node owner = local.parent().parent();
  return owner && visit(visit, owner);
}

}  // namespace cpmml::bind

#endif
