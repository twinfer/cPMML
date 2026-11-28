/*******************************************************************************
 * Copyright 2026 Khalid Daoud. All rights reserved.
 * Author: Khalid Daoud
 *******************************************************************************/

#ifndef CPMML_BIND_LOAD_SCOPE_H
#define CPMML_BIND_LOAD_SCOPE_H

/**
 * Design note -- the binder at load (docs/design/typed-core.md §3.1, design
 * commit P2.1).
 *
 * core/modelbuilder.h binds every document it loads (Binder::Mode::Load) and
 * keeps the result active on its thread while the model objects are built.
 * Wherever a model or expression constructor used to ask the Indexer for a
 * referenced field (indexer->get_index(name), indexer->get_type(name)) it
 * calls scope_resolve(indexer, node, name), which answers
 *
 *   - the binding the name refers to from that node, by FieldScope.html's
 *     rules (§3.2, Binder::lookup), so a reference to a field declared later
 *     in its container has that field's declared type (two-phase, §3.5): B12,
 *     which threw std::out_of_range ("unordered_map::at: key not found");
 *   - today's Indexer slot for the name (Indexer::get_or_set): slots are
 *     still one flat name space until P7;
 *   - the binding's static type as the engine's DataType (the temporal
 *     types are carried as DOUBLE, as DataType::read does).
 *
 * A name that resolves nowhere is a load error naming the field and the model
 * (E-SCOPE-UNRESOLVED), where the Indexer threw std::out_of_range.
 *
 * Load errors (§3.6): after binding, check() throws one
 * cpmml::ParsingException listing the first 20 errors whose code is a rule of
 * names and scopes, the rules P2.1 makes authoritative: E-SCOPE-UNRESOLVED,
 * E-SCOPE-TOP-LEVEL, E-NAME-DUPLICATE, E-CYCLE. Every other binder error
 * stays report-only until the design commit that owns it (Q7, ...); P2.3's
 * Constant errors are raised by the Constant constructor
 * (expression/constant.h). P2.2's document-text errors (E-VALUE-MALFORMED,
 * E-ATTRIBUTE-MALFORMED, E-KEY-NAN, E-KEY-DUPLICATE) are raised by the
 * engine's constructors as they read the text, through the helpers at the
 * end of this file: Load mode does not bind expression or model bodies, and
 * the constructors read every such element, inline DerivedFields included.
 * So is P2.7's E-TYPE-ORDER-MIXED (string x number ordering, §2.7), by the
 * Apply constructor over expression_type's argument types
 * (order_mixed_message), and P2.8b2's E-ARITY (a built-in Apply with the
 * wrong number of arguments), by the same constructor (arity_message), and
 * P6.9's E-ORDINAL-VALUE-UNKNOWN (D47: an ordering of an ordinal string field
 * against a Constant or SimplePredicate value outside its Values), by the
 * Apply constructor and the PredicateBuilder (ordinal_value_message).
 * The clashes that documents
 * which load today contain are warnings (W-NAME-SHADOWS-MININGFIELD,
 * W-NAME-SHADOWS-TD, W-SCOPE-FLAT; binder.h).
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "bind/binder.h"
#include "cPMML.h"
#include "core/datatype.h"
#include "core/indexer.h"
#include "core/value.h"
#include "core/xmlnode.h"

namespace cpmml::bind {

class LoadScope {
 public:
  LoadScope(pugi::xml_node pmml, std::string_view text) : text_(text), binder_(pmml, text, Binder::Mode::Load) {}

  LoadScope(const LoadScope&) = delete;
  LoadScope& operator=(const LoadScope&) = delete;

  const Binder& binder() const { return binder_; }

  // The text content of `element`, an element of the engine's document with
  // no child node there, as the binder's reader sees it (P2.3,
  // expression/constant.h): pugixml's default flags, the engine's, drop a
  // text child that is only blanks, so <Constant> </Constant> and
  // <Constant/> look alike. The document text is parsed again, once per
  // load and only when an element asks, with parse_ws_pcdata_single (the
  // binder's flags, Binder(std::string_view)), so its encoding is converted
  // and its line ends normalised exactly as the engine's were (XML 1.0
  // §2.11: "translating both the two-character sequence #xD #xA and any #xD
  // that is not followed by #xA to a single #xA"), and `element` is found in
  // it by its position among the element children of each ancestor (the two
  // parses differ only in text nodes). Returns "" for an element with no
  // content, the blanks otherwise. Only while the model is built (Active).
  std::string lone_blanks(pugi::xml_node element) const {
    if (!blanks_doc_) {
      auto doc = std::make_unique<pugi::xml_document>();
      if (!doc->load_buffer(text_.data(), text_.size(), pugi::parse_default | pugi::parse_ws_pcdata_single))
        throw std::logic_error("LoadScope: the document the engine parsed does not parse again");
      blanks_doc_ = std::move(doc);
    }
    std::vector<std::size_t> path;  // element index under each ancestor, innermost first
    for (pugi::xml_node n = element; n.parent(); n = n.parent()) {
      std::size_t i = 0;
      for (pugi::xml_node s = n.previous_sibling(); s; s = s.previous_sibling())
        if (s.type() == pugi::node_element) i++;
      path.push_back(i);
    }
    pugi::xml_node m = *blanks_doc_;
    for (auto it = path.rbegin(); it != path.rend() && m; ++it) {
      std::size_t k = *it;
      pugi::xml_node c = m.first_child();
      for (; c; c = c.next_sibling())
        if (c.type() == pugi::node_element && k-- == 0) break;
      m = c;
    }
    if (!m || std::strcmp(m.name(), element.name()) != 0)
      throw std::logic_error(std::string("LoadScope: element ") + element.name() + " not found in the second parse");
    return m.child_value();
  }

  static bool is_load_error(const Diagnostic& d) {
    // P6.56, decision (23a): three of the four approved load errors are the
    // binder's; the fourth, two AssociationRules of one id (E-KEY-DUPLICATE),
    // the engine raises (AssociationModel::parse_rules).
    return d.severity == Severity::Error &&
           (d.code == code::kScopeUnresolved || d.code == code::kScopeTopLevel || d.code == code::kNameDuplicate ||
            d.code == code::kCycle || d.code == code::kSegmentTargetsDiffer || d.code == code::kAssociationRefUnknown ||
            d.code == code::kNormalizationLinkCategorical);
  }

  // §3.6: "The binder collects every error before failing and throws one
  // cpmml::ParsingException listing the first 20."
  void check() const {
    std::string message;
    std::size_t n = 0;
    for (const Diagnostic& d : binder_.diagnostics().all()) {
      if (!is_load_error(d)) continue;
      if (++n > 20) continue;
      message += "\n  line " + std::to_string(d.line) + ": " + std::string(d.code) + " " +
                 (d.model.empty() ? std::string() : d.model + ": ") + d.message;
    }
    if (n == 0) return;
    throw cpmml::ParsingException("the document has " + std::to_string(n) + " error" + (n == 1 ? "" : "s") +
                                  (n > 20 ? " (the first 20 are listed)" : "") + ":" + message);
  }

  // Design item P6.6b. A category value in a TransformationDictionary
  // DerivedField `derived`, compared with the input `name` refers to from
  // `from`, that ends in a blank: whether it is read without the blanks
  // depends on the optype of the field in the model that evaluates the
  // DerivedField (Binder::view_of). The TD is built once, in its own scope,
  // where the reference reads the DataField (InternalEvaluator), and every
  // model copies it; a model whose MiningFields read such a field otherwise
  // builds the DerivedField again in its view
  // (TransformationDictionary::read_categories_in). Recorded by
  // category_text while the TD is built.
  struct TdCategoryRead {
    pugi::xml_node derived;
    pugi::xml_node from;
    std::string name;
  };
  const std::vector<TdCategoryRead>& td_category_reads() const { return td_category_reads_; }
  void note_td_category_read(pugi::xml_node derived, pugi::xml_node from, const std::string& name) const {
    td_category_reads_.push_back(TdCategoryRead{derived, from, name});
  }
  // Design item P6.22, decision (10m). An ordering in a
  // TransformationDictionary DerivedField with a FieldRef operand: whether
  // it orders a categorical field depends on the model that evaluates the
  // DerivedField (Binder::categorical_in_view: for a DataField that model's
  // MiningField, whose optype "overrides the corresponding value in the
  // DataField", MiningSchema.html, a segment's MiningField without optype
  // having its parent's; for any name a LocalTransformations DerivedField of
  // the model that shadows it), and only a model that evaluates the
  // DerivedField evaluates the ordering. Built in the TD's own scope, the ordering is
  // recorded (check_categorical_ordering) and every model element that
  // evaluates the DerivedField checks it in its own view
  // (check_td_orderings_in).
  struct TdOrdering {
    pugi::xml_node at;    // the Apply
    pugi::xml_node from;  // its FieldRef operand
    std::string element;  // 'Apply "lessThan"'
    std::string name;     // the field the FieldRef names
  };
  const std::vector<TdOrdering>& td_orderings() const { return td_orderings_; }
  void note_td_ordering(TdOrdering ordering) const { td_orderings_.push_back(std::move(ordering)); }
  // The model element whose view a TD DerivedField is being built again in,
  // or an empty node (the TD's own scope).
  pugi::xml_node view() const { return view_; }
  class InView {
   public:
    InView(const LoadScope& scope, pugi::xml_node model) : scope_(scope), previous_(scope.view_) {
      scope.view_ = model;
    }
    ~InView() { scope_.view_ = previous_; }
    InView(const InView&) = delete;
    InView& operator=(const InView&) = delete;

   private:
    const LoadScope& scope_;
    pugi::xml_node previous_;
  };

  // The scope being loaded on this thread (set by Active), or nullptr.
  static const LoadScope*& current() {
    thread_local const LoadScope* scope = nullptr;
    return scope;
  }

  // Makes `scope` current for the lifetime of the guard (model construction).
  class Active {
   public:
    explicit Active(const LoadScope& scope)
        : scope_(scope), previous_(current()), previous_texts_(xml::TextContent::current()) {
      current() = &scope;
      // P6.38: what each segment references, read once per load.
      memo_.emplace(scope.references_);
      // The engine reads element text as the binder does (P6.20, B72).
      if (const xml::TextContent* t = scope.binder_.text_content()) xml::TextContent::current() = t;
    }
    ~Active() {
      scope_.blanks_doc_.reset();  // the text it was parsed from is the loader's, gone after the build
      xml::TextContent::current() = previous_texts_;
      current() = previous_;
    }
    Active(const Active&) = delete;
    Active& operator=(const Active&) = delete;

   private:
    const LoadScope& scope_;
    const LoadScope* previous_;
    const xml::TextContent* previous_texts_;
    std::optional<ReferenceMemo::Active> memo_;
  };

 private:
  std::string_view text_;  // the engine's document text, valid while the model is built
  mutable ReferenceMemo references_;  // bind/evaluation_order.h, while Active
  Binder binder_;
  mutable std::unique_ptr<pugi::xml_document> blanks_doc_;  // lone_blanks, parsed on demand
  mutable std::vector<TdCategoryRead> td_category_reads_;   // P6.6b
  mutable std::vector<TdOrdering> td_orderings_;            // P6.22
  mutable pugi::xml_node view_;                             // P6.6b, InView
};

// The engine's DataType of a static type (core/datatype.h: integer is its
// own value since P2.4; the temporal types are Double here, as
// parse_datatype gives them, until P10).
inline DataType engine_type(TypeId t) {
  switch (t) {
    case TypeId::String:
      return DataType::DataTypeValue::STRING;
    case TypeId::Float:
      return DataType::DataTypeValue::FLOAT;
    case TypeId::Boolean:
      return DataType::DataTypeValue::BOOLEAN;
    case TypeId::Integer:
      return DataType::DataTypeValue::INTEGER;
    case TypeId::Double:
      return DataType::DataTypeValue::DOUBLE;
    case TypeId::Missing:
    case TypeId::Invalid:
      break;
  }
  throw std::logic_error("engine_type: a sentinel is not a static type");
}

struct ResolvedField {
  std::size_t index;  // today's Indexer slot
  DataType datatype;  // the declared type of the field the name refers to
};

// scope.resolve (§3.1) answering with today's Indexer slots (P2.1). `from` is
// the element holding the reference (SimplePredicate, NumericPredictor,
// FieldColumnPair, ...). `binding`, when given, receives the binding the
// name resolved to (the PredicateBuilder reads its declared order from it,
// ordinal_declaration, without a second lookup per predicate).
inline ResolvedField scope_resolve(Indexer& indexer, const XmlNode& from, const std::string& name,
                                   const Binding** binding = nullptr) {
  const LoadScope* scope = LoadScope::current();
  if (!scope) throw std::logic_error("scope_resolve(\"" + name + "\") outside a model load");
  const Binding* b = scope->binder().lookup(from.xml(), name);
  if (!b) {
    const std::string model = scope->binder().scope_label(from.xml());
    throw cpmml::ParsingException(std::string(code::kScopeUnresolved) + ": " + from.name() + " in " +
                                  (model.empty() ? std::string("the TransformationDictionary") : model) + ": field \"" +
                                  name + "\" is not in scope");
  }
  if (!b->type.type)
    throw cpmml::ParsingException(from.name() + ": the type of field \"" + name +
                                  "\" is unknown (its declaration has no valid dataType)");
  if (binding) *binding = b;
  return ResolvedField{indexer.get_or_set(name), engine_type(*b->type.type)};
}

// The declared order of `name` seen from `from`, of any type (design items
// P6.3, P6.12, §2.7; the optype is the binding's in the model's scope, so a
// MiningField's counts, MiningSchema.html, optype: "The attribute value
// overrides the corresponding value in the DataField"; DataDictionary.html:
// "For ordinal fields, if a sequence of Value elements is given, the sequence
// defines the ascending order on the respective field"): the Values' texts
// (for the messages), the field's type, and the Values read in it, by
// bind::read_declared_order (a Value that is no value of the field's type is
// left out: it takes no place in the order, W-VALUE-NOT-OF-TYPE), a string
// pooled in the document's pool; else nullopt (the natural order).
struct OrdinalDeclaration {
  std::vector<std::string> values;
  TypeId type;
  std::vector<types::Value> members;

  // Whether the document value `v` has a place in the order (D47): a string
  // by its text, any other value by types::same_member.
  bool contains(const ::Value& v) const {
    if (type == TypeId::String) return std::find(values.begin(), values.end(), v.text()) != values.end();
    return in_order(v.typed(), members);
  }
};

// `b` is the binding `name` resolves to (scope_resolve's, or a lookup's).
inline std::optional<OrdinalDeclaration> ordinal_declaration(const Binding* b) {
  // A number or boolean needs no pool (a string's members are pooled below).
  types::StringPool pool;
  types::ParseContext ctx{&pool, nullptr, nullptr};
  auto order = read_declared_order(b, ctx);
  if (!order) return std::nullopt;
  OrdinalDeclaration d{std::move(order->values), *b->type.type, std::move(order->members)};
  if (d.type == TypeId::String) {
    d.members.reserve(d.values.size());
    for (const auto& v : d.values) d.members.push_back(::Value::string(v).typed());
  }
  return d;
}

// The declared order of `name` seen from `from` (a FieldRef of an Apply).
inline std::optional<OrdinalDeclaration> ordinal_declaration(const XmlNode& from, const std::string& name) {
  const LoadScope* scope = LoadScope::current();
  if (!scope) return std::nullopt;
  return ordinal_declaration(scope->binder().lookup(from.xml(), name));
}

// The load error of an ordering of an ordinal string field with Values
// against a document string that is none of them (D47, design item P6.9;
// raised by the Apply constructor, fn/apply_node.h, for a Constant operand,
// and by the PredicateBuilder for a SimplePredicate's value), in the
// binder's words for E-ORDINAL-VALUE-UNKNOWN (Binder::check_ordinal_constants,
// bind_simple_predicate): 'E-ORDINAL-VALUE-UNKNOWN: Apply "lessThan" in
// TreeModel: "zzz" is not a Value of ordinal field "o" (Values "low", ...)'.
// `element` names the comparison ('Apply "lessThan"', 'SimplePredicate
// field="o" operator="lessThan"'), `at` is its node; `value_word` is
// "value " for a SimplePredicate's attribute, empty for a Constant.
inline std::string ordinal_value_message(const XmlNode& at, const std::string& element, const std::string& value_word,
                                         std::string_view value, std::string_view field,
                                         const std::vector<std::string>& values) {
  const LoadScope* scope = LoadScope::current();
  const std::string model = scope ? scope->binder().scope_label(at.xml()) : std::string();
  return std::string(code::kOrdinalValueUnknown) + ": " + element + " in " +
         (model.empty() ? std::string("the TransformationDictionary") : model) + ": " + value_word +
         ordinal_value_unknown(value, field, values);
}

// The load error of an ordering of a field the model reads as categorical
// (P6.22; raised by the Apply constructor, fn/apply_node.h, and by the
// PredicateBuilder), in the binder's words for E-CATEGORICAL-ORDERING
// (Binder::check_order_operand): 'E-CATEGORICAL-ORDERING: Apply "lessThan" in
// TreeModel: categorical field "c" cannot be ordered (DataDictionary.html:
// ...)'. `element` names the comparison, `at` is its node.
inline std::string categorical_ordering_message(const XmlNode& at, const std::string& element,
                                                std::string_view field) {
  const LoadScope* scope = LoadScope::current();
  const std::string model = scope ? scope->binder().scope_label(at.xml()) : std::string();
  return std::string(code::kCategoricalOrdering) + ": " + element + " in " +
         (model.empty() ? std::string("the TransformationDictionary") : model) + ": " + categorical_ordering(field);
}

// The same error for an ordering in the TransformationDictionary DerivedField
// that `at` is in, evaluated by the model element `model` (P6.22, (10m)):
// 'E-CATEGORICAL-ORDERING: Apply "lessThan" in TransformationDictionary
// DerivedField "d", evaluated by TreeModel: categorical field "c" ...'.
inline std::string td_categorical_ordering_message(pugi::xml_node at, const std::string& element,
                                                   std::string_view field, pugi::xml_node model) {
  const LoadScope* scope = LoadScope::current();
  const std::string label = scope ? scope->binder().scope_label(model) : std::string();
  return std::string(code::kCategoricalOrdering) + ": " + element + " in TransformationDictionary DerivedField " +
         detail::quoted(td_derived_field(at).attribute("name").value()) + ", evaluated by " +
         (label.empty() ? std::string(model.name()) : label) + ": " + categorical_ordering(field);
}

// Design item P6.22 (decided 2026-11-21, (9k)): the FieldRef `from` (naming
// `name`), an operand of the ordering `at` (`element` names it), is a load
// error when the field it refers to is one the model reads as categorical,
// by the binding of the D47 operands (ordinal_declaration): the model's
// MiningField, a DerivedField's or an OutputField's declared optype
// (binder.h is_categorical_field). DataDictionary.html: "Categorical field
// values can only be tested for equality, while ordinal field values in
// addition have an order defined".
//
// Decision (10m): in a TransformationDictionary DerivedField a reference
// reads its field as the model evaluating the DerivedField does
// (Binder::categorical_in_view: a DataField through that model's MiningField,
// by Binder::view_of, the one function P6.6b's category values use; a TD
// DerivedField by its optype, unless a LocalTransformations DerivedField of
// the model shadows it, whose value the model computes into the name's slot
// and whose optype then decides). A model that does not evaluate the
// DerivedField does not evaluate the ordering, whatever the field. The TD is
// built first in its own scope (InternalEvaluator), where the ordering is
// recorded; every model element checks the recorded orderings of the TD
// DerivedFields it evaluates once its DAG is built (check_td_orderings_in).
// Built again in a model's view (TransformationDictionary::read_categories_in)
// the DerivedField adds nothing: that model checks it with the others.
inline void check_categorical_ordering(const XmlNode& at, const std::string& element, const XmlNode& from,
                                       const std::string& name) {
  const LoadScope* scope = LoadScope::current();
  if (!scope) return;
  const Binder& binder = scope->binder();
  const Binding* b = binder.lookup(from.xml(), name);
  if (b && td_derived_field(from.xml())) {
    if (!scope->view()) scope->note_td_ordering(LoadScope::TdOrdering{at.xml(), from.xml(), element, name});
    return;
  }
  // P6.38, decision (13v): in a LocalTransformations DerivedField that no
  // model element instantiates (bind/evaluation_order.h local_instantiated:
  // none references it, directly or through other DerivedFields, or one of
  // its inputs is not there) the ordering is never evaluated.
  if (is_categorical_field(b)) {
    if (const pugi::xml_node local = local_derived_field(from.xml()); local && !local_instantiated(local)) return;
    throw cpmml::ParsingException(categorical_ordering_message(at, element, name));
  }
}

// P6.22, (10m): the TD orderings check_categorical_ordering recorded, in the
// view of the model element `model`, for each TD DerivedField the model
// evaluates: `evaluated` is its DAG (core/dagbuilder.h, the rule of
// bind/evaluation_order.h: a DerivedField the model element references,
// directly, through other DerivedFields or for one of its segments (P6.38,
// decision (13v); FieldScope.html: "instantiated in a model element when it
// is referenced in the model element"), every input of which, followed
// through other DerivedFields, its MiningSchema lists; FieldScope.html, TD
// DerivedFields "instantiated inside a model element ... can only reference:
// MiningFields from the MiningSchema of that model element"), `local` the
// names a LocalTransformations DerivedField of the model, or of a MiningModel
// it is a segment of, took from the TD (the model evaluates that one, not the
// TD's). A model that drops the DerivedField does not evaluate the ordering.
template <class Evaluated, class Local>
inline void check_td_orderings_in(const XmlNode& model, const Evaluated& evaluated, const Local& local) {
  const LoadScope* scope = LoadScope::current();
  if (!scope || scope->td_orderings().empty()) return;
  const Binder& binder = scope->binder();
  for (const LoadScope::TdOrdering& t : scope->td_orderings()) {
    const std::string derived = td_derived_field(t.at).attribute("name").value();
    if (local.count(derived) || std::find(evaluated.begin(), evaluated.end(), derived) == evaluated.end()) continue;
    if (binder.categorical_in_view(t.from, t.name, model.xml()))
      throw cpmml::ParsingException(td_categorical_ordering_message(t.at, t.element, t.name, model.xml()));
  }
}

// ---------------------------------------------------------------- category values (P6.6b)
//
// Design item P6.6b (decided 2026-11-20 after P6.7 (d)). DataDictionary.html,
// Values and Intervals: "Trailing blanks in categorical input values are not
// significant, and categorical values in PMML must not have trailing blanks.
// Leading blanks are significant." P6.6 reads the input of a categorical
// string field without its trailing XML blanks (core/miningfield.h
// input_text); a document value compared with that input (a SimplePredicate
// or SimpleSetPredicate value, a CategoricalPredictor's, a NormDiscrete's, a
// MapValues key cell, a PairCounts value, a factor's PPCell level, an Item
// category) is read without them too, so a document that breaks the rule
// keeps matching (the binder warns, W-CATEGORY-TRAILING-BLANKS). The field is
// `name` seen from `from`, as the model reads it (binder.h
// is_categorical_string_input). The DataField's own Values and the
// MiningField's replacements are read by core/miningfield.h, with the
// MiningField's optype (the same test, on the engine's MiningField).

// Whether the field `name` refers to from `from` is a categorical string
// input or (decided 2026-11-21, (h)) a categorical string DerivedField
// (binder.h is_categorical_string_value); `text`, a document value compared
// with it, as it is compared: without trailing XML blanks when it is one,
// else as written.
//
// In a TransformationDictionary DerivedField the field is the one the model
// evaluating it reads (Binder::view_of: its MiningField of the DataField,
// whose optype "overrides the corresponding value in the DataField",
// MiningSchema.html), so that the value is compared with the input as that
// model reads the input. Built in the TD's own scope (the DataField's
// optype), the reference is recorded (LoadScope::note_td_category_read), and
// a model whose view differs builds the DerivedField again
// (TransformationDictionary::read_categories_in, under LoadScope::InView).
inline bool categorical_input(const XmlNode& from, const std::string& name) {
  const LoadScope* scope = LoadScope::current();
  if (!scope) throw std::logic_error("categorical_input(\"" + name + "\") outside a model load");
  const Binder& binder = scope->binder();
  const pugi::xml_node derived = td_derived_field(from.xml());
  if (!derived) return is_categorical_string_value(binder.lookup(from.xml(), name));
  if (!scope->view()) scope->note_td_category_read(derived, from.xml(), name);
  return is_categorical_string_value(binder.view_of(from.xml(), name, scope->view()));
}

// Whether the model of the MiningField `mining_field` reads the field `name`
// as a categorical string (P6.6, P6.6b): is_categorical_string_input over the
// binding that MiningField holds, so the engine (core/miningfield.h, whose
// reads_categories decides input_text, the Values and replacements read
// without blanks, and InternalModel::scope_under) and the binder (the
// warnings, category_blanks, view_of) decide it by one function. For a
// top-level model it is the MiningField's optype, else the DataField's
// (MiningSchema.html, optype: "The attribute value overrides the
// corresponding value in the DataField"). For a nested model (a segment, an
// AnomalyDetectionModel's inner model) the MiningField refers to the field of
// the parent model's scope (FieldScope.html: "For sub-models, their
// MiningSchema can refer to any fields defined within the parent model's
// scope, including The MiningFields of the parent model"), so without an
// optype it has the optype the parent's MiningField gives the field, not the
// DataField's; and once a MiningField on the way reads the input as a
// categorical string its trailing blanks are gone, so it stays one.
inline bool mining_categorical_input(const XmlNode& mining_field, const std::string& name) {
  const LoadScope* scope = LoadScope::current();
  if (!scope) throw std::logic_error("mining_categorical_input(\"" + name + "\") outside a model load");
  const pugi::xml_node model = mining_field.xml().parent().parent();  // MiningField -> MiningSchema -> model
  return is_categorical_string_input(scope->binder().mining_binding(model, name));
}

// Whether the TD reference `read` reads its field as a categorical string in
// the views of the model elements `a` and `b` alike (an empty node: the TD's
// own scope).
inline bool reads_alike(const LoadScope::TdCategoryRead& read, pugi::xml_node a, pugi::xml_node b) {
  const Binder& binder = LoadScope::current()->binder();
  return is_categorical_string_value(binder.view_of(read.from, read.name, a)) ==
         is_categorical_string_value(binder.view_of(read.from, read.name, b));
}

inline std::string category_text(const XmlNode& from, const std::string& name, const std::string& text) {
  if (!lexical::has_trailing_blank(text) || !categorical_input(from, name)) return text;
  return std::string(lexical::without_trailing_blanks(text));
}

// Decided 2026-11-21 after P6.13 (g): a string Constant `constant` (its text
// `text`) that is an argument of a comparison function (fn::Param::Comparable:
// equal, notEqual, lessThan, lessOrEqual, greaterThan, greaterOrEqual, isIn,
// isNotIn) another argument of which is a FieldRef to a categorical string
// input is compared with that input, as a SimplePredicate's value is: it is
// read without its trailing blanks, so equal(FieldRef c, Constant "a ") is
// true for the inputs "a " and "a" (DataDictionary.html: "Trailing blanks in
// categorical input values are not significant, and categorical values in
// PMML must not have trailing blanks"). The binder warns
// (W-CATEGORY-TRAILING-BLANKS).
//
// Decided 2026-11-21, (h): a string Constant that a DerivedField declared
// categorical string can be as written (binder.h categorical_value_owner:
// its expression, or a THEN or ELSE of an `if` that is, at any depth) is a
// categorical value of that field, read without its trailing blanks too
// (derived_category_text).
inline std::string compared_constant_text(pugi::xml_node constant, std::string text) {
  if (!lexical::has_trailing_blank(text)) return text;
  if (categorical_value_owner(constant)) {
    text.resize(lexical::without_trailing_blanks(text).size());
    return text;
  }
  const pugi::xml_node apply = constant.parent();
  if (std::strcmp(apply.name(), "Apply") != 0) return text;
  const fn::Signature* sig = fn::find(apply.attribute("function").value());
  if (!sig || sig->params[0] != fn::Param::Comparable) return text;
  for (pugi::xml_node argument : apply.children()) {
    if (argument.type() != pugi::node_element || std::strcmp(argument.name(), "FieldRef") != 0) continue;
    if (categorical_input(XmlNode(argument), argument.attribute("field").value())) {
      text.resize(lexical::without_trailing_blanks(text).size());
      return text;
    }
  }
  return text;
}

// The values of one keyed table (CategoricalPredictor values of one field,
// PairCounts values of one BayesInput) as category_text reads them, except
// that reading a value without its blanks never makes it another entry's
// key: a value whose shortened text another entry writes as such, or an
// earlier entry was already given, keeps its text, which no input can equal
// (a categorical string input has no trailing blank), so a document that
// writes both "a" and "a " scores "a" and "a " by the entry "a" and its
// table keeps one entry per key.
// (lexical::without_trailing_blanks_distinct).
// The same for the values compared with the inline DerivedField `derived`
// (a BayesInput's PairCounts): read so when it is declared categorical string
// (decided 2026-11-21, (h); binder.h is_categorical_string_value).
inline std::vector<std::string> derived_category_texts(const XmlNode& derived, std::vector<std::string> texts) {
  if (!is_categorical_string_derived(derived.xml()) ||
      std::none_of(texts.begin(), texts.end(), [](const std::string& t) { return lexical::has_trailing_blank(t); }))
    return texts;
  return lexical::without_trailing_blanks_distinct(std::move(texts));
}

inline std::vector<std::string> category_texts(const XmlNode& from, const std::string& name,
                                               std::vector<std::string> texts) {
  if (std::none_of(texts.begin(), texts.end(), [](const std::string& t) { return lexical::has_trailing_blank(t); }) ||
      !categorical_input(from, name))
    return texts;
  return lexical::without_trailing_blanks_distinct(std::move(texts));
}

// ---------------------------------------------------------------- target classes (P6.28)
//
// Design item P6.28 (decided 2026-11-22, (10n); D69, B84): a document text
// that names a class of the model's target (RegressionTable@targetCategory,
// Node@score, ScoreDistribution@value, SimpleRule@score, RuleSet@defaultScore,
// TargetValueCount@value, TargetValueStat@value, PCell@targetCategory,
// targetReferenceCategory, the SVM categories, a NeuralOutput's NormDiscrete
// value, a KNN training target cell, TargetValue@value, the target's Values
// a model reads as its classes) is read without its trailing XML blanks when
// the target is a categorical string (binder.h target_class_text, which keeps
// P6.6b's distinct guard over the target's Values), as the target's actual
// value is (P6.6, P6.18). `from` is the element holding the text; `field`, when
// not empty, names the target (Target@field). Only a text that ends in a
// blank asks the binder.
//
// A class text made only of blanks would be read as the empty string, which
// is no class the document can mean: several readers take an empty text for
// an absent attribute (a Node without a score, an OutputField probability of
// the predicted class, a GeneralRegression model without a reference
// category, an SVM without an alternate class), and the document, which
// "must not have trailing blanks", wrote nothing but them. So it is a load
// error (E-VALUE-MALFORMED; P6.28 verification, D69), never a silent
// absence.
[[noreturn]] [[gnu::cold]] inline void throw_blank_target_class(const XmlNode& from, std::string_view text) {
  throw cpmml::ParsingException(std::string(code::kValueMalformed) + ": " + from.name() + " class text " +
                                detail::quoted_escaped(text) +
                                " of a categorical string target is made only of blanks; read without its trailing "
                                "blanks (DataDictionary.html: \"categorical values in PMML must not have trailing "
                                "blanks\") it is the empty string, no class (P6.28, D69)");
}

inline std::string target_category_text(const XmlNode& from, std::string text, std::string_view field = {}) {
  if (!lexical::has_trailing_blank(text)) return text;
  const LoadScope* scope = LoadScope::current();
  if (!scope) throw std::logic_error("target_category_text(\"" + text + "\") outside a model load");
  std::string read = target_class_text(scope->binder().target_of(from.xml(), field), text);
  if (read.empty()) throw_blank_target_class(from, text);
  return read;
}

// The same for the value of the OutputField `output_field` (feature
// probability or residual: Output.html, "the attribute value indicates the
// category"; residual, "The attribute value specifies the raw target
// value"), the class of its targetField, else of the model's target.
inline std::string output_category_text(const XmlNode& output_field, std::string text) {
  if (!lexical::has_trailing_blank(text)) return text;
  const LoadScope* scope = LoadScope::current();
  if (!scope) throw std::logic_error("output_category_text(\"" + text + "\") outside a model load");
  std::string read = target_class_text(scope->binder().output_target(output_field.xml()), text);
  if (read.empty()) throw_blank_target_class(output_field, text);
  return read;
}

// The classes one table of a model declares (the RegressionTables of a
// RegressionModel, the ScoreDistributions of a Node, the TargetValueCounts
// of a BayesOutput or of a PairCounts, the TargetValueStats of a BayesInput,
// the PCells of one parameter, the NeuralOutputs, an SVM machine's two
// classes, the TargetValues of a Target), each read by target_category_text.
// Two texts written differently that read as one class (`a` and `a `, with
// no target Value `a ` to keep them apart) would merge two entries the
// document declares into one, so the later one overwrites the earlier and
// the distribution breaks: a load error (E-KEY-DUPLICATE; Transformations.html:
// "it is an error if the table entries used for matching are not unique";
// the distinct guard of decision (10n), P6.28 verification, D69). The same
// text written twice, and two texts of one value of a non-string target, are
// require_one_entry_per_class's (P6.39, D84), which each table also calls.
[[noreturn]] [[gnu::cold]] inline void throw_merged_target_classes(const XmlNode& node, std::string_view written,
                                                                   std::string_view other, std::string_view table) {
  throw cpmml::ParsingException(std::string(code::kKeyDuplicate) + ": " +
                                merged_target_classes_message(node.name(), written, other, table));
}

// The check over `nodes`, the table's elements, whose `attribute` (absent:
// the empty text) is the class text, read by target_category_text(node,
// text, field). `group`, when given, names an attribute whose equal values
// make one table (PCell@parameterName). A table none of whose texts ends in
// a blank cannot merge two of them and costs one scan, with no allocation.
inline void require_distinct_target_classes(const std::vector<XmlNode>& nodes, const char* attribute,
                                            std::string_view table, std::string_view field = {},
                                            const char* group = nullptr) {
  const auto text_of = [attribute](const XmlNode& n) { return std::string_view(n.xml().attribute(attribute).value()); };
  if (std::none_of(nodes.begin(), nodes.end(), [&](const XmlNode& n) { return lexical::has_trailing_blank(text_of(n)); }))
    return;
  std::vector<std::string> read;
  read.reserve(nodes.size());
  for (const XmlNode& n : nodes) read.push_back(target_category_text(n, std::string(text_of(n)), field));
  for (std::size_t i = 0; i < nodes.size(); i++)
    for (std::size_t j = 0; j < i; j++)
      if (read[i] == read[j] && text_of(nodes[i]) != text_of(nodes[j]) &&
          (!group || std::string_view(nodes[i].xml().attribute(group).value()) ==
                         std::string_view(nodes[j].xml().attribute(group).value())))
        throw_merged_target_classes(nodes[i], text_of(nodes[i]), text_of(nodes[j]), table);
}

// Design item P6.39 (closes B106; D84). Whether the class texts `a` and `b`,
// each as the model reads it (target_category_text), name one class of a
// target of dataType `target`: the same text, or, for a non-string target,
// one value of its type, the identity InternalModel::label_text presents
// the classes by (P6.37, decision (12u), D83): "0" and "-0" of a double or
// float target (XML Schema 1.1 Part 2 §3.3.5: "0 = −0 ... equivalent for
// purposes of enumerations"), "1" and "1.0" of an integer or double one
// (§3.4 K1), a float target's texts of one float, "true" and "1" of a
// boolean one, and "NaN" twice (XML Schema Part 2 Second Edition §3.2.5:
// "there is only one NaN"). A text that is no value of the type is its own
// class, as label_text keeps it. No allocation.
inline TypeId type_id(const DataType& t);

// The rule is binder.h same_class_value's, one definition with the binder
// (P6.46: it checks a NeuralNetwork's other targets).
inline bool same_target_class(std::string_view a, std::string_view b, const DataType& target) {
  return same_class_value(a, b, type_id(target));
}

// Design item P6.39 (closes B106; D84): one entry per class in a table of
// the classes of a model's target. `text_of(entries[i])` is the class text
// of the table's i-th entry as the model reads it; two entries that name one
// class (same_target_class) are a load error, E-KEY-DUPLICATE naming the
// class and both entries ("RegressionModel: RegressionTables 1 and 2 name
// class "0" twice"; `table()` gives the entries' name, built only then).
// Each table's model computes a distribution with one probability per entry
// and keys it by class, so two entries of one class silently broke it: the
// RegressionTables "0", "0", "1" gave P(0) from the last table only while
// the softmax denominator counted both (P(0) + P(1) = 0.26 at x = 2). The
// spec gives every one of these tables one entry per class; `basis` quotes
// it. The tables: the RegressionTables (Regression.html), a Node's
// ScoreDistributions (TreeModel.html), the NeuralOutputs' NormDiscrete
// values (NeuralNetwork.html), one Target's TargetValues (Targets.html) and
// the PCells of one parameter (GeneralRegression.html, its own check);
// NaiveBayes keeps its own messages (P6.34, D80-D82) for the same rule. One
// comparison per pair, no allocation unless it throws.
// The message of every "one entry per value" load error (P6.39, P6.40):
// `entries` names the two entries ("RegressionModel: RegressionTables 1 and
// 2"), `noun` what they name ("class", "value"), `of` the field when the
// message names it (` of target "y"`), `first` and `second` the two texts
// as written; `rule` is the design rule the error enforces.
[[noreturn]] [[gnu::cold]] inline void throw_entry_twice(const std::string& entries, std::string_view noun,
                                                         std::string_view first, std::string_view second,
                                                         std::string_view of, std::string_view basis,
                                                         std::string_view rule) {
  throw cpmml::ParsingException(std::string(code::kKeyDuplicate) + ": " +
                                entry_twice_message(entries, noun, first, second, of, basis, rule));
}

[[noreturn]] [[gnu::cold]] inline void throw_class_twice(std::string_view model, const std::string& table,
                                                         std::size_t i, std::size_t j, std::string_view first,
                                                         std::string_view second, std::string_view basis) {
  throw_entry_twice(std::string(model) + ": " + table + " " + std::to_string(i + 1) + " and " + std::to_string(j + 1),
                    "class", first, second, "", basis, "one entry per class: P6.39, D84");
}

template <typename Entries, typename TextOf, typename TableName>
inline void require_one_entry_per_class(const Entries& entries, TextOf text_of, const DataType& target,
                                        std::string_view model, TableName table, std::string_view basis) {
  for (std::size_t j = 1; j < entries.size(); j++)
    for (std::size_t i = 0; i < j; i++) {
      const std::string_view a = text_of(entries[i]), b = text_of(entries[j]);
      if (same_target_class(a, b, target)) throw_class_twice(model, table(), i, j, a, b, basis);
    }
}

// Design item P6.60 (decision (25)): the TargetValues of the Target `node`,
// already read by the model as `read` (TargetValue::value, target_category_text),
// name each class once, by binder.h target_classes_twice, the rule the
// binder's report applies too (Binder::report_target_classes_twice); `type`
// is the target's (MiningSchema::target), `target` the name the message gives
// the Target. A load error, E-KEY-DUPLICATE. It replaces the two checks the
// Target constructor made (require_distinct_target_classes over the
// TargetValues, P6.28; require_one_entry_per_class, P6.39), whose order and
// messages it keeps.
template <typename TargetValues>
inline void require_one_target_value_per_class(const XmlNode& node, const TargetValues& target_values,
                                               const DataType& type, std::string_view target) {
  std::vector<std::string_view> written, read;
  written.reserve(target_values.size());
  read.reserve(target_values.size());
  for (pugi::xml_node tv : node.xml().children("TargetValue")) written.emplace_back(tv.attribute("value").value());
  for (const auto& tv : target_values) read.emplace_back(tv.value);
  if (written.size() != read.size()) throw std::logic_error("require_one_target_value_per_class: TargetValues differ");
  if (const auto twice = target_classes_twice(written, read, type_id(type), target))
    throw cpmml::ParsingException(std::string(code::kKeyDuplicate) + ": " + twice->message);
}

// ---------------------------------------------------------------- document text (P2.2)
//
// Design commit P2.2 (§3.4): every attribute is read with its XSD type from
// pmml-4-4.xsd, not with the enclosing field's type, and an xs:string
// attribute holding "a value of the field" is read by the K1 rule. Values are
// still the engine's Value (a double, or a string's code): only what the text
// is read as changes.
//
// The K1 rule itself (§3.4: "1. the text is a T literal -> a value of T;
// 2. else it is an xs:double literal -> a Double ...; 3. else (non-numeric
// text) -> load error") is what Value::document(text, DataType) computes in
// the engine's storage, where every number is read as an xs:double: an
// integer field's "33.0" (rule 2) is the number 33 either way, and float text
// is the float it reads as (P6.2 deleted switch 1, B4). So a value of a field is
// Value::document(text, the field's type): what P2.2 changes is which type
// that is (the field's, from scope_resolve, not the enclosing DerivedField's).

// The engine type's TypeId (the temporal types are DOUBLE).
inline TypeId type_id(const DataType& t) {
  switch (t.value) {
    case DataType::DataTypeValue::STRING:
      return TypeId::String;
    case DataType::DataTypeValue::BOOLEAN:
      return TypeId::Boolean;
    case DataType::DataTypeValue::FLOAT:
      return TypeId::Float;
    case DataType::DataTypeValue::INTEGER:
      return TypeId::Integer;
    case DataType::DataTypeValue::DOUBLE:
      return TypeId::Double;
  }
  return TypeId::Double;
}

// The type an element's dataType attribute declares (integer kept apart from
// double; a temporal type is Double until P10), or nullopt when it has none.
inline StaticType declared_type_of(const XmlNode& node) {
  const auto v = node.optional_attribute("dataType");
  if (!v) return std::nullopt;
  const auto info = parse_datatype(*v);
  if (!info) throw cpmml::ParsingException(std::string(code::kEnum) + ": " + node.name() + "@dataType=\"" + *v +
                                           "\" is not a PMML DATATYPE");
  return info->type;
}

// D21 (§3.4): the type of a Discretize or MapValues without a dataType, "the
// nearest enclosing declared type", the one that applies to the element's
// position (typing.h untyped_value_type, design commit P2.8b1): a built-in
// parameter's type, through the functions whose result inherits its
// arguments' types; else the dataType of the DerivedField or OutputField the
// element is in, except that under a function of fixed result type in a
// boolean field its values' texts are inferred unless every one is boolean
// text. `fallback` is the engine type
// the expression was built with, for an OutputField whose dataType is
// inferred (unknown to the rule, as to the binder's ctx.enclosing).
inline TypeId untyped_type(const XmlNode& node, const DataType& fallback) {
  StaticType declared;
  for (pugi::xml_node n = node.xml().parent(); n && n.type() == pugi::node_element; n = n.parent()) {
    const std::string_view name = n.name();
    if (name != "DerivedField" && name != "OutputField") continue;
    declared = declared_type_of(XmlNode(n));
    break;
  }
  return untyped_value_type(node.xml(), declared).value_or(type_id(fallback));
}

// The engine Value of a typed value. A Float stays the IEEE single it is
// (P6.2, B4): float text the caller read (a typed Constant, rounded once to
// the nearest float) or a cast's result, never its xs:double reading.
// It is cpmml::pack (core/value.h) but for the sentinels, which no document
// constant can be.
inline ::Value engine_value(const types::Value& v) {
  if (types::is_missing(v) || types::is_invalid(v))
    throw std::logic_error("engine_value: a sentinel has no engine value");
  return cpmml::pack(v);
}

// Document text read strictly as `type` (§3.4: Discretize binValue,
// mapMissingTo and defaultValue "parsed as that type"; MapValues "output
// cells, mapMissingTo, defaultValue as the MapValues type"; Apply
// "mapMissingTo, defaultValue (xs:string) parsed as the Apply's result
// type"), as an engine Value of `store`. When `store` is of another kind
// (string, boolean or number) than `type`, the value is cast to it (§2.6) at
// load: the old storage keeps one representation per declared slot, and the
// cast is the one the enclosing declaration applies to every value of the
// element (callers pass `store` = `type` where the element's other values are
// not constants). A malformed text, or a cast that has no value, is a load
// error naming `what`.
inline ::Value document_constant(const XmlNode& node, const std::string& what, const std::string& text, TypeId type,
                                 const DataType& store) {
  types::StringPool pool;
  types::ParseContext ctx{&pool, nullptr, nullptr};
  const types::Value v = types::cold::parse_as(ColdPathIssuer::make(), type, text, ctx);
  if (types::is_invalid(v))
    throw cpmml::ParsingException(std::string(code::kValueMalformed) + ": " + node.name() + " " + what + "=\"" + text +
                                  "\" is not a value of type " + std::string(type_name(type)) + " (§3.4)");
  const TypeId to = type_id(store);
  const auto kind = [](TypeId t) { return t == TypeId::String ? 0 : t == TypeId::Boolean ? 1 : 2; };
  // Same kind: the text as the engine reads it in `store` (an integer is a
  // double). A float and another number type cast at load as §2.6 casts
  // (P6.2, B4): float -> double "exact", the float the text reads as,
  // widened; integer, double -> float "IEEE round to nearest" of the double.
  if (kind(type) == kind(to)) {
    if (type == TypeId::Float && to != TypeId::Float) {
      const double widened = static_cast<double>(std::get<types::Float>(v).v);
      return to == TypeId::Integer ? ::Value::integer_slot(widened) : ::Value(widened);
    }
    if (to == TypeId::Float && type != TypeId::Float)
      return ::Value(types::Float{types::narrow_to_float(::to_double(text))});
    return ::Value::document(text, store);
  }
  std::string scratch;
  const types::Value cast = types::cold::cast(ColdPathIssuer::make(), to, v, ctx, scratch);
  if (types::is_invalid(cast) || types::is_missing(cast))
    throw cpmml::ParsingException(std::string(code::kValueMalformed) + ": " + node.name() + " " + what + "=\"" + text +
                                  "\" of type " + std::string(type_name(type)) + " has no value of type " +
                                  std::string(type_name(to)) + " (§2.6)");
  ::Value out = engine_value(cast);
  // A number or boolean cast to a string slot keeps its number for numeric
  // readers (decided 2026-11-18, §9; Value::numeric_text).
  if (to == TypeId::String) out.mark_numeric_text();
  // A string cast to a number or boolean slot keeps its document text (design
  // commit P4.7): the value is the field's (or the argument of an `if` that
  // gives it), and the field's cast reads a string expression's text
  // (fn::DeclaredCast, the strict reading this cast made), so a value of a
  // string expression always has a text and only the empty string has none
  // (decided 2026-11-20 after P4.9, item 3).
  if (type == TypeId::String) out.set_text(text);
  return out;
}

// §3.4 K1, for text "parsed as T(field) by the rule above": "for a field of
// numeric type T: 1. the text is a T literal → a value of T; 2. else it is an
// xs:double literal → a Double ... 3. else (non-numeric text) → load error".
// "For boolean and string fields rule 2 does not exist". The type the text is
// read in; rule 3 is document_constant's E-VALUE-MALFORMED.
inline TypeId k1_type(const std::string& text, TypeId field) {
  if (field != TypeId::Integer && field != TypeId::Float) return field;
  types::StringPool pool;
  types::ParseContext ctx{&pool, nullptr, nullptr};
  if (!types::is_invalid(types::cold::parse_as(ColdPathIssuer::make(), field, text, ctx))) return field;
  return TypeId::Double;
}

// The DerivedField or OutputField whose value `node` gives (its slot): the
// element's parent, or the field above a chain of `if` Applies of which the
// element is a value argument (Functions.html, if: "Implements IF-THEN-ELSE
// logic", so the second or third argument is the Apply's value as it is).
// Null when the element's value is an argument of any other element, or the
// condition of an `if`.
inline pugi::xml_node slot_holder(const XmlNode& node) {
  pugi::xml_node n = node.xml();
  for (pugi::xml_node p = n.parent(); p && p.type() == pugi::node_element; n = p, p = p.parent()) {
    const std::string_view name = p.name();
    if (name == "DerivedField" || name == "OutputField") return p;
    if (name != "Apply" || std::string_view(p.attribute("function").value()) != "if") return {};
    pugi::xml_node condition = p.first_child();
    while (condition && condition.type() != pugi::node_element) condition = condition.next_sibling();
    if (condition == n) return {};
  }
  return {};
}

// Is `node` the expression of a DerivedField or OutputField, so that what it
// gives is that field's value (its slot), not an argument of another element?
inline bool is_slot_expression(const XmlNode& node) { return static_cast<bool>(slot_holder(node)); }

// The engine type a FieldRef's or an Apply's document constant (mapMissingTo,
// defaultValue, read in the element's own type `own`) is stored in. §3.4:
// "DerivedField dataType=X -> Cast<X>(expression)" (§2.6). Where the element
// gives the value of a DerivedField or OutputField (slot_holder) that
// declares a number or boolean type, the constant is cast to it at load:
// every reader of such a slot takes a number, so a string constant left
// uncast gives its string code (`concat` with mapMissingTo="5" in a double
// DerivedField gave 0 where JPMML 1.7.7 and the base build give 5). A nested
// element's constant goes to the Apply holding it, in the element's own type
// (§3.4). A string slot is slot_constant's case.
inline DataType constant_store(const XmlNode& node, TypeId own) {
  if (const pugi::xml_node holder = slot_holder(node))
    if (const StaticType declared = declared_type_of(XmlNode(holder)); declared && *declared != TypeId::String)
      return engine_type(*declared);
  return engine_type(own);
}

// Decided 2026-11-18 (typed-core.md §9, "after P2.1"): "A Constant of number
// or boolean type that lands in a string slot ... keeps its text as well as
// its number: string readers get the text (§3.4 Cast<string>, what base and
// JPMML give: "5", "true", "1"), numeric readers the number." The slot is a
// string (§3.4 "DerivedField dataType=X -> Cast<X>(expression)"), so the
// value is the text with its string code, as the base build stored it: every
// equality reader of the slot (a SimplePredicate or SimpleSetPredicate, a
// MapValues key, NormDiscrete, equal, notEqual, isIn) compares it as the
// string it is, and a string OutputField, concat and uppercase read the text.
// Value::numeric_text marks it, so that a numeric or boolean OutputField reads
// the number (`number`, the constant read in its own type) where the base
// build gave the string's code. Other numeric readers (an Apply argument, a
// predictor, a DerivedField of a number type over the slot) read the code as
// they do for every string value until P4.7 casts the reader.
inline ::Value string_slot_constant(const std::string& text, double number) {
  ::Value v = ::Value::string(text);
  v.mark_numeric_text();
  const double back = v.text_number();
  if (!(back == number || (std::isnan(back) && std::isnan(number))))
    throw std::logic_error("string_slot_constant: \"" + text + "\" does not read back as " + std::to_string(number));
  return v;
}

// A FieldRef's or an Apply's document constant `text` (mapMissingTo,
// defaultValue), read strictly in the element's own type `own` (§3.4: FieldRef
// "parsed as T(field)", Apply "parsed as the Apply's result type") and stored
// as constant_store says. `slot` is the engine type of the enclosing
// DerivedField or OutputField (the output_type every expression of it is
// built with). Where the slot is a string and the constant a number or
// boolean: the slot's own value (the element gives the field's value,
// slot_holder) is string_slot_constant; any other element's constant is an
// argument of the Apply holding it, so it stays in its own type (B11: "+"
// over FieldRef d mapMissingTo="5" adds 5) and carries its text for the
// string functions (concat gives "5z", as base and JPMML do).
inline ::Value slot_constant(const XmlNode& node, const std::string& what, const std::string& text, TypeId own,
                             const DataType& slot) {
  ::Value v = document_constant(node, what, text, own, constant_store(node, own));
  if (slot != DataType::DataTypeValue::STRING || own == TypeId::String) return v;
  if (is_slot_expression(node)) return string_slot_constant(text, v.as_double());
  if (v.text().empty()) v.set_text(text);
  return v;
}

// A Discretize's or MapValues' value `text` (binValue or output cell, read at
// `node`; mapMissingTo, defaultValue), read strictly in the element's type
// `type` (§3.4: "parsed as that type", "as the MapValues type"). Where the
// element gives the value of a DerivedField or OutputField (slot_holder: its
// expression, or a value argument of `if` that is), the value is cast to the
// slot's engine type `slot` at load (§3.4 "DerivedField dataType=X ->
// Cast<X>(expression)", document_constant). Any other element is an argument
// of the Apply holding it, so its values stay in the element's own type
// (§3.4: "A constant that is an argument of another function keeps its own
// type"): casting them to the enclosing field's type read a MapValues
// dataType="integer" under lessThan in a boolean OutputField as booleans and
// failed the load (design commit P2.8b1). In a string slot a number's or
// boolean's value also carries a string text for the string functions: the
// text of its Cast<string> (§3.4, §2.6), which is what P2.2 stored there for
// every value of such an element and what JPMML 1.7.7 gives
// (concat(MapValues dataType="double" "1.50", "x") is "1.5x" on base, head and
// JPMML; dataType="integer" "1" is "1x"). This differs from slot_constant,
// which keeps a FieldRef's or Apply's document text (base kept it too): each
// keeps base's text. An untyped element in a string field is a string
// (untyped_value_type), so its text is the document's ("01x").
// Conversely, a string element in a number or boolean slot every value of
// which is in the slot type's lexical space (slot_reads_values: exactly the
// elements P2.2 loaded, since it read or cast every value to the slot's type,
// and a string's cast to a number or boolean is that strict reading, §2.6
// "string -> number, boolean the strict XSD reading") also carries, for each
// value, the number P2.2 stored there (the text read in the slot's type for
// an untyped element, its Cast<slot> for a dataType="string" one), with the
// text in svalue for the string functions (P2.8b1 re-run): the engine's
// numeric and boolean readers read a string's `value`, which is its string
// code (B2, B38, P6), so without it uppercase(MapValues "1"/"2") in a double
// field gave 1/3 and sin(MapValues dataType="string" "2") sin(3), where base
// and JPMML 1.7.7 give 2 and sin(2); stringLength reads the text, 1 (base 0,
// JPMML 1). An element with a value the slot cannot read (one P2.2 refused)
// keeps every value a string with its string code, as the decision of
// 2026-11-18 (§9) keeps a number in a string slot one for the equality
// readers: Value::operator== compares `value`, so equal(MapValues "true"/"x",
// Constant "true") in a boolean field compares the strings (JPMML 1.7.7
// true|false|true), where a number for "true" against the Constant's code was
// always false. `reads_slot` is slot_reads_values(element, type, slot),
// computed once per element by the caller.
inline bool slot_reads_values(const XmlNode& element, TypeId type, const DataType& slot) {
  return type == TypeId::String && slot != DataType::DataTypeValue::STRING && !is_slot_expression(element) &&
         reads_every_value(element.xml(), type_id(slot));
}

//
// Decided 2026-11-21, (h): a string value of a Discretize or MapValues (a
// binValue, an output cell, defaultValue, mapMissingTo), or a FieldRef's or
// an `if` Apply's mapMissingTo or defaultValue, that a DerivedField declared
// categorical string can be as written (binder.h categorical_value_owner:
// the element is its expression, or a THEN or ELSE of an `if` that is, at
// any depth) is a categorical
// value of that field, which "must not have trailing blanks"
// (DataDictionary.html), and is read without them, as the values compared
// with the field are (is_categorical_string_value); the binder warns
// (W-CATEGORY-TRAILING-BLANKS).
inline std::string derived_category_text(const XmlNode& element, TypeId type, const std::string& text) {
  if (type != TypeId::String || !lexical::has_trailing_blank(text) ||
      !categorical_value_owner(element.xml()))
    return text;
  return std::string(lexical::without_trailing_blanks(text));
}

inline ::Value element_constant(const XmlNode& element, const XmlNode& node, const std::string& what,
                                const std::string& written, TypeId type, const DataType& slot, bool reads_slot) {
  const std::string text = derived_category_text(element, type, written);
  if (is_slot_expression(element)) return document_constant(node, what, text, type, slot);
  if (reads_slot) {
    ::Value n = element.exists_attribute("dataType") ? document_constant(node, what, text, type, slot)
                                                     : document_constant(node, what, text, type_id(slot), slot);
    n.set_text(text);
    return n;
  }
  ::Value v = document_constant(node, what, text, type, engine_type(type));
  if (slot == DataType::DataTypeValue::STRING && type != TypeId::String && v.text().empty())
    v.set_text(document_constant(node, what, text, type, slot).text());
  return v;
}

// An attribute of XSD type NUMBER (xs:double): NormContinuous LinearNorm
// orig/norm, MiningField lowValue/highValue. Read as a double whatever the
// enclosing type (L1, B11).
inline ::Value number_attribute(const XmlNode& node, const std::string& name) {
  return ::Value(node.required_double_attribute(name));
}

// NormContinuous@mapMissingTo and NormDiscrete@mapMissingTo: NUMBER (B11),
// a document constant of the element, stored in `slot` as slot_constant
// stores a FieldRef's. Its text in a string slot is the double's: §3.4 casts
// the number to the slot (Cast<string>), and D17 writes a number as Java text
// inside expressions, so mapMissingTo="9" is "9.0" there, as JPMML 1.7.7
// gives (the base build kept the attribute's text "9"; P2.2 before this rule
// gave no value).
inline ::Value number_constant(const XmlNode& node, const std::string& name, const DataType& slot) {
  ::Value v = number_attribute(node, name);
  if (slot != DataType::DataTypeValue::STRING) return v;
  const std::string text = java::double_text(v.as_double());
  if (is_slot_expression(node)) return string_slot_constant(text, v.as_double());
  v.set_text(text);
  return v;
}

// §2.7 / D26: "A NaN key is a load error (it can match nothing)". A key of a
// numeric field whose text is an xs:double NaN (rule 1 for float and double,
// rule 2 for integer).
inline bool is_nan_key(const std::string& text, const DataType& field_type) {
  if (field_type == DataType::DataTypeValue::STRING || field_type == DataType::DataTypeValue::BOOLEAN) return false;
  double d = 0;
  return lexical::parse_double(text, d) && std::isnan(d);
}

// ---------------------------------------------------------------- node types (P2.4)
//
// Design commit P2.4: the static type of an expression element, which the
// engine's load reads where it used to re-walk the document
// (BuiltInFunction::expression_kind, deleted): an Apply's argument and
// result types (expression/apply.h, fn/apply_node.h) and the type of
// a transformedValue's expression (output/transformedvalue.h). Load mode
// does not type expression bodies (Binder::resolve_expression_names), so the
// types are worked out on demand here by the binder's §3.4 rows, element by
// element as Binder::bind_expression gives them in report mode, with the
// binder's own scope lookup for FieldRef and its typing.h rules for Constant
// and Apply, and no diagnostics (report mode reports them):
//   Constant         its dataType (a temporal one is Double until P10); with
//                    none, the dataType of the built-in parameter it is
//                    passed to, when the pseudo-declaration gives one (S2,
//                    inherited_constant_type); else infer_constant
//                    (Transformations.html: "A Constant that consists solely
//                    of numbers will be treated as an integer, if a decimal
//                    point is present among the numbers the Constant will be
//                    treated as a double ... The presence of any non-numeric
//                    characters ... will result in the Constant being
//                    treated as a string");
//   FieldRef         T(field), the type of the binding the name refers to
//                    from the FieldRef (Binder::lookup, FieldScope.html), or
//                    of the undeclared LocalTransformations DerivedField or
//                    OutputField that shadows it and whose value the engine
//                    reads (Binder::value_type: a name already a MiningField
//                    or TransformationDictionary DerivedField, accepted with
//                    a warning),
//                    widened to the least restrictive with its mapMissingTo
//                    text's type when §3.4 rule 2 reads that text as a double
//                    (bind_fieldref);
//   NormContinuous, NormDiscrete, TextIndex
//                    double (§3.4);
//   Discretize, MapValues
//                    their dataType, else the nearest enclosing declared type
//                    (D21, typing.h untyped_value_type: a built-in
//                    parameter's type, through the functions whose result
//                    inherits its arguments' types; else the dataType of the
//                    DerivedField or OutputField the element is in, unknown
//                    in an OutputField without one, as the binder's
//                    ctx.enclosing is for a transformedValue or decision;
//                    under a function of fixed result type in a boolean
//                    field, its values' texts inferred as untyped
//                    Constants' unless every one is boolean text);
//   Apply            apply_result_type over its arguments (§4.1; `if` the
//                    common type of THEN and ELSE, D7, P2.6; a boolean and
//                    another type: string where the value is taken as a
//                    string, else unknown, P6.21 boolean_mixed_if_type); unknown for a
//                    function that is not a built-in (the engine refuses it
//                    at load);
//   anything else    unknown (Aggregate, Lag: refused at load).
// Unknown (nullopt) is a type the binder does not give either: a boolean or
// string operand of arithmetic (Q7, E-TYPE-BOOLEAN-MIXED / E-TYPE-PARAM in
// report mode, not yet load errors), a FieldRef to an OutputField without a
// dataType whose type the binder cannot infer. Each caller says what it does
// with it.

// The type the dataType attribute of `node` names (temporal: Double, as
// parse_datatype gives it), or nullopt when it has none or it is not a
// DATATYPE (the element's own reader refuses that).
inline StaticType datatype_attribute(pugi::xml_node node) {
  const pugi::xml_attribute a = node.attribute("dataType");
  if (!a) return std::nullopt;
  const auto info = parse_datatype(a.value());
  return info ? StaticType(info->type) : std::nullopt;
}

inline StaticType expression_type(pugi::xml_node node) {
  const LoadScope* scope = LoadScope::current();
  if (!scope) throw std::logic_error("expression_type outside a model load");
  const std::string_view n = node.name();
  if (n == "Constant") {
    if (node.attribute("dataType")) return datatype_attribute(node);
    const pugi::xml_node parent = node.parent();
    if (std::strcmp(parent.name(), "Apply") == 0)
      if (const StaticType inherited =
              inherited_constant_type(parent.attribute("function").value(), argument_position(node)))
        return inherited;
    switch (infer_constant(xml::text(node, xml::Blanks::Keep))) {
      case ConstantKind::Integer:
      case ConstantKind::IntegerOverflow:  // a load error of the Constant's own reader (D4)
        return TypeId::Integer;
      case ConstantKind::Double:
        return TypeId::Double;
      case ConstantKind::String:
        break;
    }
    return TypeId::String;
  }
  if (n == "FieldRef") {
    StaticType t = scope->binder().value_type(node, node.attribute("field").value());
    if (!t) return std::nullopt;
    if (const pugi::xml_attribute mm = node.attribute("mapMissingTo")) {
      types::StringPool pool;
      types::ParseContext ctx{&pool, nullptr, nullptr};
      if (read_document_text(*t, mm.value(), ctx).rule == TextRule::AsDouble)
        t = least_restrictive(t, TypeId::Double).type;
    }
    return t;
  }
  if (n == "NormContinuous" || n == "NormDiscrete" || n == "TextIndex") return TypeId::Double;
  if (n == "Discretize" || n == "MapValues") {
    if (node.attribute("dataType")) return datatype_attribute(node);
    return untyped_value_type(node, enclosing_datatype(node));
  }
  if (n == "Apply") {
    const fn::Signature* sig = fn::find(node.attribute("function").value());
    if (!sig) return std::nullopt;
    std::vector<StaticType> args;
    for (pugi::xml_node c : node.children())
      if (c.type() == pugi::node_element && std::strcmp(c.name(), "Extension") != 0) args.push_back(expression_type(c));
    const ApplyType applied = apply_result_type(*sig, args);
    // P6.21 (B73): an `if` of a boolean and a string or number branch is a
    // string where its value is taken as one (typing.h boolean_mixed_if_type).
    if (applied.boolean_mixed) return boolean_mixed_if_type(node, enclosing_datatype(node));
    return applied.type;
  }
  return std::nullopt;
}

inline StaticType expression_type(const XmlNode& node) { return expression_type(node.xml()); }

// The load error of an Apply that orders a string against a number (§2.7,
// design commit P2.7; typing.h order_mixed), raised by the Apply constructor
// (fn/apply_node.h) with the argument types expression_type gives,
// in the binder's words for E-TYPE-ORDER-MIXED (Binder::check_comparable).
// 'Apply "f" in <model>' (the TransformationDictionary when no model is above
// it), how the engine's load errors of an Apply name it.
inline std::string apply_label(const XmlNode& apply, const std::string& function) {
  const LoadScope* scope = LoadScope::current();
  const std::string model = scope ? scope->binder().scope_label(apply.xml()) : std::string();
  return "Apply \"" + function + "\" in " + (model.empty() ? std::string("the TransformationDictionary") : model);
}

inline std::string order_mixed_message(const XmlNode& apply, const std::string& function, TypeId a, TypeId b) {
  return std::string(code::kTypeOrderMixed) + ": " + apply_label(apply, function) + " orders " +
         std::string(type_name(a)) + " against " + std::string(type_name(b)) +
         " (§2.7; DataDictionary.html: \"Categorical field values can only be tested for equality\")";
}

// The load error of a built-in Apply with the wrong number of arguments
// (design commit P2.8b2; binder.h arity_fits), raised by the Apply
// constructor (fn/apply_node.h), in the binder's words for E-ARITY:
// 'E-ARITY: Apply "+" in RegressionModel ... has 1 argument; + takes 2
// (BuiltinFunctions.html)'. `n` counts the element children after
// Extension* (pmml-4-4.xsd Apply; B25).
inline std::string arity_message(const XmlNode& apply, const fn::Signature& sig, std::size_t n) {
  return std::string(code::kArity) + ": " + apply_label(apply, std::string(sig.name)) + " " + arity_mismatch(sig, n);
}

// The load error of an `if` whose condition has a static type other than
// boolean (design item P4.3c, B53), raised by the Apply constructor
// (fn/apply_node.h), in the binder's words for E-TYPE-BOOLEAN-MIXED
// (Binder::check_param, fn::Param::Boolean). BuiltinFunctions.html declares
// the condition `<ParameterField name="x" dataType="boolean"/>`; Functions.html:
// "boolean dataTypes can not be mixed with other types", and "If the dataType
// for the ParameterField is more restrictive than the expression dataType,
// the PMML document is not valid" (boolean is outside the cast list "string
// double float integer"; Q7). An untyped condition (a Constant, a MapValues or
// Discretize without dataType) is typed by S2 and D21 before this check: it is
// boolean when its text is boolean text.
inline std::string if_condition_message(const XmlNode& apply, TypeId condition) {
  return std::string(code::kTypeBooleanMixed) + ": " + apply_label(apply, "if") + ": argument 1 of if is " +
         std::string(type_name(condition)) +
         ", where the parameter is declared boolean (BuiltinFunctions.html: <ParameterField name=\"x\" "
         "dataType=\"boolean\"/>; Functions.html: boolean \"can not be mixed with other types\", Q7)";
}

}  // namespace cpmml::bind

#endif  // CPMML_BIND_LOAD_SCOPE_H
