
/*******************************************************************************
 * Copyright 2019 AMADEUS. All rights reserved.
 * Author: Paolo Iannino
 *******************************************************************************/

#ifndef CPMML_MODEL_H
#define CPMML_MODEL_H

#include <algorithm>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "bind/load_scope.h"
#include "dagbuilder.h"
#include "fn/cast.h"
#include "miningfunction.h"
#include "miningschema.h"
#include "output/outputdictionary.h"
#include "output/residual.h"
#include "target.h"
#include "transformationdictionary.h"

/**
 * @class InternalModel
 *
 * Abstract class representing a <a
 * href="http://dmg.org/pmml/v4-4/GeneralStructure.html#xsdGroup_MODEL-ELEMENT">PMML
 * MODEL-ELEMENT</a>.
 *
 * Implementations of this class are the central element of cPMML and they are
 * the ones actually producing the scoring.
 *
 * It contains:
 * - MiningSchema
 * - LocalTransformations
 * - Target
 * - Output
 *
 * Through the method validate, the presence of all fields needed by the model
 * is checked. This includes DerivedFields obtained through
 * TransformationDictionary and also LocalTransformations.
 */
class InternalModel {
 public:
  std::shared_ptr<Indexer> indexer;
  // The document's strings (§2.3): each scoring entry point scores in a
  // StringScope of them.
  std::shared_ptr<cpmml::DocumentStrings> strings;
  MiningFunction mining_function;
  MiningSchema mining_schema;
  MiningField target_field;
  TransformationDictionary transformation_dictionary;
  bool has_local_transformations = false;
  Target target;
  OutputDictionary output;
  Sample base_sample;
  std::vector<std::string> derivedfields_dag;
  // The names this model's own LocalTransformations define.
  std::unordered_set<std::string> local_derivedfields;
  // The DerivedFields this model evaluates itself when it runs as a Segment,
  // in dependency order: its own LocalTransformations, and any field of its
  // derivedfields_dag that the enclosing MiningModel does not evaluate. Set by
  // scope_under(); empty for a top-level model, which evaluates its whole
  // derivedfields_dag in score().
  std::vector<std::string> segment_dag;
  // The slots of the inputs this segment reads again without their trailing
  // blanks (P6.6b, scope_under); empty for a top-level model.
  std::vector<size_t> segment_blanks;

  // How the predicted value is written (utils/java_format.h), fixed at load by
  // the target field. A regression prediction is a number of the target's
  // dataType: Double.toString for double ("1.5"), Float.toString for float,
  // "7" for integer. A classification prediction of a non-string target is a
  // label written as JPMML writes that type: "1.0" for the class value="1" of
  // a double target, "true" for value="1" of a boolean one. String targets,
  // clustering and association results are text and stay as they are.
  enum class Shown : unsigned char { AS_IS, NUMBER, LABEL };
  Shown shown = Shown::AS_IS;
  java::Kind shown_kind = java::Kind::DOUBLE;
  // The target cast of a regression's prediction (cast_target): a double
  // to an integer, boolean or float target; Op::None for every other target.
  cpmml::fn::DeclaredCast target_cast;

  InternalModel() = default;

  // There was a second constructor here taking no TransformationDictionary. It
  // left base_sample empty and derivedfields_dag unbuilt, so any model built
  // through it would have indexed out of bounds on the first score. Nothing
  // reached it — only TreeModel's and RegressionModel's own uncalled overloads
  // did, and those are gone too. Deleted rather than repaired: a second way to
  // half-construct a model is not worth keeping for a caller that never came.

  InternalModel(const XmlNode& node, const DataDictionary& data_dictionary,
                const TransformationDictionary& transformation_dictionary, const std::shared_ptr<Indexer>& indexer)
      : indexer(indexer),
        strings(cpmml::StringScope::loading()),
        mining_function(MiningFunction::read(node)),
        mining_schema(MiningSchema(node.get_child("MiningSchema"), data_dictionary)),
        target_field(get_target(mining_function, mining_schema, indexer)),
        transformation_dictionary(transformation_dictionary),
        has_local_transformations(add_local_transformations(node, this->transformation_dictionary, indexer)),
        target(get_target(node, mining_schema, this->transformation_dictionary, mining_function)),
        output(get_output(node, indexer, target_field.name, mining_function)),
        base_sample(create_basesample(indexer)),
        derivedfields_dag(DagBuilder::build(mining_schema, this->transformation_dictionary, node.xml())),
        local_derivedfields(get_local_derivedfields(node)),
        is_scorable(check_scorable(node)) {
    // P6.22, (10m): the orderings, in the TD DerivedFields this model
    // evaluates (its DAG), of a field this model reads as categorical
    // (bind::check_td_orderings_in).
    cpmml::bind::check_td_orderings_in(node, derivedfields_dag, this->transformation_dictionary.local_fields());
    set_shown();
    reads_actual_target = declares_residual();
  }

  void set_shown() { shown_of(mining_function, target_field.datatype, shown, shown_kind, target_cast); }

  // How the prediction of a target of dataType `datatype` is written (set_shown;
  // P6.46: a NeuralNetwork's other targets too).
  static void shown_of(const MiningFunction& mining_function, const DataType& datatype, Shown& shown,
                       java::Kind& shown_kind, cpmml::fn::DeclaredCast& target_cast) {
    shown_kind = java_kind(datatype);
    const bool text = datatype.value == DataType::DataTypeValue::STRING;
    // A double target is rewritten too: most models already compute a double
    // and write it with Double.toString, but a TreeModel's prediction is the
    // Node@score text, which is "10" or "1e7" in the document and 10.0 or
    // 1.0E7 to JPMML.
    if (mining_function.value == MiningFunction::MiningFunctionType::REGRESSION && !text) {
      shown = Shown::NUMBER;
      const auto to = cpmml::bind::type_id(datatype);
      if (to == cpmml::bind::TypeId::Integer || to == cpmml::bind::TypeId::Boolean || to == cpmml::bind::TypeId::Float)
        target_cast = cpmml::fn::DeclaredCast(cpmml::bind::TypeId::Double, to);
    } else if (mining_function.value == MiningFunction::MiningFunctionType::CLASSIFICATION && !text)
      shown = Shown::LABEL;
    else
      shown = Shown::AS_IS;
  }

  // The class `label` of a non-string target as JPMML writes it; `label`
  // itself when it is not a value of the target's type. A model names its
  // classes with a handful of texts, so the answer is remembered per thread
  // (it depends on the text and shown_kind only): rewriting "1" as "1.0" on
  // every record cost AuditBinaryReg 15% before.
  inline const std::string& label_text(const std::string& label) const { return label_text_as(label, shown_kind); }

  // The same for a target written as `shown_kind` (P6.46: a NeuralNetwork's
  // other targets).
  static inline const std::string& label_text_as(const std::string& label, const java::Kind shown_kind) {
    thread_local std::unordered_map<std::string, std::string> known[4];
    auto& cache = known[static_cast<size_t>(shown_kind)];
    const auto it = cache.find(label);
    if (it != cache.end()) return it->second;
    if (cache.size() > 4096) cache.clear();  // labels are few; this bounds a pathological model
    return cache.emplace(label, compute_label_text(label, shown_kind)).first->second;
  }

  static inline std::string compute_label_text(const std::string& label, const java::Kind shown_kind) {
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

  // "0", or an optional '-' and digits without a leading zero: Long.toString
  // of itself.
  static bool is_long_text(const std::string& text) {
    size_t i = !text.empty() && text[0] == '-' ? 1 : 0;
    if (i >= text.size() || (text[i] == '0' && (text.size() > i + 1 || i == 1))) return false;
    if (text.size() - i > 18) return false;
    for (; i < text.size(); i++)
      if (text[i] < '0' || text[i] > '9') return false;
    return true;
  }

  // The prediction `score`, after the Target, written as `shown` says. A
  // displayValue is text and is left alone: the score is a displayValue when
  // the Target set raw_score to something else.
  inline void present(InternalScore& score) const {
    present_as(score, shown, shown_kind, target_cast, target_field.name);
  }

  // The same for a target written as `shown`, `shown_kind`, cast by
  // `target_cast`, named `name` (P6.46: a NeuralNetwork's other targets).
  static inline void present_as(InternalScore& score, const Shown shown, const java::Kind shown_kind,
                                const cpmml::fn::DeclaredCast& target_cast, const std::string& name) {
    if (shown == Shown::AS_IS || score.empty) return;
    if (shown == Shown::NUMBER) {
      if (!score.double_score) return;  // not a number: nothing to rewrite
      cast_target_as(*score.double_score, target_cast, name);
      score.score = java::text({*score.double_score, shown_kind});
      return;
    }
    if (score.raw_score.empty() || score.raw_score == score.score) {
      // P6.37 (D83): the number of the class is the class's value, so a
      // class -0 is +0 there too, as label_text writes it (a numeric
      // predictedValue reads it). A displayValue's number is left alone.
      if (score.double_score && *score.double_score == 0) score.double_score = 0.0;
      score.score = label_text_as(score.score, shown_kind);
      if (!score.raw_score.empty()) score.raw_score = score.score;
    } else {
      score.raw_score = label_text_as(score.raw_score, shown_kind);  // score is a displayValue
    }
    // Rename the classes of the distribution in place: the nodes are moved,
    // not reallocated. Two spellings of one class ("1", "1.0") add up.
    using Node = std::unordered_map<std::string, double>::node_type;
    auto& probabilities = score.probabilities;
    std::array<Node, 8> few;
    std::vector<Node> many;
    size_t renamed = 0;
    for (auto it = probabilities.begin(); it != probabilities.end();) {
      const auto next = std::next(it);
      const std::string& shown_label = label_text_as(it->first, shown_kind);
      if (shown_label != it->first) {
        Node node = probabilities.extract(it);
        node.key() = shown_label;
        if (renamed < few.size())
          few[renamed] = std::move(node);
        else
          many.push_back(std::move(node));
        renamed++;
      }
      it = next;
    }
    const auto put_back = [&probabilities](Node& node) {
      auto inserted = probabilities.insert(std::move(node));
      if (!inserted.inserted) inserted.position->second += inserted.node.mapped();
    };
    for (size_t i = 0; i < std::min(renamed, few.size()); i++) put_back(few[i]);
    for (auto& node : many) put_back(node);
  }

  // The Target, then the text of the prediction (present).
  inline void finish(InternalScore& score, const bool display = true) const {
    target(score, display);
    present(score);
  }

  // §5.1 (design commit P4.7, B24): the target cast, "result.predicted =
  // cast_to(binding.target.type, result.predicted, ctx); // integer target:
  // §2.6, Q2, B24", after the Target ("they must be applied in sequence,
  // which is: min and max, rescaleFactor, rescaleConstant, castInteger",
  // Targets.html). A regression predicts a number of the target's dataType
  // (DataDictionary.html: "The dataType reuses names and semantics of atomic
  // types in XML Schema"): for an integer target the value if it is
  // integral and within int64 (§2.6, as an integer DerivedField), for a
  // boolean one 1 or 0 (D14); any other prediction is an invalid result for
  // the record (Q2, decided (b)), as JPMML 1.7.7's TypeCheckException
  // "Expected integer value, got double value". Targets.html: "If a
  // regression model should predict integers, use the attribute castInteger
  // to control how decimal places should be handled". cPMML returned the
  // double (3.5 for an integer target) before. A float target's prediction
  // is the double rounded to the nearest float (§2.6 "double -> float: IEEE
  // round to nearest; overflow -> ±INF, underflow -> 0"; P6.2, B5: JPMML
  // 1.7.7 gives 0.10000000149011612 for a double OutputField over the float
  // prediction 0.1, Infinity for 1e300), which always has a value; a double
  // target is not cast.
  inline void cast_target(double& value) const { cast_target_as(value, target_cast, target_field.name); }

  // The same for the target `name` and its cast (P6.46).
  static inline void cast_target_as(double& value, const cpmml::fn::DeclaredCast& target_cast,
                                    const std::string& name) {
    if (target_cast.op == cpmml::fn::DeclaredCast::Op::None) return;
    if (!target_cast.apply_number(value)) raise_target_invalid(value, target_cast, name);
  }

  [[noreturn]] [[gnu::cold]] [[gnu::noinline]] static void raise_target_invalid(
      double value, const cpmml::fn::DeclaredCast& target_cast, const std::string& name) {
    throw cpmml::InvalidValueException("target \"" + name + "\": the predicted " + target_cast.failure(value).substr(4));
  }

  // The same for a prediction carried as text (predict_raw). A label is
  // rewritten before the Target, which matches classes by value and may
  // rename it to a displayValue; a number after it, as the Target rescales
  // the number.
  inline std::string finish(const std::string& predicted, const bool display = true) const {
    switch (shown) {
      case Shown::LABEL: {
        const std::string shown_text = target(predicted.empty() ? predicted : label_text(predicted), display);
        // A prior (no prediction) is the document's text: rewrite it too
        // unless it is a displayValue.
        if (predicted.empty() && !shown_text.empty() && !target.is_display_value(shown_text, display))
          return label_text(shown_text);
        return shown_text;
      }
      case Shown::NUMBER: {
        const std::string number = target(predicted, display);
        double value = 0;
        if (number.empty() || !java::parse(number, value)) return number;
        cast_target(value);
        return java::text({value, shown_kind});
      }
      case Shown::AS_IS:
        break;
    }
    return target(predicted, display);
  }

  // The OutputField that names the model's prediction: its first
  // predictedValue or predictedDisplayValue OutputField of the model's
  // target, else its first OutputField of that target, else the target's
  // name. A field of another target (P6.48, OutputField::target_position)
  // names that target's prediction, never the model's.
  std::string output_name() const {
    if (!output.empty) {
      if (const OutputField* of = first_prediction_field()) return of->name;
      for (const auto& of : output.raw_outputfields)
        if (of.target_position == 0) return of.name;
    }
    return target_field.name;
  }

  // The first predictedValue or predictedDisplayValue OutputField of the
  // model's target, or nullptr.
  const OutputField* first_prediction_field() const {
    for (const auto& of : output.raw_outputfields) {
      const auto t = of.expression_type.value;
      if (of.target_position == 0 && (t == OutputExpressionType::OutputExpressionTypeValue::PREDICTED_VALUE ||
                                       t == OutputExpressionType::OutputExpressionTypeValue::PREDICTED_DISPLAY_VALUE))
        return &of;
    }
    return nullptr;
  }

  // Every OutputField the document declares, in document order. Callers need
  // this to tell "the model produced no value for that field" apart from "that
  // field is not one of this model's outputs" -- num_outputs/str_outputs only
  // carry what was actually produced, so a silently missing output is otherwise
  // indistinguishable from a correct one.
  inline std::vector<std::string> output_names() const {
    std::vector<std::string> names;
    if (output.empty) return names;
    names.reserve(output.raw_outputfields.size());
    for (const auto& of : output.raw_outputfields) names.push_back(of.name);
    return names;
  }

  // Virtual (P6.33): a model that cannot score a record whose inputs are
  // valid (a NearestNeighborModel with a training instance invalid under
  // returnInvalid, D65) answers false, also as a segment of a MiningModel or
  // the inner model of an AnomalyDetectionModel.
  virtual bool validate(const std::unordered_map<std::string, std::string>& sample) const {
    const cpmml::StringScope strings_scope(cpmml::StringScope::Scoring{}, *strings);
    Sample internal_sample = base_sample;
    const MiningField* invalid = mining_schema.prepare(internal_sample, sample);
    if (!transformation_dictionary.empty)
      for (const auto& derivedfield_name : derivedfields_dag)
        transformation_dictionary[derivedfield_name].prepare(internal_sample);

    return invalid == nullptr;
  }

  // ---- this model as a Segment ---------------------------------------------
  //
  // A segment model's LocalTransformations are evaluated as when the model is
  // scored on its own, and stay local to it, as in JPMML 1.7.7: a sibling
  // segment, a later modelChain segment, or the enclosing MiningModel's
  // OutputFields do not see them. The enclosing MiningModel has already
  // evaluated its own derivedfields_dag (in score(), or as a segment itself),
  // so a segment evaluates only what that leaves out: its own
  // LocalTransformations (which may shadow an outer field of the same name)
  // and an outer field whose inputs only this model's MiningSchema provides.
  // These used to be evaluated only for the first segment a modelChain ran,
  // and there on the shared sample, so every other segment read its own
  // LocalTransformations as missing (no prediction), and later modelChain
  // segments read the first one's.
  //
  // Design item P6.6b: a segment MiningField that makes its field a
  // categorical string where the enclosing model's (`parent_schema`) does not
  // reads its input without trailing blanks (DataDictionary.html: "Trailing
  // blanks in categorical input values are not significant"; MiningSchema.html,
  // optype: "The attribute value overrides the corresponding value in the
  // DataField"), as a top-level MiningField does in MiningSchema::prepare
  // (P6.6): segment_blanks lists those slots, read again on the segment's
  // copy, and every DerivedField whose value depends on one of them is
  // evaluated again in the segment (FieldScope.html: TransformationDictionary
  // DerivedFields instantiated inside a model element "can only reference:
  // MiningFields from the MiningSchema of that model element"), the copy of
  // it this model built in its own view among them
  // (TransformationDictionary::read_categories_in).
  //
  // Design item P6.41 (B83): a segment MiningField of a DataField with a
  // treatment of its own (MiningField::treats_enclosing_value) applies it to
  // the enclosing value (a step, ensemblemodel/segment_scope.h), so every
  // TransformationDictionary DerivedField whose value depends on it is
  // evaluated again in the segment too ("DerivedFields from the
  // TransformationDictionary can only reference: MiningFields from the
  // MiningSchema of that model element"); a LocalTransformations DerivedField
  // of an enclosing model is that model's field and is not (`treated`).
  void scope_under(const std::vector<std::string>& parent_dag, const MiningSchema& parent_schema) {
    segment_blanks.clear();
    std::unordered_set<std::string> reread;   // the fields read again, and what depends on them
    std::unordered_set<std::string> treated;  // the fields this segment treats, and what depends on them
    for (const auto& mf : mining_schema.miningfields) {
      const auto usage = mf.field_usage_type.value;
      if (usage != FieldUsageType::FieldUsageTypeValue::TARGET && usage != FieldUsageType::FieldUsageTypeValue::GROUP &&
          mf.treats_enclosing_value())
        treated.insert(mf.name);
      if (!mf.reads_categories() || usage == FieldUsageType::FieldUsageTypeValue::TARGET) continue;
      if (parent_schema.contains(mf.name) && parent_schema[mf.name].reads_categories()) continue;
      segment_blanks.push_back(mf.index);
      reread.insert(mf.name);
    }
    const std::unordered_set<std::string> evaluated(parent_dag.cbegin(), parent_dag.cend());
    segment_dag.clear();
    for (const auto& name : derivedfields_dag) {
      bool depends = false;
      if (!reread.empty())
        for (const auto& input : transformation_dictionary[name].expression->inputs)
          if (reread.count(input)) depends = true;
      if (depends) reread.insert(name);
      bool own = false;
      if (!treated.empty() &&
          (local_derivedfields.count(name) || !transformation_dictionary.local_fields().count(name))) {
        for (const auto& input : transformation_dictionary[name].expression->inputs)
          if (treated.count(input)) own = true;
        if (own) treated.insert(name);
      }
      if (depends || own || local_derivedfields.count(name) || !evaluated.count(name)) segment_dag.push_back(name);
    }
    // An empty name first marks the inputs to read again (in_segment_scope,
    // ChainScope), so that a segment without them takes the path it took
    // before P6.6b, one test per segment and record.
    if (!segment_blanks.empty()) segment_dag.insert(segment_dag.begin(), std::string());
  }

  // Runs f on the sample as this segment sees it. A model with nothing to
  // evaluate reads the enclosing sample directly; otherwise on a private copy,
  // so that segments scored in parallel (MULTITHREADING) never share one.
  // `actual`: f evaluates this model's OutputFields (Segment::result), so a
  // model that reads its actual target value (segment_actual) has it written
  // first (write_actual, P6.27). A model whose own segments read it
  // (segment_actual_inner: a nested MiningModel, a modelChain whose steps
  // declare a residual) has it written on every path, OutputFields or not.
  template <class F>
  inline auto in_segment_scope(const Sample& sample, F&& f, const bool actual = false) const {
    const bool with_actual = segment_actual_inner || (actual && segment_actual);
    if (segment_dag.empty() && !with_actual) return f(sample);
    Sample local = sample;
    if (with_actual) [[unlikely]]
      write_actual(local, sample);
    auto it = segment_dag.cbegin();
    if (it != segment_dag.cend() && it->empty()) [[unlikely]] {
      read_segment_blanks(local);
      ++it;
    }
    for (; it != segment_dag.cend(); ++it) transformation_dictionary[*it].prepare(local);
    return f(static_cast<const Sample&>(local));
  }

  // The inputs of segment_blanks without their trailing XML blanks (P6.6b,
  // scope_under; the blank set is P6.6's, MiningField::input_text).
  // Out of line: no document in the benchmark has such a segment, and the
  // scoring path of every segment inlines in_segment_scope.
  [[gnu::noinline]] void read_segment_blanks(Sample& sample) const {
    for (const size_t index : segment_blanks) {
      const Value& v = sample[index].value;
      if (!v.is_string()) continue;
      const std::string_view text = v.text();
      const std::string_view kept = lexical::without_trailing_blanks(text);
      if (kept.size() != text.size()) sample.change_value(index, Value::string(kept));
    }
  }

  // The same for a modelChain step, which writes its target and OutputFields
  // into the chain's sample: segment_dag is evaluated in place and the
  // previous values put back when the step ends, so only what the step writes
  // outlives it.
  //
  // `outer` is the chain's own sample, as the enclosing MiningModel gave it:
  // the step's actual target value (write_actual) is read there, not in the
  // chain's sample, where an earlier step may have written its prediction in
  // the target's slot (augment).
  class ChainScope {
   public:
    ChainScope(const InternalModel& model, Sample& sample, const Sample& outer) : model(model), sample(sample) {
      saved.reserve(model.segment_blanks.size() + model.segment_dag.size() + 1);
      if (model.segment_actual) {
        saved.emplace_back(model.actual_index, sample[model.actual_index].value);
        model.write_actual(sample, outer);
      }
      for (const size_t index : model.segment_blanks) saved.emplace_back(index, sample[index].value);
      if (!model.segment_blanks.empty()) model.read_segment_blanks(sample);
      for (const auto& name : model.segment_dag) {
        if (name.empty()) continue;  // the segment_blanks marker (scope_under)
        const DerivedField& field = model.transformation_dictionary[name];
        saved.emplace_back(field.index, sample[field.index].value);
        field.prepare(sample);
      }
    }
    ~ChainScope() {
      for (auto it = saved.rbegin(); it != saved.rend(); ++it)
        if (!model.writes(it->first)) sample.change_value(it->first, it->second);
    }
    ChainScope(const ChainScope&) = delete;
    ChainScope& operator=(const ChainScope&) = delete;

   private:
    const InternalModel& model;
    Sample& sample;
    std::vector<std::pair<size_t, Value>> saved;
  };

  // Whether a modelChain step writes the sample slot: its target or one of its
  // OutputFields.
  inline bool writes(const size_t index) const {
    if (index == indexer->get_index(target_field.name)) return true;
    for (const auto& of : output.dag)
      if (of.index == index) return true;
    return false;
  }

  // Model-chain steps. Each returns whether the model made a prediction, after
  // its own Targets: a step with no prediction of its own but a
  // priorProbability or defaultValue predicts that, as a standalone model does.
  // One that still has none leaves its target missing and writes no
  // OutputField, so the segments after it see missing inputs, rather than
  // converting "" to a number and throwing. The value written for the next
  // steps is the raw class, not its displayValue, as in JPMML 1.7.7.
  inline bool augment(Sample& sample, const Sample& outer) const {
    ChainScope scope(*this, sample, outer);
    std::unique_ptr<InternalScore> score = score_raw(sample);
    finish(*score, false);
    if (score->empty) {
      sample.change_value(indexer->get_index(target_field.name), Value());
      return false;
    }
    // A number goes in as the number: its text may be Java's "Infinity",
    // which the document reader refuses.
    const bool numeric = target_field.datatype.value != DataType::DataTypeValue::STRING &&
                         target_field.datatype.value != DataType::DataTypeValue::BOOLEAN &&
                         score->double_score.has_value();
    sample.change_value(indexer->get_index(target_field.name),
                        numeric ? Value(*score->double_score) : Value::document(score->score, target_field.datatype));
    _write_outputs_to_sample(sample, *score);
    return true;
  };

  // The final step: its score is the MiningModel's, by raw class like any
  // segment's, so that only the MiningModel's own Targets name it. This step's
  // displayValue showed through as the MiningModel's prediction and
  // predictedDisplayValue ("HIGH" where JPMML 1.7.7 gives "hi"), and kept the
  // MiningModel's own displayValue from applying.
  inline std::unique_ptr<InternalScore> augment_last(Sample& sample, const Sample& outer) const {
    ChainScope scope(*this, sample, outer);
    std::unique_ptr<InternalScore> score = score_raw(sample);
    finish(*score, false);
    add_outputs(sample, *score);

    return score;
  };

  // This model's OutputFields, as a segment, for `score`, which names the raw
  // class (target(..., false)). A predictedDisplayValue OutputField reports the
  // class's displayValue from this model's Targets, as when the model is scored
  // on its own: JPMML 1.7.7 does so for selectFirst, selectAll and modelChain
  // segments, while the MiningModel's prediction stays the raw class.
  inline void add_outputs(const Sample& sample, InternalScore& score) const {
    const std::unique_ptr<InternalScore> shown = displayed(score);
    output.add_output(sample, score, shown.get());
  }

  // `score`, a raw-class prediction, named by its displayValue; nullptr when no
  // TargetValue renames it. What a predictedDisplayValue OutputField reads.
  inline std::unique_ptr<InternalScore> displayed(const InternalScore& score) const {
    if (score.empty) return nullptr;
    const TargetValue* shown = target.display_of(score.score);
    if (shown == nullptr) return nullptr;
    auto result = std::make_unique<InternalScore>(shown->display_value);
    result->raw_score = score.score;
    return result;
  }

  // Write each OutputField value into the sample so downstream chain segments
  // can read them.  Probability-type OutputFields require the InternalScore
  // (which has score.probabilities); PredictedValue-type OutputFields read
  // from the sample directly via eval().
  inline void _write_outputs_to_sample(Sample& sample, const InternalScore& score) const {
    const std::unique_ptr<InternalScore> shown = displayed(score);
    for (const auto& of : output.dag) {
      if (of.target_position != 0) {
        // P6.48: another target's field, from that target's prediction
        // only (its slot may hold that target's actual value); none when
        // the model gives none.
        // P6.46: the value OutputField::add_output gives the field (one
        // reading: a string field over a number, the cast), so the next
        // steps read what the Output reports.
        const InternalScore* own = score.target_score(of.target_position);
        if (own == nullptr || own->empty) continue;
        InternalScore unused;
        const Value value = of.add_output_of(sample, *own, unused);
        if (value.is_missing()) continue;
        if (of.datatype.value == DataType::DataTypeValue::STRING)
          sample.change_value_if_missing(of.index, value);
        else
          sample.change_value(of.index, value);
        continue;
      }
      if (shown &&
          of.expression_type.value == OutputExpressionType::OutputExpressionTypeValue::PREDICTED_DISPLAY_VALUE) {
        // The displayValue, which the next steps read as the field's value
        // (JPMML 1.7.7), not the raw class in the target slot.
        if (of.datatype.value == DataType::DataTypeValue::STRING)
          sample.change_value_if_missing(of.index, Value::document(shown->score, of.datatype));
        else if (shown->double_score)
          sample.change_value(of.index, Value(*shown->double_score));
        continue;
      }
      if (of.datatype.value == DataType::DataTypeValue::STRING) {
        sample.change_value_if_missing(of.index, of.expression->eval(sample));
      } else {
        // Prefer the sample-derived value: for predictedValue-type outputs it
        // carries the post-Target (rescaled) prediction written by augment().
        // The score is post-Target too, so probabilities include the priors.
        const Value sv = of.expression->eval(sample);
        if (!sv.is_missing()) {
          sample.change_value(of.index, sv);
        } else {
          if (const std::optional<double> v = of.expression->eval_double(sample, score))
            sample.change_value(of.index, Value(*v));
        }
      }
    }
  };

  inline std::unique_ptr<InternalScore> score(const std::unordered_map<std::string, std::string>& sample) const {
    if (!is_scorable)
      throw cpmml::EvaluationException("The model is defined as non-scorable (isScorable=false)");
    const cpmml::StringScope strings_scope(cpmml::StringScope::Scoring{}, *strings);
    Sample internal_sample = base_sample;
    const MiningField* invalid = mining_schema.prepare(internal_sample, sample);
    if (!transformation_dictionary.empty)
      for (const auto& derivedfield_name : derivedfields_dag)
        transformation_dictionary[derivedfield_name].prepare(internal_sample);

    if (invalid) invalid_input(*invalid, sample);

    // Load actual target value if provided in the raw input (needed for
    // feature="residual" output computation).  MiningSchema::prepare skips the
    // target field, so we have to do this separately.
    if (!mining_schema.target.empty) {
      auto it = sample.find(mining_schema.target.name);
      const MiningField& actual_field = mining_schema.target;
      Value& actual = internal_sample[mining_schema.target_index].value;
      if (reads_actual_target) {
        // The actual value is an input of the model like any other, and goes
        // through the target MiningField's treatments as MiningSchema::prepare
        // applies them to the other fields, by the same code
        // (MiningSchema::prepare_field; P6.18, B70). MiningSchema.html: "All
        // data entering a model must pass through the MiningSchema", whose
        // MiningFields "define the usage of each field (active,
        // supplementary, target, ...) as well as policies for treating
        // missing, invalid or outlier values"; the target MiningField "is
        // necessary when: ... The model needs to compute residual values as
        // one of the outputs". So:
        //  - an absent actual value or a DataDictionary missing marker of the
        //    target (by text, `?`, or by value in the target's type, `-999.0`
        //    for -999; P6.13, B63) is missing and takes missingValueReplacement
        //    ("If this attribute is specified then a missing input value is
        //    automatically replaced by the given value. That is, the model
        //    itself works as if the given value was found in the original
        //    input"), else stays missing and the residual has none;
        //  - text that is no value of the target's dataType ("" included for
        //    a non-string target, P6.8, B37) and a value outside the target's
        //    Values or Intervals is an invalid value and takes
        //    invalidValueTreatment ("This field specifies how invalid input
        //    values are handled"): asMissing, asValue and asIs as for an
        //    input; under returnInvalid, explicit or by default, the record
        //    fails;
        //  - a valid value takes the outlier treatment ("Outliers are valid
        //    numeric values which are either greater than the specified
        //    highValue or less than the specified lowValue").
        // A categorical string's trailing blanks are dropped first (P6.6), so
        // an actual value of blanks only is the empty string. JPMML 1.7.7
        // agrees on every case but a missing actual value without a
        // replacement, which fails its record (MissingFieldValueException).
        if (MiningSchema::prepare_field(actual_field, actual, it != sample.end() ? &it->second : nullptr))
          invalid_input(actual_field, sample);
        // The same value for the segments that read it (P6.27, B82).
        if (actual_index != NO_SLOT) internal_sample.change_value(actual_index, actual);
      } else if (it != sample.end()) {
        // Only feature="residual" reads the actual value, so as in JPMML
        // 1.7.7 a model that declares none does not judge the column (no
        // treatment, no record failure): the slot keeps what it was given
        // before P6.18, the value read in the target's type, and no value for
        // a marker or for text that is no value of that type.
        const std::string_view actual_text = actual_field.input_text(it->second);
        if (!actual_field.is_missing_marker(actual_text) &&
            (actual_field.parse_input(actual_text, actual) != MiningField::InputStatus::VALID ||
             actual_field.is_missing_value(actual)))
          actual = Value();
      }
    }

    // Design item P6.46: the actual value of each other target a residual
    // OutputField reads (other_actuals, a NeuralNetwork's), through its
    // target MiningField's treatments as the model target's above.
    for (const MiningField& field : other_actuals) {
      const auto it = sample.find(field.name);
      if (MiningSchema::prepare_field(field, internal_sample[field.index].value,
                                      it != sample.end() ? &it->second : nullptr))
        invalid_input(field, sample);
    }

    std::unique_ptr<InternalScore> score = score_raw(internal_sample);
    finish(*score);
    output.add_output(internal_sample, *score);

    return score;
  };

  using FieldValue = std::variant<std::string, std::vector<std::string>>;

  // Variant-aware score: default flattens to string map.
  // AssociationModel overrides to extract collection inputs.
  virtual inline std::unique_ptr<InternalScore> score(
      const std::unordered_map<std::string, FieldValue>& sample) const {
    std::unordered_map<std::string, std::string> flat;
    for (const auto& [k, v] : sample) {
      if (std::holds_alternative<std::string>(v))
        flat[k] = std::get<std::string>(v);
    }
    return score(flat);
  }

  virtual std::unique_ptr<InternalScore> score_raw(const Sample& sample) const = 0;

  // Whether this model, or a model nested in it, fails every record it
  // scores: a NearestNeighborModel training instance invalid under
  // returnInvalid (D65). EnsembleModel::validate asks it of its segments
  // (P6.33).
  virtual bool has_invalid_training() const { return false; }

  inline std::string predict(const std::unordered_map<std::string, std::string>& sample) const {
    const cpmml::StringScope strings_scope(cpmml::StringScope::Scoring{}, *strings);
    Sample internal_sample = base_sample;
    const MiningField* invalid = mining_schema.prepare(internal_sample, sample);
    if (!transformation_dictionary.empty)
      for (const auto& derivedfield_name : derivedfields_dag)
        transformation_dictionary[derivedfield_name].prepare(internal_sample);

    if (invalid) invalid_input(*invalid, sample);

    return finish(predict_raw(internal_sample));
  };

  // B45: the error names the field and its input (it used to print the whole
  // record as "Sample: {...}didn't pass input validation"), as
  // MiningField::handle_invalid does for returnInvalid. `field` is the one
  // MiningSchema::prepare found invalid under the default returnInvalid
  // (P6.14). Out of line and cold, so a valid record costs nothing here.
  [[noreturn]] [[gnu::cold]] [[gnu::noinline]] static void invalid_input(
      const MiningField& field, const std::unordered_map<std::string, std::string>& sample) {
    const auto it = sample.find(field.name);
    throw cpmml::InvalidValueException("Invalid value for field: " + field.name +
                                       (it == sample.end() ? std::string() : " (input \"" + it->second + "\")"));
  }

  static inline Target get_target(const XmlNode& node, const MiningSchema& mining_schema,
                                  const TransformationDictionary& transformation_dictionary,
                                  const MiningFunction& mining_function) {
    if (node.exists_child("Targets")) {
      // Design item P6.40 (B110; decision (14w)): one Target per field. The
      // engine reads the first Target, so a second Target of the same field
      // (Target@field, absent naming the model's target) was dropped,
      // silently, with its priors, defaultValue and rescaling. Targets.html:
      // "The same field can have different target specifications in
      // different models", one in each; a load error (JPMML 1.7.7 refuses it
      // too: "Element Target is not valid").
      // A Target without field names the model's target MiningField when
      // that is a DataField (MiningSchema::target), as at P6.40: a segment
      // whose target is a DerivedField d of its MiningModel keeps loading
      // with <Target field="d"/><Target/> (it loaded on base 8ebfbc8; the
      // first applies, applied_target, and the binder warns the other is
      // not applied, W-TARGET-IGNORED). P6.42 As built, choice (e).
      // With two or more target MiningFields a Target without field is not
      // counted as naming any of them here (P6.42 redo, choice (f)): base
      // 8ebfbc8 read it as naming MiningSchema::target, then a hash-order
      // choice among them, so <Target/><Target field="y1"/> with target
      // MiningFields y1 and y2 loaded or failed by that order; counting it
      // as neither keeps loading every such document that loaded on base
      // (the first applies, applied_target; the binder warns on the other).
      std::size_t target_mining_fields = 0;
      for (const XmlNode& mf : node.get_child("MiningSchema").get_childs("MiningField"))
        if (FieldUsageType::read(mf) == FieldUsageType::FieldUsageTypeValue::TARGET) target_mining_fields++;
      const std::string without_field = target_mining_fields == 1 ? mining_schema.target.name : std::string();
      const std::vector<XmlNode> targets = node.get_child("Targets").get_childs("Target");
      const auto field_of = [&](const XmlNode& t) { return t.get_attribute("field", without_field); };
      for (std::size_t j = 1; j < targets.size(); j++)
        for (std::size_t i = 0; i < j; i++)
          if (field_of(targets[i]) == field_of(targets[j]))
            cpmml::bind::throw_entry_twice("Targets: Targets " + std::to_string(i + 1) + " and " +
                                               std::to_string(j + 1),
                                           "field", field_of(targets[i]), field_of(targets[j]), "",
                                           "Targets.html: \"The same field can have different target specifications "
                                           "in different models\"",
                                           "one Target per field: P6.40");
      if (const pugi::xml_node applied = applied_target(node, mining_schema))
        return Target(XmlNode(applied), mining_schema, transformation_dictionary, mining_function);
    }

    return Target();
  }

  // Design item P6.42 (B111, D90): the Target of the model's prediction, or
  // an empty node. get_target read the first Target whatever field it named,
  // so a <Target field="x"/> before <Target field="y"> (y the target) dropped
  // y's priors, rescaling and displayValues and applied x's to the
  // prediction. The rules (decided 2026-11-27 after P6.41, (16a)-(16c)) are
  // bind::applied_target's, one definition with the binder: the Target of
  // the model's target MiningField (bind::target_mining_field, a field that
  // is no DataField included: MiningSchema::target_name) or the Target
  // without field; without a target MiningField, the Target without field,
  // else the one Target naming a field the MiningSchema does not list. Every
  // other Target is not applied (binder W-TARGET-IGNORED). A Target naming no
  // field of the scope stays E-SCOPE-UNRESOLVED.
  //
  // The binder bound the document for this load (LoadScope): its target and
  // applied Target must be this model's, so that its W-TARGET-IGNORED names
  // the Targets the engine does not apply and its typing of the target's
  // classes reads the engine's target (a logic error otherwise: never a
  // silent disagreement). Every model the engine loads passes this check.
  static pugi::xml_node applied_target(const XmlNode& node, const MiningSchema& mining_schema) {
    const pugi::xml_node model = node.xml();
    const pugi::xml_node applied = cpmml::bind::applied_target(model);
    if (const cpmml::bind::LoadScope* scope = cpmml::bind::LoadScope::current()) {
      const cpmml::bind::Binding* bound = scope->binder().model_target(model);
      if ((bound ? bound->name : std::string()) != mining_schema.target_name ||
          scope->binder().applied_target_of(model) != applied)
        throw std::logic_error("P6.42: the engine and the binder disagree on the target of " + node.name() +
                               " (engine \"" + mining_schema.target_name + "\", binder \"" +
                               (bound ? bound->name : std::string()) + "\") or on its applied Target");
    }
    return applied;
  }

  static inline OutputDictionary get_output(const XmlNode& node, const std::shared_ptr<Indexer>& indexer,
                                            const std::string& target_field_name,
                                            const MiningFunction& mining_function) {
    return node.exists_child("Output")
               ? OutputDictionary(node.get_child("Output"), indexer, target_field_name, mining_function)
               : OutputDictionary();
  }

  bool is_scorable = true;
  // Whether an OutputField reads the target's actual value (feature=
  // "residual"), fixed at load: only then is the actual value judged and
  // treated by the target MiningField (P6.18).
  bool reads_actual_target = false;
  // Design item P6.46: the target MiningFields, other than the model's
  // target, whose actual value a residual OutputField of that target reads,
  // for a model that predicts them (a NeuralNetwork); empty for every other
  // model, whose other targets have no prediction and so no residual (P6.48).
  std::vector<MiningField> other_actuals;

  inline bool declares_residual() const {
    for (const auto& of : output.raw_outputfields)
      if (of.target_position == 0 &&
          of.expression_type.value == OutputExpressionType::OutputExpressionTypeValue::RESIDUAL)
        return true;
    return false;
  }

  // ---- the actual target value of a segment model (design item P6.27, B82)
  //
  // A segment model's residual OutputFields read its own actual value, the
  // value of its target field in its enclosing model's scope through its own
  // target MiningField. Output.html, residual: "For numeric prediction this
  // is the actual value minus the predicted value"; "Note in order for
  // residual values to be computed the input data must include target
  // values". FieldScope.html: "Within a model element, all data must flow in
  // through its MiningSchema"; "The MiningSchema of a particular model can
  // refer to any fields available in the enclosing scope of its parent
  // model"; "values handled at the top-level (i.e., values that don't pass
  // through the MiningSchema "asIs") will not make it to sub-models". So:
  //  - the enclosing model's value comes first: when the field is that
  //    model's target, its actual value (its own target MiningField's
  //    treatments, InternalModel::score at the top, write_actual in a
  //    segment), held in its actual_index slot; else the field's slot, as
  //    the enclosing MiningSchema prepared it (or missing when it does not
  //    list the field: the binder's W-SCOPE-IMPLICIT, Q3);
  //  - then this model's target MiningField: one without treatments passes
  //    the value on (MiningField::passes_through, design §3.2 aliasing); any
  //    other applies them (MiningSchema::prepare_value), and an invalid
  //    value under the default returnInvalid fails the record.
  // Before P6.27 a segment's residual read the target's slot itself: the
  // enclosing model's reading of the actual value (none of its treatments
  // when it declared no residual, P6.18), never the segment's own, and in a
  // modelChain the prediction a step writes there (augment), so a step's
  // residual was 0 and a later step's was against an earlier prediction.
  // A segment model reads its actual value in two ways
  // (EnsembleModel::bind_segment_actuals):
  //  - through its own residual OutputFields, which only the methods that
  //    return a segment's OutputFields (selectFirst, selectAll, modelChain;
  //    MultipleModelMethod "segment OutputFields") evaluate;
  //  - through its own segments, when it is a MiningModel whose segments read
  //    the same field (a modelChain whose steps declare a residual: the
  //    chain evaluates its steps' OutputFields under any enclosing method,
  //    and its later steps read them). This one is read under every method,
  //    the aggregating ones (sum, average, majorityVote, ...) included.
  static constexpr size_t NO_SLOT = std::numeric_limits<size_t>::max();
  // The slot of this model's actual value: read by its residual OutputFields
  // when it is a segment, and by its segments that read the same field.
  size_t actual_index = NO_SLOT;
  // The slot of the enclosing scope's value of this segment's target field.
  size_t outer_actual_index = NO_SLOT;
  // Whether this segment writes its actual value before its OutputFields.
  bool segment_actual = false;
  // Whether this segment writes its actual value whenever it is scored, for
  // its own segments (segment_actual_inner implies segment_actual).
  bool segment_actual_inner = false;
  // Whether this model's own segments read its actual value (actual_index),
  // set by its EnsembleModel::bind_segment_actuals.
  bool actual_read_inside = false;
  // Whether its target MiningField passes the enclosing value on unchanged.
  bool actual_passes_through = true;
  // Whether this segment reads its target as a categorical string
  // (MiningField::reads_categories), so that the enclosing value loses its
  // trailing blanks first (P6.28; read_actual_text).
  bool actual_trims = false;

  // actual_index, a slot of its own allocated on first use (at load).
  size_t actual_slot() {
    if (actual_index == NO_SLOT)
      actual_index = indexer->get_or_set("\x1f" "actual of " + target_field.name + " #" + std::to_string(indexer->size()),
                                         target_field.datatype)
                         .first;
    return actual_index;
  }

  // This model, a segment that reads its actual value, reads it from the
  // enclosing scope's slot `outer` (EnsembleModel): its
  // residual OutputFields read actual_index instead of the target's slot.
  void read_actual_as_segment(const size_t outer) {
    outer_actual_index = outer;
    segment_actual = true;
    segment_actual_inner = actual_read_inside;
    actual_passes_through = mining_schema.target.passes_through();
    actual_trims = mining_schema.target.reads_categories();
    const size_t slot = actual_slot();
    for (const auto& of : output.raw_outputfields)
      if (auto* residual = dynamic_cast<Residual*>(of.expression.get()); residual && of.target_position == 0)
        residual->target_index = slot;
  }

  // The actual value of this segment, from the enclosing scope `outer` into
  // `local` (see above).
  inline void write_actual(Sample& local, const Sample& outer) const {
    Value value = outer[outer_actual_index].value;
    if (actual_trims) [[unlikely]]
      read_actual_text(value);
    if (!actual_passes_through && MiningSchema::prepare_value(mining_schema.target, value))
      raise_actual_invalid();
    local.change_value(actual_index, value);
  }

  // Design item P6.28 (decided 2026-11-22, (10n)): a segment whose target
  // MiningField reads the field as a categorical string reads the enclosing
  // value without its trailing XML blanks (DataDictionary.html: "Trailing
  // blanks in categorical input values are not significant"), as a
  // top-level model reads its actual value (MiningField::input_text) and as
  // a segment reads its inputs again (read_segment_blanks, P6.6b rule (8)):
  // an enclosing model that reads the field as ordinal passes "a " on, and
  // the segment's classes and Values are read without the blank. A value
  // already read so has no blank left.
  [[gnu::noinline]] static void read_actual_text(Value& value) {
    if (!value.is_string()) return;
    const std::string_view text = value.text();
    const std::string_view kept = lexical::without_trailing_blanks(text);
    if (kept.size() != text.size()) value = Value::string(kept);
  }

  // The default returnInvalid of the segment's target MiningField, as an
  // explicit one throws it (MiningField::handle_invalid).
  [[noreturn]] [[gnu::cold]] [[gnu::noinline]] void raise_actual_invalid() const {
    throw cpmml::InvalidValueException("Invalid value for field: " + mining_schema.target.name);
  }

  static inline bool check_scorable(const XmlNode& node) {
    return node.get_bool_attribute("isScorable", true);
  }

  static inline bool add_local_transformations(const XmlNode& node, TransformationDictionary& transformation_dictionary,
                                               const std::shared_ptr<Indexer>& indexer) {
    // P6.6b: the TD's category values as this model reads its inputs, before
    // its LocalTransformations (which may shadow a TD field) are added.
    transformation_dictionary.read_categories_in(node, indexer);
    if (node.exists_child("LocalTransformations")) {
      for (auto const& n : node.get_child("LocalTransformations").get_childs("DerivedField"))
        transformation_dictionary.add_derived_field(DerivedField::declared(n, indexer));
      return true;
    }

    return false;
  }

  static inline std::unordered_set<std::string> get_local_derivedfields(const XmlNode& node) {
    std::unordered_set<std::string> names;
    if (node.exists_child("LocalTransformations"))
      for (auto const& n : node.get_child("LocalTransformations").get_childs("DerivedField"))
        names.insert(n.required_attribute("name"));
    return names;
  }

  static Sample create_basesample(const std::shared_ptr<Indexer>& indexer) {
    Sample sample(indexer->size());
    for (const auto& index : *indexer) sample[index.second] = Feature(index.first, Value());

    return sample;
  }

  static MiningField get_target(const MiningFunction& mining_function, const MiningSchema& mining_schema,
                                const std::shared_ptr<Indexer>& indexer) {
    if (mining_schema.target.empty) {
      DataType datatype = (mining_function.value == MiningFunction::MiningFunctionType::CLASSIFICATION ||
                         mining_function.value == MiningFunction::MiningFunctionType::ASSOCIATION_RULES)
                            ? DataType::DataTypeValue::STRING
                            : DataType::DataTypeValue::DOUBLE;
      MiningField target_placeholder("_target", datatype);
      indexer->get_or_set(target_placeholder.name, target_placeholder.datatype);

      return target_placeholder;
    }

    return mining_schema.target;
  }

  virtual std::string predict_raw(const Sample& sample) const = 0;

  InternalModel(const InternalModel&) = default;

  InternalModel(InternalModel&&) = default;

  InternalModel& operator=(const InternalModel&) = default;

  InternalModel& operator=(InternalModel&&) = default;

  virtual ~InternalModel() = default;
};

#endif
