/*******************************************************************************
 * Copyright 2019 AMADEUS. All rights reserved.
 * Author: Paolo Iannino
 *******************************************************************************/

#ifndef CPMML_SEGMENT_SCOPE_H
#define CPMML_SEGMENT_SCOPE_H

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "core/datadictionary.h"
#include "core/internal_model.h"
#include "core/miningschema.h"
#include "expression/expression.h"
#include "output/outputfield.h"

// ---- a segment's MiningFields of enclosing-scope fields (design item P6.32, B87)
//
// A segment MiningField may name a field of the enclosing scope that is no
// DataField: a DerivedField of the enclosing MiningModel (its
// LocalTransformations, or the TransformationDictionary) or, in a modelChain,
// an OutputField of an earlier segment. FieldScope.html: "The MiningSchema of
// a particular model can refer to any fields available in the enclosing scope
// of its parent model"; "For sub-models, their MiningSchema can refer to any
// fields defined within the parent model's scope, including ... DerivedFields
// defined in the LocalTransformations of the parent model ... OutputFields
// defined in Segments that appear above/earlier in the parent MiningModel";
// "Within a model element, all data must flow in through its MiningSchema".
// MiningSchema.html gives every MiningField its "policies for treating
// missing, invalid or outlier values", whatever field it names.
// MiningField::to_miningfields builds only the MiningFields of DataFields
// (the others are MiningSchema::other_fields, names only), so before P6.32
// the treatments of these were skipped without a message: with z = x in the
// parent and a segment `<MiningField name="z" outliers="asExtremeValues"
// lowValue="1" highValue="3"/>`, x = 5 predicted 5 (JPMML 1.7.7: 3).
//
// Each such MiningField with a treatment is a step: the field's value in the
// segment's scope goes through MiningSchema::prepare_value (missing ->
// missingValueReplacement; a value the outlier treatment), the MiningField
// typed by the field it names (its dataType and optype; a DerivedField or
// OutputField has no Values, so no value of it is invalid or a missing
// marker). One without a treatment passes the value on
// (MiningField::passes_through, design §3.2 aliasing) and makes no step.
//
// A step is an entry of the segment's segment_dag, a DerivedField of the
// segment's own copy of the TransformationDictionary (under a name no
// document can write, "\x1f" first) that writes the treated value into the
// field's own slot, placed after the segment_dag entry of the field when the
// segment evaluates the field itself and first otherwise. So a segment
// without such a MiningField scores through exactly the code and data it did
// before P6.32 (a load-time cost only), and a segment with one through the
// paths every segment_dag entry takes: in_segment_scope on the segment's copy
// of the sample, and ChainScope, which puts the slot back when a modelChain
// step ends, so that only what the step writes outlives it.

// Code layout (§6.4). This is load-time code in the library's one scoring
// translation unit (src/api/model.cc), whose code the linker lays out in the
// order the compiler emits it. Placed among the scoring code, as the first
// redo of this item placed it, it moved the code of models that run no
// segment code and failed the bench gate on them (read-all geomean
// 1.010-1.014, confirmed by re-run); in a translation unit of its own it
// changes the link-time optimisation of the scoring code (ThinLTO exports to
// it the functions both use, which then stay out of line in model.cc) and
// failed too (eval 1.012). So its functions are out of line in a text
// section of their own (CPMML_LOAD_SECTION), which the linker places after
// the scoring code, and they call only functions the library already has
// out of line (MiningSchema's constructor builds the MiningFields,
// TransformationDictionary::put adds a step; no container of a new type), so
// that the scoring code keeps its layout but for a few hundred bytes. The
// constructor of EnsembleModel calls bind_scope_steps only for a segment that
// lists a name of other_fields.
#if defined(__APPLE__) && defined(__MACH__)
#define CPMML_LOAD_SECTION [[gnu::noinline, gnu::cold, gnu::section("__TEXT,__text_load,regular,pure_instructions")]]
#elif defined(__GNUC__)
// Elsewhere cold functions go to the compilers' own section for cold code
// (.text.unlikely on ELF); only the Apple build is measured by the gate.
#define CPMML_LOAD_SECTION [[gnu::noinline, gnu::cold]]
#else
#define CPMML_LOAD_SECTION
#endif

// The expression of a step: the value of `field`'s slot through `field`'s
// treatments.
class ScopeStep : public Expression {
 public:
  MiningField field;

  CPMML_LOAD_SECTION explicit ScopeStep(const MiningField& field) : field(field) { is_empty = false; }

  CPMML_LOAD_SECTION ~ScopeStep() override {}

  CPMML_LOAD_SECTION Value eval(const Sample& sample) const override {
    Value value = sample[field.index].value;
    // The default returnInvalid, as an explicit one throws it
    // (MiningField::handle_invalid). A DerivedField or OutputField has no
    // Values, so only a DataField's step (bind_input_steps, P6.41) gets here.
    if (MiningSchema::prepare_value(field, value))
      throw cpmml::InvalidValueException("Invalid value for field: " + field.name);
    return value;
  }
};

// ---- a segment's MiningFields of DataFields (design item P6.41, B83)
//
// The same for a segment MiningField of a DataField: before P6.41 the segment
// read its MiningModel's slot as it was, so `<MiningField name="x"
// missingValueReplacement="5"/>` under a MiningModel that lists x without one
// gave no prediction for a missing x (JPMML 1.7.7: the replacement).
// FieldScope.html: "Within a model element, all data must flow in through its
// MiningSchema"; "values handled at the top-level (i.e., values that don't
// pass through the MiningSchema "asIs") will not make it to sub-models". Its
// MiningField is the one MiningSchema's constructor built from the
// DataDictionary (Values, Intervals, missing markers), so the step judges the
// enclosing value as the target's actual value is judged (P6.27,
// InternalModel::write_actual): a missing value takes missingValueReplacement,
// a marker by value is missing, an invalid one invalidValueTreatment (the
// default returnInvalid fails the record), a valid one the outlier treatment.
// A MiningField without a treatment of its own (passes_through) makes no step,
// so a segment of bare MiningFields (the benchmark forests list hundreds)
// scores as before; nor does one whose steps keep every value as it is
// (invalidValueTreatment="asIs" alone over a field without missing markers:
// MiningField::treats_enclosing_value; the benchmark's ensemble_*_dectree list
// every input so). A step goes first in segment_dag, after the segment_blanks
// marker (the field read without its trailing blanks, then treated, as
// MiningSchema::prepare_field orders them), so every DerivedField the segment
// evaluates (InternalModel::scope_under: those over a treated field among
// them) reads the treated value. Target and group fields make no step, as in
// MiningSchema::prepare (the target is P6.27's).
CPMML_LOAD_SECTION inline void bind_input_steps(InternalModel& model) {
  for (const MiningField& field : model.mining_schema.miningfields) {
    const auto usage = field.field_usage_type.value;
    if (usage == FieldUsageType::FieldUsageTypeValue::TARGET || usage == FieldUsageType::FieldUsageTypeValue::GROUP)
      continue;
    if (!field.treats_enclosing_value()) continue;
    std::vector<std::string>& dag = model.segment_dag;
    const size_t at = !dag.empty() && dag.front().empty() ? 1 : 0;
    DerivedField step;
    step.name = std::string(1, '\x1f') + "input step of " + field.name;
    step.optype = field.optype;
    step.datatype = field.datatype;
    step.index = field.index;
    step.expression = std::make_shared<ScopeStep>(field);
    dag.insert(dag.begin() + static_cast<std::ptrdiff_t>(at), step.name);
    model.transformation_dictionary.put(step);
  }
}

// In a modelChain, the OutputField `name` of the segments before the one
// being built, `earlier`, the last one of that name (a later one shadows an
// earlier one): in its scope (FieldScope.html: "In a model chain, all Outputs
// from the segment models become part of the enclosing mining model scope").
// Null if none has one.
template <typename SegmentList>
CPMML_LOAD_SECTION const OutputField* chain_output(const SegmentList& earlier, const std::string& name) {
  for (auto segment = earlier.rbegin(); segment != earlier.rend(); ++segment) {
    const auto& outputs = segment->model->output.raw_outputfields;
    for (auto of = outputs.rbegin(); of != outputs.rend(); ++of)
      if (of->name == name) return &*of;
  }
  return nullptr;
}

// The steps of `model`, a segment whose model element is `element` (see
// above), added to its segment_dag and its TransformationDictionary.
// `earlier`: the segments built before this one; `model_chain`: whether the
// Segmentation is a modelChain, whose earlier segments' OutputFields are in
// the segment's scope. At load only, after InternalModel::scope_under.
//
// Decided 2026-11-22 (11q): a malformed attribute on such a MiningField is a
// load error, as on a MiningField of a DataField: its MiningField is built by
// MiningSchema's constructor (MiningField::to_miningfields), as a model's
// MiningSchema builds those of its DataFields. A MiningField with no attribute
// but its name has nothing to read (a GBT over PCA components lists hundreds
// of them so), and is not built.
template <typename SegmentList>
CPMML_LOAD_SECTION void bind_scope_steps(InternalModel& model, const XmlNode& element, const SegmentList& earlier,
                                         bool model_chain) {
  // The fields these MiningFields name, each typed by the field it names: its
  // dataType, optype and slot.
  const XmlNode schema_node = element.get_child("MiningSchema");
  DataDictionary typed;
  for (const auto& node : schema_node.get_childs("MiningField")) {
    const pugi::xml_attribute first = node.xml().first_attribute();
    if (!first || !first.next_attribute()) continue;  // its name alone: an alias
    const std::string name = node.required_attribute("name");
    if (!model.mining_schema.other_fields.count(name)) continue;  // a DataField's (MiningSchema::miningfields)
    // As DataField(name, datatype) builds it.
    DataField field;
    field.n_values = 1;
    field.name = name;
    if (model.transformation_dictionary.contains(name) && !model.local_derivedfields.count(name)) {
      const DerivedField& derived = model.transformation_dictionary[name];
      field.datatype = derived.datatype;
      field.optype = derived.optype;
      field.index = derived.index;
    } else if (const OutputField* of = model_chain ? chain_output(earlier, name) : nullptr) {
      field.datatype = of->datatype;
      field.optype = of->optype;
      field.index = model.indexer->get_index(name);
    } else {
      continue;  // nothing of the enclosing scope (the binder's E-SCOPE-UNRESOLVED, W-SCOPE-FLAT)
    }
    typed.datafields.insert(std::make_pair(name, std::move(field)));
  }
  if (typed.datafields.empty()) return;
  const MiningSchema schema(schema_node, typed);
  // A step goes right after the segment_dag entry of its field when the
  // segment evaluates the field itself (its last entry), else first, after
  // the segment_blanks marker (scope_under), which reads the inputs the
  // segment's DerivedFields read. Steps at one position treat distinct fields
  // (a name is one MiningField of a model, the binder's E-NAME-DUPLICATE), so
  // their order among themselves does not matter.
  size_t count = 0;
  for (const auto& node : schema_node.get_childs("MiningField")) {
    const std::string name = node.required_attribute("name");
    if (!schema.contains(name)) continue;
    const MiningField& field = schema[name];
    // As MiningSchema::prepare: no treatment of a target or group field here.
    // A target that names no DataField has no actual value (P6.27).
    const auto usage = field.field_usage_type.value;
    if (usage == FieldUsageType::FieldUsageTypeValue::TARGET || usage == FieldUsageType::FieldUsageTypeValue::GROUP)
      continue;
    if (field.passes_through()) continue;
    std::vector<std::string>& dag = model.segment_dag;
    size_t at = 0;
    for (size_t i = 0; i < dag.size(); i++)
      if (dag[i] == name) at = i + 1;
    if (at == 0 && !dag.empty() && dag.front().empty()) at = 1;
    const DataField& own = typed[name];  // the field's own optype (a MiningField's may override it)
    DerivedField step;
    step.name = std::string(1, '\x1f') + "scope step " + std::to_string(count++) + " of " + name;
    step.optype = own.optype;
    step.datatype = own.datatype;
    step.index = own.index;
    step.expression = std::make_shared<ScopeStep>(field);
    dag.insert(dag.begin() + static_cast<std::ptrdiff_t>(at), step.name);
    // Also in the dictionary's vector (put), which only DagBuilder walks, and
    // it has built this model's DAG already.
    model.transformation_dictionary.put(step);
  }
}

#endif
