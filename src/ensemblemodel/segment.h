
/*******************************************************************************
 * Copyright 2019 AMADEUS. All rights reserved.
 * Author: Paolo Iannino
 *******************************************************************************/

#ifndef CPMML_SEGMENT_H
#define CPMML_SEGMENT_H

#include <memory>
#include <vector>

#include "core/internal_model.h"
#include "core/predicatebuilder.h"
#include "ensemblemodel.h"

/**
 * @class Segment
 *
 * Class representing <a
 * href="http://dmg.org/pmml/v4-4/MultipleModels.html#xsdElement_Segmentation">PMML
 * Segment</a>.
 *
 * Inside of an ensemble of models, this is the wrapper for the single model
 * object. See also EnsembleModel.
 */
class Segment {
 public:
  std::string id;
  double weight = 1;
  Predicate predicate;
  std::shared_ptr<InternalModel> model;
  // Whether the model declares an OutputField, or is a MiningModel one of
  // whose segments does (set by EnsembleModel). selectAll scores a segment
  // for its OutputFields only then.
  bool has_outputs = false;

  Segment() = default;

  // MultipleModels.html: "Since the Segment id attribute is optional, if it is
  // not specified, Segments are identified by an implicit 1-based index,
  // indicating the position in which each segment appears in the model."
  Segment(const XmlNode& node, const PredicateBuilder& predicate_builder, const std::shared_ptr<InternalModel>& model,
          size_t position)
      : id(node.get_attribute("id", std::to_string(position))),
        weight(node.get_double_attribute("weight", 1)),  // PMML default weight is 1
        predicate(predicate_builder.build_from_parent(node)),
        model(model) {}

  // A segment's result is its model's result after the model's own Targets,
  // exactly as when that model is scored on its own: min/max, rescaleFactor,
  // rescaleConstant and castInteger on a prediction, and priorProbability or
  // defaultValue when the model makes none. So a segment that makes no
  // prediction but has a prior or a default is not empty, and
  // missingPredictionTreatment never sees it. Classes stay raw values, not
  // displayValues, as in JPMML 1.7.7 (see Target::operator()).
  //
  // The model reads its own LocalTransformations, evaluated on a copy of the
  // enclosing sample (InternalModel::in_segment_scope). The predicate does
  // not: it belongs to the enclosing MiningModel and is evaluated there.
  inline std::unique_ptr<InternalScore> score(const Sample& sample) const {
    return model->in_segment_scope(sample, [this](const Sample& s) {
      std::unique_ptr<InternalScore> result = model->score_raw(s);
      model->finish(*result, false);
      return result;
    });
  }

  // score() plus the model's own OutputFields, evaluated in the segment's
  // scope: the segment model's whole result, as selectFirst, selectAll and
  // modelChain return it (see MultipleModelMethod).
  // A model that reads its actual target value has it written first
  // (InternalModel::write_actual, P6.27).
  inline std::unique_ptr<InternalScore> result(const Sample& sample) const {
    return model->in_segment_scope(
        sample,
        [this](const Sample& s) {
          std::unique_ptr<InternalScore> result = model->score_raw(s);
          model->finish(*result, false);
          model->add_outputs(s, *result);
          return result;
        },
        true);
  }

  inline std::string predict(const Sample& sample) const {
    return model->in_segment_scope(sample,
                                   [this](const Sample& s) { return model->finish(model->predict_raw(s), false); });
  }
};

/**
 * The Segments of a Segmentation, in document order, and whether a
 * MULTITHREADING build scores them in parallel. EnsembleModel decides that
 * once, at load, from an estimate of the work one record costs (see
 * EnsembleModel::parallel_worth_it); a sequential build ignores it.
 */
struct Segments : std::vector<Segment> {
  bool parallel = false;
};

#endif
