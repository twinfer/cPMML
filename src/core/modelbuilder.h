
/*******************************************************************************
 * Copyright 2019 AMADEUS. All rights reserved.
 * Author: Paolo Iannino
 *******************************************************************************/

#ifndef CPMML_MODELBUILDER_H
#define CPMML_MODELBUILDER_H

#include <memory>
#include <pugixml.hpp>
#include <stdexcept>
#include <string>

#include "anomalydetectionmodel/anomalydetectionevaluator.h"
#include "associationmodel/associationevaluator.h"
#include "baselinemodel/baselinemodel.h"
#include "bind/load_scope.h"
#include "clusteringmodel/clusteringmodel.h"
#include "datadictionary.h"
#include "ensemblemodel/ensemblemodel.h"
#include "gaussianprocessmodel/gaussianprocessmodel.h"
#include "generalregressionmodel/generalregressionmodel.h"
#include "header.h"
#include "internal_evaluator.h"
#include "knnmodel/knnmodel.h"
#include "model_evaluator.h"
#include "naivebayesmodel/naivebayesmodel.h"
#include "neuralnetwork/neuralnetworkmodel.h"
#include "regressionmodel/regressionmodel.h"
#include "rulesetmodel/rulesetmodel.h"
#include "scorecard/scorecardmodel.h"
#include "svmmodel/svmmodel.h"
#include "textmodel/textmodel.h"
#include "timeseriesmodel/timeseriesevaluator.h"
#include "treemodel/treemodel.h"
#include "utils/xml_namespace.h"
#include "xmlnode.h"

/**
 * @class ModelBuilder
 *
 * Factory class to create InternalEvaluator objects.
 */
class ModelBuilder {
 public:
  // Model(path, zipped): the file's bytes (read_file), then the one load.
  inline static std::unique_ptr<InternalEvaluator> build(const std::string& filename, const bool zipped) {
    return build(read_file(filename, zipped));
  }

  // Model::from_buffer: the buffer's document (read_buffer: a zip archive
  // inflated, else the XML text, copied), then the one load. The caller's
  // bytes are not used after read_buffer returns.
  inline static std::unique_ptr<InternalEvaluator> build(const char* data, const std::size_t size) {
    return build(read_buffer(data, size));
  }

  // Model::from_stream: the stream read to its end (read_stream), then the
  // one load.
  inline static std::unique_ptr<InternalEvaluator> build(std::istream& in) { return build(read_stream(in)); }

  // The one load (P6.47): every entry point hands it the document's bytes, a
  // NUL after them, in a vector it owns for the whole load; the parse, the
  // binder (LoadScope reads the same text view), StringScope, the checks and
  // every ParsingException are the same whatever the bytes were read from.
  // Nothing built keeps a view of them: pugixml's load_buffer copies, and
  // LoadScope's and TextContent's views are read only while the model is
  // built (LoadScope::Active).
  inline static std::unique_ptr<InternalEvaluator> build(const std::vector<char>& input) {
    pugi::xml_document document;
    pugi::xml_parse_result result = document.load_buffer(input.data(), input.size());
    if (!result) throw cpmml::ParsingException(std::string("XML parsing error: ") + result.description());
    // P6.49: PMML elements by namespace, not by prefix (utils/xml_namespace.h):
    // a document whose PMML elements carry a prefix is rewritten without
    // them, and its foreign elements outside an Extension removed, before
    // any reader runs; every reader below (the engine, LoadScope, the
    // binder, TextContent) reads `file_data`, the normalized text when there
    // is one. Its notes are the binder's report-mode warnings
    // (Binder(std::string_view)); load mode shows no warning (add()).
    const cpmml::xml::Namespaces namespaces = cpmml::xml::normalize_namespaces(
        std::string_view(input.data(), input.size()), document.document_element().name());
    if (!namespaces.error.empty()) throw cpmml::ParsingException(namespaces.error);
    const std::vector<char>& file_data = namespaces.changed ? namespaces.text : input;
    if (namespaces.changed && !document.load_buffer(file_data.data(), file_data.size()))
      throw std::logic_error("ModelBuilder: the normalized document does not parse");
    // GeneralStructure.html: a PMML document is a PMML element (pmml-4-4.xsd
    // `<xs:element name="PMML">`, the schema's root). Any other document
    // element used to fail later as "unsupported model type".
    if (!document.child("PMML"))
      throw cpmml::ParsingException("not a PMML document: the root element is <" +
                                    std::string(document.document_element().name()) + ">, not <PMML>");

    XmlNode xmlNode(document.child("PMML"));
    // The binder decides names and scopes at load (docs/design/typed-core.md
    // P2.1, bind/load_scope.h): its errors of names and scopes fail the load,
    // and while the model is built every field reference is resolved through
    // it (scope_resolve).
    const auto scope = std::make_shared<const cpmml::bind::LoadScope>(
        document.child("PMML"), std::string_view(file_data.data(), file_data.size()));
    scope->check();
    const cpmml::bind::LoadScope::Active active_scope(*scope);
    // The document's strings (§2.3, design P5): every string the load names
    // is interned in its pool, in the order the load names it; the evaluator
    // and its models keep it (StringScope::loading()).
    const auto strings = std::make_shared<cpmml::DocumentStrings>();
    const cpmml::StringScope load_strings(cpmml::StringScope::Loading{}, strings);

    std::unique_ptr<InternalEvaluator> evaluator;
    for (const auto& entry : MODEL_TABLE)
      if (xmlNode.exists_child(entry.element)) {
        evaluator = entry.make(xmlNode, entry.element);
        // P6.48: the model's targets, by the binder's definition.
        evaluator->set_target_names(cpmml::bind::target_field_names(document.child("PMML").child(entry.element)));
        break;
      }

    if (!evaluator) throw cpmml::ParsingException("unsupported model type");

    // Parsing is done: freeze the document's pool so concurrent scoring
    // threads can read it without synchronization.
    strings->pool.freeze();
    evaluator->load_scope = scope;

    return evaluator;
  }

 private:
  using Factory = std::unique_ptr<InternalEvaluator> (*)(const XmlNode&, const char*);

  // Most models want the stock ModelEvaluator<T>; a few carry their own
  // evaluator because they score from something other than a flattened
  // string map. Both shapes go in one table.
  template <class ModelT>
  static std::unique_ptr<InternalEvaluator> wrap_model(const XmlNode& node, const char* element) {
    return std::make_unique<ModelEvaluator<ModelT>>(node, element);
  }

  template <class EvaluatorT>
  static std::unique_ptr<InternalEvaluator> wrap_evaluator(const XmlNode& node, const char*) {
    return std::make_unique<EvaluatorT>(node);
  }

  struct ModelKind {
    const char* element;
    Factory make;
  };

  // Order is the order of the if/else chain this replaces, and it matters: a
  // document may carry more than one MODEL-ELEMENT and the first match wins.
  static constexpr ModelKind MODEL_TABLE[] = {
      {"MiningModel", &wrap_model<EnsembleModel>},
      {"RegressionModel", &wrap_model<RegressionModel>},
      {"TreeModel", &wrap_model<TreeModel>},
      {"NeuralNetwork", &wrap_model<NeuralNetworkModel>},
      {"SupportVectorMachineModel", &wrap_model<SupportVectorMachineModel>},
      {"NearestNeighborModel", &wrap_model<NearestNeighborModel>},
      {"GeneralRegressionModel", &wrap_model<GeneralRegressionModel>},
      {"Scorecard", &wrap_model<ScorecardModel>},
      {"NaiveBayesModel", &wrap_model<NaiveBayesModel>},
      {"ClusteringModel", &wrap_model<ClusteringModel>},
      {"RuleSetModel", &wrap_model<RuleSetModel>},
      {"BaselineModel", &wrap_model<BaselineModel>},
      {"AnomalyDetectionModel", &wrap_evaluator<AnomalyDetectionEvaluator>},
      {"GaussianProcessModel", &wrap_model<GaussianProcessModel>},
      {"TextModel", &wrap_evaluator<TextEvaluator>},
      {"TimeSeriesModel", &wrap_evaluator<TimeSeriesEvaluator>},
      {"AssociationModel", &wrap_evaluator<AssociationEvaluator>},
  };
};

#endif
