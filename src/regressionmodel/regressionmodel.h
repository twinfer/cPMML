
/*******************************************************************************
 * Copyright 2019 AMADEUS. All rights reserved.
 * Author: Paolo Iannino
 *******************************************************************************/

#ifndef CPMML_REGRESSIONMODEL_H
#define CPMML_REGRESSIONMODEL_H

#include <algorithm>

#include "core/datadictionary.h"
#include "core/internal_model.h"
#include "core/miningfunction.h"
#include "core/transformationdictionary.h"
#include "core/xmlnode.h"
#include "normalizationmethodbuilder.h"
#include "normalizationmethodtype.h"
#include "regressionscore.h"
#include "regressiontable.h"
#include "treemodel/treescore.h"

/**
 * @class RegressionModel
 *
 * Implementation of InternalModel representing a <a
 * href="http://dmg.org/pmml/v4-4/Regression.html">PMML RegressionModel</a>.
 *
 * Through this class are represented models such as Linear Regression Model,
 * Logistic Regression Model, etc.
 */
class RegressionModel : public InternalModel {
 public:
  NormalizationMethodType normalization_methodtype;
  std::function<double(const double&)> regression_normalization;
  std::function<std::vector<double>(const std::vector<double>&)> classification_normalization;
  std::vector<RegressionTable> regression_tables;
  std::vector<std::string> classes;

  RegressionModel() = default;

  RegressionModel(const XmlNode& node, const DataDictionary& data_dictionary,
                  const TransformationDictionary& transformationDictionary, const std::shared_ptr<Indexer>& indexer)
      : InternalModel(node, data_dictionary, transformationDictionary, indexer),
        normalization_methodtype(NormalizationMethodType::read(node)),
        // P6.43 (B112): a classification model builds only its categorical
        // normalization and a regression model only its continuous one.
        // Building both refused every method valid for one function and not
        // the other: simplemax under classification (it has no regression
        // row) and exp under regression (no classification row), both listed
        // by Regression.html's "Valid combinations" table. Any other
        // functionName builds both, as before (score_raw refuses it).
        regression_normalization(mining_function.value == MiningFunction::MiningFunctionType::CLASSIFICATION
                                     ? std::function<double(const double&)>()
                                     : SingleNormalizationMethodBuilder::build(normalization_methodtype)),
        // P6.59 (decision (24b)): the target is ordinal by its optype as
        // bind::target_data_optype reads it, the binder's definition too
        // (check_regression_normalization): the model's own target
        // MiningField's optype, else its DataField's (target_field's).
        classification_normalization(mining_function.value == MiningFunction::MiningFunctionType::REGRESSION
                                         ? std::function<std::vector<double>(const std::vector<double>&)>()
                                         : MultiNormalizationMethodBuilder::build(
                                               normalization_methodtype,
                                               cpmml::bind::target_data_optype(node.xml()) == "ordinal")),
        regression_tables(RegressionTable::to_regressiontables(node.get_childs("RegressionTable"), indexer)) {
    if (mining_function.value == MiningFunction::MiningFunctionType::CLASSIFICATION) {
      for (const auto& regression_table : regression_tables) {
        if (!regression_table.has_target_category)
          throw cpmml::ParsingException(
              "RegressionModel: a classification RegressionTable needs targetCategory (Regression.html)");
        classes.push_back(regression_table.target_category);
      }
      // P6.28: two tables whose targetCategory reads as one class are a load
      // error (bind/load_scope.h require_distinct_target_classes).
      cpmml::bind::require_distinct_target_classes(node.get_childs("RegressionTable"), "targetCategory",
                                                   "the RegressionTables");
      // P6.39 (B106, D84): one RegressionTable per class, the same text twice
      // or two texts of one value ("0" and "-0", "1" and "1.0") alike
      // (bind/load_scope.h require_one_entry_per_class). Each table's score
      // is one probability, keyed by its class: two tables of one class gave
      // that class the last one's while the softmax counted both (B106), or,
      // under two texts of one value, the sum of both (P6.37, B105).
      cpmml::bind::require_one_entry_per_class(
          classes, [](const std::string& c) { return std::string_view(c); }, target_field.datatype, "RegressionModel",
          [] { return std::string("RegressionTables"); },
          "Regression.html: \"If the model is used to predict a categorical field, then there are two or more "
          "RegressionTables and each one must have the attribute targetCategory defined with a unique value\"; "
          "\"These models should contain exactly one regression table for each targetCategory\"");
    } else
      classes.push_back(mining_schema.target.name);
  }

  // A NumericPredictor or PredictorTerm whose input is missing makes the whole
  // model yield no prediction, as the spec says ("the result evaluates to a
  // missing value", and the probability formulas "do not apply") and as JPMML
  // does, for regression and for classification under every
  // normalizationMethod: one table with a missing term voids every table's
  // probability. Scoring the term as 0 gave a confident wrong answer. The spec
  // says priorProbability in Targets then defines the prediction; Target fills
  // in those probabilities but does not yet pick the predicted class from them
  // (JPMML does), so such a model returns the priors with an empty prediction.
  // A missing CategoricalPredictor field is not
  // missing here: its indicators are simply 0. A model wanting a substitute
  // says so with missingValueReplacement, which MiningSchema applies before
  // this point.
  inline std::unique_ptr<InternalScore> score_raw(const Sample& sample) const override {
    if (has_missing_input(sample)) return std::make_unique<InternalScore>();
    std::vector<double> scores;
    double regressed_value;
    switch (mining_function.value) {
      case MiningFunction::MiningFunctionType::REGRESSION:
        regressed_value = regression_normalization(regression_tables[0].score(sample));
        return std::make_unique<InternalScore>(regressed_value);
      case MiningFunction::MiningFunctionType::CLASSIFICATION:
        scores = classification_normalization(get_scores(sample));
        // An undefined normalization (simplemax over a sum of 0 or an infinite
        // sum) gives no prediction, as a missing input does (P6.43, D91).
        if (scores.empty()) return std::make_unique<InternalScore>();
        regressed_value = *std::max_element(scores.begin(), scores.end());
        return std::make_unique<RegressionScore>(get_class(scores), regressed_value, classes, scores);
      default:
        throw cpmml::ParsingException(mining_function.to_string() + "not available in RegressionModel");
    }
  }

  inline std::string predict_raw(const Sample& sample) const override {
    if (has_missing_input(sample)) return "";
    switch (mining_function.value) {
      case MiningFunction::MiningFunctionType::REGRESSION:
        return java::double_text(regression_normalization(regression_tables[0].score(sample)));
      case MiningFunction::MiningFunctionType::CLASSIFICATION: {
        const std::vector<double> scores = classification_normalization(get_scores(sample));
        if (scores.empty()) return "";  // undefined normalization: no prediction (P6.43, D91)
        return get_class(scores);
      }
      default:
        throw cpmml::ParsingException(mining_function.to_string() + "not available in RegressionModel");
    }
  }

  inline bool has_missing_input(const Sample& sample) const {
    for (const auto& regression_table : regression_tables)
      if (regression_table.has_missing_input(sample)) return true;
    return false;
  }

  inline std::vector<double> get_scores(const Sample& sample) const {
    std::vector<double> scores;

    for (const auto& regressionTable : regression_tables) scores.push_back(regressionTable.score(sample));

    return scores;
  }

  inline std::string get_class(const std::vector<double>& scores) const {
    double max = std::numeric_limits<double>::lowest();
    size_t _class = 0;

    for (auto i = 0u; i < regression_tables.size(); i++)
      if (scores[i] > max) {
        max = scores[i];
        _class = i;
      }

    return regression_tables[_class].target_category;
  }
};

#endif
