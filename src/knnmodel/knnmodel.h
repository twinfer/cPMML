
/*******************************************************************************
 * Copyright 2026 Khalid Daoud. All rights reserved.
 * Author: Khalid Daoud
 *******************************************************************************/

#ifndef CPMML_KNNMODEL_H
#define CPMML_KNNMODEL_H

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "bind/load_scope.h"
#include "core/datadictionary.h"
#include "core/fieldusagetype.h"
#include "core/internal_model.h"
#include "core/miningfunction.h"
#include "core/traininginstances.h"
#include "core/transformationdictionary.h"
#include "core/value.h"
#include "core/xmlnode.h"
#include "math/binary_value.h"
#include "math/distance.h"
#include "regressionmodel/regressionscore.h"

/**
 * @class NearestNeighborModel
 *
 * Implementation of InternalModel representing a <a
 * href="http://dmg.org/pmml/v4-4/KNN.html">PMML NearestNeighborModel</a>.
 *
 * Supports:
 * - All 9 PMML ComparisonMeasure measures (euclidean, squaredEuclidean,
 *   cityBlock, chebychev, minkowski, simpleMatching, jaccard, tanimoto,
 *   binarySimilarity)
 * - Per-field compare functions: absDiff, delta, equal, defaulting to the
 *   ComparisonMeasure compareFunction (gaussSim is refused at load: it needs
 *   a similarityScale, which KNNInput does not have)
 * - Per-field weights (KNNInput fieldWeight)
 * - Classification: majorityVote, weightedMajorityVote
 * - Regression: average, median, weightedAverage
 * - Inline training data from InlineTable
 */
class NearestNeighborModel : public InternalModel {
 public:
  // --- Enumerations (shared via math/distance.h) ---

  // --- Nested types ---

  // Shared with ClusteringModel: a KNNInput and a ClusteringField declare the
  // same thing, bar the similarityScale only ClusteringField carries. See
  // math/distance.h.
  using KnnInput = ComparisonField;

  // --- Members ---

  int k;
  DistanceMetric metric;
  double minkowski_p;
  BinarySimilarityParams binary_params;  // read only for binarySimilarity
  CompareFunc default_compare_func = CompareFunc::ABS_DIFF;  // ComparisonMeasure/@compareFunction
  enum class CategoricalScoring { MAJORITY_VOTE, WEIGHTED_MAJORITY_VOTE };
  enum class ContinuousScoring { MEDIAN, AVERAGE, WEIGHTED_AVERAGE };
  // CAT-SCORING-METHOD and CONT-SCORING-METHOD. Anything but the weighted
  // spellings (and median) used to score as majorityVote / average.
  static constexpr EnumEntry<CategoricalScoring> CATEGORICAL_SCORING_TABLE[] = {
      {"majorityVote", CategoricalScoring::MAJORITY_VOTE},
      {"weightedMajorityVote", CategoricalScoring::WEIGHTED_MAJORITY_VOTE},
  };
  static constexpr EnumEntry<ContinuousScoring> CONTINUOUS_SCORING_TABLE[] = {
      {"median", ContinuousScoring::MEDIAN},
      {"average", ContinuousScoring::AVERAGE},
      {"weightedAverage", ContinuousScoring::WEIGHTED_AVERAGE},
  };
  CategoricalScoring categorical_method = CategoricalScoring::MAJORITY_VOTE;
  ContinuousScoring continuous_method = ContinuousScoring::AVERAGE;
  std::string instance_id_variable;  // instanceIdVariable attribute (for clustering)
  double threshold = 0.001;          // threshold attribute: added to the distance for weighted methods
  bool is_clustering = false;
  bool uses_derived_inputs = false;  // KNNInputs reference DerivedFields

  std::vector<KnnInput> knn_inputs;
  std::vector<DataType> knn_input_types;  // the declared type of each KNNInput's field (load only)
  // Under a binary measure, the KNNInputs of type string: their values, the
  // query's and the training instances', count as the booleans they read as
  // (binary_measure::of_string_value, B3, D15).
  std::vector<size_t> binary_string_inputs;
  Eigen::MatrixXd training_features;  // [n_instances x n_features]
  // A training value with no value (design item P6.33, B88, D75): a cell that
  // is missing after its MiningField (absent, empty, a missing marker, asMissing
  // or asMissingValues, without a replacement) or a DerivedField of such cells
  // that is missing. training_missing[row * n_features + i] marks it; the
  // training_features entry is then never read (find_k_nearest). Empty, and
  // has_missing_training false, when every value is present (the scoring loop
  // asks nothing then).
  std::vector<std::uint8_t> training_missing;
  bool has_missing_training = false;
  std::vector<std::string> training_targets;
  // A training target with no value (P6.33, B89, D75): target_missing[row];
  // empty, and has_missing_target false, when every target is present.
  std::vector<std::uint8_t> target_missing;
  bool has_missing_target = false;
  std::vector<std::string> training_instance_ids;  // per-instance ID (instanceIdVariable)
  std::vector<std::string> classes;
  std::vector<size_t> class_train_counts;  // aligned to classes; the spec's first tie-break
  // A training instance read through the MiningSchema whose cell, in a field
  // that reaches a KNNInput, or in the target, is invalid under the default
  // invalidValueTreatment, returnInvalid, or an explicit one (D74; on the
  // derived path since P6.71, B90): the message every record fails with,
  // empty when there is none (P6.24, B79, D65; P6.33, B80, B89; see
  // parse_training_instances, training_cell and training_target).
  std::string invalid_training;

  // --- Constructors ---

  NearestNeighborModel() = default;

  NearestNeighborModel(const XmlNode& node, const DataDictionary& data_dictionary,
                       const TransformationDictionary& transformation_dictionary,
                       const std::shared_ptr<Indexer>& indexer)
      : InternalModel(node, data_dictionary, transformation_dictionary, indexer),
        k(static_cast<int>(node.required_long_attribute("numberOfNeighbors"))),
        metric(DistanceMetric::EUCLIDEAN),
        minkowski_p(2.0),
        categorical_method(read_enum(node, "categoricalScoringMethod", CATEGORICAL_SCORING_TABLE,
                                     CategoricalScoring::MAJORITY_VOTE)),
        continuous_method(
            read_enum(node, "continuousScoringMethod", CONTINUOUS_SCORING_TABLE, ContinuousScoring::AVERAGE)),
        instance_id_variable(node.get_attribute("instanceIdVariable", "")),
        threshold(node.get_double_attribute("threshold", 0.001)),
        is_clustering(mining_function.value == MiningFunction::MiningFunctionType::CLUSTERING) {
    parse_metric(node);
    parse_knn_inputs(node, indexer);
    parse_training_instances(node);

    if (mining_function.value == MiningFunction::MiningFunctionType::CLASSIFICATION) {
      // Design item P6.37 (B101; decision (12u), D83): a class is a value of
      // the target, so two training texts that name one value of a
      // non-string target ("0" and "-0" of a double one: XML Schema 1.1 Part
      // 2 §3.3.5, "0 = −0 ... equivalent for purposes of enumerations"; "1"
      // and "1.0" of an integer one, §3.4 K1) are one class, and the votes of
      // their neighbors add up (KNN.html: "the predicted value is computed
      // based on the target values of the nearest neighbors"). Each is
      // rewritten, once at load, as the first text written for its value
      // (the identity is label_text's, as the classes are presented), so a
      // document that writes each value one way keeps its texts.
      if (shown == Shown::LABEL) {
        std::unordered_map<std::string, std::string> first_text;  // label_text -> the first text of it
        for (size_t r = 0; r < training_targets.size(); r++) {
          if (target_is_missing(r)) continue;
          const auto written = first_text.emplace(label_text(training_targets[r]), training_targets[r]);
          if (!written.second) training_targets[r] = written.first->second;
        }
      }
      // A target with no value is no class and no case (P6.33, D75).
      std::unordered_set<std::string> seen;
      for (size_t r = 0; r < training_targets.size(); r++)
        if (!target_is_missing(r) && seen.insert(training_targets[r]).second) classes.push_back(training_targets[r]);

      // "the category with the largest number of cases in the training data" --
      // the first tie-break, so the counts have to survive parsing.
      class_train_counts.assign(classes.size(), 0);
      for (size_t r = 0; r < training_targets.size(); r++) {
        if (target_is_missing(r)) continue;
        const std::string& t = training_targets[r];
        const auto it = std::find(classes.cbegin(), classes.cend(), t);
        if (it != classes.cend()) class_train_counts[static_cast<size_t>(std::distance(classes.cbegin(), it))]++;
      }
    } else if (!is_clustering) {
      classes.push_back(mining_schema.target.name);
    }
  }

  // --- Scoring ---

  // A missing KNNInput is left out of the distance, not a reason to give up:
  // the ComparisonMeasure aggregations sum over the non-missing fields only
  // (SumNM) and scale by AdjustM = sum[Qi] / sum[nonmissing(Xi)*Qi]
  // (ClusteringModel spec). A NearestNeighborModel has no MissingValueWeights,
  // so every Qi is 1. JPMML 1.7.7 does exactly this. AdjustM is the same for
  // every training instance, so it changes no ranking, but it does change the
  // 1/(d + threshold) weights. With every KNNInput missing, AdjustM divides by
  // zero, and the model gives no prediction. JPMML throws "Undefined result"
  // there. The binary measures (simpleMatching, jaccard, tanimoto,
  // binarySimilarity) have no SumNM form in the spec, and JPMML fails with a
  // NullPointerException, so with any input missing they give no prediction
  // too. This replaces a MissingValueException for any missing input.
  inline bool has_missing_input(const Sample& sample) const {
    size_t present = 0;
    for (const auto& input : knn_inputs)
      if (!sample[input.field_index].value.is_missing()) present++;
    if (present == 0) return true;
    return present < knn_inputs.size() && is_binary_metric();
  }

  inline std::unique_ptr<InternalScore> score_raw(const Sample& sample) const override {
    if (!invalid_training.empty()) [[unlikely]]
      invalid_training_instance();
    if (has_missing_input(sample)) return std::make_unique<InternalScore>();
    const Query query = build_query(sample);
    std::vector<std::pair<double, int>> neighbors;
    if (!find_k_nearest(query, neighbors)) return std::make_unique<InternalScore>();

    if (is_clustering) {
      // Clustering: return nearest neighbor instance IDs
      auto result = std::make_unique<InternalScore>();
      if (!neighbors.empty()) {
        const std::string& best_id = training_instance_ids[neighbors[0].second];
        result->score = best_id;
        result->entity_id = best_id;
        result->empty = false;
      }
      // Populate ranked entity IDs for entityId rank=N output fields
      for (const auto& [dist, idx] : neighbors)
        result->ranked_entity_ids.push_back(training_instance_ids[idx]);
      return result;
    }

    if (has_missing_target && neighbor_without_target(neighbors)) [[unlikely]]
      return std::make_unique<InternalScore>();

    if (mining_function.value != MiningFunction::MiningFunctionType::CLASSIFICATION) {
      const double val = from_java_text(regress(neighbors));
      return std::make_unique<InternalScore>(val);
    }

    // PMML defines no probability distribution for a NearestNeighborModel --
    // jpmml returns an AffinityDistribution and refuses a probability request
    // outright -- so what cPMML reports here is an extension. It is at least
    // made an honest one: the same ballot that elects the winner, normalized by
    // the weight actually cast. It used to be unweighted counts divided by k,
    // which is two separate defects: under weightedMajorityVote the reported
    // winner could be the class with the *lower* probability, and whenever
    // fewer than k training instances existed the distribution summed to less
    // than 1.
    const std::vector<double> votes = vote(neighbors);
    const double total = std::accumulate(votes.cbegin(), votes.cend(), 0.0);

    std::vector<double> probabilities(classes.size(), 0.0);
    if (total > 0.0)
      for (size_t i = 0; i < votes.size(); i++) probabilities[i] = votes[i] / total;

    const size_t best = argmax(votes);
    return std::make_unique<RegressionScore>(classes[best], probabilities[best], classes, probabilities);
  }

  inline std::string predict_raw(const Sample& sample) const override {
    if (!invalid_training.empty()) [[unlikely]]
      invalid_training_instance();
    if (has_missing_input(sample)) return "";
    const Query query = build_query(sample);
    std::vector<std::pair<double, int>> neighbors;
    if (!find_k_nearest(query, neighbors)) return "";

    if (is_clustering) {
      return neighbors.empty() ? "" : training_instance_ids[neighbors[0].second];
    }
    if (has_missing_target && neighbor_without_target(neighbors)) [[unlikely]]
      return "";
    if (mining_function.value != MiningFunction::MiningFunctionType::CLASSIFICATION) return regress(neighbors);

    return classify(neighbors);
  }

  // A record does not validate where the model cannot score any record: a
  // training instance invalid under returnInvalid (invalid_training).
  inline bool validate(const std::unordered_map<std::string, std::string>& sample) const override {
    return invalid_training.empty() && InternalModel::validate(sample);
  }

  // A MiningModel holding this model as a segment asks (P6.33).
  bool has_invalid_training() const override { return !invalid_training.empty(); }

 private:
  bool target_is_missing(size_t row) const { return has_missing_target && target_missing[row]; }

  // Design item P6.33 (B89, D75): whether one of the k nearest neighbours has
  // no target value. KNN.html: "When one or more targets are present, the
  // predicted value is computed based on the target values of the nearest
  // neighbors"; average, median and weightedAverage are of "targets for the
  // k-nearest neighbors", majorityVote and weightedMajorityVote of the
  // categories "of the k-nearest neighbors": with one of those target values
  // missing the spec defines no result, so the record has no prediction, as
  // an undefined distance gives none (find_k_nearest). JPMML 1.7.7 fails the
  // evaluation (NullPointerException, probe p6h/p6_33_knn_datafield_cells
  // probe tc_marker, tr_marker).
  [[gnu::cold]] [[gnu::noinline]] bool neighbor_without_target(
      const std::vector<std::pair<double, int>>& neighbors) const {
    for (const auto& [dist, idx] : neighbors)
      if (target_missing[static_cast<size_t>(idx)]) return true;
    return false;
  }

  [[noreturn]] [[gnu::cold]] [[gnu::noinline]] void invalid_training_instance() const {
    throw cpmml::InvalidValueException(invalid_training);
  }

  // --- Parsing ---

  void parse_metric(const XmlNode& node) {
    if (!node.exists_child("ComparisonMeasure"))
      throw cpmml::ParsingException("NearestNeighborModel: required element ComparisonMeasure is missing");
    const XmlNode cm = node.get_child("ComparisonMeasure");
    read_measure_kind_is_similarity(cm);
    metric = read_measure(cm);
    default_compare_func = read_compare_function(cm, CompareFunc::ABS_DIFF);
    if (metric == DistanceMetric::MINKOWSKI) minkowski_p = parse_minkowski_p(cm.get_child("minkowski"));
    if (metric == DistanceMetric::BINARY_SIMILARITY)
      binary_params = parse_binary_similarity(cm.get_child("binarySimilarity"));
  }

  // compareFunction on ComparisonMeasure is the default (absDiff when absent)
  // for every KNNInput that does not declare its own. KNNInput used to ignore
  // the ComparisonMeasure value and fall back to absDiff, so a model declaring
  // <ComparisonMeasure compareFunction="delta"> compared categorical codes by
  // their difference. See read_compare_function (distance.h).
  void parse_knn_inputs(const XmlNode& node, const std::shared_ptr<Indexer>& indexer) {
    for (const auto& ki : node.get_child("KNNInputs").get_childs("KNNInput")) {
      KnnInput input = read_comparison_field(ki, default_compare_func, false);
      // scope.resolve (P2.1): the field's slot and declared type.
      const auto field = cpmml::bind::scope_resolve(*indexer, ki, input.field_name);
      input.field_index = field.index;
      if (is_binary_metric() && cpmml::binary_measure::reads_as_string(field.datatype))
        binary_string_inputs.push_back(knn_inputs.size());
      knn_input_types.push_back(field.datatype);
      knn_inputs.push_back(std::move(input));
    }
  }

  void parse_training_instances(const XmlNode& node) {
    const XmlNode ti = node.get_child("TrainingInstances");

    // Build field → column mapping from InstanceFields
    std::unordered_map<std::string, std::string> field_to_col;
    for (const auto& f : ti.get_child("InstanceFields").get_childs("InstanceField")) {
      field_to_col[f.required_attribute("field")] = instance_field_column(f);
    }

    // Instance ID column (for clustering models with instanceIdVariable)
    std::string id_col;
    if (!instance_id_variable.empty())
      id_col = field_to_col.count(instance_id_variable) ? field_to_col.at(instance_id_variable) : instance_id_variable;

    // Target column (skip for clustering which has no target)
    // The target column is the InstanceField declaring the mining schema's
    // target. This used to switch to a *different* target field whenever the
    // declared one was a string -- so a classification model with a string
    // target and any second numeric target field silently trained on the wrong
    // column. A model with several targets now falls back only when the
    // declared one has no InstanceField at all, which is the case that
    // fallback was reaching for.
    std::string target_col;
    std::string target_name;  // the field of target_col (P6.28)
    if (!is_clustering && !mining_schema.target.empty) {
      std::string primary_target_field = mining_schema.target.name;
      if (!field_to_col.count(primary_target_field)) {
        for (const auto& mf : mining_schema.miningfields) {
          if (mf.field_usage_type == FieldUsageType::FieldUsageTypeValue::TARGET &&
              field_to_col.count(mf.name)) {
            primary_target_field = mf.name;
            break;
          }
        }
      }
      target_col = field_to_col.count(primary_target_field) ? field_to_col.at(primary_target_field) : primary_target_field;
      target_name = primary_target_field;
    }

    // Check if KNNInputs reference DerivedFields (not directly in InstanceFields)
    uses_derived_inputs = false;
    for (const auto& ki : knn_inputs) {
      if (!field_to_col.count(ki.field_name)) {
        uses_derived_inputs = true;
        break;
      }
    }

    // Build ordered feature columns for direct (non-derived) KNNInputs
    std::vector<std::string> feat_cols;
    if (!uses_derived_inputs) {
      feat_cols.reserve(knn_inputs.size());
      for (const auto& ki : knn_inputs)
        feat_cols.push_back(field_to_col.at(ki.field_name));
    }

    // The MiningFields a training cell reaches a KNNInput through: the
    // KNNInputs and, transitively, every field their DerivedFields read. The
    // distance aggregates over the KNNInputs alone (KNN.html: they "define the
    // fields used to query the k-NN model"; the TrainingInstances "will have
    // to be transformed together with the KNNInputs"), so only a cell of one
    // of these can make the result invalid (D65).
    std::vector<const MiningField*> knn_reached;
    if (uses_derived_inputs) {
      std::unordered_set<std::string> reached;
      std::vector<std::string> pending;
      for (const auto& ki : knn_inputs) pending.push_back(ki.field_name);
      while (!pending.empty()) {
        std::string name = std::move(pending.back());
        pending.pop_back();
        if (!reached.insert(name).second) continue;
        if (transformation_dictionary.contains(name))
          for (const auto& input : transformation_dictionary[name].expression->inputs) pending.push_back(input);
      }
      for (const auto& mf : mining_schema.miningfields)
        if (reached.count(mf.name)) knn_reached.push_back(&mf);
    }

    // The target MiningField's replacement texts (training_target).
    const ReplacementTexts target_texts = replacement_texts(node, target_name);

    // Read rows from InlineTable
    std::vector<Eigen::VectorXd> rows;
    std::vector<std::uint8_t> missing(knn_inputs.size(), 0);
    size_t row_number = 0;
    for (const auto& xml_row : ti.get_child("InlineTable").get_childs("row")) {
      ++row_number;
      if (uses_derived_inputs) {
        // Apply LocalTransformations to compute derived features from raw training data.
        // The training instances "will also need to be transformed together
        // with the k-NN input" (KNN.html, InstanceField), and "All data
        // entering a model must pass through the MiningSchema"
        // (MiningSchema.html): each MiningField's cell (not of usage target
        // or group, the fields MiningSchema::prepare reads) is read by
        // training_cell, the direct path's reader (design item P6.71, B90):
        // a cell is the document's own data, not an input (D54), read as
        // document text (Value::document, §3.4 K1), so an integer field's
        // "2.0" is 2, where the input reader (D42) found it malformed and,
        // under returnInvalid, refused the document; JPMML 1.7.7 loads it
        // (probe p6zg/p6_71_knn_derived_cells/probe int_20_derived: 1.0, 2.0,
        // 3.0, 3.0). An empty cell (no text, or blanks only on a categorical
        // string field, P6.6) is missing, as before (the empty-input rule of
        // P6.8, B37, is for the caller's inputs only). A cell invalid under
        // returnInvalid, by default or written (D74, as the direct path),
        // makes every record an invalid result: "when an invalid input is
        // encountered, the model should return a value indicating an invalid
        // result has been returned" (P6.24, B79, D65; JPMML 1.7.7 alike, it
        // loads the document and fails every evaluation, ValueCheckException
        // "Field "x" cannot accept invalid value 20.0"). Only a cell that
        // reaches a KNNInput (knn_reached) is an input of that computation; a
        // column no KNNInput reads is transformed into nothing the model
        // scores with, so its invalid cell leaves the result valid (JPMML
        // 1.7.7 alike when no field of the model reads the column; it fails
        // every record when a DerivedField that no KNNInput reads does, D65).
        // A malformed cell under returnInvalid or asIs is a load error, as
        // before.
        Sample train_sample = base_sample;
        for (const auto& mf : mining_schema.miningfields) {
          if (mf.field_usage_type.value == FieldUsageType::FieldUsageTypeValue::TARGET ||
              mf.field_usage_type.value == FieldUsageType::FieldUsageTypeValue::GROUP)
            continue;
          const auto col = field_to_col.find(mf.name);
          const std::string text = col != field_to_col.cend() && xml_row.exists_child(col->second)
                                       ? xml_row.get_child(col->second).value()
                                       : std::string();
          const bool reaches = std::find(knn_reached.cbegin(), knn_reached.cend(), &mf) != knn_reached.cend();
          train_sample[mf.index].value = training_cell(mf, mf.input_text(text), mf.datatype, row_number, reaches);
        }
        if (!transformation_dictionary.empty)
          for (const auto& df_name : derivedfields_dag)
            transformation_dictionary[df_name].prepare(train_sample);

        // Extract KNNInput values from the transformed sample
        Eigen::VectorXd fv(static_cast<Eigen::Index>(knn_inputs.size()));
        for (size_t i = 0; i < knn_inputs.size(); i++)
          put_training_value(fv, missing, i, train_sample[knn_inputs[i].field_index].value);
        rows.push_back(fv);
      } else {
        // Direct KNNInputs: each cell is read with the field's declared
        // dataType -- the one its query value is read with (the type used to
        // be guessed from the text, so a string field holding "10" stored the
        // number 10 while a query "10" got the field's string code; JPMML
        // 1.7.7 parses the cell with the field's type) -- and passes through
        // the KNNInput's MiningField, as the derived path's cells do
        // (direct_cell; P6.33, B80).
        Eigen::VectorXd fv(static_cast<Eigen::Index>(feat_cols.size()));
        for (size_t i = 0; i < feat_cols.size(); i++)
          put_training_value(fv, missing, i, direct_cell(ti, xml_row, feat_cols[i], i, row_number));
        rows.push_back(fv);
      }
      for (size_t i = 0; i < knn_inputs.size(); i++) training_missing.push_back(missing[i]);
      for (size_t i = 0; i < knn_inputs.size(); i++) has_missing_training = has_missing_training || missing[i];

      // Read target value (classification/regression), through the target's
      // MiningField (training_target; P6.33, B89).
      if (!target_col.empty()) {
        std::optional<std::string> target = training_target(xml_row, target_col, target_name, target_texts, row_number);
        target_missing.push_back(!target.has_value());
        has_missing_target = has_missing_target || !target.has_value();
        training_targets.push_back(target ? std::move(*target) : std::string());
      } else {
        target_missing.push_back(0);
        training_targets.push_back("");
      }

      // Read instance ID (clustering)
      if (!id_col.empty() && xml_row.exists_child(id_col))
        training_instance_ids.push_back(xml_row.get_child(id_col).value());
      else
        training_instance_ids.push_back(std::to_string(training_instance_ids.size() + 1));
    }

    // Build training matrix
    if (!rows.empty()) {
      training_features.resize(static_cast<Eigen::Index>(rows.size()), static_cast<Eigen::Index>(knn_inputs.size()));
      for (size_t i = 0; i < rows.size(); i++) training_features.row(static_cast<Eigen::Index>(i)) = rows[i];
    }
    if (!has_missing_training) training_missing.clear();
    if (!has_missing_target) target_missing.clear();
  }

  // One training value into the row being built: a present value as the
  // number the distance compares (under a binary measure a string is the
  // boolean it reads as, as the query's value is: B3, D15), a missing one
  // marked in `missing` (D75), its entry a NaN that find_k_nearest never
  // reads (query_meets_missing_training answers first).
  void put_training_value(Eigen::VectorXd& fv, std::vector<std::uint8_t>& missing, size_t i, const Value& value) const {
    missing[i] = value.is_missing() ? 1 : 0;
    if (value.is_missing())
      fv[static_cast<Eigen::Index>(i)] = std::numeric_limits<double>::quiet_NaN();
    else if (std::find(binary_string_inputs.cbegin(), binary_string_inputs.cend(), i) != binary_string_inputs.cend())
      fv[static_cast<Eigen::Index>(i)] = cpmml::binary_measure::of_string_value(value);
    else
      fv[static_cast<Eigen::Index>(i)] = value.as_double();
  }

  // Where a training cell's value came from, after its MiningField
  // (treat_cell): the cell itself, a missingValueReplacement, an
  // invalidValueReplacement, an outlier bound, or no value.
  enum class CellSource { CELL, MISSING_REPLACEMENT, INVALID_REPLACEMENT, LOW_VALUE, HIGH_VALUE, MISSING };
  struct TreatedCell {
    Value value;
    CellSource source = CellSource::CELL;
    bool invalid = false;    // invalid under returnInvalid, default or written
    bool malformed = false;  // no value of the type under returnInvalid or asIs
  };

  // A training cell's text `text` (a categorical string's already without its
  // trailing blanks) through the MiningField `field`, in the order of
  // MiningSchema::prepare_field and treat_value (P6.14), with the cell read
  // as document text (Value::document, §3.4 K1, as it always was: an integer
  // field's "9.0" is 9; a cell is the document's data, not an input, D54):
  //  - an absent or empty cell (D54) and a DataDictionary missing marker, by
  //    text or, once read, by value (P6.4, P6.13), are missing:
  //    missingValueReplacement, "If this attribute is specified then a
  //    missing input value is automatically replaced by the given value";
  //  - text that is no value of the type is invalid (MiningSchema.html:
  //    "Invalid values are defined in PMML as those values not explicitly
  //    defined as valid or missing in DataField"; P6.8): asMissing and asValue
  //    replace it; under returnInvalid and asIs it has no value (`malformed`,
  //    the caller's to judge);
  //  - a value outside the field's Values or Intervals is invalid: under
  //    returnInvalid, default or written, `invalid` (returnInvalid "specifies
  //    that, when an invalid input is encountered, the model should return a
  //    value indicating an invalid result has been returned"); "asIs means to
  //    use the input without modification"; asMissing "specifies that an
  //    invalid input value should be treated as a missing value"; asValue
  //    "specifies that an invalid input value should be replaced with the
  //    value specified by attribute invalidValueReplacement";
  //  - a valid value takes the outlier treatment: asExtremeValues "outlier
  //    values are changed to a specific high or low value defined in
  //    MiningField", asMissingValues "outlier values are treated as if they
  //    were missing".
  static TreatedCell treat_cell(const MiningField& field, std::string_view text, const DataType& type) {
    using Method = InvalidValueTreatmentMethod::InvalidValueTreatmentMethodValue;
    const auto missing = [&field] {
      return TreatedCell{field.handle_missing(),
                         field.hasMissingReplacement ? CellSource::MISSING_REPLACEMENT : CellSource::MISSING};
    };
    const auto replaced_invalid = [&field, &missing] {
      if (field.invalidvalue_treatmentmethod.value == Method::AS_MISSING) return missing();
      return TreatedCell{field.invalidvalue_replacement, CellSource::INVALID_REPLACEMENT};
    };
    if (text.empty() || field.is_missing_marker(text)) return missing();
    const Method method = field.invalidvalue_treatmentmethod.value;
    if (!field.is_value_of_type(text)) {
      if (method == Method::AS_MISSING || method == Method::AS_VALUE) return replaced_invalid();
      TreatedCell cell;
      cell.malformed = true;
      return cell;
    }
    TreatedCell cell{Value::document(text, type), CellSource::CELL};
    if (field.is_missing_value(cell.value)) return missing();
    if (field.is_invalid(cell.value)) {
      if (!field.hasInvalidTreatment || method == Method::RETURN_INVALID) {
        cell.invalid = true;
        return cell;
      }
      if (method == Method::AS_IS) return cell;
      return replaced_invalid();
    }
    if (field.hasOutlierTreatment && field.is_outlier(cell.value)) {
      switch (field.outliertreatmentmethod.value) {
        case OutlierTreatmentMethod::OutlierTreatmentMethodValue::AS_MISSING_VALUES:
          return missing();
        case OutlierTreatmentMethod::OutlierTreatmentMethodValue::AS_EXTREME_VALUES: {
          const bool low = cell.value.as_double() < field.low_value.as_double();
          return TreatedCell{field.handle_outlier(cell.value), low ? CellSource::LOW_VALUE : CellSource::HIGH_VALUE};
        }
        default:
          break;
      }
    }
    return cell;
  }

  void record_invalid_training(const std::string& name, size_t row_number, std::string_view text) {
    if (invalid_training.empty())
      invalid_training = "Invalid value for field: " + name + " (training instance " + std::to_string(row_number) +
                         ", \"" + std::string(text) + "\")";
  }

  // The value of a direct KNNInput's training cell (KNNInputs that are all
  // InstanceFields: the cell is the KNNInput's own value), read through the
  // KNNInput's MiningField as the derived path reads its cells through
  // MiningSchema::prepare (P6.33, B80). MiningSchema.html: "All data entering
  // a model must pass through the MiningSchema"; KNN.html, InstanceField:
  // "If a DerivedField is used and isTransformed is false, the training
  // instances will also need to be transformed together with the k-NN
  // input", so a cell is treated as the k-NN input it is compared with
  // (treat_cell). An invalid cell under returnInvalid, by default or
  // written, makes every record an invalid result (invalid_training; D65:
  // the cell is an input of every record's computation), and the document
  // loads: an explicit returnInvalid too, since such a document loads today,
  // where the derived path keeps its load error (D74). Text that is no value
  // of the type under returnInvalid or asIs is the load error it was
  // (Value::document's ParsingException; P6.24 (a)). A missing value stays
  // missing (D75). JPMML 1.7.7 passes the cells through the MiningSchema
  // alike (probes p6h/p6_33_knn_datafield_cells/probe fx_*), but refuses an
  // empty cell (D54) and reads an integer cell strictly ("8.5" refused,
  // D22).
  //
  // A KNNInput no MiningField declares (a LocalTransformations DerivedField
  // that an InstanceField names too) and one of usage target or group, which
  // MiningSchema::prepare does not read, keep the plain document read.
  Value direct_cell(const XmlNode& ti, const XmlNode& row, const std::string& column, size_t i, size_t row_number) {
    const std::string& name = knn_inputs[i].field_name;
    const std::string text =
        row.exists_child(column) ? cpmml::bind::category_text(ti, name, row.get_child(column).value()) : std::string();
    const MiningField* field = mining_schema.contains(name) ? &mining_schema[name] : nullptr;
    if (field && (field->field_usage_type.value == FieldUsageType::FieldUsageTypeValue::TARGET ||
                  field->field_usage_type.value == FieldUsageType::FieldUsageTypeValue::GROUP))
      field = nullptr;
    if (!field) return Value::document(text, knn_input_types[i]);
    return training_cell(*field, text, knn_input_types[i], row_number, true);
  }

  // A training cell's value through its MiningField `field`, the one reader
  // of the direct path (direct_cell) and the derived path
  // (parse_training_instances; design item P6.71, B90): `text` is the cell
  // as the field reads it (a categorical string's without its trailing
  // blanks), read as document text by treat_cell. A cell invalid under
  // returnInvalid, by default or written, makes every record an invalid
  // result when the field reaches a KNNInput (`reaches`; D65, D74); text
  // that is no value of the type under returnInvalid or asIs throws
  // Value::document's ParsingException, a load error.
  Value training_cell(const MiningField& field, std::string_view text, const DataType& type, size_t row_number,
                      bool reaches) {
    TreatedCell cell = treat_cell(field, text, type);
    if (cell.malformed) return Value::document(text, type);  // throws, as it always did
    if (cell.invalid && reaches) record_invalid_training(field.name, row_number, text);
    return std::move(cell.value);
  }

  // The texts a target's replacements are written with (training_target).
  struct ReplacementTexts {
    std::string missing, invalid, low, high;
  };
  static ReplacementTexts replacement_texts(const XmlNode& model, const std::string& target) {
    ReplacementTexts texts;
    if (target.empty() || !model.exists_child("MiningSchema")) return texts;
    for (const auto& mf : model.get_child("MiningSchema").get_childs("MiningField")) {
      if (mf.get_attribute("name", "") != target) continue;
      texts.missing = mf.get_attribute("missingValueReplacement", "");
      texts.invalid = mf.get_attribute("invalidValueReplacement", "");
      texts.low = mf.get_attribute("lowValue", "");
      texts.high = mf.get_attribute("highValue", "");
      break;
    }
    return texts;
  }

  // A training target cell through the target's MiningField (design item
  // P6.33, B89): MiningSchema.html, "All data entering a model must pass
  // through the MiningSchema", and the training target values are data the
  // model computes its prediction from (KNN.html: "the predicted value is
  // computed based on the target values of the nearest neighbors"); the
  // target's actual value goes through it too (P6.18, P6.27). The steps are
  // treat_cell's. The result is the target's text, as training_targets holds
  // it (regress reads it as a number, classify compares it with the classes):
  //  - the cell's own text (a categorical string's without its trailing
  //    blanks, P6.28, target_category_text) when the MiningField keeps it;
  //  - a replacement's text: a string target's the replacement value's (read
  //    without trailing blanks by MiningField when the target is a
  //    categorical string), any other target's the attribute as the document
  //    writes it (missingValueReplacement, invalidValueReplacement, lowValue,
  //    highValue), as a class is the document's text;
  //  - no value (nullopt) for a missing target (D75);
  //  - an invalid cell under returnInvalid, default or written, makes every
  //    record an invalid result (invalid_training), as a KNNInput's does
  //    (D65, D74): the document loads, as it does today; text that is no
  //    value of the type under returnInvalid or asIs too (it loaded and
  //    failed every record that reached the instance, "abc" is not a valid
  //    double; JPMML 1.7.7 fails every evaluation: ValueCheckException under
  //    returnInvalid, NumberFormatException under asIs).
  // JPMML 1.7.7 alike (probes tc_*, tr_*): the asValue replacement, the
  // missing replacement of a marker, the outlier bound, and every evaluation
  // failing for an invalid target cell; it refuses an empty cell (D54) and
  // fails on a missing target without a replacement (NullPointerException,
  // D75). A target no MiningField declares keeps the plain read.
  std::optional<std::string> training_target(const XmlNode& row, const std::string& column, const std::string& name,
                                             const ReplacementTexts& texts, size_t row_number) {
    const bool present = row.exists_child(column);
    std::string text = present ? cpmml::bind::target_category_text(row, row.get_child(column).value(), name) : "";
    if (!mining_schema.contains(name)) return text;
    const MiningField& field = mining_schema[name];
    TreatedCell cell = treat_cell(field, text, field.datatype);
    if (cell.invalid || cell.malformed) {
      record_invalid_training(name, row_number, text);
      return text;
    }
    const bool string_target = field.datatype.value == DataType::DataTypeValue::STRING;
    switch (cell.source) {
      case CellSource::CELL:
        return text;
      case CellSource::MISSING:
        return std::nullopt;
      case CellSource::MISSING_REPLACEMENT:
        return string_target ? std::string(cell.value.text()) : texts.missing;
      case CellSource::INVALID_REPLACEMENT:
        return string_target ? std::string(cell.value.text()) : texts.invalid;
      case CellSource::LOW_VALUE:
        return texts.low;
      case CellSource::HIGH_VALUE:
        return texts.high;
    }
    return text;  // unreachable: the switch is exhaustive
  }

  // --- Query vector ---

  // Every Qi is 1: a NearestNeighborModel has no MissingValueWeights.
  // Under a binary measure every input is present (has_missing_input).
  Query build_query(const Sample& sample) const {
    Query query = ::build_query(sample, knn_inputs, [](size_t) { return 1.0; });
    for (const size_t i : binary_string_inputs)
      query.values[static_cast<Eigen::Index>(i)] =
          cpmml::binary_measure::of_string_value(sample[knn_inputs[i].field_index].value);
    return query;
  }

  bool is_binary_metric() const { return ::is_binary_metric(metric); }

  // "The weights are proportional to the inverse of the distance", with the
  // model's threshold ("a very small positive number to be used for weighted
  // scoring methods to avoid numerical problems when distance ... is zero",
  // default 0.001) added to the distance first, as JPMML does: 1/(d +
  // threshold). This used to be 1/d, capped at 1e10 for d = 0, and ignored
  // threshold. The difference is large only at small distances, but a
  // missing input scales every distance by AdjustM, which 1/d cancels and
  // 1/(d + threshold) does not. A model declaring threshold="0" keeps the
  // old cap for a neighbour exactly on the query.
  double neighbor_weight(double distance, bool weighted) const {
    if (!weighted) return 1.0;

    const double shifted = distance + threshold;
    return shifted > 0.0 ? 1.0 / shifted : 1e10;
  }

  // --- Distance computation (uses shared math/distance.h) ---

  // The query's dissimilarity to one training instance, shared with
  // ClusteringModel (query_dissimilarity in math/distance.h): SumNM over the
  // present KNNInputs, then AdjustM (all Qi = 1). Binary measures are only
  // reached with every input present (has_missing_input).
  //
  // compareFunction="equal" is the spec's c(x,y) = 1 if x = y, 0 otherwise,
  // fed into the measure as it stands. It used to be passed to compute_distance
  // as |c(x,y) - 0| under absDiff, a workaround for the shared field_compare,
  // which turned it into 0-if-equal; field_compare now applies it as written.
  double compute_row_distance(const Query& query, Eigen::Index row) const {
    return query_dissimilarity(metric, minkowski_p, binary_params, knn_inputs, query,
                               [&](size_t i) { return training_features(row, static_cast<Eigen::Index>(i)); });
  }

  // --- K-nearest neighbor search ---

  // False, leaving `neighbors` empty, when the distance to some training
  // instance is undefined (NaN: a binary measure on a value other than 0/1 or
  // with a zero denominator), which is no prediction. A NaN would also break
  // partial_sort's ordering.
  bool find_k_nearest(const Query& query, std::vector<std::pair<double, int>>& neighbors) const {
    const int n = static_cast<int>(training_features.rows());
    std::vector<std::pair<double, int>> distances(n);
    if (has_missing_training && query_meets_missing_training(query)) [[unlikely]]
      return false;
    for (int i = 0; i < n; i++) {
      distances[i] = {compute_row_distance(query, i), i};
      if (std::isnan(distances[i].first)) return false;
    }
    const int kk = std::min(k, n);
    std::partial_sort(distances.begin(), distances.begin() + kk, distances.end());
    neighbors.assign(distances.begin(), distances.begin() + kk);
    return true;
  }

  // Design item P6.33 (B88, D75): whether some training instance has no value
  // for a KNNInput the query has. The comparison measures are the
  // ClusteringModel's (KNN.html, ComparisonMeasure), whose formulas are
  // given for "A data vector Xi, i=1,...,n, where some of the values may be
  // missing" and "A vector of cluster seeds Yi, i=1,...,n, all non missing",
  // with "A summation SumNM(expr_i) that returns the sum of expr_i where the
  // index i ranges from 1 to N where Xi is not missing" (ClusteringModel.html):
  // the reference vector, here the training instance, has no missing value,
  // so c(Xi, Yi) for a present Xi and a missing Yi is undefined, and so is the
  // distance: the record has no prediction, as for any undefined distance
  // (a NaN, below). A KNNInput the query lacks leaves the field out of SumNM,
  // so the training value is not needed then. JPMML 1.7.7 fails the
  // evaluation (NullPointerException, probe fx_marker_asis, fx_asmiss_norep).
  // It used to be the missing Value's as_double(), double_min(), compared as
  // 0 (B88).
  [[gnu::cold]] [[gnu::noinline]] bool query_meets_missing_training(const Query& query) const {
    const size_t n_features = knn_inputs.size();
    const size_t rows = static_cast<size_t>(training_features.rows());
    for (size_t r = 0; r < rows; r++)
      for (const size_t i : query.present)
        if (training_missing[r * n_features + i]) return true;
    return false;
  }

  // --- Classification voting ---

  // One ballot, aligned to `classes`, used both to pick the winner and to
  // report the distribution -- so the two cannot disagree.
  std::vector<double> vote(const std::vector<std::pair<double, int>>& neighbors) const {
    if (neighbors.empty()) throw cpmml::MissingValueException("KNN: no neighbors available for classification");

    const bool weighted = (categorical_method == CategoricalScoring::WEIGHTED_MAJORITY_VOTE);
    std::vector<double> votes(classes.size(), 0.0);
    for (const auto& [dist, idx] : neighbors) {
      const double w = neighbor_weight(dist, weighted);
      const auto it = std::find(classes.cbegin(), classes.cend(), training_targets[idx]);
      if (it != classes.cend()) votes[static_cast<size_t>(std::distance(classes.cbegin(), it))] += w;
    }

    return votes;
  }

  /**
   * The spec's tie-break, which cPMML did not implement at all:
   *
   *   "In case of a tie, the category with the largest number of cases in the
   *    training data is the winner. If multiple categories are tied on the
   *    largest number of cases in the training data, then the category with the
   *    smallest data value (in lexical order) among the tied categories is the
   *    winner."
   *
   * Ties were previously resolved by max_element over an unordered_map, i.e. by
   * hash bucket layout -- not merely non-conformant but not even stable across
   * runs of the same binary.
   */
  size_t argmax(const std::vector<double>& votes) const {
    size_t best = 0;
    for (size_t i = 1; i < votes.size(); i++) {
      if (votes[i] > votes[best]) {
        best = i;
      } else if (votes[i] == votes[best]) {
        if (class_train_counts[i] > class_train_counts[best] ||
            (class_train_counts[i] == class_train_counts[best] && classes[i] < classes[best]))
          best = i;
      }
    }

    return best;
  }

  std::string classify(const std::vector<std::pair<double, int>>& neighbors) const {
    return classes[argmax(vote(neighbors))];
  }

  // --- Regression aggregation ---

  std::string regress(const std::vector<std::pair<double, int>>& neighbors) const {
    if (neighbors.empty()) throw cpmml::MissingValueException("KNN: no neighbors available for regression");
    if (continuous_method == ContinuousScoring::MEDIAN) {
      std::vector<double> vals;
      for (const auto& [dist, idx] : neighbors) vals.push_back(to_double(training_targets[idx]));
      std::sort(vals.begin(), vals.end());
      const size_t mid = vals.size() / 2;
      const double med = (vals.size() % 2 == 0) ? (vals[mid - 1] + vals[mid]) / 2.0 : vals[mid];
      return java::double_text(med);
    }

    const bool weighted = (continuous_method == ContinuousScoring::WEIGHTED_AVERAGE);
    double sum = 0.0, weight_sum = 0.0;
    for (const auto& [dist, idx] : neighbors) {
      const double w = neighbor_weight(dist, weighted);
      sum += w * to_double(training_targets[idx]);
      weight_sum += w;
    }
    return java::double_text(weight_sum > 0.0 ? sum / weight_sum : 0.0);
  }
};

#endif
