
/*******************************************************************************
 * Copyright 2026 Khalid Daoud. All rights reserved.
 * Author: Khalid Daoud
 *******************************************************************************/

#ifndef CPMML_KNNMODEL_H
#define CPMML_KNNMODEL_H

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>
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
  std::vector<std::string> training_targets;
  std::vector<std::string> training_instance_ids;  // per-instance ID (instanceIdVariable)
  std::vector<std::string> classes;
  std::vector<size_t> class_train_counts;  // aligned to classes; the spec's first tie-break
  // A training instance read through the MiningSchema (KNNInputs over
  // DerivedFields) whose cell, in a field that reaches a KNNInput, is invalid
  // under the default invalidValueTreatment, returnInvalid: the message every
  // record fails with, empty when there is none (P6.24, B79, D65; see
  // parse_training_instances).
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
      std::unordered_set<std::string> seen;
      for (const auto& t : training_targets)
        if (seen.insert(t).second) classes.push_back(t);

      // "the category with the largest number of cases in the training data" --
      // the first tie-break, so the counts have to survive parsing.
      class_train_counts.assign(classes.size(), 0);
      for (const auto& t : training_targets) {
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
    if (mining_function.value != MiningFunction::MiningFunctionType::CLASSIFICATION) return regress(neighbors);

    return classify(neighbors);
  }

  // A record does not validate where the model cannot score any record: a
  // training instance invalid under returnInvalid (invalid_training).
  inline bool validate(const std::unordered_map<std::string, std::string>& sample) const {
    return invalid_training.empty() && InternalModel::validate(sample);
  }

 private:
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

    // Read rows from InlineTable
    std::vector<Eigen::VectorXd> rows;
    size_t row_number = 0;
    for (const auto& xml_row : ti.get_child("InlineTable").get_childs("row")) {
      ++row_number;
      if (uses_derived_inputs) {
        // Apply LocalTransformations to compute derived features from raw training data.
        // A cell is the document's own data, not an input: an empty one (no
        // text, or blanks only on a categorical string field, P6.6) is a
        // missing value, as it was before P6.8 and as the direct path reads
        // it. The empty-input rule of P6.8 (B37: "" is the empty string or a
        // malformed value) is for the caller's inputs only, so a document
        // that loaded keeps loading.
        std::unordered_map<std::string, std::string> raw_input;
        for (const auto& [field, col] : field_to_col) {
          if (!xml_row.exists_child(col)) continue;
          std::string text = xml_row.get_child(col).value();
          const bool empty = mining_schema.contains(field) ? mining_schema[field].input_text(text).empty() : text.empty();
          if (!empty) raw_input[field] = std::move(text);
        }
        Sample train_sample = base_sample;
        // The training instances "will also need to be transformed together
        // with the k-NN input" (KNN.html, InstanceField), and "All data
        // entering a model must pass through the MiningSchema"
        // (MiningSchema.html), so a cell invalid under the default
        // invalidValueTreatment takes returnInvalid: "when an invalid input is
        // encountered, the model should return a value indicating an invalid
        // result has been returned". That input is the document's, part of
        // every record's computation, so every record is an invalid result
        // (score, predict and validate); the document still loads, as it did
        // when the field prepare returns was dropped here and the invalid
        // value scored as given (P6.24, B79, D65). JPMML 1.7.7 alike: it
        // loads the document and fails every evaluation, ValueCheckException
        // "Field "x" cannot accept invalid value 20.0". Only a cell that
        // reaches a KNNInput (knn_reached) is an input of that computation; a
        // column no KNNInput reads is transformed into nothing the model
        // scores with, so its invalid cell leaves the result valid, as before
        // (JPMML 1.7.7 alike when no field of the model reads the column; it
        // fails every record when a DerivedField that no KNNInput reads does,
        // D65). An explicit returnInvalid and a malformed cell throw in
        // prepare, a load error as before; an empty cell is missing (D54).
        if (mining_schema.prepare(train_sample, raw_input) && invalid_training.empty()) {
          for (const MiningField* mf : knn_reached) {
            const auto found = raw_input.find(mf->name);
            if (found == raw_input.cend() || mf->field_usage_type.value == FieldUsageType::FieldUsageTypeValue::TARGET ||
                mf->field_usage_type.value == FieldUsageType::FieldUsageTypeValue::GROUP)
              continue;
            Value scratch;
            if (MiningSchema::prepare_field(*mf, scratch, &found->second)) {
              invalid_training = "Invalid value for field: " + mf->name + " (training instance " +
                                 std::to_string(row_number) + ", \"" + found->second + "\")";
              break;
            }
          }
        }
        if (!transformation_dictionary.empty)
          for (const auto& df_name : derivedfields_dag)
            transformation_dictionary[df_name].prepare(train_sample);

        // Extract KNNInput values from the transformed sample
        Eigen::VectorXd fv(static_cast<Eigen::Index>(knn_inputs.size()));
        for (size_t i = 0; i < knn_inputs.size(); i++)
          fv[static_cast<Eigen::Index>(i)] = train_sample[knn_inputs[i].field_index].value.as_double();
        for (const size_t i : binary_string_inputs)
          fv[static_cast<Eigen::Index>(i)] =
              cpmml::binary_measure::of_string_value(train_sample[knn_inputs[i].field_index].value);
        rows.push_back(fv);
      } else {
        // Direct KNNInputs: read feature columns directly from InlineTable,
        // with the field's declared dataType -- the one its query value is
        // read with. The type used to be guessed from the text, so a string
        // field holding "10" stored the number 10 for the training instance
        // while a query "10" got the field's string code, and the two never
        // compared equal. JPMML 1.7.7 parses the cell with the field's type.
        Eigen::VectorXd fv(static_cast<Eigen::Index>(feat_cols.size()));
        // A categorical string input's cell is read without trailing blanks,
        // as the query's input is (P6.6b, bind/load_scope.h category_text;
        // the derived path above reads the cells through the MiningSchema).
        for (size_t i = 0; i < feat_cols.size(); i++)
          fv[static_cast<Eigen::Index>(i)] =
              Value::document(cpmml::bind::category_text(ti, knn_inputs[i].field_name,
                                                         xml_row.get_child(feat_cols[i]).value()),
                              knn_input_types[i])
                  .as_double();
        // Under a binary measure a string cell is the boolean its text reads
        // as, as the query's value is (B3, D15).
        for (const size_t i : binary_string_inputs)
          fv[static_cast<Eigen::Index>(i)] = cpmml::binary_measure::of_text(xml_row.get_child(feat_cols[i]).value());
        rows.push_back(fv);
      }

      // Read target value (classification/regression)
      if (!target_col.empty() && xml_row.exists_child(target_col))
        // P6.28: a categorical string target's class without its trailing
        // blanks (bind/load_scope.h target_category_text).
        training_targets.push_back(
            cpmml::bind::target_category_text(xml_row, xml_row.get_child(target_col).value(), target_name));
      else
        training_targets.push_back("");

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
    for (int i = 0; i < n; i++) {
      distances[i] = {compute_row_distance(query, i), i};
      if (std::isnan(distances[i].first)) return false;
    }
    const int kk = std::min(k, n);
    std::partial_sort(distances.begin(), distances.begin() + kk, distances.end());
    neighbors.assign(distances.begin(), distances.begin() + kk);
    return true;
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
