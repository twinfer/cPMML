
/*******************************************************************************
 * Copyright 2026 Khalid Daoud. All rights reserved.
 * Author: Khalid Daoud
 *******************************************************************************/

#ifndef CPMML_NEURALNETWORKMODEL_H
#define CPMML_NEURALNETWORKMODEL_H

#include <Eigen/Dense>
#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

#include "bind/load_scope.h"
#include "core/datadictionary.h"
#include "core/derivedfield.h"
#include "core/internal_model.h"
#include "core/miningfunction.h"
#include "core/target.h"
#include "core/transformationdictionary.h"
#include "core/xmlnode.h"
#include "neuralactivation.h"
#include "regressionmodel/regressionscore.h"

/**
 * @class NeuralNetworkModel
 *
 * Implementation of InternalModel representing a <a
 * href="http://dmg.org/pmml/v4-4/NeuralNetwork.html">PMML NeuralNetworkModel</a>.
 *
 * Forward pass is computed with Eigen matrix-vector operations.
 * Supports all 14 PMML activation functions, softmax/simplemax normalization,
 * classification (argmax over output neurons) and regression.
 */
class NeuralNetworkModel : public InternalModel {
 public:
  // --- Nested types ---

  struct NeuralInput {
    std::string id;
    DerivedField derived_field;
  };

  struct Layer {
    Eigen::MatrixXd weights;  // [n_neurons x n_inputs_to_layer]; RBF centers when radial_basis
    Eigen::VectorXd biases;   // [n_neurons]
    NeuralActivationType activation;
    double threshold;
    NeuralNormalization normalization = NeuralNormalization::NONE;
    bool radial_basis = false;
    Eigen::VectorXd widths;     // [n_neurons], RBF only
    Eigen::VectorXd altitudes;  // [n_neurons], RBF only
    Eigen::VectorXd fan_ins;    // [n_neurons], RBF only: number of Con elements
    std::vector<std::string> output_ids;
  };

  struct NeuralOutput {
    std::string output_neuron;
    std::string target_category;
    // Inverse of a NormContinuous on the NeuralOutput DerivedField: the network
    // works in normalized space, the prediction must come back in target scale.
    std::vector<double> norm;
    std::vector<double> orig;
  };

  // --- Members ---

  NeuralActivationType default_activation;
  double default_threshold;
  double default_width;
  double default_altitude;
  NeuralNormalization model_normalization = NeuralNormalization::NONE;

  std::vector<NeuralInput> neural_inputs;
  std::vector<Layer> layers;
  // The model's target's NeuralOutputs and classes (P6.46: those that decode
  // it, bind::neural_output_target).
  std::vector<NeuralOutput> neural_outputs;
  std::vector<std::string> classes;

  // Design item P6.46 (B118, B117; D95): each target MiningField after the
  // first, in document order (bind::target_mining_fields): its position k is
  // that of its prediction in InternalScore::Targets::others[k - 1] (P6.48).
  // It is decoded from its own NeuralOutputs and finished by its own Target,
  // written as its dataType writes it, as the model's target is
  // (InternalModel::finish); `predicted` false: the network does not predict
  // it (binder W-NEURAL-TARGET-UNEXPOSED), so its prediction and its
  // OutputFields have no value. A target without outputs (binder
  // W-NEURAL-TARGET-NO-OUTPUT) is `predicted` with `outputs` empty: the
  // network gives it no prediction, so its Target's priors or defaultValue
  // apply, else it has none (decided 2026-11-27 after P6.48, (20)).
  struct OtherTarget {
    std::string name;
    bool predicted = false;
    std::vector<NeuralOutput> outputs;
    std::vector<std::string> classes;
    Target target;
    Shown shown = Shown::AS_IS;
    java::Kind shown_kind = java::Kind::DOUBLE;
    cpmml::fn::DeclaredCast cast;
  };
  std::vector<OtherTarget> other_targets;

  // Prebuilt: output neuron id → index in last layer output vector
  std::unordered_map<std::string, size_t> output_id_to_idx;

  // --- Constructors ---

  NeuralNetworkModel() = default;

  NeuralNetworkModel(const XmlNode& node, const DataDictionary& data_dictionary,
                     const TransformationDictionary& transformation_dictionary, const std::shared_ptr<Indexer>& indexer)
      : InternalModel(node, data_dictionary, transformation_dictionary, indexer),
        default_activation(read_enum(node, "activationFunction", ACTIVATION_FUNCTION_TABLE)),
        default_threshold(node.get_double_attribute("threshold", 0.0)),
        default_width(node.get_double_attribute("width", 1.0)),
        default_altitude(node.get_double_attribute("altitude", 1.0)),
        model_normalization(read_enum(node, "normalizationMethod", NN_NORMALIZATION_TABLE, NeuralNormalization::NONE)) {
    parse_neural_inputs(node.get_child("NeuralInputs"), indexer);
    parse_layers(node);
    parse_neural_outputs(node, node.get_child("NeuralOutputs"), data_dictionary);
    finish_other_targets(node, indexer);

    if (mining_function.value == MiningFunction::MiningFunctionType::CLASSIFICATION)
      for (const auto& no : neural_outputs) classes.push_back(no.target_category);
    else
      classes.push_back(mining_schema.target.name);
    for (OtherTarget& other : other_targets) {
      if (mining_function.value == MiningFunction::MiningFunctionType::CLASSIFICATION)
        for (const auto& no : other.outputs) other.classes.push_back(no.target_category);
      else
        other.classes.push_back(other.name);
    }

    // Build output lookup map (avoid rebuilding per score call)
    if (!layers.empty()) {
      const auto& last_ids = layers.back().output_ids;
      for (size_t i = 0; i < last_ids.size(); i++) output_id_to_idx[last_ids[i]] = i;
    }
  }

  // --- Scoring ---

  // A NeuralInput whose value is missing makes the model yield no prediction.
  // The NeuralNetwork spec says nothing about missing inputs and the network
  // has no arithmetic for one; JPMML 1.7.7 returns no prediction, for
  // regression and classification alike, whether the NeuralInput is a plain
  // FieldRef, a NormContinuous or NormDiscrete without mapMissingTo, a
  // NormContinuous outlier under outliers="asMissingValues", or an input no
  // neuron is connected to. A NeuralInput that defines its own substitute
  // (mapMissingTo, or missingValueReplacement in MiningSchema, applied
  // earlier) is not missing and scores normally.
  //
  // The prediction is the model's target's (P6.42, bind::target_mining_field),
  // decoded from its own NeuralOutputs only (P6.46, neural_outputs); with none
  // the network gives it no prediction, so its Target's priors or
  // defaultValue apply (InternalModel::finish), else it has none (binder
  // W-NEURAL-TARGET-NO-OUTPUT, D95 (b), decision (20)). A layer whose
  // simplemax is undefined gives no prediction either (forward_pass, B114,
  // D91). Each other target's prediction is decoded from the same
  // activations (other_targets, P6.46).
  inline std::unique_ptr<InternalScore> score_raw(const Sample& sample) const override {
    Eigen::VectorXd out;
    const bool activated = neural_input_values(sample, out) && forward_pass(out);
    std::unique_ptr<InternalScore> score = activated && !neural_outputs.empty()
                                               ? decode(out, neural_outputs, classes)
                                               : std::make_unique<InternalScore>();
    if (!other_targets.empty()) [[unlikely]]
      score->targets = decode_others(activated ? &out : nullptr);
    return score;
  }

  inline std::string predict_raw(const Sample& sample) const override {
    Eigen::VectorXd out;
    if (neural_outputs.empty() || !neural_input_values(sample, out) || !forward_pass(out)) return "";
    std::vector<double> scores = collect_scores(out, neural_outputs);

    if (mining_function.value == MiningFunction::MiningFunctionType::CLASSIFICATION) {
      size_t best = std::max_element(scores.begin(), scores.end()) - scores.begin();
      return classes[best];
    }

    return java::double_text(scores[0]);
  }

 private:
  // The prediction of one target from the last layer's activations `out`:
  // its outputs' activations, denormalized; the class of the first largest
  // one (classification, NeuralNetwork.html: "If there is no unique neuron
  // with maximal activation then the predicted value is the first output
  // neuron with maximal activation") or the first output's value.
  inline std::unique_ptr<InternalScore> decode(const Eigen::VectorXd& out, const std::vector<NeuralOutput>& outputs,
                                               const std::vector<std::string>& target_classes) const {
    std::vector<double> scores = collect_scores(out, outputs);
    if (mining_function.value == MiningFunction::MiningFunctionType::CLASSIFICATION) {
      size_t best = std::max_element(scores.begin(), scores.end()) - scores.begin();
      return std::make_unique<RegressionScore>(target_classes[best], scores[best], target_classes, scores);
    }
    return std::make_unique<RegressionScore>(java::double_text(scores[0]), scores[0], target_classes, scores);
  }

  // The other targets' predictions (P6.46, P6.48 InternalScore::Targets),
  // each after its own Target and written as its dataType writes it, as
  // InternalModel::finish does the model's target's; `out` null: the record
  // has no activations (a missing input, an undefined simplemax), so each
  // target's Target alone predicts (priors, defaultValue), as the model's
  // target's does. A target the network does not predict has none (null).
  // Finished with its displayValue (display = true): its predictedValue
  // OutputFields read the raw class (raw_score), its predictedDisplayValue
  // ones the displayValue, whether the network is scored on its own or as a
  // segment (JPMML 1.7.7 reports a segment's displayValue in its own
  // OutputFields).
  std::shared_ptr<InternalScore::Targets> decode_others(const Eigen::VectorXd* out) const {
    auto targets = std::make_shared<InternalScore::Targets>();
    targets->others.reserve(other_targets.size());
    for (const OtherTarget& other : other_targets) {
      if (!other.predicted) {
        targets->others.emplace_back();
        continue;
      }
      std::shared_ptr<InternalScore> score = out && !other.outputs.empty()
                                                 ? std::shared_ptr<InternalScore>(decode(*out, other.outputs, other.classes))
                                                 : std::make_shared<InternalScore>();
      other.target(*score, true);
      present_as(*score, other.shown, other.shown_kind, other.cast, other.name);
      targets->others.push_back(std::move(score));
    }
    return targets;
  }

  // --- Parse helpers ---

  void parse_neural_inputs(const XmlNode& inputs_node, const std::shared_ptr<Indexer>& indexer) {
    for (const auto& ni : inputs_node.get_childs("NeuralInput")) {
      NeuralInput input;
      input.id = ni.required_attribute("id");
      input.derived_field = DerivedField(ni.get_child("DerivedField"), indexer);
      neural_inputs.push_back(std::move(input));
    }
  }

  void parse_layers(const XmlNode& model_node) {
    // prev_id_to_idx: maps each neuron id in the previous "level" to its
    // column index in the weight matrix of the next layer.
    std::unordered_map<std::string, size_t> prev_id_to_idx;
    for (size_t i = 0; i < neural_inputs.size(); i++) prev_id_to_idx[neural_inputs[i].id] = i;

    for (const auto& layer_node : model_node.get_childs("NeuralLayer")) {
      auto neuron_nodes = layer_node.get_childs("Neuron");
      const size_t n = neuron_nodes.size();
      const size_t prev_n = prev_id_to_idx.size();

      const NeuralActivationType act = read_enum(layer_node, "activationFunction", ACTIVATION_FUNCTION_TABLE,
                                                 default_activation);
      double thr = layer_node.get_double_attribute("threshold", default_threshold);
      double layer_width = layer_node.get_double_attribute("width", default_width);
      double layer_altitude = layer_node.get_double_attribute("altitude", default_altitude);
      // A layer without normalizationMethod inherits the model-level one.
      const NeuralNormalization norm =
          read_enum(layer_node, "normalizationMethod", NN_NORMALIZATION_TABLE, model_normalization);

      Eigen::MatrixXd W = Eigen::MatrixXd::Zero(n, prev_n);
      Eigen::VectorXd b = Eigen::VectorXd::Zero(n);
      Eigen::VectorXd widths = Eigen::VectorXd::Constant(n, layer_width);
      Eigen::VectorXd altitudes = Eigen::VectorXd::Constant(n, layer_altitude);
      Eigen::VectorXd fan_ins = Eigen::VectorXd::Zero(n);
      std::vector<std::string> output_ids;
      std::unordered_map<std::string, size_t> curr_id_to_idx;

      for (size_t i = 0; i < n; i++) {
        const auto& neuron = neuron_nodes[i];
        std::string nid = neuron.required_attribute("id");
        output_ids.push_back(nid);
        curr_id_to_idx[nid] = i;

        if (neuron.exists_attribute("bias")) b[i] = neuron.required_double_attribute("bias");
        widths[i] = neuron.get_double_attribute("width", layer_width);
        altitudes[i] = neuron.get_double_attribute("altitude", layer_altitude);

        for (const auto& con : neuron.get_childs("Con")) {
          const std::string from = con.required_attribute("from");
          const auto it = prev_id_to_idx.find(from);
          if (it != prev_id_to_idx.end()) W(i, it->second) = con.required_double_attribute("weight");
          fan_ins[i] += 1.0;
        }
      }

      const bool radial_basis = act == NeuralActivationType::RADIALBASIS;
      layers.push_back({std::move(W), std::move(b), act, thr, norm, radial_basis, std::move(widths),
                        std::move(altitudes), std::move(fan_ins), std::move(output_ids)});
      prev_id_to_idx = std::move(curr_id_to_idx);
    }
  }

  // Design item P6.46 (B118, B117; D95): each NeuralOutput decodes the target
  // its field names (bind::neural_output_target: NeuralNetwork.html, "the
  // computed activation of the output neurons is compared with the
  // normalized values of the corresponding target fields"; an output of no
  // field or of a field that is no target is the model's target's): the
  // model's target's are neural_outputs, which its prediction is decoded
  // from, each other target's its OtherTarget's. They were all decoded as the
  // target's: two targets y1, y2 of classes a, b gave y1 four classes, the
  // probability of a being y2's and the winner any of the four (B118), and
  // nothing predicted y2 (B117). A target the binder does not let the
  // network predict (W-NEURAL-TARGET-UNEXPOSED: decoding it would fail a
  // load check the document never met before) is neither decoded nor
  // checked.
  void parse_neural_outputs(const XmlNode& model_node, const XmlNode& outputs_node,
                            const DataDictionary& data_dictionary) {
    const pugi::xml_node model = model_node.xml();
    const std::vector<pugi::xml_node> targets = cpmml::bind::target_mining_fields(model.child("MiningSchema"));
    if (targets.size() > 1) {
      const cpmml::bind::LoadScope* scope = cpmml::bind::LoadScope::current();
      if (!scope) throw std::logic_error("P6.46: NeuralNetwork targets read outside a model load");
      for (std::size_t k = 1; k < targets.size(); k++) {
        OtherTarget other;
        other.name = targets[k].attribute("name").value();
        other.predicted = scope->binder().neural_predicts(model, other.name);
        other_targets.push_back(std::move(other));
      }
    }
    // P6.28: two NeuralOutputs of one target whose NormDiscrete value reads
    // as one class are a load error (bind/load_scope.h
    // require_distinct_target_classes), each target's read by that target.
    std::vector<XmlNode> discrete;
    std::vector<std::vector<XmlNode>> other_discrete(other_targets.size());
    // Their target fields (NormDiscrete@field) and classes, for P6.39 below.
    std::vector<std::pair<std::string_view, std::string>> discrete_classes;
    for (const auto& no : outputs_node.get_childs("NeuralOutput")) {
      const std::size_t k = cpmml::bind::neural_output_target(model, no.xml());
      if (k > 0 && !other_targets[k - 1].predicted) continue;
      const std::string& name = k == 0 ? mining_schema.target.name : other_targets[k - 1].name;
      NeuralOutput output;
      output.output_neuron = no.required_attribute("outputNeuron");

      XmlNode df = no.get_child("DerivedField");
      if (df.exists_child("NormDiscrete")) {
        // P6.28: a categorical string target's class without its trailing
        // blanks (bind/load_scope.h target_category_text), by its target.
        const XmlNode nd = df.get_child("NormDiscrete");
        output.target_category = k == 0 ? cpmml::bind::target_category_text(nd, nd.required_attribute("value"))
                                        : cpmml::bind::target_category_text(nd, nd.required_attribute("value"), name);
        (k == 0 ? discrete : other_discrete[k - 1]).push_back(nd);
        discrete_classes.emplace_back(nd.xml().attribute("field").value(), output.target_category);
      } else {
        output.target_category = name;
        if (df.exists_child("NormContinuous"))
          for (const auto& linear_norm : df.get_child("NormContinuous").get_childs("LinearNorm")) {
            output.orig.push_back(linear_norm.required_double_attribute("orig"));
            output.norm.push_back(linear_norm.required_double_attribute("norm"));
          }
      }

      (k == 0 ? neural_outputs : other_targets[k - 1].outputs).push_back(std::move(output));
    }
    cpmml::bind::require_distinct_target_classes(discrete, "value", "the NeuralOutputs");
    for (std::size_t k = 0; k < other_discrete.size(); k++)
      cpmml::bind::require_distinct_target_classes(
          other_discrete[k], "value",
          "the NeuralOutputs of target " + cpmml::bind::detail::quoted_escaped(other_targets[k].name),
          other_targets[k].name);
    // P6.39 (B106, D84): one NeuralOutput per class of each target field
    // (bind/load_scope.h require_one_entry_per_class). Each output neuron's
    // activation is one probability, keyed by its class: two outputs of one
    // class gave it the last one's while a softmax layer counted both. The
    // outputs are grouped by NormDiscrete@field (NeuralNetwork.html: "the
    // corresponding target fields"): two targets may share a class text
    // (y1 and y2 both {a, b}), which is no duplicate. Each group is compared
    // by its field's dataType (the model's target's, else the DataField's;
    // a field of neither is compared by text).
    for (std::size_t first = 0; first < discrete_classes.size(); first++) {
      const std::string_view field = discrete_classes[first].first;
      bool seen = false;
      for (std::size_t k = 0; k < first && !seen; k++) seen = discrete_classes[k].first == field;
      if (seen) continue;
      std::vector<const std::string*> group;
      for (const auto& [f, c] : discrete_classes)
        if (f == field) group.push_back(&c);
      if (group.size() < 2) continue;
      const std::string name(field);
      DataType datatype(DataType::DataTypeValue::STRING);  // a field of neither: by text
      if (name == target_field.name)
        datatype = target_field.datatype;
      else if (const auto it = data_dictionary.datafields.find(name); it != data_dictionary.datafields.end())
        datatype = it->second.datatype;
      cpmml::bind::require_one_entry_per_class(
          group, [](const std::string* c) { return std::string_view(*c); }, datatype, "NeuralNetwork",
          [&name] { return "NeuralOutputs of field " + cpmml::bind::detail::quoted_escaped(name); },
          "NeuralNetwork.html: \"the scoring procedure must apply the inverse of the normalization in order to "
          "map the neuron activation to a value in the original domain\", and the inverse of two NormDiscrete "
          "outputs of one value of one target field maps two activations onto one class");
    }
  }

  // Design item P6.46: each other target the network predicts is finished
  // by its own Target (bind::neural_target_of: the Target naming it;
  // Targets.html, min, max, rescaleFactor, rescaleConstant and castInteger
  // transform "the predicted value", priorProbability "is used if the
  // prediction logic itself did not produce a result") and written as its
  // dataType writes it (InternalModel::shown_of); a residual OutputField of
  // it reads its actual value through its target MiningField's treatments
  // (other_actuals; MiningSchema.html, the target MiningField "is necessary
  // when: ... The model needs to compute residual values as one of the
  // outputs").
  void finish_other_targets(const XmlNode& model_node, const std::shared_ptr<Indexer>& indexer) {
    for (std::size_t k = 0; k < other_targets.size(); k++) {
      OtherTarget& other = other_targets[k];
      if (!other.predicted) continue;
      const auto field = mining_schema.raw_miningfields.find(other.name);
      MiningSchema own = mining_schema;
      if (field != mining_schema.raw_miningfields.end()) {
        own.target = field->second;
      } else {
        // A target that is no DataField (a segment's, of its MiningModel): typed by its slot.
        const bool known = indexer->contains(other.name);
        own.target = MiningField(other.name, known ? indexer->get_type(other.name)
                                                   : mining_function.value == MiningFunction::MiningFunctionType::CLASSIFICATION
                                                         ? DataType(DataType::DataTypeValue::STRING)
                                                         : DataType(DataType::DataTypeValue::DOUBLE));
      }
      own.target_name = other.name;
      if (const pugi::xml_node t = cpmml::bind::neural_target_of(model_node.xml(), other.name))
        other.target = Target(XmlNode(t), own, transformation_dictionary, mining_function);
      shown_of(mining_function, own.target.datatype, other.shown, other.shown_kind, other.cast);
      if (field == mining_schema.raw_miningfields.end()) continue;
      for (const OutputField& of : output.raw_outputfields)
        if (of.target_position == k + 1 &&
            of.expression_type.value == OutputExpressionType::OutputExpressionTypeValue::RESIDUAL) {
          other_actuals.push_back(field->second);
          break;
        }
    }
  }

  // --- Forward pass ---

  // Applies the NeuralInput DerivedFields and fills x with their values.
  // Returns false, leaving x incomplete, if any of them is missing: the one
  // place the no-prediction rule above is decided.
  bool neural_input_values(const Sample& sample, Eigen::VectorXd& x) const {
    // Build a local mutable sample large enough to hold any new indices
    // that NeuralInput DerivedFields may have registered after base_sample.
    Sample local(indexer->size());
    for (size_t i = 0; i < sample.features.size(); i++) local[i] = sample.features[i];

    x.resize(static_cast<Eigen::Index>(neural_inputs.size()));
    for (size_t i = 0; i < neural_inputs.size(); i++) {
      neural_inputs[i].derived_field.prepare(local);
      const Value& v = local[neural_inputs[i].derived_field.index].value;
      if (v.is_missing()) return false;
      x[static_cast<Eigen::Index>(i)] = v.as_double();
    }
    return true;
  }

  // Replaces x, the NeuralInput activations, by the last layer's outputs.
  // Returns false when a layer's normalization is undefined (simplemax over
  // a sum of 0 or not finite): the record has no prediction.
  bool forward_pass(Eigen::VectorXd& x) const {
    const bool classification = mining_function.value == MiningFunction::MiningFunctionType::CLASSIFICATION;
    // Layer-by-layer forward pass
    for (const auto& layer : layers) {
      Eigen::VectorXd pre(layer.weights.rows());

      if (layer.radial_basis) {
        // RBF neurons: the Con weights are the coordinates of the centre, not
        // a linear combination, and the neuron output is a Gaussian of the
        // distance to it, scaled by altitude^fanIn.
        for (Eigen::Index j = 0; j < layer.weights.rows(); j++) {
          const double squared_distance = (layer.weights.row(j).transpose() - x).squaredNorm();
          const double width = layer.widths[j];
          pre[j] = std::pow(layer.altitudes[j], layer.fan_ins[j]) *
                   std::exp(-squared_distance / (2.0 * width * width));
        }
      } else {
        pre = layer.weights * x + layer.biases;
        for (Eigen::Index j = 0; j < pre.size(); j++)
          pre[j] = apply_activation(pre[j], layer.activation, layer.threshold);
      }

      // Layer normalization. NeuralNetwork.html: "A normalization method
      // softmax ( p j = exp(y j ) / Sum i (exp(y i ) ) ) or simplemax ( p j =
      // y j / Sum i (y i ) ) can be applied to the computed activation
      // values", the network's normalizationMethod or the layer's.
      if (layer.normalization == NeuralNormalization::SOFTMAX) {
        // Shifted by the largest activation, which leaves the quotient as it
        // is and keeps exp from overflowing (y = 1000: 1.0 and 0.0, as JPMML
        // 1.7.7). An infinite activation still gives NaN (inf - inf), as in
        // JPMML 1.7.7.
        const double max_val = pre.maxCoeff();
        Eigen::VectorXd shifted = (pre.array() - max_val).exp();
        pre = shifted / shifted.sum();
      } else if (layer.normalization == NeuralNormalization::SIMPLEMAX) {
        // B114 (P6.46): the quotient for every sum it is defined for, a
        // negative one included (y = (-3, 1): 1.5, -0.5; JPMML 1.7.7
        // alike); over a sum of 0 or one that is not finite it is undefined
        // and the record has no prediction, in a hidden layer as in the
        // output layer (D91, the rule of math/normalizationmethods.h
        // categorical_simplemax; JPMML 1.7.7: UndefinedResultException on a
        // sum of 0, NaN over an infinite one). It divided only by a positive
        // sum and kept the raw activations otherwise. Summed in neuron
        // order, as categorical_simplemax. A quotient keeps its IEEE sign
        // (D83, decision (12u): arithmetic keeps the sign; a regression
        // output 0/-2 is -0.0, as JPMML 1.7.7), but the output layer of a
        // classification network gives class probabilities, and a zero
        // probability is +0 (D91: 0/-2 is 0.0, as JPMML 1.7.7).
        const bool probabilities = classification && &layer == &layers.back();
        double sum = 0;
        for (Eigen::Index j = 0; j < pre.size(); j++) sum += pre[j];
        if (sum == 0 || !std::isfinite(sum)) return false;
        for (Eigen::Index j = 0; j < pre.size(); j++) {
          const double p = pre[j] / sum;
          pre[j] = probabilities && p == 0 ? 0.0 : p;
        }
      }

      x = std::move(pre);
    }

    return true;
  }

  std::vector<double> collect_scores(const Eigen::VectorXd& out, const std::vector<NeuralOutput>& outputs) const {
    std::vector<double> scores;
    scores.reserve(outputs.size());
    for (const auto& no : outputs) {
      const auto it = output_id_to_idx.find(no.output_neuron);
      if (it == output_id_to_idx.end()) {
        scores.push_back(0.0);
        continue;
      }

      scores.push_back(denormalize(no, out[static_cast<Eigen::Index>(it->second)]));
    }
    return scores;
  }

  // Piecewise-linear inverse of the NeuralOutput NormContinuous: maps a value
  // from network space back to target scale, extrapolating from the nearest
  // segment outside the mapped range (NormContinuous outliers="asIs").
  static double denormalize(const NeuralOutput& output, const double value) {
    if (output.norm.size() < 2) return value;

    size_t segment = 0;
    for (size_t i = 0; i + 1 < output.norm.size(); i++) {
      segment = i;
      if (value < output.norm[i + 1]) break;
    }

    const double span = output.norm[segment + 1] - output.norm[segment];
    if (span == 0.0) return output.orig[segment];

    return output.orig[segment] +
           (value - output.norm[segment]) / span * (output.orig[segment + 1] - output.orig[segment]);
  }
};

#endif
