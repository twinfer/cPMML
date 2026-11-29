
/*******************************************************************************
 * Copyright 2026 Khalid Daoud. All rights reserved.
 * Author: Khalid Daoud
 *******************************************************************************/

#ifndef CPMML_NEURALNETWORKMODEL_H
#define CPMML_NEURALNETWORKMODEL_H

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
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
    // Design item P6.66 (B119): the Cons from a level before the previous
    // one (a NeuralInput past the first layer, a Neuron of an earlier layer
    // than the previous), in document order: `weights` holds the previous
    // level's only. NeuralNetwork.html: "The neuron identified by from may be
    // part of any layer".
    struct Skip {
      Eigen::Index neuron;  // row in this layer
      std::size_t level;    // 0 the NeuralInputs, l the l-th layer
      Eigen::Index index;   // the node's position in its level
      double weight;        // RBF: the centre's coordinate
    };
    std::vector<Skip> skips;
    // Design item P6.67 (B147, decision (32c)): a radialBasis Neuron that
    // has no Con from some node of the previous level ("partial") takes its
    // squared distance over its own Cons only, every one of them (the
    // previous level's and the earlier levels') in `centres`, in document
    // order, and none in `skips`; a radialBasis Neuron with a Con from every
    // node of the previous level keeps the row of `weights` and `skips`, as
    // before P6.67 (bit for bit). NeuralNetwork.html: "Z = (Sum_i
    // (output(i)-W_i)^2) / (2*width^2) where the sum is taken over all input
    // units, W_i are the coordinates of the center stored in Con elements in
    // place of the weights". Before P6.67 a partial neuron read each node it
    // has no Con from at the coordinate 0.
    std::vector<char> partial;  // [n_neurons]; empty: none
    std::vector<Skip> centres;
    // Design item P6.68 (B150, decision (33c)): a Neuron of a linear sum (any
    // activation but radialBasis) that has no Con from some node of the
    // previous level is partial too; its Cons from the previous level are
    // also in `cons`, in document order (its row of `weights` and `skips`
    // stay as before). NeuralNetwork.html: "Z = Sum( W_i * output(i) ) +
    // bias", "W_i representing the weight on the connection from neuron i":
    // the sum is over the neuron's connections. The row of `weights` holds 0
    // where no Con is, which adds a zero for a finite activation, so a
    // previous level whose activations are all finite keeps the matrix
    // product, bit for bit; one with an infinite or NaN activation gave 0 *
    // inf = NaN there, so a partial neuron then sums its own `cons`
    // (forward_pass). Before P6.68 every neuron took the matrix product for
    // every record, so such a partial neuron gave NaN there.
    std::vector<Skip> cons;
  };

  struct NeuralOutput {
    std::string output_neuron;
    // Design item P6.66 (B120): the layer (from 1) that holds the output
    // neuron and its position there (bind::neural_topology).
    std::size_t level = 0;
    Eigen::Index index = 0;
    // A class probability of a hidden simplemax layer: its zero is +0, as
    // the output layer's (forward_pass, D91).
    bool positive_zero = false;
    std::string target_category;
    // Inverse of a NormContinuous on the NeuralOutput DerivedField: the network
    // works in normalized space, the prediction must come back in target scale.
    std::vector<double> norm;
    std::vector<double> orig;
    // Design item P6.68 (B149, decision (33b)): the NormContinuous elements
    // of the field chain the output reads its target through
    // (bind::neural_output_reads, D118), the output's own first: `norm` and
    // `orig` are the first one's, `then` the later ones', inverted after it
    // in that order (NeuralNetwork.html: "the scoring procedure must apply the
    // inverse of the normalization in order to map the neuron activation to
    // a value in the original domain"). Before P6.68 only the output's own
    // was inverted: a FieldRef of a DerivedField d = NormContinuous of y gave
    // the activation as the prediction.
    struct Linear {
      std::vector<double> norm;
      std::vector<double> orig;
    };
    std::vector<Linear> then;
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

  // Design item P6.66 (B119, B120): a record keeps the activations of every
  // level before the last (forward_pass `levels`) when a Con reads one of
  // them past the next layer or a NeuralOutput reads a layer other than the
  // last; otherwise only the last layer's, as before.
  bool keeps_levels = false;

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
    const cpmml::bind::NeuralTopology topology = read_topology(node);
    parse_layers(node, topology);
    parse_neural_outputs(node, node.get_child("NeuralOutputs"), data_dictionary, topology);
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

    // P6.67: a partial radialBasis neuron's Cons from an earlier level are in
    // `centres` (the p-th layer, from 0, reads level p as its previous one).
    for (size_t p = 0; p < layers.size(); p++) {
      const Layer& layer = layers[p];
      keeps_levels = keeps_levels || !layer.skips.empty() ||
                     std::any_of(layer.centres.begin(), layer.centres.end(),
                                 [p](const Layer::Skip& centre) { return centre.level != p; });
    }
    if (mining_function.value == MiningFunction::MiningFunctionType::CLASSIFICATION) {
      const auto mark = [this](NeuralOutput& no) {
        no.positive_zero =
            no.level != layers.size() && layers[no.level - 1].normalization == NeuralNormalization::SIMPLEMAX;
      };
      std::for_each(neural_outputs.begin(), neural_outputs.end(), mark);
      for (OtherTarget& other : other_targets) std::for_each(other.outputs.begin(), other.outputs.end(), mark);
    }
    const auto before_last = [this](const NeuralOutput& no) { return no.level != layers.size(); };
    keeps_levels = keeps_levels || std::any_of(neural_outputs.begin(), neural_outputs.end(), before_last);
    for (const OtherTarget& other : other_targets)
      keeps_levels = keeps_levels || std::any_of(other.outputs.begin(), other.outputs.end(), before_last);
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
    std::vector<Eigen::VectorXd> levels;
    std::vector<Eigen::VectorXd>* const kept = keeps_levels ? &levels : nullptr;
    const bool activated = neural_input_values(sample, out) && forward_pass(out, kept);
    std::unique_ptr<InternalScore> score = activated && !neural_outputs.empty()
                                               ? decode(out, kept, neural_outputs, classes)
                                               : std::make_unique<InternalScore>();
    if (!other_targets.empty()) [[unlikely]]
      score->targets = decode_others(activated ? &out : nullptr, kept);
    return score;
  }

  inline std::string predict_raw(const Sample& sample) const override {
    Eigen::VectorXd out;
    std::vector<Eigen::VectorXd> levels;
    std::vector<Eigen::VectorXd>* const kept = keeps_levels ? &levels : nullptr;
    if (neural_outputs.empty() || !neural_input_values(sample, out) || !forward_pass(out, kept)) return "";
    std::vector<double> scores = collect_scores(out, kept, neural_outputs);

    if (mining_function.value == MiningFunction::MiningFunctionType::CLASSIFICATION) {
      size_t best = std::max_element(scores.begin(), scores.end()) - scores.begin();
      return classes[best];
    }

    return java::double_text(scores[0]);
  }

 private:
  // The prediction of one target from the last layer's activations `out`
  // (and the earlier levels' `levels`, when the model keeps them):
  // its outputs' activations, denormalized; the class of the first largest
  // one (classification, NeuralNetwork.html: "If there is no unique neuron
  // with maximal activation then the predicted value is the first output
  // neuron with maximal activation") or the first output's value.
  inline std::unique_ptr<InternalScore> decode(const Eigen::VectorXd& out, const std::vector<Eigen::VectorXd>* levels,
                                               const std::vector<NeuralOutput>& outputs,
                                               const std::vector<std::string>& target_classes) const {
    std::vector<double> scores = collect_scores(out, levels, outputs);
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
  std::shared_ptr<InternalScore::Targets> decode_others(const Eigen::VectorXd* out,
                                                       const std::vector<Eigen::VectorXd>* levels) const {
    auto targets = std::make_shared<InternalScore::Targets>();
    targets->others.reserve(other_targets.size());
    for (const OtherTarget& other : other_targets) {
      if (!other.predicted) {
        targets->others.emplace_back();
        continue;
      }
      std::shared_ptr<InternalScore> score =
          out && !other.outputs.empty()
              ? std::shared_ptr<InternalScore>(decode(*out, levels, other.outputs, other.classes))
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

  // Design item P6.66 (decision (31b)): the node each Con and NeuralOutput
  // names, by the rule the binder's report reads too (bind::neural_topology:
  // ids unique, a Con from a NeuralInput or a Neuron of an earlier layer, an
  // outputNeuron a Neuron of any layer); its load error is thrown as
  // "<code>: <message>". A Neuron without id or a Con without from is
  // refused here first, in the order parse_layers read them before P6.66.
  static cpmml::bind::NeuralTopology read_topology(const XmlNode& model_node) {
    cpmml::bind::NeuralTopology topology = cpmml::bind::neural_topology(model_node.xml());
    if (topology.error)
      throw cpmml::ParsingException(std::string(topology.error->code) + ": " + topology.error->message);
    if (!topology.complete) {
      for (const auto& layer_node : model_node.get_childs("NeuralLayer"))
        for (const auto& neuron : layer_node.get_childs("Neuron")) {
          neuron.required_attribute("id");
          for (const auto& con : neuron.get_childs("Con")) con.required_attribute("from");
        }
      throw std::logic_error("P6.66: a NeuralNetwork topology without an error and incomplete");
    }
    return topology;
  }

  void parse_layers(const XmlNode& model_node, const cpmml::bind::NeuralTopology& topology) {
    // The previous level's size: the columns of the next layer's weights.
    size_t prev_n = neural_inputs.size();

    size_t l = 0;
    for (const auto& layer_node : model_node.get_childs("NeuralLayer")) {
      auto neuron_nodes = layer_node.get_childs("Neuron");
      const size_t n = neuron_nodes.size();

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
      std::vector<Layer::Skip> skips;
      const bool radial_basis = act == NeuralActivationType::RADIALBASIS;
      std::vector<char> partial;
      std::vector<Layer::Skip> centres;
      std::vector<Layer::Skip> cons;

      for (size_t i = 0; i < n; i++) {
        const auto& neuron = neuron_nodes[i];
        std::string nid = neuron.required_attribute("id");
        output_ids.push_back(nid);

        if (neuron.exists_attribute("bias")) b[i] = neuron.required_double_attribute("bias");
        widths[i] = neuron.get_double_attribute("width", layer_width);
        altitudes[i] = neuron.get_double_attribute("altitude", layer_altitude);

        // P6.66 (B119): every Con counts, from the previous level (`W`) or
        // an earlier one (`skips`); before P6.66 a Con from any other level
        // was dropped silently (its fan-in still counted).
        // P6.67 (B147): a radialBasis neuron without a Con from every node of
        // the previous level (bind::neural_topology: no node twice) is
        // partial: all its Cons go to `centres`. P6.68 (B150): a linear one
        // too: its Cons from the previous level go to `cons` as well.
        const std::vector<cpmml::bind::NeuronAt>& ats = topology.cons[l][i];
        const bool is_partial =
            static_cast<size_t>(std::count_if(ats.begin(), ats.end(), [l](const cpmml::bind::NeuronAt& at) {
              return at.level == l;
            })) != prev_n;
        if (is_partial) {
          partial.resize(n, 0);
          partial[i] = 1;
        }
        size_t c = 0;
        for (const auto& con : neuron.get_childs("Con")) {
          const cpmml::bind::NeuronAt at = ats[c++];
          const double weight = con.required_double_attribute("weight");
          const Layer::Skip entry{static_cast<Eigen::Index>(i), at.level, static_cast<Eigen::Index>(at.index), weight};
          if (is_partial && radial_basis) {
            centres.push_back(entry);
          } else if (at.level == l) {
            W(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(at.index)) = weight;
            if (is_partial) cons.push_back(entry);
          } else {
            skips.push_back(entry);
          }
          fan_ins[i] += 1.0;
        }
      }

      layers.push_back({std::move(W), std::move(b), act, thr, norm, radial_basis, std::move(widths),
                        std::move(altitudes), std::move(fan_ins), std::move(output_ids), std::move(skips),
                        std::move(partial), std::move(centres), std::move(cons)});
      prev_n = n;
      l++;
    }
  }

  // Design item P6.46 (B118, B117; D95): each NeuralOutput decodes the target
  // its field names (bind::neural_output_target: NeuralNetwork.html, "the
  // computed activation of the output neurons is compared with the
  // normalized values of the corresponding target fields"; an output of no
  // field, or any output of a network without a target MiningField, is the
  // model's target's; P6.66 (B121) and P6.67 (B148): in a network with a
  // target MiningField, an output of a field that is no target decodes
  // none, classification or regression, and is skipped): the
  // model's target's are neural_outputs, which its prediction is decoded
  // from, each other target's its OtherTarget's. They were all decoded as the
  // target's: two targets y1, y2 of classes a, b gave y1 four classes, the
  // probability of a being y2's and the winner any of the four (B118), and
  // nothing predicted y2 (B117). A target the binder does not let the
  // network predict (W-NEURAL-TARGET-UNEXPOSED: decoding it would fail a
  // load check the document never met before) is neither decoded nor
  // checked.
  void parse_neural_outputs(const XmlNode& model_node, const XmlNode& outputs_node,
                            const DataDictionary& data_dictionary, const cpmml::bind::NeuralTopology& topology) {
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
    // as one class are a load error, each target's read by that target; and
    // P6.39 below. The NeuralOutputs with a NormDiscrete: their target (0 the
    // model's), NormDiscrete@field, value as written and class as read.
    std::vector<std::size_t> discrete_targets;
    std::vector<std::string_view> discrete_fields, discrete_written;
    std::vector<std::string> discrete_read;
    std::size_t position = 0;
    for (const auto& no : outputs_node.get_childs("NeuralOutput")) {
      const cpmml::bind::NeuronAt at = topology.outputs[position++];
      const std::size_t k = cpmml::bind::neural_output_target(model, no.xml());
      // P6.66 (B121), P6.67 (B148; D95 (a) amended): an output of a field
      // that is no target predicts no target (W-NEURAL-OUTPUT-UNUSED).
      // Its outputNeuron is required all the same (pmml-4-4.xsd:
      // use="required"): refused as before P6.66, before it is skipped.
      if (k == cpmml::bind::kNeuralOutputUnused) {
        no.required_attribute("outputNeuron");
        continue;
      }
      if (k > 0 && !other_targets[k - 1].predicted) continue;
      const std::string& name = k == 0 ? mining_schema.target.name : other_targets[k - 1].name;
      // P6.68 (D118 amended, B149): the field chain the output reads.
      const cpmml::bind::NeuralOutputReads reads = cpmml::bind::neural_output_reads(model, no.xml(), targets);
      NeuralOutput output;
      output.output_neuron = no.required_attribute("outputNeuron");
      // P6.66 (B120): the neuron's layer, whichever it is (bind::neural_topology).
      output.level = at.level;
      output.index = static_cast<Eigen::Index>(at.index);

      XmlNode df = no.get_child("DerivedField");
      if (df.exists_child("NormDiscrete")) {
        // P6.28: a categorical string target's class without its trailing
        // blanks (bind/load_scope.h target_category_text), by its target.
        const XmlNode nd = df.get_child("NormDiscrete");
        output.target_category = k == 0 ? cpmml::bind::target_category_text(nd, nd.required_attribute("value"))
                                        : cpmml::bind::target_category_text(nd, nd.required_attribute("value"), name);
        discrete_targets.push_back(k);
        discrete_fields.push_back(reads.reached);
        discrete_written.emplace_back(nd.xml().attribute("value").value());
        discrete_read.push_back(output.target_category);
      } else {
        output.target_category = name;
        // P6.68 (B149): every NormContinuous of the chain, the output's own
        // first (before P6.68 the output's own only).
        for (std::size_t i = 0; i < reads.norms.size(); i++) {
          NeuralOutput::Linear linear;
          for (const auto& linear_norm : XmlNode(reads.norms[i]).get_childs("LinearNorm")) {
            linear.orig.push_back(linear_norm.required_double_attribute("orig"));
            linear.norm.push_back(linear_norm.required_double_attribute("norm"));
          }
          // P6.69 (B151): an inverse that is a function (bind::neural_norm_not_monotone).
          if (const auto why = cpmml::bind::neural_norm_not_monotone(no.xml(), reads.norms[i], linear.norm))
            throw cpmml::ParsingException(std::string(cpmml::bind::code::kNeuralNormNotMonotone) + ": " + *why);
          if (i == 0) {
            output.orig = std::move(linear.orig);
            output.norm = std::move(linear.norm);
          } else {
            output.then.push_back(std::move(linear));
          }
        }
      }

      (k == 0 ? neural_outputs : other_targets[k - 1].outputs).push_back(std::move(output));
    }
    // P6.39 (B106, D84): one NeuralOutput per class of each target field.
    // Each output neuron's activation is one probability, keyed by its class:
    // two outputs of one class gave it the last one's while a softmax layer
    // counted both. The outputs are grouped by the field their NormDiscrete
    // reaches (NormDiscrete@field, an alias of it followed, P6.68, D118;
    // NeuralNetwork.html: "the corresponding target fields"): two targets
    // may share a class text (y1 and y2 both {a, b}), which is no duplicate.
    // Each group is compared by its field's dataType (the model's target's,
    // else the DataField's; a field of neither is compared by text).
    // P6.61: both rules are bind::neural_outputs_twice, the binder's
    // report's too (Binder::report_engine_entries).
    std::vector<cpmml::bind::NeuralOutputClass> classes;
    classes.reserve(discrete_read.size());
    for (std::size_t i = 0; i < discrete_read.size(); i++)
      classes.push_back({discrete_targets[i], discrete_fields[i], discrete_written[i], discrete_read[i]});
    std::vector<std::string> names{mining_schema.target.name};
    for (const OtherTarget& other : other_targets) names.push_back(other.name);
    const auto type_of = [&](std::string_view field) {
      const std::string name(field);
      if (name == target_field.name) return cpmml::bind::type_id(target_field.datatype);
      if (const auto it = data_dictionary.datafields.find(name); it != data_dictionary.datafields.end())
        return cpmml::bind::type_id(it->second.datatype);
      return cpmml::bind::TypeId::String;  // a field of neither: by text
    };
    if (const auto twice = cpmml::bind::neural_outputs_twice(classes, names, type_of))
      throw cpmml::ParsingException(std::string(cpmml::bind::code::kKeyDuplicate) + ": " + twice->message);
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
  // a sum of 0 or not finite): the record has no prediction. `levels`
  // (non-null when the model keeps_levels) receives the activations of
  // every level before the last: [0] the NeuralInputs, [l] the l-th layer's
  // (P6.66).
  bool forward_pass(Eigen::VectorXd& x, std::vector<Eigen::VectorXd>* levels) const {
    const bool classification = mining_function.value == MiningFunction::MiningFunctionType::CLASSIFICATION;
    if (levels) {
      levels->clear();
      levels->reserve(layers.size());
      levels->push_back(x);
    }
    // Layer-by-layer forward pass
    for (const auto& layer : layers) {
      Eigen::VectorXd pre(layer.weights.rows());

      if (layer.radial_basis) {
        // RBF neurons: the Con weights are the coordinates of the centre, not
        // a linear combination, and the neuron output is a Gaussian of the
        // distance to it, scaled by altitude^fanIn. P6.66 (B119): a Con from
        // an earlier level adds its coordinate's squared difference, after
        // the previous level's (NeuralNetwork.html: "Z = (Sum_i (output(i) -
        // W_i)^2) / (2 * width^2)").
        for (Eigen::Index j = 0; j < layer.weights.rows(); j++)
          pre[j] = layer.partial.empty() || !layer.partial[static_cast<size_t>(j)]
                       ? (layer.weights.row(j).transpose() - x).squaredNorm()
                       : 0.0;
        for (const Layer::Skip& skip : layer.skips) {
          const double d = (*levels)[skip.level][skip.index] - skip.weight;
          pre[skip.neuron] += d * d;
        }
        // P6.67 (B147): a partial neuron over its own Cons only, in document
        // order, from 0, the previous level's read from `x`.
        for (const Layer::Skip& centre : layer.centres) {
          const double d =
              (static_cast<size_t>(&layer - layers.data()) == centre.level ? x : (*levels)[centre.level])[centre.index] -
              centre.weight;
          pre[centre.neuron] += d * d;
        }
        for (Eigen::Index j = 0; j < layer.weights.rows(); j++) {
          const double squared_distance = pre[j];
          const double width = layer.widths[j];
          pre[j] = std::pow(layer.altitudes[j], layer.fan_ins[j]) *
                   std::exp(-squared_distance / (2.0 * width * width));
        }
      } else {
        pre = layer.weights * x + layer.biases;
        // P6.68 (B150): over a previous level with an activation that is not
        // finite, a partial neuron sums its own Cons, in document order, from
        // 0, then its bias, where the product read the node it has no Con
        // from with the weight 0 (0 * inf = NaN).
        if (!layer.partial.empty() && !x.allFinite()) [[unlikely]] {
          for (Eigen::Index j = 0; j < pre.size(); j++)
            if (layer.partial[static_cast<size_t>(j)]) pre[j] = 0.0;
          for (const Layer::Skip& con : layer.cons) pre[con.neuron] += con.weight * x[con.index];
          for (Eigen::Index j = 0; j < pre.size(); j++)
            if (layer.partial[static_cast<size_t>(j)]) pre[j] += layer.biases[j];
        }
        // P6.66 (B119): "Z = Sum( W_i * output(i) ) + bias" over every Con;
        // a Con from an earlier level is added after the previous level's
        // sum and the bias (a network without such a Con sums as before).
        for (const Layer::Skip& skip : layer.skips)
          pre[skip.neuron] += skip.weight * (*levels)[skip.level][skip.index];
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

      if (levels && &layer != &layers.back()) levels->push_back(pre);
      x = std::move(pre);
    }

    return true;
  }

  // Each output's activation, denormalized: its neuron's, in the last layer
  // (`out`) or an earlier one (`levels`; P6.66, B120: before P6.66 an output
  // neuron outside the last layer read 0.0, silently). Every outputNeuron
  // names a Neuron (bind::neural_topology).
  std::vector<double> collect_scores(const Eigen::VectorXd& out, const std::vector<Eigen::VectorXd>* levels,
                                     const std::vector<NeuralOutput>& outputs) const {
    std::vector<double> scores;
    scores.reserve(outputs.size());
    for (const auto& no : outputs) {
      const double activation = no.level == layers.size() ? out[no.index] : (*levels)[no.level][no.index];
      scores.push_back(denormalize(no, no.positive_zero && activation == 0 ? 0.0 : activation));
    }
    return scores;
  }

  // Piecewise-linear inverse of the NeuralOutput NormContinuous: maps a value
  // from network space back to target scale, extrapolating from the nearest
  // segment outside the mapped range (NormContinuous outliers="asIs").
  // P6.68 (B149): then each later NormContinuous of the output's chain, by
  // the same rule.
  static double denormalize(const NeuralOutput& output, const double value) {
    const double first = invert(output.norm, output.orig, value);
    if (output.then.empty()) [[likely]]
      return first;
    double v = first;
    for (const NeuralOutput::Linear& linear : output.then) v = invert(linear.norm, linear.orig, v);
    return v;
  }

  // P6.69 (decision (34b), B151): the norm values are monotone (refused at
  // load otherwise, bind::neural_norm_not_monotone), ascending or descending
  // (Transformations.html sorts the LinearNorms by orig only). The segment is
  // the first whose far end lies beyond the value in the norm values'
  // direction, else the last: the one whose norm interval holds it, the
  // nearest outside [norm_1, norm_n] (extrapolated, D119); a value exactly at
  // an inner norm point takes the segment starting there, so it maps to that
  // point's orig. Descending, this is the ascending walk over the negated
  // norm values and value (negation is exact, so bit for bit that inverse).
  // Before P6.69 every NormContinuous was walked as ascending: three or more
  // descending norm values took the wrong segment (two take segment 0
  // either way). Ascending (or all equal) norm values take the same
  // comparisons as before, bit for bit.
  static double invert(const std::vector<double>& norm, const std::vector<double>& orig, const double value) {
    if (norm.size() < 2) return value;

    const bool descending = norm.back() < norm.front();
    size_t segment = 0;
    for (size_t i = 0; i + 1 < norm.size(); i++) {
      segment = i;
      if (descending ? value > norm[i + 1] : value < norm[i + 1]) break;
    }

    const double span = norm[segment + 1] - norm[segment];
    if (span == 0.0) return orig[segment];

    return orig[segment] + (value - norm[segment]) / span * (orig[segment + 1] - orig[segment]);
  }
};

#endif
