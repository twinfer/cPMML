
/*******************************************************************************
 * Copyright 2026 Khalid Daoud. All rights reserved.
 * Author: Khalid Daoud
 *******************************************************************************/

#ifndef CPMML_NAIVEBAYESMODEL_H
#define CPMML_NAIVEBAYESMODEL_H

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "bind/load_scope.h"
#include "core/datadictionary.h"
#include "core/derivedfield.h"
#include "core/internal_model.h"
#include "core/transformationdictionary.h"
#include "core/xmlnode.h"
#include "regressionmodel/regressionscore.h"

/**
 * @class NaiveBayesModel
 *
 * Implementation of InternalModel representing a <a
 * href="http://dmg.org/pmml/v4-4/NaiveBayes.html">PMML NaiveBayesModel</a>.
 *
 * Scoring: log-space posterior = log(prior) + Σ log(likelihood)
 * Supports discrete inputs (count tables) and continuous inputs
 * (GaussianDistribution, PoissonDistribution). Zero counts, and continuous
 * probabilities below it, are replaced with `threshold`.
 */
class NaiveBayesModel : public InternalModel {
 public:
  // One discrete input value's likelihood per class
  struct DiscreteInput {
    size_t field_index;
    // The BayesInput's DerivedField child, when it has one (design item P6.16):
    // NaiveBayes.html "BayesInput may also be used to define how continuous
    // values are encoded as discrete bins. (Discretization is achieved using
    // DerivedField; only the Discretize mapping for DerivedField may be
    // invoked here)", so the PairCounts values are values of the DerivedField
    // (pmml-4-4.xsd: `<xs:element ref="DerivedField" minOccurs="0"
    // maxOccurs="1"/>` before the PairCounts), read in its dataType, and its
    // value for the record is the one matched against them.
    std::optional<DerivedField> derived;
    // input_value (as double via Value encoding) → class → count
    std::unordered_map<double, std::unordered_map<std::string, double>> counts;
    // Σ counts over every input value, per class, aligned to `classes`. It is a
    // property of the model, but scoring recomputed it by walking the whole
    // counts map once per class per record.
    std::vector<double> class_totals;
  };

  // One continuous input: a TargetValueStats, one distribution per class.
  // NaiveBayes.html, TargetValueStats: "As defined in
  // CONTINUOUS-DISTRIBUTION-TYPES, different distribution types can be used to
  // represent such measures. For Bayes models, these are restricted to
  // Gaussian and Poisson distributions" (design item P6.23); each
  // TargetValueStat has its own (pmml-4-4.xsd: `<xs:group
  // ref="CONTINUOUS-DISTRIBUTION-TYPES" minOccurs="1"/>` in TargetValueStat).
  struct ContinuousInput {
    enum class Kind { None, Gaussian, Poisson };
    struct Stat {
      // None: the class has no TargetValueStat, its factor is omitted (as
      // before P6.23; JPMML 1.7.7 agrees).
      Kind kind = Kind::None;
      double mean = 0.0;
      double variance = 0.0;  // Gaussian only
    };
    size_t field_index;
    std::vector<Stat> stats;  // aligned to `classes`
  };

  // --- Members ---

  double threshold;
  std::vector<std::string> classes;
  std::unordered_map<std::string, double> log_priors;  // log(count/total)
  std::vector<DiscreteInput> discrete_inputs;
  std::vector<ContinuousInput> continuous_inputs;

  // --- Constructors ---

  NaiveBayesModel() = default;

  NaiveBayesModel(const XmlNode& node, const DataDictionary& data_dictionary,
                  const TransformationDictionary& transformation_dictionary, const std::shared_ptr<Indexer>& indexer)
      : InternalModel(node, data_dictionary, transformation_dictionary, indexer),
        threshold(node.get_double_attribute("threshold", 1e-6)) {
    parse_output(node);
    parse_inputs(node, indexer);
  }

  // --- Scoring ---

  inline std::unique_ptr<InternalScore> score_raw(const Sample& sample) const override {
    auto log_posts = compute_log_posteriors(sample);
    std::vector<double> probs = to_probs(log_posts);
    size_t best = std::max_element(probs.begin(), probs.end()) - probs.begin();
    return std::make_unique<RegressionScore>(classes[best], probs[best], classes, probs);
  }

  inline std::string predict_raw(const Sample& sample) const override {
    auto log_posts = compute_log_posteriors(sample);
    size_t best = 0;
    for (size_t i = 1; i < classes.size(); i++)
      if (log_posts[i] > log_posts[best]) best = i;
    return classes[best];
  }

 private:
  void parse_output(const XmlNode& node) {
    const XmlNode bo = node.get_child("BayesOutput");
    double total = 0.0;
    std::vector<std::pair<std::string, double>> counts;
    // P6.28: two classes read as one are a load error (bind/load_scope.h
    // require_distinct_target_classes), here and in the tables below.
    const auto output_counts = bo.get_child("TargetValueCounts").get_childs("TargetValueCount");
    cpmml::bind::require_distinct_target_classes(output_counts, "value", "the TargetValueCounts of the BayesOutput");
    for (const auto& tvc : output_counts) {
      // P6.28: a categorical string target's class without its trailing
      // blanks (bind/load_scope.h target_category_text), as every class text
      // of the model (the PairCounts' and TargetValueStats' below).
      const std::string cls = cpmml::bind::target_category_text(tvc, tvc.required_attribute("value"));
      const double cnt = tvc.required_double_attribute("count");
      classes.push_back(cls);
      counts.emplace_back(cls, cnt);
      total += cnt;
    }
    for (const auto& [cls, cnt] : counts) log_priors[cls] = std::log(cnt / total);
  }

  void parse_inputs(const XmlNode& node, const std::shared_ptr<Indexer>& indexer) {
    for (const auto& bi : node.get_child("BayesInputs").get_childs("BayesInput")) {
      const std::string field = bi.required_attribute("fieldName");
      // BayesInput@fieldName is a model-internal reference, resolved like a
      // FieldRef (design §3 table; P6.10, B60): its slot and its declared type
      // are the binding's in the model's scope, a DataField, or a DerivedField
      // of the TransformationDictionary or of a LocalTransformations in scope.
      // The PairCounts values are values of that field, read in its type.
      const auto resolved = cpmml::bind::scope_resolve(*indexer, bi, field);  // scope.resolve (P2.1)
      const size_t idx = resolved.index;

      // Discrete: PairCounts → PairValueCounts → TargetValueCounts
      if (bi.exists_child("PairCounts")) {
        DiscreteInput di;
        di.field_index = idx;
        // NaiveBayes.html: "Element DerivedField can only be used in
        // conjunction with PairCounts"; beside TargetValueStats alone it is
        // not read (the binder warns, W-BAYES-DERIVED).
        if (bi.exists_child("DerivedField")) di.derived.emplace(bi.get_child("DerivedField"), indexer);
        const DataType& value_type = di.derived ? di.derived->datatype : resolved.datatype;
        // P6.6b: a categorical string input's values without trailing blanks,
        // as the input is read (bind/load_scope.h category_texts); after an
        // inline DerivedField they are that field's values, read so when it
        // is declared categorical string (decided 2026-11-21, (h):
        // bind::derived_category_texts), as its Discretize's binValues are.
        const auto pair_counts = bi.get_childs("PairCounts");
        std::vector<std::string> texts;
        for (const auto& pvc : pair_counts) texts.push_back(pvc.required_attribute("value"));
        texts = di.derived ? cpmml::bind::derived_category_texts(bi.get_child("DerivedField"), std::move(texts))
                           : cpmml::bind::category_texts(bi, field, std::move(texts));
        for (std::size_t i = 0; i < pair_counts.size(); i++) {
          const auto& pvc = pair_counts[i];
          const Value input_val = Value::document(texts[i], value_type);
          const auto pair_value_counts = pvc.get_child("TargetValueCounts").get_childs("TargetValueCount");
          cpmml::bind::require_distinct_target_classes(pair_value_counts, "value",
                                                       "the TargetValueCounts of a PairCounts");
          for (const auto& tvc : pair_value_counts)
            di.counts[input_val.as_double()][cpmml::bind::target_category_text(tvc, tvc.required_attribute("value"))] =
                tvc.required_double_attribute("count");
        }
        di.class_totals.assign(classes.size(), 0.0);
        for (const auto& [v, cls_map] : di.counts)
          for (size_t i = 0; i < classes.size(); i++) {
            const auto jt = cls_map.find(classes[i]);
            if (jt != cls_map.end()) di.class_totals[i] += jt->second;
          }

        discrete_inputs.push_back(std::move(di));
      }

      // Continuous: TargetValueStats → TargetValueStat → GaussianDistribution
      // or PoissonDistribution
      if (bi.exists_child("TargetValueStats")) {
        ContinuousInput ci;
        ci.field_index = idx;
        ci.stats.assign(classes.size(), {});
        const auto value_stats = bi.get_child("TargetValueStats").get_childs("TargetValueStat");
        cpmml::bind::require_distinct_target_classes(value_stats, "value", "the TargetValueStats of a BayesInput");
        std::vector<std::string> seen;
        seen.reserve(value_stats.size());
        for (const auto& tvs : value_stats) {
          const std::string cls = cpmml::bind::target_category_text(tvs, tvs.required_attribute("value"));
          const ContinuousInput::Stat stat = parse_stat(tvs, field, cls);
          // P6.31 (B85, D70): one distribution per class. NaiveBayes.html:
          // TargetValueStats "lists for each value Tk of the target field, the
          // statistical measures of the joint distribution of that predictor
          // field", "μij is the mean of the joint distribution of variable i
          // with target j", one cell of the field's matrix per target value
          // ("For each input field there is a matrix which contains ... the
          // mean and the standard deviation of the joint distribution of the
          // continuous input with a target value"). A second TargetValueStat
          // of a class gives it two, which the spec's P(Ij* | Ti) has no
          // place for: a load error, never the last one silently (JPMML
          // 1.7.7 multiplies both factors).
          if (std::find(seen.begin(), seen.end(), cls) != seen.end())
            throw cpmml::ParsingException(std::string(cpmml::bind::code::kKeyDuplicate) +
                                          ": NaiveBayesModel: BayesInput \"" + field +
                                          "\" has two TargetValueStats for class " +
                                          cpmml::bind::detail::quoted_escaped(cls) +
                                          " (NaiveBayes.html: TargetValueStats \"lists for each value Tk of the "
                                          "target field, the statistical measures of the joint distribution\", one "
                                          "distribution per class; P6.31, D70)");
          seen.push_back(cls);
          // A TargetValueStat of no class of the BayesOutput is not read: the
          // class has the count 0 ("a TargetValueCount whose count is zero
          // may be omitted"), so the prior 0 and no posterior (P6.31, B86,
          // D71; the binder warns, W-BAYES-CLASS-UNKNOWN).
          const auto c = std::find(classes.begin(), classes.end(), cls);
          if (c != classes.end()) ci.stats[c - classes.begin()] = stat;
        }
        continuous_inputs.push_back(std::move(ci));
      }
    }
  }

  // The distribution of one TargetValueStat. Anything but a Gaussian or a
  // Poisson (UniformDistribution, AnyDistribution, none) is a load error: the
  // spec restricts Bayes models to those two, and before P6.23 every other
  // kind (Poisson included) was silently left out of the posterior.
  static ContinuousInput::Stat parse_stat(const XmlNode& tvs, const std::string& field, const std::string& cls) {
    const std::string where = "NaiveBayesModel: BayesInput \"" + field + "\" TargetValueStat \"" + cls + "\"";
    // pmml-4-4.xsd: TargetValueStat is Extension* followed by exactly one
    // CONTINUOUS-DISTRIBUTION-TYPES element, so any element after the
    // distribution (a second distribution, an Extension) is a load error,
    // never ignored.
    std::optional<XmlNode> dist;
    for (const auto child : tvs.xml().children()) {
      if (child.type() != pugi::node_element) continue;
      const std::string name = child.name();
      if (!dist) {
        if (name != "Extension") dist.emplace(child);
        continue;
      }
      throw cpmml::ParsingException(where + " has " + name + " after its " + dist->name() +
                                    "; a TargetValueStat holds exactly one distribution");
    }
    if (!dist)
      throw cpmml::ParsingException(where + " has no distribution (GaussianDistribution or PoissonDistribution)");
    ContinuousInput::Stat stat;
    const std::string kind = dist->name();
    if (kind == "GaussianDistribution") {
      stat.kind = ContinuousInput::Kind::Gaussian;
      stat.mean = dist->required_double_attribute("mean");
      stat.variance = dist->required_double_attribute("variance");
    } else if (kind == "PoissonDistribution") {
      stat.kind = ContinuousInput::Kind::Poisson;
      stat.mean = dist->required_double_attribute("mean");
      // NaiveBayes.html: "a Poisson distribution with mean μ"; a Poisson
      // distribution's mean is a positive real number, and its pmf μ^x
      // exp(-μ) / x! has no other meaning (JPMML 1.7.7 refuses μ <= 0 too, per
      // record: NotStrictlyPositiveException).
      if (!(stat.mean > 0.0) || !std::isfinite(stat.mean))
        throw cpmml::ParsingException(where + ": PoissonDistribution mean \"" + dist->required_attribute("mean") +
                                      "\" is not a finite positive number");
    } else {
      throw cpmml::ParsingException(where + ": " + kind +
                                    " is not allowed; NaiveBayes.html restricts TargetValueStat to "
                                    "GaussianDistribution and PoissonDistribution");
    }
    return stat;
  }

  // NaiveBayes.html: "a poisson distribution with mean μ implies: P(Ij* | Ti)
  // = μij^Ij* exp(-μij) / Ij*!". A Poisson variable takes the whole numbers 0,
  // 1, 2, ... only, so the probability of any other value (negative, with a
  // fraction, INF, NaN) is 0, and the threshold is used (D63; JPMML 1.7.7
  // fails the record on a fraction or INF, TypeCheckException).
  static double poisson_probability(double x, double mean) {
    if (!(x >= 0.0) || !std::isfinite(x) || x != std::floor(x)) return 0.0;
    // log x! through tgamma up to 170 (170! is the largest factorial a double
    // holds; not std::lgamma, whose POSIX version writes the global signgam, a
    // data race when records are scored in parallel), above it Stirling's
    // series, x log x - x + log(2πx)/2 + 1/(12x) - 1/(360x^3) + 1/(1260x^5),
    // whose next term, 1/(1680x^7), is below 1e-18 there; x log μ - x log x
    // is then x log(μ/x), so that no term overflows for any finite x.
    if (x <= 170.0) return std::exp(x * std::log(mean) - mean - std::log(std::tgamma(x + 1.0)));
    const double x2 = x * x;
    const double tail =
        0.5 * std::log(2.0 * M_PI * x) + 1.0 / (12.0 * x) - 1.0 / (360.0 * x * x2) + 1.0 / (1260.0 * x2 * x2 * x);
    // log(μ/x) as log1p((μ - x)/x) and (x - μ) kept apart from it: the
    // rounding of μ/x, or of a partial sum the size of x, would otherwise grow
    // with x (a relative error near 1e-10 in the posterior at x = 1e6).
    return std::exp(x * std::log1p((mean - x) / x) + (x - mean) - tail);
  }

  std::vector<double> compute_log_posteriors(const Sample& sample) const {
    std::vector<double> log_posts;
    log_posts.reserve(classes.size());
    for (const auto& cls : classes) log_posts.push_back(log_priors.at(cls));

    // Discrete likelihoods. PMML defines threshold as the *default
    // probability* substituted when the count for (value, class) is zero —
    // not a pseudo-count added to the totals.
    for (const auto& di : discrete_inputs) {
      const Value& xv = sample[di.field_index].value;
      // NaiveBayes.html: "When scoring, missing values are simply ignored.
      // That is, the conditional-probability factor associated with a missing
      // predictor field is omitted." The predictor field is the BayesInput's
      // fieldName, so a missing one omits the factor even when its
      // DerivedField would map it (Discretize@mapMissingTo; JPMML 1.7.7
      // agrees).
      if (xv.is_missing()) continue;
      double x;
      if (di.derived) {
        // The DerivedField's value is the one the PairCounts list (P6.16); a
        // missing one (no bin and no defaultValue) is a missing factor too.
        const Value dv = di.derived->value(sample);
        if (dv.is_missing()) continue;
        x = dv.as_double();
      } else {
        x = xv.as_double();
      }
      const auto it = di.counts.find(x);
      for (size_t i = 0; i < classes.size(); i++) {
        double cnt = 0.0;
        const double class_total = di.class_totals[i];
        if (it != di.counts.end()) {
          const auto jt = it->second.find(classes[i]);
          if (jt != it->second.end()) cnt = jt->second;
        }
        const double p = (cnt > 0 && class_total > 0) ? cnt / class_total : threshold;
        log_posts[i] += std::log(p);
      }
    }

    // Continuous likelihoods. NaiveBayes.html: "the same threshold parameter
    // is used as the probability of the continuous variable when the
    // calculated probability of the distribution falls below that value."
    for (const auto& ci : continuous_inputs) {
      if (sample[ci.field_index].value.is_missing()) continue;
      const double x = sample[ci.field_index].value.as_double();
      for (size_t i = 0; i < classes.size(); i++) {
        const ContinuousInput::Stat& st = ci.stats[i];
        double p = 0.0;
        switch (st.kind) {
          case ContinuousInput::Kind::None:
            continue;
          case ContinuousInput::Kind::Gaussian: {
            const double mean = st.mean;
            const double var = st.variance > 0 ? st.variance : threshold;
            p = (1.0 / std::sqrt(2.0 * M_PI * var)) * std::exp(-(x - mean) * (x - mean) / (2.0 * var));
            break;
          }
          case ContinuousInput::Kind::Poisson:
            p = poisson_probability(x, st.mean);
            break;
        }
        log_posts[i] += std::log(std::max(p, threshold));
      }
    }

    return log_posts;
  }

  // Convert log-posteriors to probabilities via softmax
  static std::vector<double> to_probs(const std::vector<double>& log_posts) {
    const double max_lp = *std::max_element(log_posts.begin(), log_posts.end());
    std::vector<double> exps;
    double sum = 0.0;
    for (double lp : log_posts) {
      exps.push_back(std::exp(lp - max_lp));
      sum += exps.back();
    }
    for (auto& e : exps) e /= sum;
    return exps;
  }
};

#endif
