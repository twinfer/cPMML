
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
    // Design item P6.52 (B126; decided 2026-11-20 after P6.7, (7a); D55): the
    // counts of the PairCounts whose value is NaN (a float or double field),
    // which a NaN value of the field matches. A NaN key in `counts` would be
    // found by no lookup (NaN != NaN), so they are kept apart.
    std::optional<std::unordered_map<std::string, double>> nan_counts;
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
  std::vector<std::string> class_identities;  // class_identity of each of `classes` (P6.37)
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
  // P6.34 verification: the identity of a class text of the target, the value
  // it names. A classification model over a non-string target presents its
  // classes as values of the target's type (InternalModel::present,
  // label_text: "1" and "1.0" of an integer target are both 1, written "1",
  // and their probabilities add up; "true" and "1" of a boolean one are
  // true), so two texts that name one value are one class (§3.4 K1: an
  // integer field's "1.0" is the number 1). A string target's class is its
  // text, read without trailing blanks (P6.28, target_category_text). A text
  // that is no value of the type is its own identity, as label_text keeps it.
  std::string class_identity(const std::string& cls) const {
    return shown == Shown::LABEL ? std::string(label_text(cls)) : cls;
  }

  // Design item P6.37 (closes B99; decision (12u), D83): the BayesOutput
  // class a PairCounts' or a TargetValueStat's class text names, by
  // identity: NaiveBayes.html, PairCounts "lists, for each value Tk of the
  // target field", TargetValueStats "lists for each value Tk of the target
  // field", a value of the target, not a text. So "1.0" of an integer target
  // and "-0" of a double one name the BayesOutput's "1" and "0" (XML Schema
  // 1.1 Part 2 §3.3.5: "0 = −0 ... equivalent for purposes of
  // enumerations"), and their counts and statistics are that class's. A text
  // of no BayesOutput class is returned as it is (D71).
  const std::string& output_class(const std::string& cls) const {
    if (shown != Shown::LABEL) return cls;
    const std::string identity = class_identity(cls);
    const auto it = std::find(class_identities.begin(), class_identities.end(), identity);
    return it == class_identities.end() ? cls : classes[static_cast<std::size_t>(it - class_identities.begin())];
  }

  // " (written "a" and "b")" when the two texts of one duplicate differ.
  static std::string written_as(const std::string& first, const std::string& second) {
    if (first == second) return {};
    return " (written " + cpmml::bind::detail::quoted_escaped(first) + " and " +
           cpmml::bind::detail::quoted_escaped(second) + ")";
  }

  void parse_output(const XmlNode& node) {
    const XmlNode bo = node.get_child("BayesOutput");
    double total = 0.0;
    std::vector<std::pair<std::string, double>> counts;
    std::vector<std::string>& identities = class_identities;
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
      // P6.34 (B96, D80): one count per class. NaiveBayes.html: "An element
      // TargetValueCounts lists, for each value Ti of the target field, the
      // number of occurrences of that target value in the training data, i.e.
      // count[Ti]"; "Within BayesOutput, TargetValueCounts lists the total
      // count of occurrences of each target value". A second count of a class
      // gives count[Ti] two values, which "P(Ti) = count[Ti]/Sum k count[Tk]"
      // has no place for: a load error, never two classes of one name whose
      // probabilities do not sum to 1 (JPMML 1.7.7 multiplies the counts).
      // A class is a value of the target (class_identity): "1" and "1.0" of an
      // integer target are one class, as the engine presents them.
      const std::string identity = class_identity(cls);
      const auto seen = std::find(identities.begin(), identities.end(), identity);
      if (seen != identities.end()) {
        const std::string& first = classes[static_cast<std::size_t>(seen - identities.begin())];
        throw cpmml::ParsingException(std::string(cpmml::bind::code::kKeyDuplicate) +
                                      ": NaiveBayesModel: the TargetValueCounts of the BayesOutput list class " +
                                      cpmml::bind::detail::quoted_escaped(cls) + " twice" + written_as(first, cls) +
                                      " (NaiveBayes.html: TargetValueCounts \"lists, for each value Ti of the "
                                      "target field, the number of occurrences of that target value in the training "
                                      "data, i.e. count[Ti]\", one count per class; P6.34, D80)");
      }
      identities.push_back(identity);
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
        // The value each PairCounts was read as, in order (P6.34: a value is
        // listed once). A NaN key is never found again in `counts`, so a NaN
        // read is remembered apart.
        std::vector<double> keys;
        keys.reserve(pair_counts.size());
        bool nan_read = false;
        for (std::size_t i = 0; i < pair_counts.size(); i++) {
          const auto& pvc = pair_counts[i];
          const Value input_val = Value::document(texts[i], value_type);
          const double key = input_val.as_double();
          // P6.34 (B98, D82): one PairCounts per value. NaiveBayes.html: "For
          // each discrete predictor field Ii, for each value Iij of that
          // field, an element PairCounts lists, for each value Tk of the
          // target field, the number of occurrences of that predictor value
          // jointly with that target value, i.e. count[IijTk]". Two PairCounts
          // whose values are one value of the field (the same text; texts
          // read as one value: "1" and "1.0" of an integer field, §3.4 K1;
          // not "u" and "u ", which P6.6b's distinct guard keeps apart) give
          // count[IijTk] two values: a load error, never the last one
          // silently (JPMML 1.7.7 reads the first and adds both to the class
          // totals). Two NaN are one value (decided 2026-11-20 after P6.7,
          // (a); XML Schema Part 2 §3.2.5: "NaN equals itself").
          const bool is_nan = std::isnan(key);
          if (is_nan ? nan_read : di.counts.count(key) != 0) {
            const std::size_t j = static_cast<std::size_t>(
                std::find_if(keys.begin(), keys.end(),
                             [key, is_nan](double k) { return is_nan ? std::isnan(k) : k == key; }) -
                keys.begin());
            const std::string first = pair_counts[j].required_attribute("value");
            const std::string second = pvc.required_attribute("value");
            throw cpmml::ParsingException(
                std::string(cpmml::bind::code::kKeyDuplicate) + ": NaiveBayesModel: BayesInput \"" + field +
                "\" has two PairCounts for value " + cpmml::bind::detail::quoted_escaped(texts[i]) +
                (first == second ? std::string()
                                 : " (written " + cpmml::bind::detail::quoted_escaped(first) + " and " +
                                       cpmml::bind::detail::quoted_escaped(second) + ")") +
                " (NaiveBayes.html: \"for each value Iij of that field, an element PairCounts lists, for each "
                "value Tk of the target field, the number of occurrences of that predictor value jointly with "
                "that target value\", one PairCounts per value; P6.34, D82)");
          }
          nan_read = nan_read || is_nan;
          keys.push_back(key);
          const auto pair_value_counts = pvc.get_child("TargetValueCounts").get_childs("TargetValueCount");
          cpmml::bind::require_distinct_target_classes(pair_value_counts, "value",
                                                       "the TargetValueCounts of a PairCounts");
          // P6.52 (B126): NaN apart, where a NaN value finds it.
          auto& class_counts = is_nan ? di.nan_counts.emplace() : di.counts[key];
          std::vector<std::pair<std::string, std::string>> listed;  // (class_identity, class text)
          listed.reserve(pair_value_counts.size());
          for (const auto& tvc : pair_value_counts) {
            const std::string cls = cpmml::bind::target_category_text(tvc, tvc.required_attribute("value"));
            // P6.34 (B97, D81): one count per class in a PairCounts.
            // NaiveBayes.html: "Within PairCounts, TargetValueCounts lists,
            // for each target value, the count of the joint occurrences of
            // that target value with a particular discrete input value": a
            // second count of a class gives count[IijTk] two values, a load
            // error, never the last one silently (JPMML 1.7.7 multiplies the
            // two conditional probabilities, both counts in the class total).
            // A class is a value of the target (class_identity), as in the
            // BayesOutput: "1" and "1.0" of an integer target are one class.
            std::string identity = class_identity(cls);
            const auto seen = std::find_if(listed.begin(), listed.end(),
                                           [&identity](const auto& l) { return l.first == identity; });
            if (seen != listed.end())
              throw cpmml::ParsingException(
                  std::string(cpmml::bind::code::kKeyDuplicate) + ": NaiveBayesModel: BayesInput \"" + field +
                  "\" PairCounts " + cpmml::bind::detail::quoted_escaped(texts[i]) + " lists class " +
                  cpmml::bind::detail::quoted_escaped(cls) + " twice" + written_as(seen->second, cls) +
                  " (NaiveBayes.html: \"Within PairCounts, TargetValueCounts lists, for each target value, "
                  "the count of the joint occurrences of that target value with a particular discrete input "
                  "value\", one count per class; P6.34, D81)");
            listed.emplace_back(std::move(identity), cls);
            // Distinct identities are distinct classes: the emplace adds the
            // class, under its BayesOutput text (P6.37, B99: output_class).
            class_counts.emplace(output_class(cls), tvc.required_double_attribute("count"));
          }
        }
        di.class_totals.assign(classes.size(), 0.0);
        const auto add_totals = [&](const std::unordered_map<std::string, double>& cls_map) {
          for (size_t i = 0; i < classes.size(); i++) {
            const auto jt = cls_map.find(classes[i]);
            if (jt != cls_map.end()) di.class_totals[i] += jt->second;
          }
        };
        for (const auto& [v, cls_map] : di.counts) add_totals(cls_map);
        if (di.nan_counts) add_totals(*di.nan_counts);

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
        std::vector<std::pair<std::string, std::string>> seen;  // (class_identity, class text)
        seen.reserve(value_stats.size());
        for (const auto& tvs : value_stats) {
          const std::string written = cpmml::bind::target_category_text(tvs, tvs.required_attribute("value"));
          // P6.37 (B99): the BayesOutput class the text names, by identity
          // (output_class), so "1" and "1.0" of an integer target, "0" and
          // "-0" of a double one, are one class here too (D70).
          const std::string cls = output_class(written);
          const ContinuousInput::Stat stat = parse_stat(tvs, field, written);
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
          // A class is a value of the target (class_identity, P6.37): "1" and
          // "1.0" of an integer target are one class, as in the BayesOutput.
          std::string identity = class_identity(written);
          const auto twice = std::find_if(seen.begin(), seen.end(),
                                          [&identity](const auto& s) { return s.first == identity; });
          if (twice != seen.end())
            throw cpmml::ParsingException(std::string(cpmml::bind::code::kKeyDuplicate) +
                                          ": NaiveBayesModel: BayesInput \"" + field +
                                          "\" has two TargetValueStats for class " +
                                          cpmml::bind::detail::quoted_escaped(written) +
                                          written_as(twice->second, written) +
                                          " (NaiveBayes.html: TargetValueStats \"lists for each value Tk of the "
                                          "target field, the statistical measures of the joint distribution\", one "
                                          "distribution per class; P6.31, D70)");
          seen.emplace_back(std::move(identity), written);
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
      // The counts of the value x: a NaN finds the PairCounts NaN (P6.52,
      // B126: XML Schema Part 2 Second Edition §3.2.5, "for schema purposes
      // NaN = NaN"), looked for only once the lookup has failed.
      const auto it = di.counts.find(x);
      const std::unordered_map<std::string, double>* value_counts =
          it != di.counts.end() ? &it->second : (di.nan_counts && x != x ? &*di.nan_counts : nullptr);
      for (size_t i = 0; i < classes.size(); i++) {
        double cnt = 0.0;
        const double class_total = di.class_totals[i];
        if (value_counts != nullptr) {
          const auto jt = value_counts->find(classes[i]);
          if (jt != value_counts->end()) cnt = jt->second;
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
