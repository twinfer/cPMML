
/*******************************************************************************
 * Copyright 2019 AMADEUS. All rights reserved.
 * Author: Paolo Iannino
 *******************************************************************************/

#ifndef CPMML_NORMALIZATIONMETHODS_H
#define CPMML_NORMALIZATIONMETHODS_H

#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

#include "misc.h"

/**
 * @defgroup NormalizationMethods
 *
 * Implementation of the various normalization methods used in PMML. See <a
 * href="http://dmg.org/pmml/v4-4/Regression.html#xsdType_REGRESSIONNORMALIZATIONMETHOD">PMML
 * Normalization Methods</a>.
 */
//@{
inline std::vector<double> categorical_softmax(const std::vector<double>& values) {
  std::vector<double> exps;
  std::vector<double> result;
  if (values.empty()) return result;
  // Subtract the max before exponentiating: exp(710) overflows to inf and
  // softmax would return NaN for moderate raw scores.
  const double max_value = *std::max_element(values.cbegin(), values.cend());
  double sum = 0;
  for (auto i = 0u; i < values.size(); i++) {
    exps.push_back(std::exp(values[i] - max_value));
    sum += exps.back();
  }

  for (auto i = 0u; i < values.size(); i++) result.push_back(exps[i] / sum);

  return result;
}

/**
 * simplemax, Regression.html: "p_j = y_j / ( Sum[i = 1 to N]( y_i ) )", the
 * formula as written for any sum it is defined for, a negative one included
 * (the probabilities may then be negative or above 1; JPMML 1.7.7 alike).
 * Over a sum of 0 (0/0 or y_j/0) or a sum that is not finite (an infinite
 * y_j: inf/inf) the quotient is undefined and the result is empty: the model
 * gives no prediction (P6.43, D91; JPMML fails the record on a sum of 0 and
 * gives an infinite y_j the probability NaN). It returned all-zero
 * probabilities for a sum of 0, a silent fallback. A zero quotient is written
 * +0: 0 / -2 is the probability 0, XML Schema Part 2 (Second Edition) §3.2.5
 * double "there is only one NaN and only one zero" (JPMML writes 0.0).
 */
inline std::vector<double> categorical_simplemax(const std::vector<double>& values) {
  double sum = 0;
  for (const auto& value : values) sum += value;
  if (sum == 0 || !std::isfinite(sum)) return {};

  std::vector<double> result;
  result.reserve(values.size());
  for (const auto& value : values) {
    const double p = value / sum;
    result.push_back(p == 0 ? 0.0 : p);
  }

  return result;
}

inline std::vector<double> categorical_none(const std::vector<double>& values) {
  std::vector<double> result;
  double sum = 0;
  size_t i = 0;

  for (i = 0; i < values.size() - 1; i++) {
    sum += values[i];
    result.push_back(values[i]);
  }

  result.push_back(1 - sum);

  if (values.size() == 2) {
    result[0] = closest0or1(result[0]);
    result[1] = closest0or1(result[1]);
  }

  return result;
}

// The binary categorical_logit/probit/cloglog/loglog/cauchit functions lived
// here. Each was the two-category case of the cumulative link below -- F(y),
// 1-F(y) -- and each threw on anything else, which is what made an ordinal
// target with three or more categories unscoreable. ordinal_base covers both.

/**
 * Cumulative-link normalization for an ordinal target, per the spec:
 *
 *   "Apply the inverse link function to obtain the cumulative probability"
 *   p_1 = F(y_1),  p_j = F(y_j) - F(y_(j-1)),  p_n = 1 - F(y_(n-1))
 *
 * There is one RegressionTable per target category, and the last one takes no
 * part -- its category is whatever probability is left over. So n values in,
 * n probabilities out, with only the first n-1 read.
 *
 */
inline std::vector<double> ordinal_base(const std::vector<double>& values, std::function<double(double)> function) {
  if (values.size() < 2) throw cpmml::MathException("cumulative link normalization needs at least 2 categories");

  std::vector<double> cumulative;
  cumulative.reserve(values.size() - 1);
  for (size_t i = 0; i + 1 < values.size(); i++) cumulative.push_back(function(values[i]));

  std::vector<double> result;
  result.reserve(values.size());
  result.push_back(cumulative[0]);
  for (size_t i = 1; i < cumulative.size(); i++) result.push_back(cumulative[i] - cumulative[i - 1]);
  result.push_back(1 - cumulative.back());

  return result;
}

inline std::vector<double> ordinal_logit(const std::vector<double>& values) { return ordinal_base(values, logit); }

inline std::vector<double> ordinal_probit(const std::vector<double>& values) { return ordinal_base(values, probit); }

inline std::vector<double> ordinal_cloglog(const std::vector<double>& values) { return ordinal_base(values, cloglog); }

inline std::vector<double> ordinal_loglog(const std::vector<double>& values) { return ordinal_base(values, loglog); }

inline std::vector<double> ordinal_cauchit(const std::vector<double>& values) { return ordinal_base(values, cauchit); }

/**
 * none on an ordinal target, Regression.html: "none, ordinal p1 = y1, pj = yj -
 * yj-1, for 2 <= j < N, pN = 1 - yN-1", as written: no clipping, the spec's
 * N=2 clipping note is "none, categorical"'s (P6.54, D100, D101). A yj
 * outside [0, 1], or a yj below yj-1, gives probabilities outside [0, 1];
 * JPMML 1.7.7 clips each yj to [0, 1] first.
 */
inline std::vector<double> ordinal_none(const std::vector<double>& values) {
  return ordinal_base(values, [](double a) { return a; });
}

inline double single_logit(const double& a) { return logit(a); }

inline double single_softmax(const double& a) { return logit(a); }

inline double single_exp(const double& a) { return _exp(a); }

inline double single_probit(const double& a) { return probit(a); }

inline double single_cloglog(const double& a) { return cloglog(a); }

inline double single_loglog(const double& a) { return loglog(a); }

inline double single_cauchit(const double& a) { return cauchit(a); }

inline double single_none(const double& a) { return a; }
//@}
#endif
