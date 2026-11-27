
/*******************************************************************************
 * Copyright 2019 AMADEUS. All rights reserved.
 * Author: Paolo Iannino
 *******************************************************************************/

#ifndef CPMML_NORMALIZATIONMETHODBUILDER_H
#define CPMML_NORMALIZATIONMETHODBUILDER_H

#include <functional>

#include "math/normalizationmethods.h"
#include "normalizationmethodtype.h"

/**
 * @class SingleNormalizationMethodBuilder
 *
 * Factory class building the normalization method for a RegressionModel
 * predicting a continuous variable (functionName="regression").
 *
 * Regression.html, "Valid combinations": regression with none, softmax/logit,
 * exp, probit, cloglog, loglog or cauchit and 1 RegressionTable; "regression
 * other 1 ERROR". simplemax, the one other method of
 * REGRESSIONNORMALIZATIONMETHOD, is therefore a load error (P6.43).
 */
class SingleNormalizationMethodBuilder {
 public:
  static std::function<double(const double&)> build(const NormalizationMethodType& normalizationMethodType) {
    switch (normalizationMethodType.value) {
      case NormalizationMethodType::NormalizationMethodTypeValue::NONE:
        return single_none;
      case NormalizationMethodType::NormalizationMethodTypeValue::SOFTMAX:
        return single_softmax;
      case NormalizationMethodType::NormalizationMethodTypeValue::LOGIT:
        return single_logit;
      case NormalizationMethodType::NormalizationMethodTypeValue::PROBIT:
        return single_probit;
      case NormalizationMethodType::NormalizationMethodTypeValue::CLOGLOG:
        return single_cloglog;
      case NormalizationMethodType::NormalizationMethodTypeValue::EXP:
        return single_exp;
      case NormalizationMethodType::NormalizationMethodTypeValue::LOGLOG:
        return single_loglog;
      case NormalizationMethodType::NormalizationMethodTypeValue::CAUCHIT:
        return single_cauchit;
      case NormalizationMethodType::NormalizationMethodTypeValue::SIMPLEMAX:
        throw cpmml::ParsingException(
            "RegressionModel: normalizationMethod=\"simplemax\" does not apply to functionName=\"regression\" "
            "(Regression.html, Valid combinations: \"regression other 1 ERROR\")");
      default:
        throw cpmml::ParsingException("Incorrect normalization method");
    }
  }
};

/**
 * @class MultiNormalizationMethodBuilder
 *
 * Factory class building the normalization method for a RegressionModel
 * predicting a categorical variable (functionName="classification").
 *
 * Regression.html, "Valid combinations": softmax and simplemax for "a
 * categorical target with 2 or more categories", none, and the link methods
 * logit, probit, cauchit, cloglog, loglog; "classification other any ERROR".
 * exp, the one method with no classification row, is therefore a load error
 * (P6.43).
 */
class MultiNormalizationMethodBuilder {
 public:
  // is_ordinal comes from the target's optype. It only changes the answer for
  // "none", which the spec allows for both kinds and defines differently for
  // each: categorical fills the last category with 1 - sum of the others, while
  // ordinal treats the values as cumulative and differences them. The link
  // methods are prohibited for multinomial categorical targets, so they are
  // unconditionally the cumulative form.
  static std::function<std::vector<double>(const std::vector<double>&)> build(
      const NormalizationMethodType& normalizationMethodType, bool is_ordinal = false) {
    switch (normalizationMethodType.value) {
      case NormalizationMethodType::NormalizationMethodTypeValue::NONE:
        return is_ordinal ? ordinal_none : categorical_none;
      case NormalizationMethodType::NormalizationMethodTypeValue::SIMPLEMAX:
        return categorical_simplemax;
      case NormalizationMethodType::NormalizationMethodTypeValue::SOFTMAX:
        return categorical_softmax;
      case NormalizationMethodType::NormalizationMethodTypeValue::LOGIT:
        return ordinal_logit;
      case NormalizationMethodType::NormalizationMethodTypeValue::PROBIT:
        return ordinal_probit;
      case NormalizationMethodType::NormalizationMethodTypeValue::CLOGLOG:
        return ordinal_cloglog;
      case NormalizationMethodType::NormalizationMethodTypeValue::LOGLOG:
        return ordinal_loglog;
      case NormalizationMethodType::NormalizationMethodTypeValue::CAUCHIT:
        return ordinal_cauchit;
      case NormalizationMethodType::NormalizationMethodTypeValue::EXP:
        throw cpmml::ParsingException(
            "RegressionModel: normalizationMethod=\"exp\" does not apply to functionName=\"classification\" "
            "(Regression.html, Valid combinations: \"classification other any ERROR\")");
      default:
        throw cpmml::ParsingException("Incorrect normalization method");
    }
  }
};

#endif
