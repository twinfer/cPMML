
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
  // is_ordinal comes from the target's optype (the model's own target
  // MiningField's, else the DataField's: bind::target_data_optype, P6.59;
  // in a Segment, not an enclosing model's MiningField's). It only changes the answer for "none", which the spec
  // defines differently for each (P6.54):
  //   * ordinal (any number of tables, 2 included): "none, ordinal p1 = y1,
  //     pj = yj - yj-1, for 2 <= j < N, pN = 1 - yN-1", unclipped. Regression
  //     .html gives no clipping for it: the note "if N=2 and the probabilities
  //     are outside of [0,1] they should be changed to the closest 0 or 1"
  //     belongs to "none, categorical", and the confidence values "only mimic
  //     probabilities by post-processing the values yi". A binary ordinal
  //     target, where the table's ordinal row (">1", cumulative) and binary
  //     row ("2", "if y1<0 p1=0, if y1>1 p1=1") meet, takes the formula of
  //     its optype, "none, ordinal" (D100, D101; JPMML 1.7.7 clips each yj to
  //     [0, 1] before the differences);
  //   * categorical: "pj = yj for j = 1 to N - 1, pN = 1 - Sum(pi)", with the
  //     N=2 clipping note (categorical_none).
  // The link methods are the cumulative form for every target: the table
  // lists them for "an ordinal target" (">1") and "a binary target" ("2",
  // "apply norm.method to y1, p2=1-p1", which the cumulative form gives).
  // On a categorical target with more than two tables the table says
  // "classification other any ERROR": such a document is a load error,
  // E-NORMALIZATION-LINK-CATEGORICAL (bind/binder.h
  // check_regression_normalization; P6.56, decision (23a), D102; P6.54 had
  // it load with a warning and score the cumulative form), so the link
  // methods built here serve ordinal and binary targets only.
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
